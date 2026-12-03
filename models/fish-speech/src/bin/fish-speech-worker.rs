use cubecl::{
    Device,
    device::CudaDevice,
    wgpu::{WgpuBackend, WgpuDevice, WgpuDeviceKind},
};
use fish_speech_core::{
    cpu_weighted_ar::SelectionMode,
    prompt::ReferenceExample,
    synthesis::{AcousticDecoder, SemanticGenerator, SynthesisRequest, SynthesisSample},
};
use fish_speech_vendor::{
    cubecl_backend::CubeClRequestLimits,
    model_runtime::{CubeClFishModel, FishModel, LoadedFishArtifacts, ModelPaths},
    reference_cache::{CachePolicy, ReferenceBytes},
};
use native_worker_ipc::runtime::RuntimeOptions;
use native_worker_ipc::{Snapshot, absolute_path, serve};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    env,
    io::Cursor,
    path::{Path, PathBuf},
    process::ExitCode,
};

#[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
#[path = "fish-speech-worker/trt.rs"]
mod trt;

enum Backend {
    Cuda(Device),
    Wgpu(Device),
    #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
    Trt { config: trt::TrtLaunch, ordinal: usize },
}

impl Backend {
    fn name(&self) -> &str {
        match self {
            Self::Cuda(_) => "cuda",
            Self::Wgpu(_) => "wgpu",
            #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
            Self::Trt { .. } => "trt",
        }
    }
}

enum Runtime {
    CubeCl(Box<CubeClFishModel>),
    #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
    Trt(Box<fish_speech_vendor::cuda_model_runtime::HybridTrtFishModel>),
}

impl Runtime {
    fn synthesize(
        &mut self,
        text: &str,
        references: &[ReferenceBytes<'_>],
        tokens: usize,
    ) -> Result<SynthesisSample, String> {
        match self {
            Self::CubeCl(model) => synthesize(model.as_mut(), text, references, tokens),
            #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
            Self::Trt(model) => synthesize(model.as_mut(), text, references, tokens),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Infer {
    tts_version: u32,
    text: String,
    reference: Snapshot,
    reference_text: String,
    max_new_tokens: usize,
}

enum WorkerArtifacts {
    Exported(ModelPaths, Option<PathBuf>, Option<PathBuf>),
    Upstream {
        config: PathBuf,
        tokenizer: PathBuf,
        semantic: PathBuf,
        firefly: PathBuf,
    },
}

impl WorkerArtifacts {
    fn open(&self) -> Result<LoadedFishArtifacts, String> {
        match self {
            Self::Exported(paths, semantic, firefly) => {
                LoadedFishArtifacts::open_with_weights(paths, semantic.as_deref(), firefly.as_deref())
            }
            Self::Upstream { config, tokenizer, semantic, firefly } => {
                LoadedFishArtifacts::open_upstream(config, tokenizer, semantic, firefly)
            }
        }.map_err(|error| error.to_string())
    }
}

struct Worker {
    backend: Backend,
    gpu_index: usize,
    gpu_id: Option<String>,
    seed: u64,
    artifacts: WorkerArtifacts,
    input_dir: PathBuf,
    output_dir: PathBuf,
    model: Option<Runtime>,
    ready: bool,
}

impl Worker {
    fn load_backend(&self, weights: LoadedFishArtifacts) -> Result<Runtime, String> {
        let device = match &self.backend {
            Backend::Cuda(device) if self.gpu_id.is_some() => device.clone(),
            Backend::Cuda(_) => Device::cuda(self.gpu_index).map_err(|error| error.to_string())?,
            Backend::Wgpu(device) => device.clone(),
            #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
            Backend::Trt { config, ordinal } => {
                return Ok(Runtime::Trt(Box::new(config.load(weights, *ordinal, self.seed)?)));
            }
        };
        let model = weights
            .into_cubecl_model(
                device.client(),
                self.seed,
                SelectionMode::Sample,
                CubeClRequestLimits::default(),
            )
            .map_err(|error| error.to_string())?;
        Ok(Runtime::CubeCl(Box::new(model)))
    }

    fn command(&mut self, name: &str, payload: Value) -> Result<Value, String> {
        if !matches!(name, "infer" | "precompile") && payload != json!({}) {
            return Err("unexpected command payload".into());
        }
        match name {
            "capabilities" => Ok(
                json!({"service":"tts","tts_contract_version":1,"backend":self.backend.name(),
                "model_id":"fish_speech_1_5","reference_formats":["wav"],"requires_reference_text":true,
                "precompile_profiles":self.backend.name() == "trt"}),
            ),
            "load" => {
                if self.model.is_some() {
                    return Err("model is already loaded".into());
                }
                let weights = self.artifacts.open()?;
                self.model = Some(self.load_backend(weights)?);
                Ok(json!({}))
            }
            "warmup" => {
                let model = self.model.as_mut().ok_or("model is not loaded")?;
                model.synthesize("Hello.", &[], 8)?;
                self.ready = true;
                Ok(json!({}))
            }
            "status" => Ok(
                json!({"phase": if self.ready {"ready"} else if self.model.is_some() {"loaded"} else {"started"},
                "backend":self.backend.name(),"gpu_index":self.gpu_id.is_none().then_some(self.gpu_index),
                "gpu_id":self.gpu_id,"seed":self.seed}),
            ),
            "infer" | "precompile" => {
                let model = self
                    .model
                    .as_mut()
                    .filter(|_| self.ready || name == "precompile")
                    .ok_or("model is not ready")?;
                let request: Infer =
                    serde_json::from_value(payload).map_err(|error| error.to_string())?;
                if request.tts_version != 1
                    || !(1..=2048).contains(&request.max_new_tokens)
                    || request.text.trim().is_empty()
                    || request.reference_text.trim().is_empty()
                    || !request.reference.file_name.ends_with(".wav")
                {
                    return Err(
                        "invalid Fish Speech request version, text, length or reference format"
                            .into(),
                    );
                }
                let wav = request.reference.read(&self.input_dir)?;
                if !wav.starts_with(b"RIFF") || wav.get(8..12) != Some(b"WAVE") {
                    return Err("reference is not a WAV file".into());
                }
                let references = [ReferenceBytes {
                    audio: &wav,
                    text: &request.reference_text,
                }];
                if name == "precompile" {
                    #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
                    if let Runtime::Trt(model) = model {
                        let refs = model.prepare_references(&references, CachePolicy::On)
                            .map_err(|error| error.to_string())?;
                        let config = model.config().map_err(|error| error.to_string())?;
                        let profile = synthesis_request(&request.text, &refs, config.num_codebooks, request.max_new_tokens);
                        let (prompt_tokens, engines) = model.precompile(&profile).map_err(|error| error.to_string())?;
                        return Ok(json!({"prompt_tokens":prompt_tokens,"max_new_tokens":request.max_new_tokens,"ar_engines":engines}));
                    }
                    return Err("precompile requires the TensorRT backend".into());
                }
                let audio = model.synthesize(&request.text, &references, request.max_new_tokens)?;
                if audio.pcm.is_empty() || audio.pcm.iter().any(|sample| !sample.is_finite()) {
                    return Err("invalid generated audio".into());
                }
                let bytes = encode_wav(&audio.pcm, audio.sample_rate as u32)?;
                let file = Snapshot::write(&self.output_dir, "wav", &bytes)?;
                Ok(
                    json!({"tts_version":1,"output":file,"sample_rate_hz":audio.sample_rate,"samples":audio.pcm.len()}),
                )
            }
            "unload" | "shutdown" => {
                self.model = None;
                self.ready = false;
                Ok(json!({}))
            }
            _ => Err("unknown worker command".into()),
        }
    }
}

fn synthesize<G: SemanticGenerator, D: AcousticDecoder>(
    model: &mut FishModel<G, D>,
    text: &str,
    references: &[ReferenceBytes<'_>],
    max_new_tokens: usize,
) -> Result<SynthesisSample, String> {
    let references = if references.is_empty() {
        Vec::new()
    } else {
        model
            .prepare_references(references, CachePolicy::On)
            .map_err(|error| error.to_string())?
    };
    let config = model.config().map_err(|error| error.to_string())?;
    let request = synthesis_request(text, &references, config.num_codebooks, max_new_tokens);
    model
        .synthesize(&request, || false, false, |_| Ok(()))
        .map_err(|error| error.to_string())?
        .into_iter()
        .next()
        .ok_or("Fish Speech returned no sample".into())
}

fn synthesis_request<'a>(
    text: &'a str,
    references: &'a [ReferenceExample],
    num_codebooks: usize,
    max_new_tokens: usize,
) -> SynthesisRequest<'a> {
    SynthesisRequest {
        text,
        references,
        num_samples: 1,
        num_codebooks,
        iterative_prompt: false,
        chunk_length: 100,
        max_context_length: 2048,
        max_new_tokens,
        sampling: Default::default(),
    }
}

fn encode_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, String> {
    let mut output = Cursor::new(Vec::new());
    let result = (|| {
        let mut writer = hound::WavWriter::new(
            &mut output,
            hound::WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        for sample in samples {
            writer.write_sample((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
        }
        writer.finalize()
    })();
    result.map_err(|error| error.to_string())?;
    Ok(output.into_inner())
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    if args.next().as_deref() != Some("--ipc-stdio") {
        return Err("expected --ipc-stdio".into());
    }
    let mut runtime_options = RuntimeOptions::default();
    let mut options = HashMap::new();
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .filter(|value| !value.starts_with("--"))
            .ok_or_else(|| format!("missing value for {flag}"))?;
        if runtime_options.accept(&flag, &value)? {
            continue;
        }
        if options.insert(flag.clone(), value).is_some() {
            return Err(format!("duplicate option {flag}"));
        }
    }
    let legacy_layout =
        options.contains_key("--semantic-dir") || options.contains_key("--firefly-dir");
    let exported = options.contains_key("--semantic-manifest") || options.contains_key("--firefly-manifest");
    let mut take = |name: &str| {
        options
            .remove(name)
            .ok_or_else(|| format!("missing {name}"))
    };
    let backend_arg = take("--backend")?;
    match backend_arg.as_str() {
        "cuda" | "wgpu" => {},
        #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
        "trt" => {},
        #[cfg(not(all(feature = "cuda-driver", feature = "tensorrt-api")))]
        "trt" => return Err("this executable was built without worker-trt".into()),
        _ => return Err(format!("unsupported backend: {backend_arg}")),
    }
    let artifacts = if legacy_layout {
        let firefly_config = absolute_path(Path::new(&take("--firefly-config")?), false)?;
        WorkerArtifacts::Exported(
            ModelPaths::new(
                absolute_path(Path::new(&take("--semantic-dir")?), true)?,
                absolute_path(Path::new(&take("--firefly-dir")?), true)?,
                firefly_config,
            ),
            None,
            None,
        )
    } else if exported {
        let firefly_config = absolute_path(Path::new(&take("--firefly-config")?), false)?;
        let semantic_manifest = absolute_path(Path::new(&take("--semantic-manifest")?), false)?;
        let firefly_manifest = absolute_path(Path::new(&take("--firefly-manifest")?), false)?;
        let semantic_dir = semantic_manifest
            .parent()
            .ok_or("invalid semantic manifest location")?
            .to_owned();
        let firefly_dir = firefly_manifest
            .parent()
            .ok_or("invalid Firefly manifest location")?
            .to_owned();
        WorkerArtifacts::Exported(
            ModelPaths {
                semantic_config: absolute_path(Path::new(&take("--semantic-config")?), false)?,
                semantic_tokenizer: absolute_path(
                    Path::new(&take("--semantic-tokenizer")?),
                    false,
                )?,
                semantic_dir,
                semantic_manifest,
                firefly_config_source: firefly_config,
                firefly_dir,
                firefly_manifest,
            },
            Some(absolute_path(
                Path::new(&take("--semantic-weights")?),
                false,
            )?),
            Some(absolute_path(
                Path::new(&take("--firefly-weights")?),
                false,
            )?),
        )
    } else {
        WorkerArtifacts::Upstream {
            config: absolute_path(Path::new(&take("--semantic-config")?), false)?,
            tokenizer: absolute_path(Path::new(&take("--semantic-tokenizer")?), false)?,
            semantic: absolute_path(Path::new(&take("--semantic-weights")?), false)?,
            firefly: absolute_path(Path::new(&take("--firefly-weights")?), false)?,
        }
    };
    let input_dir = absolute_path(Path::new(&take("--input-dir")?), true)?;
    let output_dir = absolute_path(Path::new(&take("--output-dir")?), true)?;
    let gpu_index = options
        .remove("--gpu-index")
        .map(|value| value.parse::<usize>().map_err(|_| "invalid --gpu-index"))
        .transpose()?;
    let gpu_id = options.remove("--gpu-id").map(|raw| raw.parse::<gpu_device_resolver::GpuId>().map_err(|e| e.to_string())).transpose()?;
    if gpu_id.is_some() && gpu_index.is_some() {
        return Err("--gpu-id cannot be combined with --gpu-index".into());
    }
    let seed = options
        .remove("--seed")
        .map(|value| value.parse::<u64>().map_err(|_| "invalid --seed"))
        .transpose()?
        .unwrap_or(42);
    runtime_options.configure(if backend_arg == "trt" { "cuda" } else { &backend_arg })?;
    let mut ordinal = gpu_index.unwrap_or_default();
    let backend = match backend_arg.as_str() {
        "cuda" | "wgpu" => {
            let device = if let Some(id) = gpu_id {
                gpu_device_resolver::resolve_cubecl(
                    backend_arg.parse::<gpu_device_resolver::Backend>().map_err(|e| e.to_string())?,
                    id,
                    gpu_device_resolver::WgpuApi::Vulkan,
                ).map_err(|e| e.to_string())?.device
            } else if backend_arg == "cuda" {
                Device::Cuda(CudaDevice::new(ordinal))
            } else {
                Device::Wgpu(WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(ordinal)).on(WgpuBackend::Vulkan))
            };
            if backend_arg == "cuda" { Backend::Cuda(device) } else { Backend::Wgpu(device) }
        }
        #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
        "trt" => {
            let mut path = |flag: &str, directory: bool| {
                let value = options.remove(flag).ok_or_else(|| format!("missing {flag}"))?;
                absolute_path(Path::new(&value), directory)
            };
            let library = path("--trt-dll", false)?;
            let cache = path("--trt-cache-dir", true)?;
            let cuda_runtime = options.remove("--cuda-runtime-dll")
                .map(|value| absolute_path(Path::new(&value), false)).transpose()?;
            if let Some(id) = gpu_id {
                ordinal = gpu_device_resolver::resolve_cuda_ordinal(id).map_err(|e| e.to_string())?.device;
            }
            let capture_cuda_graphs = match options.remove("--trt-cuda-graph").as_deref() {
                None | Some("on") => true,
                Some("off") => false,
                Some(_) => return Err("--trt-cuda-graph must be on or off".into()),
            };
            Backend::Trt {
                config: trt::TrtLaunch {
                    library,
                    cache,
                    cuda_runtime,
                    capture_cuda_graphs,
                },
                ordinal,
            }
        }
        _ => return Err(format!("unsupported backend: {backend_arg}")),
    };
    if let Some(flag) = options.keys().next() {
        return Err(format!("unknown option {flag}"));
    }
    let mut worker = Worker {
        backend,
        gpu_index: ordinal,
        gpu_id: gpu_id.map(|id| id.to_string()),
        seed,
        artifacts,
        input_dir,
        output_dir,
        model: None,
        ready: false,
    };
    serve(|name, payload| worker.command(name, payload))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_device_resolver::{Backend as GpuBackend, GpuId, PciAddress, WgpuApi, resolve_cubecl};

    #[test]
    #[ignore = "requires a physical Vulkan adapter on the test host"]
    fn resolves_exact_vulkan_pci() {
        let pci: PciAddress = env::var("FISH_TEST_VULKAN_PCI").unwrap().parse().unwrap();
        let selected = resolve_cubecl(GpuBackend::Wgpu, GpuId::Pci(pci), WgpuApi::Vulkan).unwrap();
        assert_eq!(selected.info.pci_address, Some(pci));
        let client = selected.device.client();
        let physical = client.properties().identity.physical.as_ref().unwrap();
        if let Some(luid) = selected.info.windows_luid {
            assert_eq!(physical.luid.map(|luid| luid.bytes()), Some(luid));
        } else {
            assert_eq!(physical.pci_address.unwrap().to_string(), pci.to_string());
        }
        let absent = PciAddress {
            domain: 0xffff,
            ..pci
        };
        assert!(resolve_cubecl(GpuBackend::Wgpu, GpuId::Pci(absent), WgpuApi::Vulkan).is_err());
    }
}
