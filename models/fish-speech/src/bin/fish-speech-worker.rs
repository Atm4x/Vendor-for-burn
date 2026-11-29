use cubecl::{
    Device,
    ir::PciAddress,
    wgpu::{WgpuBackend, WgpuDevice, WgpuDeviceKind},
};
use fish_speech_core::{
    cpu_weighted_ar::SelectionMode,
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
    Cuda,
    Wgpu,
    #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
    Trt(trt::TrtLaunch),
}

impl Backend {
    fn name(&self) -> &str {
        match self {
            Self::Cuda => "cuda",
            Self::Wgpu => "wgpu",
            #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
            Self::Trt(_) => "trt",
        }
    }
}

enum Runtime {
    CubeCl(Box<CubeClFishModel>),
    #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
    Trt(Box<fish_speech_vendor::cuda_model_runtime::CudaFishModel>),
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

struct Worker {
    backend: Backend,
    gpu_index: usize,
    gpu_pci: Option<PciAddress>,
    seed: u64,
    paths: ModelPaths,
    semantic_weights: Option<PathBuf>,
    firefly_weights: Option<PathBuf>,
    input_dir: PathBuf,
    output_dir: PathBuf,
    model: Option<Runtime>,
    ready: bool,
}

fn vulkan_device(pci: PciAddress) -> Result<Device, String> {
    let mut selected = None;
    for kind in [
        WgpuDeviceKind::DiscreteGpu(0),
        WgpuDeviceKind::IntegratedGpu(0),
        WgpuDeviceKind::VirtualGpu(0),
        WgpuDeviceKind::Other(0),
    ] {
        let prototype = Device::Wgpu(WgpuDevice::new(kind).on(WgpuBackend::Vulkan));
        for id in Device::enumerate(prototype.to_id()) {
            let device = Device::from_id(id);
            let client = device.client();
            let actual = client
                .properties()
                .identity
                .physical
                .as_ref()
                .and_then(|card| card.pci_address);
            if actual == Some(pci) && selected.replace(device).is_some() {
                return Err(format!("Multiple Vulkan devices report PCI address {pci}"));
            }
        }
    }
    selected.ok_or_else(|| format!("No Vulkan device reports PCI address {pci}"))
}

impl Worker {
    fn load_backend(&self, weights: LoadedFishArtifacts) -> Result<Runtime, String> {
        let device = match &self.backend {
            Backend::Cuda => {
                cubecl::Device::cuda(self.gpu_index).map_err(|error| error.to_string())?
            }
            Backend::Wgpu => match self.gpu_pci {
                Some(pci) => vulkan_device(pci)?,
                None => Device::Wgpu(
                    WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(self.gpu_index))
                        .on(WgpuBackend::Vulkan),
                ),
            },
            #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
            Backend::Trt(config) => {
                return Ok(Runtime::Trt(Box::new(config.load(
                    weights,
                    self.gpu_index,
                    self.seed,
                )?)));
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
        if name != "infer" && payload != json!({}) {
            return Err("unexpected command payload".into());
        }
        match name {
            "capabilities" => Ok(
                json!({"service":"tts","tts_contract_version":1,"backend":self.backend.name(),
                "model_id":"fish_speech_1_5","reference_formats":["wav"],"requires_reference_text":true}),
            ),
            "load" => {
                if self.model.is_some() {
                    return Err("model is already loaded".into());
                }
                let weights = LoadedFishArtifacts::open_with_weights(
                    &self.paths,
                    self.semantic_weights.as_deref(),
                    self.firefly_weights.as_deref(),
                )
                .map_err(|error| error.to_string())?;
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
                "backend":self.backend.name(),"gpu_index":self.gpu_pci.is_none().then_some(self.gpu_index),
                "gpu_id":self.gpu_pci.map(|pci|format!("pci:{pci}")),"seed":self.seed}),
            ),
            "infer" => {
                let model = self
                    .model
                    .as_mut()
                    .filter(|_| self.ready)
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
    let request = SynthesisRequest {
        text,
        references: &references,
        num_samples: 1,
        num_codebooks: config.num_codebooks,
        iterative_prompt: false,
        chunk_length: 100,
        max_context_length: 2048,
        max_new_tokens,
        sampling: Default::default(),
    };
    model
        .synthesize(&request, || false, false, |_| Ok(()))
        .map_err(|error| error.to_string())?
        .into_iter()
        .next()
        .ok_or("Fish Speech returned no sample".into())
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
    let mut take = |name: &str| {
        options
            .remove(name)
            .ok_or_else(|| format!("missing {name}"))
    };
    let backend_arg = take("--backend")?;
    let backend = match backend_arg.as_str() {
        "cuda" => Backend::Cuda,
        "wgpu" => Backend::Wgpu,
        #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
        "trt" => Backend::Trt(trt::TrtLaunch {
            library: absolute_path(Path::new(&take("--trt-dll")?), false)?,
            cache: absolute_path(Path::new(&take("--trt-cache-dir")?), true)?,
            cuda_runtime: None,
        }),
        #[cfg(not(all(feature = "cuda-driver", feature = "tensorrt-api")))]
        "trt" => return Err("this executable was built without worker-trt".into()),
        _ => return Err(format!("unsupported backend: {backend_arg}")),
    };
    let firefly_config = absolute_path(Path::new(&take("--firefly-config")?), false)?;
    let (paths, semantic_weights, firefly_weights) = if legacy_layout {
        (
            ModelPaths::new(
                absolute_path(Path::new(&take("--semantic-dir")?), true)?,
                absolute_path(Path::new(&take("--firefly-dir")?), true)?,
                firefly_config,
            ),
            None,
            None,
        )
    } else {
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
        (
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
    };
    let input_dir = absolute_path(Path::new(&take("--input-dir")?), true)?;
    let output_dir = absolute_path(Path::new(&take("--output-dir")?), true)?;
    let gpu_index = options
        .remove("--gpu-index")
        .map(|value| value.parse::<usize>().map_err(|_| "invalid --gpu-index"))
        .transpose()?;
    let gpu_pci = options
        .remove("--gpu-id")
        .map(|value| {
            if backend_arg != "wgpu" || gpu_index.is_some() {
                return Err(
                    "--gpu-id requires --backend wgpu and cannot be combined with --gpu-index",
                );
            }
            value
                .strip_prefix("pci:")
                .and_then(|pci| pci.parse::<PciAddress>().ok())
                .filter(|pci| pci.device <= 31 && pci.function <= 7)
                .ok_or("expected --gpu-id pci:0000:01:00.0")
        })
        .transpose()?;
    let seed = options
        .remove("--seed")
        .map(|value| value.parse::<u64>().map_err(|_| "invalid --seed"))
        .transpose()?
        .unwrap_or(42);
    #[cfg(all(feature = "cuda-driver", feature = "tensorrt-api"))]
    let backend = match backend {
        Backend::Trt(mut launch) => {
            launch.cuda_runtime = options
                .remove("--cuda-runtime-dll")
                .map(|path| absolute_path(Path::new(&path), false))
                .transpose()?;
            Backend::Trt(launch)
        }
        backend => backend,
    };
    if let Some(flag) = options.keys().next() {
        return Err(format!("unknown option {flag}"));
    }
    runtime_options.configure(if backend_arg == "trt" {
        "cuda"
    } else {
        &backend_arg
    })?;
    let mut worker = Worker {
        backend,
        gpu_index: gpu_index.unwrap_or_default(),
        gpu_pci,
        seed,
        paths,
        semantic_weights,
        firefly_weights,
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

    #[test]
    #[ignore = "requires a physical Vulkan adapter on the test host"]
    fn resolves_exact_vulkan_pci() {
        let pci: PciAddress = env::var("FISH_TEST_VULKAN_PCI").unwrap().parse().unwrap();
        let device = vulkan_device(pci).unwrap();
        let client = device.client();
        assert_eq!(
            client
                .properties()
                .identity
                .physical
                .as_ref()
                .unwrap()
                .pci_address,
            Some(pci)
        );
        let absent = PciAddress {
            domain: 0xffff,
            ..pci
        };
        assert!(vulkan_device(absent).is_err());
    }
}
