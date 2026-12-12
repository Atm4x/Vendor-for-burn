use burn::tensor::Device;
use f5_tts_native::{
    backend::dynamic_cuda::{CudaOptions, CudaPrecision},
    cfm::SamplingConfig,
    hyphenation::EnglishHyphenator,
    pipeline::{CrossLingualF5Runtime, CrossLingualGenerateOptions, StandardF5Runtime},
    reference::ReferenceAudio,
    vocos::VocosConfig,
    wav,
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

#[cfg(feature = "tensorrt-api")]
#[path = "f5-tts-worker/trt.rs"]
mod trt;

const RATE: usize = 24_000;

#[path = "f5-tts-worker/text.rs"]
mod text;
enum Backend {
    Cuda(usize, CudaOptions),
    CubeCl(Device),
    #[cfg(feature = "tensorrt-api")]
    Trt(trt::Libraries),
}

enum Runtime {
    Cuda(Box<text::CudaRuntime>),
    Russian(Box<StandardF5Runtime>),
    CrossLingual(Box<CrossLingualF5Runtime>),
    #[cfg(feature = "tensorrt-api")]
    Trt(Box<trt::TrtRuntime>),
}

impl Runtime {
    fn synthesize(
        &mut self,
        reference: &ReferenceAudio,
        reference_text: &str,
        text: &str,
        seed: u64,
        sampling: SamplingConfig,
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Cuda(runtime) => {
                runtime.synthesize(reference, reference_text, text, seed, sampling)
            }
            #[cfg(feature = "tensorrt-api")]
            Self::Trt(runtime) => {
                runtime.synthesize(reference, reference_text, text, seed, sampling)
            }
            Self::Russian(runtime) => {
                runtime.synthesize_text(reference, reference_text, text, 1.0, None, seed, sampling)
            }
            Self::CrossLingual(runtime) => runtime.synthesize_english(
                reference,
                text,
                &EnglishHyphenator::us_english().map_err(|e| e.to_string())?,
                CrossLingualGenerateOptions {
                    speed: 1.0,
                    fixed_seconds: None,
                    cross_fade_seconds: 0.15,
                    seed,
                    sampling,
                },
            ),
        }
        .map_err(|error| error.to_string())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Infer {
    tts_version: u32,
    text: String,
    reference: Snapshot,
    reference_text: Option<String>,
    seed: u64,
    steps: usize,
}

struct Worker {
    execution: Backend,
    backend: String,
    gpu_id: Option<String>,
    model_id: String,
    dit: PathBuf,
    vocos: PathBuf,
    vocab: PathBuf,
    speed: Option<PathBuf>,
    input_dir: PathBuf,
    output_dir: PathBuf,
    runtime: Option<Runtime>,
    ready: bool,
}

impl Worker {
    fn command(&mut self, name: &str, payload: Value) -> Result<Value, String> {
        if name != "infer" && payload != json!({}) {
            return Err("unexpected command payload".into());
        }
        match name {
            "capabilities" => Ok(
                json!({"service":"tts","tts_contract_version":1,"backend":self.backend,
                "model_id":self.model_id,"reference_formats":["wav"],"sample_rate_hz":RATE,
                "requires_reference_text":self.speed.is_none()}),
            ),
            "load" => {
                if self.runtime.is_some() {
                    return Err("model is already loaded".into());
                }
                let runtime = match &self.execution {
                    Backend::Cuda(index, options) => Runtime::Cuda(Box::new(
                        text::CudaRuntime::load(
                            *index,
                            *options,
                            &self.dit,
                            &self.vocos,
                            &self.vocab,
                            self.speed.as_deref(),
                        )
                        .map_err(|e| e.to_string())?,
                    )),
                    Backend::CubeCl(device) => {
                        let runtime = if let Some(speed) = &self.speed {
                            CrossLingualF5Runtime::load(
                                &self.dit,
                                &self.vocos,
                                speed,
                                &self.vocab,
                                VocosConfig::MEL_24KHZ,
                                device.clone(),
                            )
                            .map(|runtime| Runtime::CrossLingual(Box::new(runtime)))
                        } else {
                            StandardF5Runtime::load(
                                &self.dit,
                                &self.vocos,
                                &self.vocab,
                                VocosConfig::MEL_24KHZ,
                                device.clone(),
                            )
                            .map(|runtime| Runtime::Russian(Box::new(runtime)))
                        }
                        .map_err(|error| error.to_string())?;
                        device.sync().map_err(|error| error.to_string())?;
                        runtime
                    }
                    #[cfg(feature = "tensorrt-api")]
                    Backend::Trt(libs) => Runtime::Trt(Box::new(trt::TrtRuntime::load(
                        libs,
                        &self.dit,
                        &self.vocos,
                        &self.vocab,
                        self.speed.as_deref(),
                    )?)),
                };
                self.runtime = Some(runtime);
                Ok(json!({}))
            }
            "warmup" => {
                let runtime = self.runtime.as_mut().ok_or("model is not loaded")?;
                let samples: Vec<_> = (0..RATE)
                    .map(|i| (i as f32 * 220.0 * std::f32::consts::TAU / RATE as f32).sin() * 0.1)
                    .collect();
                let reference =
                    ReferenceAudio::from_channels(&[&samples], RATE).map_err(|e| e.to_string())?;
                let (prompt, text) = if self.speed.is_some() {
                    ("", "Hello.")
                } else {
                    ("Привет.", "Привет.")
                };
                runtime.synthesize(
                    &reference,
                    prompt,
                    text,
                    0,
                    SamplingConfig {
                        steps: 4,
                        ..Default::default()
                    },
                )?;
                match &self.execution {
                    Backend::Cuda(..) => {}
                    Backend::CubeCl(device) => device.sync().map_err(|error| error.to_string())?,
                    #[cfg(feature = "tensorrt-api")]
                    Backend::Trt(_) => {}
                }
                self.ready = true;
                Ok(json!({}))
            }
            "status" => Ok(
                json!({"phase": if self.ready {"ready"} else if self.runtime.is_some() {"loaded"} else {"started"},
                "model_id":self.model_id,"backend":self.backend,"gpu_id":self.gpu_id}),
            ),
            "infer" => {
                let runtime = self
                    .runtime
                    .as_mut()
                    .filter(|_| self.ready)
                    .ok_or("model is not ready")?;
                let request: Infer =
                    serde_json::from_value(payload).map_err(|error| error.to_string())?;
                if request.tts_version != 1
                    || !(2..=128).contains(&request.steps)
                    || request.text.trim().is_empty()
                    || !request.reference.file_name.ends_with(".wav")
                {
                    return Err(
                        "invalid F5-TTS request version, steps, text or reference format".into(),
                    );
                }
                let prompt = request.reference_text.as_deref().unwrap_or("").trim();
                if self.speed.is_none() && prompt.is_empty() {
                    return Err("Russian F5-TTS requires reference_text".into());
                }
                let audio = reference_wav(request.reference.read(&self.input_dir)?)?;
                let pcm = runtime.synthesize(
                    &audio,
                    prompt,
                    &request.text,
                    request.seed,
                    SamplingConfig {
                        steps: request.steps,
                        ..Default::default()
                    },
                )?;
                let output = Snapshot::write(
                    &self.output_dir,
                    "wav",
                    &wav::mono_pcm16(&pcm).map_err(|e| e.to_string())?,
                )?;
                Ok(
                    json!({"tts_version":1,"output":output,"sample_rate_hz":RATE,"samples":pcm.len()}),
                )
            }
            "unload" | "shutdown" => {
                self.runtime = None;
                self.ready = false;
                Ok(json!({}))
            }
            _ => Err("unknown worker command".into()),
        }
    }
}

fn reference_wav(bytes: Vec<u8>) -> Result<ReferenceAudio, String> {
    let mut wav = hound::WavReader::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let spec = wav.spec();
    let channels = usize::from(spec.channels);
    if channels == 0 || channels > 8 || !(1..=384_000).contains(&spec.sample_rate) {
        return Err("invalid reference WAV layout".into());
    }
    let limit = spec.sample_rate as usize * 12 * channels;
    let samples = match spec.sample_format {
        hound::SampleFormat::Float => wav
            .samples::<f32>()
            .take(limit)
            .collect::<Result<Vec<_>, _>>(),
        hound::SampleFormat::Int => {
            let scale = 2_f32.powi(i32::from(spec.bits_per_sample) - 1);
            wav.samples::<i32>()
                .take(limit)
                .map(|sample| sample.map(|value| value as f32 / scale))
                .collect()
        }
    }
    .map_err(|error| error.to_string())?;
    if !samples.len().is_multiple_of(channels) {
        return Err("incomplete reference WAV frame".into());
    }
    let mono = samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect::<Vec<_>>();
    ReferenceAudio::from_channels(&[&mono], spec.sample_rate as usize)
        .map_err(|error| error.to_string())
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
    let gpu_id = options
        .remove("--gpu-id")
        .map(|raw| {
            raw.parse::<gpu_device_resolver::GpuId>()
                .map_err(|e| e.to_string())
        })
        .transpose()?;
    let cuda_precision = options.remove("--cuda-precision");
    let cuda_graph = options.remove("--cuda-graph");
    let mut take = |name: &str| {
        options
            .remove(name)
            .ok_or_else(|| format!("missing {name}"))
    };
    let backend = take("--backend")?;
    if backend != "cuda" && cuda_precision.is_some() {
        return Err("--cuda-precision requires --backend cuda".into());
    }
    if backend != "cuda" && cuda_graph.is_some() {
        return Err("--cuda-graph requires --backend cuda".into());
    }
    let model_id = take("--model-id")?;
    let speed = match model_id.as_str() {
        "f5_tts_ru" => None,
        "f5_tts_cross_lingual" => Some(absolute_path(Path::new(&take("--speed-weights")?), false)?),
        _ => return Err(format!("unsupported F5-TTS model: {model_id}")),
    };
    runtime_options.configure(if backend == "trt" { "cuda" } else { &backend })?;
    let execution = match backend.as_str() {
        "cuda" => Backend::Cuda(
            gpu_id
                .map(gpu_device_resolver::resolve_cuda_ordinal)
                .transpose()
                .map_err(|e| e.to_string())?
                .map_or(0, |gpu| gpu.device),
            CudaOptions {
                precision: match cuda_precision.as_deref() {
                    None | Some("auto") => CudaPrecision::Auto,
                    Some("fp32") => CudaPrecision::Fp32,
                    Some("mixed-fp16") => CudaPrecision::MixedFp16,
                    Some(other) => return Err(format!("unsupported CUDA precision: {other}")),
                },
                graph: match cuda_graph.as_deref() {
                    None | Some("off") => false,
                    Some("on") => true,
                    Some(other) => return Err(format!("unsupported CUDA graph mode: {other}")),
                },
            },
        ),
        "wgpu" => Backend::CubeCl(if let Some(id) = gpu_id {
            gpu_device_resolver::resolve_burn(
                backend
                    .parse::<gpu_device_resolver::Backend>()
                    .map_err(|e| e.to_string())?,
                id,
            )
            .map_err(|e| e.to_string())?
            .device
        } else {
            Device::wgpu(Default::default())
        }),
        #[cfg(feature = "tensorrt-api")]
        "trt" => Backend::Trt(trt::Libraries {
            tensorrt: absolute_path(Path::new(&take("--trt-dll")?), false)?,
            cuda: absolute_path(Path::new(&take("--cuda-runtime-dll")?), false)?,
            ordinal: gpu_id
                .map(gpu_device_resolver::resolve_cuda_ordinal)
                .transpose()
                .map_err(|e| e.to_string())?
                .map_or(0, |gpu| gpu.device),
        }),
        #[cfg(not(feature = "tensorrt-api"))]
        "trt" => return Err("this executable was built without worker-trt".into()),
        _ => return Err(format!("unsupported backend: {backend}")),
    };
    let mut worker = Worker {
        execution,
        backend,
        gpu_id: gpu_id.map(|id| id.to_string()),
        model_id,
        speed,
        dit: absolute_path(Path::new(&take("--dit-weights")?), false)?,
        vocos: absolute_path(Path::new(&take("--vocos-weights")?), false)?,
        vocab: absolute_path(Path::new(&take("--vocab")?), false)?,
        input_dir: absolute_path(Path::new(&take("--input-dir")?), true)?,
        output_dir: absolute_path(Path::new(&take("--output-dir")?), true)?,
        runtime: None,
        ready: false,
    };
    if let Some(flag) = options.keys().next() {
        return Err(format!("unknown option {flag}"));
    }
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
