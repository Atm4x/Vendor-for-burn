mod ipc_worker;
mod jsonl;
mod serve;
mod worker;

use anyhow::{Context, Result, bail};
use burn::tensor::Device;
use gigaam_rs::{
    GigaAm, audio,
    model_registry::{CacheOptions, resolve_model_path},
};
use std::{path::Path, time::Instant};

#[cfg(feature = "cuda")]
const DEFAULT_DEVICE: &str = "cuda";
#[cfg(all(not(feature = "cuda"), feature = "cpu"))]
const DEFAULT_DEVICE: &str = "cpu";
#[cfg(all(not(feature = "cuda"), not(feature = "cpu"), feature = "wgpu"))]
const DEFAULT_DEVICE: &str = "wgpu";
#[cfg(all(
    not(feature = "cuda"),
    not(feature = "cpu"),
    not(feature = "wgpu"),
    feature = "flex"
))]
const DEFAULT_DEVICE: &str = "flex";
#[cfg(not(any(feature = "cuda", feature = "cpu", feature = "wgpu", feature = "flex")))]
compile_error!("gigaam-rs requires a backend feature: cuda (default), cpu, wgpu, or flex");

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|arg| arg == "--ipc-stdio") {
        return ipc_worker::run(args.into_iter().skip(2)).map_err(anyhow::Error::msg);
    }
    if args.len() >= 3 && args[1] == "inspect-config" {
        let path = Path::new(&args[2]);
        let configuration = if args.iter().any(|value| value == "--raw") {
            gigaam_rs::checkpoint_config::read_checkpoint_config(path)?
        } else {
            gigaam_rs::inspect_native_manifest(path)?
        };
        println!("{}", serde_json::to_string_pretty(&configuration)?);
        return Ok(());
    }
    if args.len() >= 3 && args[1] == "inspect-checkpoint" {
        let tensors = gigaam_rs::weights::inspect_checkpoint(Path::new(&args[2]))?;
        let count = tensors.len();
        let mut parameters: u64 = 0;
        for item in &tensors {
            let size = item
                .shape
                .iter()
                .try_fold(1_u64, |acc, x| acc.checked_mul(*x as u64))
                .context("checkpoint tensor dimensions overflow")?;
            parameters = parameters
                .checked_add(size)
                .context("checkpoint parameter count overflow")?;
        }
        println!("tensors={count} scalar_values={parameters}");
        let show_all = args.iter().any(|s| s == "--all");
        for item in tensors
            .iter()
            .filter(|item| {
                show_all
                    || item.name.contains("layers.0.")
                    || item.name.contains("head.")
                    || item.name.contains("subsampling.")
            })
            .take(if show_all { usize::MAX } else { 60 })
        {
            println!("{} {:?} {}", item.name, item.shape, item.dtype);
        }
        println!(
            "Note: checkpoint tensor geometry does not uniquely determine all config fields; use an explicit matching config.json."
        );
        return Ok(());
    }
    if args.len() == 3 && args[1] == "probe-audio" {
        let samples = audio::load_audio_16k(Path::new(&args[2]))?;
        let pieces = audio::speech_chunks(&samples, 24 * audio::SAMPLE_RATE as usize);
        println!(
            "sample_rate={} samples={} duration={:.3} chunks={}",
            audio::SAMPLE_RATE,
            samples.len(),
            samples.len() as f64 / audio::SAMPLE_RATE as f64,
            pieces.len()
        );
        for (i, chunk) in pieces.iter().enumerate() {
            let feat = audio::log_mel(chunk, 64)?;
            println!(
                "chunk={i} samples={} mel_shape=[{},{}] finite={}",
                chunk.len(),
                feat.n_mels,
                feat.frames,
                feat.values.iter().all(|x| x.is_finite())
            );
        }
        return Ok(());
    }
    if (args.len() < 4
        && !(args.get(1).is_some_and(|arg| arg == "worker")
            || (args.len() >= 3 && args.get(1).is_some_and(|arg| arg == "serve"))))
        || ![
            "transcribe",
            "serve",
            "worker",
            "transcribe-batch",
            "parity",
            "parity-encoder",
            "embed",
            "emotion",
        ]
        .contains(&args[1].as_str())
    {
        eprintln!(
            "       gigaam-rs serve <model_dir> [--device cuda|cpu|wgpu|flex] (JSONL stdin/stdout)"
        );
        eprintln!(
            "       gigaam-rs worker [--device cuda|cpu|wgpu|flex] [--model-cache dir] [--batch-size 16]"
        );
        eprintln!(
            "Usage: gigaam-rs transcribe <model_dir> <audio.wav> [--device cuda|cpu|wgpu|flex]"
        );
        eprintln!("       gigaam-rs probe-audio <audio.wav>");
        eprintln!("       gigaam-rs inspect-checkpoint <model.ckpt|model.safetensors> [--all]");
        eprintln!("       gigaam-rs inspect-config <model.ckpt> [--raw]");
        eprintln!("       gigaam-rs parity <ctc_model_dir> <audio.wav> <out_dir>");
        eprintln!("       gigaam-rs embed <ssl_model_dir> <audio.wav> <out_file.f32>");
        eprintln!("       gigaam-rs emotion <emo_model_dir> <audio.wav>");
        eprintln!("       gigaam-rs parity-encoder <ssl_model_dir> <audio.wav> <out_dir>");
        eprintln!("       gigaam-rs transcribe <model_dir> <audio.wav> --word-timestamps");
        eprintln!("       gigaam-rs transcribe <model_dir> <audio.wav> --segments-json <vad.json>");
        eprintln!(
            "       gigaam-rs transcribe <model_dir> <audio.wav> --segments-json <vad.json> --group-vad-python"
        );
        eprintln!(
            "       gigaam-rs transcribe-batch <model_dir> <audio_paths.json> [--device cuda|cpu|wgpu|flex]"
        );
        eprintln!(
            "       gigaam-rs transcribe <model-name|model-path> <audio> --model-cache <dir> [--download-model] [--python-audio]"
        );
        eprintln!("       --download-model requires compiling with --features model-download");
        eprintln!(
            "       --python-audio invokes installed FFmpeg and matches Python's mono PCM16 frontend"
        );
        eprintln!("       gigaam-rs transcribe <model_dir> <audio.wav> --profile");
        std::process::exit(2);
    }
    let selected = args
        .windows(2)
        .find(|x| x[0] == "--device")
        .map(|x| x[1].as_str())
        .unwrap_or(DEFAULT_DEVICE);
    let mut gpu_ids = args.iter().enumerate().filter(|(_, arg)| *arg == "--gpu-id");
    let gpu_id = gpu_ids.next().map(|(index, _)| args.get(index + 1).context("missing --gpu-id value")).transpose()?;
    anyhow::ensure!(gpu_ids.next().is_none(), "duplicate --gpu-id");
    let device = if let Some(raw) = gpu_id {
        #[cfg(any(feature = "cuda", feature = "wgpu"))]
        { gpu_device_resolver::resolve_burn(selected.parse()?, raw.parse()?)?.device }
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        { let _ = raw; bail!("physical GPU selection requires a compiled GPU backend") }
    } else { match selected {
        "cpu" => {
            #[cfg(feature = "cpu")]
            {
                Device::cpu()
            }
            #[cfg(not(feature = "cpu"))]
            {
                bail!(
                    "CubeCL CPU backend not enabled; build with --no-default-features --features cpu"
                )
            }
        }
        "flex" => {
            #[cfg(feature = "flex")]
            {
                Device::flex()
            }
            #[cfg(not(feature = "flex"))]
            {
                bail!("Flex fallback not enabled; build with --no-default-features --features flex")
            }
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Device::cuda(0)
            }
            #[cfg(not(feature = "cuda"))]
            {
                bail!("build with --features cuda")
            }
        }
        "wgpu" => {
            #[cfg(feature = "wgpu")]
            {
                Device::wgpu(Default::default())
            }
            #[cfg(not(feature = "wgpu"))]
            {
                bail!("build with --features wgpu")
            }
        }
        _ => bail!("unknown backend: {selected}"),
    }};
    let mut model_cache = CacheOptions::default();
    if let Some(index) = args.iter().position(|arg| arg == "--model-cache") {
        model_cache.directory = args
            .get(index + 1)
            .map(std::path::PathBuf::from)
            .context("--model-cache requires a directory")?;
    }
    model_cache.download_if_missing = args.iter().any(|arg| arg == "--download-model");
    let python_audio = args.iter().any(|arg| arg == "--python-audio");
    if args[1] == "worker" {
        let batch_size = args
            .iter()
            .position(|arg| arg == "--batch-size")
            .map(|index| {
                args.get(index + 1)
                    .context("--batch-size requires an integer")?
                    .parse::<usize>()
                    .context("invalid --batch-size")
            })
            .transpose()?
            .unwrap_or(16);
        return worker::run(device, model_cache, python_audio, batch_size);
    }
    let model_path = resolve_model_path(&args[2], &model_cache)?;
    let model_start = Instant::now();
    let model = GigaAm::load(&model_path, device).context("loading GigaAM weights")?;
    let model_load_seconds = model_start.elapsed().as_secs_f64();
    if args.iter().any(|arg| arg == "--profile") {
        eprintln!("[profile-stage] model_load_s={model_load_seconds:.6}");
    }
    if args[1] == "serve" {
        let batch_size = args
            .iter()
            .position(|x| x == "--batch-size")
            .map(|index| {
                args.get(index + 1)
                    .context("--batch-size requires an integer")?
                    .parse::<usize>()
                    .context("invalid --batch-size")
            })
            .transpose()?
            .unwrap_or(16);
        let service =
            gigaam_rs::service::GigaAmService::from_loaded(model).with_batch_size(batch_size)?;
        return serve::run(&service, python_audio);
    }
    if args[1] == "transcribe-batch" {
        let paths: Vec<String> = serde_json::from_slice(
            &std::fs::read(&args[3])
                .with_context(|| format!("reading audio path list {}", args[3]))?,
        )
        .context("transcribe-batch expects a JSON array of WAV paths")?;
        let recordings = paths
            .iter()
            .enumerate()
            .map(|(index, path)| {
                if python_audio {
                    audio::load_audio_ffmpeg_16k(Path::new(path))
                } else {
                    audio::load_audio_16k(Path::new(path))
                }
                .with_context(|| format!("loading batch recording {index}: {path}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let results = model.transcribe_batch_16k(&recordings)?;
        let outputs: Vec<_> = paths
            .iter()
            .zip(results)
            .map(|(path, result)| serde_json::json!({"file": path, "text": result.text}))
            .collect();
        println!("{}", serde_json::to_string_pretty(&outputs)?);
        return Ok(());
    }
    let audio_start = Instant::now();
    let samples = if python_audio {
        audio::load_audio_ffmpeg_16k(Path::new(&args[3]))?
    } else {
        audio::load_audio_16k(Path::new(&args[3]))?
    };
    let audio_decode_seconds = audio_start.elapsed().as_secs_f64();
    if args.iter().any(|arg| arg == "--profile") {
        eprintln!("[profile-stage] audio_decode_s={audio_decode_seconds:.6}");
    }
    if args[1] == "emotion" {
        let probs = model.emotion_probs_16k(&samples)?;
        for (label, prob) in probs {
            println!("{label}: {prob:.6}");
        }
        return Ok(());
    }
    if args[1] == "parity" {
        if args.len() < 5 {
            bail!("parity requires <out_dir>")
        }
        let out = Path::new(&args[4]);
        std::fs::create_dir_all(out)?;
        let features = model.extract_features_16k(&samples)?;
        let (logits, time) = model.infer_logits_16k(&samples)?;
        let mel: Vec<u8> = features
            .values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let values: Vec<u8> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
        std::fs::write(out.join("mel.f32"), mel)?;
        std::fs::write(out.join("logits.f32"), values)?;
        println!("parity frames={time} output={}", out.display());
        return Ok(());
    }
    if args[1] == "parity-encoder" {
        if args.len() < 5 {
            bail!("parity-encoder requires <out_dir>")
        }
        let out = Path::new(&args[4]);
        std::fs::create_dir_all(out)?;
        let features = model.extract_features_16k(&samples)?;
        let (encoded, frames, channels) = model.infer_encoder_16k(&samples)?;
        std::fs::write(
            out.join("mel.f32"),
            features
                .values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<u8>>(),
        )?;
        std::fs::write(
            out.join("encoder.f32"),
            encoded
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<u8>>(),
        )?;
        println!(
            "mel=[{},{}] encoder=[{frames},{channels}]",
            model.n_mels(),
            features.frames
        );
        return Ok(());
    }
    if args[1] == "embed" {
        if args.len() < 5 {
            bail!("embed requires <out_file.f32>")
        }
        let (values, frames, channels) = model.infer_embeddings_16k(&samples)?;
        std::fs::write(
            &args[4],
            values
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<u8>>(),
        )?;
        println!("embeddings shape=[{frames},{channels}] file={}", args[4]);
        return Ok(());
    }
    let segment_file = args.iter().position(|arg| arg == "--segments-json");
    let external_regions = if let Some(index) = segment_file {
        let path = args
            .get(index + 1)
            .context("--segments-json requires a JSON file path")?;
        let intervals: Vec<audio::SpeechRegionSeconds> = serde_json::from_slice(
            &std::fs::read(path).with_context(|| format!("reading VAD file {}", path))?,
        )
        .context("expected JSON array of {start, end} intervals in seconds")?;
        Some(
            intervals
                .into_iter()
                .map(|interval| interval.into_samples(samples.len()))
                .collect::<Result<Vec<_>>>()?,
        )
    } else {
        None
    };
    let group_vad = args.iter().any(|arg| arg == "--group-vad-python");
    if group_vad && external_regions.is_none() {
        bail!("--group-vad-python requires --segments-json");
    }
    let inference_start = Instant::now();
    if args.iter().any(|arg| arg == "--word-timestamps") {
        let chunks = if group_vad {
            model.transcribe_grouped_vad_with_timestamps_16k(
                &samples,
                external_regions.as_deref().unwrap_or_default(),
                audio::VadGrouping::default(),
            )?
        } else if let Some(regions) = &external_regions {
            model.transcribe_regions_with_timestamps_16k(&samples, regions)?
        } else {
            model.transcribe_long_with_timestamps_16k(&samples)?
        };
        for (i, segment) in chunks.iter().enumerate() {
            println!(
                "[{i}] [{:.3}-{:.3}] {}",
                segment.start, segment.end, segment.transcription.text
            );
            for word in &segment.words {
                println!("  [{:.3}-{:.3}] {}", word.start, word.end, word.text);
            }
        }
    } else {
        let chunks = if group_vad {
            model.transcribe_grouped_vad_16k(
                &samples,
                external_regions.as_deref().unwrap_or_default(),
                audio::VadGrouping::default(),
            )?
        } else if let Some(regions) = &external_regions {
            model.transcribe_regions_16k(&samples, regions)?
        } else {
            model.transcribe_long_16k(&samples)?
        };
        for (i, segment) in chunks.iter().enumerate() {
            println!("[{i}] {}", segment.text);
        }
    }
    if args.iter().any(|arg| arg == "--profile") {
        let inference_seconds = inference_start.elapsed().as_secs_f64();
        let audio_seconds = samples.len() as f64 / audio::SAMPLE_RATE as f64;
        eprintln!(
            "[profile] model_load_s={model_load_seconds:.6} audio_decode_s={audio_decode_seconds:.6} transcribe_s={inference_seconds:.6} audio_s={audio_seconds:.3} rtf={:.6}",
            inference_seconds / audio_seconds.max(f64::EPSILON)
        );
    }
    Ok(())
}
