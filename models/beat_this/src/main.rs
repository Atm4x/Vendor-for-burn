use beat_this_rs::{audio, checkpoint::Checkpoint, model::BeatThisModel, postprocess};
use burn::tensor::Device;
use std::{env, fs, path::PathBuf, time::Instant};

#[cfg(any(feature = "flex", feature = "cuda"))]
mod worker;

fn main() {
    if let Err(err) = run() {
        eprintln!("beat-this-rs: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    if env::args().nth(1).as_deref() == Some("--ipc-stdio") {
        #[cfg(any(feature = "flex", feature = "cuda"))]
        return worker::run(env::args().skip(2));
        #[cfg(not(any(feature = "flex", feature = "cuda")))]
        return Err("the Beat This! worker requires the flex or cuda build".into());
    }
    let mut checkpoint = None;
    let mut input = None;
    let mut output = None;
    let mut backend = "flex".to_owned();
    let mut gpu_id = None;
    let mut limit_seconds = None;
    let mut dump_logits = None;
    let mut spect_json = None;
    let mut save_spect_json = None;
    let mut args = env::args().skip(1);
    while let Some(option) = args.next() {
        match option.as_str() {
            "--checkpoint" => checkpoint = args.next(),
            "--input" => input = args.next(),
            "--output" => output = args.next(),
            "--device" => backend = args.next().ok_or("missing --device value")?,
            "--gpu-id" if gpu_id.is_none() => gpu_id = Some(args.next().ok_or("missing --gpu-id value")?),
            "--limit-seconds" => {
                limit_seconds = Some(
                    args.next()
                        .ok_or("missing --limit-seconds value")?
                        .parse::<f64>()
                        .map_err(|e| e.to_string())?,
                )
            }
            "--logits-json" => dump_logits = args.next(),
            "--spect-json" => spect_json = args.next(),
            "--save-spect-json" => save_spect_json = args.next(),
            "--help" | "-h" => {
                println!(
                    "beat-this-rs — native Beat This! inference\n\nUsage: beat-this-rs --checkpoint MODEL.ckpt --input AUDIO [options]\n\nOptions:\n  --output FILE.beats        TSV timestamps and beat numbers (default: AUDIO.beats)\n  --device flex|cpu|cuda    Burn backend (must be compiled with the matching feature)\n  --gpu-id PCI_OR_LUID      Select a physical CUDA GPU (no fallback)\n  --limit-seconds SECONDS   Analyze an initial excerpt after resampling\n  --logits-json FILE        Write beat/downbeat logits as JSON\n  --spect-json FILE         Use a [frames][128] log-mel JSON instead of decoding audio\n  --save-spect-json FILE    Dump calculated log-mel features as JSON\n  -h, --help                Show this help\n\nResampler: BEAT_THIS_RESAMPLER=soxr|rubato|auto (default: auto).\nSoXR gives best parity with PyTorch; Rubato fallback may change predictions."
                );
                return Ok(());
            }
            _ => return Err(format!("unknown argument: {option}")),
        }
    }
    let checkpoint = checkpoint.ok_or("missing --checkpoint")?;
    let input = input
        .or_else(|| spect_json.clone())
        .ok_or("missing --input or --spect-json")?;
    let device = select_device(&backend, gpu_id.as_deref())?.0;
    let begin = Instant::now();
    let checkpoint = Checkpoint::open(&checkpoint)?;
    let model = BeatThisModel::from_checkpoint(&checkpoint, &device)?;
    eprintln!(
        "loaded checkpoint: {} tensors, transformer dim {}, {:?}",
        model.parameter_tensors,
        model.transformer_dim,
        begin.elapsed()
    );
    let spect: Vec<[f32; 128]> = if let Some(spect_path) = spect_json {
        let bytes = fs::read(spect_path).map_err(|e| e.to_string())?;
        let rows: Vec<Vec<f32>> =
            serde_json::from_slice(&bytes).map_err(|e| format!("invalid --spect-json: {e}"))?;
        rows.into_iter()
            .map(|row| {
                row.try_into()
                    .map_err(|row: Vec<f32>| format!("expected 128 mel bins, got {}", row.len()))
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        let audio = audio::decode(&input)?;
        let mut pcm = audio::resample_mono(&audio.pcm, audio.sample_rate)?;
        if let Some(seconds) = limit_seconds {
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("--limit-seconds must be positive".into());
            }
            pcm.truncate(((seconds * 22050.0) as usize).min(pcm.len()));
        }
        audio::log_mel(&pcm)?
    };
    eprintln!(
        "decoded {} frames at 50 fps, {:?}",
        spect.len(),
        begin.elapsed()
    );
    if let Some(path) = save_spect_json {
        let rows: Vec<Vec<f32>> = spect.iter().map(|r| r.to_vec()).collect();
        fs::write(path, serde_json::to_vec(&rows).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    }
    let logits = beat_this_rs::predict_logits(&model, &spect)?;
    if let Some(path) = dump_logits {
        let json = serde_json::to_vec_pretty(&logits).map_err(|e| e.to_string())?;
        fs::write(path, json).map_err(|e| e.to_string())?;
    }
    let times = postprocess::postprocess(&logits.beat, &logits.downbeat);
    let path = output
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&input).with_extension("beats"));
    fs::write(&path, beat_this_rs::export_beats_tsv(&times)).map_err(|e| e.to_string())?;
    println!(
        "beats={} downbeats={} frames={} elapsed={:?} saved={}",
        times.beats.len(),
        times.downbeats.len(),
        spect.len(),
        begin.elapsed(),
        path.display()
    );
    Ok(())
}

fn select_device(backend: &str, gpu_id: Option<&str>) -> Result<(Device, Option<String>), String> {
    if let Some(raw) = gpu_id {
        if backend != "cuda" { return Err("--gpu-id requires the cuda backend".into()); }
        #[cfg(feature = "cuda")]
        {
            let id: gpu_device_resolver::GpuId = raw.parse().map_err(|e: gpu_device_resolver::ResolveError| e.to_string())?;
            let resolved = gpu_device_resolver::resolve_burn(gpu_device_resolver::Backend::Cuda, id).map_err(|e| e.to_string())?;
            return Ok((resolved.device, Some(id.to_string())));
        }
        #[cfg(not(feature = "cuda"))]
        { let _ = raw; return Err("cuda is not enabled in this build".into()); }
    }
    let device = match backend {
        #[cfg(feature = "flex")]
        "flex" => Device::flex(),
        #[cfg(feature = "cpu")]
        "cpu" => Device::cpu(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        other => return Err(format!("backend '{other}' is not enabled in this build")),
    };
    Ok((device, None))
}

#[cfg(test)]
mod device_tests {
    use super::select_device;

    #[test]
    fn cpu_rejects_physical_gpu_id() {
        for backend in ["flex", "cpu"] {
            assert!(select_device(backend, Some("pci:0000:01:00.0")).is_err());
        }
    }

    #[test]
    fn malformed_gpu_id_is_rejected() {
        assert!(select_device("cuda", Some("not-a-gpu-id")).is_err());
    }
}
