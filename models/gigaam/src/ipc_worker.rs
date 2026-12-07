use native_worker_ipc::runtime::RuntimeOptions;
use base64::{Engine, engine::general_purpose::STANDARD};
use burn::tensor::Device;
use gigaam_rs::{
    AsrOptions, ModelKind, worker_trace as trace,
    zapformer::{HeadSelection, StreamPacket, StreamTranscription, ZapformerStream, language::LanguageTag},
    audio::{self, SpeechRegionSeconds},
    model_registry::{known_models, is_zapformer_model},
    service::{GigaAmService, Segmentation, TranscribeOptions},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
};
use uuid::Uuid;

struct TracedReplyWriter<'a, W> {
    inner: &'a mut W,
    writes: usize,
}

impl<W: Write> TracedReplyWriter<'_, W> {
    fn before(&self) {
        if self.writes == 0 { trace::stage("ipc.first_sink_write.begin"); }
        trace::output_index("ipc.sink_write.begin", self.writes);
    }

    fn after(&mut self, success: bool) {
        if self.writes == 0 && success { trace::stage("ipc.first_sink_write.end"); }
        if success { trace::output_index("ipc.sink_write.end", self.writes); }
        self.writes += 1;
    }
}

impl<W: Write> Write for TracedReplyWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.before();
        let result = self.inner.write(bytes);
        self.after(result.is_ok());
        result
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.before();
        let result = self.inner.write_all(bytes);
        self.after(result.is_ok());
        result
    }

    fn flush(&mut self) -> io::Result<()> { self.inner.flush() }
}

const PROTOCOL_VERSION: u32 = 1;
const MAX_FRAME: usize = 1024 * 1024;
const MAX_SOURCE: u64 = 64 * 1024 * 1024;
const MAX_STREAM_PACKET: u64 = 4 * 16000 * 10;
const INLINE_PCM_TRANSPORT: &str = "pcm_i16le_base64_v1";
const MAX_STREAM_SAMPLES: usize = 16000 * 60 * 5;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    version: u32,
    id: Uuid,
    command: String,
    payload: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Load {
    model_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Infer {
    gigaam_version: u32,
    kind: String,
    input: Snapshot,
    #[serde(default)]
    word_timestamps: bool,
    #[serde(default)]
    segments: Option<Vec<SpeechRegionSeconds>>,
    #[serde(default = "default_group_vad")]
    group_vad: bool,
    #[serde(default)]
    head: Option<HeadSelection>,
    #[serde(default)]
    language: Option<LanguageTag>,
}

fn default_group_vad() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    file_name: String,
    size_bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamStart {
    gigaam_version: u32,
    future_context_ms: Option<usize>,
    #[serde(default)]
    language: Option<LanguageTag>,
    #[serde(default)]
    word_timestamps: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamPush {
    stream_id: Uuid,
    packet_index: u64,
    input: StreamInput,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StreamInput {
    Inline(InlinePcm),
    Snapshot(Snapshot),
}

impl StreamInput {
    fn resolve(self, read_snapshot: impl FnOnce(Snapshot) -> Result<Vec<f32>, String>) -> Result<Vec<f32>, String> {
        match self {
            Self::Inline(input) => {
                trace::stage("stream_push.inline_pcm.begin");
                let pcm = input.decode()?;
                trace::stage("stream_push.inline_pcm.end");
                Ok(pcm)
            }
            Self::Snapshot(input) => read_snapshot(input),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InlinePcm {
    sample_count: usize,
    pcm_i16le_base64: String,
}

impl InlinePcm {
    fn decode(self) -> Result<Vec<f32>, String> {
        let expected = self.sample_count.checked_mul(2)
            .filter(|&n| n >= 2 && n <= MAX_STREAM_PACKET as usize / 2)
            .ok_or("invalid inline PCM sample count")?;
        if self.pcm_i16le_base64.len() != expected.div_ceil(3) * 4 {
            return Err("invalid inline PCM frame length".into());
        }
        let decoded = STANDARD.decode(self.pcm_i16le_base64)
            .map_err(|_| "invalid inline PCM encoding")?;
        if decoded.len() != expected {
            return Err("inline PCM sample count does not match".into());
        }
        Ok(decoded.chunks_exact(2)
            .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
            .collect())
    }
}

#[cfg(test)]
mod inline_pcm_tests {
    use super::*;

    #[test]
    fn inline_pcm_is_bit_exact_for_every_i16() {
        let bytes: Vec<_> = (i16::MIN..=i16::MAX).flat_map(i16::to_le_bytes).collect();
        let pcm = InlinePcm { sample_count: 65_536, pcm_i16le_base64: STANDARD.encode(bytes) }.decode().unwrap();
        assert_eq!(pcm.len(), 65_536);
        for (sample, expected) in pcm.into_iter().zip(i16::MIN..=i16::MAX) {
            assert_eq!(sample.to_bits(), (f32::from(expected) / 32768.0).to_bits());
        }
    }

    #[test]
    fn blocked_snapshot_open_cannot_block_inline_pcm() {
        use std::{sync::mpsc, time::Duration};

        let expected = vec![-1.0, 0.0, f32::from(i16::MAX) / 32768.0];
        let (entered_tx, entered_rx) = mpsc::sync_channel(0);
        let (open_tx, open_rx) = mpsc::sync_channel(0);
        let (legacy_tx, legacy_rx) = mpsc::sync_channel(1);
        let worker_expected = expected.clone();
        let legacy = std::thread::spawn(move || {
            let input = StreamInput::Snapshot(Snapshot { file_name: "test.f32".into(), size_bytes: 12, sha256: String::new() });
            let result = input.resolve(|_| {
                entered_tx.send(()).unwrap();
                open_rx.recv().unwrap();
                Ok(worker_expected)
            });
            legacy_tx.send(result).unwrap();
        });
        entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let inline = StreamInput::Inline(InlinePcm {
            sample_count: 3,
            pcm_i16le_base64: STANDARD.encode([0, 128, 0, 0, 255, 127]),
        }).resolve(|_| panic!("inline must not call the file adapter")).unwrap();
        assert_eq!(inline, expected);
        assert!(matches!(legacy_rx.recv_timeout(Duration::from_millis(30)), Err(mpsc::RecvTimeoutError::Timeout)));
        open_tx.send(()).unwrap();
        assert_eq!(legacy_rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap(), expected);
        legacy.join().unwrap();
    }

    #[test]
    fn inline_pcm_rejects_bad_size_encoding_and_mixed_input() {
        let frame = |sample_count, encoded: &str| InlinePcm { sample_count, pcm_i16le_base64: encoded.into() };
        for bad in [frame(0, ""), frame(160_001, ""), frame(usize::MAX, ""), frame(1, "X"), frame(1, "!!!!!==="), frame(2, "AAA=")] {
            assert!(bad.decode().is_err());
        }
        let mixed = json!({"sample_count":1,"pcm_i16le_base64":"AAA=","file_name":"ignored.f32","size_bytes":4,"sha256":"ignored"});
        assert!(serde_json::from_value::<StreamInput>(mixed).is_err());
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamFinish {
    stream_id: Uuid,
    packet_index: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamCancel {
    stream_id: Uuid,
}

struct ActiveStream {
    id: Uuid,
    next_packet: u64,
    samples: usize,
    state: ZapformerStream,
}

fn stream_transcription(value: StreamTranscription) -> Value {
    json!({"text":value.text,"token_ids":value.token_ids,"frames":value.frames,
        "words":value.words.map(|words| words.into_iter().map(gigaam_rs::service::WordResult::from).collect::<Vec<_>>())})
}

fn stream_reply(id: Uuid, index: u64, samples: usize, frames: usize, finished: bool, packet: StreamPacket) -> Value {
    let heads = match packet {
        StreamPacket::Single(value) => json!({"single":stream_transcription(value)}),
        StreamPacket::Dual { raw,e2e } => json!({"raw":stream_transcription(raw),"e2e":stream_transcription(e2e)}),
    };
    json!({"gigaam_version":PROTOCOL_VERSION,"stream_id":id,"packet_index":index,
        "accepted_samples":samples,"encoded_frames":frames,"finished":finished,"heads":heads})
}

struct Worker {
    model_id: String,
    model_name: String,
    model_kind: ModelKind,
    weights: WeightsSource,
    input_dir: PathBuf,
    output_dir: Option<PathBuf>,
    backend: String,
    gpu_id: Option<String>,
    variant: &'static str,
    device: Device,
    model: Option<GigaAmService>,
    warm: bool,
    stream: Option<ActiveStream>,
}

enum WeightsSource {
    Directory(PathBuf),
    Explicit {
        checkpoint: PathBuf,
        config: Option<PathBuf>,
        tokenizer: Option<PathBuf>,
        raw_tokenizer: Option<PathBuf>,
        e2e_tokenizer: Option<PathBuf>,
    },
}

impl Worker {
    fn command(&mut self, request: &Request) -> Result<Value, String> {
        if !matches!(request.command.as_str(), "load" | "infer" | "stream_start" | "stream_push" | "stream_finish" | "stream_cancel") && request.payload != json!({}) {
            return Err("unexpected command payload".into());
        }
        match request.command.as_str() {
            "capabilities" => Ok(json!({
                "model_id": self.model_id,
                "backends": [self.backend],
                "gigaam_contract_version": PROTOCOL_VERSION,
                "gigaam_capability": {
                    "formats": ["wav", "flac"],
                    "max_source_bytes": MAX_SOURCE,
                    "kind": self.infer_kind(),
                    "external_vad": true,
                    "streaming": if self.stream_supported() { json!({"pcm_format":"f32le", "sample_rate_hz":16000, "channels":1, "max_packet_bytes":MAX_STREAM_PACKET, "max_utterance_samples":MAX_STREAM_SAMPLES, "max_active_streams":1, "packet_transport":INLINE_PCM_TRANSPORT}) } else { Value::Null },
                },
            })),
            "load" => {
                let load: Load = serde_json::from_value(request.payload.clone())
                    .map_err(|error| error.to_string())?;
                if self.model.is_some() || load.model_id != self.model_id {
                    return Err("model does not match the package or is already loaded".into());
                }
                trace::stage("load.checkpoint.begin");
                let service = match &self.weights {
                    WeightsSource::Directory(dir) => {
                        let file = self.checkpoint(dir)?;
                        GigaAmService::load(&file, self.device.clone())
                    }
                    WeightsSource::Explicit { checkpoint, config, tokenizer, raw_tokenizer, e2e_tokenizer } => {
                        let files = gigaam_rs::CheckpointFiles {
                            config: config.as_deref(),
                            model_name: Some(&self.model_name),
                            tokenizers: gigaam_rs::TokenizerFiles {
                                single: tokenizer.as_deref(),
                                raw: raw_tokenizer.as_deref(),
                                e2e: e2e_tokenizer.as_deref(),
                            },
                        };
                        gigaam_rs::GigaAm::load_files(checkpoint, self.device.clone(), files)
                            .map(GigaAmService::from_loaded)
                    }
                }.map_err(|error| format!("{error:#}"))?;
                trace::stage("load.checkpoint.end");
                if service.status().model_kind != self.model_kind {
                    return Err("checkpoint model family differs from package model_id".into());
                }
                if service.is_zapformer() != is_zapformer_model(&self.model_name) {
                    return Err("checkpoint encoder architecture differs from package model_id".into());
                }
                self.model = Some(service);
                self.warm = false;
                Ok(json!({"loaded": true}))
            }
            "warmup" => {
                let service = self.model.as_ref().ok_or("model is not loaded")?;
                let pcm = vec![0.0_f32; audio::SAMPLE_RATE as usize];
                trace::stage("warmup.model.begin");
                if self.model_kind.is_ctc() || self.model_kind.is_rnnt() {
                    service.transcribe_short_16k(&pcm, false)
                        .map_err(|error| format!("{error:#}"))?;
                } else if self.model_kind.is_ssl() {
                    let embedding = service.embed_16k(&pcm)
                        .map_err(|error| format!("{error:#}"))?;
                    if embedding.data.is_empty() || embedding.data.iter().any(|x| !x.is_finite()) {
                        return Err("model warmup produced invalid embeddings".into());
                    }
                } else {
                    let probabilities = service.emotions_dict_16k(&pcm)
                        .map_err(|error| format!("{error:#}"))?;
                    if probabilities.is_empty() || probabilities.values().any(|x| !x.is_finite()) {
                        return Err("model warmup produced invalid probabilities".into());
                    }
                }
                trace::stage("warmup.model.end");
                self.warm = true;
                Ok(json!({"warm": true}))
            }
            "status" => Ok(json!({
                "phase": if self.warm { "ready" } else if self.model.is_some() { "loaded" } else { "started" },
                "model_id": self.model_id,
                "backend": self.backend,
                "gpu_id": self.gpu_id,
                "variant": self.variant,
                "active_stream": self.stream.as_ref().map(|s| s.id),
            })),
            "infer" => self.infer(request),
            "stream_start" => self.stream_start(request),
            "stream_push" => self.stream_push(request),
            "stream_finish" => self.stream_finish(request),
            "stream_cancel" => {
                let payload: StreamCancel = serde_json::from_value(request.payload.clone()).map_err(|e|e.to_string())?;
                self.require_stream(payload.stream_id, None)?;
                self.stream = None;
                Ok(json!({"cancelled":true}))
            },
            "unload" | "shutdown" => {
                self.stream = None;
                self.model = None;
                self.warm = false;
                Ok(json!({}))
            }
            _ => Err("unknown worker command".into()),
        }
    }

    fn stream_supported(&self) -> bool {
        is_zapformer_model(&self.model_name) && (self.model_kind.is_ctc() || self.model_kind.is_rnnt())
    }

    fn stream_start(&mut self, request: &Request) -> Result<Value, String> {
        let payload: StreamStart = serde_json::from_value(request.payload.clone()).map_err(|e|e.to_string())?;
        if payload.gigaam_version != PROTOCOL_VERSION || !self.stream_supported() {
            return Err("unsupported GigaAM streaming version or model".into());
        }
        if self.stream.is_some() { return Err("an utterance stream is already active".into()); }
        let service = self.model.as_ref().filter(|_|self.warm).ok_or("model is not ready")?;
        trace::stage("stream_start.state.begin");
        let state = service.start_stream(payload.future_context_ms,payload.language.as_ref(),payload.word_timestamps).map_err(|e|format!("{e:#}"))?;
        trace::stage("stream_start.state.end");
        self.stream = Some(ActiveStream { id:request.id,next_packet:0,samples:0,state });
        Ok(json!({"stream_id":request.id,"next_packet_index":0}))
    }

    fn require_stream(&self, id: Uuid, index: Option<u64>) -> Result<&ActiveStream, String> {
        let state = self.stream.as_ref().filter(|s|s.id==id).ok_or("unknown or inactive stream")?;
        if index.is_some_and(|i|i!=state.next_packet) { return Err("unexpected stream packet index".into()); }
        Ok(state)
    }

    fn stream_push(&mut self, request: &Request) -> Result<Value, String> {
        let payload: StreamPush = serde_json::from_value(request.payload.clone()).map_err(|e|e.to_string())?;
        trace::stage("stream_push.state.validate.begin");
        let previous = self.require_stream(payload.stream_id,Some(payload.packet_index))?.samples;
        trace::stage("stream_push.state.validate.end");
        let pcm = payload.input.resolve(|input| {
            let (bytes, _) = read_snapshot_format(&self.input_dir, &input, &["f32"], MAX_STREAM_PACKET)?;
            if bytes.len() % 4 != 0 { return Err("PCM snapshot is not aligned to float32".into()); }
            trace::stage("stream_push.pcm_decode.begin");
            let pcm: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            if pcm.iter().any(|v| !v.is_finite()) { return Err("PCM snapshot contains nonfinite samples".into()); }
            trace::stage("stream_push.pcm_decode.end");
            Ok(pcm)
        }).inspect_err(|_| worker_diagnostic("stream_input_failed"))?;
        let samples = previous.checked_add(pcm.len()).filter(|&n|n<=MAX_STREAM_SAMPLES).ok_or("utterance sample limit exceeded")?;
        let state = self.stream.as_mut().unwrap();
        trace::stage("stream_push.model.begin");
        worker_diagnostic("stream_decode_started");
        let result = state.state.push(&pcm,false);
        trace::stage("stream_push.model.end");
        match result {
            Ok(packet) => {
                state.samples=samples;
                state.next_packet+=1;
                trace::stage("stream_push.reply_value.begin");
                let value = stream_reply(state.id,payload.packet_index,samples,state.state.encoded_frames(),false,packet);
                trace::stage("stream_push.reply_value.end");
                Ok(value)
            }
            Err(error) => { worker_diagnostic("stream_decode_failed"); self.stream=None; Err(format!("stream discarded after inference error: {error:#}")) }
        }
    }

    fn stream_finish(&mut self, request: &Request) -> Result<Value, String> {
        let payload: StreamFinish = serde_json::from_value(request.payload.clone()).map_err(|e|e.to_string())?;
        self.require_stream(payload.stream_id,Some(payload.packet_index))?;
        let mut state=self.stream.take().unwrap();
        worker_diagnostic("stream_decode_started");
        trace::stage("stream_finish.model.begin");
        let packet=state.state.flush()
            .inspect_err(|_| worker_diagnostic("stream_decode_failed"))
            .map_err(|e|format!("stream discarded after finalization error: {e:#}"))?;
        trace::stage("stream_finish.model.end");
        trace::stage("stream_finish.reply_value.begin");
        let value = stream_reply(state.id,payload.packet_index,state.samples,state.state.encoded_frames(),true,packet);
        trace::stage("stream_finish.reply_value.end");
        Ok(value)
    }

    fn infer_kind(&self) -> &'static str {
        if self.model_kind.is_ssl() { "embeddings" }
        else if self.model_kind.is_emo() { "emotion" }
        else { "asr" }
    }

    fn checkpoint(&self, directory: &Path) -> Result<PathBuf, String> {
        let candidate = directory.join(format!("{}.ckpt", self.model_name));
        if candidate.is_file() {
            require_regular_file(&candidate)?;
            return Ok(candidate);
        }
        for fallback in ["model.ckpt", "model.safetensors"] {
            let path = directory.join(fallback);
            if path.is_file() {
                require_regular_file(&path)?;
                return Ok(path);
            }
        }
        Err(format!("package model checkpoint is missing: {}.ckpt", self.model_name))
    }

    fn infer(&self, request: &Request) -> Result<Value, String> {
        let model = self.model.as_ref().filter(|_| self.warm).ok_or("model is not ready")?;
        let infer: Infer = serde_json::from_value(request.payload.clone()).map_err(|error| error.to_string())?;
        if infer.gigaam_version != PROTOCOL_VERSION || infer.kind != self.infer_kind() {
            return Err("unsupported GigaAM request version or kind".into());
        }
        let (bytes, extension) = read_snapshot(&self.input_dir, &infer.input)?;
        let valid = match extension {
            "wav" => bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE"),
            "flac" => bytes.starts_with(b"fLaC"),
            _ => false,
        };
        if !valid {
            return Err("audio bytes do not match declared WAV or FLAC format".into());
        }
        let pcm = audio::load_audio_16k_bytes(bytes, extension).map_err(|error| format!("{error:#}"))?;
        if pcm.is_empty() || pcm.iter().any(|x| !x.is_finite()) {
            return Err("decoded audio is empty or contains nonfinite samples".into());
        }
        let duration = pcm.len() as f64 / audio::SAMPLE_RATE as f64;
        match infer.kind.as_str() {
            "asr" => {
                let regions = infer.segments.map(|values| {
                    values.into_iter().map(|item| item.into_samples(pcm.len()).map_err(|e| e.to_string()))
                        .collect::<Result<Vec<_>,_>>()
                }).transpose()?;
                let segmentation = match regions.as_deref() {
                    None => Segmentation::FullRecording,
                    Some(regions) if infer.group_vad => Segmentation::GroupedSpeechRegions {
                        regions,
                        grouping: audio::VadGrouping::default(),
                    },
                    Some(regions) => Segmentation::SpeechRegions(regions),
                };
                let answer = model.transcribe_16k_with_asr(&pcm, TranscribeOptions {
                    segmentation,
                    word_timestamps: infer.word_timestamps,
                }, AsrOptions { head: infer.head, language: infer.language.as_ref() }).map_err(|error| format!("{error:#}"))?;
                Ok(json!({
                    "gigaam_version": PROTOCOL_VERSION,
                    "kind": "asr",
                    "duration_seconds": duration,
                    "sample_rate_hz": audio::SAMPLE_RATE,
                    "text": answer.text,
                    "segments": answer.segments,
                }))
            }
            "emotion" => {
                if infer.word_timestamps || infer.segments.is_some() || infer.head.is_some() || infer.language.is_some() {
                    return Err("emotion inference does not accept ASR segmentation options".into());
                }
                let probabilities = model.emotions_dict_16k(&pcm).map_err(|e| format!("{e:#}"))?;
                Ok(json!({
                    "gigaam_version": PROTOCOL_VERSION,
                    "kind": "emotion",
                    "duration_seconds": duration,
                    "sample_rate_hz": audio::SAMPLE_RATE,
                    "probabilities": probabilities,
                }))
            }
            "embeddings" => {
                if infer.word_timestamps || infer.segments.is_some() || infer.head.is_some() || infer.language.is_some() {
                    return Err("embedding inference does not accept ASR segmentation options".into());
                }
                let output_root = self.output_dir.as_ref().ok_or("embedding output directory was not configured")?;
                let embedding = model.embed_16k(&pcm).map_err(|e| format!("{e:#}"))?;
                if embedding.data.is_empty() || embedding.data.iter().any(|x| !x.is_finite()) {
                    return Err("model produced invalid embeddings".into());
                }
                let name = format!("{}.f32", request.id);
                let path = output_root.join(&name);
                let mut bytes = Vec::with_capacity(embedding.data.len() * 4);
                for value in embedding.data {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                let digest = format!("{:x}", Sha256::digest(&bytes));
                let mut target = OpenOptions::new().create_new(true).write(true).open(&path)
                    .map_err(|error| format!("cannot create output snapshot: {error}"))?;
                if let Err(error) = target.write_all(&bytes).and_then(|_| target.sync_all()) {
                    drop(target);
                    let _ = fs::remove_file(path);
                    return Err(format!("writing output snapshot: {error}"));
                }
                Ok(json!({
                    "gigaam_version": PROTOCOL_VERSION,
                    "kind": "embeddings",
                    "duration_seconds": duration,
                    "sample_rate_hz": audio::SAMPLE_RATE,
                    "frames": embedding.frames,
                    "channels": embedding.channels,
                    "output": {"file_name": name, "size_bytes": bytes.len(), "sha256": digest},
                }))
            }
            _ => Err("unsupported inference kind".into()),
        }
    }
}

fn require_regular_file(path: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.is_symlink() {
        return Err("expected a regular model or audio file".into());
    }
    Ok(())
}

fn read_snapshot<'a>(root: &Path, snapshot: &'a Snapshot) -> Result<(Vec<u8>, &'a str), String> {
    read_snapshot_format(root,snapshot,&["wav","flac"],MAX_SOURCE)
}

fn read_snapshot_format<'a>(root: &Path, snapshot: &'a Snapshot, formats: &[&str], max_bytes: u64) -> Result<(Vec<u8>, &'a str), String> {
    let name = &snapshot.file_name;
    let ext = name.rsplit_once('.').map(|(_, ext)| ext)
        .filter(|ext| formats.contains(ext))
        .ok_or("unsupported audio snapshot format")?;
    if name.len() > 128 || name.starts_with('.') ||
       !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) ||
       !(1..=max_bytes).contains(&snapshot.size_bytes) ||
       snapshot.sha256.len() != 64 || !snapshot.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid audio snapshot".into());
    }
    trace::stage("snapshot.path_check.begin");
    let path = root.join(name);
    require_regular_file(&path)?;
    if path.canonicalize().map_err(|e| e.to_string())?.parent() != Some(root) {
        return Err("audio snapshot must be inside the worker input directory".into());
    }
    trace::stage("snapshot.path_check.end");
    trace::stage("snapshot.read.begin");
    trace::stage("snapshot.open.begin");
    let file = File::open(path).map_err(|e| e.to_string())?;
    trace::stage("snapshot.open.end");
    trace::stage("snapshot.read_bytes.begin");
    let mut bytes = Vec::new();
    let mut reader = file.take(snapshot.size_bytes + 1);
    reader.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    trace::stage("snapshot.read_bytes.end");
    trace::stage("snapshot.close.begin");
    drop(reader);
    trace::stage("snapshot.close.end");
    trace::stage("snapshot.read.end");
    trace::stage("snapshot.hash.begin");
    if bytes.len() as u64 != snapshot.size_bytes ||
       format!("{:x}", Sha256::digest(&bytes)) != snapshot.sha256 {
        return Err("audio snapshot size or digest does not match".into());
    }
    trace::stage("snapshot.hash.end");
    Ok((bytes, ext))
}

fn absolute_directory(value: String) -> Result<PathBuf, String> {
    let path = PathBuf::from(value);
    if !path.is_absolute() { return Err("worker directory must be absolute".into()); }
    let meta = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
    if !meta.is_dir() || meta.is_symlink() { return Err("worker directory must be a real directory".into()); }
    path.canonicalize().map_err(|e| e.to_string())
}

fn absolute_file(value: String) -> Result<PathBuf, String> {
    let path = PathBuf::from(value);
    if !path.is_absolute() {
        return Err(format!("worker file must be absolute: {}", path.display()));
    }
    require_regular_file(&path)?;
    Ok(path)
}

fn runtime_backend(backend: &str) -> Result<(Device, &'static str), String> {
    match backend {
        "cuda" => {
            #[cfg(feature = "cuda")]
            { Ok((Device::cuda(0), "burn_cubecl_cuda_fp32")) }
            #[cfg(not(feature = "cuda"))]
            { Err("CUDA backend not enabled in this build".into()) }
        }
        "cpu" => {
            #[cfg(feature = "flex")]
            { Ok((Device::flex(), "burn_flex_cpu_fp32")) }
            #[cfg(all(not(feature = "flex"), feature = "cpu"))]
            { Ok((Device::cpu(), "burn_cubecl_cpu_fp32")) }
            #[cfg(not(any(feature = "flex", feature = "cpu")))]
            { Err("CPU backend not enabled in this build".into()) }
        }
        "wgpu" => {
            #[cfg(feature = "wgpu")]
            { Ok((Device::wgpu(Default::default()), "burn_cubecl_wgpu_fp32")) }
            #[cfg(not(feature = "wgpu"))]
            { Err("WGPU backend not enabled in this build".into()) }
        }
        _ => Err("unsupported worker backend; expected cpu, cuda or wgpu".into()),
    }
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    trace::init();
    trace::stage("worker.args.begin");
    let mut model_id = None;
    let mut model_dir = None;
    let mut checkpoint = None;
    let mut config = None;
    let mut tokenizer = None;
    let mut raw_tokenizer = None;
    let mut e2e_tokenizer = None;
    let mut runtime_dir = None;
    let mut input_dir = None;
    let mut output_dir = None;
    let mut backend = None;
    let mut gpu_id = None;
    let mut runtime_options = RuntimeOptions::default();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("missing worker launch argument")?;
        if runtime_options.accept(&flag, &value)? {
            continue;
        }
        match flag.as_str() {
            "--model-id" if model_id.is_none() => model_id = Some(value),
            "--model-dir" if model_dir.is_none() => model_dir = Some(absolute_directory(value)?),
            "--checkpoint" if checkpoint.is_none() => checkpoint = Some(absolute_file(value)?),
            "--config" if config.is_none() => config = Some(absolute_file(value)?),
            "--tokenizer" if tokenizer.is_none() => tokenizer = Some(absolute_file(value)?),
            "--raw-tokenizer" if raw_tokenizer.is_none() => raw_tokenizer = Some(absolute_file(value)?),
            "--e2e-tokenizer" if e2e_tokenizer.is_none() => e2e_tokenizer = Some(absolute_file(value)?),
            "--runtime-dir" if runtime_dir.is_none() => runtime_dir = Some(absolute_directory(value)?),
            "--input-dir" if input_dir.is_none() => input_dir = Some(absolute_directory(value)?),
            "--output-dir" if output_dir.is_none() => output_dir = Some(absolute_directory(value)?),
            "--backend" if backend.is_none() => backend = Some(value),
            "--gpu-id" if gpu_id.is_none() => gpu_id = Some(value),
            _ => return Err("unknown or duplicate worker launch argument".into()),
        }
    }
    let model_id = model_id.ok_or("missing --model-id")?;
    let model_name = model_id.strip_prefix("gigaam_").ok_or("model_id must use gigaam_ prefix")?.to_owned();
    if !known_models().iter().any(|(name,_)| *name == model_name) {
        return Err("unsupported GigaAM model_id".into());
    }
    let kind = ModelKind::from_model_name(&model_name).ok_or("unsupported GigaAM model kind")?;
    let backend = backend.ok_or("missing --backend")?;
    trace::stage("worker.args.end");
    trace::stage("worker.runtime.begin");
    runtime_options.configure(&backend)?;
    trace::stage("worker.runtime.end");
    trace::stage("worker.device.begin");
    let (mut device, variant) = runtime_backend(&backend)?;
    let gpu_id = if let Some(raw) = gpu_id {
        let id: gpu_device_resolver::GpuId = raw.parse().map_err(|e: gpu_device_resolver::ResolveError| e.to_string())?;
        device = gpu_device_resolver::resolve_burn(backend.parse().map_err(|e: gpu_device_resolver::ResolveError| e.to_string())?, id)
            .map_err(|e| e.to_string())?.device;
        Some(id.to_string())
    } else { None };
    trace::stage("worker.device.end");
    let weights = match (checkpoint, model_dir) {
        (Some(checkpoint), None) => WeightsSource::Explicit { checkpoint, config, tokenizer, raw_tokenizer, e2e_tokenizer },
        (None, Some(dir)) if [config, tokenizer, raw_tokenizer, e2e_tokenizer].iter().all(Option::is_none) => WeightsSource::Directory(dir),
        _ => return Err("pass --checkpoint with its optional artifact paths or use --model-dir by itself".into()),
    };
    let mut worker = Worker {
        model_id,
        model_name,
        model_kind: kind,
        weights,
        input_dir: input_dir.ok_or("missing --input-dir")?,
        output_dir,
        backend,
        gpu_id,
        variant,
        device,
        model: None,
        warm: false,
        stream: None,
    };
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut frame = Vec::new();
    trace::stage("worker.ready");
    worker_diagnostic("ready");
    loop {
        frame.clear();
        trace::stage("ipc.read.begin");
        let count = input.by_ref().take((MAX_FRAME + 1) as u64).read_until(b'\n', &mut frame)
            .map_err(|e| { worker_diagnostic("input_failed"); e.to_string() })?;
        trace::stage("ipc.read.end");
        if count == 0 { trace::finish(); return Ok(()); }
        if count > MAX_FRAME || frame.last() != Some(&b'\n') {
            worker_diagnostic("input_failed");
            return Err("invalid worker request frame".into());
        }
        trace::stage("ipc.request_json.begin");
        let decode_started = trace::enabled().then(std::time::Instant::now);
        let request: Request = serde_json::from_slice(&frame)
            .map_err(|e| { worker_diagnostic("input_failed"); e.to_string() })?;
        if request.version != PROTOCOL_VERSION {
            worker_diagnostic("input_failed");
            return Err("unsupported worker request version".into());
        }
        let _trace_request = decode_started.map(|started| {
            let command = match request.command.as_str() {
                "status" => "status", "capabilities" => "capabilities", "load" => "load", "warmup" => "warmup",
                "infer" => "infer", "stream_start" => "stream_start", "stream_push" => "stream_push",
                "stream_finish" => "stream_finish", "stream_cancel" => "stream_cancel", "shutdown" => "shutdown", _ => "unknown",
            };
            let stream = if command == "stream_start" { Some(request.id) } else {
                request.payload["stream_id"].as_str().and_then(|s| Uuid::parse_str(s).ok())
            };
            trace::request(request.id, stream, request.payload["packet_index"].as_u64(), command, started)
        });
        trace::stage("ipc.request_json.end");
        let report_phase = match request.command.as_str() {
            "load" | "warmup" => Some("load_started"),
            "infer" => Some("infer_started"),
            "stream_push" => Some("stream_push_started"),
            "stream_finish" => Some("stream_finish_started"),
            _ => None,
        };
        if let Some(phase) = report_phase { worker_diagnostic(phase); }
        trace::stage("ipc.dispatch.begin");
        let result = worker.command(&request);
        trace::stage(if result.is_ok() { "ipc.dispatch.ok" } else { "ipc.dispatch.error" });
        if result.is_err() { worker_diagnostic("request_rejected"); }
        if report_phase.is_some() && result.is_ok() { worker_diagnostic("response_started"); }
        trace::stage("ipc.reply_value.begin");
        let reply = match &result {
            Ok(value) => json!({"version": PROTOCOL_VERSION, "id": request.id, "ok": true, "result": value, "error": null}),
            Err(message) => json!({"version": PROTOCOL_VERSION, "id": request.id, "ok": false, "result": null, "error": message}),
        };
        trace::stage("ipc.reply_value.end");
        trace::stage("ipc.serialize_write.begin");
        let written = if trace::enabled() {
            serde_json::to_writer(TracedReplyWriter { inner: &mut output, writes: 0 }, &reply)
        } else {
            serde_json::to_writer(&mut output, &reply)
        };
        written.map_err(|e| { worker_diagnostic("output_failed"); e.to_string() })?;
        trace::stage("ipc.serialize_write.end");
        trace::stage("ipc.newline.begin");
        output.write_all(b"\n").map_err(|e| { worker_diagnostic("output_failed"); e.to_string() })?;
        trace::stage("ipc.newline.end");
        trace::stage("ipc.flush.begin");
        output.flush().map_err(|e| { worker_diagnostic("output_failed"); e.to_string() })?;
        trace::stage("ipc.flush.end");
        if request.command == "shutdown" && result.is_ok() { trace::finish(); return Ok(()); }
    }
}

// Exact, bounded, privacy-safe breadcrumbs. Stdout remains the IPC transport.
fn worker_diagnostic(marker: &'static str) {
    use std::sync::{OnceLock, mpsc};
    static WRITER: OnceLock<Option<mpsc::SyncSender<&'static str>>> = OnceLock::new();
    if let Some(writer) = WRITER.get_or_init(|| {
        let (sender, receiver) = mpsc::sync_channel(32);
        std::thread::Builder::new().name("gigaam-diagnostics".into()).spawn(move || {
            for marker in receiver {
                if writeln!(io::stderr().lock(), "NEUROMITA_WORKER_DIAG_V1 {marker}").is_err() { break; }
            }
        }).ok().map(|_| sender)
    }) {
        // Never block inference when stderr is not drained; diagnostics are best effort.
        let _ = writer.try_send(marker);
    }
}
