use std::{
    cell::Cell,
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, SyncSender},
    },
    time::{Duration, Instant},
};
use uuid::Uuid;

const MAX_BYTES: usize = 32 * 1024 * 1024;
const MAX_DETAIL_BYTES: usize = 20 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Context {
    request: Uuid,
    stream: Option<Uuid>,
    packet: Option<u64>,
    command: &'static str,
    start: Instant,
}

struct Event {
    sequence: u64,
    epoch_us: u64,
    request_us: u64,
    context: Option<Context>,
    stage: &'static str,
    slot: Option<usize>,
    dropped_before: u64,
    detailed: bool,
}

enum Message {
    Event(Event),
    Drain(mpsc::SyncSender<()>),
}

struct Sink {
    origin: Instant,
    sender: SyncSender<Message>,
    sequence: AtomicU64,
    dropped: AtomicU64,
    deep: bool,
    output_writes: bool,
    detail_from: Option<u64>,
    detail_through: Option<u64>,
}

static SINK: OnceLock<Option<Sink>> = OnceLock::new();
thread_local! { static CURRENT: Cell<Option<Context>> = const { Cell::new(None) }; }

pub fn init() {
    SINK.get_or_init(|| {
        let path = PathBuf::from(std::env::var_os("NEUROMITA_GIGAAM_TRACE_FILE")?);
        if !path.is_absolute() { return None; }
        let file = OpenOptions::new().write(true).create_new(true).open(path).ok()?;
        let (sender, receiver) = mpsc::sync_channel(1024);
        std::thread::Builder::new().name("gigaam-trace-v2".into()).spawn(move || {
            let mut writer = BufWriter::new(file);
            let mut bytes = 0;
            let mut detail_bytes = 0;
            let mut detail_limited = false;
            while let Ok(message) = receiver.recv() {
                let event = match message {
                    Message::Drain(done) => { let _ = writer.flush(); let _ = done.try_send(()); continue; }
                    Message::Event(event) => event,
                };
                if bytes >= MAX_BYTES || (event.detailed && detail_limited) { continue; }
                let context = event.context;
                let entry = serde_json::json!({
                    "seq": event.sequence, "monotonic_us": event.epoch_us, "request_us": event.request_us,
                    "request": context.map(|c| c.request),
                    "stream": context.and_then(|c| c.stream),
                    "packet": context.and_then(|c| c.packet),
                    "command": context.map(|c| c.command),
                    "stage": event.stage, "slot": event.slot, "drops": event.dropped_before,
                });
                let mut line = entry.to_string();
                line.push('\n');
                if event.detailed && detail_bytes + line.len() > MAX_DETAIL_BYTES {
                    let marker = b"{\"stage\":\"trace_detail_limit\"}\n";
                    if bytes + marker.len() <= MAX_BYTES {
                        if writer.write_all(marker).and_then(|_| writer.flush()).is_err() { break; }
                        bytes += marker.len();
                    }
                    detail_limited = true;
                    continue;
                }
                if bytes + line.len() > MAX_BYTES {
                    let _ = writer.write_all(b"{\"stage\":\"trace_limit\"}\n").and_then(|_| writer.flush());
                    bytes = MAX_BYTES;
                    continue;
                }
                if writer.write_all(line.as_bytes()).and_then(|_| writer.flush()).is_err() { break; }
                bytes += line.len();
                if event.detailed { detail_bytes += line.len(); }
            }
        }).ok()?;
        Some(Sink {
            origin: Instant::now(), sender, sequence: AtomicU64::new(0), dropped: AtomicU64::new(0),
            deep: std::env::var_os("NEUROMITA_GIGAAM_TRACE_DEEP").as_deref() == Some(std::ffi::OsStr::new("1")),
            output_writes: std::env::var_os("NEUROMITA_GIGAAM_TRACE_OUTPUT_WRITES").as_deref() == Some(std::ffi::OsStr::new("1")),
            detail_from: std::env::var("NEUROMITA_GIGAAM_TRACE_DETAIL_FROM_PACKET").ok().and_then(|s| s.parse().ok()),
            detail_through: std::env::var("NEUROMITA_GIGAAM_TRACE_DETAIL_THROUGH_PACKET").ok().and_then(|s| s.parse().ok()),
        })
    });
}

fn sink() -> Option<&'static Sink> {
    SINK.get().and_then(Option::as_ref)
}

pub struct RequestScope(Option<Option<Context>>);

impl Drop for RequestScope {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            CURRENT.set(previous);
        }
    }
}

pub fn request(
    request: Uuid,
    stream: Option<Uuid>,
    packet: Option<u64>,
    command: &'static str,
    start: Instant,
) -> RequestScope {
    RequestScope(sink().map(|_| {
        CURRENT.replace(Some(Context {
            request,
            stream,
            packet,
            command,
            start,
        }))
    }))
}

pub fn enabled() -> bool {
    sink().is_some()
}

pub fn stage(stage: &'static str) {
    emit(stage, None, false);
}

pub fn index(stage: &'static str, slot: usize) {
    emit(stage, Some(slot), true);
}

pub fn output_index(stage: &'static str, slot: usize) {
    if sink().is_some_and(|sink| sink.output_writes) {
        index(stage, slot);
    }
}

fn emit(stage: &'static str, slot: Option<usize>, detailed: bool) {
    let Some(sink) = sink() else {
        return;
    };
    if detailed && !sink.deep {
        return;
    }
    let context = CURRENT.get();
    if detailed
        && (sink.detail_from.is_some() || sink.detail_through.is_some())
        && !context.and_then(|c| c.packet).is_some_and(|packet| {
            sink.detail_from.is_none_or(|from| packet >= from)
                && sink.detail_through.is_none_or(|through| packet <= through)
        })
    {
        return;
    }
    let now = Instant::now();
    let dropped_before = sink.dropped.swap(0, Ordering::Relaxed);
    let event = Event {
        sequence: sink.sequence.fetch_add(1, Ordering::Relaxed),
        epoch_us: now.duration_since(sink.origin).as_micros() as u64,
        request_us: context.map_or(0, |c| now.duration_since(c.start).as_micros() as u64),
        context,
        stage,
        slot,
        dropped_before,
        detailed,
    };
    if sink.sender.try_send(Message::Event(event)).is_err() {
        sink.dropped
            .fetch_add(1 + dropped_before, Ordering::Relaxed);
    }
}

pub fn finish() {
    let Some(sink) = sink() else {
        return;
    };
    let (sender, receiver) = mpsc::sync_channel(1);
    if sink.sender.try_send(Message::Drain(sender)).is_ok() {
        let _ = receiver.recv_timeout(Duration::from_millis(100));
    }
}
