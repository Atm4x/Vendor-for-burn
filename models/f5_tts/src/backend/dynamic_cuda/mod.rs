//! F5 v1 CUDA inference. Only model loading compiles code. Every launch uses
//! the exact sequence length, including the final partial attention tile.
use super::trtx_text::TrtChunkKernel;
use crate::{
    F5Error, Result, cfm::SamplingConfig, checkpoint::Checkpoint, fft::IStft, mel::VocosMel,
    reference::ReferenceAudio, vocos_weights::ResidualWeights,
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
        sys,
    },
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::{collections::HashMap, path::Path, sync::Arc};

fn gpu_error(err: impl std::fmt::Display) -> F5Error {
    F5Error::ModelExecution(format!("F5 CUDA: {err}"))
}

struct Buffer(CudaSlice<f32>);
impl Buffer {
    fn ptr(&self) -> u64 {
        self.0.device_ptr(self.0.stream()).0
    }
    fn at(&self, index: usize) -> u64 {
        assert!(index < self.0.len());
        self.ptr() + 4 * index as u64
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CudaPrecision {
    #[default]
    Auto,
    Fp32,
    MixedFp16,
}

impl CudaPrecision {
    fn use_tensor_cores(self, major: i32) -> Result<bool> {
        match self {
            Self::Fp32 => Ok(false),
            Self::Auto => Ok(major >= 8),
            Self::MixedFp16 if major >= 8 => Ok(true),
            Self::MixedFp16 => Err(F5Error::InvalidConfiguration(
                "F5 mixed-fp16 requires CUDA compute capability 8.0 or newer",
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaOptions {
    pub precision: CudaPrecision,
    /// Capture the DiT forward pass once per chunk and replay it for each solver step.
    pub graph: bool,
}

struct Gpu {
    graph: bool,
    tensor_cores: bool,
    stream: Arc<CudaStream>,
    kernels: HashMap<&'static str, CudaFunction>,
}

// Device pointers are only passed to kernels on the owning stream. All buffers
// are retained through submission, and allocations and frees are stream ordered.
macro_rules! launch {
    ($gpu:expr,$name:expr,($x:expr,$y:expr,$z:expr),$threads:expr,$($arg:expr),+ $(,)?) => {{
        let g = $gpu;
        let config = LaunchConfig {
            grid_dim: ($x as u32, $y as u32, $z as u32),
            block_dim: ($threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            g.stream.launch_builder(&g.kernels[$name])
                $(.arg(&($arg)))+
                .launch(config)
        }.map_err(gpu_error)?;
    }};
}

impl Gpu {
    fn new(index: usize, options: CudaOptions) -> Result<Self> {
        let ctx = CudaContext::new(index).map_err(gpu_error)?;
        // SAFETY: this private context wrapper owns a single stream. All allocations,
        // kernels, graph launches and frees are ordered on it. Cross-stream event
        // tracking would insert waits on events recorded outside the capture.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(gpu_error)?;
        let (major, minor) = ctx.compute_capability().map_err(gpu_error)?;
        let arch = match major * 10 + minor {
            89.. => "compute_89",
            80.. => "compute_80",
            75.. => "compute_75",
            _ => "compute_60",
        };
        let tensor = options.precision.use_tensor_cores(major)?;
        let source = if tensor {
            concat!(include_str!("kernels.cu"), "\n", include_str!("tensor.cu"))
        } else {
            include_str!("kernels.cu")
        };
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                arch: Some(arch),
                ..Default::default()
            },
        )
        .map_err(gpu_error)?;
        let module = ctx.load_module(ptx).map_err(gpu_error)?;
        let mut kernels = HashMap::new();
        for name in [
            "pool",
            "linear",
            "edge",
            "activation",
            "attend",
            "rotate",
            "position",
            "layer_norm",
            "residual",
            "depthwise",
            "response",
            "grn",
            "stage_modulation",
            "combine",
            "euler",
            "vocos_input",
        ] {
            kernels.insert(name, module.load_function(name).map_err(gpu_error)?);
        }
        if tensor {
            for name in [
                "pack16",
                "norm16",
                "qkv16",
                "flash64",
                "hidden16",
                "residual16",
            ] {
                kernels.insert(name, module.load_function(name).map_err(gpu_error)?);
            }
        }
        Ok(Self {
            stream,
            kernels,
            tensor_cores: tensor,
            graph: options.graph,
        })
    }
    fn capture(&self, record: impl FnOnce() -> Result<()>) -> Result<cudarc::driver::CudaGraph> {
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(gpu_error)?;
        let recorded = record();
        // Always terminate capture even if a kernel could not be submitted.
        let graph = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        graph
            .map_err(gpu_error)?
            .ok_or_else(|| gpu_error("empty DiT graph"))
    }
    fn upload(&self, x: &[f32]) -> Result<Buffer> {
        self.stream.clone_htod(x).map(Buffer).map_err(gpu_error)
    }
    fn alloc(&self, len: usize) -> Result<Buffer> {
        self.stream.alloc_zeros(len).map(Buffer).map_err(gpu_error)
    }
    fn read(&self, x: &Buffer, n: usize) -> Result<Vec<f32>> {
        // Replay queues the entire solve well before the CPU needs the result.
        // Sleep until the final producer completes instead of spinning in DtoH.
        self.stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))
            .and_then(|ready| ready.synchronize())
            .map_err(gpu_error)?;
        self.stream.clone_dtoh(&x.0.slice(..n)).map_err(gpu_error)
    }
    fn weight(&self, ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<Buffer> {
        self.upload(&ck.read_f32(name, shape)?)
    }
}

struct Linear {
    weight: Buffer,
    bias: Buffer,
    input: usize,
    output: usize,
}
#[derive(Clone, Copy, PartialEq)]
#[repr(i32)]
enum Act {
    None,
    GeluTanh,
    Gelu,
    Silu,
    Tanh,
}
impl Linear {
    fn load(g: &Gpu, ck: &Checkpoint, key: &str, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            weight: g.weight(ck, &format!("{key}.weight"), &[output, input])?,
            bias: g.weight(ck, &format!("{key}.bias"), &[output])?,
            input,
            output,
        })
    }
    fn run(&self, g: &Gpu, x: &Buffer, y: &Buffer, m: usize, act: Act) -> Result<()> {
        let n = self.output;
        let k = self.input;
        assert!(x.0.len() >= m * k && y.0.len() >= m * n && k.is_multiple_of(4));
        let aligned = n.is_multiple_of(128) && k.is_multiple_of(8);
        let kernel = if aligned { "linear" } else { "edge" };
        launch!(
            g,
            kernel,
            (n.div_ceil(128), m.div_ceil(128), 1),
            256,
            x.ptr(),
            self.weight.ptr(),
            self.bias.ptr(),
            y.ptr(),
            m as i32,
            n as i32,
            k as i32,
            act as i32
        );
        if act != Act::None && !(aligned && act == Act::GeluTanh) {
            launch!(
                g,
                "activation",
                ((m * n).div_ceil(256), 1, 1),
                256,
                y.ptr(),
                (m * n) as i32,
                act as i32
            );
        }
        Ok(())
    }
}

struct Norm {
    scale: Buffer,
    shift: Buffer,
}
impl Norm {
    fn load(g: &Gpu, ck: &Checkpoint, key: &str) -> Result<Self> {
        Ok(Self {
            scale: g.weight(ck, &format!("{key}.weight"), &[512])?,
            shift: g.weight(ck, &format!("{key}.bias"), &[512])?,
        })
    }
    fn run(&self, g: &Gpu, x: &Buffer, y: &Buffer, n: usize, eps: f32) -> Result<()> {
        launch!(
            g,
            "layer_norm",
            (n, 1, 1),
            256,
            x.ptr(),
            y.ptr(),
            self.scale.ptr(),
            self.shift.ptr(),
            512i32,
            0i32,
            eps
        );
        Ok(())
    }
}

struct Position {
    w: Buffer,
    b: Buffer,
    dim: usize,
}
impl Position {
    fn load(g: &Gpu, ck: &Checkpoint, key: &str, dim: usize) -> Result<Self> {
        let width = dim / 16;
        let src = ck.read_f32(&format!("{key}.weight"), &[dim, width, 31])?;
        let mut data = vec![0.; src.len()];
        for (i, tile) in data.chunks_exact_mut(width * 31).enumerate() {
            for (j, val) in tile.iter_mut().enumerate() {
                *val = src[(i * width + j % width) * 31 + j / width];
            }
        }
        Ok(Self {
            w: g.upload(&data)?,
            b: g.weight(ck, &format!("{key}.bias"), &[dim])?,
            dim,
        })
    }
    fn run(
        &self,
        g: &Gpu,
        x: &Buffer,
        y: &Buffer,
        skip: Option<&Buffer>,
        frames: usize,
        batch: usize,
    ) -> Result<()> {
        launch!(
            g,
            "position",
            (frames.div_ceil(128), 16, batch),
            128,
            x.ptr(),
            self.w.ptr(),
            self.b.ptr(),
            y.ptr(),
            skip.map_or(0, Buffer::ptr),
            frames as i32,
            self.dim as i32
        );
        Ok(())
    }
}

struct Rope {
    cos: Buffer,
    sin: Buffer,
    frames: usize,
}
impl Rope {
    fn new(g: &Gpu, frames: usize) -> Result<Self> {
        let (cos, sin) = crate::rotary::adjacent_pair_coefficients(frames, 64);
        Ok(Self {
            cos: g.upload(&cos)?,
            sin: g.upload(&sin)?,
            frames,
        })
    }
}
struct Attention {
    qkv: Linear,
    out: Linear,
}
impl Attention {
    fn load(g: &Gpu, ck: &Checkpoint, key: &str, dim: usize) -> Result<Self> {
        let mut weights = Vec::with_capacity(dim * dim * 3);
        let mut bias = Vec::with_capacity(dim * 3);
        for part in ["to_q", "to_k", "to_v"] {
            weights.extend(ck.read_f32(&format!("{key}.{part}.weight"), &[dim, dim])?);
            bias.extend(ck.read_f32(&format!("{key}.{part}.bias"), &[dim])?);
        }
        Ok(Self {
            qkv: Linear {
                weight: g.upload(&weights)?,
                bias: g.upload(&bias)?,
                input: dim,
                output: dim * 3,
            },
            out: Linear::load(g, ck, &format!("{key}.to_out.0"), dim, dim)?,
        })
    }
    fn run(&self, g: &Gpu, rope: &Rope, batch: usize, s: &Scratch) -> Result<()> {
        let dim = self.qkv.input;
        let frames = rope.frames;
        let rows = batch * frames;
        self.qkv.run(g, &s.a, &s.wide, rows, Act::None)?;
        launch!(
            g,
            "rotate",
            (rows, 1, 1),
            256,
            s.wide.ptr(),
            rope.cos.ptr(),
            rope.sin.ptr(),
            frames as i32,
            dim as i32
        );
        launch!(
            g,
            "attend",
            (frames.div_ceil(64), dim / 64, batch),
            128,
            s.wide.ptr(),
            s.a.ptr(),
            frames as i32,
            dim as i32
        );
        self.out.run(g, &s.a, &s.b, rows, Act::None)
    }
}

struct Scratch {
    x: Buffer,
    a: Buffer,
    b: Buffer,
    wide: Buffer,
}
impl Scratch {
    fn new(g: &Gpu, rows: usize, dim: usize) -> Result<Self> {
        let n = rows * dim;
        Ok(Self {
            x: g.alloc(n)?,
            a: g.alloc(n)?,
            b: g.alloc(n)?,
            wide: g.alloc(rows * (3 * dim).max(2048))?,
        })
    }
}
enum Residual {
    Grn(Buffer, Buffer),
    Scale(Buffer),
}
struct ConvNext {
    depth: Buffer,
    bias: Buffer,
    norm: Norm,
    expand: Linear,
    project: Linear,
    residual: Residual,
}
impl ConvNext {
    fn load(g: &Gpu, ck: &Checkpoint, key: &str, hidden: usize) -> Result<Self> {
        let residual = match ResidualWeights::load(ck, key, 512, hidden)? {
            ResidualWeights::Grn { gamma, beta } => {
                Residual::Grn(g.upload(&gamma)?, g.upload(&beta)?)
            }
            ResidualWeights::LayerScale(scale) => Residual::Scale(g.upload(&scale)?),
        };
        Ok(Self {
            depth: g.weight(ck, &format!("{key}.dwconv.weight"), &[512, 1, 7])?,
            bias: g.weight(ck, &format!("{key}.dwconv.bias"), &[512])?,
            norm: Norm::load(g, ck, &format!("{key}.norm"))?,
            expand: Linear::load(g, ck, &format!("{key}.pwconv1"), 512, hidden)?,
            project: Linear::load(g, ck, &format!("{key}.pwconv2"), hidden, 512)?,
            residual,
        })
    }
    fn run(&self, g: &Gpu, x: &Buffer, s: &Scratch, n: usize, valid: usize) -> Result<()> {
        launch!(
            g,
            "depthwise",
            (n, 2, 1),
            256,
            x.ptr(),
            self.depth.ptr(),
            self.bias.ptr(),
            s.a.ptr(),
            n as i32
        );
        self.norm.run(g, &s.a, &s.a, n, 1e-6)?;
        self.expand.run(g, &s.a, &s.wide, n, Act::Gelu)?;
        let scale = match &self.residual {
            Residual::Grn(gamma, beta) => {
                let dim = self.expand.output;
                // Scratch for the per-channel response, even for one-frame Vocos inputs.
                let response = g.alloc(dim)?;
                launch!(
                    g,
                    "response",
                    (dim, 1, 1),
                    256,
                    s.wide.ptr(),
                    response.ptr(),
                    dim as i32,
                    n as i32
                );
                launch!(
                    g,
                    "grn",
                    (n, 1, 1),
                    256,
                    s.wide.ptr(),
                    response.ptr(),
                    gamma.ptr(),
                    beta.ptr(),
                    dim as i32
                );
                0
            }
            Residual::Scale(scale) => scale.ptr(),
        };
        self.project.run(g, &s.wide, &s.b, n, Act::None)?;
        launch!(
            g,
            "residual",
            (n, 1, 1),
            256,
            x.ptr(),
            s.b.ptr(),
            scale,
            512i32,
            valid as i32
        );
        Ok(())
    }
}

struct Vocos {
    embed: Linear,
    norm: Norm,
    blocks: Vec<ConvNext>,
    last: Norm,
    head: Linear,
    istft: IStft,
}
impl Vocos {
    fn load(g: &Gpu, ck: &Checkpoint) -> Result<Self> {
        Ok(Self {
            embed: Linear {
                weight: g.weight(ck, "backbone.embed.weight", &[512, 100, 7])?,
                bias: g.weight(ck, "backbone.embed.bias", &[512])?,
                input: 700,
                output: 512,
            },
            norm: Norm::load(g, ck, "backbone.norm")?,
            blocks: (0..8)
                .map(|i| ConvNext::load(g, ck, &format!("backbone.convnext.{i}"), 1536))
                .collect::<Result<_>>()?,
            last: Norm::load(g, ck, "backbone.final_layer_norm")?,
            head: Linear::load(g, ck, "head.out", 512, 1026)?,
            istft: IStft::new(),
        })
    }
    fn decode(
        &self,
        g: &Gpu,
        s: &Scratch,
        mel: &Buffer,
        start: usize,
        gain: f32,
    ) -> Result<Vec<f32>> {
        let n = mel.0.len() / 100 - start;
        launch!(
            g,
            "vocos_input",
            (n, 1, 1),
            256,
            mel.at(start * 100),
            s.wide.ptr(),
            n as i32
        );
        self.embed.run(g, &s.wide, &s.x, n, Act::None)?;
        self.norm.run(g, &s.x, &s.x, n, 1e-6)?;
        for block in &self.blocks {
            block.run(g, &s.x, s, n, n)?;
        }
        self.last.run(g, &s.x, &s.a, n, 1e-6)?;
        self.head.run(g, &s.a, &s.wide, n, Act::None)?;
        crate::vocos::waveform(&self.istft, &g.read(&s.wide, n * 1026)?, gain)
    }
}

struct Text {
    lookup: Vec<f32>,
    blocks: Vec<ConvNext>,
}
impl Text {
    fn load(g: &Gpu, ck: &Checkpoint, vocab: usize) -> Result<Self> {
        Ok(Self {
            lookup: ck.read_f32(
                "transformer.text_embed.text_embed.weight",
                &[vocab + 1, 512],
            )?,
            blocks: (0..4)
                .map(|i| {
                    ConvNext::load(
                        g,
                        ck,
                        &format!("transformer.text_embed.text_blocks.{i}"),
                        1024,
                    )
                })
                .collect::<Result<_>>()?,
        })
    }
    fn run(&self, g: &Gpu, tokens: &[i32], n: usize, s: &Scratch) -> Result<Buffer> {
        let mut packed = g.alloc(n * 1024)?;
        for (i, drop_text) in [false, true].into_iter().enumerate() {
            let mut rows = vec![0.; n * 512];
            for (p, &token) in tokens.iter().take(n).enumerate() {
                if token < 0 || token as usize + 1 >= self.lookup.len() / 512 {
                    return Err(F5Error::InvalidShape("F5 token outside vocabulary"));
                }
                let base = if drop_text {
                    0
                } else {
                    (token as usize + 1) * 512
                };
                for c in 0..256 {
                    let angle = p as f32 * (-10000f32.ln() * (c * 2) as f32 / 512.).exp();
                    rows[p * 512 + c] = self.lookup[base + c] + angle.cos();
                    rows[p * 512 + 256 + c] = self.lookup[base + 256 + c] + angle.sin();
                }
            }
            let x = g.upload(&rows)?;
            for block in &self.blocks {
                block.run(g, &x, s, n, tokens.len())?;
            }

            g.stream
                .memcpy_dtod(
                    &x.0,
                    &mut packed.0.slice_mut(i * n * 512..(i + 1) * n * 512),
                )
                .map_err(gpu_error)?;
        }
        Ok(packed)
    }
}

struct Transformer {
    attn: Attention,
    ff1: Linear,
    ff2: Linear,
}
impl Transformer {
    fn load(g: &Gpu, ck: &Checkpoint, key: &str, dim: usize) -> Result<Self> {
        Ok(Self {
            attn: Attention::load(g, ck, &format!("{key}.attn"), dim)?,
            ff1: Linear::load(g, ck, &format!("{key}.ff.ff.0.0"), dim, 2048)?,
            ff2: Linear::load(g, ck, &format!("{key}.ff.ff.2"), 2048, dim)?,
        })
    }
    fn ff(&self, g: &Gpu, s: &Scratch, rows: usize) -> Result<()> {
        self.ff1.run(g, &s.a, &s.wide, rows, Act::GeluTanh)?;
        self.ff2.run(g, &s.wide, &s.b, rows, Act::None)
    }
}

mod tensor;

enum Execution {
    Full(Transformer),
    Tensor(tensor::TensorBlock),
}

struct Block {
    net: Execution,
    modulation: Linear,
}
impl Block {
    fn load(g: &Gpu, ck: &Checkpoint, i: usize) -> Result<Self> {
        let key = format!("transformer.transformer_blocks.{i}");
        let net = Transformer::load(g, ck, &key, 1024)?;
        let net = if g.tensor_cores {
            Execution::Tensor(tensor::TensorBlock::new(g, net)?)
        } else {
            Execution::Full(net)
        };
        Ok(Self {
            net,
            modulation: Linear::load(g, ck, &format!("{key}.attn_norm.linear"), 1024, 6144)?,
        })
    }
    fn run(&self, g: &Gpu, s: &Scratch, rope: &Rope, params: &Buffer, step: usize) -> Result<()> {
        let net = match &self.net {
            Execution::Tensor(block) => return block.run(g, s, rope, params, step),
            Execution::Full(net) => net,
        };
        let rows = 2 * rope.frames;
        for stage in 0..2 {
            let offset = step * 6144 + stage * 3072;
            launch!(
                g,
                "layer_norm",
                (rows, 1, 1),
                256,
                s.x.ptr(),
                s.a.ptr(),
                params.at(offset + 1024),
                params.at(offset),
                1024i32,
                1i32,
                1e-6f32
            );
            if stage == 0 {
                net.attn.run(g, rope, 2, s)?;
            } else {
                net.ff(g, s, rows)?;
            }
            launch!(
                g,
                "residual",
                (rows, 1, 1),
                256,
                s.x.ptr(),
                s.b.ptr(),
                params.at(offset + 2048),
                1024i32,
                rows as i32
            );
        }
        Ok(())
    }
}

struct Schedule {
    graph_rows: Option<CudaSlice<u64>>,
    times: Vec<f32>,
    blocks: Vec<Buffer>,
    last: Buffer,
}
impl Schedule {
    fn new(g: &Gpu, times: Vec<f32>, blocks: Vec<Buffer>, last: Buffer) -> Result<Self> {
        let steps = times.len() - 1;
        let graph_rows = if g.graph && steps > 1 {
            // stage_modulation writes one full FP32 row at the end of each projection.
            assert!(blocks.iter().all(|b| b.0.len() == (steps + 1) * 6144));
            assert_eq!(last.0.len(), (steps + 1) * 2048);
            let pointers: Vec<_> = blocks.iter().chain([&last]).map(Buffer::ptr).collect();
            Some(g.stream.clone_htod(&pointers).map_err(gpu_error)?)
        } else {
            None
        };
        Ok(Self {
            times,
            blocks,
            last,
            graph_rows,
        })
    }

    fn solve(
        &self,
        g: &Gpu,
        forward: impl Fn(usize) -> Result<()>,
        update: impl Fn(f32) -> Result<()>,
    ) -> Result<()> {
        let steps = self.times.len() - 1;
        let replay = self
            .graph_rows
            .as_ref()
            .map(|rows| g.capture(|| forward(steps)).map(|graph| (rows, graph)))
            .transpose()?;
        for (step, pair) in self.times.windows(2).enumerate() {
            if let Some((rows, graph)) = &replay {
                launch!(
                    g,
                    "stage_modulation",
                    (6, rows.len(), 1),
                    256,
                    rows.device_ptr(&g.stream).0,
                    step as i32,
                    steps as i32
                );
                graph.launch().map_err(gpu_error)?;
            } else {
                forward(step)?;
            }
            update(pair[1] - pair[0])?;
        }
        Ok(())
    }
}

struct DiT {
    text: Text,
    input: Linear,
    pos1: Position,
    pos2: Position,
    time1: Linear,
    time2: Linear,
    blocks: Vec<Block>,
    last: Linear,
    out: Linear,
    schedule: Option<Schedule>,
}
impl DiT {
    fn load(g: &Gpu, ck: &Checkpoint, vocab: usize) -> Result<Self> {
        ck.validate_dit_v1()?;
        Ok(Self {
            text: Text::load(g, ck, vocab)?,
            input: Linear::load(g, ck, "transformer.input_embed.proj", 712, 1024)?,
            pos1: Position::load(
                g,
                ck,
                "transformer.input_embed.conv_pos_embed.conv1d.0",
                1024,
            )?,
            pos2: Position::load(
                g,
                ck,
                "transformer.input_embed.conv_pos_embed.conv1d.2",
                1024,
            )?,
            time1: Linear::load(g, ck, "transformer.time_embed.time_mlp.0", 256, 1024)?,
            time2: Linear::load(g, ck, "transformer.time_embed.time_mlp.2", 1024, 1024)?,
            blocks: (0..22)
                .map(|i| Block::load(g, ck, i))
                .collect::<Result<_>>()?,
            last: Linear::load(g, ck, "transformer.norm_out.linear", 1024, 2048)?,
            out: Linear::load(g, ck, "transformer.proj_out", 1024, 100)?,
            schedule: None,
        })
    }
    // Time conditioning is identical across both CFG branches and every voice.
    fn prepare(&mut self, g: &Gpu, times: Vec<f32>) -> Result<()> {
        if self.schedule.as_ref().is_some_and(|s| s.times == times) {
            return Ok(());
        }
        let steps = times.len() - 1;
        let mut freq = vec![0.; steps * 256];
        let exponent = -10000f32.ln() / 127.;
        for (i, &time) in times[..steps].iter().enumerate() {
            for c in 0..128 {
                let v = 1000. * time * (c as f32 * exponent).exp();
                freq[i * 256 + c] = v.sin();
                freq[i * 256 + 128 + c] = v.cos();
            }
        }
        let h = g.alloc(steps * 1024)?;
        let t = g.alloc(steps * 1024)?;
        self.time1.run(g, &g.upload(&freq)?, &h, steps, Act::Silu)?;
        self.time2.run(g, &h, &t, steps, Act::Silu)?;
        // The extra row is the graph's stable input. Keep all source rows intact
        // so repeated requests can reuse the same timeline.
        let capture = g.graph && steps > 1;
        let project = |l: &Linear| -> Result<Buffer> {
            let y = g.alloc((steps + usize::from(capture)) * l.output)?;
            l.run(g, &t, &y, steps, Act::None)?;
            Ok(y)
        };
        let blocks = self
            .blocks
            .iter()
            .map(|b| project(&b.modulation))
            .collect::<Result<_>>()?;
        self.schedule = Some(Schedule::new(g, times, blocks, project(&self.last)?)?);
        Ok(())
    }
    fn run(
        &mut self,
        g: &Gpu,
        s: &Scratch,
        tokens: &[i32],
        cond: &[f32],
        noise: &[f32],
        sampling: SamplingConfig,
    ) -> Result<Buffer> {
        self.prepare(g, sampling.timeline()?)?;
        let schedule = self.schedule.as_ref().unwrap();
        let n = cond.len() / 100;
        let rows = 2 * n;
        let x = g.upload(noise)?;
        let reference = g.upload(cond)?;
        let text = self.text.run(g, tokens, n, s)?;
        let rope = Rope::new(g, n)?;
        let forward = |step: usize| -> Result<()> {
            launch!(
                g,
                "combine",
                (rows, 1, 1),
                256,
                x.ptr(),
                reference.ptr(),
                text.ptr(),
                s.wide.ptr(),
                n as i32
            );
            self.input.run(g, &s.wide, &s.a, rows, Act::None)?;
            self.pos1.run(g, &s.a, &s.b, None, n, 2)?;
            self.pos2.run(g, &s.b, &s.x, Some(&s.a), n, 2)?;
            for (block, params) in self.blocks.iter().zip(&schedule.blocks) {
                block.run(g, s, &rope, params, step)?;
            }
            launch!(
                g,
                "layer_norm",
                (rows, 1, 1),
                256,
                s.x.ptr(),
                s.a.ptr(),
                schedule.last.at(step * 2048),
                schedule.last.at(step * 2048 + 1024),
                1024i32,
                1i32,
                1e-6f32
            );
            self.out.run(g, &s.a, &s.b, rows, Act::None)
        };
        schedule.solve(g, forward, |dt| {
            launch!(
                g,
                "euler",
                ((n * 100).div_ceil(256), 1, 1),
                256,
                x.ptr(),
                s.b.ptr(),
                (n * 100) as i32,
                sampling.cfg_strength,
                dt
            );
            Ok(())
        })?;
        Ok(x)
    }
}
pub struct DynamicCuda {
    gpu: Gpu,
    dit: DiT,
    vocos: Vocos,
    mel: VocosMel,
    speed: Option<Speed>,
}

impl DynamicCuda {
    /// Retain the FP32 behavior for callers of the original library entry point.
    pub fn load(
        index: usize,
        dit: &Path,
        vocos: &Path,
        speed: Option<&Path>,
        vocab: usize,
    ) -> Result<Self> {
        Self::load_with_precision(index, dit, vocos, speed, vocab, CudaPrecision::Fp32)
    }

    pub fn load_with_precision(
        index: usize,
        dit: &Path,
        vocos: &Path,
        speed: Option<&Path>,
        vocab: usize,
        precision: CudaPrecision,
    ) -> Result<Self> {
        Self::load_with_options(
            index,
            dit,
            vocos,
            speed,
            vocab,
            CudaOptions {
                precision,
                graph: false,
            },
        )
    }

    pub fn load_with_options(
        index: usize,
        dit: &Path,
        vocos: &Path,
        speed: Option<&Path>,
        vocab: usize,
        options: CudaOptions,
    ) -> Result<Self> {
        if vocab == 0 || vocab > usize::MAX / 512 - 1 {
            return Err(F5Error::InvalidConfiguration("Invalid vocabulary size"));
        }
        let gpu = Gpu::new(index, options)?;
        let dit = DiT::load(&gpu, &Checkpoint::open(dit)?, vocab)?;
        let vocos = Vocos::load(&gpu, &Checkpoint::open(vocos)?)?;
        let speed = speed
            .map(|path| Speed::load(&gpu, &Checkpoint::open(path)?))
            .transpose()?;
        gpu.stream.synchronize().map_err(gpu_error)?;
        Ok(Self {
            gpu,
            dit,
            vocos,
            mel: VocosMel::new(),
            speed,
        })
    }
}
fn aligned_frames(samples: usize, tokens: usize, requested: usize) -> Result<usize> {
    let reference_frames = samples / crate::mel::HOP_SIZE + 1;
    let frames = crate::model::MelFrames::new(reference_frames, requested, tokens)?.target;
    if frames > 8192 {
        return Err(F5Error::InvalidShape(
            "F5 CUDA sequence exceeds 8192 frames",
        ));
    }
    Ok(frames)
}

impl TrtChunkKernel for DynamicCuda {
    fn target_frames(
        &self,
        reference: &ReferenceAudio,
        tokens: usize,
        requested: usize,
    ) -> Result<usize> {
        aligned_frames(reference.samples.len(), tokens, requested)
    }

    fn synthesize_chunk(
        &mut self,
        reference: &ReferenceAudio,
        tokens: &[i32],
        target: usize,
        noise: &[f32],
        sampling: SamplingConfig,
    ) -> Result<Vec<f32>> {
        let prepared = reference.prepare(&self.mel, target, tokens.len())?;
        let n = prepared.frames.target;
        if tokens.is_empty()
            || n > 8192
            || noise.len() != n * 100
            || !noise.iter().all(|v| v.is_finite())
        {
            return Err(F5Error::InvalidShape(
                "F5 CUDA requires 1..8192 frames, tokens and aligned noise",
            ));
        }
        let g = &self.gpu;
        let s = Scratch::new(g, 2 * n, 1024)?;
        let mel = self
            .dit
            .run(g, &s, tokens, &prepared.conditioning_mel, noise, sampling)?;
        self.vocos.decode(
            g,
            &s,
            &mel,
            prepared.frames.reference,
            prepared.restoration_gain(),
        )
    }
    fn predict_reference_speed(&mut self, reference: &ReferenceAudio) -> Result<f32> {
        let mel = self.mel.extract(&reference.samples)?;
        let speed = self
            .speed
            .as_ref()
            .ok_or(F5Error::InvalidConfiguration("Missing speed predictor"))?;
        speed.run(&self.gpu, &mel.values, mel.frames)
    }
}
struct SpeedLayer {
    first: Norm,
    second: Norm,
    net: Transformer,
}
struct Speed {
    input: Linear,
    pos1: Position,
    pos2: Position,
    layers: Vec<SpeedLayer>,
    pool1: Linear,
    pool2: Linear,
    norm: Norm,
    class1: Linear,
    class2: Linear,
}
impl Speed {
    fn load(g: &Gpu, ck: &Checkpoint) -> Result<Self> {
        let mut layers = Vec::new();
        for i in 0..6 {
            let key = format!("speed_transformer.transformer_blocks.{i}");
            layers.push(SpeedLayer {
                first: Norm::load(g, ck, &format!("{key}.ln1"))?,
                second: Norm::load(g, ck, &format!("{key}.ln2"))?,
                net: Transformer::load(g, ck, &key, 512)?,
            });
        }
        Ok(Self {
            input: Linear::load(g, ck, "speed_transformer.mel_proj", 100, 512)?,
            pos1: Position::load(g, ck, "speed_transformer.conv_layer.conv1d.0", 512)?,
            pos2: Position::load(g, ck, "speed_transformer.conv_layer.conv1d.2", 512)?,
            layers,
            pool1: Linear::load(g, ck, "speed_transformer.pool.0", 512, 512)?,
            pool2: Linear::load(g, ck, "speed_transformer.pool.2", 512, 1)?,
            norm: Norm::load(g, ck, "speed_transformer.classifier.0")?,
            class1: Linear::load(g, ck, "speed_transformer.classifier.1", 512, 512)?,
            class2: Linear::load(g, ck, "speed_transformer.classifier.3", 512, 32)?,
        })
    }
    fn run(&self, g: &Gpu, mel: &[f32], n: usize) -> Result<f32> {
        if !(1..=8192).contains(&n) || mel.len() != n * 100 {
            return Err(F5Error::InvalidShape("Invalid speed predictor length"));
        }
        let s = Scratch::new(g, n, 512)?;
        let rope = Rope::new(g, n)?;
        self.input.run(g, &g.upload(mel)?, &s.a, n, Act::None)?;
        self.pos1.run(g, &s.a, &s.b, None, n, 1)?;
        self.pos2.run(g, &s.b, &s.x, None, n, 1)?;
        for layer in &self.layers {
            layer.first.run(g, &s.x, &s.a, n, 1e-6)?;
            layer.net.attn.run(g, &rope, 1, &s)?;
            launch!(
                g,
                "residual",
                (n, 1, 1),
                256,
                s.x.ptr(),
                s.b.ptr(),
                0u64,
                512i32,
                n as i32
            );
            layer.second.run(g, &s.x, &s.a, n, 1e-6)?;
            layer.net.ff(g, &s, n)?;
            launch!(
                g,
                "residual",
                (n, 1, 1),
                256,
                s.x.ptr(),
                s.b.ptr(),
                0u64,
                512i32,
                n as i32
            );
        }
        self.pool1.run(g, &s.x, &s.a, n, Act::Tanh)?;
        self.pool2.run(g, &s.a, &s.b, n, Act::None)?;
        launch!(
            g,
            "pool",
            (2, 1, 1),
            256,
            s.x.ptr(),
            s.b.ptr(),
            s.a.ptr(),
            n as i32
        );
        self.norm.run(g, &s.a, &s.a, 1, 1e-5)?;
        self.class1.run(g, &s.a, &s.b, 1, Act::Gelu)?;
        self.class2.run(g, &s.b, &s.a, 1, Act::None)?;
        crate::cross_lingual::speed_from_label(crate::cross_lingual::best_speed_class(
            &g.read(&s.a, 32)?,
        )?)
    }
}

#[cfg(test)]
mod tests;
