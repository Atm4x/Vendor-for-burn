//! Tensor Core kernels for the 1024-channel DiT. Each projection writes the
//! next operation's layout directly, retaining FP32 at residual boundaries.
use super::*;

struct Weights {
    pairs: CudaSlice<u32>,
    bias: Buffer,
    input: usize,
}

impl Weights {
    fn pack(g: &Gpu, layer: Linear, input: usize, output: usize) -> Result<Self> {
        assert_eq!((layer.input, layer.output), (input, output));
        let pairs = g
            .stream
            .alloc_zeros::<u32>(input * output / 2)
            .map_err(gpu_error)?;
        launch!(
            g,
            "pack16",
            ((input * output / 4).div_ceil(256), 1, 1),
            256,
            layer.weight.ptr(),
            pairs.device_ptr(&g.stream).0,
            (input * output / 4) as i32
        );
        Ok(Self {
            pairs,
            bias: layer.bias,
            input,
        })
    }
    fn ptr(&self) -> u64 {
        self.pairs.device_ptr(self.pairs.stream()).0
    }
}

pub(super) struct TensorBlock {
    qkv: Weights,
    out: Weights,
    ff1: Weights,
    ff2: Weights,
}

impl TensorBlock {
    pub(super) fn new(g: &Gpu, net: Transformer) -> Result<Self> {
        Ok(Self {
            qkv: Weights::pack(g, net.attn.qkv, 1024, 3072)?,
            out: Weights::pack(g, net.attn.out, 1024, 1024)?,
            ff1: Weights::pack(g, net.ff1, 1024, 2048)?,
            ff2: Weights::pack(g, net.ff2, 2048, 1024)?,
        })
    }

    pub(super) fn run(
        &self,
        g: &Gpu,
        s: &Scratch,
        rope: &Rope,
        params: &Buffer,
        step: usize,
    ) -> Result<()> {
        let n = rope.frames;
        let rows = n * 2;
        let tiles = rows.div_ceil(128);
        // a and wide are full-size FP32 scratch allocated once per chunk.
        // Within a block they are used solely as packed half pairs.
        let a = s.a.ptr();
        let wide = s.wide.ptr();
        assert!(
            s.x.0.len() >= rows * 1024
                && s.a.0.len() >= rows * 512
                && s.wide.0.len() >= rows * 1536
        );
        for stage in 0..2 {
            let offset = step * 6144 + stage * 3072;
            launch!(
                g,
                "norm16",
                (rows, 1, 1),
                256,
                s.x.ptr(),
                a,
                params.at(offset + 1024),
                params.at(offset)
            );
            let (projection, input) = if stage == 0 {
                launch!(
                    g,
                    "qkv16",
                    (24, tiles, 1),
                    256,
                    a,
                    self.qkv.ptr(),
                    self.qkv.bias.ptr(),
                    wide,
                    rows as i32,
                    rope.cos.ptr(),
                    rope.sin.ptr()
                );
                launch!(
                    g,
                    "flash64",
                    (n.div_ceil(128), 16, 2),
                    256,
                    wide,
                    a,
                    n as i32,
                    1024i32
                );
                (&self.out, a)
            } else {
                launch!(
                    g,
                    "hidden16",
                    (16, tiles, 1),
                    256,
                    a,
                    self.ff1.ptr(),
                    self.ff1.bias.ptr(),
                    wide,
                    rows as i32
                );
                (&self.ff2, wide)
            };
            launch!(
                g,
                "residual16",
                (8, tiles, 1),
                256,
                input,
                projection.ptr(),
                projection.bias.ptr(),
                s.x.ptr(),
                rows as i32,
                projection.input as i32,
                params.at(offset + 2048)
            );
        }
        Ok(())
    }
}
