use super::*;

fn test_gpu(precision: CudaPrecision) -> Result<Gpu> {
    Gpu::new(
        0,
        CudaOptions {
            precision,
            graph: false,
        },
    )
}

#[test]
fn noise_length_includes_centered_mel_and_all_tokens() {
    assert_eq!(aligned_frames(256 * 32, 4, 33).unwrap(), 34);
    assert_eq!(aligned_frames(256 * 32, 46, 33).unwrap(), 47);
    assert_eq!(aligned_frames(256 * 32, 46, 121).unwrap(), 121);
    assert!(aligned_frames(256 * 8191, 1, 8192).is_err());
}

fn values(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37 + i / 31) % 97) as f32 / 64.0 - 0.75)
        .collect()
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn dynamic_attention_preserves_exact_lengths_and_cfg_boundaries() -> Result<()> {
    let g = test_gpu(CudaPrecision::Fp32)?;
    for n in [1usize, 31, 63, 64, 65, 129] {
        let qkv = values(2 * n * 3 * 128);
        let packed = g.upload(&qkv)?;
        let out = g.alloc(2 * n * 128)?;
        launch!(
            &g,
            "attend",
            (n.div_ceil(64), 2, 2),
            128,
            packed.ptr(),
            out.ptr(),
            n as i32,
            128i32
        );
        let result = g.read(&out, 2 * n * 128)?;
        for row in 0..2 * n {
            for head in 0..2 {
                let base = row / n * n;
                let at = |r: usize, part: usize, c: usize| {
                    qkv[(r * 3 + part) * 128 + head * 64 + c] as f64
                };
                let scores: Vec<_> = (base..base + n)
                    .map(|k| ((0..64).map(|i| at(row, 0, i) * at(k, 1, i)).sum::<f64>() / 8.).exp())
                    .collect();
                let sum: f64 = scores.iter().sum();
                for c in 0..64 {
                    let expected = scores
                        .iter()
                        .enumerate()
                        .map(|(i, w)| w * at(base + i, 2, c))
                        .sum::<f64>()
                        / sum;
                    assert!(
                        (result[row * 128 + head * 64 + c] as f64 - expected).abs() < 2e-6,
                        "{n} {row} {head} {c}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn linear_handles_partial_rows_and_checkpoint_layout() -> Result<()> {
    let g = test_gpu(CudaPrecision::Fp32)?;
    for (m, n, k) in [
        (129, 256, 256),
        (65, 100, 1024),
        (5, 1026, 512),
        (31, 512, 700),
        (1, 1, 512),
    ] {
        let x = values(m * k);
        let w = values(n * k);
        let bias = values(n);
        let layer = Linear {
            input: k,
            output: n,
            weight: g.upload(&w)?,
            bias: g.upload(&bias)?,
        };
        let y = g.alloc(m * n)?;
        layer.run(&g, &g.upload(&x)?, &y, m, Act::None)?;
        let y = g.read(&y, m * n)?;
        for i in 0..m {
            for j in 0..n {
                let expected =
                    (0..k).fold(0.0f32, |a, c| x[i * k + c].mul_add(w[j * k + c], a)) + bias[j];
                assert_eq!(y[i * n + j], expected, "{m} {n} {k} {i} {j}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn grouped_position_respects_padding_and_batches() -> Result<()> {
    let g = test_gpu(CudaPrecision::Fp32)?;
    for (dim, batch) in [(512, 1), (1024, 2)] {
        let n = 131;
        let width = dim / 16;
        let w = values(dim * width * 31);
        let x = values(batch * n * dim);
        let b = values(dim);
        let layer = Position {
            dim,
            w: g.upload(&w)?,
            b: g.upload(&b)?,
        };
        let y = g.alloc(x.len())?;
        layer.run(&g, &g.upload(&x)?, &y, None, n, batch)?;
        let y = g.read(&y, x.len())?;
        for r in [0, 1, 15, 127, 128, n - 1] {
            for sample in 0..batch {
                for col in (0..dim).step_by(13) {
                    let mut sum = 0.0f32;
                    for k in 0..31 {
                        if !(15..n + 15).contains(&(r + k)) {
                            continue;
                        }
                        for c in 0..width {
                            let a = x[(sample * n + r + k - 15) * dim + col / width * width + c];
                            sum = a.mul_add(w[(col * 31 + k) * width + c], sum);
                        }
                    }
                    sum += b[col];
                    let expected = sum * sum.exp().ln_1p().tanh();
                    assert!((y[(sample * n + r) * dim + col] - expected).abs() < 1e-5);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn precision_requires_ampere_for_explicit_mixed_mode() {
    assert!(!CudaPrecision::Auto.use_tensor_cores(7).unwrap());
    assert!(CudaPrecision::MixedFp16.use_tensor_cores(7).is_err());
    assert!(CudaPrecision::Auto.use_tensor_cores(8).unwrap());
    assert!(!CudaPrecision::Fp32.use_tensor_cores(9).unwrap());
}

#[test]
#[ignore = "requires SM80 or newer and NVRTC"]
fn tensor_block_matches_fp32_for_partial_tiles_and_distinct_cfg_inputs() -> Result<()> {
    let g = test_gpu(CudaPrecision::MixedFp16)?;
    let mut seed = 42u32;
    let mut random = |n: usize, scale: f32| {
        let v: Vec<_> = (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as i32 as f32 / 2147483648.0) * scale
            })
            .collect();
        g.upload(&v)
    };
    let mut layer = |input, output| -> Result<Linear> {
        Ok(Linear {
            input,
            output,
            weight: random(input * output, 0.04)?,
            bias: random(output, 0.05)?,
        })
    };
    let net = Transformer {
        attn: Attention {
            qkv: layer(1024, 3072)?,
            out: layer(1024, 1024)?,
        },
        ff1: layer(1024, 2048)?,
        ff2: layer(2048, 1024)?,
    };
    let block = Block {
        net: Execution::Full(net),
        modulation: layer(1, 1)?,
    };
    let params = random(2 * 6144, 0.8)?;
    let mut cases = Vec::new();
    for frames in [1, 63, 64, 65, 127, 128, 129, 257] {
        let rows = 2 * frames;
        let mut scratch = Scratch::new(&g, rows, 1024)?;
        scratch.x = random(rows * 1024, 1.)?;
        let original = g.read(&scratch.x, rows * 1024)?;
        let rope = Rope::new(&g, frames)?;
        block.run(&g, &scratch, &rope, &params, 1)?;
        let expected = g.read(&scratch.x, rows * 1024)?;
        cases.push((rope, original, expected));
    }
    let Execution::Full(net) = block.net else {
        unreachable!()
    };
    let tensor = tensor::TensorBlock::new(&g, net)?;
    for (rope, original, expected) in cases {
        let mut scratch = Scratch::new(&g, 2 * rope.frames, 1024)?;
        scratch.x = g.upload(&original)?;
        tensor.run(&g, &scratch, &rope, &params, 1)?;
        let actual = g.read(&scratch.x, original.len())?;
        let mut peak = 0f32;
        let mut sum = 0f64;
        for (x, y) in actual.iter().zip(&expected) {
            let error = (x - y).abs();
            peak = peak.max(error);
            sum += (error as f64).powi(2);
        }
        let rms = (sum / actual.len() as f64).sqrt();
        assert!(
            rms < 0.001 && peak < 0.01,
            "frames={} RMS={rms} peak={peak}",
            rope.frames
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn graph_replays_every_schedule_row_and_recovers_from_capture_errors() -> Result<()> {
    let g = Gpu::new(
        0,
        CudaOptions {
            precision: CudaPrecision::Fp32,
            graph: true,
        },
    )?;
    let error = g.capture(|| Err(gpu_error("test capture failure")));
    assert!(error.is_err());

    for steps in [1, 4, 7, 16] {
        let times = SamplingConfig {
            steps,
            ..Default::default()
        }
        .timeline()?;
        let rows = steps + usize::from(steps > 1);
        let source = values(rows * 6144);
        let tail = values(rows * 2048);
        let schedule = Schedule::new(&g, times, vec![g.upload(&source)?], g.upload(&tail)?)?;
        let output = g.alloc(8192)?;
        let ones = g.upload(&vec![1.; 6144])?;
        let mut expected = vec![0f32; 8192];
        for _ in 0..2 {
            let calls = std::cell::Cell::new(0);
            schedule.solve(
                &g,
                |row| {
                    calls.set(calls.get() + 1);
                    for (offset, width, params) in
                        [(0, 6144, &schedule.blocks[0]), (6144, 2048, &schedule.last)]
                    {
                        launch!(
                            &g,
                            "residual",
                            (1, 1, 1),
                            256,
                            output.at(offset),
                            ones.ptr(),
                            params.at(row * width),
                            width as i32,
                            1i32
                        );
                    }
                    Ok(())
                },
                |_| Ok(()),
            )?;
            assert_eq!(calls.get(), 1);
            for step in 0..steps {
                for (value, delta) in expected.iter_mut().zip(
                    source[step * 6144..][..6144]
                        .iter()
                        .chain(&tail[step * 2048..][..2048]),
                ) {
                    *value += delta;
                }
            }
            assert_eq!(g.read(&output, 8192)?, expected);
        }
    }
    Ok(())
}
