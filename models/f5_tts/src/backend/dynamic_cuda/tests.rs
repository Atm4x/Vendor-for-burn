use super::*;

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
    let g = Gpu::new(0)?;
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
    let g = Gpu::new(0)?;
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
    let g = Gpu::new(0)?;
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
