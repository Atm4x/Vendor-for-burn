pub(crate) fn adjacent_pair_coefficients(frames: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cosine = Vec::with_capacity(frames * head_dim);
    let mut sine = Vec::with_capacity(frames * head_dim);
    let frequencies = (0..head_dim)
        .step_by(2)
        .map(|channel| (-10_000.0_f32.ln() * channel as f32 / head_dim as f32).exp())
        .collect::<Vec<_>>();
    for frame in 0..frames {
        for &frequency in &frequencies {
            let (sin, cos) = (frame as f32 * frequency).sin_cos();
            cosine.extend([cos, cos]);
            sine.extend([sin, sin]);
        }
    }
    (cosine, sine)
}
