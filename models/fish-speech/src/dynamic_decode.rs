use fish_speech_core::{
    ar_rotary::fish_rope_coefficients,
    ar_stream_plan::{ArStreamPhase, ArStreamPlan},
    error::{FishError, Result},
    graph_ir::{Layout, ScalarType, TensorType},
    trtx_blueprint::{Binding, TrtPrimitive, TrtStep},
};

pub const ROPE_COS: &str = "slow_dynamic_rope_cos";
pub const ROPE_SIN: &str = "slow_dynamic_rope_sin";
pub const KV_MASK: &str = "slow_dynamic_kv_mask";
pub const KV_PREFIX: &str = "slow_dynamic_kv_prefix";
pub const LAST_TOKEN: &str = "slow_dynamic_last_token";

fn input(name: &str, result: Binding, shape: &[usize]) -> TrtStep {
    TrtStep {
        name: name.to_owned(),
        primitive: TrtPrimitive::Input,
        arguments: Vec::new(),
        result,
        output_type: TensorType::new(shape.to_vec(), ScalarType::F32, Layout::Plain),
    }
}

pub fn parameterize_slow_decode(plan: &mut ArStreamPlan, capacity: usize) -> Result<()> {
    parameterize_slow(plan, capacity, 1, false, false)
}

pub fn parameterize_slow(
    plan: &mut ArStreamPlan,
    capacity: usize,
    frames: usize,
    select_last: bool,
    fused_attention: bool,
) -> Result<()> {
    plan.validate()?;
    if capacity == 0 || frames == 0 || frames > capacity {
        return Err(FishError::InvalidShape("empty dynamic Slow decode bucket"));
    }
    let mut next_temp = plan
        .phases
        .iter()
        .filter_map(|phase| match phase {
            ArStreamPhase::Network(network) => Some(
                network
                    .steps
                    .iter()
                    .filter_map(|step| match step.result {
                        Binding::Temp(id) => Some(id),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0),
            ),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or(FishError::InvalidShape("dynamic binding overflow"))?;
    let mut rotations = 0;
    let mut attentions = 0;
    for phase in &mut plan.phases {
        let ArStreamPhase::Network(network) = phase else {
            continue;
        };
        let network = std::sync::Arc::make_mut(network);
        let mut built = Vec::with_capacity(network.steps.len() + 3);
        let mut rotary = None;
        let mut mask = None;
        for mut step in std::mem::take(&mut network.steps) {
            match step.primitive {
                TrtPrimitive::RotaryInterleaved { .. } => {
                    let dim = *step
                        .output_type
                        .shape
                        .get(3)
                        .ok_or(FishError::InvalidShape("RoPE head dimension missing"))?;
                    if dim == 0 || dim % 2 != 0 || step.output_type.shape[2] != frames {
                        return Err(FishError::InvalidShape(
                            "dynamic RoPE query geometry mismatch",
                        ));
                    }
                    let (cos, sin) = if let Some((cos, sin, old_dim)) = rotary {
                        if old_dim != dim {
                            return Err(FishError::InvalidShape(
                                "inconsistent RoPE head dimension",
                            ));
                        }
                        (cos, sin)
                    } else {
                        let cos = Binding::Temp(next_temp);
                        next_temp = next_temp
                            .checked_add(1)
                            .ok_or(FishError::InvalidShape("dynamic binding overflow"))?;
                        let sin = Binding::Temp(next_temp);
                        next_temp = next_temp
                            .checked_add(1)
                            .ok_or(FishError::InvalidShape("dynamic binding overflow"))?;
                        built.push(input(ROPE_COS, cos, &[1, 1, frames, dim]));
                        built.push(input(ROPE_SIN, sin, &[1, 1, frames, dim]));
                        rotary = Some((cos, sin, dim));
                        (cos, sin)
                    };
                    step.primitive = TrtPrimitive::RotaryCoefficients;
                    step.arguments.extend([cos, sin]);
                    rotations += 1;
                }
                TrtPrimitive::GqaAttention {
                    q_heads, kv_heads, ..
                } => {
                    let binding = if let Some(binding) = mask {
                        binding
                    } else {
                        let binding = Binding::Temp(next_temp);
                        next_temp = next_temp
                            .checked_add(1)
                            .ok_or(FishError::InvalidShape("dynamic binding overflow"))?;
                        if fused_attention {
                            built.push(TrtStep {
                                name: KV_PREFIX.into(),
                                primitive: TrtPrimitive::Input,
                                arguments: Vec::new(),
                                result: binding,
                                output_type: TensorType::new(vec![1], ScalarType::I32, Layout::Plain),
                            });
                        } else {
                            built.push(input(KV_MASK, binding, &[1, 1, 1, frames, capacity]));
                        }
                        mask = Some(binding);
                        binding
                    };
                    step.primitive = if fused_attention && frames == 1 && q_heads > kv_heads {
                        TrtPrimitive::PackedDecodeAttentionPrefix
                    } else if fused_attention {
                        TrtPrimitive::GqaAttentionPrefix
                    } else {
                        TrtPrimitive::GqaAttentionMasked { q_heads, kv_heads }
                    };
                    step.arguments.push(binding);
                    attentions += 1;
                }
                TrtPrimitive::SliceLastSequenceToken if select_last => {
                    let result = Binding::Temp(next_temp);
                    next_temp = next_temp
                        .checked_add(1)
                        .ok_or(FishError::InvalidShape("dynamic binding overflow"))?;
                    built.push(TrtStep {
                        name: LAST_TOKEN.into(),
                        primitive: TrtPrimitive::Input,
                        arguments: Vec::new(),
                        result,
                        output_type: TensorType::new(vec![1], ScalarType::I32, Layout::Plain),
                    });
                    step.primitive = TrtPrimitive::GatherSequenceToken;
                    step.arguments.push(result);
                }
                TrtPrimitive::KvActivePrefix { active_len } if active_len != capacity => {
                    return Err(FishError::InvalidShape(
                        "decode KV prefix does not match bucket",
                    ));
                }
                _ => {}
            }
            built.push(step);
        }
        network.steps = built;
        network.validate()?;
    }
    if rotations == 0 || rotations != attentions * 2 {
        return Err(FishError::InvalidShape(
            "dynamic Slow decode missing RoPE or attention",
        ));
    }
    plan.validate()
}

pub fn positioned_slow_decode(
    template: &ArStreamPlan,
    active_len: usize,
    bucket_end: usize,
) -> Result<ArStreamPlan> {
    let position = active_len.checked_sub(1).ok_or(FishError::InvalidShape(
        "Slow decode active length is zero",
    ))?;
    positioned_slow(template, position, 1, 1, bucket_end)
}

pub fn positioned_slow(
    template: &ArStreamPlan,
    position: usize,
    frames: usize,
    valid: usize,
    capacity: usize,
) -> Result<ArStreamPlan> {
    if valid == 0 || valid > frames || position.checked_add(frames).is_none_or(|end| end > capacity) {
        return Err(FishError::InvalidShape(
            "Slow decode position outside compiled KV bucket",
        ));
    }
    let mut masked_networks = 0;
    for phase in &template.phases {
        let ArStreamPhase::Network(network) = phase else {
            continue;
        };
        for step in &network.steps {
            match step.primitive {
                TrtPrimitive::RotaryInterleaved { .. } | TrtPrimitive::GqaAttention { .. } => {
                    return Err(FishError::InvalidShape(
                        "Slow decode contains position-specialized TensorRT operators",
                    ));
                }
                TrtPrimitive::GqaAttentionMasked { .. }
                | TrtPrimitive::GqaAttentionPrefix
                | TrtPrimitive::PackedDecodeAttentionPrefix => {
                    masked_networks += 1;
                }
                _ => {}
            }
        }
    }
    if masked_networks == 0 {
        return Err(FishError::InvalidShape(
            "Slow decode has no runtime attention mask",
        ));
    }
    let mut plan = template.clone();
    let mut barriers = 0;
    for phase in &mut plan.phases {
        if let ArStreamPhase::KvWrites(write) = phase {
            for transfer in [&mut write.key, &mut write.value] {
                let geometry = &mut transfer.geometry;
                if geometry.frames != frames
                    || geometry.row_bytes == 0
                    || geometry.row_bytes != geometry.source_pitch_bytes
                {
                    return Err(FishError::InvalidShape("unexpected Slow KV write geometry"));
                }
                let frame_bytes = geometry.source_pitch_bytes / frames;
                let offset = frame_bytes
                    .checked_mul(position)
                    .ok_or(FishError::InvalidShape("KV write position overflow"))?;
                let row_bytes = frame_bytes * valid;
                if offset
                    .checked_add(row_bytes)
                    .is_none_or(|end| end > geometry.destination_pitch_bytes)
                {
                    return Err(FishError::InvalidShape(
                        "KV write exceeds physical capacity",
                    ));
                }
                geometry.position = position;
                geometry.frames = valid;
                geometry.row_bytes = row_bytes;
                geometry.destination_offset_bytes = offset;
            }
            write.position = position;
            barriers += 1;
        }
    }
    if barriers == 0 {
        return Err(FishError::InvalidShape("Slow decode has no cache writes"));
    }
    plan.validate()?;
    Ok(plan)
}

pub fn decode_control_bytes(
    active_len: usize,
    bucket_end: usize,
    head_dim: usize,
    rope_base: f32,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let position = active_len.checked_sub(1).ok_or(FishError::InvalidShape(
        "Slow decode active length is zero",
    ))?;
    slow_control_bytes(position, 1, bucket_end, head_dim, rope_base)
}

pub fn slow_control_bytes(
    position: usize,
    frames: usize,
    capacity: usize,
    head_dim: usize,
    rope_base: f32,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if frames == 0 || position.checked_add(frames).is_none_or(|end| end > capacity) {
        return Err(FishError::InvalidShape("invalid dynamic Slow attention geometry"));
    }
    let (cos, sin) = slow_rope_bytes(position, frames, head_dim, rope_base)?;
    let mask_size = frames.checked_mul(capacity).ok_or(FishError::InvalidShape(
        "Slow attention mask size overflow",
    ))?;
    let mut mask = vec![-1.0e9f32; mask_size];
    for (offset, row) in mask.chunks_exact_mut(capacity).enumerate() {
        row[..=position + offset].fill(0.0);
    }
    Ok((cos, sin, f32_bytes(&mask)))
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

pub fn slow_rope_bytes(
    position: usize,
    frames: usize,
    head_dim: usize,
    rope_base: f32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let rope = fish_rope_coefficients(position, frames, head_dim, rope_base)?;
    Ok((f32_bytes(&rope.cosine), f32_bytes(&rope.signed_sine)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fish_speech_core::{
        ar_rotary::fish_rope_coefficients, ar_stream_plan::ArStreamPlan, config::FishModelConfig,
        transformer_ir::TransformerIrFactory,
    };

    #[test]
    fn only_a_single_decode_query_can_pack_heads_as_attention_rows() {
        let config = FishModelConfig::synthetic_dual_ar_fixture();
        let capacity = config.max_seq_len;
        let factory = TransformerIrFactory::new(&config).unwrap();
        let mut decode = ArStreamPlan::from_graph(&factory.slow_decode(capacity).unwrap()).unwrap();
        let mut prefill = ArStreamPlan::from_graph(&factory.slow_prefill_tile(capacity, 4).unwrap())
            .unwrap();
        parameterize_slow(&mut decode, capacity, 1, false, true).unwrap();
        parameterize_slow(&mut prefill, capacity, 4, true, true).unwrap();
        let packed_layers = |plan: &ArStreamPlan| {
            plan.phases
                .iter()
                .filter_map(|phase| match phase {
                    ArStreamPhase::Network(network) => Some(network.steps.iter()),
                    ArStreamPhase::KvWrites(_) => None,
                })
                .flatten()
                .filter(|step| step.primitive == TrtPrimitive::PackedDecodeAttentionPrefix)
                .count()
        };
        assert_eq!(packed_layers(&decode), config.slow.layers);
        assert_eq!(packed_layers(&prefill), 0);
    }

    #[test]
    fn prefill_reuses_networks_and_leaves_the_next_real_decode_slot_free() {
        let config = FishModelConfig::synthetic_dual_ar_fixture();
        let tile = 4;
        let capacity = config.max_seq_len;
        let graph = TransformerIrFactory::new(&config)
            .unwrap()
            .slow_prefill_tile(capacity, tile)
            .unwrap();
        let mut template = ArStreamPlan::from_graph(&graph).unwrap();
        parameterize_slow(&mut template, capacity, tile, true, true).unwrap();
        let first = positioned_slow(&template, 0, tile, tile, capacity).unwrap();
        let tail = positioned_slow(&template, tile, tile, 2, capacity).unwrap();
        for (first, tail) in first.phases.iter().zip(tail.phases.iter()) {
            match (first, tail) {
                (ArStreamPhase::Network(a), ArStreamPhase::Network(b)) => {
                    assert!(std::sync::Arc::ptr_eq(a, b));
                }
                (ArStreamPhase::KvWrites(a), ArStreamPhase::KvWrites(b)) => {
                    assert_eq!(a.position + a.key.geometry.frames, b.position);
                    assert_eq!(b.position + b.key.geometry.frames, 6);
                    assert_eq!(b.key.geometry.row_bytes * 2, b.key.geometry.source_pitch_bytes);
                }
                _ => panic!("template changed its stream schedule"),
            }
        }
    }

    #[test]
    fn bucket_graph_is_constant_across_distinct_logical_positions() {
        let config = FishModelConfig::synthetic_dual_ar_fixture();
        let mut plan = ArStreamPlan::from_graph(
            &TransformerIrFactory::new(&config)
                .unwrap()
                .slow_decode(8)
                .unwrap(),
        )
        .unwrap();
        assert!(positioned_slow_decode(&plan, 5, 8).is_err());
        parameterize_slow_decode(&mut plan, 8).unwrap();
        let p5 = positioned_slow_decode(&plan, 5, 8).unwrap();
        let p8 = positioned_slow_decode(&plan, 8, 8).unwrap();
        let networks = |p: &ArStreamPlan| {
            p.phases
                .iter()
                .filter_map(|phase| match phase {
                    ArStreamPhase::Network(net) => Some(format!("{net:?}")),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(networks(&p5), networks(&p8));
        let keys = |p: &ArStreamPlan| -> Vec<String> {
            p.phases
                .iter()
                .filter_map(|phase| match phase {
                    ArStreamPhase::Network(network) => Some(
                        crate::trtx_cache::EngineIdentity::for_blueprint(
                            network,
                            &"0".repeat(64),
                            "sm89",
                            "rtx1.7",
                            "driver",
                            "fp32",
                            "source-1.5-bucketed-slow-v1",
                            "build",
                        )
                        .unwrap()
                        .key()
                        .unwrap(),
                    ),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(keys(&p5), keys(&p8));
        for (pos, candidate) in [(4, p5), (7, p8)] {
            for phase in candidate.phases {
                if let ArStreamPhase::KvWrites(writes) = phase {
                    assert_eq!(writes.position, pos);
                    assert_eq!(
                        writes.key.geometry.destination_offset_bytes,
                        pos * writes.key.geometry.row_bytes
                    );
                }
            }
        }
        assert!(positioned_slow_decode(&plan, 9, 8).is_err());
        assert!(positioned_slow_decode(&plan, 0, 8).is_err());
    }

    #[test]
    fn dynamic_rope_and_mask_match_static_position_and_hide_future_kv() {
        let config = FishModelConfig::synthetic_dual_ar_fixture();
        for active_len in [1, 5, 8] {
            let (cos, sin, mask) =
                decode_control_bytes(active_len, 8, config.slow.head_dim(), config.rope_base)
                    .unwrap();
            let static_rope =
                fish_rope_coefficients(active_len - 1, 1, config.slow.head_dim(), config.rope_base)
                    .unwrap();
            assert_eq!(
                cos,
                static_rope
                    .cosine
                    .iter()
                    .flat_map(|n| n.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                sin,
                static_rope
                    .signed_sine
                    .iter()
                    .flat_map(|n| n.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            let actual = mask
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            assert!(actual[..active_len].iter().all(|&v| v == 0.0));
            assert!(actual[active_len..].iter().all(|&v| v == -1.0e9));
        }
    }
}
