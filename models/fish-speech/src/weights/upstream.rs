use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek},
    path::Path,
};

use pytorch_reader::{DType, PytorchReader};
use safetensors::tensor::Dtype;
use sha2::{Digest, Sha256};

use super::{
    CheckpointData, LoadedWeights, MODEL_FAMILY, Result, TensorEntry, WEIGHT_MANIFEST_SCHEMA,
    WeightError, WeightManifest, sha256,
};

const SEMANTIC_SHA: &str = "918dc960372cc1b77bbafb14c48ef7a1634ecf75d4eb85b78607223b780d6001";
const SEMANTIC_PICKLE_SHA: &str =
    "5645999bd6d5f8d651c5c180182748509a693d9f4820a03dd223accdc7ef483f";
const FIREFLY_SHA: &str = "01b81dbf753224a156c3fe139b88bf0b9a0f54b11bee864f95e66511c3ccd754";

#[derive(Debug)]
pub(super) struct TensorBuffer {
    pub(super) dtype: Dtype,
    pub(super) bytes: Vec<u8>,
}

fn verified_file(path: &Path, size: u64, digest: &str) -> Result<File> {
    let mut file = File::open(path)?;
    if file.metadata()?.len() != size {
        return Err(WeightError::Invalid(
            "unexpected official checkpoint size".into(),
        ));
    }
    let mut hash = Sha256::new();
    let mut buf = vec![0; 128 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    if format!("{:x}", hash.finalize()) != digest {
        return Err(WeightError::Invalid(
            "official checkpoint SHA-256 mismatch".into(),
        ));
    }
    file.rewind()?;
    Ok(file)
}

struct NativeTensor {
    buffer: TensorBuffer,
    shape: Vec<usize>,
}

fn raw_tensor(tensor: &pytorch_reader::Tensor) -> Result<NativeTensor> {
    let dtype = match tensor.dtype() {
        DType::F32 => Dtype::F32,
        DType::F16 => Dtype::F16,
        DType::BF16 => Dtype::BF16,
        DType::I32 => Dtype::I32,
        DType::I64 => Dtype::I64,
        other => {
            return Err(WeightError::Invalid(format!(
                "unsupported checkpoint dtype: {other:?}"
            )));
        }
    };
    Ok(NativeTensor {
        buffer: TensorBuffer {
            dtype,
            bytes: tensor.read()?,
        },
        shape: tensor.shape().to_vec(),
    })
}

fn normalize_firefly(tensors: &mut BTreeMap<String, NativeTensor>) -> Result<()> {
    const PARAMETERIZATIONS: [(&str, &str); 2] = [
        (
            ".parametrizations.weight.original0",
            ".parametrizations.weight.original1",
        ),
        (".weight_g", ".weight_v"),
    ];
    let keys = tensors.keys().cloned().collect::<Vec<_>>();
    for (gain_suffix, value_suffix) in PARAMETERIZATIONS {
        for key in &keys {
            let Some(stem) = key.strip_suffix(gain_suffix) else {
                continue;
            };
            let gain = tensors
                .remove(key)
                .ok_or_else(|| WeightError::Invalid(format!("missing gain: {key}")))?;
            let mut value = tensors
                .remove(&format!("{stem}{value_suffix}"))
                .ok_or_else(|| {
                    WeightError::Invalid(format!("missing weight norm parameter: {stem}"))
                })?;
            let [rows, rest @ ..] = value.shape.as_slice() else {
                return Err(WeightError::Invalid(format!(
                    "invalid weight norm shape: {stem}"
                )));
            };
            if gain.buffer.dtype != Dtype::F32
                || value.buffer.dtype != Dtype::F32
                || rest.is_empty()
                || *rows == 0
                || gain.buffer.bytes.len() != rows * 4
            {
                return Err(WeightError::Invalid(format!(
                    "invalid Firefly weight norm parameters: {stem}"
                )));
            }
            let width = value.buffer.bytes.len() / rows;
            if width == 0 || width % 4 != 0 || width * rows != value.buffer.bytes.len() {
                return Err(WeightError::Invalid(format!(
                    "invalid Firefly weight norm dimensions: {stem}"
                )));
            }
            for (row, gain) in value
                .buffer
                .bytes
                .chunks_exact_mut(width)
                .zip(gain.buffer.bytes.chunks_exact(4))
            {
                let squared = row
                    .chunks_exact(4)
                    .map(|bytes| {
                        let value = f32::from_le_bytes(bytes.try_into().expect("four bytes"));
                        value * value
                    })
                    .sum::<f32>();
                let scale =
                    f32::from_le_bytes(gain.try_into().expect("four bytes")) / squared.sqrt();
                if !scale.is_finite() {
                    return Err(WeightError::Invalid(format!(
                        "invalid Firefly weight norm: {stem}"
                    )));
                }
                for bytes in row.chunks_exact_mut(4) {
                    let value = f32::from_le_bytes((&*bytes).try_into().expect("four bytes"));
                    bytes.copy_from_slice(&(value * scale).to_le_bytes());
                }
            }
            if tensors.insert(format!("{stem}.weight"), value).is_some() {
                return Err(WeightError::Invalid(format!(
                    "duplicate Firefly weight: {stem}"
                )));
            }
        }
    }
    if tensors.keys().any(|key| {
        PARAMETERIZATIONS
            .iter()
            .any(|(gain, value)| key.ends_with(gain) || key.ends_with(value))
    }) {
        return Err(WeightError::Invalid(
            "unpaired Firefly weight norm parameter".into(),
        ));
    }
    Ok(())
}

impl LoadedWeights {
    pub(crate) fn open_upstream(path: &Path, config: &[u8], semantic: bool) -> Result<Self> {
        let (component, source, size, digest, verify): (_, _, _, _, Option<fn(&[u8]) -> bool>) =
            if semantic {
                (
                    "semantic",
                    "model.pth",
                    1_275_908_030,
                    SEMANTIC_SHA,
                    Some(|bytes| sha256(bytes) == SEMANTIC_PICKLE_SHA),
                )
            } else {
                (
                    "firefly",
                    "firefly-gan-vq-fsq-8x1024-21hz-generator.pth",
                    188_518_579,
                    FIREFLY_SHA,
                    None,
                )
            };
        let file = verified_file(path, size, digest)?;
        let reader = PytorchReader::from_zip(file, verify).map_err(|error| {
            WeightError::Invalid(format!("{component} PyTorch checkpoint: {error}"))
        })?;
        let mut tensors = reader
            .keys()
            .into_iter()
            .map(|key| {
                let tensor =
                    raw_tensor(reader.get(&key).expect("reader key belongs to checkpoint"))?;
                Ok((key, tensor))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        if !semantic {
            normalize_firefly(&mut tensors)?;
        }
        let mut manifest = WeightManifest {
            schema_version: WEIGHT_MANIFEST_SCHEMA,
            model_family: MODEL_FAMILY.into(),
            component: component.into(),
            source_checkpoint_sha256: digest.into(),
            source_license: "CC-BY-NC-SA-4.0".into(),
            config_sha256: sha256(config),
            shards: BTreeMap::from([(source.into(), digest.into())]),
            tensors: BTreeMap::new(),
        };
        let tensors = tensors
            .into_iter()
            .map(|(key, tensor)| {
                manifest.tensors.insert(
                    key.clone(),
                    TensorEntry {
                        shard: source.into(),
                        dtype: format!("{:?}", tensor.buffer.dtype),
                        shape: tensor.shape,
                        sha256: sha256(&tensor.buffer.bytes),
                    },
                );
                (key, tensor.buffer)
            })
            .collect();
        manifest.validate_schema()?;
        Ok(Self {
            manifest,
            data: CheckpointData::PyTorch(tensors),
        })
    }
}
