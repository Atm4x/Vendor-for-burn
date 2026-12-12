//! One TensorRT-RTX profile per F5 graph. Only sequence lengths change between calls.
use std::{rc::Rc, sync::OnceLock, time::Instant};

use super::{
    trtx_cuda::CudaRuntimeIo,
    trtx_factory::TrtDirectFactory,
    trtx_native::{constant, dims, fail, reshape},
    trtx_session::{SessionShape, TrtF5Session, TrtGraphExecutor},
    trtx_text::TrtChunkKernel,
};
use crate::{F5Error, Result, cfm::SamplingConfig, reference::ReferenceAudio};
use trtx::{
    Builder, BuilderConfig, CudaEngine, DataType, DynamicShapesKernelSpecializationStrategy,
    ExecutionContext, Logger, NetworkDefinition, OptProfileSelector, Runtime, Tensor,
    trtx_sys::Dims64,
};

const MAX_FRAMES: usize = 8192;

#[derive(Clone, Copy)]
pub(super) enum Graph {
    Cfm,
    Vocos,
    Speed,
}

impl Graph {
    fn max_frames(self) -> usize {
        match self {
            Self::Speed => {
                crate::reference::MAX_REFERENCE_SECONDS * crate::mel::SAMPLE_RATE
                    / crate::mel::HOP_SIZE
                    + 1
            }
            _ => MAX_FRAMES,
        }
    }

    fn optimum(self) -> usize {
        match self {
            Self::Cfm => 1536,
            Self::Vocos => 512,
            Self::Speed => 1024,
        }
    }

    fn inputs(self, frames: usize) -> Vec<(&'static str, Dims64)> {
        let f = dims(frames);
        let mel = || Dims64::from_slice(&[1, f, 100]);
        match self {
            Self::Cfm => vec![
                ("state", mel()),
                ("base_state", mel()),
                ("condition", mel()),
                ("tokens", Dims64::from_slice(&[2, f])),
                ("text_mask", Dims64::from_slice(&[2, f])),
                ("reference_mask", Dims64::from_slice(&[1, f, 1])),
            ],
            Self::Vocos => vec![("mel", mel())],
            Self::Speed => vec![
                ("mel", mel()),
                ("valid_frames", Dims64::from_slice(&[1, f])),
            ],
        }
    }

    pub(super) fn configure(self, builder: &mut Builder, config: &mut BuilderConfig) -> Result<()> {
        let mut profile = builder.creata_optimization_profile().map_err(fail)?;
        let opt = self.optimum();
        for (selector, frames) in [
            (OptProfileSelector::kMIN, 1),
            (OptProfileSelector::kOPT, opt),
            (OptProfileSelector::kMAX, self.max_frames()),
        ] {
            for (name, shape) in self.inputs(frames) {
                profile
                    .set_dimensions(name, selector, &shape)
                    .map_err(fail)?;
            }
        }
        config
            .add_optimization_profile(&mut profile)
            .map_err(fail)?;
        Ok(())
    }

    fn bind(self, ctx: &mut ExecutionContext, frames: usize) -> Result<()> {
        check_frames(frames)?;
        if frames > self.max_frames() {
            return Err(F5Error::InvalidShape("F5 reference exceeds speed profile"));
        }
        for (name, shape) in self.inputs(frames) {
            ctx.set_input_shape(name, &shape).map_err(fail)?;
        }
        let (name, expected) = self.output(frames);
        let actual = ctx.tensor_shape(name).map_err(fail)?;
        if actual.nbDims != expected.len() as i32 || actual.d[..expected.len()] != expected {
            return Err(F5Error::InvalidShape(
                "Unexpected dynamic TensorRT output dimensions",
            ));
        }
        Ok(())
    }

    fn output(self, frames: usize) -> (&'static str, Vec<i64>) {
        match self {
            Self::Cfm => ("next_state", vec![1, dims(frames), 100]),
            Self::Vocos => (
                "spectral_head",
                vec![1, dims(frames), dims(super::trtx_vocos::HEAD_CHANNELS)],
            ),
            Self::Speed => ("logits", vec![1, dims(crate::cross_lingual::SPEED_CLASSES)]),
        }
    }
}

fn check_frames(frames: usize) -> Result<()> {
    if !(1..=MAX_FRAMES).contains(&frames) {
        return Err(F5Error::InvalidShape(
            "F5 TensorRT sequence must have 1..=8192 frames",
        ));
    }
    Ok(())
}

pub(super) fn gather<'a>(
    net: &mut NetworkDefinition<'a>,
    x: Tensor<'a>,
    axis: i32,
    indices: impl ExactSizeIterator<Item = i32>,
) -> Result<Tensor<'a>> {
    let ids = net
        .add_constant_owned(
            &[dims(indices.len())],
            indices.flat_map(i32::to_le_bytes).collect(),
            DataType::kINT32,
            None,
        )
        .map_err(fail)?
        .output(net, 0)
        .map_err(fail)?;
    net.add_gather(&x, &ids, axis)
        .map_err(fail)?
        .output(net, 0)
        .map_err(fail)
}

/// Select exactly T positions on the device, without rounding or padding the utterance.
pub(super) struct Positions<'a> {
    pub(super) count: usize,
    ids: Option<Tensor<'a>>,
}

impl<'a> Positions<'a> {
    pub(super) fn new(
        net: &mut NetworkDefinition<'a>,
        input: Tensor<'a>,
        frames: usize,
    ) -> Result<Self> {
        if input.dimensions(net).map_err(fail)?[1] != -1 {
            return Ok(Self {
                count: frames,
                ids: None,
            });
        }
        let shape = net
            .add_shape(&input)
            .map_err(fail)?
            .output(net, 0)
            .map_err(fail)?;
        let length = gather(net, shape, 0, std::iter::once(1))?;
        let ids = net
            .add_constant_owned(
                &[dims(MAX_FRAMES)],
                (0..MAX_FRAMES as i32).flat_map(i32::to_le_bytes).collect(),
                DataType::kINT32,
                None,
            )
            .map_err(fail)?
            .output(net, 0)
            .map_err(fail)?;
        let mut slice = net.add_slice(&ids, &[0], &[1], &[1]).map_err(fail)?;
        slice.set_input(net, 2, &length).map_err(fail)?;
        Ok(Self {
            count: MAX_FRAMES,
            ids: Some(slice.output(net, 0).map_err(fail)?),
        })
    }

    pub(super) fn table(
        &self,
        net: &mut NetworkDefinition<'a>,
        width: usize,
        values: &[f32],
    ) -> Result<Tensor<'a>> {
        let table = constant(net, &[dims(self.count), dims(width)], values)?;
        let prefix = match self.ids {
            None => table,
            Some(ids) => net
                .add_gather(&table, &ids, 0)
                .map_err(fail)?
                .output(net, 0)
                .map_err(fail)?,
        };
        reshape(net, prefix, &[1, -1, dims(width)])
    }
}

struct Engine {
    context: ExecutionContext<'static>,
    _engine: CudaEngine<'static>,
}

impl Engine {
    fn load(runtime: &mut Runtime<'static>, image: Vec<u8>) -> Result<Self> {
        let mut engine = runtime.deserialize_cuda_engine(&image).map_err(fail)?;
        let mut config = engine.create_runtime_config().map_err(fail)?;
        config.set_dynamic_shapes_kernel_specialization_strategy(
            DynamicShapesKernelSpecializationStrategy::kNONE,
        );
        if config.dynamic_shapes_kernel_specialization_strategy()
            != DynamicShapesKernelSpecializationStrategy::kNONE
        {
            return Err(F5Error::ModelExecution(
                "TensorRT could not disable per-shape compilation".into(),
            ));
        }
        let context = engine
            .create_execution_context_with_config(Rc::new(config))
            .map_err(fail)?;
        Ok(Self {
            context,
            _engine: engine,
        })
    }
}

/// Contexts drop before their engines, then the shared runtime. The process logger outlives all three.
pub struct DynamicTrt {
    cfm: Engine,
    vocos: Engine,
    speed: Option<Engine>,
    _runtime: Runtime<'static>,
    factory: TrtDirectFactory,
}

impl DynamicTrt {
    pub fn load(factory: TrtDirectFactory) -> Result<Self> {
        static LOGGER: OnceLock<std::result::Result<Logger, String>> = OnceLock::new();
        let start = Instant::now();
        let images = factory.compile(
            factory.shape(Graph::Speed.optimum(), Graph::Cfm.optimum())?,
            true,
        )?;
        let built = start.elapsed();
        let logger = LOGGER
            .get_or_init(|| Logger::stderr().map_err(|error| error.to_string()))
            .as_ref()
            .map_err(|message| F5Error::ModelExecution(message.clone()))?;
        let mut runtime = Runtime::new(logger).map_err(fail)?;
        let cfm = Engine::load(&mut runtime, images.cfm)?;
        let vocos = Engine::load(&mut runtime, images.vocos)?;
        let speed = images
            .speed
            .map(|image| Engine::load(&mut runtime, image))
            .transpose()?;
        eprintln!(
            "F5 TensorRT model and plan build {built:.3?}, engine initialization {:.3?}",
            start.elapsed() - built
        );
        Ok(Self {
            cfm,
            vocos,
            speed,
            _runtime: runtime,
            factory,
        })
    }

    fn session(
        &mut self,
        shape: SessionShape,
    ) -> Result<TrtF5Session<CudaRuntimeIo, TrtGraphExecutor<'_, 'static>>> {
        let io = CudaRuntimeIo::open(&self.factory.files.cuda_runtime)?;
        let executor = TrtGraphExecutor {
            cfm: &mut self.cfm.context,
            vocos: &mut self.vocos.context,
            speed: self.speed.as_mut().map(|s| &mut s.context),
            cfm_shape: shape.cfm,
            vocos_shape: shape.vocos,
            speed_shape: shape.speed,
        };
        TrtF5Session::open(io, executor, shape)
    }
}

impl TrtChunkKernel for DynamicTrt {
    fn target_frames(
        &self,
        reference: &ReferenceAudio,
        tokens: usize,
        requested: usize,
    ) -> Result<usize> {
        let frames = crate::model::MelFrames::new(
            reference.samples.len() / crate::mel::HOP_SIZE + 1,
            requested,
            tokens,
        )?
        .target;
        check_frames(frames)?;
        Ok(frames)
    }

    fn synthesize_chunk(
        &mut self,
        reference: &ReferenceAudio,
        tokens: &[i32],
        target_frames: usize,
        noise: &[f32],
        sampling: SamplingConfig,
    ) -> Result<Vec<f32>> {
        let frames = reference.samples.len() / crate::mel::HOP_SIZE + 1;
        let shape = self.factory.shape(frames, target_frames)?;
        Graph::Cfm.bind(&mut self.cfm.context, target_frames)?;
        Graph::Vocos.bind(&mut self.vocos.context, shape.vocos.frames)?;
        self.session(shape)?
            .synthesize_chunk(reference, tokens, target_frames, noise, sampling)
    }

    fn predict_reference_speed(&mut self, reference: &ReferenceAudio) -> Result<f32> {
        let frames = reference.samples.len() / crate::mel::HOP_SIZE + 1;
        let shape = self.factory.shape(frames, frames + 1)?;
        let speed = self
            .speed
            .as_mut()
            .ok_or(F5Error::InvalidConfiguration("Missing F5 speed engine"))?;
        Graph::Speed.bind(&mut speed.context, frames)?;
        self.session(shape)?.predict_reference_speed(reference)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_profile_covers_worker_references_and_dynamic_audio() {
        assert_eq!(Graph::Speed.max_frames(), 1126);
        for graph in [Graph::Cfm, Graph::Speed, Graph::Vocos] {
            assert!(graph.optimum() <= graph.max_frames());
            for n in [1, 94, graph.optimum(), graph.max_frames()] {
                for (_, shape) in graph.inputs(n) {
                    assert_eq!(shape.d[1], dims(n));
                }
            }
        }
        assert!(check_frames(0).is_err());
        assert!(check_frames(MAX_FRAMES + 1).is_err());
    }

    #[test]
    fn cfg_and_vocoder_use_different_lengths_without_padding() {
        let cfm = Graph::Cfm.inputs(1311);
        let tokens = cfm.iter().find(|(name, _)| *name == "tokens").unwrap();
        assert_eq!(tokens.1.d[..2], [2, 1311]);
        assert_eq!(Graph::Cfm.output(1311).1, [1, 1311, 100]);
        assert_eq!(Graph::Vocos.output(1311 - 1116).1, [1, 195, 1026]);
        assert_eq!(Graph::Speed.output(1116).1, [1, 32]);
    }
}
