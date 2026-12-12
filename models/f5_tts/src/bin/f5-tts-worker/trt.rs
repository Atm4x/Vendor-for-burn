use super::text::TextRuntime;
use f5_tts_native::{
    Result,
    backend::{
        trtx_cuda::CudaRuntimeIo,
        trtx_dynamic::DynamicTrt,
        trtx_factory::{TrtAttentionPrecision, TrtDirectFactory, TrtModelFiles},
    },
    vocab::Vocabulary,
};
use native_worker_ipc::runtime::configure_native_libraries;
use std::path::{Path, PathBuf};

pub struct Libraries {
    pub tensorrt: PathBuf,
    pub cuda: PathBuf,
    pub ordinal: usize,
}

pub type TrtRuntime = TextRuntime<DynamicTrt>;
impl TrtRuntime {
    pub fn load(
        libraries: &Libraries,
        dit: &Path,
        vocos: &Path,
        vocab: &Path,
        speed: Option<&Path>,
    ) -> std::result::Result<Self, String> {
        configure_native_libraries(
            "cuda",
            None,
            &[libraries.cuda.clone(), libraries.tensorrt.clone()],
        )?;
        Self::open(libraries, dit, vocos, vocab, speed).map_err(|error| error.to_string())
    }

    fn open(
        libraries: &Libraries,
        dit: &Path,
        vocos: &Path,
        vocab: &Path,
        speed: Option<&Path>,
    ) -> Result<Self> {
        CudaRuntimeIo::select_device(&libraries.cuda, libraries.ordinal)?;
        CudaRuntimeIo::load_tensorrt_rtx(&libraries.tensorrt)?;
        CudaRuntimeIo::open(&libraries.cuda)?;
        let vocabulary = Vocabulary::from_path(vocab)?;
        let factory = TrtDirectFactory::new(TrtModelFiles {
            dit_checkpoint: dit.to_owned(),
            vocos_checkpoint: vocos.to_owned(),
            speed_checkpoint: speed.map(Path::to_owned),
            cuda_runtime: libraries.cuda.clone(),
            tensorrt_rtx: libraries.tensorrt.clone(),
            vocabulary_size: vocabulary.size(),
            workspace_bytes: 512 << 20,
            device_ordinal: libraries.ordinal,
        })?
        .with_attention_precision(if speed.is_some() {
            TrtAttentionPrecision::AttentionFp16
        } else {
            TrtAttentionPrecision::FusedFp16
        });
        Self::new(DynamicTrt::load(factory)?, vocabulary, speed.is_some())
    }
}
