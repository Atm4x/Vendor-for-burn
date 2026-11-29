use std::{path::Path, path::PathBuf, sync::Arc};

use f5_tts_native::{
    Result,
    backend::{
        trtx_cuda::CudaRuntimeIo,
        trtx_factory::{TrtAttentionPrecision, TrtDirectFactory, TrtModelFiles},
        trtx_text::{
            CrossLingualTextOptions, StandardTextOptions, TrtKernelFactory, TrtVoice, TrtWarmBank,
            synthesize_cross_lingual, synthesize_standard_text,
        },
    },
    cfm::SamplingConfig,
    hyphenation::EnglishHyphenator,
    pinyin::ChinesePinyin,
    reference::ReferenceAudio,
    vocab::Vocabulary,
};
use native_worker_ipc::runtime::configure_native_libraries;

pub struct Libraries {
    pub tensorrt: PathBuf,
    pub cuda: PathBuf,
    pub ordinal: usize,
}

pub struct TrtRuntime {
    engines: TrtWarmBank,
    vocabulary: Vocabulary,
    pinyin: Arc<ChinesePinyin>,
    cross_lingual: bool,
}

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
        let mut factory = TrtDirectFactory::new(TrtModelFiles {
            dit_checkpoint: dit.to_owned(),
            vocos_checkpoint: vocos.to_owned(),
            speed_checkpoint: speed.map(Path::to_owned),
            cuda_runtime: libraries.cuda.clone(),
            tensorrt_rtx: libraries.tensorrt.clone(),
            vocabulary_size: vocabulary.size(),
            workspace_bytes: 512 << 20,
            device_ordinal: libraries.ordinal,
        })?
        .with_attention_precision(TrtAttentionPrecision::FusedFp16);
        factory.validate_model()?;
        Ok(Self {
            engines: TrtWarmBank::with_factory(Box::new(factory), 2)?,
            vocabulary,
            pinyin: Arc::new(ChinesePinyin::bundled()?),
            cross_lingual: speed.is_some(),
        })
    }

    pub fn synthesize(
        &mut self,
        reference: &ReferenceAudio,
        reference_text: &str,
        text: &str,
        seed: u64,
        sampling: SamplingConfig,
    ) -> Result<Vec<f32>> {
        if self.cross_lingual {
            let english = EnglishHyphenator::us_english()?;
            synthesize_cross_lingual(
                &mut self.engines,
                reference,
                text,
                &self.vocabulary,
                self.pinyin.clone(),
                &english,
                CrossLingualTextOptions {
                    user_speed: 1.0,
                    fixed_seconds: None,
                    cross_fade_seconds: 0.15,
                    seed,
                    sampling,
                },
            )
        } else {
            synthesize_standard_text(
                &mut self.engines,
                TrtVoice {
                    audio: reference,
                    transcript: reference_text,
                },
                text,
                &self.vocabulary,
                self.pinyin.clone(),
                StandardTextOptions {
                    speed: 1.0,
                    fixed_seconds: None,
                    cross_fade_seconds: 0.15,
                    seed,
                    sampling,
                },
            )
        }
    }
}
