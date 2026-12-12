use f5_tts_native::{
    Result,
    backend::{
        dynamic_cuda::{CudaPrecision, DynamicCuda},
        trtx_text::{
            CrossLingualTextOptions, StandardTextOptions, TrtChunkKernel, TrtVoice,
            synthesize_cross_lingual, synthesize_standard_text,
        },
    },
    cfm::SamplingConfig,
    hyphenation::EnglishHyphenator,
    pinyin::ChinesePinyin,
    reference::ReferenceAudio,
    vocab::Vocabulary,
};
use std::{path::Path, sync::Arc};
pub struct TextRuntime<K> {
    engines: K,
    vocabulary: Vocabulary,
    pinyin: Arc<ChinesePinyin>,
    cross_lingual: bool,
}

pub type CudaRuntime = TextRuntime<DynamicCuda>;
impl CudaRuntime {
    pub fn load(
        index: usize,
        precision: CudaPrecision,
        dit: &Path,
        vocos: &Path,
        vocab: &Path,
        speed: Option<&Path>,
    ) -> Result<Self> {
        let vocabulary = Vocabulary::from_path(vocab)?;
        let engines = DynamicCuda::load_with_precision(
            index,
            dit,
            vocos,
            speed,
            vocabulary.size(),
            precision,
        )?;
        Self::new(engines, vocabulary, speed.is_some())
    }
}
impl<K: TrtChunkKernel> TextRuntime<K> {
    pub fn new(engines: K, vocabulary: Vocabulary, cross_lingual: bool) -> Result<Self> {
        Ok(Self {
            engines,
            vocabulary,
            cross_lingual,
            pinyin: Arc::new(ChinesePinyin::bundled()?),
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
