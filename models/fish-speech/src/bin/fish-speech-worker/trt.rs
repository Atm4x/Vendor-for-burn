use std::{fs::File, io, path::PathBuf};

use cudarc::driver::{CudaContext, sys};
use fish_speech_core::cpu_weighted_ar::SelectionMode;
use fish_speech_vendor::{
    cuda_model_runtime::{CudaRuntimeOptions, HybridTrtFishModel},
    model_runtime::LoadedFishArtifacts,
};
use native_worker_ipc::runtime::configure_native_libraries;
use sha2::{Digest, Sha256};

const MIB: usize = 1 << 20;
const MAX_DEVICE_MEMORY_BYTES: usize = 7 << 30;

pub struct TrtLaunch {
    pub library: PathBuf,
    pub cuda_runtime: Option<PathBuf>,
    pub cache: PathBuf,
    pub capture_cuda_graphs: bool,
}

impl TrtLaunch {
    pub fn load(
        &self,
        weights: LoadedFishArtifacts,
        ordinal: usize,
        seed: u64,
    ) -> Result<HybridTrtFishModel, String> {
        let libraries: Vec<_> = self
            .cuda_runtime
            .iter()
            .chain([&self.library])
            .cloned()
            .collect();
        configure_native_libraries("cuda", None, &libraries)?;
        trtx::dynamically_load_tensorrt(Some(&self.library)).map_err(|error| error.to_string())?;

        let device = CudaContext::new(ordinal).map_err(|error| error.to_string())?;
        let name = device.name().map_err(|error| error.to_string())?;
        let (major, minor) = device
            .compute_capability()
            .map_err(|error| error.to_string())?;
        let (free, _) = device.mem_get_info().map_err(|error| error.to_string())?;
        let mut driver = 0;
        let status = unsafe { sys::cuDriverGetVersion(&mut driver) };
        if status != sys::CUresult::CUDA_SUCCESS {
            return Err(format!("cuDriverGetVersion failed: {status:?}"));
        }

        let mut file = File::open(&self.library).map_err(|error| error.to_string())?;
        let mut hash = Sha256::new();
        io::copy(&mut file, &mut hash).map_err(|error| error.to_string())?;
        let version = format!("{:x}", hash.finalize());
        let client = cubecl::Device::cuda(ordinal)
            .map_err(|error| error.to_string())?
            .client();
        weights
            .into_hybrid_trt_model(
                client,
                CudaRuntimeOptions {
                    device_ordinal: ordinal,
                    engine_cache_dir: self.cache.clone(),
                    engine_cache_per_engine_bytes: 4 << 30,
                    engine_cache_resident_bytes: 5 << 30,
                    workspace_bytes: 256 * MIB,
                    device_memory_limit_bytes: free
                        .saturating_sub(256 * MIB)
                        .min(MAX_DEVICE_MEMORY_BYTES),
                    max_profiled_new_tokens: 2048,
                    reusable_dual_ar: true,
                    capture_cuda_graphs: self.capture_cuda_graphs,
                    gpu_identity: format!("{name}-sm{major}{minor}"),
                    tensorrt_version: version,
                    driver_version: driver.to_string(),
                    precision: if major >= 8 { "mixed-bf16" } else { "fp32" }.into(),
                    build_flags: "worker-workspace256MiB".into(),
                },
                seed,
                SelectionMode::Sample,
            )
            .map_err(|error| error.to_string())
    }
}
