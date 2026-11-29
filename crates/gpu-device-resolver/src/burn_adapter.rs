use crate::{Backend, DiscoveredGpu, GpuId, ResolveError, ResolvedGpu};
use burn::tensor::Device;

pub fn enumerate_burn(backend: Backend) -> Result<Vec<DiscoveredGpu>, ResolveError> {
    #[cfg(any(feature = "cuda", feature = "wgpu"))]
    {
        ensure_backend(backend)?;
        crate::enumerate_cubecl(backend, crate::WgpuApi::Auto)
    }
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    Err(ResolveError::BackendNotCompiled(backend))
}

#[cfg(any(feature = "cuda", feature = "wgpu"))]
fn ensure_backend(backend: Backend) -> Result<(), ResolveError> {
    match backend {
        #[cfg(feature = "cuda")]
        Backend::Cuda => Ok(()),
        #[cfg(feature = "wgpu")]
        Backend::Wgpu => Ok(()),
        #[allow(unreachable_patterns)]
        _ => Err(ResolveError::BackendNotCompiled(backend)),
    }
}

pub fn resolve_burn(backend: Backend, id: GpuId) -> Result<ResolvedGpu<Device>, ResolveError> {
    #[cfg(any(feature = "cuda", feature = "wgpu"))]
    {
        ensure_backend(backend)?;
        let resolved = crate::resolve_cubecl(backend, id, crate::WgpuApi::Auto)?;
        Ok(ResolvedGpu {
            device: Device::new(resolved.device),
            info: resolved.info,
        })
    }
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    {
        let _ = id;
        Err(ResolveError::BackendNotCompiled(backend))
    }
}
