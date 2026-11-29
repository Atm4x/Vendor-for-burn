use crate::{Backend, GpuId, PhysicalDevice, ResolveError, ResolvedGpu, select};
use cudarc::driver::{result, sys};
use std::ffi::CStr;

/// Resolve in the CUDA driver ordinal namespace, without creating CUDA contexts.
pub fn resolve_cuda_ordinal(id: GpuId) -> Result<ResolvedGpu<usize>, ResolveError> {
    let backend = Backend::Cuda;
    let entries = std::panic::catch_unwind(|| {
        let failed = |_| ResolveError::EnumerationFailed(backend);
        result::init().map_err(failed)?;
        let count = result::device::get_count().map_err(failed)?;
        let mut entries = Vec::new();
        for ordinal in 0..count {
            let device = result::device::get(ordinal).map_err(failed)?;
            let name = result::device::get_name(device).map_err(failed)?;
            let mut physical = PhysicalDevice::default();
            let mut pci = [0; 32];
            if unsafe { sys::cuDeviceGetPCIBusId(pci.as_mut_ptr(), pci.len() as i32, device) }
                == sys::CUresult::CUDA_SUCCESS
            {
                physical.pci_address = unsafe { CStr::from_ptr(pci.as_ptr()) }
                    .to_str()
                    .ok()
                    .and_then(|value| value.parse().ok());
            }
            #[cfg(windows)]
            {
                let mut luid = [0u8; 8];
                let mut node_mask = 0;
                if unsafe { sys::cuDeviceGetLuid(luid.as_mut_ptr().cast(), &mut node_mask, device) }
                    == sys::CUresult::CUDA_SUCCESS
                {
                    physical.luid = Some(luid);
                }
            }
            entries.push((ordinal as usize, name, physical));
        }
        Ok::<_, ResolveError>(entries)
    })
    .map_err(|_| ResolveError::EnumerationFailed(backend))??;
    select(backend, id, entries)
}
