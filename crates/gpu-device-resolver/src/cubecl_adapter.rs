use crate::{Backend, DiscoveredGpu, GpuId, PhysicalDevice, ResolveError, ResolvedGpu, info, select};
use cubecl::Device;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WgpuApi {
    Auto,
    Vulkan,
}

fn candidates(
    backend: Backend,
    api: WgpuApi,
) -> Result<Vec<(Device, String, PhysicalDevice)>, ResolveError> {
    #[cfg(not(feature = "cubecl-wgpu"))]
    let _ = api;
    std::panic::catch_unwind(|| {
        let entries: Vec<_> = match backend {
            #[cfg(feature = "cubecl-cuda")]
            Backend::Cuda => cubecl::cuda::probe_physical_devices()
                .map_err(|_| ResolveError::EnumerationFailed(backend))?
                .into_iter()
                .map(|(device, name, physical)| (Device::Cuda(device), name, physical))
                .collect(),
            #[cfg(all(feature = "cubecl-wgpu", not(target_family = "wasm")))]
            Backend::Wgpu => cubecl::wgpu::probe_physical_devices(match api {
                WgpuApi::Auto => cubecl::device::WgpuBackend::Auto,
                WgpuApi::Vulkan => cubecl::device::WgpuBackend::Vulkan,
            })
            .into_iter()
            .map(|(device, name, physical)| (Device::Wgpu(device), name, physical))
            .collect(),
            #[allow(unreachable_patterns)]
            _ => return Err(ResolveError::BackendNotCompiled(backend)),
        };
        Ok(entries.into_iter().map(|(device, name, physical)| {
            (device, name, PhysicalDevice {
                pci_address: physical.pci_address.map(|pci| crate::PciAddress {
                    domain: pci.domain,
                    bus: pci.bus,
                    device: pci.device,
                    function: pci.function,
                }),
                luid: physical.luid.map(|luid| luid.bytes()),
            })
        }).collect())
    })
    .map_err(|_| ResolveError::EnumerationFailed(backend))?
}

/// Pin the graphics API for workers whose existing kernel path requires it.
pub fn resolve_cubecl(
    backend: Backend,
    id: GpuId,
    api: WgpuApi,
) -> Result<ResolvedGpu<Device>, ResolveError> {
    select(backend, id, candidates(backend, api)?)
}

pub fn enumerate_cubecl(
    backend: Backend,
    api: WgpuApi,
) -> Result<Vec<DiscoveredGpu>, ResolveError> {
    Ok(candidates(backend, api)?
        .into_iter()
        .map(|(_, name, physical)| info(name, &physical))
        .collect())
}
