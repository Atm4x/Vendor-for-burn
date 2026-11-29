use crate::{
    Backend, DiscoveredGpu, GpuId, PhysicalDevice, ResolveError, ResolvedGpu, info, select,
};
use cubecl::Device;
use cubecl::device::{WgpuBackend, WgpuDevice, WgpuDeviceKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WgpuApi {
    Auto,
    Vulkan,
}

fn devices(backend: Backend, api: WgpuApi) -> Result<Vec<Device>, ResolveError> {
    let seeds = match backend {
        #[cfg(feature = "cubecl-cuda")]
        Backend::Cuda => vec![Device::Cuda(cubecl::device::CudaDevice::new(0))],
        #[cfg(feature = "cubecl-wgpu")]
        Backend::Wgpu => [
            WgpuDeviceKind::DiscreteGpu(0),
            WgpuDeviceKind::IntegratedGpu(0),
            WgpuDeviceKind::VirtualGpu(0),
            WgpuDeviceKind::Other(0),
        ]
        .into_iter()
        .map(|kind| {
            Device::Wgpu(WgpuDevice::new(kind).on(match api {
                WgpuApi::Auto => WgpuBackend::Auto,
                WgpuApi::Vulkan => WgpuBackend::Vulkan,
            }))
        })
        .collect(),
        #[allow(unreachable_patterns)]
        _ => return Err(ResolveError::BackendNotCompiled(backend)),
    };
    let mut devices = Vec::new();
    for seed in seeds {
        for id in Device::enumerate(seed.to_id()) {
            let device = Device::from_id(id);
            if !devices.contains(&device) {
                devices.push(device);
            }
        }
    }
    Ok(devices)
}

fn candidates(
    backend: Backend,
    api: WgpuApi,
) -> Result<Vec<(Device, String, PhysicalDevice)>, ResolveError> {
    std::panic::catch_unwind(|| {
        let mut result = Vec::new();
        for device in devices(backend, api)? {
            let client = device.client();
            let identity = &client.properties().identity;
            if let Some(physical) = &identity.physical {
                result.push((
                    device,
                    identity.name.clone(),
                    PhysicalDevice {
                        pci_address: physical.pci_address.map(|pci| crate::PciAddress {
                            domain: pci.domain,
                            bus: pci.bus,
                            device: pci.device,
                            function: pci.function,
                        }),
                        luid: physical.luid.map(|luid| luid.bytes()),
                    },
                ));
            }
        }
        Ok(result)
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
