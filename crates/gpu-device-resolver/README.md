# gpu-device-resolver

Small Rust SDK for selecting an **exact physical GPU** independently of inference backends without exposing runtime-specific device indices to the caller.

The caller owns an OS-provided identifier: `pci:0000:01:00.0`. A Windows session-local `luid:7856341201000000` is supported as a second, non-persistent selector. Both refer to physical devices; neither encodes a CUDA/WGPU index.

## API

```rust
use gpu_device_resolver::{Backend, GpuId, enumerate_burn, resolve_burn};

let pci: GpuId = "pci:0000:01:00.0".parse()?;
let selected = resolve_burn(Backend::Cuda, pci)?;
let device = selected.device;
```

`enumerate_burn(Backend::Wgpu)` returns names and available PCI/LUID identifiers. The worker chooses the backend, not the caller of the physical device selector. All adapters use the same strict physical-identity matching policy, requiring **exactly one match**. No fallback to GPU 0, no matching on model name, no assumed equivalence of CUDA and WGPU indices.

On Windows, some WGPU DX12 adapters expose only a LUID, and a Vulkan adapter can expose only its PCI address. The SDK queries the OS via `D3DKMTOpenAdapterFromLuid` and `D3DKMTQueryAdapterInfo(KMTQAITYPE_ADAPTERADDRESS)` to relate the two identities. That query does not report the PCI domain, so the Windows mapping uses domain 0. If the required identifier cannot be established, the request **fails closed**. A Windows LUID changes after reboot, and a PCI address can change with PCI topology.

If a backend exposes multiple entries for the same physical card, the resolver refuses the ambiguous selection. For machines with virtualized GPUs or driver limitations that hide the physical identity, no attempt is made to guess by GPU brand or memory size.

## Runtime adapters

The default crate has no Burn, CubeCL or CUDA dependency. Enable only the features used by the executable:

| Features | Entry point | Result |
|---|---|---|
| `cuda`, `wgpu` | `resolve_burn(backend, id)` | Burn device |
| `cubecl-cuda`, `cubecl-wgpu` | `resolve_cubecl(backend, id, api)` | Native CubeCL device |
| `trt` | `resolve_cuda_ordinal(id)` | CUDA driver ordinal for TensorRT |

`WgpuApi::Vulkan` preserves explicit Vulkan selection in Fish Speech; `Auto` preserves Burn's existing API choice. CUDA ordinals are process-relative and must not be persisted as hardware identifiers. TensorRT binds the ordinal on each context/engine creation thread.

Resolve once at worker startup, before model loading. An omitted `--gpu-id` preserves the previous default; an explicit selector never falls back. CPU rejects GPU selectors. Whisper, GigaAM, OmniVoice, Silero, RVC, Fish Speech, F5, Dettato, Semantic (Qwen3) and CUDA-enabled Beat This IPC workers support this contract. GigaAM and Dettato standalone CLIs, RVC conversion and Silero JSONL also accept a physical selector. CPU-only RUAccent and Semantic Candle encoders need no resolver. Fish Speech's legacy `--gpu-index` cannot be combined with `--gpu-id`.

## RVC

```text
rvc-worker.exe --ipc-stdio --backend cuda --gpu-id pci:0000:01:00.0 --model-id rvc_v2_crazymita --model-dir ... --input-dir ... --output-dir ...
tts-with-rvc-rs.exe list-gpus cuda
tts-with-rvc-rs.exe list-gpus wgpu
tts-with-rvc-rs.exe convert --device wgpu --gpu-id pci:0000:01:00.0 ...
```

The physical GPU ID is optional for backwards compatibility; when provided it is strictly enforced before loading model weights. The RVC worker `status` reports its requested `gpu_id`. The returned `ResolvedGpu.info` describes the selected hardware. CUDA uses driver metadata and WGPU uses adapter metadata; enumeration does not create compute clients, CUDA contexts, or WGPU logical devices on unselected cards. The model initializes only its selected compute device.

## Validation

Offline unit tests cover invalid selectors, exact matching between identical GPU models, duplicates, and no fallback. Linux compilation cannot prove Windows D3DKMT behavior or CUDA/WGPU selection on a multi-GPU Windows machine. Windows CI and physical multi-GPU acceptance must be run separately. Hardware acceptance requires `list-gpus`, positive and negative GPU selectors, and verification that the output was generated on the chosen card on a machine with at least two GPUs.
