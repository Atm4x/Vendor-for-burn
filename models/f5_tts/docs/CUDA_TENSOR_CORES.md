# F5-TTS v1 on CUDA Tensor Cores

## Worker contract

With `--backend cuda`, the optional worker argument `--cuda-precision` selects
the arithmetic when loading a Russian or Cross-Lingual model.

| Value | Behavior |
| --- | --- |
| `auto` (default) | Mixed FP16 on compute capability 8.0 and newer, FP32 on older devices |
| `mixed-fp16` | Require compute capability 8.0 or newer |
| `fp32` | Use the [original dynamic FP32 path](CUDA_DYNAMIC_INFERENCE.md) |

Other backends reject this option. Library callers can use
`DynamicCuda::load_with_precision`. Existing `DynamicCuda::load` keeps FP32.
The worker uses the same NVRTC runtime, IPC payloads and checkpoints as before.

### Optional CUDA Graph replay

Add `--cuda-graph on` to the CUDA worker command line to capture one DiT
forward pass per chunk. `--cuda-graph off` is the default. Both FP32 and
mixed FP16 support the option on Russian and Cross-Lingual. In Rust, pass
`CudaOptions { precision, graph: true }` to `DynamicCuda::load_with_options`.
Graph errors are reported to the caller. There is no automatic retry.

The graph uses the actual frame count and request buffers. A GPU kernel
copies the current timestep's precomputed modulation into fixed addresses
before each replay. Euler integration runs after replay on the same stream
with the actual step size. Repeated inputs reuse the original schedule.
A one-step library call bypasses capture. The worker accepts 2 to 128 steps.

The executable graph is released after each chunk. This bounds memory and
avoids keeping pointers into previous requests. Capture and instantiation
are included in inference latency. They do not invoke NVRTC. Both modes
now use a blocking CUDA event before host readback to keep the CPU from
spinning while waiting for the GPU.

### Replay measurements on RTX 4060

Two loaded release workers alternated requests serially, reversing the
order between repetitions. Times include graph construction, the complete
IPC request and WAV output. Russian mixed FP16 medians over four runs per
case at 16 steps and seed 42 were as follows.

| Input | Graph off, s | Graph on, s |
| --- | ---: | ---: |
| Crazy short | 1.040 | 1.056 |
| Kind short | 1.009 | 0.995 |
| Crazy long | 1.401 | 1.399 |
| Cappie short | 0.851 | 0.851 |

Russian took 17.441 s off and 17.415 s on across those 16 requests.
Six Cross-Lingual requests took 6.366 s off and 6.389 s on. Neither
difference demonstrates a consistent latency benefit on this GPU.
All 29 on/off pairs had matching WAV SHA-256, including 20 Russian mixed,
6 Cross-Lingual mixed and 3 Russian FP32 pairs. The Russian sequence
also changed the schedule from 16 to 4, 7, 2 and back to 16 steps.

With the CUDA disk cache disabled, CUPTI recorded one module load in
each graph-enabled session and 84 graph launches for RU and 68 for
Cross-Lingual, including four warmup steps each. Across complete RU
step records from the start of combine through the end of Euler, summed
kernel durations covered 99.4% of the interval without replay and 99.9%
with replay. This measures gaps between kernels, not SM occupancy.
Graph capture and staging costs are included in the IPC timings above.

## Data flow

The FP32 CUPTI trace attributed 62.1% of kernel time to linear layers and
31.4% to attention. The new implementation replaces both in the 1024-channel
DiT. It compiles one module at load, packs projection weights once and
passes the exact sequence length to every invocation. It does not shorten
the reference, change CFG, skip steps, or reduce the attention window.

* Double-buffered 128 by 128 matrix products use asynchronous shared-memory
  copies and FP16 operands with FP32 MMA accumulation. The QKV epilogue
  applies RoPE and writes the attention layout. Other epilogues apply GELU
  or gated FP32 residual updates directly.
* Each attention tile handles up to 128 queries and streams 64 keys at a
  time. Online softmax uses FP32 statistics. The last tile masks invalid
  keys. The two CFG branches have disjoint ranges. There is no full score
  matrix or per-length kernel cache.
* Normalization arithmetic, block modulation, residual stream, Euler updates,
  text processing, speed estimation and Vocos retain FP32.

## Windows measurements, 2026-12-12

GeForce RTX 4060, driver 610.88, CUDA 12.8, Rust 1.100.0 release with
`worker-trt`. Host wall time covers the IPC infer request through WAV output.
RTF divides this time by generated audio duration, excluding the reference.
The paired CUDA runs used the same executable, request order, VoiceSet
short WAV and transcript, seed 42, 16 steps and default CFG. These are
individual runs on a shared desktop. The TRT run used a separate process.

| Russian request | Audio s | FP32 s | Mixed s | Speedup | Mixed RTF | TRT s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crazy short | 1.813 | 3.089 | 0.995 | 3.11x | 0.549 | 1.765 |
| Kind short | 1.440 | 2.953 | 0.939 | 3.14x | 0.652 | 1.679 |
| Crazy long | 5.899 | 4.363 | 1.283 | 3.40x | 0.218 | 2.246 |
| Cappie short | 2.176 | 2.568 | 0.764 | 3.36x | 0.351 | — |

The short text was “Проверка синтеза речи.” The long text was “Сегодня за
окном идёт снег, а мы с тобой сидим на кухне и пьём горячий чай.” Crazy used
the full 11.89 s reference. A short reply can have a higher RTF because
each DiT step processes the reference together with the generated frames.

| Backend and model | Load s | Warmup s | TRT plan build within load s |
| --- | ---: | ---: | ---: |
| CUDA FP32 RU | 2.658 | 0.177 | — |
| CUDA mixed RU | 2.918 | 0.132 | — |
| CUDA mixed Cross-Lingual | 2.959 | 0.154 | — |
| TRT RU | 11.342 | 0.417 | 7.133 |
| TRT Cross-Lingual | 15.202 | 0.425 | 9.160 |

For “Hello, how are you today?” on Cross-Lingual, CUDA mixed took 1.109 s
with Crazy and 1.086 s with Kind. TRT with FP16 attention projections took
1.391 s on a repeated Crazy request and 1.435 s switching to Kind. Earlier
TRT with FP32 projections took 1.782 s and 1.802 s respectively. The
[TRT worker](TRT_DYNAMIC_INFERENCE.md) keeps FP32 projections for Russian.
An experimental broader TRT FP16 conversion changed the magnitude spectrum
by 35% on a Kind sample relative to the prior TRT worker.

## Verification and limits

A separate CUPTI run with `CUDA_CACHE_DISABLE=1` recorded exactly one CUDA
module load per worker for RU (Crazy, Kind, Crazy long twice, Crazy, Cappie)
and Cross-Lingual (Crazy, Kind, Cappie, Crazy). Repeated requests produced
identical WAV hashes in each mode. A separate TRT trace for Cross-Lingual
showed repeated loads of the same 31,984-byte image after engine creation.
This does not establish zero internal compilation for every TRT input.

For RU, compare FP32 and mixed WAVs on all four requests at seeds 7, 42 and
123. The median relative magnitude-spectrum difference was 3.9%, with a
maximum of 18.6% on Cappie at seed 7. This is the Frobenius norm of the
difference divided by the FP32 norm, using a 1024-sample Hann window and
256-sample hop. GigaAM v3 E2E RNNT recovered the expected words on both
sides of all 12 pairs. These checks do not establish perceptual equivalence
or identical speaker similarity. Use FP32 to reproduce the prior CUDA output.

Run the GPU tests from the F5 crate with the CUDA runtime available.

```sh
cargo +1.100.0 test --release --locked --offline --features worker-trt --lib dynamic_cuda -- --ignored --test-threads=1
```

The block comparison exercises distinct CFG inputs and lengths 1, 63, 64,
65, 127, 128, 129 and 257. It checks both RMS and peak error against FP32.
Only the RTX 4060 was measured. WGPU is unchanged.
