# F5-TTS v1 dynamic CUDA inference

The Windows worker selects this implementation for `--backend cuda` with
`f5_tts_ru` and `f5_tts_cross_lingual`. The IPC schema and install plan stay
the same. Use the existing CUDA 12.8 runtime directory with NVRTC and its
builtins. The worker resolves an explicit physical GPU before opening the
CUDA context. WGPU still uses Burn. See [dynamic TensorRT-RTX inference](TRT_DYNAMIC_INFERENCE.md)
for the separate TRT implementation and measurements.

The worker now defaults to the [Tensor Core implementation](CUDA_TENSOR_CORES.md)
on compute capability 8.0 and newer. The FP32 path below remains available
with `--cuda-precision fp32` and is the default on older CUDA devices.

## FP32 lifetime and numerics

* Load compiles a single CUDA module via NVRTC and uploads the checkpoint.
  All launches take the active frame count. A new voice or text can change
  allocation sizes and grid dimensions without compiling a kernel.
* The DiT time MLP and all block modulations run over the entire sampling
  timeline together. Only the current timeline is retained. Conditional
  and unconditional branches share these parameters. Text, RoPE, noise
  and reference mel buffers belong to the current request.
* Grouped position convolutions read the shifted frames directly. A packed
  QKV projection and tiled online softmax replace the intermediate score
  matrix. Each block attends to all real keys of its own CFG branch, including
  the final incomplete tile. There is no truncation of the reference.
* Weights, activations, accumulators, attention and the Euler update use
  FP32. The existing text planner, seeded noise generator, step schedule,
  Vocos waveform reconstruction and gain restoration are reused.
  Accumulation order changes the last bits. Exact PCM identity with Burn
  is not expected.

## Windows validation, 2026-12-12

RTX 4060, driver 610.88, CUDA 12.8, release build with Rust 1.100.0 and
`worker-trt`. Baseline was the installed native worker 1.0.4. The new build
was based on `bfc65872`. Both ran the same checkpoint files, reference WAV
and transcript, seed 42, 16 steps, default CFG and full 24 kHz PCM output.
The host timed the whole IPC command, including worker file I/O. RTF is
elapsed synthesis time divided by the duration of generated speech alone.

| Request | Output seconds | 1.0.4 seconds | Dynamic seconds | Dynamic RTF |
| --- | ---: | ---: | ---: | ---: |
| RU Crazy short, first after warmup | 1.813 | 53.745 | 3.184 | 1.756 |
| RU Crazy short, returning after Kind and Cappie | 1.813 | 8.688 | 3.095 | 1.707 |
| RU Crazy long, first after warmup | 5.899 | 36.070 | 4.331 | 0.734 |
| RU Crazy long, repeat | 5.899 | 11.407 | 4.369 | 0.741 |
| Cross-lingual Crazy, first after warmup | 2.389 | 47.587 | 3.179 | 1.330 |
| Cross-lingual Kind, first switch | 1.984 | 16.366 | 3.145 | 1.585 |

These are individual measurements on a desktop GPU. First calls include
compilation or tuning in 1.0.4. The two repeated RU comparisons are the
better measure of steady performance. Load and warmup are separate. RU
load took 2.68–3.50 s with cached files, then warmup took 0.17–0.20 s.
Cold checkpoint I/O can take considerably longer. The duration of the
reference still affects the cost of each attention pass.

The RU prompts were “Проверка синтеза речи.” and “Сегодня за окном идёт снег,
а мы с тобой сидим на кухне и пьём горячий чай.” The cross-lingual prompt
was “Hello, how are you today?” Use the same short WAV and paired text
per voice. For an independent switch check, disable the CUDA disk cache
for the test process and count CUDA module and library load calls with
CUPTI. Run load, warmup, several voices and texts, then repeat the first
request. Record the module count after each response and compare PCM hashes.

With `CUDA_CACHE_DISABLE=1`, CUPTI recorded one module load per process
during model loading and zero further loads during warmup or inference.
The RU sequence was Crazy, ru-01, Kind with a longer prompt, Cappie,
Crazy. The cross-lingual sequence was Kind, Crazy, Kind. Each returning
voice reproduced its initial WAV hash. This check used the same GPU by
PCI ID and the system CUDA toolkit. The unprofiled candidate runs used
the application's CUDA runtime directory.

Nsight Compute isolated a 64-key attention tile on the first RU input.
Changing the warp layout and interleaving transposed key writes cut
shared-memory store bank conflicts from 3.11 million to 0.95 million
and the replayed kernel duration from 4.15 to 3.57 ms. The sampled
FP32 projection reached 67% SM throughput. These are isolated replay
measurements, separate from the end-to-end timings above.

The six distinct matched RU and cross-lingual WAV pairs had equal lengths,
sample correlation 0.9901–0.9990 and relative magnitude-spectrum error
0.65–3.89% (1024-sample Hann window, hop 256, Frobenius norm). These checks
measure numerical similarity. Listening is still needed for a subjective
quality comparison.

## Regression tests

The three opt-in tests in `backend/dynamic_cuda/tests.rs` use deterministic
synthetic inputs with CPU references. They cover partial GEMM tiles, both
position convolution widths, CFG batch boundaries and attention lengths
on either side of 64. No checkpoint is required. Run the F5 crate's release
tests with features `worker-trt`, then repeat with the library filter
`dynamic_cuda` and test harness arguments `--ignored --test-threads=1`
on a machine with CUDA and NVRTC.
