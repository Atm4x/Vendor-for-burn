# F5-TTS on TensorRT-RTX 1.7

The Windows worker with `worker-trt` selects this path for `--backend trt`.
It uses the existing explicit CUDA runtime and TensorRT-RTX DLL paths, GPU
selection and IPC contract. The installer and checkpoint format are unchanged.

## Lifetime and shapes

Each model load builds a CFM step engine, a Vocos engine and, for
Cross-Lingual, a speed estimator. Their contexts stay alive through warmup
and every inference. There is no on-disk plan cache. Reloading the model
or restarting the worker incurs a build again. Keep the worker loaded when
switching voices. The fixed-shape library API remains available separately.

| Graph | Frame axis | Minimum | Optimum | Maximum |
| --- | --- | ---: | ---: | ---: |
| CFM | Full utterance including the reference | 1 | 1536 | 8192 |
| Vocos | Generated part only | 1 | 512 | 8192 |
| Speed | Reference only | 1 | 1024 | 1126 |

The speed bound comes from the existing 12 second reference limit at 24 kHz
and a 256 sample hop. The worker rejects an out-of-profile chunk. It never
rounds the length to the optimum. The runtime verifies the resolved output
dimensions before binding the request buffers.

The position tables are indexed by the live sequence length. RoPE uses a
shared coefficient table and adjacent channel permutation. The seven-tap
depthwise filters use shifted channel products. The dense seven-tap Vocos
embedding uses one patch projection. Both retain the original weights and
zero padding. The 31-tap grouped convolutions stay native. TensorRT shape
specialization is disabled on every context. This also avoids retaining
a second copy of the DiT weights for a different reference.

## Precision by model

Russian keeps FusedFp16. Cross-Lingual now uses AttentionFp16, which also
casts the operands of the query, key, value and attention output projections
to FP16. Its feed-forward matrix products stay FP32. The two models share
the same dynamic shape profiles. See [the comparison with native CUDA](CUDA_TENSOR_CORES.md)
for updated measurements. The table below describes the earlier FusedFp16
configuration at `d4fe8a36`.

## Measurements on Windows, 2026-12-12

RTX 4060, Rust 1.100.0 release worker. The baseline was the same worker at
`7543dfc6` using shape-specific TRT engines. Both used the same weights,
VoiceSet short WAVs, seed 42, 16 steps, default CFG and FusedFp16 attention.
Only Q, K and V are cast to half for attention. Projections, weights and
residuals stay FP32. Timing covers complete IPC commands with 24 kHz PCM
output. RTF divides wall time by generated audio duration, excluding the
reference. These are individual runs on a shared desktop GPU.

| New process | Plan build | Engine initialization | Entire load | Warmup |
| --- | ---: | ---: | ---: | ---: |
| Russian | 7.400 s | 3.304 s | 11.827 s | 0.316 s |
| Cross-Lingual | 8.568 s | 5.084 s | 14.799 s | 0.477 s |

Plan build includes network construction and serialization. Initialization
includes deserialization and context creation. Both are included in load,
which also reads the checkpoints. The OS and driver caches were left intact.
Weight I/O can dominate load on a cold drive. In a separate Cross-Lingual
development run, full load reached 49.84 s.

| Request in order | Audio s | Previous s | Dynamic s | Dynamic RTF |
| --- | ---: | ---: | ---: | ---: |
| RU Crazy first | 1.813 | 11.616 | 1.714 | 0.945 |
| RU Kind switch | 1.440 | 12.106 | 1.698 | 1.179 |
| RU Kind repeat | 1.440 | 1.881 | 1.662 | 1.154 |
| RU Crazy long | 5.899 | 12.542 | 2.323 | 0.394 |
| RU Crazy long repeat | 5.899 | 2.623 | 2.221 | 0.377 |
| RU Crazy short again | 1.813 | — | 1.730 | 0.954 |
| RU Cappie switch | 2.176 | — | 1.485 | 0.682 |
| Cross-Lingual Crazy first | 2.389 | 24.554 | 1.855 | 0.776 |
| Cross-Lingual Crazy repeat | 2.389 | 2.058 | 1.782 | 0.746 |
| Cross-Lingual Kind switch | 1.984 | — | 1.802 | 0.908 |

Previous RU load and warmup took 1.106 and 9.518 seconds. That warmup
prepared only the synthetic input shape. The large improvement on new
inputs comes primarily from removing engine builds. The repeated long
request improved by about 15% in this run.

Prompts were “Проверка синтеза речи.”, “Сегодня за окном идёт снег, а мы
с тобой сидим на кухне и пьём горячий чай.” and “Hello, how are you today?”.

## Validation

Repeated requests and returns to a previous voice with the same seed gave
identical WAV hashes in the new worker. The four matched baseline pairs
(Crazy short, Kind short, Crazy long and Cross-Lingual Crazy) had equal
lengths. Sample correlations were 0.985, 0.948, 0.968 and 0.999 respectively.
Relative magnitude spectrum errors were 5.15%, 8.36%, 4.98% and 1.05%
(1024 sample Hann window, hop 256, Frobenius norm). GigaAM v3 E2E RNNT
recognized every word of the RU prompts for Crazy, Kind and Cappie.
These checks do not establish perceptual voice or prosody equivalence.

In separate CUPTI runs the module-loaded callback captured the size and
a rolling 64-bit hash of every cubin. After load, all five RU events and
all eight Cross-Lingual events, including warmup, showed the same 31,984
byte module (hash 0312d50123c3110a, h = 131*h + unsigned byte starting at
zero). The runtime still loads this same binary for new lengths. No new
cubin hash appeared after warmup across Crazy, Kind, Cappie and the longer
RU prompt. This observation is specific to the tested driver and shapes.
The original dynamic prototype with native seven-tap convolutions loaded
distinct cuDNN depthwise kernels at different lengths.
