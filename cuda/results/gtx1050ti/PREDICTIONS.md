# Predictions before the first GPU run of WeightLab/dfloat11 (GTX 1050 Ti)

Written 2026-10-26, before any run on this GPU; committed before it. Machine: the author's desktop (NVIDIA GeForce
GTX 1050 Ti, compute capability 6.1, 4 GiB, 6 SMs, driver 560.94, CUDA 12.6 in WSL2). Model: Qwen3-0.6B (revision
c1899de289a04d12100db370d81485cdf75e47ca), compressed by df11pack 0.1.0 in its default mode.

Two parts: (1) `bench.py`, both kernels alone on every unit, each checked bit for bit against the source weights;
(2) `e2e_clone.py`, the WeightLab/dfloat11 clone (commit 974238c, v2 decoder integrated as the default) loaded
with `decoder="official"` and then `decoder="v2"`, greedy generation.

Inputs to these guesses: the decoder has been run only on compute capability 8.0 or newer (README "Tested on");
its speed against the official kernel varied by GPU: 1.57x on an RTX 3090, 0.96-0.97x on an L40S (kernel alone),
1.26x per token on an A40 (Qwen3-8B), 0.98x per token on Qwen3-0.6B (A40).

- P1. Both kernels compile or load and run on compute capability 6.1: `decode.ptx` targets sm_52 and is JIT
  compiled; df11_decode_fast2 uses warp shuffles and `__byte_perm`, available since 3.0. Hypothesis, not checked.
- P2. Every unit of Qwen3-0.6B bit for bit against the source, for the official kernel and for version 2 at 10, 11
  and 12 bits.
- P3. Version 1 (one pass, about 55 KB of shared memory per block) fails to launch: compute capability 6.1 allows at
  most 48 KB per block.
- P4. Kernel alone, official time / version 2 (11 bits) time over all units: 1.3x, range 0.9-1.7. Low confidence:
  three earlier GPUs gave 0.96-1.57x with no explanation of the spread.
- P5. Version 2 at 10 and 11 bits within 3% of each other; 12 bits slower than 11 (as on the RTX 3090).
- P6. Inside the clone: the same 128 generated tokens with both decoders; every compressed module decoded the same
  bits by both; the mutant (version 2 with every gap read as 0) differs on every module.
- P7. Per token, official / v2 between 0.95 and the kernel ratio of P4 (the decode is only part of a token's time).

## Added 2026-10-26, during the run, before bench.py had started (run.log: still downloading)

A hypothesis for why the speedup differs between GPUs, from data already committed (estimates; bytes from the
Qwen3-0.6B DF11 files: 600,605,829 bytes of layer files for 440,401,920 weights, 1.364 bytes per weight read, plus
2 bytes per weight written, 3.364 bytes per weight in all; the same per-weight count assumed for the 8B models):

| GPU (spec bandwidth) | model | official: ms, GB/s, % of spec | v2 (11 bits): ms, GB/s, % of spec | official / v2 |
|---|---|---|---|---|
| RTX 3090 (936 GB/s) | Qwen3-0.6B | 3.778, 392, 42% | 2.572, 576, 62% | 1.47 |
| RTX 3090 (936 GB/s) | Qwen3-8B | 63.46, 434, 46% | 40.42, 682, 73% | 1.57 |
| A40 (696 GB/s) | Qwen3-8B | 69.09, 399, 57% | not measured (v1 only) | |
| L40S (864 GB/s) | DeepSeek-R1-Distill-Llama-8B | 40.31, 670, 78% | 41.81, 646, 75% | 0.96 |

H1 (hypothesis): v2 does less work per weight but moves the same bytes. Where the official kernel is limited by its
own work (RTX 3090: 42-46% of the bandwidth), v2 is faster; where the official kernel already runs near the memory
bandwidth (L40S: 78%), there is nothing left to gain and v2 ties. The L40S has about 2.9x the 3090's SM count times
clock (142 x 2.52 GHz against 82 x 1.95 GHz, clocks from the runs' monitors) for 0.92x its bandwidth, so the same
kernel is bandwidth-bound there. The speedup is not set by how big the GPU is but by its compute / bandwidth balance.
Known confound: the L40S ran Llama/Mistral/Phi, the 3090 Qwen3; the three L40S models gave the same ratio
(0.964-0.966).

Prediction from H1 for this run: the GTX 1050 Ti (6 SMs, 112 GB/s spec) has about 0.09 SM-GHz per GB/s, less than
the 3090's 0.17, so the official kernel is bound by its own work here: below 50% of the measured copy bandwidth,
and official / v2 at least 1.4 on Qwen3-0.6B. P4 above (1.3, range 0.9-1.7) stands as written. If the ratio comes
out under 1.2 with the official kernel well below the bandwidth, H1 is wrong or incomplete.
