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
