# Predictions: fused DF11 variant 4 (one decode pass into a small per-thread buffer)

Written 2026-10-19, before the code of variant 4 exists and before any run; committed on its own (NORMS 3.1).

Background (measured, 2026-09-28, RTX A5000, Qwen3-8B, `../../../idx8-kernels/cuda/results/df11_fused/`): the best fused
variant took 3.07x the cuBLAS BF16 matvec; the DF11 format's two decode passes alone (count, then decode again and write)
took 1.85x. Decoder version 1 decoded each window once but kept ~55 KB of shared memory per block and lost to version 2
(0.87x vs 1.57x of the official kernel, README), from occupancy. New (measured on the CPU, `window_counts_qwen3-0.6b.txt`):
on 19,200 windows of Qwen3-0.6B the most symbols starting in one 8-byte window is 32 (shortest code 2 bits), so a buffer of
ceil(64 / shortest code length) bytes per thread is exact: 32 bytes, 16 KB for a 512-thread block, about 42 KB in all.

Variant 4 = variant 3 with pass 1 writing each window's symbols into its thread's buffer while counting, and pass 2 a copy
from the buffer into the stage at the prefix offset (no second decode). Used only when the buffer is at most 40 bytes
(shortest code at least 2 bits); otherwise the host uses variant 3.

All hypotheses, for the GPUs named:
- F1. Outputs bit-identical to variant 3 on every unit tested (same stage contents, same multiply), on any GPU it runs on
  (first check planned on the gfx90c laptop or the next NVIDIA pod); within 2^-8 of float64 and the sign-flip mutant caught
  as for variants 1-3.
- F2. RTX A5000 class (GA102, 100 KB shared memory per SM, 1,536 threads): 512-thread blocks are limited to 3 per SM by
  threads in variant 3 and to 2 per SM by shared memory in variant 4; variant 4 / variant 3 time between 0.80 and 1.05
  (the decode saving may be eaten by the occupancy loss).
- F3. A100 / H100 class (164 / 228 KB per SM, 2,048 threads): variant 4 / variant 3 between 0.70 and 0.90.
- F4. The decode passes alone (decode_only, as `fused_floor/`): variant 4 / variant 1 between 0.55 and 0.80 on any of them.

## Check (added 2026-12-12, at the pre-public recheck)

Variant 4 ran only on an AMD MI300X (2026-11-25, Qwen3-0.6B, `../mi300x/fused4_qwen3-0.6b_MI300X_VF.json`): F1 hit
(identical to variant 3 on all 28 units, mutants caught, at least 99.967% of outputs equal to the rounded float64
result). F2-F4 name NVIDIA GPUs and were not run; on the MI300X variant 4 took 6.74 ms against variant 3's 6.50 in a
separate run of the same session (variant 4 without torch), which tests none of them.
