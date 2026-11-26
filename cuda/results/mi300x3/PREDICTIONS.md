# Predictions: DF11 memory floor on the MI300X (session 4, 2026-11-26)

Written before the run, committed on their own (NORMS 3.1). Script: `pod/run_mi300x3_floor.sh` (after idx8-kernels'
`pod/run_mi300x3.sh`, whose part 4 writes this folder's `bench_qwen3-*.json`, DF11 v2 at 8-12 table bits). The DF11
bit sweep itself is predicted in `idx8-kernels/cuda/results/mi300x3/PREDICTIONS.md` (M5, M6).

## What we know before the run

Session 1 (`../mi300x/bench_qwen3-8b_MI300X_VF.json`, measured): Qwen3-8B, BF16 copy 9.418 ms, v2 at 11 bits 20.972 ms,
at 12 bits 30.543. Bytes a decode moves: 3.3367 per weight on Qwen3-0.6B (`SPEED_ACROSS_GPUS.md`); the copy moves 4.
Estimate (not measured): if the floor kernel reached the copy's bandwidth, the 8B floor would be 9.418 x 3.3367 / 4 =
7.86 ms, and v2 at 11 bits 2.67x it. Compute per byte (specification, estimated): 304 CUs x 2.1 GHz / 5,300 GB/s =
0.12 CU-GHz per GB/s, between the GTX 1050 Ti (0.09) and the RTX 3090 (0.17) of H1's table; a CU and an SM are not
the same unit, so the comparison is loose.

## Predictions

- F1. Qwen3-8B floor (`floor_ms`): between 6.5 and 10 ms.
- F2. The fastest DF11 v2 table size of part 4 on Qwen3-8B takes at least 2.0x the floor (the decoder is limited by
  its own work on the MI300X, not by memory; H1's direction for a GPU with little compute per byte).
- F3. floor.py's read check passes on every unit of both models (write-only time under 0.85x the floor).

Cost: under 5 minutes of droplet inside session 4.

## Check, 2026-11-26

F1 held (7.300 ms), F2 held (2.42x), F3 missed on Qwen3-0.6B (layer 3: write-only 0.012 ms against 0.014); details in
`README.md`. Note: F2 was checked on the redone sweep at 9-12 bits (8 bits is outside the code's range), not 8-12.
