# MI300X session 4: DF11 table bits and memory floor (2026-11-26)

Measured unless marked. Droplet 623607727, one MI300X VF, the software of `idx8-kernels/cuda/results/mi300x3/SESSION.md`.
Script `pod/run_mi300x3_floor.sh` (commit 0b299c5): it redid the table-bit sweep of idx8-kernels' `pod/run_mi300x3.sh`
part 4 (which asked for 8 bits, outside `fast_lut`'s 9-16, and stopped), then ran `floor.py`. Log `floor.log`;
predictions F1-F3 in `PREDICTIONS.md` (commit 7641c8f, before the run).

## Table bits (`bench_qwen3-0.6b.json`, `bench_qwen3-8b_r1.json`, `bench_qwen3-8b_r2.json`)

| DF11 v2 table bits | 9 | 10 | 11 (default) | 12 |
|---|---|---|---|---|
| Qwen3-8B ms, 38 units, round 1 / 2 | 17.97 / 17.97 | **17.65 / 17.65** | 20.45 / 20.44 | 30.17 / 30.22 |
| Qwen3-0.6B ms, 28 units | 1.265 | 1.197 | 1.343 | 1.915 |

Every unit bit for bit in all three files (v1 at 12 bits on Qwen3-0.6B too: 1.828 ms). BF16 copy 9.59-9.62 ms (8B),
0.601 (0.6B). The official DF11 kernel is NVIDIA PTX and was not run (SKIP lines in the log).

## Memory floor (`floor_qwen3-8b.json`)

Qwen3-8B, 38 units, 27,319,329,893 bytes read and written: floor 7.300 ms, 3,742 GB/s (cupy's copy of the same bytes
3,870 GB/s). Decoder / floor: v2 at 9, 10, 11, 12 bits 2.46, 2.42, 2.80, 4.13; the BF16 copy of `bench.py` 1.32. On
the MI300X the DF11 decoder runs at 2.4x the time memory alone needs: it is limited by its own work, H1's direction for
a GPU with little compute per byte (`../../SPEED_ACROSS_GPUS.md`; the official kernel, which H1 compares, cannot run here).

Qwen3-0.6B: `floor.py` stopped at `model.layers.3` on its own read check (write-only 0.012 ms against 0.014 ms for read
and write, a ratio above its 0.85 limit): on units this small the time is mostly launch, so the check cannot tell reads
from no reads. No 0.6B floor.

## Check of F1-F3

| | held? | measured |
|---|---|---|
| F1 | yes | 7.300 ms (6.5-10 predicted) |
| F2 | yes | fastest v2 (10 bits) 2.42x the floor |
| F3 | no | passed on every Qwen3-8B unit, failed on Qwen3-0.6B's layer 3 (0.012 against 0.014 ms) |
| Cost | yes | about 2 min of droplet |
