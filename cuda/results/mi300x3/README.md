# MI300X session 4: DF11 table bits and memory floor (2026-11-26)

Names: "session 4" is the fourth MI300X droplet chain of 2026-11-25/26 ([gguf-compression](https://github.com/WeightLab/gguf-compression)'s `results/amd/run_s4.sh`, public since 2026-12-12; a droplet
before it was destroyed before anything ran); the folder is `mi300x3` because it is idx8-kernels' third MI300X session
([idx8-kernels/cuda/results/mi300x3/SESSION.md](https://github.com/WeightLab/idx8-kernels/blob/main/cuda/results/mi300x3/SESSION.md)), whose run this one followed on the same droplet.

Measured unless marked. One droplet, one MI300X VF, the software of `idx8-kernels/cuda/results/mi300x3/SESSION.md`.
Script `pod/run_mi300x3_floor.sh` (commit 0b299c5): it redid the table-bit sweep of idx8-kernels' `pod/run_mi300x3.sh`
part 4 (which asked for 8 bits, outside `fast_lut`'s 9-16, and stopped), then ran `floor.py`. Log `floor.log`;
predictions F1-F3 in `PREDICTIONS.md` (commit 7641c8f, before the run).

## Table bits (`bench_qwen3-0.6b.json`, `bench_qwen3-8b_r1.json`, `bench_qwen3-8b_r2.json`)

| DF11 v2 table bits | 9 | 10 | 11 (default) | 12 |
|---|---|---|---|---|
| Qwen3-8B ms, 38 units, round 1 / 2 | 17.97 / 17.97 | **17.65 / 17.65** | 20.45 / 20.44 | 30.17 / 30.22 |
| Qwen3-0.6B ms, 28 units | 1.265 | 1.197 | 1.343 | 1.915 |

Each time is a sum over units of per-unit medians: of 20 repeats on Qwen3-8B (`bench.py`'s default), of 3 on Qwen3-0.6B
(`--repeat 3`).

Every unit bit for bit in all three files (v1 at 12 bits on Qwen3-0.6B too: 1.828 ms). BF16 copy 9.59-9.62 ms (8B),
0.601 (0.6B). The official DF11 kernel is NVIDIA PTX and was not run (SKIP lines in the log).

Control against session 1 (`../mi300x/bench_qwen3-8b_MI300X_VF.json`, same files and GPU type, another droplet): BF16
copy 9.418 ms then, 9.59-9.62 now (+2 %); v2 at 11 bits 20.972 then, 20.44-20.45 now (-2.5 %); at 12 bits 30.543, now
30.17-30.22. v2 at 11 bits / copy: 2.23 then, 2.13 now. Differences of 2-3 % between droplets are of the order of the
differences between table sizes 9 and 10 (1.8 %), not of 10 against 11 (16 %).

## Memory floor (`floor_qwen3-8b.json`)

Qwen3-8B, 38 units, 27,319,329,893 bytes read and written: floor 7.300 ms, 3,742 GB/s (cupy's copy of the same bytes
3,870 GB/s). Decoder / floor: v2 at 9, 10, 11, 12 bits 2.46, 2.42, 2.80, 4.13; the BF16 copy of `bench.py` 1.32, but
the copy moves 4 bytes per weight against the floor's 3.3355, so per byte it runs at 3,407 GB/s, 0.91 of the floor's
rate (`floor_qwen3-8b.json`'s `decoder_GB_per_s` divides the DF11 bytes by each time, so its `bf16_copy` value, 2,841, is
not the copy's bandwidth). On
the MI300X the DF11 decoder runs at 2.4x the time memory alone needs: it is limited by its own work, H1's direction for
a GPU with little compute per byte (`../../SPEED_ACROSS_GPUS.md`; the official kernel, which H1 compares, cannot run here).

Qwen3-0.6B: `floor.py` stopped at `model.layers.3` on its own read check (write-only 0.012 ms against 0.014 ms for read
and write, rounded to 3 decimals in the assert message, so the ratio is only known to be above the 0.85 limit
(0.857 from the rounded values); NORMS 1.3). Why the write-only time is so close is not located. Two hypotheses: launch overhead on
small units (but layers 0-2 ran at 2,972-3,540 GB/s in `floor.log`, near Qwen3-8B's per-unit rates, so not obviously
launch-bound), or a unit of about 52 MB fitting in the MI300X's 256 MB Infinity Cache (specification) over floor.py's
20 repeats of the same buffers, where Qwen3-8B's units (641 MB and more) do not. No 0.6B floor.

## Check of F1-F3

| | held? | measured |
|---|---|---|
| F1 | yes | 7.300 ms (6.5-10 predicted) |
| F2 | yes | fastest v2 (10 bits) 2.42x the floor |
| F3 | no | passed on every Qwen3-8B unit, failed on Qwen3-0.6B's layer 3 (0.012 against 0.014 ms) |
| Cost | yes | about 2 min of droplet |

F2 was written for part 4's 8-12 bits; it was checked on the redone 9-12-bit sweep (8 bits cannot run).

Clock and CU count (measured): `gpu_monitor_floor.txt`, GFX_0 2,017-2,083 MHz in the 16 samples at 50 % activity or more (one of the 8
XCDs; 2,064-2,105 before the recheck, wrong); `grid`
2,432 = 8 x 304 in `floor_qwen3-8b.json`, so the VF reports 304 CUs.
