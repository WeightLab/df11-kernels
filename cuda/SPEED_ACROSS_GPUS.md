# Why the speedup differs between GPUs

Status 2026-10-26 (an MI300X data point added 2026-11-26). The question (the author's): the v2 decoder is 1.57x the official kernel on one GPU and 0.96x on
another; a faster GPU may be faster in absolute terms, but the ratio between two kernels should not swing like this
without a known reason. This file holds the hypothesis, the evidence for and against it, and what is still unknown.

## Two different ratios

The numbers quoted so far mix two quantities:

- **kernel alone** (`bench.py`): every unit decoded, both kernels timed on the GPU only;
- **per token** (`e2e_dfloat11.py`, `e2e_clone.py`): generation through the dfloat11 package, where decoding is one
  part of each token's time, next to the matrix products, the rest of the model and the host's Python.

In the four cases measured both ways (Qwen3-0.6B on the GTX 1050 Ti; the three models on the L40S), the per-token ratio is closer to 1 than the kernel ratio, by an amount that depends on the model size (how much
of a token is decoding) and on the host. On the GTX 1050 Ti desktop the host alone sets the pace: the plain BF16
model, with no decoding at all, needs 72.16 ms per token with the GPU less than half busy, so v2's 1.90x kernel
ratio shows as 1.085x per token (`results/gtx1050ti/SESSION.md`). The per-token figures (1.26x on an A40 with
Qwen3-8B, 0.98x with Qwen3-0.6B, 1.085x on the 1050 Ti) are not comparable with each other or with the kernel ratios.
The rest of this file is about the kernel ratio.

## The kernel ratio, GPU by GPU

Bytes moved per decode: 3.3367 per weight (measured on the Qwen3-0.6B DF11 files of the 1050 Ti run: 1,469,483,721
bytes read and written for 440,401,920 weights). For the other GPUs the bandwidth is *estimated*: bytes from that
per-weight figure (the 8B-14B models' own byte counts were not recorded), divided by the measured time, and compared
with the GPU's specification bandwidth, not with a measured floor. Only the 1050 Ti has a measured floor
(`floor.py`).

| GPU | SMs x SM clock in the run | spec GB/s | SM-GHz per GB/s | model | official: % of bandwidth | v2: % of bandwidth | official / v2 |
|---|---|---|---|---|---|---|---|
| GTX 1050 Ti | 6 x 1.70 GHz | 112 | 0.09 | Qwen3-0.6B | 26.7% of the measured copy (23% of spec) | 50.7% of the copy (44% of spec) | **1.90** |
| RTX 3090 | 82 x 1.95 GHz | 936 | 0.17 | Qwen3-0.6B | 42% (est.) | 61% (est.) | **1.47** |
| RTX 3090 | 82 x 1.95 GHz | 936 | 0.17 | Qwen3-8B | 46% (est.) | 72% (est.) | **1.57** |
| A40 | 84 x 1.725 GHz | 696 | 0.21 | Qwen3-8B | 57% (est.) | not measured | |
| L40S | 142 x 2.52 GHz | 864 | 0.41 | Llama-8B, Nemo-12B, Phi-4 | 77% (est.) | 74-75% (est.) | **0.96-0.97** |

Sources: `results/gtx1050ti/bench_qwen3-0.6b.json`, `floor_qwen3-0.6b.json`; `results/bench_qwen3-*_GeForce_RTX_3090_v2.json`;
`results/bench_qwen3-8b_A40.json`; `results/families/bench_*_L40S.json`. Clocks: the most frequent SM clock under
load in each run's `gpu_monitor*.csv` ([idx8-kernels `cuda/results/families/gpu_monitor_L40S.csv`](https://github.com/WeightLab/idx8-kernels/blob/main/cuda/results/families/gpu_monitor_L40S.csv) for the
L40S). Spec bandwidths are NVIDIA's published figures.

## Hypothesis H1: the ratio follows each GPU's compute / bandwidth balance

v2 does less work per weight than the official kernel (up to three codes per table lookup, a warp-shuffle prefix
sum, coalesced write-out) but moves the same bytes; neither can beat the memory floor. Where the official kernel is
limited by its own work, v2 is faster; where the official kernel already runs near the memory bandwidth, nothing
is left to gain and the two tie.

Which case a GPU falls in depends on how much compute it has per byte of bandwidth, not on its size. The L40S has
2.4x the RTX 3090's SM-GHz per GB/s, and there the official kernel already reaches about 77% of the specification
bandwidth, close to what a plain copy typically reaches (not measured there). The 1050 Ti has about half the 3090's
compute per byte, and its official kernel runs at 3.89x its measured floor.

Evidence so far:

- **For, predicted before the run:** on the 1050 Ti, H1 predicted the official kernel under 50% of the copy
  bandwidth and official / v2 at least 1.4 (`results/gtx1050ti/PREDICTIONS.md`, committed 13:12:48 UTC, before
  `bench.py` ran). Measured: 26.7% and 1.90x.
- **For, after the fact:** across the four GPUs, the order of SM-GHz per GB/s (0.09, 0.17, 0.21, 0.41) is the order of
  the official kernel's share of the bandwidth (23%, 42-46%, 57%, 77% of spec) and the reverse order of the ratio
  (1.90, 1.47-1.57, not measured, 0.96). Scaling the official kernel's RTX 3090 time on Qwen3-0.6B (3.778 ms) by SM-GHz
  (159.9 against 10.2) gives 59.2 ms for the 1050 Ti; it took 56.63 ms. This was computed after the run, so it is a
  consistency check, not a prediction.
- **Against or open:** SM-GHz is a crude measure of work across three architectures (Pascal, Ampere, Ada differ per
  SM: integer lanes, shuffle and shared-memory throughput). The model differs between the 3090 (Qwen3) and the L40S
  (Llama, Mistral, Phi); the three L40S models agree (0.964-0.966), which argues against a model effect but does not
  rule it out. The bandwidth shares for the 3090, A40 and L40S are estimates against spec, not against a measured
  floor.

- **Consistent, not a test (2026-11-26, MI300X):** a measured floor on a GPU with little compute per byte (304 CUs x
  2.1 GHz / 5,300 GB/s = 0.12 CU-GHz per GB/s, specifications; a CU and an SM are not the same unit): Qwen3-8B floor
  7.300 ms (3,742 GB/s), v2 at its fastest (10 table bits) 2.42x it, 41% of the floor's rate
  (`results/mi300x3/README.md`, predictions F1-F3 there). H1 expects a decoder limited by its own work on such a GPU,
  and v2 is. The official kernel (NVIDIA PTX) cannot run there, so official / v2, the ratio H1 is about, is not measured.
  Against the ordering of the bullet above: on the table's basis (share of spec bandwidth) v2 reaches 1,547.5 / 5,300 =
  29 % on the MI300X, below the 1050 Ti's 44 % although its compute per byte is higher (0.12 against 0.09), and far
  below the 3090's 72 % (0.17). So this point does not follow the simple compute-per-byte order: either weak evidence
  against it, or a sign that CU-GHz and SM-GHz are not comparable units across vendors. Clock and CU count measured
  in the run (`results/mi300x3/README.md`): about 2.1 GHz under load, 304 CUs.

The PREDICTIONS.md table written during the run used 3.364 bytes per weight (estimated from file sizes, headers
included); the measured 3.3367 changes its percentages by at most one point (78% there, 77% here).

## Not known yet, and how to close it

1. **A measured floor on a GPU where v2 ties.** `floor.py` and `bench.py` on an L40S (or another GPU with a high
   SM-GHz per GB/s) with Qwen3-8B, the model the 3090 ran. H1 predicts: the official kernel within about 15% of the
   floor, v2 no faster. About 10 minutes of GPU time; needs a rental (the author's decision).
2. **The same on an RTX 3090 or A40,** to replace the spec estimates with measured floors, and to get the A40's
   kernel-alone v2 ratio, which we have not measured, since only version 1 ran alone on an A40. H1 predicts about 1.3: 57% of spec against v2's typical 72-75%.
3. **Counters:** Nsight Compute's "compute vs memory throughput" would show the limit directly. Not possible on the
   1050 Ti: Nsight Compute 2020.1 removed Pascal support (its release notes, read 2026-10-26 in the CUDA 12.6
   install); the run under ncu 2024.3.2 ended with error code 11 (`results/gtx1050ti/ncu_sol.log`). It works on the
   rented GPUs (Volta and newer), so it can go in the same rental as 1 and 2.
4. **The per-token ratio on a fast host,** where the host does not set the pace; on the 1050 Ti desktop it measures the
   CPU, not the decoder.

What would refute H1: on a GPU where the official kernel is measured well below its floor (under about 60%), v2 not
faster; or on a GPU where it is at its floor, v2 clearly faster.
