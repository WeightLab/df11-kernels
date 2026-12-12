# GPU session on the author's desktop, GTX 1050 Ti, 2026-10-26

First GPU run of WeightLab/dfloat11 (commit 974238c, the v2 decoder integrated as the default). Machine: NVIDIA
GeForce GTX 1050 Ti (compute capability 6.1, 4 GiB, 6 SMs), driver 560.94, CUDA 12.6, WSL2 on Windows, AMD Ryzen 3
1300X, torch 2.14.1+cu126, cupy 14.2.0, transformers 5.17.0 (`conditions.txt`, `pip_freeze.txt`). Own hardware,
no cost. Model: Qwen3-0.6B, revision c1899de289a04d12100db370d81485cdf75e47ca, compressed by df11pack 0.1.0 in its
default mode (checksums in `inputs_sha256.txt`). Predictions: `PREDICTIONS.md`, committed before each step.

## What ran, in order (UTC)

1. 13:11-13:15, `pod/run_gtx1050ti.sh` (df11-kernels 959e845, `run.log`): download and compress, then `bench.py`,
   which failed at once (exit 1, `bench_v1.log` shows the same): it looks for `decode.ptx` in an installed `dfloat11`
   package and there was none (our mistake: the pod scripts install one, this script did not). Then
   `e2e_clone.py` ran (exit 0).
2. 13:16-13:17, `pod/run_gtx1050ti_bench.sh` (902cd3b, `run_bench.log`): `bench.py` with the clone's `decode.ptx`
   (sha256 cc9b78f6..., the same as dfloat11 0.5.0's, `conditions_bench.txt`), version 1 on one unit, `floor.py`.
3. 13:19-13:21, `bf16_token.py` (e819c68, `bf16_token.log`): the plain BF16 model, for hypothesis H2.

SM clock 1695-1708 MHz during every timed part, memory clock 3504 MHz (`gpu_monitor*.csv`; power not reported).

## Results (all measured)

Kernel alone, all 28 units (440,401,920 weights), median of 20 per unit, summed (`bench_qwen3-0.6b.json`,
`floor_qwen3-0.6b.json`). Bytes per decode 1,469,483,721 (encoded exponents and sign/mantissa read, BF16 written).

| kernel | ms | GB/s moved | time / floor | official / this | bit for bit vs source |
|---|---|---|---|---|---|
| floor (read + write only, `floor.py`) | 14.56 | 100.9 | 1.00 | | |
| cupy device copy, same bytes (control) | 15.10 | 97.3 | 1.04 | | |
| official (`decode.ptx`) | 56.63 | 25.9 | 3.89 | 1.00x | 28/28 |
| v2, 10-bit tables | 28.44 | 51.7 | 1.95 | 1.99x | 28/28 |
| v2, 11-bit tables (default) | 29.77 | 49.4 | 2.04 | 1.90x | 28/28 |
| v2, 12-bit tables | 37.33 | 39.4 | 2.56 | 1.52x | 28/28 |

Version 1 (about 55 KB of shared memory per block) does not launch: setting the dynamic shared memory limit above
48 KB fails with `CUDA_ERROR_INVALID_VALUE` (`bench_v1.log`).

Inside the clone, greedy generation, 512-token prompt, 128 new tokens (`e2e_clone_qwen3-0.6b.json`):

| | ms per token | prefill ms | GPU utilization while generating |
|---|---|---|---|
| `decoder="official"` | 88.49 | 557.5 | 90-97% |
| `decoder="v2"` | 81.55 | 549.3 | 66-79% |
| plain BF16 model, no DF11 (`bf16_token_qwen3-0.6b.json`) | 72.16 | 507.9 | 41-50% |

Same 128 tokens with both decoders; all 28 compressed modules decoded the same bits by both; the mutant (v2 with
every gap read as 0) differed on all 28. Peak GPU memory 1.11 GB with either decoder.

## Predictions against the results

| prediction | result | |
|---|---|---|
| P1 both kernels run on compute capability 6.1 | both ran | right |
| P2 every unit bit for bit, official and v2 at 10/11/12 bits | 28/28 for each | right |
| P3 version 1 does not launch (over 48 KB per block) | fails setting the shared memory limit | right |
| P4 official / v2 (11 bits) 1.3x, range 0.9-1.7 | 1.90x | wrong (above the range) |
| P5 10 and 11 bits within 3%; 12 bits slower | 10 bits 4.5% faster than 11; 12 bits slower | half |
| P6 same tokens, every module the same bits, mutant differs on every module | yes, 28/28, mutant 0/28 | right |
| P7 per token between 0.95 and the kernel ratio | 1.085x | right |
| H1 official under 50% of the copy bandwidth, official / v2 at least 1.4 | 26.6% (25.9 of 97.3 GB/s; 26.7% from the unrounded 25.947 / 97.286, corrected 2026-12-12), 1.90x | right |
| H2 BF16 model at least 73 ms per token, GPU utilization under 80% | 72.16 ms, 41-50% | half: 1.2 ms under the threshold; the refutation case (under 60 ms) did not occur |

## What this says

- The integrated v2 decoder of WeightLab/dfloat11 is exact on this GPU, as a kernel and inside the package. This is
  the first GPU of compute capability below 8.0 the decoder has run on; one GPU, one model.
- Kernel alone, v2 is 1.90x the official kernel here, the largest ratio of the four GPUs measured. Both kernels are
  far from the memory floor (official 3.89x, v2 2.04x the floor), so here they are limited by their own work, not by
  memory: consistent with H1 (`../../SPEED_ACROSS_GPUS.md`).
- Per token, v2 gains only 1.085x because on this desktop the host sets the pace: the BF16 model, with no decoding
  at all, already needs 72.16 ms per token with the GPU less than half busy. With v2 the GPU waits for the CPU
  (utilization 66-79%). The per-token ratio here measures this CPU, not the decoder.

## Nsight Compute (13:24, `pod/ncu_gtx1050ti.sh`, `ncu_sol.log`)

Not possible on this GPU: under ncu 2024.3.2 the benchmark ended with error code 11 before any kernel was profiled.
Nsight Compute's release notes in the same install (2020.1: "Removed support for the Pascal SM 6.x GPU
architecture"; GPU support table: Pascal "No") explain it. The prediction for the counters cannot be checked here.

Helper scripts as they ran: `pod/bf16_gtx1050ti.sh` (step 3), `pod/ncu_gtx1050ti.sh`.
