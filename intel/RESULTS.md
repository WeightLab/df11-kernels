# Results

Sections 1 and 2 were written in idx8-kernels/intel (its RESULTS sections 8 and 9) and moved
here with the kernel on 2026-10-04, unchanged except for paths and one note in parentheses
(how many of the 33 mutants were on the idx8 kernels). Their raw data stays there,
in [idx8-kernels/intel/results/](https://github.com/WeightLab/idx8-kernels/tree/main/intel/results); the commits they cite are in idx8-kernels' history
under new hashes ([REWRITTEN_HASHES.md](https://github.com/WeightLab/idx8-kernels/blob/main/REWRITTEN_HASHES.md): 5ccd7ce is 58ebf97, 383ec6f is 6bea762).

## 1. A decoder for standard DFloat11 files (2026-10-04)

`df11_cl.py` decodes the standard DF11 format (the official releases, df11pack's default
output): a port of `../cuda`'s version 2 to OpenCL, one work-group per group of 512 windows
(the format's), 512 / T windows per work-item, two passes (count, prefix sum, decode into
place), multi-code tables in global memory. Data: Qwen3-0.6B compressed by df11pack to DF11
(`results/compress_qwen3-0.6b_df11.log`); session
[idx8-kernels `intel/results/hd500_20261004T071236Z/`](https://github.com/WeightLab/idx8-kernels/tree/main/intel/results/hd500_20261004T071236Z) (idx8-kernels commit 5ccd7ce).

**Correctness (measured).** df11p, df11m11 and df11m12 decode all 28 units bit for bit
with Intel's driver and Mesa's (6 checks). 32 of 33 mutants caught on the GPU (23 of them on
the idx8 kernels, then in the same runner); the survivor only differs for a 1-bit code,
which no input had; a unit with one (`testdata/dominant`) catches it (idx8-kernels commit
383ec6f).

**Speed (measured; Intel's driver; BF16 copy 0.352 s).**

| configuration | time for the 28 units | weights per second | decode / BF16 copy time |
|---|---|---|---|
| df11p (DF11's tables only), 128 | 3.245 s | 136 M | 9.2x |
| df11m11, 64 / 128 / 256 | 3.448 / 1.933 / **1.299** s | 128 / 228 / **339** M | 9.8 / 5.5 / **3.7x** |
| df11m12, 128 / 256 | 2.005 / 1.317 s | 220 / 335 M | 5.7 / 3.7x |

Reading: standard DF11 files decode exactly on this GPU too, at best 339 M weights per
second (11-bit tables, 256 work-items), 3.7 times the time of copying the BF16 weights.
That is about half the speed of the best idx8 kernel on the same GPU (0.63-0.66 s,
idx8-kernels/intel RESULTS sections 6-7): DF11 decodes every code twice (once to count, once
to place), and a work-item walks 512 / T windows in a row; idx8's index gives each block's
start directly. More work-items per group (fewer windows each) is faster, up to the GPU's 256.

## 2. The tests' reach on this GPU (2026-10-04)

Data: [idx8-kernels `intel/results/hd500_20261004T082139Z/`](https://github.com/WeightLab/idx8-kernels/tree/main/intel/results/hd500_20261004T082139Z),
[idx8-kernels `intel/results/hd500_20261004T084835Z/`](https://github.com/WeightLab/idx8-kernels/tree/main/intel/results/hd500_20261004T084835Z). With the 1-bit-code unit
(`testdata/dominant`) and a timeout in the mutant runner, 32 of the 33 mutants were caught on
the GPU in one run (the hang reported by the timeout); the remaining one, a missing barrier
in the DF11 prefix sum, is a race: caught in the session of section 1, missed in the next. A
test that decodes the same unit 8 times at each work-group size (test_repeated_decodes)
caught it in 3 of 3 runs, in two of them as the only test that did. A race can still go
unseen in a given run; the repeated decodes make that less likely, not impossible.

## 3. Tests and mutants on the CPU after the move (2026-10-04 to 2026-10-06)

Data: `results/tests_pocl_cpu_20261004.txt`, `results/tests_pocl_cpu_20261006.txt` (the
second after `ruff format` of `df11_format.py` and `df11_tables.py`, whitespace only),
`results/mutants_pocl_cpu_20261006.txt` (pocl, i3-2365M). The 5 tests pass. The 10 DF11
mutants are caught: 3 by a failed test, 1 by a hang (600 s timeout), 1 by a memory fault
(exit -11), and 5 only because the process was killed for lack of memory (exit -9; the
kernel log, `results/mutants_oom_kills_20261006.txt`, shows 5 out-of-memory kills at
~3.2 GB RSS on this 3.6 GB machine). Those 5 are weaker evidence than a failed comparison.
Two earlier CPU runs
(`results/mutants_pocl_cpu_20261004.txt`, `_20261005.txt`) stopped after the header when the
session that ran them ended.
