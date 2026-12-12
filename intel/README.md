# df11-kernels/intel

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

An OpenCL decoder for **standard DFloat11 files** (the official releases, df11pack's default
output) on Intel GPUs: a port of `../cuda`'s version 2. Does it decode bit for bit on an Intel
integrated GPU, and how long does it take compared with copying the BF16 weights?

Hardware: an Intel Celeron J3455 with HD Graphics 500 (Gen9, 12 execution units), the
author's machine reached over the network; Intel's OpenCL driver (NEO 24.35) and Mesa's
(rusticl).

**Made in idx8-kernels/intel, moved here 2026-10-04.** The kernel was written next to the
idx8 OpenCL kernels and shared their harness; it was split out with copies of the two pieces
it used (`device()` and the BF16 copy kernel, in `df11_cl.py`). Its first three GPU sessions
(raw data) stay in [idx8-kernels/intel/results/](https://github.com/WeightLab/idx8-kernels/tree/main/intel/results); the commits they cite are in
idx8-kernels' history under new hashes (its [REWRITTEN_HASHES.md](https://github.com/WeightLab/idx8-kernels/blob/main/REWRITTEN_HASHES.md), rewrite of 2026-10-07: 5ccd7ce is 58ebf97,
383ec6f is 6bea762). `RESULTS.md` here holds their results and the sessions run since.

Status: `RESULTS.md`.

## Files

- `df11_cl.py`: the OpenCL kernel (variants df11p, df11m11, df11m12) and its host code.
- `df11_format.py`, `df11_tables.py`: reader and lookup tables (copies from `../cuda`).
- `check_df11.py`: every unit against the source, bit for bit. `bench_df11.py`: decode vs
  BF16 copy.
- `test_df11_cl.py` (tests), `mutants.py` (kernel mutants the tests must catch).
- `make_testdata.py`, `testdata/`: synthetic units (large exponents; a 1-bit code).
- `run_gpu_session.sh`: one session on the GPU machine. `results/`: every output.
- `METHODOLOGY.md`, `RESULTS.md`. The GPU sessions, with their predictions, ran in idx8-kernels/intel; `results/`
  here holds only CPU (pocl) test and mutant runs, which had no predictions.

Norms: `../NORMS.md`; reporting problems: `../REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.
