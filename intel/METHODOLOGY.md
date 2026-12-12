# Methodology

## Question

Does `../cuda`'s version 2 decoder for standard DFloat11 files, ported to OpenCL, decode
bit for bit on an Intel integrated GPU, and how long does it take compared with copying the
same number of BF16 weights on that GPU?

## Data

Qwen/Qwen3-0.6B at c1899de (`model.safetensors` SHA-256 f47f7117...874b), compressed by
df11pack 0.1.1 to standard DF11 (`--safe`): 28 units (one per layer, 7 matrices each).
Command, version and output: `results/compress_qwen3-0.6b_df11.log`. The embedding is not
compressed (tied, stored as is). Synthetic units in `testdata/` (made by `make_testdata.py`).

## Hardware and software

- GPU: Intel HD Graphics 500 (Apollo Lake, Gen9, 12 execution units, up to 750 MHz),
  sharing the system's memory, in a Celeron J3455 machine (3.4 GB RAM, Ubuntu 26.04.1) that
  also runs other services. Drivers: Intel compute runtime (NEO) 24.35 ("legacy" branch for
  Gen9), and Mesa's rusticl.
- Development and CPU tests: pocl (OpenCL on the CPU) on an Intel Core i3-2365M.
- Python 3, numpy, pyopencl; exact versions in each session's `env.txt`.

## Correctness protocol

- `check_df11.py`: every unit decoded on the device and compared bit for bit with the
  source BF16 weights.
- `test_df11_cl.py`: one real unit against the source at 64 / 128 / 256 work-items, the
  synthetic large-exponent unit, the 1-bit-code unit, the real unit decoded 8 times at each
  size (to catch races), and a rejected work-group size.
- `mutants.py`: 10 one-line bugs in the kernel; the tests must fail on each (the unmodified
  tests must pass first; a crash counts as a failure; a run longer than 600 s counts as a
  hang, caught).

## Timing protocol

`bench_df11.py`: per unit, OpenCL profiling time of the kernel alone (no host transfers),
median of 20 launches after one warm-up launch; output checked against the source before
timing. Baseline: a kernel that copies the same number of BF16 values, timed the same way.
Totals are sums of the per-unit medians.

## Threats to validity

- The machine runs other services; their memory traffic shares the GPU's memory. Each
  session records the load before and after (`conditions_*.txt`).
- A copy is the lower bound of moving BF16 weights, not an inference workload.
- One small model, one GPU.
- A race in the kernel can go unseen in a given run (`RESULTS.md` section 2).

## Reproducing

`results/compress_qwen3-0.6b_df11.log` (compression), then on the GPU machine, from the code
directory with `../work/qwen3-0.6b-df11` and `../source` next to it:
`./run_gpu_session.sh` (options in its header); each session's `session.log` gives the exact
commands.
