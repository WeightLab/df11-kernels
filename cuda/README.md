# df11-kernels/cuda

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

**Moved 2026-10-04:** until then this was the repository `df11-new-decoders`; it is now the CUDA folder of df11-kernels. Its history came along, so the commit hashes cited here are in this repository's log. The scripts in `pod/` and `pr43/run_pr43.sh` are kept as they ran: they expect the old layout on the pod (`idx8-decode/`, `df11-new-decoders/`, `mantissa_compression/`, `df11pack/` side by side), so to rerun one, upload this folder under its old name. A few also call code from repositories that are not public (`mantissa_compression`; gguf-compression for `results/mi300x3/`); those runs cannot be repeated from public code.

New GPU decoders for **standard DFloat11 files**: the files the official DFloat11
compressor or [df11pack](https://github.com/WeightLab/df11pack) writes, read unchanged.
The aim is a decoder that is faster than DFloat11's own kernel, gives the same weights
bit for bit, and can later run on more GPUs than NVIDIA's.

**Status (2026-12-12):** exact in eager decoding on every model and GPU tested; under CUDA-graph replay only since
[dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab) 614f1a4 launches on PyTorch's current stream (2026-12-12 entry below). Faster than the official
kernel on some GPUs and not on others (see "Tested on"). Why the ratio differs between
GPUs: `SPEED_ACROSS_GPUS.md` (hypothesis, evidence, what is still open).

- **2026-12-12, decode launch stream, GTX 1050 Ti** (`results/gtx1050ti_stream/SESSION.md`): after
  LeanModels/DFloat11 issue #44, the clone before its stream change replays a captured CUDA graph without the
  decode (8 units: 0 of 8 equal to eager; whole-model logits cosine 0.3256), silently; after it (614f1a4) graph replay
  equals eager bit for bit, official and v2. The issue's second case (a race on a non-default stream) cannot be
  tested here: a race injected on purpose did not show inside the forward either, though streams overlap on this
  machine (`results/gtx1050ti_stream_control/SESSION.md`). Qwen3-0.6B, one GPU.

- **2026-10-26, ComfyUI on the same GTX 1050 Ti** (`results/gtx1050ti_comfyui/SESSION.md`): through
  mingyi456's ComfyUI-DFloat11-Extended with the clone (branch idx8) in place of `dfloat11`, Lumina-Image-2.0
  and Anima Turbo v1.1, 512 x 512, 8 steps: DF11 with the official kernel, DF11 with v2 and idx8 each give the
  BF16 reference image pixel for pixel (first run and repeat; another seed differs). Only with the node's
  cpu_offload: without it, on this 4 GiB GPU, ComfyUI left the units on the CPU and the clone launched the
  kernel with host pointers (illegal memory access). The official `dfloat11` 0.5.0 fails the same way in that
  node (2026-10-27, run 4a); the clone now refuses such a unit with a RuntimeError that ComfyUI survives (run 4b).
  With ComfyUI's dynamic VRAM (its default) the same holds: cpu_offload is needed on this GPU (run 6); keeping 12 of
  Lumina's 30 units whole on the GPU (cpu_offload_blocks 18) is the most that fitted reliably, about 5% faster (run 7).
  Why: ComfyUI moves the DF11 model to the GPU only when its budget exceeds the model's size, else no unit at all
  (run 8). The test node's cpu_offload_blocks -1 chooses the split from that budget at each load: 16 units whole,
  both prompts equal the reference, no value set by hand (run 9; `comfyui/weightlab_nodes`); also on Anima (22 of
  36 units whole, run 10c) and with ComfyUI's cache on (4 seeds, run 10b). Only on this GPU.
  Sampler times do not separate the decoders here.

- **2026-10-26, NVIDIA GTX 1050 Ti (compute capability 6.1), the author's desktop**
  (`results/gtx1050ti/SESSION.md`): first run below compute capability 8.0 and first GPU run
  of the WeightLab/dfloat11 clone (now [dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab)) with v2 integrated. Qwen3-0.6B: every unit bit for bit
  against the source, both kernels; kernel alone 1.90x the official kernel (29.77 against
  56.63 ms); inside the clone the same tokens and all 28 modules the same bits, 1.085x per
  token, a figure set by this desktop's CPU (the BF16 model needs 72.16 ms per token alone).

- **2026-09-28, NVIDIA L40S, three more families** (`results/families/`): on
  DeepSeek-R1-Distill-Llama-8B, Mistral-Nemo-Instruct-2407 and Phi-4-reasoning-plus
  (their official DF11 releases), every unit bit for bit against the source; but the
  decoder takes 1.03-1.04x the official kernel's time on this GPU (41.81 against 40.31 ms
  on the Llama model), where on the RTX 3090 below it took 0.64x. Inside the `dfloat11`
  package (with the transformers-compat fix, transformers 5.17): same tokens as the
  official kernel and every module the same bits on all three; 2-3% slower per token.
  On Mistral-Nemo this run found a read past the end of `gaps` in the official kernel
  that can fault ("illegal memory access") depending on where the buffer lands in memory;
  our decoder guards that read. Details: `../../idx8-kernels/cuda/results/families/SESSION.md`.

- **Kernel alone**, NVIDIA GeForce RTX 3090: the new decoder (version 2, 11-bit tables)
  decodes the whole of Qwen3-8B in 40.4 ms against 63.5 ms for the official kernel (1.57x
  faster), and Qwen3-0.6B 1.47x faster; every unit bit for bit against the source
  weights, as the official kernel's (`results/bench_qwen3-8b_GeForce_RTX_3090_v2.json`,
  `..._0.6b_...`). The first version was slower (0.82x on an A40,
  `results/bench_qwen3-8b_A40.json`) until its shared memory was cut, see below.
- **Inside the official `dfloat11` package** (0.5.0, `integration.py`), NVIDIA A40,
  greedy generation, 512-token prompt, 128 new tokens: Qwen3-8B 85.0 ms per token
  against 107.1 with the package's own kernel (official / patched 1.26x); same tokens,
  and all 38 compressed modules decoded bit for bit as the package's kernel decodes
  them; same peak GPU memory (12.5 GB). Qwen3-0.6B: 0.98x, the patched package 2%
  slower (26.8 against 26.2 ms per token), same tokens (`results/e2e/`,
  `results/PREDICTIONS.md`). ~~Our hypothesis: the adapter adds Python per launch.~~
  Measured 2026-09-28 on an A40 (`results/adapter/`): the adapter takes 14.1 µs of host time
  per launch against the package's 5.9; with a per-module cache of the launch arguments
  (now the default), 8.6 µs. That is 0.075 ms per token of the 0.51 ms gap that remains
  with the cache (27.57 against 28.08 ms, 0.98x), so the launch call explains at most
  about 15% of it; the rest is not explained, and is within the 2.6% the official
  kernel's time varied between two runs.

## Tested on (2026-09-28; GTX 1050 Ti and ComfyUI added 2026-10-26, AMD 2026-10-17 and 2026-11-25/26)

Only these combinations were tested; each result names its files.

| what | models | GPUs |
|---|---|---|
| decoder alone (version 2), every unit bit for bit against the source | Qwen3-0.6B, Qwen3-8B, DeepSeek-R1-Distill-Llama-8B, Mistral-Nemo-Instruct-2407, Phi-4-reasoning-plus | RTX 3090, L40S, GTX 1050 Ti (Qwen3-0.6B, 2026-10-26) (version 1 also on an A40) |
| inside the WeightLab/dfloat11 clone (now dfloat11-weightlab; v2 integrated): same tokens as `decoder="official"`, every module the same bits | Qwen3-0.6B (transformers 5.17.0) | GTX 1050 Ti (2026-10-26) |
| inside ComfyUI (Extended node, clone branch idx8, cpu_offload): image equal to the BF16 reference pixel for pixel, official, v2 and idx8 | Lumina-Image-2.0, Anima Turbo v1.1 | GTX 1050 Ti (2026-10-26) |
| decoder alone on Lumina-Image-2.0's 30 DF11 units: bit for bit, official, v2 and idx8 | Lumina-Image-2.0 | GTX 1050 Ti (2026-10-26) |
| inside the `dfloat11` package: same tokens as its kernel, every module the same bits | Qwen3-0.6B and Qwen3-8B (dfloat11 0.5.0, transformers 4.57.6); the three models above (with the transformers-compat fix, transformers 5.17) | A40, L40S |
| decoder alone (versions 1 and 2, HIP), every unit bit for bit; version 2 at 9-12 table bits (`results/mi300x/`, `results/mi300x3/`, 2026-11-25/26) | Qwen3-0.6B, Qwen3-8B | AMD Instinct MI300X (VF) |

Speed, official kernel's time / ours: 1.57x on the RTX 3090 (Qwen3-8B), 1.26x per token
inside the package on the A40 (Qwen3-8B), 0.96-0.97x on the L40S (the three models above),
1.90x on the GTX 1050 Ti (Qwen3-0.6B, kernel alone), 1.82x there on Lumina-Image-2.0's units.
~~The reason for the difference between GPUs is not known.~~ 2026-10-26: hypothesis, with
one prediction confirmed and the measurements still missing, in `SPEED_ACROSS_GPUS.md`: the
ratio follows each GPU's compute per byte of bandwidth (where the official kernel already
runs near the memory bandwidth, as on the L40S, there is nothing left to gain).

What we expect beyond this, not tested: the decoder is exact on any standard DF11 file (the
format does not depend on the architecture) on NVIDIA GPUs of compute capability 6.1 or newer
(the lowest run so far, 2026-10-26); whether it is faster than the official kernel has to be
measured on each GPU.

Found a problem, or a number that does not match? Please tell us: `../REPORTING.md` says
what helps.

| decoder (Qwen3-8B, RTX 3090) | ms | official / this |
|---|---|---|
| official DFloat11 kernel | 63.46 | 1.00x |
| version 1 (one pass, 12-bit tables, ~55 KB shared) | 72.96 | 0.87x |
| version 2, 12-bit tables | 48.67 | 1.30x |
| **version 2, 11-bit tables (default)** | **40.42** | **1.57x** |
| version 2, 10-bit tables | 40.74 | 1.56x |

Predictions for both runs, and how they fared: `results/PREDICTIONS.md`.

## What is here

- `df11_kernels.py`, `Df11Fast`: the new decoder. Same inputs as DFloat11's `decode.cu`
  (`luts`, `encoded_exponent`, `sign_mantissa`, `output_positions`, `gaps`) and the same
  grouping (one thread per 8-byte window, 512 windows per CUDA block). What differs
  (version 2, the default):
  - both passes (count, then decode) take up to three codes per lookup;
  - lookups of 11 bits (tables of 8 + 4 KiB), keeping only the codes that start inside
    the window; DF11's own tables for longer codes (on the MI300X 10 bits is 1.16x faster
    than 11 on Qwen3-8B, `results/mi300x3/README.md`; the default is unchanged, a per-GPU
    choice is open);
  - a warp-shuffle prefix sum instead of a scan in shared memory;
  - sign/mantissa bytes read in a coalesced write-out, four weights per 8-byte store,
    instead of by each thread at its own output position.
  About 26 KB of shared memory per block for Qwen3 units, as few as the official
  kernel's, so as many blocks fit per SM. Version 1 decoded each window only once but
  kept every thread's codes in shared memory (about 55 KB), which cost occupancy.
- `df11_kernels.py`, `Df11Official`: launches the official kernel (`decode.ptx` from the
  `dfloat11` package, not redistributed here) exactly as `dfloat11` 0.5.0 does, for
  comparisons.
- `integration.py`: the new decoder inside the official `dfloat11` package (0.5.0),
  without changing its files: `integration.patch_dfloat11()` before
  `DFloat11Model.from_pretrained(...)`, and every compressed module decodes with the new
  kernel. It wraps the package's hook factory and replaces its kernel launch; offloading
  and weight injection stay the package's. `test_integration.py` checks the plumbing on
  the CPU; `e2e_dfloat11.py` checks it on a GPU:
  same tokens, every module's weights bit for bit against the package's kernel, time
  per token (results above; `--no-cache` turns off the launch-argument cache).
  `time_adapter.py` measures the host time per launch of the package's call and ours.
- `reference.py`: a CPU reference of DF11 decoding, window by window, and of the new
  kernel's window logic (`window_symbols_multi`).
- `df11_kernels.py` was `kernels.py` until 2026-09-27: transformers 5 imports a package
  named `kernels` when it finds one, and picked up this file instead.
- `df11format.py`, `tables.py`: reading DF11 units from safetensors, and the lookup tables
  built on the host. Copied from [idx8-kernels/cuda](https://github.com/WeightLab/idx8-kernels/tree/main/cuda), where they were developed.
- `bench.py`: both decoders on the same DF11 files, each checked bit for bit against the
  source weights, both timed (CUDA events, median of 20).
- `pod/run.sh`: that benchmark on a rented GPU, on Qwen3-8B and Qwen3-0.6B compressed by
  df11pack 0.1.0 in its default mode.

## Checked so far (CPU)

`test_reference.py` on df11pack's DF11 output of Qwen3-0.6B (revision c1899de, `df11pack compress SRC --arch qwen3-4b
-o DF11_DIR`; not committed, set `DF11_DIR` and `SOURCE_DIR`):

- DF11 decoding as `decode.cu` does it, window group by window group, gives the source
  weights bit for bit, and each group's count lands on the next group's
  `output_positions`; the last group counts the end-of-data code and padding past the
  last weight (28 extra codes in the unit checked), which the kernel cuts at
  `n_elements` as `decode.cu` does.
- The new window logic (three codes per lookup, cut at the window's end) gives the same
  codes as the plain decoding on 1,200 windows, over 100 of them with a lookup that
  crosses the window's end.
- The tests fail on every one of 13 one-line mutants (`run_mutants.py`, output in
  `results/mutants.txt`, 2026-09-27): six in `reference.py` (the gap's bit offset, the
  window's end, the mantissa mask, the two end-of-window conditions, the end-of-window
  test itself) and seven in `integration.py` (argument order, gap count, which module's
  tables, the fallback outside a hook, patch and unpatch).

## Planned

1. More GPUs (A100, H100, an A40 again) and the decoder in a runtime: the official
   `dfloat11` package first (`integration.py`, above).
2. ~~A fused DF11 decode + matrix-vector product reading standard DF11 files.~~ Tried
   2026-09-28 and set aside: see "A fused kernel, tried" below.
3. ~~AMD (HIP)~~ and possibly Intel ports. AMD done 2026-10-17 (gfx90c iGPU) and 2026-11-25/26 (MI300X: bit for bit,
   table bits and memory floor in `results/mi300x3/README.md`); [idx8-kernels/cuda/AMD.md](https://github.com/WeightLab/idx8-kernels/tree/main/cuda/AMD.md) has the details.

## Reproduce

    DF11_DIR=<df11pack output> SOURCE_DIR=<source model> python -m unittest -v test_reference
    python -m unittest -v test_integration
    DF11_DIR=... SOURCE_DIR=... python run_mutants.py | tee results/mutants.txt
    python bench.py --df11 DIR --source DIR --out results/X.json        # needs a CUDA GPU
    W=/root/w X=/root/x bash pod/run.sh                                  # on a rented GPU
    python e2e_dfloat11.py --df11 DIR --tokenizer SOURCE_DIR --out results/e2e/X.json   # dfloat11 package, patched and not
    W=/root/w X=/root/x bash pod/run_e2e.sh                              # the same, on a rented GPU
    VARIANTS="1:12 2:12 2:11 2:10" TAG=_v2 W=/root/w X=/root/x bash pod/run.sh   # the table above (commit 0823fe0)

Needs numpy; the GPU parts need cupy, and `dfloat11` 0.5.0 (`--no-deps`) for the official
kernel; `e2e_dfloat11.py` needs `dfloat11` 0.5.0 with its dependencies (torch,
transformers 4: 0.5.0 does not work with transformers 5, see `results/transformers5/`).

## A fused kernel, tried

We tried a fused decode + matrix-vector kernel for standard DF11 files (decode each
window group in shared memory and multiply, without writing the weights; the code is
here: `df11_kernels.py` `Df11FusedMatvec`, `bench_fused.py`, `test_fused.py`). It gave
the right results but was slower than hoped, barely faster than decoding first and then
multiplying: the two decode passes the DF11 format needs cost more, on their own, than a
plain BF16 matrix-vector product. The data will be published with the idx8 kernels,
whose index removes that cost.

## Corrections

*2026-10-04:* `tables.fast_lut` (behind `multi_lut` and the new kernel's lookups, 12- and
11-bit) was wrong for some DF11 tables. It decoded each window followed by zeros, assuming a
prefix code decodes the same whatever follows it; after a code longer than the table the
zeros can reach a position the official encoder fills with a leftover byte, and return a
wrong short code. Found in [idx8-kernels/intel](https://github.com/WeightLab/idx8-kernels/tree/main/intel) (its RESULTS section 5) on a synthetic unit with
large exponents; fixed the same day (an entry is kept only if every value of the next bits,
up to 16, gives the same symbol within the first two tables). `testdata/` and
`test_reference.LargeExponents`, which fail on the old version. No result here is affected:
every unit was decoded bit for bit against the source, and on the 28 Qwen3-0.6B units
(df11pack default, the official tables) the fixed tables equal the old ones at 12 and 11
bits.

## How this was made

Written with Claude Code (Anthropic), under the author's direction. Claude Code wrote
most of the code and documentation and ran the tests; the author chose what to build
and measure, and decides what to publish. Every commit carries a `Co-Authored-By`
trailer. The rules the work follows are in [NORMS.md](../NORMS.md), shared by all the
repos of this project.

## Licence

MIT. The DF11 format and its official kernel are LeanModels/DFloat11's (Apache-2.0);
this repository reads the format and launches the official kernel from the installed
package for comparison, and does not copy its source.
