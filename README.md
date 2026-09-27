# df11-new-decoders

New GPU decoders for **standard DFloat11 files**: the files the official DFloat11
compressor or [df11pack](https://github.com/ArnauFerma/df11pack) writes, read unchanged.
The aim is a decoder that is faster than DFloat11's own kernel, gives the same weights
bit for bit, and can later run on more GPUs than NVIDIA's.

**Status (2026-09-27):** measured on one GPU. On an NVIDIA GeForce RTX 3090, the new
decoder (version 2, 11-bit tables) decodes the whole of Qwen3-8B in 40.4 ms against
63.5 ms for the official kernel (1.57x faster), and Qwen3-0.6B
1.47x faster; every unit bit for bit against the source weights, as the
official kernel's (`results/bench_qwen3-8b_GeForce_RTX_3090_v2.json`, `..._0.6b_...`).
One GPU, one model family, kernel time only; the first version was slower (0.82x on an
A40, `results/bench_qwen3-8b_A40.json`) until its shared memory was cut, see below.

| decoder (Qwen3-8B, RTX 3090) | ms | official / this |
|---|---|---|
| official DFloat11 kernel | 63.46 | 1.00x |
| version 1 (one pass, 12-bit tables, ~55 KB shared) | 72.96 | 0.87x |
| version 2, 12-bit tables | 48.67 | 1.30x |
| **version 2, 11-bit tables (default)** | **40.42** | **1.57x** |
| version 2, 10-bit tables | 40.74 | 1.56x |

Predictions for both runs, and how they fared: `results/PREDICTIONS.md`.

## What is here

- `kernels.py`, `Df11Fast`: the new decoder. Same inputs as DFloat11's `decode.cu`
  (`luts`, `encoded_exponent`, `sign_mantissa`, `output_positions`, `gaps`) and the same
  grouping (one thread per 8-byte window, 512 windows per CUDA block). What differs
  (version 2, the default):
  - both passes (count, then decode) take up to three codes per lookup;
  - lookups of 11 bits (tables of 8 + 4 KiB), keeping only the codes that start inside
    the window; DF11's own tables for longer codes;
  - a warp-shuffle prefix sum instead of a scan in shared memory;
  - sign/mantissa bytes read in a coalesced write-out, four weights per 8-byte store,
    instead of by each thread at its own output position.
  About 26 KB of shared memory per block for Qwen3 units, as few as the official
  kernel's, so as many blocks fit per SM. Version 1 decoded each window only once but
  kept every thread's codes in shared memory (about 55 KB), which cost occupancy.
- `kernels.py`, `Df11Official`: launches the official kernel (`decode.ptx` from the
  `dfloat11` package, not redistributed here) exactly as `dfloat11` 0.5.0 does, for
  comparisons.
- `reference.py`: a CPU reference of DF11 decoding, window by window, and of the new
  kernel's window logic (`window_symbols_multi`).
- `df11format.py`, `tables.py`: reading DF11 units from safetensors, and the lookup tables
  built on the host. Copied from `../idx8-decode`, where they were developed.
- `bench.py`: both decoders on the same DF11 files, each checked bit for bit against the
  source weights, both timed (CUDA events, median of 20).
- `pod/run.sh`: that benchmark on a rented GPU, on Qwen3-8B and Qwen3-0.6B compressed by
  df11pack 0.1.0 in its default mode.

## Checked so far (CPU)

`test_reference.py` on df11pack's DF11 output of Qwen3-0.6B (`../idx8-decode/work`):

- DF11 decoding as `decode.cu` does it, window group by window group, gives the source
  weights bit for bit, and each group's count lands on the next group's
  `output_positions`; the last group counts the end-of-data code and padding past the
  last weight (28 extra codes in the unit checked), which the kernel cuts at
  `n_elements` as `decode.cu` does.
- The new window logic (three codes per lookup, cut at the window's end) gives the same
  codes as the plain decoding on 1,200 windows, over 100 of them with a lookup that
  crosses the window's end.
- The tests fail on six one-line mutants, run 2026-09-27: the gap's bit offset, the
  window's end, the mantissa mask, the two end-of-window conditions, and the
  end-of-window test itself.

## Planned

1. More GPUs (A100, H100, an A40 again) and the whole decoder in a runtime.
2. A fused DF11 decode + matrix-vector product reading standard DF11 files, as
   `../idx8-decode` did for its own index (README Result 8 there: 1.12x BF16's time per
   token on an A40, Qwen3-8B).
3. AMD (HIP) and possibly Intel ports; `../idx8-decode/AMD.md` lists what that takes.

## Reproduce

    DF11_DIR=<df11pack output> SOURCE_DIR=<source model> python -m unittest -v test_reference
    python bench.py --df11 DIR --source DIR --out results/X.json        # needs a CUDA GPU
    W=/root/w X=/root/x bash pod/run.sh                                  # on a rented GPU
    VARIANTS="1:12 2:12 2:11 2:10" TAG=_v2 W=/root/w X=/root/x bash pod/run.sh   # the table above (commit 0823fe0)

Needs numpy; the GPU parts need cupy, and `dfloat11` 0.5.0 (`--no-deps`) for the official
kernel.

## How this was made

Written with Claude Code (Anthropic), under the author's direction. Claude Code wrote
most of the code and documentation and ran the tests; the author chose what to build
and measure, and decides what to publish. Every commit carries a `Co-Authored-By`
trailer. The rules the work follows are in [NORMS.md](NORMS.md), shared by all the
repos of this project.

## Licence

MIT. The DF11 format and its official kernel are LeanModels/DFloat11's (Apache-2.0);
this repository reads the format and launches the official kernel from the installed
package for comparison, and does not copy its source.
