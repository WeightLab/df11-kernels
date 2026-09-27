# df11-new-decoders

New GPU decoders for **standard DFloat11 files**: the files the official DFloat11
compressor or [df11pack](https://github.com/ArnauFerma/df11pack) writes, read unchanged.
The aim is a decoder that is faster than DFloat11's own kernel, gives the same weights
bit for bit, and can later run on more GPUs than NVIDIA's.

**Status (2026-09-27): not yet run on a GPU.** The decoder's logic is checked on the
CPU against real DF11 files; the kernel compiles (NVRTC, sm_80: 31 registers, no spills).
Nothing below is a speed measurement.

## What is here

- `kernels.py`, `Df11Fast`: the new decoder. Same inputs as DFloat11's `decode.cu`
  (`luts`, `encoded_exponent`, `sign_mantissa`, `output_positions`, `gaps`) and the same
  grouping (one thread per 8-byte window, 512 windows per CUDA block). What differs:
  - each window is decoded once, not twice (`decode.cu` counts the codes, then decodes
    them again);
  - up to three codes per 12-bit lookup, keeping only the codes that start inside the
    window; DF11's own tables for codes longer than 12 bits;
  - a warp-shuffle prefix sum instead of a scan in shared memory;
  - sign/mantissa bytes read in a coalesced write-out, four weights per 8-byte store,
    instead of by each thread at its own output position.
  About 55 KiB of shared memory per block for Qwen3 units.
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

1. Run `bench.py` on a GPU: bit for bit against the source and the official kernel's
   output, and time both (predictions committed before the run).
2. A fused DF11 decode + matrix-vector product reading standard DF11 files, as
   `../idx8-decode` did for its own index (README Result 8 there: 1.12x BF16's time per
   token on an A40, Qwen3-8B).
3. AMD (HIP) and possibly Intel ports; `../idx8-decode/AMD.md` lists what that takes.

## Reproduce

    DF11_DIR=<df11pack output> SOURCE_DIR=<source model> python -m unittest -v test_reference
    python bench.py --df11 DIR --source DIR --out results/X.json        # needs a CUDA GPU
    W=/root/w X=/root/x bash pod/run.sh                                  # on a rented GPU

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
