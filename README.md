# df11-kernels

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

The repository was regenerated on 2026-12-12 to keep small private details (a user name, a local path) out of its
public history; dates and file contents otherwise unchanged (one unpublished file and the two commits that only changed it left out,
and a session line removed from every commit message), see `REWRITTEN_HASHES.md`.

Decoders for **standard DFloat11 files** (the official compressor's or
[df11pack](https://github.com/WeightLab/df11pack)'s default output), read unchanged. One
folder per backend; each holds its own code, tests and results.

| backend | where | details |
|---|---|---|
| NVIDIA GPUs (CUDA) | [`cuda/`](cuda/) | [cuda/README.md](cuda/README.md); also the adapter for the official `dfloat11` package, the fused decode + matvec attempt, and the evidence for the transformers-compatibility fix |
| Intel GPUs (OpenCL) | [`intel/`](intel/) | [intel/README.md](intel/README.md); made in [idx8-kernels/intel](https://github.com/WeightLab/idx8-kernels/tree/main/intel) and moved here on 2026-10-04 (its first sessions' raw data stays there) |

Results, with the GPUs and models they cover, are in each folder's `RESULTS.md` (how they were measured: its
`METHODOLOGY.md`); they are not repeated here. The measurements of the fused attempt are in idx8-kernels, [`cuda/results/df11_fused/`](https://github.com/WeightLab/idx8-kernels/tree/main/cuda/results/df11_fused).

Until 2026-10-04, `cuda/` was the repository `df11-new-decoders`; its history is in this
repository's log. `intel/` came from idx8-kernels on 2026-10-04 as a copy, without its history; the
commits its docs cite are in [idx8-kernels](https://github.com/WeightLab/idx8-kernels)' log, under the new hashes
its [REWRITTEN_HASHES.md](https://github.com/WeightLab/idx8-kernels/blob/main/REWRITTEN_HASHES.md) gives for them (that repository was rewritten on 2026-10-07).
Commit hashes cited in docs and logs written before 2026-12-12 are the old ones: look them up in [REWRITTEN_HASHES.md](REWRITTEN_HASHES.md).

Outside work used, with licences: [ATTRIBUTION.md](ATTRIBUTION.md). The review before publication:
[REVIEW_2026-12-12.md](REVIEW_2026-12-12.md); the history checks (regeneration, secrets and names): `history/`.

## How this was made

Written with Claude Code (Anthropic), under the author's direction. Claude Code wrote most of
the code, the kernels and the documentation and ran the tests and measurements; the author
chose what to build and measure, and decides what to publish. Every commit carries a
`Co-Authored-By` trailer.

The rules the work follows are in [NORMS.md](NORMS.md); how to report a problem is in
[REPORTING.md](REPORTING.md).

## Licence

MIT (`LICENSE`). Outside work keeps its own licence (`ATTRIBUTION.md`).
