# Predictions before the first GPU run of Df11Fast (pod/run.sh)

Written 2026-09-27, before any GPU run of this repository's code; committed before it.
Inputs: `../idx8-decode` README Result 1 (A40, Qwen3-8B: the official DF11 kernel 68.9 ms)
and Result 7 (A100: idx8 v4, with the same multi-code lookup, 1.98x the official kernel).

- Df11Fast decodes every unit of Qwen3-8B and Qwen3-0.6B bit for bit against the source,
  as the official kernel does.
- On an A40 (or whatever GPU the pod gets), Df11Fast is 1.8x faster than the official
  kernel on the whole Qwen3-8B (range 1.4-2.3): less than idx8 v4's 1.98x, because DF11's
  windows are short (about 24 codes each), so each thread's fixed costs weigh more, and
  the 512-window groups cannot be tuned.
- The ratio on Qwen3-0.6B (layers only) is within 10% of the 8B's.

## Check against the results (added 2026-09-27, after the run)

`bench_qwen3-8b_A40.json`, `bench_qwen3-0.6b_A40.json` (A40, 15:17-15:20 UTC, commit 5246442).

| prediction | result | |
|---|---|---|
| every unit bit for bit, both decoders | all units of both models, both decoders | right |
| Df11Fast 1.8x faster on Qwen3-8B (1.4-2.3) | 0.82x: 84.02 ms against 69.09 ms, slower | wrong |
| 0.6B ratio within 10% of the 8B's | 0.85x against 0.82x | right |

Why, from the per-unit data: the units whose shared memory is under 50,000 bytes
(2 of 38, about 49.4-49.5 KB: two CUDA blocks fit in the A40's 100 KB per SM)
run at 1.14x the official kernel; the others (55-57 KB, one block per SM) at
0.81x. The official kernel uses about 28 KB (three blocks). Next: cut the
shared memory (smaller lookup tables, no second table at the window's end) and run again.

## Added 2026-09-27, before the run of version 2 (two passes, smaller tables)

Written after the first run (version 1: 0.82x; 1.14x on the units whose shared memory
allowed two blocks per SM) and before any run of version 2.

- Every variant bit for bit, on both models.
- Version 2 with 11-bit tables (about 26.5 KB of shared memory, three blocks per SM on
  an A40, as the official kernel): 1.4x the official kernel on Qwen3-8B (range 1.15-1.8).
  Decoding twice costs less than one block per SM did, since the counting pass takes
  about 2.8 codes per lookup.
- 12-bit tables (about 38.5 KB, two blocks per SM): slower than 11-bit; 10-bit (about
  20 KB): within 5% of 11-bit.
- Version 1 again: about 0.82x, as in the first run.

### Check of the version 2 predictions (added 2026-09-27, after the run)

The pod was an NVIDIA GeForce RTX 3090 (Community Cloud; no A40 in stock); every
variant and the official kernel were timed in the same run
(`bench_qwen3-8b_GeForce_RTX_3090_v2.json`, `..._0.6b_...`, commit 0823fe0).

| prediction | result | |
|---|---|---|
| every variant bit for bit | all units, both models, all variants | right |
| version 2, 11-bit: 1.4x the official kernel on Qwen3-8B (1.15-1.8) | 1.57x (40.42 ms against 63.46) | right |
| 12-bit slower than 11-bit; 10-bit within 5% of 11-bit | 12-bit 1.30x; 10-bit 1.56x (+0.8%) | right |
| version 1 again about 0.82x | 0.87x | right |

Shared memory per block (Qwen3-8B, model.layers.3): version 1 55,474 bytes; version 2 with
12-, 11- and 10-bit tables 37,554, 25,266 and 19,122. Qwen3-0.6B: version 2, 11-bit, 1.47x.

## Added 2026-09-27, before the end-to-end run (`e2e_dfloat11.py`, `pod/run_e2e.sh`)

The new decoder inside the official `dfloat11` 0.5.0 package (`integration.py`), against
the package's own kernel, same process, same DF11 files, greedy generation, 512-token
prompt, 128 new tokens. Written before any run of the integration on a GPU.

- The patched package gives the same tokens as the unpatched one, on both models.
- `check_weights`: every compressed module decoded identically by both kernels; with the
  mutant decoder (every gap read as 0), no module identical.
- Qwen3-8B, time per token (on an RTX 3090 or an A40): the package decodes the whole
  model once per token, about 63 ms with its kernel on the RTX 3090 and 40 ms with ours
  (bench), plus about 30-40 ms for the rest of the step. Prediction: official / patched
  about 1.25x (range 1.1-1.45).
- Qwen3-0.6B: the rest of the step (Python, launches) dominates; 1.05-1.2x.

### Check of the end-to-end predictions (added 2026-09-27, after the run)

The pod was an NVIDIA A40 (Secure Cloud; no RTX 3090 available). Files:
`results/e2e/e2e_qwen3-8b_A40.json`, `..._0.6b_...` (commit 2abb3da); a first complete
run (commit 1ef99aa, `results/e2e/attempt_1ef99aa/`) gave times within 2%. Session:
`results/e2e/SESSION.md`.

| prediction | result | |
|---|---|---|
| same tokens, patched and not, both models | same, both models (128 new tokens each) | right |
| every module identical; none with the mutant | 38/38 and 28/28 identical; 0 with the mutant | right |
| Qwen3-8B: official / patched about 1.25x (1.1-1.45) | 1.26x (107.05 against 85.01 ms/token) | right |
| Qwen3-0.6B: 1.05-1.2x | 0.98x (26.20 against 26.84 ms/token) | wrong |

The 0.6B miss, a hypothesis not yet tested: at this size the step waits on the CPU
(launches, Python) rather than on the decoder, so a faster kernel saves nothing and the
adapter's extra Python per launch (argument conversion, table lookup; about 23 µs per
module if it accounts for the whole 0.64 ms over 28 modules) shows. A profile of one
step would tell.
