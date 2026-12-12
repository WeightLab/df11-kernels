# GPU checks of the DFloat11 transformers-compat fix

The fix is on the local branch fix/transformers-compat of a clone of LeanModels/DFloat11
(~~not pushed~~ pushed on 2026-09-27/28 as branch `fix/transformers-compat` of the author's fork
ArnauFerma/DFloat11, LeanModels/DFloat11 PR #43; also in [dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab)): 33b25b8 (renaming, errors instead of silent skips,
imports) and 0b1bfc5 (MoE experts fused by transformers 5). Predictions and their
checks: `../../dfloat11_fix/PREDICTIONS.md`.

**Run 1** (this directory), 2026-09-27, RunPod Secure Cloud RTX A5000 (24 GB), driver
580.159.04, image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404, torch 2.9.1+cu128;
rented 20:24:06 UTC, deleted 20:37:30 (about 13 minutes, $0.13). Commit 7ae394c, fix
33b25b8. `pod/run_dfloat11_fix.sh`. An A40 pod was created first and deleted after 10
minutes without an SSH port.

**Run 2** (`../dfloat11_fix2/`), 2026-09-27, RunPod Community Cloud GeForce RTX 3090
(24 GB), driver 570.211.01, same image; rented 20:49:22 UTC, deleted 21:10:17 (about 21
minutes, $0.09). Commit c063613, fix 0b1bfc5. `pod/run_dfloat11_fix2.sh`, then by hand
the same-GPU Qwen3-8B baseline (the last lines of its run log).

| check | result | file |
|---|---|---|
| Gemma-3-4B-it-DF11, fixed, transformers 4.51.3 / 4.57.6 / 5.17.0 vs original on 4.51.3 | 34/34 decoded units and 645/645 other parameters byte-identical (SHA-256), tokens identical | `gemma-3-4b-it-DF11_*.json`, run log |
| Qwen3-8B-DF11, same | 38/38 units, 145/145 parameters byte-identical, tokens identical | `Qwen3-8B-DF11_*.json` |
| original 0.5.0 on 5.17.0 | ImportError (`no_init_weights`), both models | `*_original_5.17.0.json` |
| run 2, fix 0b1bfc5: the same releases on 4.57.6 / 5.17.0 | units and parameters byte-identical to run 1's baseline; tokens identical to the original on the same GPU | `../dfloat11_fix2/` |
| run 2: small Qwen3-MoE and Mixtral (random weights, 8 experts, per-expert DF11 units) vs transformers' own BF16 load, 4.57.6 / 5.17.0 | logits bit-identical, tokens identical | `../dfloat11_fix2/sm*_fixed_*.json` |

Greedy tokens depend on the GPU: the original dfloat11 on transformers 4.51.3 gives
different Qwen3-8B tokens on the A5000 and on the RTX 3090 with byte-identical weights;
token comparisons are therefore made on the same GPU.

## After the independent review (2026-09-27)

An independent review (an agent that did not write the fix) found no case of wrong
weights loaded silently, and asked for: a check of every weight of a unit, not only the
first; fused-expert support limited to operations whose shapes cannot be guessed wrongly;
expert buffers on the unit's device; tests for the compressor check; and narrower
wording in the PR draft. Fixed in 18c2c9d, tested on the CPU only: `mutants.txt` (11 of
11 mutants caught, 8 cases with expected outcomes), and `../transformers5/
release_load_check.txt` and `fix_end_to_end.txt` rerun at 18c2c9d. The GPU runs above
were made at 33b25b8 and 0b1bfc5.
