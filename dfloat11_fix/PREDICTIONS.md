# Predictions for the GPU check of the DFloat11 transformers-compat fix

Written 2026-09-27, before any GPU run of the fix (`pod/run_dfloat11_fix.sh`). Fix: the
local DFloat11 branch fix/transformers-compat, commit 33b25b8. Baseline: the original
dfloat11 0.5.0 on transformers 4.51.3.

For DFloat11/gemma-3-4b-it-DF11 and DFloat11/Qwen3-8B-DF11:

1. Fixed dfloat11 on transformers 4.51.3, 4.57.6 and 5.17.0: every unit decodes to the
   same bytes as the baseline, the same number of units (34 and 38), and every other
   parameter has the same bytes.
2. Greedy tokens (48 new, one chat prompt): identical to the baseline for Qwen3-8B on all
   three versions. Gemma 3: identical on 4.51.3; on 4.57.6 and 5.17.0 probably identical
   (about 70%), since the weights are the same but transformers' Gemma 3 code changed
   between these versions (attention implementation defaults, masks).
3. Original dfloat11 0.5.0 on transformers 5.17.0: fails at load with the
   `no_init_weights` ImportError, for both models.
