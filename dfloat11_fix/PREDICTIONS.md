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

## Check of the first GPU run (added 2026-09-27, after the run)

RTX A5000, commit 7ae394c, fix 33b25b8 (`results/dfloat11_fix/`, `run_RTX_A5000.log`).

| prediction | result | |
|---|---|---|
| 1. fixed on 4.51.3, 4.57.6, 5.17.0: every unit and other parameter identical to the baseline | 34/34 units, 645/645 params (Gemma 3); 38/38, 145/145 (Qwen3-8B); on all three | right |
| 2. Qwen3-8B tokens identical on all three | identical | right |
| 2. Gemma 3 tokens identical on 4.51.3; about 70% likely on 4.57.6 and 5.17.0 | identical on all three | right |
| 3. original 0.5.0 on 5.17.0 fails with the no_init_weights ImportError | fails so, both models | right |

## Added 2026-09-27, before the second GPU run (`pod/run_dfloat11_fix2.sh`)

Fix 0b1bfc5 (stage 2: fused MoE experts; the decode hook refactored).

4. Small Qwen3-MoE and Mixtral (random weights, 2 layers, 8 experts), DF11 by df11pack,
   loaded with the fixed dfloat11 on the GPU (real kernel) against transformers' own BF16
   load: logits bit-identical and tokens identical, on 4.57.6 and 5.17.0.
5. The official releases (Gemma-3-4B, Qwen3-8B) with 0b1bfc5 on 4.57.6 and 5.17.0: every
   unit and parameter identical to the first run's baseline, tokens identical (the
   refactor must not change the dense path).

## Check of the second GPU run (added 2026-09-27, after the run)

GeForce RTX 3090 (Community Cloud; no A5000 was available), commit c063613, fix 0b1bfc5
(`results/dfloat11_fix2/`, `run_GeForce_RTX_3090.log`).

| prediction | result | |
|---|---|---|
| 4. small Qwen3-MoE and Mixtral: logits bit-identical and tokens identical to transformers' BF16 load, 4.57.6 and 5.17.0 | all four: logits identical (max difference 0.0), tokens identical | right |
| 5. official releases with 0b1bfc5: units and parameters identical to the first run's baseline | 34/34 + 645/645 (Gemma 3), 38/38 + 145/145 (Qwen3-8B), both versions | right |
| 5. tokens identical to the first run's baseline | Gemma 3 identical; Qwen3-8B different | wrong |

The Qwen3-8B miss comes from comparing two GPUs, not from the fix: the baseline was run
on the RTX A5000 and this run on an RTX 3090. Run on the same RTX 3090 afterwards, the
original dfloat11 0.5.0 on transformers 4.51.3 gives exactly the tokens of the fixed
version on 4.57.6 and 5.17.0, and its own tokens differ from its A5000 run, with every
weight byte-identical in all of them (`Qwen3-8B-DF11_original_4.51.3.json` in both
result directories). The prediction should have compared tokens on the same GPU only.
