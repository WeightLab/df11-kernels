# dfloat11 0.5.0 and transformers 5

**Status (2026-09-27):** fixed in dfloat11 itself, on the local branch
fix/transformers-compat of a DFloat11 clone (33b25b8, 0b1bfc5, 18c2c9d; not pushed). With
it, the 20 releases below load on 4.51.3, 4.57.6 and 5.17.0 (`release_load_check.txt`),
and dense, Gemma 3, Qwen3-MoE and Mixtral test models match transformers' own loading
(`fix_end_to_end.txt`). GPU checks and predictions: `../dfloat11_fix/`,
`../dfloat11_fix2/`, `../../dfloat11_fix/PREDICTIONS.md`. The sections below describe
the problem as found, before the fix.

**Summary (2026-09-27).** The problems are in dfloat11's own loader, not in transformers.
dfloat11 builds an empty model and places the DF11 tensors itself, by the names they had
in transformers 4.51.3. It bypasses transformers' loader, which since 4.52 renames old
checkpoint names and since 5.0 also fuses MoE experts. Where a name no longer exists,
dfloat11 prints a line and carries on, so the model runs with uninitialised weights and
no error. Transformers 5 has public hooks for everything a fix needs (the renaming
rules, and `ExpertsInterface` for a custom experts forward), so the fix can live in
dfloat11 (or a drop-in) without changing transformers.

## The official DF11 releases (`names.txt`, script `transformers5_names.py`)

Configs of the 45 repositories at huggingface.co/DFloat11, downloaded 2026-09-27
(`df11_configs/`). Each model was built on the meta device (no weights) as dfloat11
builds it, and each DF11 unit was looked up by name; a version passes if it finds the
same units as 4.51.3, the version the files were written with.

| models | 4.51.3 | 4.57.6 | 5.17.0 |
|---|---|---|---|
| 16 dense text models (Llama 3.1/3.3, Qwen2.5, QwQ, Qwen3, Mistral Nemo and Small, Phi-4, DeepSeek-R1 distills) | all units | all units | all units, once the import is fixed |
| Gemma 3 4B, 12B, 27B (`Gemma3ForConditionalGeneration`) | all units | **0 units** | **0 units** |
| OmniGen2-mllm (`Qwen2_5_VLForConditionalGeneration`) | 71 units | **1 of 71** | **1 of 71** |

Gemma 3 and Qwen2.5-VL were restructured in transformers 4.52 (the language model moved
from `language_model.model.*` to `model.language_model.*`; checked on 4.51.3 and 4.52.1).
So these four releases have not loaded correctly with dfloat11 0.5.0 on any transformers
from 4.52 on; transformers 5 is not the cause for them. Not checked here (25 of
the 45): the 19 diffusers models (FLUX, Wan, Qwen-Image, HiDream, SD 3.5, Chroma,
OmniGen2-transformer), which dfloat11 loads into a diffusers model, not through
transformers, and the ComfyUI FLUX file; BAGEL (custom code); and four repositories in
the older DF11 0.1.0 layout, whose config.json holds only `"dfloat11_version": "0.1.0"`
(Dolphin 3.0 x2, Llama-3.1-405B, Qwen2.5-32B).

## What a correct fix needs

1. Import `no_init_weights` from `transformers.initialization`, falling back to
   `transformers.modeling_utils`.
2. Translate DF11 unit and tensor names with the model's own renaming rules
   (`_checkpoint_conversion_mapping` in 4.52-4.x; the conversion mapping in 5.x) before
   placing them. Fixes Gemma 3 and Qwen2.5-VL.
3. MoE under transformers 5: register a DF11 experts function in `ExpertsInterface`
   that decodes only the experts the router picked, into the layout the experts class
   declares (`is_concatenated`, `is_transposed`, `has_bias`, `has_gate`). Decoding all
   experts into the fused tensors would also be correct but decodes every expert on
   every step. No official DF11 release is a transformers MoE; this matters for MoE
   files made with the DF11 compressor or df11pack.
4. Fail loudly: a DF11 tensor that cannot be placed, or a unit pattern that matches no
   module, is an error, not a printed line.
5. Replace `pkg_resources` with `importlib.resources`.

Each fix can be checked on the CPU against ground truth with `transformers5_check.py`
(tiny models, true weights written in place of the kernel's output), then on a GPU.

## First checks (`runs.txt`, script `transformers5_check.py`)

Measured 2026-09-27 on the CPU (`runs.txt`, script `transformers5_check.py`): dfloat11's
own loading and generation code, with only its CUDA kernel replaced by a stand-in that
writes the true weights. Two small random-weight models: a dense Qwen3 (2 layers) and a
Qwen3-MoE (2 layers, 16 experts), compressed by df11pack 0.1.1.

| | transformers 4.57.6 | transformers 5.17.0 |
|---|---|---|
| dense Qwen3 | works: logits and tokens identical to BF16 | fails at load: `ImportError: no_init_weights` |
| dense Qwen3, import fixed | | works: logits and tokens identical to BF16 |
| Qwen3-MoE, import fixed | loads 36 of 36 units | loads 4 of 36 units; the 32 expert units (192 tensors) are skipped with a printed "Cannot find module path" and loading reports success; the experts keep uninitialised weights (layer 0, expert 0: 0% of values equal to the source) |

Causes, in dfloat11 0.5.0's `dfloat11.py`:

1. Line 410 imports `no_init_weights` from `transformers.modeling_utils`; transformers 5
   moved it to `transformers.initialization`. This is the error the A40 run hit
   (`../e2e/SESSION.md`). Fixing the import is enough for the dense model tested.
2. MoE: transformers 5 stores each layer's experts as two fused tensors
   (`Qwen3MoeExperts.gate_up_proj`, `down_proj`, shape experts x rows x columns) instead
   of one `nn.Linear` per expert. DF11 files hold one unit per expert
   (`mlp.experts.N`, as the official DF11 MoE releases are laid out); dfloat11 looks up
   `mlp.experts.N` in the model, does not find it, prints a message and continues. The
   result is a model that runs with wrong expert weights, with no error. Fixing this needs
   code that decodes the experts into the fused tensors, not an import change.
3. Not a transformers issue, found on the way: line 19 imports `pkg_resources`, which
   setuptools 84.0.0 no longer ships (80.9.0 on the pod and 78.1.0 here still do), and
   dfloat11 does not declare setuptools as a dependency.

Scope: two tiny models, CPU, one version of each library; other architectures (for
example the image models DF11 also covers) were not tested. The MoE control under
transformers 4 needed `"num_experts": 16` added to the DF11 config.json, because the test
model's config was written by transformers 5 (`num_local_experts`).
