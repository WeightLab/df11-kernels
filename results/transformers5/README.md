# dfloat11 0.5.0 and transformers 5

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
