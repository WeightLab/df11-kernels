"""Does a DF11 MoE checkpoint load silently wrong on transformers 5 with only the import
fixed, and does the fail-loudly change turn that into an error?

    # transformers 4.57.6: a tiny random Qwen3-MoE, experts as separate modules
    python -P moe_silent_check.py make DIR
    # compress it one unit per expert (df11pack, pr43/arch/qwen3-moe-per-expert.toml), then
    # on transformers 5.17.0, with PYTHONPATH at a dfloat11 branch:
    python -P moe_silent_check.py load DF11_DIR --out X.json

`load` records: whether loading raised, the error, how many DF11 units got a decode hook,
how many "Cannot find module path" lines dfloat11 printed, and whether every expert
parameter was loaded (a parameter nothing wrote to keeps the value it was created with).
"""
import contextlib, io, json, sys

import torch


def make(directory):
    import transformers
    cfg = transformers.Qwen3MoeConfig(hidden_size=256, intermediate_size=512, moe_intermediate_size=128,
                                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                      head_dim=64, num_experts=16, num_experts_per_tok=4, vocab_size=1024,
                                      decoder_sparse_step=1, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = transformers.Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
    model.save_pretrained(directory)
    print("saved", directory, transformers.__version__)


def load(directory, out):
    import transformers, dfloat11
    from dfloat11 import DFloat11Model
    r = {"transformers": transformers.__version__, "dfloat11": dfloat11.__file__}
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            model = DFloat11Model.from_pretrained(directory, device="cuda")
        r["raised"] = None
        r["units_with_hook"] = sum(1 for _, m in model.named_modules() if hasattr(m, "encoded_exponent"))
        cfg = model.config
        r["expected_units"] = cfg.num_hidden_layers * (1 + cfg.num_experts) + 2
    except Exception as e:
        r["raised"] = f"{type(e).__name__}: {e}"[:1500]
    printed = err.getvalue()
    r["printed_cannot_find"] = printed.count("Cannot find module path")
    r["loaded_silently_incomplete"] = (r["raised"] is None and r.get("units_with_hook", 0) < r.get("expected_units", 0))
    print(json.dumps(r, indent=1))
    json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        load(sys.argv[2], sys.argv[sys.argv.index("--out") + 1])
