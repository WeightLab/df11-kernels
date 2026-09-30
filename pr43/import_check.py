"""Checks the minimal import fix (DFloat11 branch pr43-a-import) on the installed
transformers, on the CPU: the loader must pick the no_init_weights of this transformers
version, the context must really skip weight initialisation, and the model must be
BF16. Run it once per transformers version (4.51.3, 4.57.6, 5.0.0, 5.17.0).

    PYTHONPATH=<DFloat11 worktree at pr43-a-import> python -P import_check.py --out X.json

Also: the version test on version strings (release candidates, dev builds), and a
mutant (the two branches of the version test swapped) that must fail to import.
"""
import argparse, inspect, json, sys, textwrap

import torch


def loader_import(swap=False):
    """The import block of DFloat11Model.from_pretrained, run here as the loader runs it."""
    import dfloat11.dfloat11 as D
    src = inspect.getsource(D.DFloat11Model.from_pretrained)
    start = src.index("            import transformers\n")
    end = src.index("            # Initialize model without loading weights")
    block = textwrap.dedent(src[start:end])
    if swap:
        block = block.replace(">= 5", "< 5")
    ns = {}
    exec(block, ns)
    return ns["no_init_weights"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import transformers
    from packaging import version
    r = {"transformers": transformers.__version__, "torch": torch.__version__}

    niw = loader_import()
    r["no_init_weights_module"] = niw.__module__
    expected = "transformers.initialization" if version.parse(transformers.__version__).major >= 5 \
        else "transformers.modeling_utils"
    r["module_as_expected"] = niw.__module__ == expected

    # The context must skip initialisation: count random-initialisation calls (both
    # torch.nn.init.normal_ and Tensor.normal_) while a small model is built, with and
    # without it (without: the count must be > 0, or the check shows nothing).
    calls = {"n": 0}
    orig, orig_t = torch.nn.init.normal_, torch.Tensor.normal_

    def counting(*args, **kw):
        calls["n"] += 1
        return orig(*args, **kw)

    def counting_t(self, *args, **kw):
        calls["n"] += 1
        return orig_t(self, *args, **kw)
    cfg = transformers.AutoConfig.for_model("qwen3", hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                            num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=256)
    torch.nn.init.normal_, torch.Tensor.normal_ = counting, counting_t
    try:
        transformers.AutoModelForCausalLM.from_config(cfg)
        r["init_calls_without_context"] = calls["n"]
        calls["n"] = 0
        with niw():
            model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
        r["init_calls_with_context"] = calls["n"]
    finally:
        torch.nn.init.normal_, torch.Tensor.normal_ = orig, orig_t
    r["all_params_bf16"] = all(p.dtype == torch.bfloat16 for p in model.parameters())

    # The mutant: the branches swapped must fail to import on this version.
    try:
        loader_import(swap=True)
        r["mutant_caught"] = False
    except ImportError as e:
        r["mutant_caught"] = True
        r["mutant_error"] = str(e)[:200]

    # Version strings the test must read right.
    cases = {"4.51.3": 4, "4.57.6": 4, "5.0.0": 5, "5.0.0rc1": 5, "5.0.0.dev0": 5, "5.17.0": 5, "6.0.0": 6}
    r["version_parsing_ok"] = all(version.parse(v).major == m for v, m in cases.items())

    r["pass"] = bool(r["module_as_expected"] and r["init_calls_without_context"] > 0
                     and r["init_calls_with_context"] == 0 and r["all_params_bf16"]
                     and r["mutant_caught"] and r["version_parsing_ok"])
    print(json.dumps(r, indent=1))
    with open(a.out, "w") as f:
        json.dump(r, f, indent=1)
    sys.exit(0 if r["pass"] else 1)


if __name__ == "__main__":
    main()
