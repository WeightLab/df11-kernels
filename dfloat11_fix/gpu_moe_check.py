"""A DF11 model loaded with the installed dfloat11 on a CUDA GPU (the real kernel)
against the same BF16 weights loaded by transformers itself: logits of one random
prompt, and greedy tokens.

    python -P gpu_moe_check.py SOURCE_DIR DF11_DIR --out results/X.json
"""
import argparse, json, time
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source"); ap.add_argument("df11"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import transformers, dfloat11.dfloat11 as D
    from dfloat11 import DFloat11Model
    r = {"source": a.source.rstrip("/").split("/")[-1], "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "transformers": transformers.__version__,
         "dfloat11": "fixed" if hasattr(D, "_checkpoint_key_renamer") else "original 0.5.0"}
    ref = transformers.AutoModelForCausalLM.from_pretrained(a.source, torch_dtype=torch.bfloat16).cuda().eval()
    ids = torch.randint(0, ref.config.vocab_size, (1, 32), generator=torch.Generator().manual_seed(0)).cuda()
    with torch.no_grad():
        ref_logits = ref(ids).logits.float().cpu()
        ref_tokens = ref.generate(ids, max_new_tokens=16, do_sample=False)[0, 32:].tolist()
    del ref
    torch.cuda.empty_cache()
    try:
        model = DFloat11Model.from_pretrained(a.df11, device="cuda").eval()
        with torch.no_grad():
            logits = model(ids).logits.float().cpu()
            tokens = model.generate(ids, max_new_tokens=16, do_sample=False)[0, 32:].tolist()
        r.update(logits_identical=bool(torch.equal(logits, ref_logits)),
                 max_abs_diff=float((logits - ref_logits).abs().max()),
                 tokens_identical=tokens == ref_tokens, tokens=tokens, ref_tokens=ref_tokens,
                 df11_units=sum(1 for _, m in model.named_modules() if hasattr(m, "encoded_exponent")))
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"[:2000]
    print(json.dumps({k: v for k, v in r.items() if "tokens" not in k or k.endswith("identical")}), flush=True)
    json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
