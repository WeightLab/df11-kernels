"""Qwen3-30B-A3B on transformers 5, end to end, on one GPU: the BF16 model loaded by
transformers (the control), or the DF11 model loaded by the installed dfloat11 (the fix
branch: per-expert units, only the routed experts decoded). Greedy generation from one
prompt; time per new token; peak GPU memory. The BF16 run also records a SHA-256 of layer
0's fused expert parameters (gate_up_proj, down_proj) as transformers holds them, for
moe_decode_cost.py.

    python -P moe_e2e.py --mode bf16 --source DIR --out bf16.json
    PYTHONPATH=<dfloat11 fix branch> python -P moe_e2e.py --mode df11 --df11 DIR --source DIR \\
        --control bf16.json --out df11.json
"""
import argparse, hashlib, json, time

import torch

PROMPT = "Explain in three sentences how a mixture-of-experts language model chooses its experts."


def sha(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def generate(model, tok, new):
    msgs = [{"role": "user", "content": PROMPT}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to("cuda")
    with torch.no_grad():
        model.generate(ids, max_new_tokens=2, min_new_tokens=2, do_sample=False)      # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate(ids, max_new_tokens=1, min_new_tokens=1, do_sample=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        out = model.generate(ids, max_new_tokens=new, min_new_tokens=new, do_sample=False)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
    first = t1 - t0                                        # prompt + one token
    return out[0, ids.shape[1]:].tolist(), first, ((t2 - t1) - first) / (new - 1) if new > 1 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("bf16", "df11"), required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--df11")
    ap.add_argument("--control")
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(a.source)
    r = {"mode": a.mode, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
         "transformers": transformers.__version__, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    torch.cuda.reset_peak_memory_stats()
    if a.mode == "bf16":
        model = transformers.AutoModelForCausalLM.from_pretrained(a.source, dtype=torch.bfloat16).cuda().eval()
        ex = model.model.layers[0].mlp.experts
        r["layer0_fused"] = {n: {"shape": list(getattr(ex, n).shape), "sha256": sha(getattr(ex, n))}
                             for n in ("gate_up_proj", "down_proj")}
    else:
        import dfloat11
        from dfloat11 import DFloat11Model
        r["dfloat11"] = dfloat11.__file__
        try:
            model = DFloat11Model.from_pretrained(a.df11, device="cuda").eval()
        except Exception as e:                            # recorded, not hidden
            r["load_error"] = f"{type(e).__name__}: {e}"[:3000]
            json.dump(r, open(a.out, "w"), indent=1)
            raise
        r["df11_units"] = sum(1 for _, m in model.named_modules() if hasattr(m, "encoded_exponent"))
    tokens, first_s, per_token_s = generate(model, tok, a.new)
    r.update(tokens=tokens, text=tok.decode(tokens, skip_special_tokens=True), prompt_plus_one_token_s=first_s,
             s_per_new_token=per_token_s, peak_gpu_GB=torch.cuda.max_memory_allocated() / 1e9)
    if a.control:
        c = json.load(open(a.control))
        r["tokens_identical_to_control"] = tokens == c["tokens"]
        r["first_divergence"] = next((i for i, (x, y) in enumerate(zip(tokens, c["tokens"])) if x != y), None)
    print(json.dumps({k: v for k, v in r.items() if k != "tokens"}, indent=1))
    json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
