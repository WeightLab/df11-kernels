"""Loads an official DF11 release with whichever dfloat11 and transformers are installed,
on a CUDA GPU, and records what was loaded, so runs with different versions can be
compared:

- every DFloat11 unit decoded by the real kernel (its hook called directly), as a
  SHA-256 of the decoded BF16 weights, keyed by a SHA-256 of the unit's encoded bitstream
  (the same file bytes whatever the unit is called in this transformers version);
- a SHA-256 of every other parameter (a sorted list: names differ between versions);
- greedy generation from one chat prompt.

    python -P gpu_check.py --repo DFloat11/gemma-3-4b-it-DF11 --out results/X.json
"""
import argparse, hashlib, json, platform, time, traceback

import torch


def sha(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--new", type=int, default=48)
    a = ap.parse_args()
    import transformers, dfloat11.dfloat11 as D
    from dfloat11 import DFloat11Model
    r = {"repo": a.repo, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
         "transformers": transformers.__version__, "python": platform.python_version(),
         "dfloat11": "fixed" if hasattr(D, "_checkpoint_key_renamer") else "original 0.5.0"}
    print(r, flush=True)
    try:
        model = DFloat11Model.from_pretrained(a.repo, device="cuda")
    except Exception as e:
        r["load_error"] = f"{type(e).__name__}: {e}"[:3000]
        traceback.print_exc()
        json.dump(r, open(a.out, "w"), indent=1)
        return
    units = {}
    with torch.no_grad():
        for name, m in model.named_modules():
            if not hasattr(m, "encoded_exponent") or not m._forward_pre_hooks:
                continue
            for hook in m._forward_pre_hooks.values():
                hook(m, ())
            targets = getattr(m, "weight_injection_modules", None) or [m]
            h = hashlib.sha256()
            for t in targets:
                h.update(sha(t.weight).encode())
            units[sha(m.encoded_exponent)[:24]] = {"name": name, "decoded": h.hexdigest()}
    unit_weights = {id(t.weight) for _, m in model.named_modules() if hasattr(m, "encoded_exponent")
                    for t in (getattr(m, "weight_injection_modules", None) or [m])}
    params = sorted(sha(p) for _, p in model.named_parameters() if id(p) not in unit_weights)
    r.update(units=units, n_units=len(units), params=params, n_params=len(params))
    tok = transformers.AutoTokenizer.from_pretrained(a.repo)
    msgs = [{"role": "user", "content": "Explain in two sentences what lossless compression is."}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to("cuda")
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=a.new, do_sample=False)
    r["tokens"] = out[0, ids.shape[1]:].tolist()
    r["text"] = tok.decode(r["tokens"], skip_special_tokens=True)
    print(r["n_units"], "units,", r["n_params"], "other params;", repr(r["text"][:200]), flush=True)
    json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
