"""The time per token of the plain BF16 model (no DF11, no decode), with the same prompt, settings and measurement as
e2e_dfloat11.py: what the host and the GPU need per token when no weights are decoded.

    python bf16_token.py --model DIR [--new 128] [--out results/X.json]
"""
import argparse, json, time
from pathlib import Path

import torch

from e2e_dfloat11 import TEXT, measure


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", type=int, default=512)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = tok(TEXT, return_tensors="pt").input_ids[:, : a.prompt].cuda()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    r = measure(model, ids, a.new, a.repeat)
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__,
               "prompt_tokens": int(ids.shape[1]), "new_tokens": a.new,
               "prefill_ms": r["prefill_ms"], "ms_per_token": r["ms_per_token"]}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "tokens": r["tokens"]}, indent=1))


if __name__ == "__main__":
    main()
