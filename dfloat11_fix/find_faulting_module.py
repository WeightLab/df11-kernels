"""Which module's decode faults in e2e_dfloat11.py's check_weights on Mistral-Nemo? Loads the
DF11 model as that run does (once with the official kernel, freed, then with our decoder
patched in, generating a few tokens), then decodes every compressed module in order with
the official kernel and then ours, synchronising after each and printing the module first,
so the last line before a fault names it.

    PYTHONPATH=<DFloat11 fix>:. python -P find_faulting_module.py --df11 DIR --tokenizer DIR
"""
import argparse, gc, sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import integration  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--df11", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--pad", action="store_true", help="give the official kernel a copy of gaps with 4 KiB of zeros after it")
    a = ap.parse_args()
    from dfloat11 import DFloat11Model
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(a.tokenizer)("Hello " * 100, return_tensors="pt").input_ids[:, :512].cuda()
    m1 = DFloat11Model.from_pretrained(a.df11, device="cuda").eval()
    with torch.no_grad():
        m1.generate(ids, max_new_tokens=4, do_sample=False)
    del m1
    gc.collect()
    torch.cuda.empty_cache()
    integration.patch_dfloat11(11)
    model = DFloat11Model.from_pretrained(a.df11, device="cuda").eval()
    if not a.skip_generate:
        with torch.no_grad():
            model.generate(ids, max_new_tokens=4, do_sample=False)
        torch.cuda.synchronize()
        print("generation with our decoder: ok", flush=True)
    official, new = integration._saved["_decode"], integration._make_decode(11)
    segs = torch.cuda.memory_snapshot()

    def room_after(t):
        p, nb = t.data_ptr(), t.numel() * t.element_size()
        for sg in segs:
            if sg["address"] <= p < sg["address"] + sg["total_size"]:
                return sg["address"] + sg["total_size"] - (p + nb)
        return None
    for name, m in model.named_modules():
        if not (hasattr(m, "luts") and hasattr(m, "gaps")):
            continue
        n = m.sign_mantissa.numel()
        for label, fn in (("official", official), ("ours", new)):
            gaps = m.gaps
            if a.pad and label == "official":
                gaps = torch.zeros(m.gaps.numel() + 4096, dtype=m.gaps.dtype, device="cuda")
                gaps[: m.gaps.numel()] = m.gaps
            print(f"{name} {label} n={n} bytes={m.encoded_exponent.numel()} gaps={m.gaps.numel()} "
                  f"room_after_gaps={room_after(m.gaps)} padded={a.pad and label == 'official'}", flush=True)
            out = torch.empty(n, dtype=torch.bfloat16, device="cuda")
            integration._state.module = m
            fn(grid=(-(-m.encoded_exponent.numel() // 4096),), block=(512,), shared_mem=m.shared_mem_size,
               args=[m.luts.data_ptr(), m.encoded_exponent.data_ptr(), m.sign_mantissa.data_ptr(),
                     m.output_positions.data_ptr(), gaps.data_ptr(), out.data_ptr(),
                     m.luts.shape[0], m.encoded_exponent.numel(), n])
            integration._state.module = None
            torch.cuda.synchronize()
            del out
    print("all modules decoded without a fault", flush=True)


if __name__ == "__main__":
    main()
