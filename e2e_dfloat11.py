"""End to end through the official `dfloat11` package: the same DF11 model loaded with
DFloat11Model.from_pretrained, generating greedily, with the package's own kernel and
then with integration.patch_dfloat11(). The tokens must be the same (the weights are the
same bits); every compressed module is also decoded by both kernels and compared bit for
bit (check_weights); the time per token is measured for both.

    python e2e_dfloat11.py --df11 DIR --tokenizer DIR [--new 128] [--out results/X.json]
"""
import argparse, gc, json, platform, time
from pathlib import Path

import torch

TEXT = ("The history of construction is the history of materials and of the methods to "
        "join them: stone and mortar, timber and nails, steel and bolts, concrete and rebar. ") * 40


def measure(model, ids, new, repeat):
    def run(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)
        torch.cuda.synchronize()
        return time.perf_counter() - t, out[0, ids.shape[1]:].tolist()
    with torch.no_grad():
        run(4)
        prefill = sorted(run(1)[0] for _ in range(repeat))[repeat // 2]
        gens = [run(new) for _ in range(repeat)]
    gen = sorted(g[0] for g in gens)[repeat // 2]
    return {"prefill_ms": prefill * 1e3, "ms_per_token": (gen - prefill) / (new - 1) * 1e3, "tokens": gens[0][1]}


def check_weights(model, bits):
    """Every compressed module decoded by the package's kernel and by the patched one,
    compared bit for bit; then once more with a broken decoder (every gap read as 0),
    which must differ, so the check can fail."""
    import integration
    mods = [m for m in model.modules() if hasattr(m, "luts") and hasattr(m, "gaps")]
    official = integration._saved["_decode"]
    new = integration._make_decode(bits)

    def decode(fn, m):
        n = m.sign_mantissa.numel()
        out = torch.empty(n, dtype=torch.bfloat16, device=m.luts.device)
        grid = (-(-m.encoded_exponent.numel() // (512 * 8)),)
        integration._state.module = m
        try:
            fn(grid=grid, block=(512,), shared_mem=m.shared_mem_size, args=[
                m.luts.data_ptr(), m.encoded_exponent.data_ptr(), m.sign_mantissa.data_ptr(),
                m.output_positions.data_ptr(), m.gaps.data_ptr(), out.data_ptr(),
                m.luts.shape[0], m.encoded_exponent.numel(), n])
        finally:
            integration._state.module = None
        torch.cuda.synchronize()
        return out.view(torch.int16)
    same = sum(torch.equal(decode(official, m), decode(new, m)) for m in mods)
    integration.mutant_n_gaps = 0
    try:
        mutant_same = sum(torch.equal(decode(official, m), decode(new, m)) for m in mods)
    finally:
        integration.mutant_n_gaps = None
    return {"modules": len(mods), "identical": int(same), "mutant_identical": int(mutant_same)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", type=int, default=512)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--bits", type=int, default=11)
    ap.add_argument("--no-cache", action="store_true", help="our adapter without its launch-argument cache")
    ap.add_argument("--modes", nargs="+", default=["official", "new"], choices=["official", "new"],
                    help="which kernels to run (one alone, e.g. under compute-sanitizer, needs half the memory)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import dfloat11, transformers
    from dfloat11 import DFloat11Model
    from transformers import AutoTokenizer
    import integration
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ids = tok(TEXT, return_tensors="pt").input_ids[:, : a.prompt].cuda()
    rows = {}
    for mode in a.modes:
        if mode == "new":
            integration.patch_dfloat11(a.bits, cache=not a.no_cache)
        torch.cuda.reset_peak_memory_stats()
        model = DFloat11Model.from_pretrained(a.df11, device="cuda").eval()
        r = measure(model, ids, a.new, a.repeat)
        r["gpu_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9   # before check_weights' buffers
        if mode == "new":
            r["weights"] = check_weights(model, a.bits)
        rows[mode] = r
        print(mode, json.dumps({k: v for k, v in r.items() if k != "tokens"}), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    integration.unpatch_dfloat11()
    if set(a.modes) != {"official", "new"}:
        summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "modes": a.modes,
                   **{m: {k: v for k, v in rows[m].items() if k != "tokens"} for m in a.modes}}
    else:
        same = rows["official"]["tokens"] == rows["new"]["tokens"]
        summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"),
                   "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                                "dfloat11": getattr(dfloat11, "__version__", "0.5.0 (pinned)"),
                                "python": platform.python_version()},
                   "prompt_tokens": int(ids.shape[1]), "new_tokens": a.new, "bits": a.bits,
                   "same_tokens": same, "weights": rows["new"]["weights"],
                   "official_ms_per_token": rows["official"]["ms_per_token"],
                   "new_ms_per_token": rows["new"]["ms_per_token"],
                   "official_over_new": rows["official"]["ms_per_token"] / rows["new"]["ms_per_token"]}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
