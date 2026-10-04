"""CPU cost per launch of the dfloat11 decode call: the package's own (_decode, a cupy
RawKernel), our adapter without its argument cache, and with it. Measured on every
compressed module of a DF11 model loaded with the dfloat11 package, `--calls` launches
each, timed on the host with perf_counter (launches are asynchronous; the GPU is
synchronised only between the three measurements). This is the Python overhead per
launch, the hypothesis for the Qwen3-0.6B slowdown (README), not the kernels' GPU time.

    PYTHONPATH=<dfloat11 with the fix>:. python -P time_adapter.py --df11 DIR [--out results/X.json]
"""
import argparse, json, statistics, time
from pathlib import Path

import torch

import integration


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from dfloat11 import DFloat11Model
    integration.patch_dfloat11(11)
    model = DFloat11Model.from_pretrained(a.df11, device="cuda").eval()
    official = integration._saved["_decode"]
    ours = {"uncached": integration._make_decode(11, cache=False), "cached": integration._make_decode(11)}
    mods = [m for m in model.modules() if hasattr(m, "luts") and hasattr(m, "gaps")]
    per = {"official": [], "uncached": [], "cached": []}
    for m in mods:
        n = m.sign_mantissa.numel()
        out = torch.empty(n, dtype=torch.bfloat16, device="cuda")
        kw = dict(grid=(-(-m.encoded_exponent.numel() // 4096),), block=(512,), shared_mem=m.shared_mem_size,
                  args=[m.luts.data_ptr(), m.encoded_exponent.data_ptr(), m.sign_mantissa.data_ptr(),
                        m.output_positions.data_ptr(), m.gaps.data_ptr(), out.data_ptr(),
                        m.luts.shape[0], m.encoded_exponent.numel(), n])
        for name, fn in (("official", official), ("uncached", ours["uncached"]), ("cached", ours["cached"])):
            integration._state.module = m
            fn(**kw)                                   # warm: tables, cache, compilation
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(a.calls):
                fn(**kw)
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            integration._state.module = None
            per[name].append((t1 - t0) / a.calls * 1e6)
    s = {"gpu": torch.cuda.get_device_name(), "modules": len(mods), "calls_per_module": a.calls,
         "median_us_per_launch": {k: statistics.median(v) for k, v in per.items()},
         "note": "host time to issue one launch; GPU time not included"}
    print(json.dumps(s, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": s, "per_module_us": per}, indent=1))


if __name__ == "__main__":
    main()
