"""Where the fused kernel's time goes: df11_fused_matvec (variant 1) in full and with its
multiply switched off (decode passes only), against the cuBLAS BF16 matvec and our v2
decoder (decode + write), per unit and in total. Timing only; correctness is bench_fused.py.

    python time_fused_floor.py --df11 DIR --source DIR [--out results/X.json]
"""
import argparse, json, time
from pathlib import Path

import cupy as cp
import torch
import torch.nn.functional as F

from bench_fused import names
from df11_kernels import Df11Fast, Df11FusedMatvec, time_kernel
from df11format import DF11_FIELDS, Dir, load_unit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    d, src = Dir(a.df11), Dir(a.source)
    rows = []
    for u in [u for u in d.units() if u != "model.embed_tokens"]:
        fast = Df11Fast(load_unit(d, u, DF11_FIELDS))
        shapes = [src.index[n][3]["shape"] for n in names(u)]
        mats, start = [], 0
        for o, i in shapes:
            mats.append((start, o, i))
            start += o * i
        fm = Df11FusedMatvec(fast, mats, variant=1)
        ws = [torch.empty(s, dtype=torch.bfloat16, device="cuda").normal_() for s in shapes]
        xs = {i: torch.randn(i, dtype=torch.bfloat16, device="cuda") for _, i in shapes}
        y = torch.empty(sum(o for o, _ in shapes), dtype=torch.bfloat16, device="cuda")

        def fused(decode_only=False):
            for k, (o, i) in enumerate(shapes):
                fm(k, xs[i].data_ptr(), y.data_ptr(), decode_only=decode_only)
        r = {"unit": u, "fused_ms": time_kernel(fused, a.repeat)[0],
             "fused_decode_only_ms": time_kernel(lambda: fused(True), a.repeat)[0],
             "cublas_matvec_ms": time_kernel(lambda: [F.linear(xs[w.shape[1]].view(1, -1), w) for w in ws], a.repeat)[0],
             "v2_decode_ms": time_kernel(fast.decode, a.repeat)[0]}
        rows.append(r)
        print(r, flush=True)
        ws.clear()
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
    tot = {k: sum(r[k] for r in rows) for k in ("fused_ms", "fused_decode_only_ms", "cublas_matvec_ms", "v2_decode_ms")}
    s = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "units": len(rows), **tot,
         "decode_only_over_cublas": tot["fused_decode_only_ms"] / tot["cublas_matvec_ms"],
         "fused_over_cublas": tot["fused_ms"] / tot["cublas_matvec_ms"]}
    print(json.dumps(s, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": s, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
