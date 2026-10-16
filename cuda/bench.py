"""The official DFloat11 kernel (decode.ptx, as dfloat11 0.5.0 launches it) against
df11_kernels.Df11Fast on the same standard DF11 files, unit by unit: both checked bit
for bit against the source weights, both timed (CUDA events, median of 20).

    python bench.py --df11 DIR --source DIR [--units N] [--variants 2:11 ...] [--out results/X.json]

On AMD (decode.ptx is NVIDIA only) the official kernel is skipped, and a BF16
device-to-device copy of the same size takes its column, under the key "bf16_copy".
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import numpy as np

from df11format import DF11_FIELDS, Dir, load_unit, unit_weight_names
from df11_kernels import Df11Fast, Df11Official, time_kernel

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--variants", nargs="*", default=["2:11"],
                    help="Df11Fast versions to time, as version:bits (e.g. 1:12 2:12 2:11 2:10)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    d, src = Dir(a.df11), Dir(a.source)
    units = d.units()[: a.units or None]
    rows = []
    B = "bf16_copy" if cp.cuda.runtime.is_hip else "official"   # the baseline's key in the results
    if B == "bf16_copy":
        print("SKIP official DF11 kernel: NVIDIA PTX, no AMD build; Df11Fast timed against a BF16 copy", flush=True)
    for u in units:
        want = cp.asarray(np.concatenate([src.read(n).view("<u2") for n in unit_weight_names(a.df11, u)]))
        t = load_unit(d, u, DF11_FIELDS)
        if B == "official":
            off = Df11Official(t)
            ok = {B: bool(cp.array_equal(off.decode(), want))}
            ms = {B: time_kernel(off.decode, a.repeat)[0]}
        else:                                   # nothing to check: a copy of the source
            off = cp.empty(want.size, cp.uint16)
            ok, ms = {}, {B: time_kernel(lambda o=off, w=want: cp.copyto(o, w), a.repeat)[0]}
        shared = {}
        for v in a.variants:
            ver, bits = (int(x) for x in v.split(":"))
            fast = Df11Fast(t, version=ver, bits=bits)
            fast._out = None
            ok[v] = bool(cp.array_equal(fast.decode(), want))
            ms[v] = time_kernel(fast.decode, a.repeat)[0]
            shared[v] = fast.shared
            del fast
        rows.append({"unit": u, "weights": int(want.size), "bit_identical": ok, "ms": ms, "shared_bytes": shared})
        print(f"{u:24s} {B} {ms[B]:7.3f} ms  " + "  ".join(
            f"{v} {ms[v]:7.3f} (x{ms[B] / ms[v]:4.2f})" for v in a.variants)
            + f"  ok={all(ok.values())}", flush=True)
        del off, want
        cp.get_default_memory_pool().free_all_blocks()
    tot = {k: sum(r["ms"][k] for r in rows) for k in [B] + a.variants}
    props = cp.cuda.runtime.getDeviceProperties(0)
    summary = {"gpu": props["name"].decode() if isinstance(props["name"], bytes) else props["name"],
               "date": time.strftime("%Y-%m-%d"), "cupy": cp.__version__, "python": platform.python_version(),
               "is_hip": bool(cp.cuda.runtime.is_hip), "baseline": B,
               "units": len(rows), "weights": sum(r["weights"] for r in rows),
               "all_bit_identical": all(all(r["bit_identical"].values()) for r in rows),
               "total_ms": tot, f"{B}_over": {v: tot[B] / tot[v] for v in a.variants}}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
