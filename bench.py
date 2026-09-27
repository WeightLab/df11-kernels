"""The official DFloat11 kernel (decode.ptx, as dfloat11 0.5.0 launches it) against
kernels.Df11Fast on the same standard DF11 files, unit by unit: both checked bit
for bit against the source weights, both timed (CUDA events, median of 20).

    python bench_df11.py --df11 DIR --source DIR [--units N] [--out results/X.json]
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import numpy as np

from df11format import DF11_FIELDS, Dir, load_unit
from kernels import Df11Fast, Df11Official, time_kernel

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def source_names(unit):
    if unit.startswith("model.layers."):
        return [f"{unit}.{a}.weight" for a in ATTRS]
    return [f"{unit}.weight"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    d, src = Dir(a.df11), Dir(a.source)
    units = d.units()[: a.units or None]
    rows = []
    for u in units:
        want = cp.asarray(np.concatenate([src.read(n).view("<u2") for n in source_names(u)]))
        t = load_unit(d, u, DF11_FIELDS)
        off, fast = Df11Official(t), Df11Fast(t)
        ok_off = bool(cp.array_equal(off.decode(), want))
        ok_fast = bool(cp.array_equal(fast.decode(), want))
        ms_off, _ = time_kernel(off.decode, a.repeat)
        ms_fast, _ = time_kernel(fast.decode, a.repeat)
        rows.append({"unit": u, "weights": int(want.size), "bit_identical": {"official": ok_off, "fast": ok_fast},
                     "ms": {"official": ms_off, "fast": ms_fast}, "shared_bytes": fast.shared})
        print(f"{u:28s} n={want.size:>11,}  official {ms_off:7.3f} ms  fast {ms_fast:7.3f} ms  "
              f"x{ms_off / ms_fast:5.2f}  ok={ok_off and ok_fast}", flush=True)
        del off, fast, want
        cp.get_default_memory_pool().free_all_blocks()
    tot = {k: sum(r["ms"][k] for r in rows) for k in ("official", "fast")}
    props = cp.cuda.runtime.getDeviceProperties(0)
    summary = {"gpu": props["name"].decode() if isinstance(props["name"], bytes) else props["name"],
               "date": time.strftime("%Y-%m-%d"), "cupy": cp.__version__, "python": platform.python_version(),
               "units": len(rows), "weights": sum(r["weights"] for r in rows),
               "all_bit_identical": all(all(r["bit_identical"].values()) for r in rows),
               "total_ms": tot, "official_over_fast": tot["official"] / tot["fast"]}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
