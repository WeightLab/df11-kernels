"""The idx8 decoder of the WeightLab/dfloat11 clone
(now dfloat11-weightlab) (branch idx8, dfloat11/decoder_idx8.py) on a GPU: every idx8 unit
of a df11pack `--index idx8` directory, loaded as the package loads it (prepare_unit, then decode_unit), compared bit
for bit with the source weights; then once more with a mutant (minlen + 1), which must differ on every unit, so the
check can fail. Times each unit's decode (CUDA events, median of 20).

    PYTHONPATH=CLONE python check_idx8_clone.py --idx8 DIR --source DIR [--out results/X.json]
"""
import argparse, json, time, types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from df11format import Dir, unit_weight_names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from dfloat11 import decoder_idx8 as I
    print("decoder_idx8 from", I.__file__.rsplit("/", 3)[-3], flush=True)
    src = Dir(a.source)
    tensors = {}
    for f in sorted(Path(a.idx8).glob("*.safetensors")):
        tensors.update(load_file(str(f)))
    units = sorted({k.rsplit(".", 1)[0] for k in tensors if k.endswith(".idx8_lengths")},
                   key=lambda s: [int(t) if t.isdigit() else t for t in s.replace(".", " ").split()])
    rows = []
    for u in units:
        m = types.SimpleNamespace()
        m.register_buffer = lambda name, t, m=m: setattr(m, name, t)
        for k in ("luts", "encoded_exponent", "sign_mantissa", *I.FIELDS):
            setattr(m, k, tensors[f"{u}.{k}"].cuda())
        I.prepare_unit(m)
        n = m.sign_mantissa.numel()
        out = torch.empty(n, dtype=torch.bfloat16, device="cuda")
        I.decode_unit(m, out.data_ptr(), n)
        torch.cuda.synchronize()
        want = np.concatenate([src.read(w).view("<u2") for w in unit_weight_names(a.idx8, u)])
        same = bool(np.array_equal(out.view(torch.int16).cpu().numpy().view("<u2"), want))
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ms = []
        for _ in range(a.repeat):
            start.record()
            I.decode_unit(m, out.data_ptr(), n)
            end.record()
            end.synchronize()
            ms.append(start.elapsed_time(end))
        m._idx8_consts["minlen"] += 1                 # mutant: every block length off by one
        object.__delattr__(m, "_idx8_launch")
        I.decode_unit(m, out.data_ptr(), n)
        torch.cuda.synchronize()
        mutant_same = bool(np.array_equal(out.view(torch.int16).cpu().numpy().view("<u2"), want))
        rows.append({"unit": u, "weights": n, "bit_identical": same, "mutant_identical": mutant_same,
                     "ms": float(np.median(ms))})
        print(f"{u:28s} {n:>11,d} ok={same} mutant_ok={mutant_same} {rows[-1]['ms']:.3f} ms", flush=True)
        del m, out
        torch.cuda.empty_cache()
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "units": len(rows),
               "weights": sum(r["weights"] for r in rows), "all_bit_identical": all(r["bit_identical"] for r in rows),
               "mutant_identical_units": sum(r["mutant_identical"] for r in rows),
               "total_ms": sum(r["ms"] for r in rows), "threads": I.THREADS}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))
    raise SystemExit(0 if summary["all_bit_identical"] and summary["mutant_identical_units"] == 0 else 1)


if __name__ == "__main__":
    main()
