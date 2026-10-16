"""The fused DF11 decode + matvec (df11_kernels.Df11FusedMatvec) on standard DF11 files,
per unit, against the cuBLAS batch-1 BF16 matvec and against decoding first (our v2
decoder, and the official kernel) then cuBLAS.

Correctness, as for idx8's fused kernel (../../idx8-kernels/cuda/bench_fused.py): y = W x in
float64 from the source weights is the reference. Reported per unit: the largest error
relative to the largest |y| (must be below 2^-8, about one BF16 ulp of the largest value),
the share of outputs equal to the float64 result rounded to BF16 (and the same for
cuBLAS), and whether a second run gives the same bits. A deliberately wrong decode
(every sign flipped) must fail the error check.

    python bench_fused.py --df11 DIR --source DIR [--variant 1|2|3] [--units N] [--out results/X.json]

On AMD the official kernel (NVIDIA PTX) is skipped: its fields are null. The "cublas"
fields are torch's F.linear: cuBLAS on NVIDIA, rocBLAS/hipBLASLt on AMD.
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import torch
import torch.nn.functional as F

from df11_kernels import Df11Fast, Df11FusedMatvec, Df11Official, time_kernel
from df11format import DF11_FIELDS, Dir, load_unit

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
TOL = 2 ** -8


def names(unit):
    return [f"{unit}.{a}.weight" for a in ATTRS] if unit.startswith("model.layers.") else [f"{unit}.weight"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--variant", type=int, default=3, choices=(1, 2, 3),
                    help="1: a block-wide sum per row segment; 2: chunks of 256 weights per warp, "
                         "8 consecutive weights per lane; 3: the same chunks, lanes on consecutive weights")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    d, src = Dir(a.df11), Dir(a.source)
    units = [u for u in d.units() if u != "model.embed_tokens"][: a.units or None]
    torch.manual_seed(0)
    xs, rows, mutant_caught = {}, [], None
    hip = bool(cp.cuda.runtime.is_hip)
    if hip:
        print("SKIP official DF11 kernel: NVIDIA PTX, no AMD build", flush=True)
    for u in units:
        t = load_unit(d, u, DF11_FIELDS)
        fast = Df11Fast(t)
        official = None if hip else Df11Official(t)
        ws = [torch.frombuffer(bytearray(src.read(n).tobytes()), dtype=torch.bfloat16)
              .reshape(src.index[n][3]["shape"]).cuda() for n in names(u)]
        mats, start = [], 0
        for w in ws:
            mats.append((start, w.shape[0], w.shape[1]))
            start += w.numel()
            xs.setdefault(w.shape[1], torch.randn(w.shape[1], dtype=torch.bfloat16, device="cuda"))
        fm = Df11FusedMatvec(fast, mats, variant=a.variant)
        ref = torch.cat([(w.double() @ xs[w.shape[1]].double()) for w in ws])
        scale = ref.abs().max().item()
        cub = torch.cat([F.linear(xs[w.shape[1]].view(1, -1), w).view(-1) for w in ws])
        err_cub = (cub.double() - ref).abs().max().item() / scale
        y = torch.empty(ref.numel(), dtype=torch.bfloat16, device="cuda")
        offs = [0]
        for w in ws:
            offs.append(offs[-1] + w.shape[0])

        def run(flip=False):
            for i, (w, o) in enumerate(zip(ws, offs)):
                fm(i, xs[w.shape[1]].data_ptr(), y[o:].data_ptr(), flip_sign=flip)
            torch.cuda.synchronize()
            return y.double()

        def fused():
            for i, (w, o) in enumerate(zip(ws, offs)):
                fm(i, xs[w.shape[1]].data_ptr(), y[o:].data_ptr())

        err = (run() - ref).abs().max().item() / scale
        again = y.clone()
        run()
        rounded = ref.to(torch.bfloat16)                        # float64 -> BF16, nearest even
        extra = {"same_on_rerun": bool(torch.equal(again.view(torch.int16), y.view(torch.int16))),
                 "frac_equal_to_rounded_ref": (y.view(torch.int16) == rounded.view(torch.int16)).float().mean().item(),
                 "frac_equal_to_cublas": (y.view(torch.int16) == cub.view(torch.int16)).float().mean().item(),
                 "frac_cublas_equal_to_rounded_ref": (cub.view(torch.int16) == rounded.view(torch.int16)).float().mean().item()}
        if mutant_caught is None:
            e_mut = (run(flip=True) - ref).abs().max().item() / scale
            mutant_caught = bool(e_mut > TOL)
            print(f"mutant (signs flipped): error {e_mut:.3g}, caught={mutant_caught}", flush=True)

        def cublas():
            for w in ws:
                F.linear(xs[w.shape[1]].view(1, -1), w)
        ms_f, _ = time_kernel(fused, a.repeat)
        ms_c, _ = time_kernel(cublas, a.repeat)
        ms_d, _ = time_kernel(fast.decode, a.repeat)
        ms_o = None if hip else time_kernel(official.decode, a.repeat)[0]
        row = {"unit": u, "weights": fast.n, "groups": fast.grid[0], "shapes": [list(w.shape) for w in ws],
               "fused_ms": ms_f, "cublas_matvec_ms": ms_c, "v2_decode_ms": ms_d, "official_decode_ms": ms_o,
               "rel_err_fused": err, "rel_err_cublas_bf16_out": err_cub, "ok": err < TOL, **extra}
        rows.append(row)
        print(f"{u:24s} fused {ms_f:.3f} ms  cuBLAS {ms_c:.3f}  v2 decode {ms_d:.3f}  official decode {ms_o if hip else f'{ms_o:.3f}'}  "
              f"err {err:.2e} (cuBLAS {err_cub:.2e}) ok={row['ok']} {extra}", flush=True)
        ws.clear()
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
    tot = lambda k: sum(r[k] for r in rows)
    s = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__,
         "cupy": cp.__version__, "python": platform.python_version(), "variant": a.variant, "units": len(rows), "weights": tot("weights"),
         "all_ok": all(r["ok"] for r in rows), "mutant_caught": mutant_caught,
         "all_same_on_rerun": all(r["same_on_rerun"] for r in rows),
         "fused_ms": tot("fused_ms"), "cublas_matvec_ms": tot("cublas_matvec_ms"),
         "v2_decode_ms": tot("v2_decode_ms"), "official_decode_ms": None if hip else tot("official_decode_ms"),
         "is_hip": hip}
    for k in ("frac_equal_to_rounded_ref", "frac_equal_to_cublas", "frac_cublas_equal_to_rounded_ref"):
        s["min_" + k] = min(r[k] for r in rows)
    s["fused_over_cublas"] = s["fused_ms"] / s["cublas_matvec_ms"]
    s["v2_decode_plus_cublas_over_fused"] = (s["v2_decode_ms"] + s["cublas_matvec_ms"]) / s["fused_ms"]
    s["official_decode_plus_cublas_over_fused"] = (None if hip else
                                                   (s["official_decode_ms"] + s["cublas_matvec_ms"]) / s["fused_ms"])
    print(json.dumps(s, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": s, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
