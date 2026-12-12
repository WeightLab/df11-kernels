"""The fused DF11 decode + matvec (df11_kernels.Df11FusedMatvec) on standard DF11 files,
per unit, against the cuBLAS batch-1 BF16 matvec and against decoding first (our v2
decoder, and the official kernel) then cuBLAS.

Correctness, as for idx8's fused kernel (WeightLab/idx8-kernels, cuda/bench_fused.py): y = W x in
float64 from the source weights is the reference. Reported per unit: the largest error
relative to the largest |y| (must be below 2^-8, about one BF16 ulp of the largest value),
the share of outputs equal to the float64 result rounded to BF16 (and the same for
cuBLAS), and whether a second run gives the same bits. A deliberately wrong decode
(every sign flipped) must fail the error check.

    python bench_fused.py --df11 DIR --source DIR [--variant 1|2|3] [--units N] [--no-torch] [--out results/X.json]

On AMD the official kernel (NVIDIA PTX) is skipped: its fields are null. The "cublas"
fields are torch's F.linear: cuBLAS on NVIDIA, rocBLAS/hipBLASLt on AMD.

Without torch, or with --no-torch (for GPUs no torch build runs on, such as gfx90c), the
reference is computed on the CPU (numpy, float64) from the source weights, x is drawn by
numpy, and the cuBLAS fields are null: correctness only.
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

from hostref import bf16_to_f64, f64_to_bf16, random_bf16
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
    ap.add_argument("--variant", type=int, default=3, choices=(1, 2, 3, 4),
                    help="1: a block-wide sum per row segment; 2: chunks of 256 weights per warp, "
                         "8 consecutive weights per lane; 3: the same chunks, lanes on consecutive weights; "
                         "4: variant 3 with one decode pass (rows in shared memory), checked bit for bit against 3")
    ap.add_argument("--no-torch", action="store_true", help="reference on the CPU, no cuBLAS baseline (see above)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    d, src = Dir(a.df11), Dir(a.source)
    units = [u for u in d.units() if u != "model.embed_tokens"][: a.units or None]
    use_torch = torch is not None and not a.no_torch
    if use_torch:
        torch.manual_seed(0)
    else:
        rng = np.random.default_rng(0)
        print("no torch: float64 reference on the CPU, no cuBLAS baseline", flush=True)
    ptr = (lambda t: t.data_ptr()) if use_torch else (lambda t: t.data.ptr)
    bits = ((lambda t: t.view(torch.int16).cpu().numpy().view(np.uint16)) if use_torch
            else (lambda t: cp.asnumpy(t)))
    xs, rows, mutant_caught, ident_mutant_caught = {}, [], None, None
    hip = bool(cp.cuda.runtime.is_hip)
    if hip:
        print("SKIP official DF11 kernel: NVIDIA PTX, no AMD build", flush=True)
    for u in units:
        t = load_unit(d, u, DF11_FIELDS)
        fast = Df11Fast(t)
        official = None if hip else Df11Official(t)
        hs = [src.read(n).view(np.uint16).reshape(src.index[n][3]["shape"]) for n in names(u)]
        if use_torch:
            ws = [torch.frombuffer(bytearray(h.tobytes()), dtype=torch.bfloat16).reshape(h.shape).cuda() for h in hs]
        else:
            ws = [cp.asarray(h) for h in hs]
        mats, start = [], 0
        for w in ws:
            mats.append((start, w.shape[0], w.shape[1]))
            start += w.shape[0] * w.shape[1]
            if w.shape[1] not in xs:
                xs[w.shape[1]] = (torch.randn(w.shape[1], dtype=torch.bfloat16, device="cuda") if use_torch
                                  else cp.asarray(random_bf16(rng, w.shape[1])))
        fm = Df11FusedMatvec(fast, mats, variant=a.variant)
        fm3 = Df11FusedMatvec(fast, mats, variant=3) if a.variant == 4 else None
        if use_torch:
            ref_d = torch.cat([(w.double() @ xs[w.shape[1]].double()) for w in ws])
            ref, rounded = ref_d.cpu().numpy(), bits(ref_d.to(torch.bfloat16))   # float64 -> BF16, nearest even
            cub = bits(torch.cat([F.linear(xs[w.shape[1]].view(1, -1), w).view(-1) for w in ws]))
        else:
            ref = np.concatenate([bf16_to_f64(h) @ bf16_to_f64(bits(xs[h.shape[1]])) for h in hs])
            rounded, cub = f64_to_bf16(ref), None
        del hs
        scale = np.abs(ref).max()
        err_cub = None if cub is None else np.abs(bf16_to_f64(cub) - ref).max() / scale
        y = torch.empty(ref.size, dtype=torch.bfloat16, device="cuda") if use_torch else cp.empty(ref.size, cp.uint16)
        offs = [0]
        for w in ws:
            offs.append(offs[-1] + w.shape[0])

        def run(flip=False):
            for i, (w, o) in enumerate(zip(ws, offs)):
                fm(i, ptr(xs[w.shape[1]]), ptr(y[o:]), flip_sign=flip)
            cp.cuda.Device().synchronize()
            return bf16_to_f64(bits(y))

        def fused():
            for i, (w, o) in enumerate(zip(ws, offs)):
                fm(i, ptr(xs[w.shape[1]]), ptr(y[o:]))

        err = np.abs(run() - ref).max() / scale
        again = bits(y).copy()
        run()
        yh = bits(y)                                            # fractions: exact counts / n, in float64
        extra = {"same_on_rerun": bool(np.array_equal(again, yh)),
                 "frac_equal_to_rounded_ref": float(np.mean(yh == rounded)),
                 "frac_equal_to_cublas": None if cub is None else float(np.mean(yh == cub)),
                 "frac_cublas_equal_to_rounded_ref": None if cub is None else float(np.mean(cub == rounded))}
        if fm3 is not None:                                     # variant 4 must give variant 3's bits
            y3 = torch.empty_like(y) if use_torch else cp.empty_like(y)
            for i, (w, o) in enumerate(zip(ws, offs)):
                fm3(i, ptr(xs[w.shape[1]]), ptr(y3[o:]))
            cp.cuda.Device().synchronize()
            extra["identical_to_variant3"] = bool(np.array_equal(bits(y3), yh))
            extra["variant_run"] = fm.variant                   # 3 if the unit's rows were too long for variant 4
            if ident_mutant_caught is None:                     # the comparison must be able to fail
                run(flip=True)
                ident_mutant_caught = not np.array_equal(bits(y3), bits(y))
                run()
            print(f"{u}: variant 4 identical to variant 3: {extra['identical_to_variant3']} (ran variant {fm.variant})", flush=True)
        if mutant_caught is None:
            e_mut = np.abs(run(flip=True) - ref).max() / scale
            mutant_caught = bool(e_mut > TOL)
            print(f"mutant (signs flipped): error {e_mut:.3g}, caught={mutant_caught}", flush=True)

        def cublas():
            for w in ws:
                F.linear(xs[w.shape[1]].view(1, -1), w)
        ms_f, _ = time_kernel(fused, a.repeat)
        ms_c = time_kernel(cublas, a.repeat)[0] if use_torch else None
        ms_d, _ = time_kernel(fast.decode, a.repeat)
        ms_o = None if hip else time_kernel(official.decode, a.repeat)[0]
        row = {"unit": u, "weights": fast.n, "groups": fast.grid[0], "shapes": [list(w.shape) for w in ws],
               "fused_ms": ms_f, "cublas_matvec_ms": ms_c, "v2_decode_ms": ms_d, "official_decode_ms": ms_o,
               "rel_err_fused": err, "rel_err_cublas_bf16_out": err_cub, "ok": bool(err < TOL), **extra}
        rows.append(row)
        print(f"{u:24s} fused {ms_f:.3f} ms  cuBLAS {ms_c}  v2 decode {ms_d:.3f}  official decode {ms_o if hip else f'{ms_o:.3f}'}  "
              f"err {err:.2e} (cuBLAS {err_cub}) ok={row['ok']} {extra}", flush=True)
        ws.clear()
        if use_torch:
            torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
    tot = lambda k: sum(r[k] for r in rows)
    gpu = (torch.cuda.get_device_name() if use_torch
           else cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode())
    s = {"gpu": gpu, "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__ if use_torch else None,
         "reference": "torch float64 on the GPU" if use_torch else "numpy float64 on the CPU",
         "cupy": cp.__version__, "python": platform.python_version(), "variant": a.variant, "units": len(rows), "weights": tot("weights"),
         **({"all_identical_to_variant3": all(r["identical_to_variant3"] for r in rows),
             "identity_mutant_caught": ident_mutant_caught} if a.variant == 4 else {}),
         "all_ok": all(r["ok"] for r in rows), "mutant_caught": mutant_caught,
         "all_same_on_rerun": all(r["same_on_rerun"] for r in rows),
         "fused_ms": tot("fused_ms"), "cublas_matvec_ms": tot("cublas_matvec_ms") if use_torch else None,
         "v2_decode_ms": tot("v2_decode_ms"), "official_decode_ms": None if hip else tot("official_decode_ms"),
         "is_hip": hip}
    for k in ("frac_equal_to_rounded_ref", "frac_equal_to_cublas", "frac_cublas_equal_to_rounded_ref"):
        s["min_" + k] = min(r[k] for r in rows) if rows[0][k] is not None else None
    c = s["cublas_matvec_ms"]
    s["fused_over_cublas"] = None if c is None else s["fused_ms"] / c
    s["v2_decode_plus_cublas_over_fused"] = None if c is None else (s["v2_decode_ms"] + c) / s["fused_ms"]
    s["official_decode_plus_cublas_over_fused"] = (None if hip or c is None else
                                                   (s["official_decode_ms"] + c) / s["fused_ms"])
    print(json.dumps(s, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": s, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
