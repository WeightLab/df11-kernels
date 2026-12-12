"""The second case of LeanModels/DFloat11 issue #44 (2026-12-09): a whole forward run on a non-default CUDA stream. With
the decode launched on CuPy's default stream, the matrix products on the other stream may read the shared weight
buffer before the decode has written it.

Per decoder (official, v2): eager logits of one forward (--tokens tokens, no cache) on the default stream are the
reference. Then the same forward inside `torch.cuda.stream(s)`, the result copied on s, compared bit for bit, for:
  torch_idle     s = torch.cuda.Stream(), default stream idle
  torch_busy     s = torch.cuda.Stream(), default stream held busy first (torch.cuda._sleep)
  nonblock_busy  s = a stream created with cudaStreamNonBlocking (CuPy), wrapped by torch.cuda.ExternalStream,
                 default stream held busy first
The flags of each stream (cuStreamGetFlags: 0 synchronises with the legacy default stream, 1 does not) are recorded.

Run against the clone without and with the stream change. Exit status 1 when a case differs from the reference.

    PYTHONPATH=CLONE python stream_forward_check.py --df11 DIR [--tokens 64] [--out results/X.json]
"""
import argparse
import ctypes
import gc
import json
import platform
import time
from pathlib import Path

import torch

SLEEP_CYCLES = 400_000_000  # about 0.24 s at 1.7 GHz: longer than one forward on this GPU


def stream_flags(ptr):
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuStreamGetFlags.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]  # without them ctypes passes
    lib.cuStreamGetFlags.restype = ctypes.c_int  # the pointer as a 32-bit int (segfault, first run of 2026-12-12)
    flags = ctypes.c_uint(99)
    rc = lib.cuStreamGetFlags(ptr or None, ctypes.byref(flags))
    return int(flags.value) if rc == 0 else f"cuStreamGetFlags error {rc}"


def run_case(model, ids, ref, make_stream, busy):
    s, keep = make_stream()
    s.wait_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()
    if busy:
        torch.cuda._sleep(SLEEP_CYCLES)  # on the default stream
    with torch.inference_mode(), torch.cuda.stream(s):
        out = model(input_ids=ids, use_cache=False).logits.float().clone()
    torch.cuda.synchronize()
    flags = stream_flags(s.cuda_stream)  # before the CuPy stream is released (error 201 and a segfault otherwise)
    del s, keep
    return {"stream_flags": flags, "equal": bool(torch.equal(out, ref)),
            "max_abs_diff": float((out - ref).abs().max()),
            "cosine": float(torch.nn.functional.cosine_similarity(out.reshape(-1), ref.reshape(-1), dim=0)),
            "argmax_equal": bool(torch.equal(out.argmax(-1), ref.argmax(-1)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import cupy as cp
    import transformers
    from dfloat11 import DFloat11Model
    from dfloat11 import dfloat11 as dfl
    print("dfloat11 from", dfl.__file__, flush=True)

    def torch_stream():
        return torch.cuda.Stream(), None

    def nonblocking_stream():
        cs = cp.cuda.Stream(non_blocking=True)
        return torch.cuda.ExternalStream(cs.ptr), cs  # cs kept alive for the case

    cases = {"torch_idle": (torch_stream, False), "torch_busy": (torch_stream, True),
             "nonblock_busy": (nonblocking_stream, True)}
    ids = torch.arange(1000, 1000 + a.tokens, device="cuda").unsqueeze(0)
    rows, ok = {}, True
    for mode in ("official", "v2"):
        model = DFloat11Model.from_pretrained(a.df11, device="cuda", decoder=mode).eval()
        assert dfl.get_decoder() == mode
        with torch.inference_mode():
            ref = model(input_ids=ids, use_cache=False).logits.float().clone()
        torch.cuda.synchronize()
        rows[mode] = {"default_stream_flags": stream_flags(torch.cuda.current_stream().cuda_stream)}
        for name, (make, busy) in cases.items():
            r = run_case(model, ids, ref, make, busy)
            rows[mode][name] = r
            ok &= r["equal"]
        print(mode, json.dumps(rows[mode]), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "all_equal": bool(ok),
               "tokens": a.tokens, "sleep_cycles": SLEEP_CYCLES,
               "versions": {"torch": torch.__version__, "cupy": cp.__version__,
                            "transformers": transformers.__version__, "python": platform.python_version(),
                            "dfloat11": "WeightLab clone (commit in the run's log)"}}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
