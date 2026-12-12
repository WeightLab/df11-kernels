"""Positive control for stream_forward_check.py (NORMS 5.1): can that check see a race on this setup at all?

The forward runs on a non-blocking stream s, as in stream_forward_check's last case, and its logits are compared bit for
bit with the eager forward on the default stream. Each decode is delayed by a spin kernel (clock64 loop, --spin
cycles) enqueued just before it:
  C1  spin and decode on a fresh non-blocking CuPy stream: nothing orders the decode before the products on s, so a
      check able to see a race must report a difference (before the stream change; after it the clone launches the
      decode on PyTorch's current stream, s, and the spin does not hold it).
  C2  spin and decode on the legacy default stream (CuPy's null stream): the setting of the issue's second case, with
      the default stream held by a GPU kernel instead of torch.cuda._sleep.
  C3  torch.cuda._sleep(N) on the default stream timed with CUDA events: does the "busy" of stream_forward_check last?
  C4  no spin; torch.cuda._sleep on the default stream before the forward, the decode where the clone puts it: the
      issue's second case as stream_forward_check ran it.
With --warm W, W forwards run on s (undelayed) before the measured one, so PyTorch's allocator has blocks cached for s
and allocates without cudaMalloc (which may synchronise the device): hypothesis of 2026-12-12 for why a fresh stream
showed no race.

    PYTHONPATH=CLONE python stream_control_check.py --df11 DIR [--tokens 64] [--spin 20000000] [--warm 0] [--out X.json]
"""
import argparse
import gc
import json
import platform
import time
from pathlib import Path

import torch

SLEEP_CYCLES = 400_000_000  # as in stream_forward_check.py
SPIN_SRC = r'''extern "C" __global__ void spin(long long cycles) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) { }
}'''


def compare(out, ref):
    return {"equal": bool(torch.equal(out, ref)), "max_abs_diff": float((out - ref).abs().max()),
            "cosine": float(torch.nn.functional.cosine_similarity(out.reshape(-1), ref.reshape(-1), dim=0)),
            "argmax_equal": bool(torch.equal(out.argmax(-1), ref.argmax(-1)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--spin", type=int, default=20_000_000)  # about 12 ms at 1.7 GHz, per decode
    ap.add_argument("--warm", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import cupy as cp
    import transformers
    from dfloat11 import DFloat11Model
    from dfloat11 import dfloat11 as dfl
    print("dfloat11 from", dfl.__file__, flush=True)
    spin = cp.RawKernel(SPIN_SRC, "spin")
    ids = torch.arange(1000, 1000 + a.tokens, device="cuda").unsqueeze(0)

    # C3: how long torch.cuda._sleep holds the default stream
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    torch.cuda._sleep(SLEEP_CYCLES)
    t1.record()
    torch.cuda.synchronize()
    c3 = {"sleep_cycles": SLEEP_CYCLES, "sleep_ms": t0.elapsed_time(t1)}
    print("C3", json.dumps(c3), flush=True)

    rows, orig = {"C3": c3}, dfl._decode_unit
    for mode in ("official", "v2"):
        model = DFloat11Model.from_pretrained(a.df11, device="cuda", decoder=mode).eval()
        with torch.inference_mode():
            ref = model(input_ids=ids, use_cache=False).logits.float().clone()
        torch.cuda.synchronize()
        rows[mode] = {}
        for case in ("C1", "C2", "C4"):
            delay_stream = cp.cuda.Stream(non_blocking=True) if case == "C1" else cp.cuda.Stream.null

            def delayed(module, tpb, bpt, _ds=delay_stream):
                with _ds:  # CuPy's current stream: the old clone launches the decode here
                    spin((1,), (1,), (cp.int64(a.spin),))
                    return orig(module, tpb, bpt)

            cs = cp.cuda.Stream(non_blocking=True)
            s = torch.cuda.ExternalStream(cs.ptr)
            s.wait_stream(torch.cuda.current_stream())
            with torch.inference_mode(), torch.cuda.stream(s):
                for _ in range(a.warm):
                    model(input_ids=ids, use_cache=False)
            torch.cuda.synchronize()
            if case == "C4":
                torch.cuda._sleep(SLEEP_CYCLES)  # on the default stream
            else:
                dfl._decode_unit = delayed  # the hooks look the name up at call time
            try:
                tic = time.perf_counter()
                with torch.inference_mode(), torch.cuda.stream(s):
                    out = model(input_ids=ids, use_cache=False).logits.float().clone()
                torch.cuda.synchronize()
                r = compare(out, ref)
                r["seconds"] = time.perf_counter() - tic
            finally:
                dfl._decode_unit = orig
            del s, cs, delay_stream
            rows[mode][case] = r
        print(mode, json.dumps(rows[mode]), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "tokens": a.tokens,
               "spin_cycles": a.spin, "warm": a.warm,
               "versions": {"torch": torch.__version__, "cupy": cp.__version__,
                            "transformers": transformers.__version__, "python": platform.python_version(),
                            "dfloat11": "WeightLab clone (commit in the run's log)"}}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
