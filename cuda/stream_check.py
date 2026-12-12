"""Does the WeightLab/dfloat11 clone
(now dfloat11-weightlab) launch every DF11 decode on PyTorch's current CUDA stream? Question raised by
LeanModels/DFloat11 issue #44 (2026-12-09): dfloat11 0.5.0 launches on CuPy's default stream, so a decode is left out
of a captured CUDA graph and is not ordered with work on a non-default stream.

Per decoder (official, v2), on the first --units DF11 units of the model:
  ref    eager decode on the default stream (the mode measured bit for bit against the source on this GPU before);
  graph  the decode and a copy into a static tensor captured with torch.cuda.graph; the shared buffer and the copy
         are zeroed, the graph replayed; the copy must equal ref;
  side   the default stream held busy (torch.cuda._sleep), then on a side stream: buffer zeroed, decode, copy; the
         copy must equal ref (a decode left on the default stream runs after the copy).
Then the whole model: one forward of --tokens tokens (no cache) captured in a graph, shared buffers zeroed, replayed;
logits compared with the eager forward's.

A check that raises (a capture the driver rejects) counts as a failure, with the error kept. Run against the clone
without the fix as well: it must fail there (NORMS 5.1). Exit status 1 when any check fails.

    PYTHONPATH=CLONE python stream_check.py --df11 DIR [--units 8] [--tokens 64] [--out results/X.json]
"""
import argparse, gc, json, platform, time
from pathlib import Path

import torch

SLEEP_CYCLES = 200_000_000  # about 0.12 s at the 1050 Ti's 1.7 GHz: longer than any one decode


def units_of(model):
    return [m for m in model.modules() if hasattr(m, "luts") and hasattr(m, "sign_mantissa")]


def shared_buffers(dfl):
    return list(dfl.TensorManager._tensors.values())


def check_units(model, dfl, n):
    tpb = model.config.dfloat11_config["threads_per_block"]
    bpt = model.config.dfloat11_config["bytes_per_thread"]
    mods = units_of(model)[:n]
    refs = []
    for m in mods:  # all refs first, so the shared buffer is at its largest before any capture
        refs.append(dfl._decode_unit(m, tpb, bpt).clone())
    torch.cuda.synchronize()
    out = {"units": len(mods), "graph_equal": 0, "side_equal": 0, "errors": []}
    for m, ref in zip(mods, refs):
        static = torch.empty_like(ref)
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static.copy_(dfl._decode_unit(m, tpb, bpt))
            for b in shared_buffers(dfl):
                b.zero_()
            static.zero_()
            g.replay()
            torch.cuda.synchronize()
            out["graph_equal"] += torch.equal(static.view(torch.int16), ref.view(torch.int16))
        except Exception as e:  # noqa: BLE001 - a rejected capture is a result
            out["errors"].append(f"graph: {type(e).__name__}: {str(e)[:300]}")
            torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        torch.cuda._sleep(SLEEP_CYCLES)  # on the default stream
        with torch.cuda.stream(side):
            for b in shared_buffers(dfl):
                b.zero_()
            copy = dfl._decode_unit(m, tpb, bpt).clone()
        torch.cuda.synchronize()
        out["side_equal"] += torch.equal(copy.view(torch.int16), ref.view(torch.int16))
    return out


def check_model(model, dfl, tokens):
    ids = torch.arange(1000, 1000 + tokens, device="cuda").unsqueeze(0)
    r = {"tokens": tokens}
    with torch.inference_mode():
        ref = model(input_ids=ids, use_cache=False).logits.float().clone()
        try:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    model(input_ids=ids, use_cache=False)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_out = model(input_ids=ids, use_cache=False).logits
            for b in shared_buffers(dfl):
                b.zero_()
            g.replay()
            torch.cuda.synchronize()
            got = g_out.float()
            r.update(equal=bool(torch.equal(got, ref)), max_abs_diff=float((got - ref).abs().max()),
                     cosine=float(torch.nn.functional.cosine_similarity(got.reshape(-1), ref.reshape(-1), dim=0)),
                     argmax_equal=bool(torch.equal(got.argmax(-1), ref.argmax(-1))))
        except Exception as e:  # noqa: BLE001
            r.update(equal=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            torch.cuda.synchronize()
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import cupy
    import transformers
    from dfloat11 import DFloat11Model, dfloat11 as dfl
    print("dfloat11 from", dfl.__file__, flush=True)
    rows, ok = {}, True
    for mode in ("official", "v2"):
        model = DFloat11Model.from_pretrained(a.df11, device="cuda", decoder=mode).eval()
        assert dfl.get_decoder() == mode
        u = check_units(model, dfl, a.units)
        w = check_model(model, dfl, a.tokens)
        rows[mode] = {"units": u, "model": w}
        ok &= u["graph_equal"] == u["units"] and u["side_equal"] == u["units"] and w["equal"]
        print(mode, json.dumps(rows[mode]), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "all_pass": bool(ok),
               "versions": {"torch": torch.__version__, "cupy": cupy.__version__,
                            "transformers": transformers.__version__, "python": platform.python_version(),
                            "dfloat11": "WeightLab clone (commit in the run's log)"}}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
