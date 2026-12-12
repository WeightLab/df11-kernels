"""End to end through the WeightLab/dfloat11 clone
(now dfloat11-weightlab), which has the version 2 decoder integrated (decoder_v2.py):
the same DF11 model loaded with DFloat11Model.from_pretrained(decoder="official") and then decoder="v2", generating
greedily. The tokens must be the same; every compressed module is also decoded by both kernels and compared bit for
bit, then once more with a mutant of v2 (every gap read as 0), which must differ, so the check can fail. The time per
token is measured for both. e2e_dfloat11.py does the same for the official package patched by integration.py.

    PYTHONPATH=CLONE python e2e_clone.py --df11 DIR --tokenizer DIR [--new 128] [--out results/X.json]
"""
import argparse, gc, json, platform, time
from pathlib import Path

import numpy as np
import torch

from e2e_dfloat11 import TEXT, measure


def check_weights(model, dfl):
    """Each compressed module decoded by the official kernel and by v2 through the clone's own _decode_unit."""
    from dfloat11 import decoder_v2
    mods = [m for m in model.modules() if hasattr(m, "luts") and hasattr(m, "gaps")]
    tpb = model.config.dfloat11_config["threads_per_block"]
    bpt = model.config.dfloat11_config["bytes_per_thread"]

    def decode(name, m):
        dfl.set_decoder(name)
        out = dfl._decode_unit(m, tpb, bpt).clone()   # _decode_unit returns the device's shared buffer
        torch.cuda.synchronize()
        return out.view(torch.int16)

    same = mutant_same = 0
    for m in mods:
        ref = decode("official", m)
        same += torch.equal(ref, decode("v2", m))
        key, grid, args, shared = m._df11_v2_launch     # cached by the call above; n_gaps is the last argument
        object.__setattr__(m, "_df11_v2_launch", (key, grid, args[:-1] + (np.int64(0),), shared))
        try:
            mutant_same += torch.equal(ref, decode("v2", m))
        finally:
            object.__delattr__(m, "_df11_v2_launch")
    dfl.set_decoder("v2")
    assert decoder_v2.BITS == 11
    return {"modules": len(mods), "identical": int(same), "mutant_identical": int(mutant_same)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", type=int, default=512)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import transformers
    from dfloat11 import DFloat11Model, dfloat11 as dfl
    from transformers import AutoTokenizer
    print("dfloat11 from", dfl.__file__, flush=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ids = tok(TEXT, return_tensors="pt").input_ids[:, : a.prompt].cuda()
    rows = {}
    for mode in ("official", "v2"):
        torch.cuda.reset_peak_memory_stats()
        model = DFloat11Model.from_pretrained(a.df11, device="cuda", decoder=mode).eval()
        assert dfl.get_decoder() == mode
        r = measure(model, ids, a.new, a.repeat)
        r["gpu_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9   # before check_weights' buffers
        if mode == "v2":
            r["weights"] = check_weights(model, dfl)
        rows[mode] = r
        print(mode, json.dumps({k: v for k, v in r.items() if k != "tokens"}), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"),
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "dfloat11": "WeightLab clone (commit in the run's conditions.txt)",
                            "python": platform.python_version()},
               "prompt_tokens": int(ids.shape[1]), "new_tokens": a.new,
               "same_tokens": rows["official"]["tokens"] == rows["v2"]["tokens"], "weights": rows["v2"]["weights"],
               "official_ms_per_token": rows["official"]["ms_per_token"], "v2_ms_per_token": rows["v2"]["ms_per_token"],
               "official_over_v2": rows["official"]["ms_per_token"] / rows["v2"]["ms_per_token"]}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
