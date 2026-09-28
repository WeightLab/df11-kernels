"""Does DFloat11's official kernel (decode.cu) read past the end of `gaps`, and is that the
illegal memory access seen on Mistral-Nemo (results/families)?

decode.cu reads gaps[t * 5 / 8 + 1] for every thread t of its grid, and the grid is
n_bytes / 4096 rounded up, so the last CUDA block's extra threads read past the array.
For each DF11 module this computes that over-read and the bytes left in the CUDA memory
segment after the array (torch.cuda.memory_snapshot), then runs the official kernel on
the module with the least room: once as is, once with gaps copied into a padded buffer.
The model is loaded twice, freeing the first, as e2e_dfloat11.py does before the crash.

    PYTHONPATH=<DFloat11 fix>:. python -P gaps_overread.py --df11 DIR [--out results/X.json]
"""
import argparse, json, subprocess, sys
from pathlib import Path

import torch


def overread(m):
    """Bytes decode.cu reads past the end of m.gaps."""
    n_bytes = m.encoded_exponent.numel()
    grid = -(-n_bytes // (512 * 8))
    last_index = ((grid * 512 - 1) * 5) // 8 + 1
    return max(0, last_index - (m.gaps.numel() - 1))


def room_after(ptr, nbytes, segments):
    for s in segments:
        if s["address"] <= ptr < s["address"] + s["total_size"]:
            return s["address"] + s["total_size"] - (ptr + nbytes)
    return None


def run_one(a, pad):
    """In a child process (an illegal access poisons the CUDA context): load twice, decode
    the module with the least room with the official kernel, padded or not."""
    code = f"""
import gc, json, torch, dfloat11.dfloat11 as D
from dfloat11 import DFloat11Model
import sys; sys.path.insert(0, {str(Path(__file__).parent)!r})
from gaps_overread import overread, room_after
m1 = DFloat11Model.from_pretrained({a.df11!r}, device="cuda"); del m1; gc.collect(); torch.cuda.empty_cache()
model = DFloat11Model.from_pretrained({a.df11!r}, device="cuda")
segs = torch.cuda.memory_snapshot()
mods = [(n, m) for n, m in model.named_modules() if hasattr(m, "gaps") and hasattr(m, "luts")]
rows = []
for n, m in mods:
    o = overread(m); r = room_after(m.gaps.data_ptr(), m.gaps.numel(), segs)
    rows.append({{"module": n, "gaps": m.gaps.numel(), "overread": o, "room_after": r}})
worst = min(rows, key=lambda x: (x["room_after"] if x["room_after"] is not None else 1 << 60) - x["overread"])
m = dict(mods)[worst["module"]]
gaps = m.gaps
if {pad}:
    g = torch.zeros(gaps.numel() + 4096, dtype=gaps.dtype, device=gaps.device); g[:gaps.numel()] = gaps; gaps = g
n = m.sign_mantissa.numel()
out = torch.empty(n, dtype=torch.bfloat16, device="cuda")
D._decode(grid=(-(-m.encoded_exponent.numel() // 4096),), block=(512,), shared_mem=m.shared_mem_size,
          args=[m.luts.data_ptr(), m.encoded_exponent.data_ptr(), m.sign_mantissa.data_ptr(),
                m.output_positions.data_ptr(), gaps.data_ptr(), out.data_ptr(), m.luts.shape[0],
                m.encoded_exponent.numel(), n])
torch.cuda.synchronize()
print(json.dumps({{"worst": worst, "all": rows, "pad": {pad}, "ok": True}}))
"""
    r = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
    res = json.loads(lines[-1]) if lines else {"pad": pad, "ok": False}
    if r.returncode != 0 or not lines:
        res["ok"] = False
        res["error"] = next((l for l in r.stderr.splitlines() if "Error" in l), r.stderr[-300:])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    as_is = run_one(a, False)
    padded = run_one(a, True)
    s = {"gpu": torch.cuda.get_device_name(), "as_is": {k: v for k, v in as_is.items() if k != "all"},
         "padded": {k: v for k, v in padded.items() if k != "all"}, "modules": as_is.get("all") or padded.get("all")}
    print(json.dumps({k: v for k, v in s.items() if k != "modules"}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
