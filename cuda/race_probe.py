"""Minimal race probe, no DFloat11: can two CUDA streams overlap on this machine at all?

Stream A (non-blocking): a spin kernel (--spin cycles), then a kernel that writes 1 into a buffer of zeros. Stream B
(non-blocking), launched right after from the host with no ordering: a kernel that copies the buffer. If the streams
run concurrently, B copies the zeros (a race, as intended); if the platform runs work in submission order, B sees the
ones. Repeated --repeat times; also timed: concurrent streams finish B long before A.

    python race_probe.py [--spin 200000000] [--repeat 5] [--out X.json]
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cupy as cp

SRC = r'''
extern "C" __global__ void spin(long long cycles) { long long t0 = clock64(); while (clock64() - t0 < cycles) { } }
extern "C" __global__ void fill(int *x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = 1; }
extern "C" __global__ void copy(const int *x, int *y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i]; }
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spin", type=int, default=200_000_000)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    mod = cp.RawModule(code=SRC)
    spin, fill, copy = (mod.get_function(k) for k in ("spin", "fill", "copy"))
    n = 1 << 20
    rows = []
    for _ in range(a.repeat):
        x, y = cp.zeros(n, cp.int32), cp.full(n, -1, cp.int32)
        sa, sb = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        cp.cuda.Device().synchronize()
        ea0, ea1, eb1 = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
        ea0.record(sa)
        with sa:
            spin((1,), (1,), (cp.int64(a.spin),))
            fill(((n + 255) // 256,), (256,), (x, cp.int32(n)))
        ea1.record(sa)
        with sb:
            copy(((n + 255) // 256,), (256,), (x, y, cp.int32(n)))
        eb1.record(sb)
        cp.cuda.Device().synchronize()
        rows.append({"copy_saw_ones": int((y == 1).sum()), "copy_saw_zeros": int((y == 0).sum()),
                     "a_ms": cp.cuda.get_elapsed_time(ea0, ea1), "b_done_after_a_start_ms": cp.cuda.get_elapsed_time(ea0, eb1)})
    res = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
           "cupy": cp.__version__, "python": platform.python_version(), "uname": platform.release(), "n": n,
           "spin": a.spin, "rows": rows,
           "race_seen": any(r["copy_saw_zeros"] > 0 for r in rows)}
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
