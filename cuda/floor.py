"""The memory floor of a DF11 decode on this GPU: for each unit, a kernel that only reads the unit's encoded bytes
(encoded_exponent, sign_mantissa) and writes as many bytes as the decoded BF16 weights, with no decoding, timed
like bench.py (CUDA events, median of 20). A decoder cannot be faster than this; how close the official kernel and
Df11Fast come to it says whether they are limited by memory or by their own work.

    python floor.py --df11 DIR [--units N] [--bench results/X.json] [--out results/Y.json]

With --bench (bench.py's output for the same files), the totals are compared: each decoder's time / the floor's.
"""
import argparse, json, time
from pathlib import Path

import cupy as cp

from df11format import DF11_FIELDS, Dir, load_unit
from df11_kernels import time_kernel

SRC = r'''
extern "C" __global__ void floor_rw(const ulonglong2* a, long long na, const ulonglong2* b, long long nb,
                                    ulonglong2* out, long long nout, unsigned long long* sink)
{
    // Reads a (na) and b (nb), writes out (nout), all in 16-byte words, grid-stride. The xor of what was read goes
    // into the written words, so neither the loads nor the stores can be dropped by the compiler.
    unsigned long long acc = 0;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long i0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (long long i = i0; i < na; i += stride) { ulonglong2 v = a[i]; acc ^= v.x ^ v.y; }
    for (long long i = i0; i < nb; i += stride) { ulonglong2 v = b[i]; acc ^= v.x ^ v.y; }
    for (long long i = i0; i < nout; i += stride) out[i] = make_ulonglong2(acc, i);
    if (acc == 0x9e3779b97f4a7c15ull) *sink = acc;
}
'''


def words(x):
    """x's bytes as u64 pairs (16-byte words), the last partial word dropped."""
    return cp.ascontiguousarray(x).view(cp.uint8)[: x.nbytes // 16 * 16].view(cp.uint64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--bench", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    fn = cp.RawModule(code=SRC).get_function("floor_rw")
    props = cp.cuda.runtime.getDeviceProperties(0)
    grid = props["multiProcessorCount"] * 8
    sink = cp.zeros(1, cp.uint64)
    d = Dir(a.df11)
    rows = []
    for u in d.units()[: a.units or None]:
        t = load_unit(d, u, DF11_FIELDS)
        enc, sm = cp.asarray(t["encoded_exponent"]), cp.asarray(t["sign_mantissa"])
        n_w = int(sm.size)                                   # one sign/mantissa byte per weight
        ea, sa = words(enc), words(sm)
        out = cp.empty(2 * n_w // 16 * 2, cp.uint64)
        args = (ea, cp.int64(ea.size // 2), sa, cp.int64(sa.size // 2), out, cp.int64(out.size // 2), sink)
        ms = time_kernel(lambda g=args: fn((grid,), (256,), g), a.repeat)[0]
        moved = int(enc.nbytes + sm.nbytes + 2 * n_w)
        # Check that the reads count: the same kernel with nothing to read must take clearly less time.
        wo = (ea, cp.int64(0), sa, cp.int64(0), out, cp.int64(out.size // 2), sink)
        write_only_ms = time_kernel(lambda g=wo: fn((grid,), (256,), g), a.repeat)[0]
        assert write_only_ms < 0.85 * ms, f"{u}: reads not counted ({write_only_ms:.3f} vs {ms:.3f} ms)"
        # Control: cupy's device-to-device copy of one buffer, half the bytes read and half written.
        src, dst = cp.empty(moved // 2, cp.uint8), cp.empty(moved // 2, cp.uint8)
        copy_ms = time_kernel(lambda d=dst, s=src: cp.copyto(d, s), a.repeat)[0]
        rows.append({"unit": u, "weights": n_w, "bytes": moved, "ms": ms, "GB_per_s": moved / ms / 1e6,
                     "copy_ms": copy_ms, "write_only_ms": write_only_ms})
        print(f"{u:24s} floor {ms:7.3f} ms  {moved / ms / 1e6:6.1f} GB/s  (copy {moved / copy_ms / 1e6:6.1f} GB/s)",
              flush=True)
        del t, ea, sa, out, src, dst
        cp.get_default_memory_pool().free_all_blocks()
    tot_ms = sum(r["ms"] for r in rows)
    tot_b = sum(r["bytes"] for r in rows)
    summary = {"gpu": props["name"].decode() if isinstance(props["name"], bytes) else props["name"],
               "date": time.strftime("%Y-%m-%d"), "units": len(rows), "bytes": tot_b, "floor_ms": tot_ms,
               "floor_GB_per_s": tot_b / tot_ms / 1e6, "grid": grid, "block": 256,
               "copy_GB_per_s": tot_b / sum(r["copy_ms"] for r in rows) / 1e6}
    if a.bench:
        b = json.loads(a.bench.read_text())["summary"]
        assert b["units"] == len(rows), "bench.py and floor.py must cover the same units"
        summary["decoder_over_floor"] = {k: v / tot_ms for k, v in b["total_ms"].items()}
        summary["decoder_GB_per_s"] = {k: tot_b / v / 1e6 for k, v in b["total_ms"].items()}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
