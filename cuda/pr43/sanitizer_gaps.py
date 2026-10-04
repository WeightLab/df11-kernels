"""Reproduce the official DFloat11 kernel's read past the end of `gaps`, deterministically.

One compressed unit of an official release is decoded with the official kernel (decode.ptx
of the installed dfloat11 package, launched as dfloat11 0.5.0 launches it). Every input
gets its own cudaMalloc of exactly its size (no allocator pool), so NVIDIA's
compute-sanitizer (memcheck) sees each buffer's real end:

    --gaps exact  gaps as in the file                      -> expect one invalid 1-byte read
    --gaps 00     gaps + 8 bytes of 0x00 (dfloat11's fix)  -> expect no error
    --gaps ff     gaps + 8 bytes of 0xFF                   -> expect no error

In every mode the decoded weights are compared with the unit's source BF16 weights
(ground truth, read from the source model's file by byte range), and the SHA-256 of the
output is printed: 00 and ff must give the same bytes, so the byte past the end cannot
change a value.

    compute-sanitizer --tool memcheck python sanitizer_gaps.py --gaps exact
"""
import argparse, hashlib, json, math, os, struct, sys, urllib.request

import numpy as np

DF11 = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps", "split_positions")


def get(url, rng=None):
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng}"} if rng else {})
    return urllib.request.urlopen(req, timeout=120).read()


def header(url):
    n = struct.unpack("<Q", get(url, "0-7"))[0]
    h = json.loads(get(url, f"8-{7 + n}"))
    h.pop("__metadata__", None)
    return h, 8 + n


def tensors_by_range(repo, sha, names, cache):
    """name -> (dtype, shape, bytes) for the given tensors of a repo, fetched by byte range."""
    api = json.loads(get(f"https://huggingface.co/api/models/{repo}"))
    files = [s["rfilename"] for s in api["siblings"] if s["rfilename"].endswith(".safetensors")]
    out = {}
    for f in files:
        url = f"https://huggingface.co/{repo}/resolve/{sha}/{f}"
        h, base = header(url)
        for n in names:
            if n in h and n not in out:
                s, e = h[n]["data_offsets"]
                path = os.path.join(cache, (repo + "/" + n).replace("/", "_"))
                if not os.path.exists(path):
                    with open(path, "wb") as fh:
                        fh.write(get(url, f"{base + s}-{base + e - 1}") if e > s else b"")
                out[n] = (h[n]["dtype"], h[n]["shape"], open(path, "rb").read())
    missing = [n for n in names if n not in out]
    if missing:
        raise SystemExit(f"{repo}@{sha}: tensors not found: {missing[:4]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="DFloat11/Qwen3-4B-DF11")
    ap.add_argument("--source", default="Qwen/Qwen3-4B")
    ap.add_argument("--unit", default="model.layers.0")
    ap.add_argument("--gaps", choices=("exact", "00", "ff"), required=True)
    ap.add_argument("--cache", default="/tmp/sanitizer_gaps")
    ap.add_argument("--out")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    import cupy as cp
    from cupy.cuda import runtime as rt
    import dfloat11

    rev = json.loads(get(f"https://huggingface.co/api/models/{a.repo}"))["sha"]
    srev = json.loads(get(f"https://huggingface.co/api/models/{a.source}"))["sha"]
    cfg = json.loads(get(f"https://huggingface.co/{a.repo}/resolve/{rev}/config.json"))["dfloat11_config"]
    tpb, bpt = cfg["threads_per_block"][0], cfg["bytes_per_thread"]
    attrs = next(v for p, v in cfg["pattern_dict"].items() if __import__("re").fullmatch(p, a.unit))
    t = tensors_by_range(a.repo, rev, [f"{a.unit}.{s}" for s in DF11], a.cache)
    src_names = [f"{a.unit}.{x}.weight" for x in attrs] if attrs else [f"{a.unit}.weight"]
    src = tensors_by_range(a.source, srev, src_names, a.cache)
    want = b"".join(src[n][2] for n in src_names)                   # BF16 bytes, concatenated

    arr = {s: t[f"{a.unit}.{s}"][2] for s in DF11}
    n_bytes = len(arr["encoded_exponent"])
    n_elem = len(arr["sign_mantissa"])
    assert n_elem * 2 == len(want), (n_elem, len(want))
    gaps = arr["gaps"]
    if a.gaps == "00":
        gaps += b"\x00" * 8
    elif a.gaps == "ff":
        gaps += b"\xff" * 8

    def dev(buf):                                                   # its own exact-size allocation
        p = rt.malloc(max(len(buf), 1))
        rt.memcpy(p, np.frombuffer(buf, np.uint8).ctypes.data, len(buf), rt.memcpyHostToDevice)
        return p

    ptr = {"luts": dev(arr["luts"]), "enc": dev(arr["encoded_exponent"]), "sm": dev(arr["sign_mantissa"]),
           "op": dev(arr["output_positions"]), "gaps": dev(gaps)}
    out = rt.malloc(n_elem * 2)
    ptx = os.path.join(os.path.dirname(dfloat11.__file__), "decode.ptx")
    kernel = cp.RawModule(path=ptx).get_function("decode")
    op = np.frombuffer(arr["output_positions"], np.uint32)
    shared = tpb * 4 + 4 + int((op[1:].astype(np.int64) - op[:-1]).max()) * 2           # as dfloat11 0.5.0 computes it
    n_luts = len(arr["luts"]) // 256
    grid = (math.ceil(n_bytes / (tpb * bpt)),)
    kernel(grid, (tpb,), (np.uint64(ptr["luts"]), np.uint64(ptr["enc"]), np.uint64(ptr["sm"]),
                          np.uint64(ptr["op"]), np.uint64(ptr["gaps"]), np.uint64(out),
                          np.uint32(n_luts), np.uint32(n_bytes), np.uint32(n_elem)), shared_mem=shared)
    rt.deviceSynchronize()
    got = np.empty(n_elem * 2, np.uint8)
    rt.memcpy(got.ctypes.data, out, n_elem * 2, rt.memcpyDeviceToHost)
    got = got.tobytes()
    last_read = ((grid[0] * tpb - 1) * 5) // 8 + 1
    r = {"repo": f"{a.repo}@{rev}", "source": f"{a.source}@{srev}", "unit": a.unit, "gaps_mode": a.gaps,
         "gaps_bytes_in_file": len(arr["gaps"]), "gaps_bytes_allocated": len(gaps),
         "last_byte_index_read": last_read, "bytes_read_past_file_gaps": last_read - (len(arr["gaps"]) - 1),
         "weights": n_elem, "equal_to_source": got == want,
         "output_sha256": hashlib.sha256(got).hexdigest(), "gpu": rt.getDeviceProperties(0)["name"].decode()}
    # The comparison can fail: one flipped bit is seen.
    flipped = bytearray(got); flipped[len(flipped) // 2] ^= 1
    r["check_one_bit_detected"] = bytes(flipped) != want
    print(json.dumps(r, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    sys.exit(0 if r["equal_to_source"] and r["check_one_bit_detected"] else 1)


if __name__ == "__main__":
    main()
