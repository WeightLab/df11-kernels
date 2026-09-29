"""How far past the end of `gaps` the official DFloat11 kernel reads, for every compressed
unit of the given releases, from their file headers only (HTTP range requests; no
weights). Arithmetic, no GPU:

- decode.cu (dfloat11 0.5.0) runs blocks = ceil(n_bytes / (threads_per_block *
  bytes_per_thread)) blocks of threads_per_block threads, n_bytes = encoded_exponent's
  length (the launch in dfloat11.py's hook), and every thread t reads, unconditionally,
  gaps[t * 5 / 8 + 1] and gaps[t * 5 / 8] (decode.cu lines 85-86).
- So the highest byte read is ((T - 1) * 5) // 8 + 1 for T = blocks * threads_per_block,
  against len(gaps) bytes in the file.

Prints, per release, the units and how many bytes past the end each one's last read
lands; writes every unit to --out (JSON). The comparison is checked on a made-up unit
whose gaps are one byte longer, which must show no over-read.

    python dfloat11_fix/gaps_bound.py --out results/dfloat11_fix/gaps_bound.json REPO ...
"""
import argparse, json, math, struct, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor


def get(url, rng=None):
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng}"} if rng else {})
    return urllib.request.urlopen(req, timeout=60).read()


def header(repo, sha, fn):
    url = f"https://huggingface.co/{repo}/resolve/{sha}/{fn}"
    n = struct.unpack("<Q", get(url, "0-7"))[0]
    h = json.loads(get(url, f"8-{7 + n}"))
    h.pop("__metadata__", None)
    return {k: v["shape"] for k, v in h.items()}


def overread(n_bytes, n_gaps, tpb, bpt):
    """Bytes past the end of gaps that the last thread reads (<= 0: inside)."""
    blocks = math.ceil(n_bytes / (tpb * bpt))
    last = ((blocks * tpb - 1) * 5) // 8 + 1
    return last - (n_gaps - 1)


def release(repo):
    info = json.loads(get(f"https://huggingface.co/api/models/{repo}"))
    sha = info["sha"]
    cfg = json.loads(get(f"https://huggingface.co/{repo}/resolve/{sha}/config.json"))["dfloat11_config"]
    tpb, bpt = cfg["threads_per_block"][0], cfg["bytes_per_thread"]
    files = [s["rfilename"] for s in info["siblings"] if s["rfilename"].endswith(".safetensors")]
    shapes = {}
    with ThreadPoolExecutor(8) as ex:
        for h in ex.map(lambda f: header(repo, sha, f), files):
            shapes.update(h)
    units = sorted(k[: -len(".encoded_exponent")] for k in shapes if k.endswith(".encoded_exponent"))
    rows = {}
    for u in units:
        n_bytes, n_gaps = shapes[u + ".encoded_exponent"][0], shapes[u + ".gaps"][0]
        rows[u] = {"n_bytes": n_bytes, "gaps": n_gaps, "overread": overread(n_bytes, n_gaps, tpb, bpt)}
    return {"sha": sha, "threads_per_block": tpb, "bytes_per_thread": bpt, "units": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("repos", nargs="+")
    a = ap.parse_args()
    # The check can fail: gaps one byte longer than the encoder writes must read inside.
    n_bytes = 4096 * 3 + 5
    t = math.ceil(n_bytes / 4096) * 512
    assert overread(n_bytes, t * 5 // 8, 512, 8) == 1, "the encoder's length must over-read by one"
    assert overread(n_bytes, t * 5 // 8 + 1, 512, 8) <= 0, "one byte more must be inside"
    out, total = {}, {}
    for repo in a.repos:
        r = release(repo)
        out[repo] = r
        dist = {}
        for v in r["units"].values():
            dist[v["overread"]] = dist.get(v["overread"], 0) + 1
            total[v["overread"]] = total.get(v["overread"], 0) + 1
        print(f"{repo}@{r['sha'][:10]}: {len(r['units'])} units; bytes read past the end: {dist}", flush=True)
    print(f"all: {sum(total.values())} units in {len(out)} releases; bytes read past the end: {total}")
    with open(a.out, "w") as f:
        json.dump({"releases": out, "total": {str(k): v for k, v in total.items()}}, f, indent=1)
    sys.exit(0)


if __name__ == "__main__":
    main()
