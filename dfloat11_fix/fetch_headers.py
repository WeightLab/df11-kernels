"""Tensor names and shapes of every .safetensors file in the given Hugging Face repos,
read from the file headers only (HTTP range requests; no weights downloaded)."""
import json, struct, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

def get(url, rng=None):
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng}"} if rng else {})
    return urllib.request.urlopen(req, timeout=60).read()

def header(repo, fn):
    url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
    n = struct.unpack("<Q", get(url, "0-7"))[0]
    h = json.loads(get(url, f"8-{7 + n}"))
    h.pop("__metadata__", None)
    return fn, {k: v["shape"] for k, v in h.items()}

out = {}
for repo in sys.argv[2:]:
    files = [s["rfilename"] for s in json.loads(get(f"https://huggingface.co/api/models/{repo}"))["siblings"]
             if s["rfilename"].endswith(".safetensors")]
    with ThreadPoolExecutor(8) as ex:
        out[repo] = dict(ex.map(lambda f: header(repo, f), files))
    print(repo, len(files), "files", sum(len(v) for v in out[repo].values()), "tensors", flush=True)
json.dump(out, open(sys.argv[1], "w"))
