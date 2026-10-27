"""ComfyUI, Lumina-Image-2.0 (or Anima, --model anima) text to image with one workflow and one seed, through several
loaders on the same server: the BF16 model through WeightLabBF16Loader (the reference: same compute dtype path as the DF11 loader), the
DF11 file through WeightLabDFloat11Loader with the clone's official kernel and with v2, and the idx8 file (clone
branch idx8). Each is run twice; the reference once more with another seed, which must differ, so the comparison can
fail. Images compared pixel for pixel with the reference. Start the server with --cache-none, or repeats are served
from its cache (each run's record says whether the sampler executed). A CUDA error ends the run: after one, the
server's worker thread is dead (run 2, 2026-10-26: every later prompt waited out the deadline). --cases runs a subset;
the comparison then covers the cases run. --extended adds df11_extended: the DF11 file through mingyi456's own
DFloat11ModelLoaderAdvanced, with whatever `dfloat11` package the server imports (the clone, or the official one) and
without the test node's decoder choice or device guard (added 2026-10-27, run 4). --seeds S1 .. Sk (added
2026-10-27, run 10b, for a server with its cache on, as ComfyUI is normally run): DF11 v2 with seeds S1 .. Sk-1, then
the reference with every seed, then DF11 v2 with Sk (loaded again after the reference); each DF11 image is compared
with the reference of its seed, and the references of different seeds must differ.

Adapted from df11pack's gpu_session/comfyui_load_test.py (2026-09-29): 512 x 512 and 8 steps instead of 768 and 20,
for a 4 GiB GPU; the loaders differ as above.

    python comfyui_test.py --bf16 NAME --df11 NAME --idx8 NAME --clip NAME --vae NAME --out results.json
"""
import argparse, hashlib, io, json, sys, time, urllib.parse, urllib.request

DEADLINE_S = 3600          # one prompt; a hung server fails the run instead of waiting forever

WORKFLOW = {
    "loader": {"class_type": None, "inputs": {}},
    "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": None, "type": "lumina2"}},
    "vae": {"class_type": "VAELoader", "inputs": {"vae_name": None}},
    "shift": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["loader", 0], "shift": 6.0}},
    "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text":
            "You are an assistant designed to generate superior images with the superior degree of "
            "image-text alignment based on textual prompts or user prompts. <Prompt Start> "
            "a red fox sitting in fresh snow at dawn, detailed fur, soft light"}},
    "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text":
            "You are an assistant designed to generate superior images with the superior degree of "
            "image-text alignment based on textual prompts or user prompts. <Prompt Start> blurry"}},
    "latent": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
    "sample": {"class_type": "KSampler", "inputs": {
        "model": ["shift", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": 20260929, "steps": 8, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple",
        "denoise": 1.0}},
    "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
    "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": None}},
}


# Anima (circlestone-labs/Anima, added 2026-10-26): its card's settings for the Turbo version (CFG 1, 8-12 steps),
# the CLIPLoader type and AuraFlow shift of mingyi456's Anima DF11 workflow (anima-preview-DF11-workflow.json), the
# card's recommended prompt prefix; euler as for Lumina, 512 x 512.
ANIMA = {
    "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": None, "type": "stable_diffusion"}},
    "shift": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["loader", 0], "shift": 3.0}},
    "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text":
            "masterpiece, best quality, score_7, safe, a red fox sitting in fresh snow at dawn, detailed fur, "
            "soft light"}},
    "neg": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["clip", 0], "text":
            "worst quality, low quality, blurry"}},
    "latent": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
    "sample": {"class_type": "KSampler", "inputs": {
        "model": ["shift", 0], "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": 20260929, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
        "denoise": 1.0}},
}
MODELS = {"lumina": {}, "anima": ANIMA}     # nodes that differ from WORKFLOW (Lumina's)


def call(url, path, data=None):
    req = urllib.request.Request(url + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def run(url, loader, clip, vae, prefix, seed=None, model="lumina"):
    wf = json.loads(json.dumps({**WORKFLOW, **MODELS[model]}))
    wf["loader"] = loader
    wf["clip"]["inputs"]["clip_name"] = clip
    wf["vae"]["inputs"]["vae_name"] = vae
    wf["save"]["inputs"]["filename_prefix"] = prefix
    if seed is not None:
        wf["sample"]["inputs"]["seed"] = seed
    t0 = time.time()
    pid = call(url, "/prompt", {"prompt": wf})["prompt_id"]
    while True:
        h = call(url, f"/history/{pid}")
        if pid in h:
            break
        if time.time() - t0 > DEADLINE_S:
            return {"ok": False, "status": f"no result after {DEADLINE_S} s", "seconds": round(time.time() - t0, 1)}
        time.sleep(2)
    entry = h[pid]
    status = entry.get("status", {})
    if status.get("status_str") != "success":
        return {"ok": False, "status": status, "seconds": round(time.time() - t0, 1)}
    # ComfyUI reports which nodes it served from its cache; the sampler must have run.
    cached = [n for kind, data in status.get("messages", []) if kind == "execution_cached"
              for n in data.get("nodes", [])]
    img = entry["outputs"]["save"]["images"][0]
    q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
    png = urllib.request.urlopen(f"{url}/view?{q}", timeout=60).read()
    from PIL import Image
    import numpy as np
    px = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return {"ok": True, "sampler_executed": "sample" not in cached, "cached_nodes": cached,
            "file": img["filename"], "seconds": round(time.time() - t0, 1),
            "pixels_sha256": hashlib.sha256(px.tobytes()).hexdigest(), "shape": list(px.shape),
            "mean": float(px.mean()), "_px": px}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--model", choices=sorted(MODELS), default="lumina", help="the workflow's model-specific nodes")
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--idx8")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--cpu-offload", action="store_true")
    ap.add_argument("--no-pin-memory", action="store_true", help="with --cpu-offload: the node's pin_memory off (WSL2)")
    ap.add_argument("--offload-blocks", type=int, default=0,
                    help="with --cpu-offload: the node's cpu_offload_blocks (0: every unit offloaded; -1: auto, test node only)")
    ap.add_argument("--extended", action="store_true", help="add df11_extended (mingyi456's node, unwrapped)")
    ap.add_argument("--cases", nargs="*", help="run only these cases (names as in the results), in plan order")
    ap.add_argument("--seeds", nargs="+", type=int, help="the cached-server plan above (replaces the cases)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = {"class_type": "WeightLabBF16Loader", "inputs": {"unet_name": a.bf16}}

    def df11(name, decoder):
        return {"class_type": "WeightLabDFloat11Loader",
                "inputs": {"dfloat11_model_name": name, "decoder": decoder, "cpu_offload": a.cpu_offload,
                           "pin_memory": not a.no_pin_memory, "cpu_offload_blocks": a.offload_blocks}}
    plan = [("ref", ref, None), ("df11_official", df11(a.df11, "official"), None), ("df11_v2", df11(a.df11, "v2"), None)]
    if a.idx8:
        plan.append(("idx8", df11(a.idx8, "v2"), None))
    if a.extended:
        plan.append(("df11_extended", {"class_type": "DFloat11ModelLoaderAdvanced", "inputs": {
            "dfloat11_model_name": a.df11, "cpu_offload": a.cpu_offload, "cpu_offload_blocks": a.offload_blocks,
            "pin_memory": not a.no_pin_memory, "dynamic_vram_compatibility": "custom_ops"}}, None))
    plan += [(k + "_again", ld, s) for k, ld, s in plan] + [("ref_other_seed", ref, 20260930)]
    if a.seeds:
        if len(a.seeds) < 2 or len(set(a.seeds)) < len(a.seeds):
            sys.exit("--seeds needs at least two different seeds")
        last = a.seeds[-1]
        plan = ([(f"df11_v2_s{x}", df11(a.df11, "v2"), x) for x in a.seeds[:-1]]
                + [(f"ref_s{x}", ref, x) for x in a.seeds] + [(f"df11_v2_s{last}", df11(a.df11, "v2"), last)])
        a.cases = None
    if a.cases:
        unknown = set(a.cases) - {k for k, _, _ in plan}
        if unknown:
            sys.exit(f"unknown cases: {sorted(unknown)}")
        plan = [p for p in plan if p[0] in a.cases]
    runs, stopped = {}, None
    for k, loader, seed in plan:
        runs[k] = run(a.url, loader, a.clip, a.vae, k, seed, a.model)
        print(k, json.dumps({x: y for x, y in runs[k].items() if x != "_px"}), flush=True)
        if "CUDA error" in json.dumps(runs[k].get("status", "")):
            stopped = f"after {k}: CUDA error, the server's worker is dead"
            print("STOP", stopped, flush=True)
            break
    res = {"model": a.model, "runs": {k: {x: y for x, y in v.items() if x != "_px"} for k, v in runs.items()},
           "not_run": [k for k, _, _ in plan if k not in runs], "stopped": stopped}
    ok = all(v["ok"] for v in runs.values()) and stopped is None
    if a.seeds:
        if ok:
            h = {k: v["pixels_sha256"] for k, v in runs.items()}
            res["identical_to_ref"] = {f"df11_v2_s{x}": h[f"df11_v2_s{x}"] == h[f"ref_s{x}"] for x in a.seeds}
            res["references_differ"] = len({h[f"ref_s{x}"] for x in a.seeds}) == len(a.seeds)
            res["all_executed"] = all(v["sampler_executed"] for v in runs.values())
            ok = all(res["identical_to_ref"].values()) and res["references_differ"] and res["all_executed"]
    elif "ref" not in runs:
        res["compare"], ok = "no reference among the cases run: nothing compared", False
    if ok and not a.seeds:
        px = {k: v["_px"].astype(int) for k, v in runs.items()}

        def cmp(x, y):
            return {"pixels_differing": int((px[x] != px[y]).any(-1).sum()),
                    "max_abs_diff": int(abs(px[x] - px[y]).max()),
                    "same_sha256": runs[x]["pixels_sha256"] == runs[y]["pixels_sha256"]}
        res["compare"] = {f"ref vs {k}": cmp("ref", k) for k in runs if k != "ref"}
        res["other_seed_differs"] = (None if "ref_other_seed" not in runs     # not run: the check cannot fail
                                     else not res["compare"]["ref vs ref_other_seed"]["same_sha256"])
        res["all_executed"] = all(v["sampler_executed"] for v in runs.values())
        same = [k for k in runs if k not in ("ref", "ref_other_seed")]
        res["identical_to_ref"] = {k: res["compare"][f"ref vs {k}"]["same_sha256"] for k in same}
        ok = res["other_seed_differs"] is True and res["all_executed"] and all(res["identical_to_ref"].values())
    res["pass"] = bool(ok)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
