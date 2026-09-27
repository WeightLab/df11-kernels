"""Do the official DF11 releases' unit names exist in the model transformers builds?
For each DF11 config.json in CONFIG_DIR: build the model on the meta device (no weights)
with AutoModelForCausalLM.from_config, as dfloat11 0.5.0 does, count the modules each
DF11 unit pattern matches and check that each listed tensor exists under them. Run it
first with transformers 4.51.3 (the version the files were written with), which saves
the unit counts to BASELINE_JSON; other versions must match the same counts.

    python transformers5_names.py CONFIG_DIR SCRATCH_DIR BASELINE_JSON
"""
import json, re, sys, glob, os, warnings
warnings.filterwarnings("ignore")
import torch, transformers
from transformers import AutoConfig, AutoModelForCausalLM
import transformers.utils.logging as tl; tl.set_verbosity_error()
print("transformers", transformers.__version__)
BASE = sys.argv[3]   # units matched with the version the files were written with
base = json.load(open(BASE)) if os.path.exists(BASE) and transformers.__version__ != "4.51.3" else {}
counts = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    name = os.path.basename(f)[:-5]
    c = json.load(open(f))
    if "dfloat11_config" not in c or not c.get("architectures"):
        continue
    pat = c.pop("dfloat11_config")["pattern_dict"]
    os.makedirs(sys.argv[2], exist_ok=True); json.dump(c, open(sys.argv[2] + "/config.json", "w"))
    try:
        cfg = AutoConfig.from_pretrained(sys.argv[2])
        with torch.device("meta"):
            m = (transformers.Qwen2_5_VLForConditionalGeneration(cfg) if cfg.model_type == "qwen2_5_vl" else AutoModelForCausalLM.from_config(cfg))
    except Exception as e:
        print(f"{name:40s} cannot build: {type(e).__name__}: {str(e)[:80]}"); continue
    mods = dict(m.named_modules())
    units = missing = 0
    for p, attrs in pat.items():
        hits = [n for n in mods if re.fullmatch(p, n)]
        units += len(hits)
        for n in hits:
            for a in attrs:
                if f"{n}.{a}" not in mods:
                    missing += 1
    n_layers = getattr(cfg, "num_hidden_layers", None) or getattr(getattr(cfg, "text_config", None), "num_hidden_layers", None)
    counts[name] = units
    ok = units > 0 and missing == 0 and units == base.get(name, units)
    print(f"{name:40s} {type(m).__name__:34s} units matched {units:4d} of {base.get(name, units):4d} (layers {n_layers}), tensors missing {missing}: {'OK' if ok else 'BROKEN'}")
if transformers.__version__ == "4.51.3":
    json.dump(counts, open(BASE, "w"))
