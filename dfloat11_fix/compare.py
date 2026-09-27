"""Compares gpu_check.py outputs with the baseline (original dfloat11 0.5.0 on
transformers 4.51.3, the version the releases were written with).

    python compare.py BASELINE.json OTHER.json [...]
"""
import json, sys

base = json.load(open(sys.argv[1]))
for f in sys.argv[2:]:
    r = json.load(open(f))
    tag = f"{r['repo'].split('/')[1]}: dfloat11 {r['dfloat11']}, transformers {r['transformers']}"
    if "load_error" in r:
        print(f"{tag}: load error: {r['load_error'][:160]}")
        continue
    same_units = r["units"].keys() == base["units"].keys() and all(
        r["units"][k]["decoded"] == base["units"][k]["decoded"] for k in base["units"])
    print(f"{tag}: units {r['n_units']}/{base['n_units']} decoded identical: {same_units}; "
          f"other params {r['n_params']}/{base['n_params']} identical: {r['params'] == base['params']}; "
          f"tokens identical: {r['tokens'] == base['tokens']}")
