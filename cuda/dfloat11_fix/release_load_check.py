"""Runs dfloat11's own `load_and_replace_tensors` on every official DF11 release, without
downloading weights: the model is built on the meta device, and the checkpoint files are
replaced by stand-in tensors with the names and shapes read from the real files'
headers (HEADERS_JSON, from fetch_headers.py). Then checks the result:

- load errors (the fixed loader raises; the original prints and goes on),
- DF11 units that received their buffers and decode hook, against the units in the files,
- model parameters that are neither loaded from the files nor replaced by a DF11 unit
  (these would keep uninitialized memory).

Which dfloat11 is tested is whichever `import dfloat11` finds (PYTHONPATH).

    python -P release_load_check.py HEADERS_JSON CONFIG_DIR [REPO ...]
"""
import contextlib, io, json, os, sys, tempfile, types, warnings
warnings.filterwarnings("ignore")

sys.modules.setdefault("cupy", types.SimpleNamespace(
    RawModule=lambda path: types.SimpleNamespace(get_function=lambda name: None),
    cuda=types.SimpleNamespace(Device=lambda i: contextlib.nullcontext())))
import torch, transformers
import transformers.utils.logging as tl
tl.set_verbosity_error()
import dfloat11.dfloat11 as D

DF11 = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps", "split_positions")
headers = json.load(open(sys.argv[1]))
cfg_dir = sys.argv[2]
repos = sys.argv[3:] or sorted(headers)
fixed = hasattr(D, "_checkpoint_key_renamer")
print(f"transformers {transformers.__version__}, dfloat11 {'fixed' if fixed else 'original 0.5.0'}")


def fake(name, shape):
    suffix = name.rpartition(".")[2]
    if suffix == "output_positions":
        return torch.zeros(shape, dtype=torch.uint8)
    if suffix == "split_positions":
        return torch.zeros(shape, dtype=torch.int64)
    return torch.empty(shape, dtype=torch.uint8 if suffix in DF11 else torch.bfloat16, device="meta")


for repo in repos:
    name = repo.split("/")[1]
    c = json.load(open(f"{cfg_dir}/{name}.json"))
    df11_config = c.pop("dfloat11_config")
    files = headers[repo]
    with tempfile.TemporaryDirectory() as tmp:
        json.dump(c, open(f"{tmp}/config.json", "w"))
        cfg = transformers.AutoConfig.from_pretrained(tmp)
        with torch.device("meta"):
            model = (transformers.Qwen2_5_VLForConditionalGeneration(cfg) if cfg.model_type == "qwen2_5_vl"
                     else transformers.AutoModelForCausalLM.from_config(cfg))
        for fn in files:
            open(f"{tmp}/{fn}", "w").close()
        D.load_file = lambda path: {k: fake(k, s) for k, s in files[os.path.basename(path)].items()}
        err = io.StringIO()
        error = None
        try:
            D.stderr = err   # dfloat11 prints to the sys.stderr it imported
            with contextlib.redirect_stderr(err):
                D.load_and_replace_tensors(model, tmp, df11_config)
        except Exception as e:
            error = f"{type(e).__name__}: {str(e).splitlines()[0]}"
    printed = sum("Cannot find module path" in l or "Shape mismatch" in l for l in err.getvalue().splitlines())
    units_in_files = {k.rpartition(".")[0] for f in files.values() for k in f if k.endswith(".encoded_exponent")}
    units_hooked = sum(1 for _, m in model.named_modules() if hasattr(m, "luts") and m._forward_pre_hooks)
    plain_in_files = {k for f in files.values() for k in f if k.rpartition(".")[2] not in DF11}
    if fixed:
        rename = D._checkpoint_key_renamer(model)
        plain_in_files = {rename(k)[0] for k in plain_in_files}
    not_loaded = [n for n, _ in model.named_parameters() if n not in plain_in_files]
    status = "OK" if (error is None and printed == 0 and units_hooked == len(units_in_files) and not not_loaded) else "BROKEN"
    print(f"{name:38s} units {units_hooked:3d}/{len(units_in_files):3d}  params not loaded {len(not_loaded):4d}  "
          f"printed problems {printed:4d}  error: {error or '-'}  {status}")
    if not_loaded and status == "BROKEN":
        print(f"{'':38s} e.g. {not_loaded[:3]}")
