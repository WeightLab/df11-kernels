"""Why dfloat11 0.5.0 fails with transformers 5: its own load + generate path on the CPU.
Only the CUDA kernel is replaced: a stand-in writes each unit's source weights (ground
truth) where the kernel would write the decoded ones. Compares logits and greedy tokens
with the plain BF16 model. Output of 2026-09-27: results/transformers5/.

    python transformers5_check.py SOURCE_DIR DF11_DIR [--shim] [--mutant] [--load-only] [--experts]

--shim: take no_init_weights from its transformers 5 location. --mutant: flip one bit per
unit (the comparison must then fail). --experts: compare layer 0's fused expert tensor
(transformers 5 MoE) with the source."""
import ctypes, json, re, sys, traceback, types
import numpy as np
import torch

SRC, DF11 = sys.argv[1], sys.argv[2]

class Dev:
    def __init__(self, i): pass
    def __enter__(self): pass
    def __exit__(self, *a): pass

cur = {}
def fake_decode(grid, block, shared_mem, args):
    # the unit is identified by its encoded bitstream's address (args[1]), so units decoded
    # outside a per-module hook (fused MoE experts) are covered too
    ref = cur["expected"][cur["by_ptr"][args[1]]]
    assert args[8] == ref.size, (args[8], ref.size)
    if "--mutant" in sys.argv:   # one weight off by one bit
        ref = ref.copy(); ref[123] ^= 1
    ctypes.memmove(args[5], ref.ctypes.data, ref.nbytes)
    cur["calls"] += 1

cp = types.ModuleType("cupy")
cp.cuda = types.SimpleNamespace(Device=Dev)
cp.RawModule = lambda path: types.SimpleNamespace(get_function=lambda name: fake_decode)
sys.modules["cupy"] = cp

import transformers
if "--shim" in sys.argv:   # transformers 5 moved it to transformers.initialization
    import transformers.initialization, transformers.modeling_utils
    transformers.modeling_utils.no_init_weights = transformers.initialization.no_init_weights
    print("shim: no_init_weights from transformers.initialization")
print("transformers", transformers.__version__, "torch", torch.__version__)
try:
    import dfloat11.dfloat11 as D
    from dfloat11 import DFloat11Model
except Exception:
    traceback.print_exc(); print("RESULT: import fails"); sys.exit(1)

orig = D.get_hook
def get_hook(tpb, bpt):
    hook = orig(tpb, bpt)
    def h(module, inputs):
        cur["module"] = module
        return hook(module, inputs)
    return h
D.get_hook = get_hook

import glob
from safetensors import safe_open
src = {}
for fn in glob.glob(f"{SRC}/*.safetensors"):
    with safe_open(fn, "pt") as f:
        for k in f.keys():
            src[k] = f.get_tensor(k).view(torch.int16).numpy().reshape(-1)
pattern = json.load(open(f"{DF11}/config.json"))["dfloat11_config"]["pattern_dict"]
encoded = {}   # DF11 unit name in the files -> its encoded_exponent
for fn in glob.glob(f"{DF11}/*.safetensors"):
    with safe_open(fn, "pt") as f:
        for k in f.keys():
            if k.endswith(".encoded_exponent"):
                encoded[k.rpartition(".")[0]] = f.get_tensor(k)

stage = "load"
try:
    if "--offload" in sys.argv:   # dfloat11's CPU offloading (pin_memory needs CUDA)
        model = DFloat11Model.from_pretrained(DF11, device="cpu", cpu_offload=True, pin_memory=False)
    else:
        model = DFloat11Model.from_pretrained(DF11, device="cpu")
    # Each unit's module is found by its content (the encoded_exponent buffer it holds),
    # not by name, so the check does not depend on the renaming under test.
    names, expected = {}, {}
    for name, m in model.named_modules():
        buf = getattr(m, "encoded_exponent", None)
        if buf is None:
            buf = getattr(m, "offloaded_tensors", {}).get("encoded_exponent")
        if buf is None:
            continue
        unit = next((u for u, e in encoded.items() if e.shape == buf.shape and torch.equal(e, buf)), None)
        attrs = next((a for pat, a in pattern.items() if re.fullmatch(pat, unit)), None) if unit else None
        if unit is None or attrs is None or not all(f"{unit}.{a}.weight" in src for a in attrs) and attrs:
            continue
        names[id(m)] = unit
        cur.setdefault("by_ptr", {})[buf.data_ptr()] = unit
        expected[unit] = np.concatenate([src[f"{unit}.{a}.weight"] for a in attrs]) if attrs else src[f"{unit}.weight"]
    print("units in files", len(encoded), "units found in the model", len(names))
    cur.update(names=names, expected=expected, calls=0)
    if "--experts" in sys.argv:   # v5 fuses experts: compare layer 0's fused tensor with the source
        ex = model.model.layers[0].mlp.experts
        print("experts module:", type(ex).__name__, [n for n, _ in ex.named_parameters()][:3])
        if hasattr(ex, "gate_up_proj"):
            got = ex.gate_up_proj[0, : ex.gate_up_proj.shape[1] // 2].contiguous().view(torch.int16).numpy().reshape(-1)
            want = src["model.layers.0.mlp.experts.0.gate_proj.weight"]
            print("expert 0 gate weights equal to source:", np.array_equal(got, want),
                  "fraction of equal values:", float((got == want).mean()))
    if "--load-only" in sys.argv:
        print("RESULT: loads"); sys.exit(0)
    stage = "forward"
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(SRC, torch_dtype=torch.bfloat16).eval()
    vocab = getattr(ref.config, "vocab_size", None) or ref.config.text_config.vocab_size
    ids = torch.randint(0, min(vocab, 250000), (1, 16), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a, b = model(ids).logits, ref(ids).logits
        print("logits identical:", torch.equal(a, b), "kernel calls:", cur["calls"])
        stage = "generate"
        ga = model.generate(ids, max_new_tokens=8, do_sample=False)
        gb = ref.generate(ids, max_new_tokens=8, do_sample=False)
    print("tokens identical:", torch.equal(ga, gb))
    print("RESULT: works" if torch.equal(a, b) and torch.equal(ga, gb) else "RESULT: runs, output differs")
except Exception:
    traceback.print_exc(); print(f"RESULT: fails at {stage}")
