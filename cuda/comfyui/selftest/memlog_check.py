"""Check of the test node's memory log (2026-10-27, CPU, no ComfyUI): loads weightlab_nodes/__init__.py with
stand-ins for ComfyUI's modules, splits a three-unit stand-in model (two units whole, one offloaded) and wraps a
stand-in patcher twice. Exits 1 on a wrong line.

    python memlog_check.py ../weightlab_nodes   # needs torch
"""
import contextlib
import io
import sys
import types

import torch

for n in ["comfy", "comfy.model_detection", "comfy.model_management", "comfy.model_patcher", "comfy.utils", "folder_paths"]:
    sys.modules[n] = types.ModuleType(n)
mm = sys.modules["comfy.model_management"]
mm.module_size = lambda m: sum(t.nbytes for t in m.state_dict().values())
mm.get_free_memory = lambda d: 123
sys.modules["comfy"].model_management = mm
sys.path.insert(0, sys.argv[1].rstrip("/").rsplit("/", 1)[0])
import weightlab_nodes as W  # noqa: E402


def unit(offloaded):
    u = torch.nn.Module()
    u.norm = torch.nn.LayerNorm(4)                       # a child with parameters: 32 bytes
    for k, n in (("luts", 10), ("output_positions", 6), ("gaps", 2)):
        u.register_buffer(k, torch.zeros(n, dtype=torch.uint8))
    streams = {"encoded_exponent": torch.zeros(100, dtype=torch.uint8), "sign_mantissa": torch.zeros(50, dtype=torch.uint8)}
    if offloaded:
        u.offloaded_tensors = streams
    else:
        for k, t in streams.items():
            u.register_buffer(k, t)
    return u


m = torch.nn.Module()
m.a, m.b, m.c, m.emb = unit(False), unit(True), unit(False), torch.nn.Linear(2, 2, bias=False)   # emb: 16 bytes


class Patcher:
    def __init__(self):
        self.model = m
        m.model_loaded_weight_memory, m.model_lowvram = 5, True

    def model_size(self):
        return 466

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        return self.load(device_to, 7, full_load=False)

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        return "loaded"


out = io.StringIO()
with contextlib.redirect_stdout(out):
    W._size_split(m)
    W._memlog(Patcher)
    W._memlog(Patcher)
    r = Patcher().partially_load("cuda", 99)
lines = out.getvalue().splitlines()
expected = [
    # 2 x (150 + 18 + 32) + (18 + 32) + 16 = 466 = 300 + 150 + 16
    "[weightlab] mem size: model 466 = whole-unit streams 300 (2 of 3 units whole) + the rest of the unit modules 150"
    " + other weights 16",
    "[weightlab] mem partially_load: extra 99 used 5 model_size 466 lowvram True free 123",
    "[weightlab] mem load: lowvram_model_memory 7 full_load False",
    "[weightlab] mem after load: 0 of 3 units' tables on cuda, loaded 5",
]
ok = lines == expected and r == "loaded"
print("\n".join(lines))
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
