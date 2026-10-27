"""Check of the test node's auto split (cpu_offload_blocks -1; 2026-10-27, CPU, no ComfyUI): loads
weightlab_nodes/__init__.py with stand-ins for ComfyUI's modules and for the clone's TensorManager, on a stand-in
model of three units (streams of 150, 150 and 300 bytes; the largest unit has 100 weights, a 200-byte decode buffer)
and 50 other bytes. Exits 1 on a failed check.

    python auto_check.py ../weightlab_nodes   # needs torch
"""
import contextlib
import io
import sys
import types

import torch

for n in ["comfy", "comfy.model_detection", "comfy.model_management", "comfy.model_patcher", "comfy.utils", "folder_paths",
          "dfloat11", "dfloat11.dfloat11"]:
    sys.modules[n] = types.ModuleType(n)
mm = sys.modules["comfy.model_management"]
mm.module_size = lambda m: sum(t.nbytes for t in m.state_dict().values())
mm.get_free_memory = lambda d: 0
sys.modules["comfy"].model_management = mm
dfl = sys.modules["dfloat11.dfloat11"]
dfl.TensorManager = types.SimpleNamespace(_tensors={})
sys.modules["dfloat11"].dfloat11 = dfl
sys.path.insert(0, sys.argv[1].rstrip("/").rsplit("/", 1)[0])
import weightlab_nodes as W  # noqa: E402

failed = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        failed.append(name)


def unit(n_exp, n_sm):
    u = torch.nn.Module()
    for k, n in (("luts", 6), ("output_positions", 2), ("gaps", 2)):          # 10 bytes
        u.register_buffer(k, torch.zeros(n, dtype=torch.uint8))
    u.offloaded_tensors = {"encoded_exponent": torch.arange(n_exp, dtype=torch.int64).to(torch.uint8),
                           "sign_mantissa": torch.full((n_sm,), 7, dtype=torch.uint8)}
    return u


def model():
    m = torch.nn.Module()
    m.a, m.b, m.c = unit(100, 50), unit(100, 50), unit(200, 100)
    m.emb = torch.nn.Linear(4, 2, bias=False)                                  # 32 bytes; units' tables 30; others 18
    m.register_buffer("x", torch.zeros(18, dtype=torch.uint8))
    return m                                                                   # all offloaded: 80 bytes


class Patcher:
    def __init__(self, m, used=0):
        self.model, self.size, self.calls = m, 0, []
        m.model_loaded_weight_memory, m.model_lowvram = used, True

    def model_size(self):
        return self.size

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        self.calls.append(extra_memory)
        return "loaded"

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        return "loaded"


def split(budget, held=0):
    m = model()
    dfl.TensorManager._tensors = {torch.device("cpu"): torch.empty(held // 2, dtype=torch.bfloat16)} if held else {}
    p = Patcher(m)
    with contextlib.redirect_stdout(io.StringIO()):
        W._auto_split(p, "cpu", budget)
    return m, p, ["whole" if not getattr(u, "offloaded_tensors", None) else "off" for u in (m.a, m.b, m.c)]


check("size with every unit whole: 80 + 600, nothing moved", W._whole_size(model()) == 680)
m, p, s = split(10**9)
check("large budget: every unit whole, size 80 + 600", s == ["whole"] * 3 and p.size == 680)
check("whole unit: streams are buffers, no offloaded dict, contents kept",
      "encoded_exponent" in dict(m.c.named_buffers()) and not hasattr(m.c, "offloaded_tensors")
      and torch.equal(m.c.encoded_exponent, torch.arange(200).to(torch.uint8)))
_, p, s = split(80 + 150 + 150 + 200 + 1)              # room for a and b plus the 200-byte buffer, not for c
check("budget for two units plus the buffer: a, b whole", s == ["whole", "whole", "off"] and p.size == 380)
_, p, s = split(80 + 150 + 150 + 200)                  # size would equal budget - reserve: ComfyUI needs budget > size
check("at the boundary: b offloaded", s == ["whole", "off", "off"])
_, p, s = split(80 + 150 + 150 + 1, held=200)          # buffer already held: no reserve
check("decode buffer held: no reserve", s == ["whole", "whole", "off"])
_, p, s = split(80 + 150 + 150 + 1, held=100)          # buffer held but too small: 100 bytes missing
check("decode buffer too small: the missing part reserved", s == ["whole", "off", "off"])
m = model()
dfl.TensorManager._tensors = {}
with contextlib.redirect_stdout(io.StringIO()):
    W._auto_split(Patcher(m), "cpu", 10**9)
    W._auto_split(Patcher(m), "cpu", 80 + 150 + 200 + 1)
check("whole then budget shrinks: b, c offloaded again, contents kept",
      [bool(getattr(u, "offloaded_tensors", None)) for u in (m.a, m.b, m.c)] == [False, True, True]
      and "sign_mantissa" not in dict(m.c.named_buffers())
      and torch.equal(m.c.offloaded_tensors["sign_mantissa"], torch.full((100,), 7, dtype=torch.uint8)))

W._memlog(Patcher)
for flag, used, expect in ((True, 0, True), (True, 5, False), (False, 0, False)):
    m = model()
    m._weightlab_auto = flag
    p = Patcher(m, used)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        p.partially_load("cpu", 10**9)
    check(f"wrapper: auto {flag}, used {used}: split {'run' if expect else 'not run'}",
          ("[weightlab] auto:" in out.getvalue()) == expect and p.calls == [10**9])

print("PASS" if not failed else f"FAIL ({len(failed)})")
sys.exit(1 if failed else 0)
