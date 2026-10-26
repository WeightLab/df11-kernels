import importlib.util, sys, types
import torch
for m in ("comfy", "comfy.model_detection", "comfy.model_management", "comfy.model_patcher", "comfy.utils", "folder_paths"):
    sys.modules[m] = types.ModuleType(m)
spec = importlib.util.spec_from_file_location("wl", sys.argv[1]); wl = importlib.util.module_from_spec(spec); spec.loader.exec_module(wl)
calls = []
dfl = types.SimpleNamespace(_decode_unit=lambda m, *a: calls.append(a) or "decoded")
wl._guard(dfl); wl._guard(dfl)                       # twice: wrapped once
u = types.SimpleNamespace(luts=torch.zeros(2), encoded_exponent=torch.zeros(2))
try:
    dfl._decode_unit(u, (512,), 8); print("cpu unit: NOT refused, calls", len(calls))
except RuntimeError as e:
    print("cpu unit: refused,", str(e)[:70], "calls", len(calls))
