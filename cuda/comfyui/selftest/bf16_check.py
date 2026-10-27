"""Check of the test node's BF16 loader weight placement (2026-10-27, CPU, no ComfyUI): stand-ins for ComfyUI's
model detection give a model built on the meta device; its weights must be loaded (assigned), and a weight the
checkpoint lacks must raise instead of staying on meta. Exits 1 on a failed check.

    python bf16_check.py ../weightlab_nodes   # needs torch
"""
import sys
import types

import torch

for n in ["comfy", "comfy.model_detection", "comfy.model_management", "comfy.model_patcher", "comfy.utils", "folder_paths"]:
    sys.modules[n] = types.ModuleType(n)
c = sys.modules["comfy"]
for n in ["model_detection", "model_management", "model_patcher", "utils"]:
    setattr(c, n, sys.modules["comfy." + n])
mm, md, mu, mp = c.model_management, c.model_detection, c.utils, c.model_patcher
sys.modules["folder_paths"].get_full_path_or_raise = lambda kind, name: name
sys.modules["folder_paths"].get_filename_list = lambda kind: []
mm.unet_offload_device = lambda: torch.device("cpu")
mm.get_torch_device = lambda: torch.device("cpu")
mm.is_device_cpu = lambda d: torch.device(d).type == "cpu"
md.unet_prefix_from_state_dict = lambda sd: "model."
mu.state_dict_prefix_replace = lambda sd, rep, filter_keys=False: {}
mp.ModelPatcher = lambda model, load_device, offload_device: model
CKPT = {}


class Model(torch.nn.Module):
    def __init__(self, extra):
        super().__init__()
        with torch.device("meta"):
            self.diffusion_model = torch.nn.Linear(2, 2, bias=extra)

    def load_model_weights(self, sd, prefix="", assign=False):
        self.diffusion_model.load_state_dict(sd, strict=False, assign=assign)


class Cfg:
    def __init__(self, extra):
        self.extra = extra

    def set_inference_dtype(self, a, b):
        pass

    def get_model(self, sd, prefix):
        return Model(self.extra)


mu.load_torch_file = lambda path: dict(CKPT)
sys.path.insert(0, sys.argv[1].rstrip("/").rsplit("/", 1)[0])
import weightlab_nodes as W  # noqa: E402

failed = []
CKPT.update(weight=torch.arange(4, dtype=torch.bfloat16).view(2, 2))
md.model_config_from_unet = lambda sd, prefix: Cfg(False)
try:
    m = W.WeightLabBF16Loader().load("x")[0]
    ok = not m.diffusion_model.weight.is_meta and torch.equal(m.diffusion_model.weight, CKPT["weight"])
except Exception as e:  # noqa: BLE001
    ok, m = False, e
print(("ok   " if ok else "FAIL ") + "model built on meta: weights loaded", "" if ok else m)
failed += [] if ok else ["meta"]
md.model_config_from_unet = lambda sd, prefix: Cfg(True)       # a bias the checkpoint does not hold
try:
    W.WeightLabBF16Loader().load("x")
    ok, msg = False, "no error"
except RuntimeError as e:
    ok, msg = "still on the meta device" in str(e), str(e)
print(("ok   " if ok else "FAIL ") + "weight missing from the checkpoint: RuntimeError", msg)
failed += [] if ok else ["missing"]
print("PASS" if not failed else "FAIL")
sys.exit(1 if failed else 0)
