"""_fused_expert_plan must reject an experts converter with an operation other than
stacking or concatenation (for example a transpose), whose 2D source shapes could be
guessed wrongly. Uses a stand-in converter; needs transformers 5.

    python -P plan_check.py
"""
import contextlib, sys, types
sys.modules["cupy"] = types.SimpleNamespace(RawModule=lambda path: types.SimpleNamespace(get_function=lambda n: None),
                                            cuda=types.SimpleNamespace(Device=lambda i: contextlib.nullcontext()))
from transformers.core_model_loading import Concatenate, MergeModulelist, Transpose
import dfloat11.dfloat11 as D


class Converter:
    def __init__(self, operations):
        self.operations = operations

    def rename_source_key(self, key):
        return "model.layers.0.mlp.experts.gate_up_proj", "mlp.experts.*.gate_proj.weight"


def plan(operations):
    rename = lambda key: (key, True)
    rename.rename_only, rename.converters = (lambda key: key), [Converter(operations)]
    return D._fused_expert_plan(rename, "model.layers.0.mlp.experts.3", ["gate_proj"])


ok = plan([MergeModulelist(dim=0), Concatenate(dim=1)])
bad = plan([MergeModulelist(dim=0), Transpose(1, 2)])
print("supported ops planned:", ok is not None and ok[1] == 3, "| transpose rejected:", bad is None)
print("RESULT: works" if ok is not None and ok[1] == 3 and bad is None else "RESULT: wrong")
