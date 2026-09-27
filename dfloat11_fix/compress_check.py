"""dfloat11's compressor under the installed transformers (CPU, check_correctness=False).

    python -P compress_check.py SOURCE_DIR OUT_DIR PATTERN_DICT_JSON
"""
import json, shutil, sys, types, contextlib, warnings
warnings.filterwarnings("ignore")
sys.modules["cupy"] = types.SimpleNamespace(RawModule=lambda path: types.SimpleNamespace(get_function=lambda n: None),
                                            cuda=types.SimpleNamespace(Device=lambda i: contextlib.nullcontext()))
import torch, transformers
from dfloat11.dfloat11 import compress_model
src, out, pattern = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
m = transformers.AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16)
shutil.rmtree(out, ignore_errors=True)
try:
    compress_model(m, pattern, out, save_single_file=False, check_correctness=False)
    print("RESULT: compressed")
except ValueError as e:
    print("RESULT: refused:", e)
