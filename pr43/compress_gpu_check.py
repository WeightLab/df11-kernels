"""compress_model with its correctness check on a CUDA GPU (the real kernel decodes every
unit it wrote and compares with the original weights), on a tiny random Qwen3. Run with
the gaps branch on PYTHONPATH: its compress_model pads gaps before that decode.

    PYTHONPATH=<dfloat11 branch> python -P compress_gpu_check.py OUT_DIR
"""
import contextlib, io, json, sys

import torch
import transformers


def main(out):
    import dfloat11
    from dfloat11 import compress_model
    cfg = transformers.AutoConfig.for_model("qwen3", hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
                                            num_attention_heads=8, num_key_value_heads=4, head_dim=64, vocab_size=2048)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
    pattern = {r"model\.layers\.\d+": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                       "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        compress_model(model, pattern, out, save_single_file=False, check_correctness=True)
    text = buf.getvalue()
    r = {"dfloat11": dfloat11.__file__, "transformers": transformers.__version__,
         "correctness_checks_passed": text.count("Correctness check passed"), "units": 2}
    r["pass"] = r["correctness_checks_passed"] == r["units"]
    print(json.dumps(r))
    sys.exit(0 if r["pass"] else 1)


if __name__ == "__main__":
    main(sys.argv[1])
