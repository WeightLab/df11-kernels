"""One-line mutants of the DFloat11 fix (dfloat11/dfloat11.py in DFLOAT11_DIR): each must
make at least one CPU case give other than its expected output (end-to-end cases of
transformers5_check.py, the compressor, the expert planner). The unchanged file must give
the expected output in every case.

    python run_mutants.py DFLOAT11_DIR SCRATCH_DIR
SCRATCH_DIR holds the tiny test models and the transformers 4.x installs (see
results/transformers5/README.md).
"""
import subprocess, sys
from pathlib import Path

FIX, SP = Path(sys.argv[1]), Path(sys.argv[2])
HERE = Path(__file__).resolve().parent
CHECK = HERE.parent / "transformers5_check.py"
MOE_PATTERN = '{"model\\\\.layers\\\\.\\\\d+\\\\.mlp\\\\.experts\\\\.\\\\d+": ["gate_proj", "up_proj", "down_proj"]}'
DENSE_PATTERN = ('{"lm_head": [], "model.embed_tokens": [], "model\\\\.layers\\\\.\\\\d+": ["self_attn.q_proj", '
                 '"self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]}')
V4 = f"{SP}/tf5/t4lib"
CASES = {   # name: (extra PYTHONPATH, command after the python executable, text the output must contain)
    "gemma3 v4.57.6": (V4, [CHECK, "tf5/g3_src", "tf5/g3_df11"], "RESULT: works"),
    "gemma3 v5.17.0": ("", [CHECK, "tf5/g3_src", "tf5/g3_df11"], "RESULT: works"),
    "moe v5.17.0": ("", [CHECK, "tf5/smoe", "tf5/smoe_df11"], "RESULT: works"),
    "qwen3 v5.17.0": ("", [CHECK, "tiny_qwen3", "tf5/tiny_df11"], "RESULT: works"),
    "inner rename refused v5.17.0": ("", [CHECK, "tf5/smix", "tf5/smix_inner_df11"], "renaming inside a unit is not supported"),
    "compress moe refused v5.17.0": ("", [HERE / "compress_check.py", "tf5/smoe", "tf5/mut_moe_out", MOE_PATTERN], "RESULT: refused"),
    "compress dense v5.17.0": ("", [HERE / "compress_check.py", "tiny_qwen3", "tf5/mut_dense_out", DENSE_PATTERN], "RESULT: compressed"),
    "transpose op rejected v5.17.0": ("", [HERE / "plan_check.py"], "RESULT: works"),
}
MUTANTS = [
    ("4.x renamings ignored", "key_mapping = getattr(model, '_checkpoint_conversion_mapping', None) or {}", "key_mapping = {}"),
    ("5.x renamings ignored", "renamings = [t for t in transforms if not isinstance(t, WeightConverter)]", "renamings = []"),
    ("expert written to the next slot", "fused[param_name][index].copy_(", "fused[param_name][(index + 1) % fused[param_name].shape[0]].copy_("),
    ("gate and up swapped",
     "source_patterns=converter.source_patterns,\n                                         target_patterns=converter.target_patterns, full_layer_name=target_key)",
     "source_patterns=converter.source_patterns[::-1],\n                                         target_patterns=converter.target_patterns, full_layer_name=target_key)"),
    ("expert weights not copied", "fused[param_name][index].copy_(next(iter(tensors.values()))[0])", "pass"),
    ("experts hook not registered", "experts.register_forward_pre_hook(get_experts_hook(threads_per_block, bytes_per_thread), with_kwargs=True)", "pass"),
    ("expert index taken from the wrong part", "experts_path, index = path, int(rest[0])", "experts_path, index = path, 0"),
    ("source shapes not checked", "            if tuple(out.shape) == target_shape:\n", "            if True:\n"),
    ("inner rename not checked", "                    for attr in attr_names[1:]:\n", "                    for attr in []:\n"),
    ("compress_model accepts unmatched patterns", "    if unmatched:\n        raise ValueError(", "    if False:\n        raise ValueError("),
    ("any converter op accepted", "        if not all(isinstance(op, _supported_expert_ops()) for op in converter.operations):",
     "        if False:"),
]


def run(case):
    """True if the case's output contains its expected text."""
    extra, command, expected = CASES[case]
    env = {"PYTHONPATH": f"{FIX}:{extra}" if extra else str(FIX), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([f"{SP}/venv/bin/python", "-P", "-B", "-W", "ignore"] + [str(c) for c in command],
                       cwd=SP, env=env, capture_output=True, text=True)
    return expected in r.stdout + r.stderr


def main():
    path = FIX / "dfloat11" / "dfloat11.py"
    source = path.read_text()
    bad = 0
    for case in CASES:
        ok = run(case)
        print(f"unchanged, {case}: {'as expected' if ok else 'NOT AS EXPECTED'}", flush=True)
        bad += not ok
    for what, old, new in MUTANTS:
        assert source.count(old) == 1, what
        try:
            path.write_text(source.replace(old, new))
            results = {case: run(case) for case in CASES}
        finally:
            path.write_text(source)
        failed = [c for c, ok in results.items() if not ok]
        print(f"{'CAUGHT' if failed else 'MISSED'}  {what}: fails in {failed or 'no case'}", flush=True)
        bad += not failed
    print("all mutants caught" if not bad else f"{bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
