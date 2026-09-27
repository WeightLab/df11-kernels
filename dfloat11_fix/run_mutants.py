"""One-line mutants of the DFloat11 fix (dfloat11/dfloat11.py in DFLOAT11_DIR): each must
make at least one end-to-end CPU case of transformers5_check.py fail (logits or tokens
differ, or loading fails). The unchanged file must pass every case.

    python run_mutants.py DFLOAT11_DIR SCRATCH_DIR
SCRATCH_DIR holds the tiny test models and the transformers 4.x installs (see
results/transformers5/README.md).
"""
import subprocess, sys
from pathlib import Path

FIX, SP = Path(sys.argv[1]), Path(sys.argv[2])
CHECK = Path(__file__).resolve().parent.parent / "transformers5_check.py"
V4 = f"{SP}/tf5/t4lib"
CASES = {   # name: (extra PYTHONPATH, source, DF11)
    "gemma3 v4.57.6": (V4, "tf5/g3_src", "tf5/g3_df11"),
    "gemma3 v5.17.0": ("", "tf5/g3_src", "tf5/g3_df11"),
    "moe v5.17.0": ("", "tf5/smoe", "tf5/smoe_df11"),
    "qwen3 v5.17.0": ("", "tiny_qwen3", "tf5/tiny_df11"),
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
]


def run(case):
    extra, src, df11 = CASES[case]
    env = {"PYTHONPATH": f"{FIX}:{extra}" if extra else str(FIX), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([f"{SP}/venv/bin/python", "-P", "-B", "-W", "ignore", str(CHECK), src, df11],
                       cwd=SP, env=env, capture_output=True, text=True)
    return next((l for l in r.stdout.splitlines() if l.startswith("RESULT")), "RESULT: no result")


def main():
    path = FIX / "dfloat11" / "dfloat11.py"
    source = path.read_text()
    bad = 0
    for case in CASES:
        res = run(case)
        print(f"unchanged, {case}: {res}", flush=True)
        bad += res != "RESULT: works"
    for what, old, new in MUTANTS:
        assert source.count(old) == 1, what
        try:
            path.write_text(source.replace(old, new))
            results = {case: run(case) for case in CASES}
        finally:
            path.write_text(source)
        failed = [c for c, r in results.items() if r != "RESULT: works"]
        print(f"{'CAUGHT' if failed else 'MISSED'}  {what}: fails in {failed or 'no case'}", flush=True)
        bad += not failed
    print("all mutants caught" if not bad else f"{bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
