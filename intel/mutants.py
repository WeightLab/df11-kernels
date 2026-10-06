"""Shows that the tests can fail (NORMS 5.1): runs test_df11_cl on copies of the DF11 OpenCL
kernel, each with one deliberate bug. Every mutant must make a test fail. The unmodified
tests are run first and must pass, so that a failure, or a crash, under a mutant comes
from the mutant. The 10 mutants are those of idx8-kernels/intel/mutants.py on this kernel
(commit c372b31), from before it was moved here.

    python mutants.py [--platform NAME] [--only "mutant name"] > results/mutants_<device>.txt
"""

import os
import subprocess
import sys
import tempfile

import df11_cl

MUTANTS = [  # (source, name, old, new); "df11" = DF11_SRC
    ("df11", "gap read one bit off", "(two >> (11 - (int)(t * 5 % 8)))", "(two >> (10 - (int)(t * 5 % 8)))"),
    ("df11", "prefix sum inclusive instead of exclusive", "    int ex = s_cnt[tid] - cnt;", "    int ex = s_cnt[tid];"),
    (
        "df11",
        "windows interleaved instead of consecutive",
        "const long t0 = grp * WPG + (long)tid * W;",
        "const long t0 = grp * WPG + (long)tid;",
    ),
    ("df11", "window-end cut one bit late", "if (pos + l > 64) {", "if (pos + l > 65) {"),
    (
        "df11",
        "cut keeps a second code that starts at bit 64",
        "if (k >= 2 && pos + l1 < 64)",
        "if (k >= 2 && pos + l1 <= 64)",
    ),
    ("df11", "margin refill one bit off", "buf |= (ulong)margin << (32 - nb);", "buf |= (ulong)margin << (31 - nb);"),
    ("df11", "multi-code count from the wrong field", "int k = (int)(m >> 28);", "int k = (int)(m >> 29);"),
    (
        "df11",
        "lengths table off by one",
        "__global const uchar *lens = luts + n_luts * 256 - 256;",
        "__global const uchar *lens = luts + n_luts * 256 - 255;",
    ),
    (
        "df11",
        "scan barrier between read and add removed",
        "        barrier(CLK_LOCAL_MEM_FENCE);\n        s_cnt[tid] += v;",
        "        s_cnt[tid] += v;",
    ),
    (
        "df11",
        "head writes the wrong sign/mantissa byte",
        "const uint sm = sign_mantissa[first + tid];",
        "const uint sm = sign_mantissa[first + tid + 1];",
    ),
]
TIMEOUT_S = 600  # unmodified tests take under 2 minutes on the GPU; a mutant can make a kernel loop forever

# kind -> (kernel source, environment variable the tests read it from, test module)
SOURCES = {
    "df11": (df11_cl.DF11_SRC, "IDX8_DF11_SRC", "test_df11_cl"),
}


def main():
    plat = sys.argv[sys.argv.index("--platform") + 1] if "--platform" in sys.argv else None
    env = dict(os.environ)
    if plat:
        env["OPENCL_PLATFORM"] = plat
    print(f"device: {df11_cl.device(plat).name}")
    base = subprocess.run(
        [sys.executable, "-m", "unittest", "test_df11_cl"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if base.returncode != 0:  # failures under a mutant only count if the unmodified tests pass
        raise SystemExit(f"tests fail before any mutation:\n{base.stderr[-2000:]}")
    print("unmodified kernel: tests pass")
    for which, name, old, _ in MUTANTS:  # check every pattern before running any mutant
        src = SOURCES[which][0]
        if src.count(old) != 1:
            raise SystemExit(f"mutant {name!r}: pattern found {src.count(old)} times; nothing run")
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    missed = 0
    for which, name, old, new in MUTANTS:
        if only and name != only:
            continue
        src, var, tests = SOURCES[which]
        with tempfile.NamedTemporaryFile("w", suffix=".cl", delete=False) as f:
            f.write(src.replace(old, new))
        try:
            r = subprocess.run(
                [sys.executable, "-m", "unittest", tests],
                env={**env, var: f.name},
                capture_output=True,
                text=True,
                check=False,
                timeout=TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            os.unlink(f.name)
            print(f"mutant [{which}: {name}]: caught: the tests did not finish in {TIMEOUT_S} s (a hang)", flush=True)
            continue
        os.unlink(f.name)
        failed = sorted({ln.split()[1] for ln in r.stderr.splitlines() if ln.startswith(("FAIL:", "ERROR:"))})
        if r.returncode == 0:
            verdict = "NOT CAUGHT"
            missed += 1
        elif failed:
            verdict = "caught by " + ", ".join(failed)
        else:  # the process died (e.g. a memory fault from the mutant's out-of-range reads)
            verdict = f"caught: the tests crashed (exit {r.returncode})"
        print(f"mutant [{which}: {name}]: {verdict}", flush=True)
    raise SystemExit(1 if missed else 0)


if __name__ == "__main__":
    main()
