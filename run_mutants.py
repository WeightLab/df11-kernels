"""Rerun the mutants the tests must catch (NORMS 5.1): each one-line change to
reference.py or integration.py must make its test fail, and the unchanged code must
pass. Runs without bytecode caching: a mutant of the same size written in the same
second as the file it replaces can otherwise be run from a stale .pyc.

    DF11_DIR=... SOURCE_DIR=... python run_mutants.py | tee results/mutants.txt
"""
import subprocess, sys
from pathlib import Path

MUTANTS = [
    ("reference.py", "test_reference", "gap bit offset", "(11 - (t * 5 % 8))", "(10 - (t * 5 % 8))"),
    ("reference.py", "test_reference", "window end", "end = t * WINDOW_BITS + g, (t + 1) * WINDOW_BITS\n    out = []\n    while p < end:\n        v, n",
     "end = t * WINDOW_BITS + g, (t + 1) * WINDOW_BITS + 1\n    out = []\n    while p < end:\n        v, n"),
    ("reference.py", "test_reference", "mantissa mask", "e << 7 | (s & 0x7F)", "e << 7 | (s & 0xFF)"),
    ("reference.py", "test_reference", "2nd code end test", "k >= 2 and p + l1 < end", "k >= 2 and p + l1 <= end"),
    ("reference.py", "test_reference", "3rd code end test", "k >= 3 and p + l12 < end", "k >= 3 and p + l12 <= end"),
    ("reference.py", "test_reference", "no end-of-window cut", "if p + ln > end:", "if False:"),
    ("reference.py", "test_fused", "head and tail swapped", 'yield g, a, b, r, ("head" if before else "tail" if after else "full")',
     'yield g, a, b, r, ("tail" if before else "head" if after else "full")'),
    ("reference.py", "test_fused", "fixup slot boundary", "return [(g, 0 if s < op[g] else 1) for g in range(gs, ge + 1)]",
     "return [(g, 0 if s <= op[g] else 1) for g in range(gs, ge + 1)]"),
    ("reference.py", "test_fused", "last group missed", "g1 = int(np.searchsorted(op, end - 1, side=\"right\")) - 1",
     "g1 = int(np.searchsorted(op, end - 1, side=\"right\")) - 2"),
    ("reference.py", "test_fused", "row start counted as before", "before, after = r * in_f < lo, (r + 1) * in_f > hi",
     "before, after = r * in_f <= lo, (r + 1) * in_f > hi"),
    ("reference.py", "test_fused", "segment end not clipped to the row", "a, b = max(lo, r * in_f), min(hi, (r + 1) * in_f)",
     "a, b = max(lo, r * in_f), hi"),
    ("integration.py", "test_integration", "cache ignores its key", "if hit is None or hit[0] != key:", "if hit is None:"),
    ("integration.py", "test_integration", "codes <-> sign_mantissa",
     "np.uint64(codes), np.int64(n_bytes)", "np.uint64(sign_mantissa), np.int64(n_bytes)"),
    ("integration.py", "test_integration", "n_gaps = 0", "module.gaps.numel() if", "0 if"),
    ("integration.py", "test_integration", "module not cleared after hook",
     "            _state.module = None\n        return decode_hook", "            pass\n        return decode_hook"),
    ("integration.py", "test_integration", "no fallback outside a hook", "if module is None:", "if False:"),
    ("integration.py", "test_integration", "unpatch does nothing",
     'D.get_hook, D._decode = _saved["get_hook"], _saved["_decode"]', "pass"),
    ("integration.py", "test_integration", "second patch saves the patched functions", "    if not _saved:\n", "    if True:\n"),
    ("integration.py", "test_integration", "tables of the wrong object", "tabs = _tables(module, bits)", "tabs = _tables(_state, bits)"),
]


def test(name):
    r = subprocess.run([sys.executable, "-B", "-m", "unittest", name], capture_output=True, text=True)
    last = r.stderr.strip().splitlines()[-1]
    if "skipped" in last:   # NORMS 5.2: a skipped test proves nothing here
        sys.exit(f"{name}: {last}; set DF11_DIR and SOURCE_DIR")
    return r.returncode == 0, last


def main():
    bad = 0
    for name in sorted({m[1] for m in MUTANTS}):
        ok, last = test(name)
        print(f"unchanged {name}: {last}")
        bad += not ok
    for path, name, what, old, new in MUTANTS:
        p = Path(path)
        src = p.read_text()
        assert src.count(old) == 1, (path, what)
        try:
            p.write_text(src.replace(old, new))
            ok, last = test(name)
        finally:
            p.write_text(src)
        print(f"{'CAUGHT' if not ok else 'MISSED'}  {path}: {what}: {last}")
        bad += ok
    print("all mutants caught" if not bad else f"{bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
