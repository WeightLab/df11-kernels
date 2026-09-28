"""The fused kernel's split of rows between window groups (reference.fused_segments,
fused_row_groups, fused_matvec), on real DF11 units (df11pack's default output): every
weight used exactly once, every partial slot written once and read once, and the
assembled y equal to W x in float64.

    python -m unittest test_fused      (needs DF11_DIR and SOURCE_DIR)
"""
import os, unittest

import numpy as np

import reference as ref
from df11format import Dir

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def bf16_to_f64(u16):
    return (np.asarray(u16, np.uint32) << 16).view(np.float32).astype(np.float64)


def matrices(d, src, unit):
    """(name, m_start, out_f, in_f) of each matrix of a unit, in the unit's order."""
    names = [f"{unit}.{a}.weight" for a in ATTRS] if unit.startswith("model.layers.") else [f"{unit}.weight"]
    out, start = [], 0
    for n in names:
        shape = src.index[n][3]["shape"]
        out.append((n, start, shape[0], shape[1]))
        start += shape[0] * shape[1]
    return out


def check_split(tc, op, n, ms, out_f, in_f, name):
    """Every weight used once, every partial slot written once and read once; returns the
    number of rows split between groups."""
    me = ms + out_f * in_f
    g0, _ = ref.groups_of(op, n, ms, me)
    covered, slots, full_rows = 0, {}, set()
    prev_b = 0
    for g, a, b, r, kind in ref.fused_segments(op, n, ms, me, in_f):
        tc.assertEqual(a, prev_b, name)          # contiguous, in order, no overlap
        tc.assertTrue(r * in_f <= a < b <= (r + 1) * in_f, name)
        prev_b = b
        covered += b - a
        if kind == "full":
            full_rows.add(r)
        else:
            key = (g - g0, 0 if kind == "head" else 1)
            tc.assertNotIn(key, slots, name)     # each slot written once
            slots[key] = r
    tc.assertEqual(covered, out_f * in_f, name)
    read = {}
    for r in range(out_f):
        parts = ref.fused_row_groups(op, n, ms, in_f, r)
        tc.assertEqual(bool(parts), r not in full_rows, (name, r))
        for g, slot in parts:
            key = (g - g0, slot)
            tc.assertEqual(slots.get(key), r, (name, r, key))
            tc.assertNotIn(key, read)
            read[key] = r
    tc.assertEqual(set(read), set(slots), name)  # every partial read once
    return out_f - len(full_rows)


@unittest.skipUnless(os.environ.get("DF11_DIR") and os.environ.get("SOURCE_DIR"), "set DF11_DIR, SOURCE_DIR")
class FusedSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.src = Dir(os.environ["DF11_DIR"]), Dir(os.environ["SOURCE_DIR"])
        cls.units = [u for u in cls.d.units() if u.startswith("model.layers.")][:3]

    def test_every_weight_once_and_slots(self):
        n_split_rows = 0
        for u in self.units:
            op = self.d.read(f"{u}.output_positions").view("<u4")
            n = self.d.read(f"{u}.sign_mantissa").size
            for name, ms, out_f, in_f in matrices(self.d, self.src, u):
                n_split_rows += check_split(self, op, n, ms, out_f, in_f, name)
        self.assertGreater(n_split_rows, 100)                  # the split path is exercised

    def test_matvec_equals_float64(self):
        rng = np.random.default_rng(0)
        for u in self.units:
            op = self.d.read(f"{u}.output_positions").view("<u4")
            n = self.d.read(f"{u}.sign_mantissa").size
            for name, ms, out_f, in_f in matrices(self.d, self.src, u):
                w = bf16_to_f64(self.src.read(name).view("<u2")).reshape(out_f, in_f)
                x = rng.standard_normal(in_f)
                y = ref.fused_matvec(op, n, ms, out_f, in_f, w, x)
                want = w @ x
                np.testing.assert_allclose(y, want, rtol=0, atol=1e-9 * np.abs(want).max(), err_msg=name)


if __name__ == "__main__":
    unittest.main()


class FusedSplitSynthetic(unittest.TestCase):
    """Group layouts the real units rarely produce: boundaries exactly on row starts, rows
    spanning three or more groups, groups holding several whole rows."""

    def layouts(self):
        rng = np.random.default_rng(1)
        for in_f, out_f, ms in [(8, 12, 0), (8, 12, 5), (16, 7, 3), (5, 30, 0)]:
            n = ms + in_f * out_f + 7
            for trial in range(40):
                cuts = set(rng.integers(1, n, rng.integers(2, 12)).tolist())
                if trial % 2 == 0:   # some cuts exactly at row starts
                    cuts |= {ms + in_f * int(r) for r in rng.integers(1, out_f, 3)}
                op = np.array(sorted({0, *cuts, n + 3}), np.int64)   # the last group runs past n, as in DF11
                yield op, n, ms, out_f, in_f

    def test_every_weight_once_and_slots(self):
        aligned = 0
        for op, n, ms, out_f, in_f in self.layouts():
            check_split(self, op, n, ms, out_f, in_f, f"op={op.tolist()}")
            aligned += any((int(c) - ms) % in_f == 0 and ms < c < ms + out_f * in_f and
                           ref.fused_row_groups(op, n, ms, in_f, (int(c) - ms) // in_f) for c in op)
        self.assertGreater(aligned, 20)   # split rows starting exactly on a group boundary occur

    def test_matvec_equals_float64(self):
        rng = np.random.default_rng(2)
        for op, n, ms, out_f, in_f in self.layouts():
            w = rng.standard_normal((out_f, in_f))
            x = rng.standard_normal(in_f)
            np.testing.assert_allclose(ref.fused_matvec(op, n, ms, out_f, in_f, w, x), w @ x, rtol=0, atol=1e-9)
