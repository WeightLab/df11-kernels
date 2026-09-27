"""reference.py (the CPU reference of DF11's own decoding) against the source weights, on real
DF11 units (df11pack's default output): bit for bit, and each window group's count
landing on the next group's output_positions.

    python -m unittest test_reference      (needs DF11_DIR and SOURCE_DIR)
"""
import os, unittest

import numpy as np

import reference as df11dec
from df11format import DF11_FIELDS, Dir, load_unit, source_bf16, words_be
from tables import multi_lut, multi_lut_prefix

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


@unittest.skipUnless(os.environ.get("DF11_DIR") and os.environ.get("SOURCE_DIR"), "set DF11_DIR, SOURCE_DIR")
class Reference(unittest.TestCase):
    def test_groups(self):
        d, src = Dir(os.environ["DF11_DIR"]), Dir(os.environ["SOURCE_DIR"])
        rng = np.random.default_rng(0)
        for u in d.units()[:2]:
            t = load_unit(d, u, DF11_FIELDS)
            want = source_bf16(src, u, ATTRS)
            op = t["output_positions"].view("<u4")
            ng = op.size - 1
            for g in sorted({0, ng - 1, *rng.integers(0, ng, 6).tolist()}):
                first, got, counted = df11dec.decode_group(t, g)
                self.assertTrue(np.array_equal(got, want[first:first + got.size]), f"{u} group {g}")
                if g < ng - 1:                      # the last group also counts the end code
                    self.assertEqual(first + counted, int(op[g + 1]), f"{u} group {g}")
                else:
                    self.assertEqual(first + got.size, want.size)


@unittest.skipUnless(os.environ.get("DF11_DIR"), "set DF11_DIR")
class MultiWindow(unittest.TestCase):
    """The fast kernel's window decoding (3 codes per lookup, cut at the window's end)
    must give the codes the plain reference gives, window by window."""

    def test_windows(self):
        d = Dir(os.environ["DF11_DIR"])
        rng = np.random.default_rng(1)
        cut = 0
        for u in d.units()[:3]:
            t = load_unit(d, u, DF11_FIELDS)
            L = t["luts"].reshape(-1, 256)
            words = words_be(t["encoded_exponent"])
            tabs = {b: (multi_lut(t["luts"], 3, b), multi_lut_prefix(t["luts"], b)) for b in (12, 11)}
            nw = (t["encoded_exponent"].size + 7) // 8
            for w in sorted({0, nw - 1, *rng.integers(0, nw, 400).tolist()}):
                g = df11dec.gap(t["gaps"], w)
                a = df11dec.window_symbols(words, L, w, g)
                for bits, (mlut, mcum) in tabs.items():
                    b = df11dec.window_symbols_multi(words, L, w, g, mlut, mcum, bits)
                    self.assertEqual(a, b, f"{u} window {w}, {bits}-bit tables")
                end, p = (w + 1) * 64, w * 64 + g
                for v in a:                        # did a lookup straddle the window's end?
                    p += int(L[-1][v])
                cut += p > end
        self.assertGreater(cut, 100)              # the end-of-window path is exercised


if __name__ == "__main__":
    unittest.main()
