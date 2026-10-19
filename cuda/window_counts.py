"""Symbols per 8-byte window in standard DF11 units, counted on the CPU with reference.window_symbols (the codes
that start in the window, from its gap). For a one-pass fused design that keeps each thread's symbols in a small
shared-memory buffer of C bytes and decodes again only when a window has more: the share of windows with more than C
symbols, and the share of warps (32 consecutive windows) in which at least one window has more (a warp runs the
fallback when any lane needs it).
    python window_counts.py DF11_DIR [--warps 200] [--units ...]
"""
import argparse

import numpy as np

from df11format import Dir, load_unit, words_be
from reference import gap, window_symbols

FIELDS = ["luts", "encoded_exponent", "gaps"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("df11")
    ap.add_argument("--warps", type=int, default=200, help="random warps per unit")
    ap.add_argument("--units", nargs="*")
    a = ap.parse_args()
    d = Dir(a.df11)
    units = a.units or d.units()[::5]
    rng = np.random.default_rng(0)
    counts, wmax = [], []
    for u in units:
        t = load_unit(d, u, FIELDS)
        L = t["luts"].reshape(-1, 256)
        words = words_be(t["encoded_exponent"])
        nw = (t["encoded_exponent"].size + 7) // 8
        for w0 in rng.integers(0, nw // 32 - 1, a.warps):
            c = [len(window_symbols(words, L, int(w0) * 32 + j, gap(t["gaps"], int(w0) * 32 + j))) for j in range(32)]
            counts += c
            wmax.append(max(c))
    c, m = np.array(counts), np.array(wmax)
    print(f"{len(units)} units, {m.size} warps, {c.size} windows: symbols per window mean {c.mean():.2f}, "
          f"min {c.min()}, max {c.max()}, percentiles 50/90/99/99.9: {np.percentile(c, [50, 90, 99, 99.9]).round(1).tolist()}")
    for C in (24, 28, 32, 36, 40, 48):
        print(f"  C = {C:2d} bytes: windows with more {np.mean(c > C):.5f}, warps with at least one {np.mean(m > C):.4f}")


if __name__ == "__main__":
    main()
