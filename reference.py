"""A CPU reference of DFloat11's own decoding (LeanModels/DFloat11, decode.cu), window by
window, for standard DF11 units (df11pack's default output or the official
compressor's): the semantics a faster DF11 kernel must reproduce.

The format, as decode.cu reads it:
- the exponent bitstream is split into 8-byte windows, one per thread; a thread counts
  every code that *starts* in its window, from bit `gap` (5 bits per window in `gaps`,
  packed MSB first), and may read up to 4 bytes past the window for the last code;
- windows are grouped 512 at a time (one CUDA block, 4,096 bytes); the first weight
  of group g goes to output index output_positions[g], and each window's weights follow
  the counts of the windows before it in the group (a prefix sum);
- weight i is (sign_mantissa[i] & 0x80) << 8 | exponent << 7 | (sign_mantissa[i] & 0x7F);
- the last window may count codes past the last weight (the end-of-data code and the
  padding): outputs stop at n_elements.
"""
import numpy as np

from df11format import peek32, words_be
from tables import FAST_BITS

WINDOW_BITS, GROUP = 64, 512


def gap(gaps, t):
    """Window t's 5-bit gap, read as decode.cu reads it."""
    i = t * 5 // 8
    hi = int(gaps[i])
    lo = int(gaps[i + 1]) if i + 1 < gaps.size else 0
    return (((hi << 8) | lo) >> (11 - (t * 5 % 8))) & 0x1F


def decode_one(w, L):
    """Symbol and length of the code at the top of the 32-bit window w (DF11's
    hierarchical byte tables, up to four levels)."""
    table, shift = 0, 24
    while True:
        v = int(L[table, (w >> shift) & 0xFF])
        if v >= 240 and shift > 0:
            table, shift = 256 - v, shift - 8
            continue
        return v, int(L[-1][v])


def window_symbols(words, L, t, g):
    """Exponents of the codes that start in window t, from bit g of it."""
    p, end = t * WINDOW_BITS + g, (t + 1) * WINDOW_BITS
    out = []
    while p < end:
        v, n = decode_one(peek32(words, p), L)
        out.append(v)
        p += n
    return out


def decode_group(t_units, grp):
    """Decode window group grp of a unit (dict of its DF11 fields): (first output
    index, BF16 bits of every weight the group writes), as decode.cu writes them."""
    luts = t_units["luts"].reshape(-1, 256)
    words = words_be(t_units["encoded_exponent"])
    gaps = t_units["gaps"]
    op = t_units["output_positions"].view("<u4")
    sm = t_units["sign_mantissa"]
    n = sm.size
    n_windows = (t_units["encoded_exponent"].size + 7) // 8
    exps = []
    for t in range(grp * GROUP, min((grp + 1) * GROUP, n_windows)):
        exps += window_symbols(words, luts, t, gap(gaps, t))
    first = int(op[grp])
    last = min(first + len(exps), n)
    e = np.array(exps[: last - first], np.int64)
    s = sm[first:last].astype(np.int64)
    return first, ((s & 0x80) << 8 | e << 7 | (s & 0x7F)).astype(np.uint16), len(exps)


def window_symbols_multi(words, L, t, g, mlut, mcum, bits=FAST_BITS):
    """window_symbols as the fast kernel decodes them: tables.multi_lut (3 symbols per
    lookup) and, near the window's end, tables.multi_lut_prefix to keep only the codes
    that start inside the window; DF11's tables for codes longer than `bits` bits."""
    p, end = t * WINDOW_BITS + g, (t + 1) * WINDOW_BITS
    out = []
    while p < end:
        w = peek32(words, p)
        x = w >> (32 - bits)
        m = int(mlut[x])
        k = m >> 28
        if k:
            ln = (m >> 24) & 15
            if p + ln > end:                      # some codes start past the window
                c = int(mcum[x])
                l1, l12 = c & 15, c >> 4
                kk, step = 1, l1                  # the first code starts at p < end
                if k >= 2 and p + l1 < end:
                    kk, step = 2, l12
                if k >= 3 and p + l12 < end:
                    kk, step = 3, ln
                k, ln = kk, step
            out += [(m >> (8 * j)) & 0xFF for j in range(k)]
            p += ln
            continue
        v, n = decode_one(w, L)
        out.append(v)
        p += n
    return out


# ---- fused decode + matvec (df11_fused_matvec): how rows are split between groups ----

def groups_of(op, n, start, end):
    """(first, last) window groups whose outputs overlap the unit's flat range [start, end)."""
    op = np.asarray(op, np.int64)
    g0 = int(np.searchsorted(op, start, side="right")) - 1
    g1 = int(np.searchsorted(op, end - 1, side="right")) - 1
    return g0, g1


def fused_segments(op, n, m_start, m_end, in_f):
    """The row segments each window group computes for one matrix of a unit, as the fused
    kernel does: matrix-local flat ranges [a, b) of row r, with kind "full" (the whole row
    lies in this group: its sum is the output), "head" (the row began in an earlier group:
    partial slot 0) or "tail" (the row goes on in a later group: partial slot 1). A row
    that covers the whole group is "head". Yields (g, a, b, r, kind)."""
    op = np.asarray(op, np.int64)
    g0, g1 = groups_of(op, n, m_start, m_end)
    for g in range(g0, g1 + 1):
        lo = max(int(op[g]), m_start) - m_start
        hi = min(int(op[g + 1]), n, m_end) - m_start
        if lo >= hi:
            continue
        for r in range(lo // in_f, (hi - 1) // in_f + 1):
            a, b = max(lo, r * in_f), min(hi, (r + 1) * in_f)
            before, after = r * in_f < lo, (r + 1) * in_f > hi
            yield g, a, b, r, ("head" if before else "tail" if after else "full")


def fused_row_groups(op, n, m_start, in_f, r):
    """For row r of the matrix: the groups it spans and, per group, the partial slot the
    fixup kernel reads (0: the row began before the group, 1: it begins in it). A row in
    one group only returns [] (its sum is written by the main kernel)."""
    op = np.asarray(op, np.int64)
    s, e = m_start + r * in_f, m_start + (r + 1) * in_f - 1
    gs = int(np.searchsorted(op, s, side="right")) - 1
    ge = int(np.searchsorted(op, e, side="right")) - 1
    if gs == ge:
        return []
    return [(g, 0 if s < op[g] else 1) for g in range(gs, ge + 1)]


def fused_matvec(op, n, m_start, out_f, in_f, w, x):
    """y = W x computed as the fused kernel partitions it (float64 sums per segment,
    partials combined per row in group order). w: the matrix (out_f x in_f), x: in_f."""
    w = np.asarray(w, np.float64).reshape(-1)
    x = np.asarray(x, np.float64)
    m_end = m_start + out_f * in_f
    g0, _ = groups_of(op, n, m_start, m_end)
    y = np.full(out_f, np.nan)
    partial = {}
    for g, a, b, r, kind in fused_segments(op, n, m_start, m_end, in_f):
        s = float(np.dot(w[a:b], x[a - r * in_f:b - r * in_f]))
        if kind == "full":
            y[r] = s
        else:
            partial[(g - g0, 0 if kind == "head" else 1)] = s
    for r in range(out_f):
        parts = fused_row_groups(op, n, m_start, in_f, r)
        if parts:
            y[r] = sum(partial[(g - g0, slot)] for g, slot in parts)
    return y
