"""Use the new decoder inside the official `dfloat11` package, with no change to its files
or to the user's code:

    import integration
    integration.patch_dfloat11()               # before DFloat11Model.from_pretrained(...)
    model = DFloat11Model.from_pretrained(...)  # every compressed module now decodes with Df11Fast

How: the package registers one forward pre-hook per compressed module (its `get_hook`),
and each hook launches its kernel through the module-level `_decode`. patch_dfloat11()
wraps `get_hook` so the hook it builds first records which module is being decoded, then
runs the package's own hook unchanged (offloading, weight injection, everything); and it
replaces `_decode` with a function that launches df11_decode_fast2 instead, with that
module's lookup tables built once and kept on the module. Only models loaded after the
patch are affected. unpatch_dfloat11() restores the package.
"""
import threading

import cupy as cp
import numpy as np

from df11_kernels import _launch, kernel
from tables import multi_lut, multi_lut_prefix

_state = threading.local()
mutant_n_gaps = None   # tests only: a number here makes a deliberately broken decoder
_saved = {}
THREADS, BYTES_PER_THREAD = 512, 8


def _tables(module, bits):
    """The module's lookup tables and sizes for df11_decode_fast2, built on first use from
    its DF11 buffers (already on the GPU when the package's hook calls _decode)."""
    tabs = getattr(module, "_df11_new_tables", None)
    if tabs is None or tabs["bits"] != bits:
        luts = module.luts.detach().cpu().numpy().reshape(-1)
        op = module.output_positions.detach().cpu().numpy().view("<u4")
        stage_len = int((op[1:].astype(np.int64) - op[:-1]).max())
        n_luts = luts.size // 256
        tabs = {"bits": bits, "mlut": cp.asarray(multi_lut(luts, 3, bits)),
                "mcum": cp.asarray(multi_lut_prefix(luts, bits)), "stage_len": stage_len,
                "shared": (1 << bits) * 6 + 128 + ((n_luts * 256 + 15) & ~15) + stage_len}
        object.__setattr__(module, "_df11_new_tables", tabs)   # a plain attribute, not a buffer
    return tabs


def _make_decode(bits, cache=True):
    """The replacement for dfloat11's _decode. cache: keep each module's last argument tuple
    (keyed by every argument, so a moved buffer builds a new one) instead of converting the
    arguments again on every launch; False is the uncached path, for timing comparisons."""
    def _decode(grid, block, shared_mem, args):
        module = getattr(_state, "module", None)
        if module is None:   # a launch outside a hook (the compressor's own check): unchanged
            return _saved["_decode"](grid=grid, block=block, shared_mem=shared_mem, args=args)
        key = (tuple(grid), tuple(block), tuple(args), mutant_n_gaps)
        hit = getattr(module, "_df11_new_launch", None) if cache else None
        if hit is None or hit[0] != key:
            luts, codes, sign_mantissa, positions, gaps, out, n_luts, n_bytes, n_elements = args
            assert tuple(block) == (THREADS,), "the DF11 format fixes 512 threads per block"
            tabs = _tables(module, bits)
            n_gaps = module.gaps.numel() if mutant_n_gaps is None else mutant_n_gaps
            launch_args = (np.uint64(luts), np.int32(n_luts), np.uint64(codes), np.int64(n_bytes),
                           np.uint64(sign_mantissa), np.uint64(positions), np.uint64(gaps), np.uint64(out),
                           np.int64(n_elements), tabs["mlut"], tabs["mcum"], np.int32(bits),
                           np.int32(tabs["stage_len"]), np.int64(n_gaps))
            hit = (key, tuple(grid), launch_args, tabs["shared"])
            if cache:
                object.__setattr__(module, "_df11_new_launch", hit)
        _launch(kernel("df11_decode_fast2"), hit[1], (THREADS,), hit[2], hit[3], None)
    return _decode


def patch_dfloat11(bits=11, cache=True):
    import dfloat11.dfloat11 as D
    if not _saved:
        _saved.update(get_hook=D.get_hook, _decode=D._decode)
    original = _saved["get_hook"]

    def get_hook(threads_per_block, bytes_per_thread):
        assert tuple(threads_per_block) == (THREADS,) and bytes_per_thread == BYTES_PER_THREAD
        hook = original(threads_per_block, bytes_per_thread)

        def decode_hook(module, inputs):
            _state.module = module
            try:
                return hook(module, inputs)
            finally:
                _state.module = None
        return decode_hook

    D.get_hook = get_hook
    D._decode = _make_decode(bits, cache)


def unpatch_dfloat11():
    import dfloat11.dfloat11 as D
    if _saved:
        D.get_hook, D._decode = _saved["get_hook"], _saved["_decode"]
