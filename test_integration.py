"""CPU test of integration.py's plumbing, with stand-ins for cupy, the kernel launch and
the dfloat11 package: which module each launch belongs to, the order of the kernel's
arguments, the fallback outside a hook, and unpatch. The decoding itself is checked on a
GPU by e2e_dfloat11.py (check_weights) and bench.py.

    python -m unittest -v test_integration
"""
import sys
import types
import unittest

import numpy as np

launches = []
sys.modules.setdefault("cupy", types.SimpleNamespace(asarray=lambda a: a))
sys.modules["df11_kernels"] = types.SimpleNamespace(
    _launch=lambda fn, grid, block, args, shared, stream: launches.append((fn, grid, block, args, shared)),
    kernel=lambda name: name)
import integration


class Buf:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n


def fake_package():
    """dfloat11.dfloat11 as far as integration.py touches it: get_hook builds a hook that
    calls the module-level _decode with the package's argument list."""
    D = types.ModuleType("dfloat11.dfloat11")
    D.official_calls = []

    def _decode(grid, block, shared_mem, args):
        D.official_calls.append(args)

    def get_hook(threads_per_block, bytes_per_thread):
        def decode_hook(module, _):
            D._decode(grid=(3,), block=threads_per_block, shared_mem=999, args=[
                11, 12, 13, 14, 15, 16, module.n_luts, module.n_bytes, module.n_elements])
            return "hook ran"
        return decode_hook
    D._decode, D.get_hook = _decode, get_hook
    pkg = types.ModuleType("dfloat11")
    pkg.dfloat11 = D
    sys.modules["dfloat11"], sys.modules["dfloat11.dfloat11"] = pkg, D
    return D


class Integration(unittest.TestCase):
    def setUp(self):
        launches.clear()
        integration._saved.clear()
        self.D = fake_package()
        self.tabs = {}
        integration._tables = lambda m, bits: self.tabs.setdefault(
            id(m), {"mlut": f"mlut{id(m)}", "mcum": f"mcum{id(m)}", "stage_len": 4100, "shared": 30000})

    def module(self, n_gaps):
        return types.SimpleNamespace(gaps=Buf(n_gaps), n_luts=5, n_bytes=100, n_elements=200)

    def test_hook_launches_new_kernel_with_that_modules_tables(self):
        integration.patch_dfloat11(bits=11)
        a, b = self.module(320), self.module(640)
        for m in (a, b):
            self.assertEqual(self.D.get_hook((512,), 8)(m, None), "hook ran")
        self.assertEqual(self.D.official_calls, [])
        self.assertEqual(len(launches), 2)
        for (fn, grid, block, args, shared), m, n_gaps in zip(launches, (a, b), (320, 640)):
            self.assertEqual((fn, grid, block, shared), ("df11_decode_fast2", (3,), (512,), 30000))
            self.assertEqual([int(x) if isinstance(x, np.generic) else x for x in args],
                             [11, 5, 12, 100, 13, 14, 15, 16, 200, f"mlut{id(m)}", f"mcum{id(m)}",
                              11, 4100, n_gaps])
        self.assertIsNone(integration._state.module)

    def test_cached_arguments_follow_a_moved_buffer(self):
        integration.patch_dfloat11(bits=11)
        m = self.module(320)
        hook = self.D.get_hook((512,), 8)
        hook(m, None)
        hook(m, None)                                   # same buffers: the cached tuple
        m.n_elements = 201                              # an argument changes (e.g. a buffer moved)
        hook(m, None)
        got = [int(args[8]) for _, _, _, args, _ in launches]
        self.assertEqual(got, [200, 200, 201])

    def test_launch_outside_a_hook_uses_official_kernel(self):
        integration.patch_dfloat11()
        self.D._decode(grid=(1,), block=(512,), shared_mem=1, args=["x"])
        self.assertEqual((self.D.official_calls, launches), ([["x"]], []))

    def test_unpatch_restores(self):
        get_hook, decode = self.D.get_hook, self.D._decode
        integration.patch_dfloat11()
        integration.patch_dfloat11()   # twice: still restores the package's own functions
        self.assertIsNot(self.D._decode, decode)
        integration.unpatch_dfloat11()
        self.assertIs(self.D.get_hook, get_hook)
        self.assertIs(self.D._decode, decode)


if __name__ == "__main__":
    unittest.main()
