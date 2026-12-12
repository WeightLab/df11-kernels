# Predictions: dfloat11-weightlab at its review-fix commits on the GTX 1050 Ti (2026-12-12)

Written before the run. Question: do the GPU paths changed after 614f1a4 (the last commit run on a GPU) still decode
exactly? dfloat11-weightlab 74f8613 (in 2b738b0) loads each kernel once per GPU on first use (`decode.ptx` no longer at
import), copies v2's lookup tables on PyTorch's current stream, and keeps pinned idx8 copies pinned; these paths ran
only on the CPU with stand-ins for CuPy. Same desktop, model and checks as `../gtx1050ti/` and `../gtx1050ti_stream/`,
plus the idx8 check.

- H1 (stream_check.py, Qwen3-0.6B, 8 units, official and v2): unit graph replay equal to eager 8 of 8, side stream 8 of
  8, whole-model graph logits equal to eager bit for bit, for both decoders (as 614f1a4).
- H2 (e2e_clone.py, Qwen3-0.6B, 512-token prompt, 128 tokens): same tokens with v2 and the official kernel, all 28
  modules the same bits, mutant caught on 28 of 28.
- H3 (check_idx8_clone.py, Qwen3-0.6B compressed with df11pack `--index idx8 --idx8-block 64`): every unit bit for bit
  against the source weights, mutant differs on every unit.
- H4: no error from the first use of a kernel or of v2's tables inside a captured graph (stream_check warms up
  eagerly first; if it does not, a first use under capture may fail: that would be a finding, not a pass).
