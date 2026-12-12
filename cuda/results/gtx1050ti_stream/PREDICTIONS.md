# Predictions: decode launch stream on the GTX 1050 Ti (written 2026-12-12, before the run)

Question: does the WeightLab/dfloat11 clone decode correctly under a CUDA graph and on a non-default stream, before
(6e8c9d3) and after (614f1a4) the change that launches on PyTorch's current stream (LeanModels/DFloat11 issue #44)?
Script: `stream_check.py`, run by `pod/run_stream_gtx1050ti.sh`; Qwen3-0.6B (revision c1899de) compressed by df11pack
0.1.2, first 8 units, decoders official and v2, whole-model forward of 64 tokens without cache.

- P1 (before): the side-stream check fails on 8 of 8 units for both decoders (the copy reads the zeroed buffer).
- P2 (before): the unit graph check fails on 8 of 8 units for both decoders, either as a capture error or as a
  replay that does not equal the eager decode.
- P3 (before): the whole-model graph does not give the eager logits (error or difference), for both decoders.
- P4 (after): 8 of 8 units equal in both checks, for both decoders.
- P5 (after): whole-model graph logits bit for bit equal to the eager logits, for both decoders. Risk: the capture may
  fail for a reason outside the decoder (a host synchronisation inside transformers); that would leave P5 untested,
  not refuted.
- P6 (hypothesis, low confidence): before the change the capture raises (a launch on the legacy default stream while
  another stream captures in global mode) rather than replaying silently with stale weights as the issue reports on
  an H100 with PyTorch 2.5.1.
