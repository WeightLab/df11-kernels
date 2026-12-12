# Predictions: a whole forward on a non-default stream (written 2026-12-12, before the run)

The second case of LeanModels/DFloat11 issue #44, which the side-stream check of `../gtx1050ti_stream/` did not
reproduce (8 of 8 equal before the change). Script `stream_forward_check.py`, run by
`pod/run_stream_forward_gtx1050ti.sh`; same model and GPU as `../gtx1050ti_stream/` (Qwen3-0.6B DF11 by df11pack
0.1.2, inputs checksummed there), clone before (6e8c9d3) and after (614f1a4) the stream change, decoders official and
v2, one forward of 64 tokens without cache, compared bit for bit with the eager forward on the default stream.

- F1 (hypothesis of 2026-12-12): a stream from `torch.cuda.Stream()` has flags 0 (synchronises with the legacy
  default stream) on this setup.
- F2 (before): with a `torch.cuda.Stream()`, the forward equals the reference, default stream idle or busy.
- F3 (before): on a stream created with cudaStreamNonBlocking, default stream busy, the forward differs from the
  reference (the race of the issue), for both decoders.
- F4 (after): every case equals the reference, for both decoders.
