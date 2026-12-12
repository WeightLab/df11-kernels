# Predictions: positive control for the non-default-stream check (written 2026-12-12, before the run)

`../gtx1050ti_stream_forward/` found no race in the issue's second case, before or after the stream change, without a
positive control. Script `stream_control_check.py`, run by `pod/run_stream_control_gtx1050ti.sh`; same machine, model
and clones. Forward of 64 tokens on a non-blocking stream, each decode delayed by a spin kernel of 20,000,000 cycles.

- K1 (control, before): C1 (spin and decode on a fresh non-blocking stream) differs from the eager logits for both
  decoders. If it is equal, the check cannot see a race on this setup and the earlier "not reproduced" says nothing.
- K2 (before): C2 (spin and decode on the legacy default stream) differs from the eager logits for both decoders,
  i.e. the issue's second case appears once the default stream is held by a GPU kernel. Low confidence: the earlier
  result with torch.cuda._sleep was equal, unexplained.
- K3: torch.cuda._sleep(400,000,000) holds the default stream at least 200 ms (C3).
- K4 (after): C1 and C2 equal to the eager logits for both decoders (the decode goes to the forward's own stream).
