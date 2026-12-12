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

## Added 2026-12-12 after the first run (K1 missed), before the probe

The control C1 gave the eager logits: the check saw no race even where nothing orders the decode. `race_probe.py`
(no DFloat11) asks whether two non-blocking streams overlap on this machine at all.

- K5 (hypothesis): on this WSL2 setup work from different streams runs in submission order, so the probe's copy on
  stream B sees the ones written after the spin on stream A, in every repeat, and B finishes after A.

## Added 2026-12-12 after the probe (K5 refuted: the probe saw a race in 5 of 5), before the warm runs

Hypothesis: each case ran a single forward on a fresh stream; PyTorch's allocator caches blocks per stream, so every
allocation called cudaMalloc, which may synchronise the device and so wait for the decode. Same script with `--warm 3`
(three undelayed forwards on s before the measured one) and a case C4 (no spin, torch.cuda._sleep on the default
stream, the decode where the clone launches it):

- K6 (before, warm): C1, C2 and C4 differ from the eager logits, for both decoders.
- K7 (after, warm): C1, C2 and C4 equal, for both decoders.
