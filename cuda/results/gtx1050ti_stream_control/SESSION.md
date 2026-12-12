# Positive control for the non-default-stream check, GTX 1050 Ti, 2026-12-12

`../gtx1050ti_stream_forward/` found no race in the second case of LeanModels/DFloat11 issue #44 (a forward on a
non-default stream), without a positive control (NORMS 5.1). This session tries to build one. Predictions:
`PREDICTIONS.md` (K1-K4 committed 90239a0 before the first run; K5 in fe5b713 before the probe; K6-K7 in 789b691
before the warm runs). Scripts `stream_control_check.py`, `race_probe.py`, `pod/run_stream_control_gtx1050ti.sh`.
Same machine, model and clones as `../gtx1050ti_stream/SESSION.md`. `conditions.txt` and `gpu_monitor.csv` are those of
the warm run (the second call of the script rewrote them; same machine and software). Own hardware, no cost.

## Runs (UTC, `run.log`)

1. 08:04-08:07, `control_before.*`, `control_after.*`: cases C1, C2, C3, one forward on a fresh non-blocking stream.
2. 08:08, `race_probe.*`: two non-blocking CuPy streams, no DFloat11.
3. 08:09-08:12, `control_warm3_*`: three undelayed forwards on the stream first (`--warm 3`), cases C1-C4.

## Results (measured)

Forward of 64 tokens on a non-blocking stream, logits against the eager forward, both decoders, both clones
(before 6e8c9d3, after 614f1a4):

| case | fresh stream, before / after | warm stream, before / after |
|---|---|---|
| C1: spin 20M cycles + decode on another non-blocking stream | equal / equal | equal / equal |
| C2: spin + decode on the legacy default stream | equal / equal | equal / equal |
| C4: `torch.cuda._sleep` on the default stream, decode where the clone puts it | (not run) | equal / equal |

- C3: `torch.cuda._sleep(400,000,000)` held the default stream 237.9-301.4 ms.
- C4 (warm) took 0.357-0.384 s per forward for both clones, against 0.24-0.30 s of sleep: the forward on the
  non-blocking stream waited for the sleep on the default stream also after the change, when no decode is launched on
  the default stream.
- `race_probe.json`: a copy on stream B launched right after a 200M-cycle spin on stream A saw the old buffer in 5 of
  5 repeats, finishing 0.094-0.097 ms after A started, while A took 118.8-157.6 ms. Streams overlap on this machine.

## Against the predictions

- K1 (C1 differs before the change): **miss**. The control did not produce a race.
- K2 (C2 differs before): **miss**.
- K3 (sleep ≥ 200 ms): hit.
- K4 (C1, C2 equal after): hit, but uninformative given K1.
- K5 (hypothesis: streams run in submission order on this WSL2 setup): **refuted** by the probe.
- K6 (warm: C1, C2, C4 differ before): **miss**. The per-stream allocator cache was not the explanation.
- K7 (warm: all equal after): hit, uninformative given K6.

## Reading

- On this setup a race cannot be produced inside a DFloat11 forward, even when one is injected on purpose (C1), though
  the GPU runs streams concurrently (probe). Something in the forward path waits for other streams' work; the C4
  timing points to a wait on the legacy default stream that does not depend on where the decode runs. Not located
  (candidates not tested: a host synchronisation or a synchronous copy inside transformers or PyTorch on this setup).
- So the checks here cannot detect the race of the issue's second case: `../gtx1050ti_stream_forward/` says nothing
  either way about it. The first case (CUDA graphs) is unaffected: it reproduces and the change fixes it
  (`../gtx1050ti_stream/`).
