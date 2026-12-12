# Decode launch stream on the GTX 1050 Ti, 2026-12-12

Question: does the WeightLab/dfloat11 clone decode correctly under a CUDA graph and on a non-default stream, before
(6e8c9d3) and after (614f1a4) the change that launches every decode on PyTorch's current stream? Raised by
LeanModels/DFloat11 issue #44 (2026-12-09, measured there on an H100 with PyTorch 2.5.1 and dfloat11 0.5.0).
Predictions: `PREDICTIONS.md` (committed 2771d3b, before the run). Script `stream_check.py`, run by
`pod/run_stream_gtx1050ti.sh` (afbfbd7).

Machine: the author's desktop, NVIDIA GeForce GTX 1050 Ti (compute capability 6.1, 4 GiB), driver 560.94, WSL2,
torch 2.14.1+cu126, cupy 14.2.0, transformers 5.17.0 (`conditions.txt`, `pip_freeze.txt`). Own hardware, no cost.
Model: Qwen/Qwen3-0.6B (c1899de) compressed by df11pack 0.1.2 (`inputs_sha256.txt`); first 8 DF11 units; decoders
official and v2; whole-model forward of 64 tokens without cache. SM clock 1303-1721 MHz while the checks ran, 139 MHz
idle (`gpu_monitor.csv`; timing is not measured here, only equality).

## Runs (UTC)

1. 06:35, killed: the WSL instance shut down when the SSH session that started tmux closed, during the model download.
2. 06:40-06:41, failed (`failed_first_runs/`): the script skipped the download because run 1 had left `config.json`
   without the weights; df11pack found no `.safetensors`, and both checks exited 1 on the missing model. Script fixed
   (afbfbd7: download unless the weights file exists).
3. 06:43-06:47, complete (`run.log`, `stream_before.*`, `stream_after.*`), with the SSH session held open.

## Results (all measured, `stream_before.json`, `stream_after.json`)

| check | before (6e8c9d3), official / v2 | after (614f1a4), official / v2 |
|---|---|---|
| unit decode captured in a graph, replay equal to eager | 0 of 8 / 0 of 8, no error raised | 8 of 8 / 8 of 8 |
| unit decode on a side stream, default stream held busy | 8 of 8 / 8 of 8 | 8 of 8 / 8 of 8 |
| whole-model graph logits equal to eager | no: cosine 0.3256, max abs diff 133.4, argmax differs | yes, bit for bit |

The eager reference is the mode measured bit for bit against the source weights on this GPU on 2026-10-26
(`../gtx1050ti/SESSION.md`, 28/28).

## Against the predictions

- P1 (before, side stream fails on 8 of 8): **miss**, 8 of 8 equal. The race of the issue's second point did not
  occur here. ~~Hypothesis, not tested: the side stream PyTorch created synchronises implicitly with the legacy default
  stream, so a decode left there is still ordered.~~ Refuted the same day: `torch.cuda.Stream()` has flags 1
  (non-blocking) on this setup, and a whole forward on such a stream did not race either
  (`../gtx1050ti_stream_forward/SESSION.md`).
- P2 (before, unit graph fails on 8 of 8): hit, 0 of 8 equal.
- P3 (before, whole-model graph differs): hit, cosine 0.3256.
- P4 (after, 8 of 8 in both checks): hit.
- P5 (after, whole-model graph bit for bit): hit.
- P6 (hypothesis, before: the capture raises rather than replaying stale weights): **refuted**. No error was raised;
  the replay ran without the decode, as the issue reports on the H100.

## Reading

- The first point of issue #44 reproduces on this GPU with the clone before the change: a captured graph replays
  without the decode and gives wrong logits, silently. With the change, graph replay equals eager bit for bit for
  both decoders. Scope: one GPU, one model, 8 units and one 64-token forward; the idx8 path was not run here (CPU
  test only, `tests/test_stream.py` in the clone).
- The second point (a race on a non-default stream) did not appear in our side-stream check.
- Not measured: the compression-time correctness check (`check_correctness`), which launches the same way. Left out
  on purpose, as a cost/benefit decision of the author's (2026-12-12): it needs its own GPU run for a path few people
  use, and the side-stream result above already points to a harmless outcome. The clone applies the change there too
  (614f1a4).
