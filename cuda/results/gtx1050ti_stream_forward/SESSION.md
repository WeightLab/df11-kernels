# A whole forward on a non-default stream, GTX 1050 Ti, 2026-12-12

The second case of LeanModels/DFloat11 issue #44 (a forward on a non-default `torch.cuda.Stream` races the decode left
on CuPy's default stream), which the side-stream check of `../gtx1050ti_stream/` did not reproduce. Predictions:
`PREDICTIONS.md` (committed 62c47d8, before the runs). Script `stream_forward_check.py` (7aa04d3), run by
`pod/run_stream_forward_gtx1050ti.sh`. Same machine, software, model and clones as `../gtx1050ti_stream/SESSION.md`
(`conditions.txt`, `inputs_sha256.txt`). Equality only, no timing. Own hardware, no cost.

## Runs (UTC)

1. 07:36-07:38 (`failed_first_run/`): both clones exited 139 (segfault) after the reference forward. Our bug:
   `cuStreamGetFlags` called through ctypes without `argtypes`, so the 64-bit stream pointer went as a 32-bit int.
2. 07:39-07:42 (`failed_second_run/`): official decoder done before the change (all equal), then exit 139 again. Our
   bug: the CuPy stream was released before its flags were read (`cuStreamGetFlags` error 201), then used.
3. 07:42-07:45, complete (`run.log`, `forward_before.*`, `forward_after.*`).

## Results (measured, `forward_before.json`, `forward_after.json`)

Logits of one 64-token forward (no cache) compared bit for bit with the eager forward on the default stream.

| case | stream flags | before (6e8c9d3), official / v2 | after (614f1a4), official / v2 |
|---|---|---|---|
| `torch.cuda.Stream()`, default stream idle | 1 | equal / equal | equal / equal |
| `torch.cuda.Stream()`, default stream busy | 1 | equal / equal | equal / equal |
| stream created non-blocking (CuPy), default stream busy | 1 | equal / equal | equal / equal |

The default stream has flags 0 (legacy). Flags 1 is `CU_STREAM_NON_BLOCKING`: these streams do not wait for the
legacy default stream. Run 2 gave the same result for the official decoder before the change.

## Against the predictions

- F1 (`torch.cuda.Stream()` has flags 0): **refuted**, flags 1. The explanation proposed in `../gtx1050ti_stream/`
  for its 8-of-8 side-stream result is therefore wrong.
- F2 (before, `torch.cuda.Stream()` equal): hit.
- F3 (before, non-blocking stream with the default stream busy differs): **miss**, equal for both decoders.
- F4 (after, all equal): hit.

## Reading

- The race of the issue's second case did not appear on this GPU in any of the cases tried, before or after the change,
  although the streams do not synchronise with the default one. Something else orders the decode before the matrix
  products here; not located.
- ~~This check has no positive control: we have not shown it can detect a race on this setup (NORMS 5.1). So it says
  "not reproduced here", not "absent".~~ 2026-12-12: the positive control failed (`../gtx1050ti_stream_control/`): a
  race injected on purpose did not show either, so this check cannot detect the race on this setup and its result
  carries no information about the issue's second case. The first case of the issue (CUDA graphs) does reproduce
  (`../gtx1050ti_stream/`).
