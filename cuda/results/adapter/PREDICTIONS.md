# Predictions for the adapter timing (item 4; `time_adapter.py`, `pod/run_night.sh` in idx8-decode)

Written 2026-09-28, before the run. Qwen3-0.6B DF11 through the dfloat11 package (with the
transformers-compat fix), one GPU.

1. Host time per launch: the official call about 5-15 microseconds; our adapter without
   the cache 2-4x that; with the cache within 1.5x of the official call.
2. Hypothesis from the A40 run (0.98x per token): the gap is launch overhead. With the
   cache, our decoder per token within 1% of the official kernel's on Qwen3-0.6B, and
   without it about 2% slower, as before.

## Check against the results (added 2026-12-12, at the pre-public recheck)

Data: `time_adapter_A40.json`, `e2e_cached_A40.json`, `e2e_uncached_A40.json` (A40, 2026-09-28; transformers 5.17.0
with the transformers-compat fix).

1. Hit: official call 5.9 µs per launch; adapter without the cache 14.1 µs (2.4x), with it 8.6 µs (1.46x).
2. Missed: with the cache, 28.08 against 27.57 ms per token (1.8% slower, not within 1%); without it, 28.67 against
   26.88 (6.7% slower, not about 2%). The official kernel's own time differed by 2.6% between the two runs, so the
   gap is not attributed to launch overhead (`../../RESULTS.md` section 3).
