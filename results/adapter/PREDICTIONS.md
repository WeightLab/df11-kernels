# Predictions for the adapter timing (item 4; `time_adapter.py`, `pod/run_night.sh` in idx8-decode)

Written 2026-09-28, before the run. Qwen3-0.6B DF11 through the dfloat11 package (with the
transformers-compat fix), one GPU.

1. Host time per launch: the official call about 5-15 microseconds; our adapter without
   the cache 2-4x that; with the cache within 1.5x of the official call.
2. Hypothesis from the A40 run (0.98x per token): the gap is launch overhead. With the
   cache, our decoder per token within 1% of the official kernel's on Qwen3-0.6B, and
   without it about 2% slower, as before.
