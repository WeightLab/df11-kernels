# Predictions before the first GPU run of Df11Fast (pod/run.sh)

Written 2026-09-27, before any GPU run of this repository's code; committed before it.
Inputs: `../idx8-decode` README Result 1 (A40, Qwen3-8B: the official DF11 kernel 68.9 ms)
and Result 7 (A100: idx8 v4, with the same multi-code lookup, 1.98x the official kernel).

- Df11Fast decodes every unit of Qwen3-8B and Qwen3-0.6B bit for bit against the source,
  as the official kernel does.
- On an A40 (or whatever GPU the pod gets), Df11Fast is 1.8x faster than the official
  kernel on the whole Qwen3-8B (range 1.4-2.3): less than idx8 v4's 1.98x, because DF11's
  windows are short (about 24 codes each), so each thread's fixed costs weigh more, and
  the 512-window groups cannot be tuned.
- The ratio on Qwen3-0.6B (layers only) is within 10% of the 8B's.
