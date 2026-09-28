# Predictions for the first GPU run of the fused DF11 decode + matvec

Written 2026-09-28, before any GPU run of df11_fused_matvec (`pod/run_fused.sh`, commit
of this file's parent). Reference numbers: the cuBLAS BF16 matvec of Qwen3-8B (36 layers +
LM head) took 29.49 ms on an A40 (../idx8-decode README Result 8, measured); the official
DF11 decode took 69.09 ms on an A40 (`results/bench_qwen3-8b_A40.json`, measured); our v2
decoder was not measured on an A40, estimated at 44 ms from its 1.57x on an RTX 3090.

Qwen3-8B (and Qwen3-0.6B for correctness), whichever GPU the pod gets; the speed figures
are for an A40, and should hold as ratios on a similar GPU:

1. Correctness: every unit's largest error below 2^-8 of the largest |y|; the same bits
   on a second run; the sign-flip mutant caught; at least 99.9% of outputs equal to the
   float64 result rounded to BF16 on every unit (idx8's fused kernel: 99.98%); cuBLAS
   lower (idx8's run: 78.5% on the worst unit).
2. The CPU tests of the row split pass on the pod.
3. Speed, estimated: the fused kernel does both decode passes of v2 but no global write,
   so it costs about v2's decode time plus the multiply: fused / cuBLAS about 1.5x
   (range 1.2-2.0).
4. (v2 decode + cuBLAS) / fused about 1.6x (range 1.3-2.0); (official decode + cuBLAS) /
   fused about 2.2x (range 1.7-2.8).
5. This is a first version (byte loads, a block-wide reduction per row segment, groups at
   matrix boundaries decoded twice); if it is slower than predicted, the per-row
   reductions are the first suspect (hypothesis).
