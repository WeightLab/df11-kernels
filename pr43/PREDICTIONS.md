# Predictions for pr43/run_pr43.sh

Written 2026-09-30, before the run, committed before it. GPU: an A100 80 GB or H100 (the
BF16 control of Qwen3-30B-A3B needs about 61 GB).

S1, one unit of DFloat11/Qwen3-4B-DF11 (model.layers.0), official kernel, exact buffers:
1. gaps exact: compute-sanitizer reports exactly one invalid read, of 1 byte, just past
   the gaps allocation; the decoded weights still equal the source weights (the byte
   read does not affect a value).
2. gaps + 8 bytes of 0x00, and of 0xFF: no error reported; the same output bytes in both,
   equal to the source.

S2, the plain workflow (from_pretrained + one forward, Qwen3-4B-DF11, allocator pool off):
3. dfloat11 0.5.0 from PyPI: invalid 1-byte reads reported, one per decoded unit (38),
   if the allocator gives each tensor an exact-size allocation; if it rounds sizes up,
   fewer or none (then S1 is the evidence).
4. the gaps branch: no invalid read.

S3, the import fix alone (version check), on 4.51.3, 4.57.6, 5.0.0, 5.17.0:
5. each picks the right module, initialisation is skipped (0 init calls with the
   context, more than 0 without), parameters are BF16, the swapped mutant fails to
   import, version strings parse: pass on all four.

S4, Qwen3-8B-DF11 on the GPU:
6. the import fix on 4.51.3, 4.57.6 and 5.17.0 (and 5.0.0): every decoded unit and every
   other parameter identical to 0.5.0 on 4.51.3; tokens identical (same GPU).

S5, fail loudly, the 20 official releases (headers only):
7. on 4.51.3: all 20 load without an error (no false alarm).
8. on 4.57.6: Gemma 3 4B/12B/27B and OmniGen2-mllm raise a ValueError; 0.5.0 (release)
   printed and went on for them. The 16 others load.
9. on 5.17.0 (import + fail loudly): the same 4 raise; the 16 dense ones load.

S6, a tiny Qwen3-MoE on 5.17.0:
10. import fix alone: loads without an error, with 4 of 36 units given a decode hook
    (2 embedding/LM head + 2 attention; the 32 expert units skipped with printed lines).
11. import + fail loudly: raises a ValueError naming the expert tensors.

S7:
12. compress_model with the gaps branch: its correctness check passes for both units.

S8, Qwen3-30B-A3B on transformers 5.17:
13. the fix branch (routed experts) loads and generates 64 tokens identical to the BF16
    control (same GPU).
14. layer 0's all-experts unit decodes to exactly transformers' fused gate_up_proj and
    down_proj (SHA-256), and equals the per-expert units laid out the same way.
15. decode cost per step: all experts decode 128/8 = 16x the weights of routed; time
    ratio all/routed 5-16x (routed pays more launches: 384 small units against 48 large).
