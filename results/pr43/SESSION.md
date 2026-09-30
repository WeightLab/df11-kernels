# GPU session for pr43/run_pr43.sh, 2026-09-30

RunPod Secure Cloud NVIDIA A100-SXM4-80GB, driver 580.126.16, compute-sanitizer
2025.1.0.0, image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404, torch 2.9.1+cu128,
cupy-cuda12x 14.2.0, dfloat11 0.5.0 from PyPI; transformers 4.51.3, 4.57.6, 5.0.0 and
5.17.0 in four environments (`pip_freeze_*.txt`). Rented 09:48:13 UTC at $1.59/h,
deleted 14:18:05 (4 h 30 min; balance 7.72 before, 0.49 after, $7.23 by balance;
transcribed from the RunPod command output). The run ended at 11:22:29; the pod then
sat idle until 14:18 because the watcher had expired and was not re-armed (our mistake;
about $4.7 of the total).

Code: df11-new-decoders 41a8ca6 (`COMMIT` file on the pod), the predictions
(`../../pr43/PREDICTIONS.md`) committed in that commit before the run; DFloat11 branches,
local only, copied by `git archive`: pr43-a-import d2aa431, pr43-b-fail-loud 1a62286,
pr43-c-gaps 73fb35f, pr43-ab 4ef334e (A + B), fix/transformers-compat a3dd379 (the PR's
branch). Log: `session.log`, `console.log`; GPU: `gpu_monitor.csv`.

| step | result | files |
|---|---|---|
| S1 one unit (Qwen3-4B-DF11 model.layers.0), official kernel, exact buffers, memcheck | gaps as in the file: 1 invalid read of 1 byte, by thread 511 of block 8095 (the grid's last thread), 1 byte after the gaps allocation of 2,590,720 bytes; padded with 8 bytes of 0x00 or 0xFF: 0 errors, output equal to the source weights | `s1_gaps_*.log/.json` |
| S1b the same without memcheck | all three modes decode to the source weights; the same output SHA-256 (22fc64c8...) in every mode, padded or not, with or without memcheck | `s1b_nochecker_*.json` |
| S2 plain `DFloat11Model.from_pretrained` + one forward, Qwen3-4B-DF11, allocator pool off, memcheck | dfloat11 0.5.0 from PyPI: an invalid 1-byte read 1 byte after the first unit's gaps (memcheck stops the kernel there); the gaps branch: 0 errors, forward done over 36 units | `s2_plain_*.log` |
| S3 import fix (version check) | 4.51.3 and 4.57.6 take transformers.modeling_utils, 5.0.0 and 5.17.0 transformers.initialization; 18 init calls without the context, 0 with; all parameters BF16; the swapped mutant fails to import; version strings parse: pass on all four | `s3_import_*.json` |
| S4 Qwen3-8B-DF11, import fix against 0.5.0 on 4.51.3 | on 4.51.3, 4.57.6, 5.0.0, 5.17.0: 38/38 decoded units, 145/145 other parameters and the generated tokens identical (compare.py labels these runs "original 0.5.0" because it detects only the full fix branch; they are pr43-a-import) | `s4_*.json`, `session.log` |
| S5 fail loudly, 20 releases, headers only | 4.51.3: all 20 load, no error; 4.57.6: Gemma 3 x3 and OmniGen2-mllm already stop in 0.5.0 itself with a KeyError ("attribute ... already exists"), before the new check; 5.17.0 with A + B: the 16 dense releases load, Gemma 3 x3 and OmniGen2-mllm raise the new ValueError (849-1185 tensors named) | `s5_*.txt` |
| S6 tiny Qwen3-MoE on 5.17.0 | import fix alone: no error, 4 of 36 units given a decode hook (the 32 expert units skipped); A + B: ValueError, 192 tensors | `s6_*.json` |
| S7 compress_model, correctness check on the GPU, gaps branch | 2 of 2 units checked and passed | `s7_compress_check.log` |
| S8 Qwen3-30B-A3B, transformers 5.17.0 | BF16 control 65.2 ms/token, 61.2 GB; the fix branch (routed experts): 64 tokens identical to BF16, 155.0 ms/token, 44.4 GB, loading 6,195 files took 40 min; layer 0's all-experts unit equals transformers' fused gate_up_proj [128, 1536, 2048] and down_proj [128, 2048, 768] and the per-expert units; decode per step: routed 21.7 ms (1.81 B weights), all experts 202.5 ms (28.99 B weights), 9.3x | `s8_*.json` |

Notes on the measurements:
- S6 "printed_cannot_find: 0" is an artefact: dfloat11 prints to the `stderr` object it
  imported at load, which `contextlib.redirect_stderr` does not replace. The unit count
  is the evidence.
- S2: memcheck stops a kernel at its first invalid access, so one report is all a run
  can show; which unit faults first is the first one decoded.
- S8 decode cost is decode only (official kernel, units already on the GPU, median of 5),
  not end to end. The all-experts end-to-end time was not measured.
