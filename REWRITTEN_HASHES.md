# Rewritten commit hashes

**Repository regenerated on 2026-12-12.** GitHub kept serving the commits removed by the rewrite of 2026-10-28
by their old hashes, which would have exposed a local path once the repository went public. The history was
rewritten once more and pushed to a new WeightLab/df11-kernels; the old repository is removed after the check.
Changes, and nothing else: a local user name (in an `ls -l` listing) replaced by `<user>`; a local work-drive path
replaced by `<work>/`; the `Claude-Session:` line removed from every commit message (the `Co-Authored-By` trailer
stays); `cuda/pr43/CLAIMS.md` (earlier `pr43/CLAIMS.md`) left out until the author's reply to the PR it answers, so
the two commits that only changed it are dropped. Authors, dates and every other file are unchanged, checked commit
by commit by `history/verify_regen.py` (output `history/verify_2026-12-12.log`: 125 commits, 37,185 files, 37,010
identical, 175 differing only by the two replacements, 0 errors; run on 2026-12-12 against the old repository before it was
removed, with filter-repo's commit map; ~~controls that must fail did~~: no run of the script on a deliberately broken
history was recorded, so that claim is withdrawn (2026-12-12 recheck)). Its replacement list
is kept out of the repository, since its left side is what was removed. Quoted hashes inside commit messages were
mapped to the new ones; docs and logs still cite the old hashes (NORMS 3.2): look them up in the tables below
(2026-12-12 first, then 2026-10-28).

## 2026-12-12

| old | new | subject |
|---|---|---|
| 02a6ad6 | 4e1f576 | REWRITTEN_HASHES.md: history rewritten 2026-10-28 to remove a local WSL home directory fro |
| 044a1bb | c51a2e6 | pod/run_comfyui_gtx1050ti.sh: the clone's idx8 check, then ComfyUI with the clone as dfloa |
| 0607cd6 | f1b3391 | gtx1050ti PREDICTIONS: what H1 predicts for the Nsight Compute counters, before the run |
| 066341c | 31a91af | gtx1050ti PREDICTIONS: hypothesis H1 (speedup set by each GPU's compute/bandwidth balance) |
| 06da1a9 | 05bfa23 | Pin transformers 4.57.6 for the dfloat11 end-to-end run |
| 07f85e9 | 8b8f2f7 | stream_forward_check: cuStreamGetFlags with argtypes (the first run segfaulted: the stream |
| 0823fe0 | d69bb65 | Version 2: two passes, tables of configurable width (11 bits by default, ~26.5 KB shared); |
| 0b299c5 | 975305a | pod/run_mi300x3_floor.sh: redo the DF11 bit sweep at 9-12 bits (8 is outside fast_lut's ra |
| 0b7c96f | 317add2 | Predictions T1-T5 for run 8: why too few offloaded units leave the DF11 model on the CPU |
| 0ea600d | 0ee3032 | gtx1050ti_comfyui run 6 (2026-10-27): with ComfyUI's dynamic VRAM, DF11 needs the node's c |
| 1197c84 | ed861f8 | Add intel/: the OpenCL DF11 kernel, moved from idx8-kernels/intel |
| 14ae637 | e13188f | bench.py: read each unit's weight names from the DF11 config, not a Qwen list |
| 16f6f55 | 1d30fc7 | NORMS 5.7: a logged exit status must be the program's (rc=$? before any other command) |
| 1819598 | 0059083 | gtx1050ti_comfyui run 4 (2026-10-27): the official dfloat11 0.5.0 in mingyi456's node with |
| 182dd7c | 6c63c2d | SESSION: S1 count corrected (5 completed prompts); README: dynamic VRAM and cpu_offload_bl |
| 188dae9 | 425d55c | bench_fused.py: runs without torch (--no-torch, or torch missing): reference on the CPU |
| 1ef99aa | 12e76f7 | run_e2e.sh: keep the pip line's output filter out of the comment |
| 2070e35 | 3944ba5 | Docs: MI300X in the tested-on table, the 10-bit table result, the AMD port done; MI300X fl |
| 2177a13 | 8dc779b | README: state under the title that the repository is AI-built and human-directed |
| 217f768 | 8b4f4c9 | NORMS 6.6: scan the whole history (gitleaks and a search for names and paths) before a rep |
| 21c1b69 | 6c65e09 | integration: cache each module's launch arguments; time_adapter.py to measure the per-laun |
| 2284774 | 8a7c0d0 | Predictions for the first GPU run of the fused DF11 kernel |
| 24eb7dd | 4b51ff7 | Predictions for the end-to-end run in the dfloat11 package |
| 2771d3b | 8b184cc | Predictions and script for the decode launch stream check on the GTX 1050 Ti (LeanModels/D |
| 2abb3da | 9b86127 | e2e_dfloat11: read peak memory before check_weights allocates its buffers |
| 2ed1577 | 5f528df | Decode launch stream on the GTX 1050 Ti: graph replay skips the decode before the clone's  |
| 32162d0 | 55ce406 | Predictions Q1-Q2 for run 5: the clone with the device check on the paths that must work ( |
| 33169c0 | 8b7d0dc | gtx1050ti_comfyui run 9 (2026-10-27): the test node's automatic split keeps 16 of 30 Lumin |
| 40312a3 | 54f878c | mi300x: DF11 results of the first MI300X session (2026-11-25) |
| 40c173b | c68a013 | Version 2 on an RTX 3090: 1.57x the official DF11 kernel on Qwen3-8B, bit for bit; README, |
| 41a8ca6 | 206ac59 | pr43: experiments settling the review points on DFloat11 PR #43, and predictions before th |
| 4676a8e | a18dcdb | check_idx8_clone.py (the clone's idx8 decoder against the source, with a mutant); comfyui/ |
| 490d684 | cc9f573 | Fused DF11: first GPU run (A5000): correct, 3.12x cuBLAS; chunked variant 2; predictions |
| 4e5add0 | ef13843 | gtx1050ti_comfyui: note on run 1's two failures before run 2; run script: --disable-pinned |
| 4ec5c91 | c08e1bf | End-to-end result in the dfloat11 package: 1.26x per token on Qwen3-8B (A40) |
| 4efc2e1 | c20d833 | REVIEW_2026-12-12.md: fresh-eyes review before going public (NORMS 6.1) |
| 5246442 | 831612e | Predictions for the first GPU run, before it |
| 53a867d | ba6f531 | comfyui: the driver stops after a CUDA error and takes --cases; a device guard in the DF11 |
| 5706da5 | 784e6a9 | gtx1050ti PREDICTIONS: hypothesis H2 (per token, v2 waits for the host on this CPU) and it |
| 57d2d38 | 241fb41 | Review 6.1 fixes (MI300X DF11): F3 cause as hypotheses, copy per-byte rate, control agains |
| 5abf35b | 62bca38 | gtx1050ti_stream SESSION: the compression-time check left unmeasured on purpose (cost/bene |
| 5b21453 | 9cc1be4 | Root README: one folder per backend; links and paths after the move |
| 5e757b0 | 55fd8f9 | Predictions R1-R4 for run 6: ComfyUI's dynamic VRAM (its default) with the DF11 node, cpu_ |
| 60f8cb6 | 7dbfcfa | comfyui: a second model, Anima (driver --model anima, run script MODEL, pod/setup_anima_gt |
| 62c47d8 | 80efa5c | Predictions and script: whole forward on a non-default stream (LeanModels/DFloat11 issue # |
| 63b44b5 | 90b7069 | Predictions P1-P2 for run 4 (ComfyUI, 1050 Ti): the official dfloat11 0.5.0 in mingyi456's |
| 650d9c3 | 04890c6 | NORMS: 2.7 concise and exact, for humans first; 2.8 exact values; 4.7 failures kept with w |
| 67a5c0c | 00e317f | NORMS 6.4: read the destination's AI policy before publishing anywhere |
| 6a8c829 | 183aaac | Run script DYN (dynamic VRAM left on) and BLOCKS; comfyui_test.py --offload-blocks; test n |
| 6ac789c | 047ad00 | pod/run_mi300x3_floor.sh: DF11 floor on the MI300X after session 4's chain |
| 6c71edd | 95efe94 | gaps_bound.py: the official kernel's read past gaps, per unit, from file headers |
| 6f14c10 | 04e8e53 | Recheck fixes (NORMS 6.1): corrections marked in place, numbers from the recheck (clock ra |
| 6f6d67a | 2b12110 | comfyui_test.py --seeds (a plan for a server with its cache on: DF11 per seed against the  |
| 7543bd4 | 6423c83 | pod/setup_comfyui_gtx1050ti.sh: ComfyUI, the Extended node, a torch 2.14.1 venv, Lumina-Im |
| 756858a | bc1293f | fused DF11 variant 4: variant 3 with one decode pass (each window's symbols into a per-thr |
| 7641c8f | 13e8a2b | mi300x3: predictions F1-F3 for the DF11 memory floor on the MI300X (before the run) |
| 789b691 | 05ce0e1 | stream_control_check: --warm and case C4; predictions K6-K7 (allocator cache per stream),  |
| 7aa04d3 | 373c087 | stream_forward_check: read the stream flags before releasing the CuPy stream (second run:  |
| 7ae394c | a8b7f51 | DFloat11 fix: GPU check, release load check, predictions before the run |
| 7aefaa0 | ce8b9b5 | Test node: cpu_offload_blocks -1 (auto) splits whole and offloaded units at each load from |
| 7af607a | 047837b | gaps_overread.py: test whether decode.cu's read past gaps is the Mistral-Nemo illegal acce |
| 7e3a19d | 32dfcce | Fused DF11: variant 3 also slower (4.79x); decode-only switch and floor timing; prediction |
| 7ec29dd | 913ef33 | gtx1050ti_comfyui run 7 (2026-10-27): cpu_offload_blocks sweep on Lumina; 18 offloaded (12 |
| 80d37cf | 5e97596 | Predictions U1-U4 for run 9: the test node's automatic split on the 1050 Ti with Lumina |
| 848e3b8 | c316cf5 | Predictions X1-X4 for run 10c: Anima with the fixed BF16 loader, and Lumina's reference un |
| 8ba1652 | 4700d5a | gtx1050ti_comfyui run 5 (2026-10-27): the clone with the device check passes as run 3c in  |
| 8d3fa24 | fdcd8b1 | Why dfloat11 0.5.0 fails with transformers 5 (CPU check) |
| 8fcf9be | 0eb3d79 | Fix fast_lut: zero padding could reach DF11's leftover LUT bytes (found in idx8-intel) |
| 90239a0 | aa1f3e2 | Predictions and script: positive control for the non-default-stream check (issue #44) |
| 902cd3b | 183714a | floor.py: per-unit memory floor of a DF11 decode (read the encoded bytes, write the BF16 s |
| 92d2e2f | 413b827 | Fused DF11 kernel set aside: README note; its data moved to idx8-decode |
| 959e845 | fcb6304 | e2e_clone.py: end to end through the WeightLab/dfloat11 clone (official vs v2 decoder, eve |
| a0444de | b32dd2b | DFloat11 fix: review follow-up (18c2c9d): 11/11 mutants, tables rerun, compressor and plan |
| a045a92 | efdf62e | find_faulting_module.py: locate the module whose decode faults on Mistral-Nemo |
| a88cd5a | 67e7df8 | Test node: memory log of the DF11 model patcher (budget, model_size, full load, units on C |
| a8df555 | (dropped) | pr43 CLAIMS: whether decompressing all experts still works like a MoE, with the numbers |
| aab4b91 | f7e14ff | Fused DF11: variant 2 slower (4.50x cuBLAS); variant 3 (coalesced chunks); predictions |
| aae0d35 | 72cd470 | integration/e2e_dfloat11: switch for the launch-argument cache (--no-cache), for timing |
| aae3ff5 | abe1e17 | First GPU run (A40): bit for bit, but 0.82x the official kernel; shared memory limits occu |
| af6e38e | ea1ba6a | cuda: kernels build for AMD (HIP, wave64) |
| afbfbd7 | b6b7592 | run_stream_gtx1050ti.sh: download unless the weights file exists (a killed first run left  |
| afd5108 | 688966e | Predictions V1-V4 and W1-W3 for run 10: the automatic split on Anima (10a) and with ComfyU |
| b10ce77 | dcbddcd | Readable shared-memory figures; reproduce line for the variants run |
| b25c5ab | 64ddf96 | comfyui: the DF11 test node takes the Extended node's pin_memory (was always on); driver - |
| b3e3cc2 | 7ec6656 | comfyui_test.py --extended: case df11_extended through mingyi456's DFloat11ModelLoaderAdva |
| b55bbe5 | 006c373 | Fused DF11: floor measured (decode passes alone 1.85x cuBLAS, A5000); results summary |
| b63b888 | 2660a71 | gtx1050ti_comfyui: run 2 (BF16 ran; DF11 official illegal memory access, a unit on the CPU |
| b6b8090 | 9000b6c | gtx1050ti_comfyui run 8 (2026-10-27): a prompt runs exactly when ComfyUI's budget exceeds  |
| b76e068 | 1eb958e | DFloat11 fix: second GPU run (RTX 3090): MoE bit-identical with the real kernel; predictio |
| b94f873 | 0b882fc | Point links to the WeightLab organization (df11pack and df11-new-decoders moved there) |
| b9dec65 | ecd0414 | Three more families on an L40S (Llama, Mistral, Phi-4); fused-kernel phase profile; Tested |
| ba8ddbb | daac3ab | results/ryzen5500u_gfx90c: DF11 decoders bit for bit on gfx90c, wave64 mutant caught |
| bbb6b05 | 009c734 | Test node BF16 loader: place weights as ComfyUI's loader does (no .to() to a CPU offload d |
| c063613 | ca32afd | transformers5_check: find units by content and address (covers fused experts and offloadin |
| c389bf1 | 601e9ef | gtx1050ti_comfyui: predictions for run 3c (run 3b with the node's pin_memory off), before  |
| c54a85b | aa2f3f7 | gtx1050ti_comfyui: DF11 (official, v2) and idx8 inside ComfyUI give the BF16 reference ima |
| ca5caed | 334d556 | fused4: symbols per DF11 window on the CPU (max 32 on Qwen3-0.6B) and predictions for a on |
| cbdbd13 | 2884bd1 | pod/run_mi300x3_floor.sh: stop waiting if the s4 chain's tmux session is gone |
| cd2e83a | e5c84dd | gtx1050ti: predictions before the first GPU run of the WeightLab/dfloat11 clone (kernel al |
| d0eb81b | 4ba9070 | e2e_dfloat11: --modes, to run one kernel alone (e.g. under compute-sanitizer) |
| d1483c0 | c282078 | Predictions S1-S3 for run 7: cpu_offload_blocks sweep (24, 18, 12, 6, 3) on the 1050 Ti wi |
| d22db6e | 2b6a321 | Positive control for the non-default-stream check failed: no race inside the forward even  |
| d2d1c0b | d7423bd | find_faulting_module.py: room after each gaps array; --pad for the official kernel |
| d5f1b68 | fe44df9 | Adapter timing on an A40: the launch call explains at most about 15% of the Qwen3-0.6B gap |
| d6985ba | 44e8124 | DFloat11 fix: first GPU run results, mutants, stage-2 GPU check and predictions |
| da62fe6 | da42fce | pod/ncu_gtx1050ti.sh: the path scrub uses $HOME instead of a literal home directory (NORMS |
| db22451 | 07b6108 | mi300x3: DF11 table bits (10 bits 1.16x the default 11 on Qwen3-8B, bit for bit) and memor |
| dc67655 | 44a0050 | Release load and end-to-end tables rerun with the final fix (0b1bfc5), MoE models added |
| dd9156c | 11e69d1 | Whole forward on a non-default stream (issue #44, second case): no race before or after th |
| e0ebb5c | (dropped) | pr43 CLAIMS: the fail-loud change refuses Lumina-Image-2.0 in ComfyUI-DFloat11-Extended (n |
| e111a8f | 1eaad9a | Which official DF11 releases load in transformers 4.57/5.17; rename kernels.py |
| e586b71 | 1f9be4e | Use the new decoder inside the official dfloat11 package |
| e67bd32 | 8bafbf1 | gtx1050ti_comfyui run 10 (2026-10-27): automatic split on Anima, 22 of 36 units whole, DF1 |
| e819c68 | d1fac3c | bf16_token.py: time per token of the plain BF16 model, measured as e2e_dfloat11.py does |
| e8f1cac | f5ef6bf | gtx1050ti_comfyui: predictions before the ComfyUI run (DF11 official/v2 and idx8 against a |
| eb446dc | 921c0ee | gtx1050ti: first GPU run of the WeightLab/dfloat11 clone (exact, kernel 1.90x, per token s |
| f26456d | 98f0d63 | df11-new-decoders: a faster decoder for standard DF11 files (CPU-verified, not yet run on  |
| f26e8da | f5b349f | gtx1050ti_comfyui run 10c (2026-10-27): Anima passes with the automatic split (22 of 36 un |
| f3dd402 | 467bf1d | results/ryzen5500u_gfx90c: DF11 fused v1-3 on gfx90c without torch, 28/28 units |
| f42c68a | 223e98a | Predictions for tonight's GPU run, before the run |
| f6f2050 | 68eb1f9 | SPEED_ACROSS_GPUS: status line |
| f6f5f1b | ad2a1a5 | Fused DF11 decode + matvec: kernels, CPU reference of the row split, tests, benchmark |
| f731268 | bbd65ae | gtx1050ti_comfyui: predictions N1-N3 for a second model (Anima Turbo v1.1), before its set |
| f9ab524 | cefa2e9 | pr43 PREDICTIONS: the tally is 12 right, 3 half (fcdf998's message said 11) |
| fcdf998 | d702c73 | pr43: results of the GPU session and every review point settled (CLAIMS.md) |
| fdd901d | f8f7663 | Move everything into cuda/: the repo becomes WeightLab/df11-kernels |
| fe5b713 | 64a976e | race_probe.py and prediction K5, after the control C1 showed no race (before the probe run |

## 2026-10-28

 (2026-10-28)

On 2026-10-28 the history was rewritten to remove a local home directory (NORMS 7.3): in commit a8ef4c2,
`cuda/pod/ncu_gtx1050ti.sh` held the literal home directory of the desktop's WSL user in a `sed` path scrub; it now
reads `/home/<wsl-user>/` (the next commit, old 73feca7, replaced it with `$HOME` as before). Nothing else changed:
the final tree, every result file, and every commit message, author and date are the same. The 38 commits below got
new hashes. The docs and raw logs still cite the old ones (logs and predictions are not edited after the fact,
NORMS 1.3, 3.2): look them up here. The old history is kept outside the repository.

| old | new | subject |
|---|---|---|
| f600916 | f26e8da | gtx1050ti_comfyui run 10c (2026-10-27): Anima passes with the automatic split (22 of 36 units whole) and the fixed BF16 loader; Lumina's reference unchanged; README |
| b7b2578 | 848e3b8 | Predictions X1-X4 for run 10c: Anima with the fixed BF16 loader, and Lumina's reference unchanged |
| 83026ae | bbb6b05 | Test node BF16 loader: place weights as ComfyUI's loader does (no .to() to a CPU offload device, assign when built on meta) and raise on a weight left on meta; selftest bf16_check.py with three mutants |
| 4c67824 | e67bd32 | gtx1050ti_comfyui run 10 (2026-10-27): automatic split on Anima, 22 of 36 units whole, DF11 ran but the BF16 reference failed in the test node's loader (meta device under dynamic VRAM); Lumina with the server's cache on passes for 4 seeds (the VAE unloads the DF11 model every prompt) |
| 50b6a25 | afd5108 | Predictions V1-V4 and W1-W3 for run 10: the automatic split on Anima (10a) and with ComfyUI's cache on (10b) |
| 95b337a | 6f6d67a | comfyui_test.py --seeds (a plan for a server with its cache on: DF11 per seed against the BF16 image of the same seed); selftest image_server.py and its mutants; run script CACHE and SEEDS |
| 5e2c3a4 | 33169c0 | gtx1050ti_comfyui run 9 (2026-10-27): the test node's automatic split keeps 16 of 30 Lumina units whole, both prompts equal the reference; README: why too few offloaded units fail, and the auto mode |
| d67e579 | 80d37cf | Predictions U1-U4 for run 9: the test node's automatic split on the 1050 Ti with Lumina |
| fbceb3f | 7aefaa0 | Test node: cpu_offload_blocks -1 (auto) splits whole and offloaded units at each load from ComfyUI's budget less the missing decode buffer, reporting the all-whole size first; selftest auto_check.py, 11 checks, 8 mutants |
| 70e1eab | b6b8090 | gtx1050ti_comfyui run 8 (2026-10-27): a prompt runs exactly when ComfyUI's budget exceeds the DF11 model_size (full load); otherwise no unit moves to the GPU; the decode buffer kept after prompt 1 lowers the budget of prompt 2 (T3 wrong: 116.4 MB per unit) |
| 5352d21 | 0b7c96f | Predictions T1-T5 for run 8: why too few offloaded units leave the DF11 model on the CPU |
| 943e06f | a88cd5a | Test node: memory log of the DF11 model patcher (budget, model_size, full load, units on CUDA) and the model's size split; selftest memlog_check.py with three mutants |
| a34e2b6 | 182dd7c | SESSION: S1 count corrected (5 completed prompts); README: dynamic VRAM and cpu_offload_blocks results |
| 6d8dca1 | 7ec29dd | gtx1050ti_comfyui run 7 (2026-10-27): cpu_offload_blocks sweep on Lumina; 18 offloaded (12 units whole on the GPU) is the most that fits reliably, 5% faster than all offloaded; too few offloaded leaves the model on the CPU (refused), not out of memory |
| e443089 | d1483c0 | Predictions S1-S3 for run 7: cpu_offload_blocks sweep (24, 18, 12, 6, 3) on the 1050 Ti with Lumina |
| 6d8e700 | 0ea600d | gtx1050ti_comfyui run 6 (2026-10-27): with ComfyUI's dynamic VRAM, DF11 needs the node's cpu_offload (6a: units left on the CPU, refused; 6b: pass); the reference changed with the text encoder's device (R2 wrong) |
| e609473 | 6a8c829 | Run script DYN (dynamic VRAM left on) and BLOCKS; comfyui_test.py --offload-blocks; test node passes cpu_offload_blocks; selftest row |
| 305aab6 | 5e757b0 | Predictions R1-R4 for run 6: ComfyUI's dynamic VRAM (its default) with the DF11 node, cpu_offload off and on |
| 12e305e | 8ba1652 | gtx1050ti_comfyui run 5 (2026-10-27): the clone with the device check passes as run 3c in ComfyUI (Q1, except a guard-line count that was not a unit count; corrected) and gives Qwen3-0.6B's tokens of 2026-10-26 (Q2) |
| 6f9e634 | 32162d0 | Predictions Q1-Q2 for run 5: the clone with the device check on the paths that must work (ComfyUI with cpu_offload; Qwen3-0.6B through transformers) |
| 0ab410d | 1819598 | gtx1050ti_comfyui run 4 (2026-10-27): the official dfloat11 0.5.0 in mingyi456's node without cpu_offload hits the same illegal memory access as run 2 (P1 right); the clone at 7f8a8ac refuses the CPU unit with a RuntimeError and ComfyUI runs the next prompt (P2 right) |
| 3ad0aaa | b3e3cc2 | comfyui_test.py --extended: case df11_extended through mingyi456's DFloat11ModelLoaderAdvanced, unwrapped; run script EXT; selftest rows |
| da2f7a1 | 63b44b5 | Predictions P1-P2 for run 4 (ComfyUI, 1050 Ti): the official dfloat11 0.5.0 in mingyi456's node without cpu_offload, and the clone's device check |
| d3dccc3 | c54a85b | gtx1050ti_comfyui: DF11 (official, v2) and idx8 inside ComfyUI give the BF16 reference image pixel for pixel on Lumina-Image-2.0 and Anima Turbo v1.1 (cpu_offload on); run 2's illegal memory access traced to units left on the CPU; kernels alone exact on Lumina's units (1.82x); Anima DF11 file equals mingyi456's release; SESSION.md with the prediction tally; README |
| 2d8880a | 60f8cb6 | comfyui: a second model, Anima (driver --model anima, run script MODEL, pod/setup_anima_gtx1050ti.sh); the BF16 reference loader removes the checkpoint's key prefix as ComfyUI's loader does |
| e5315d8 | f731268 | gtx1050ti_comfyui: predictions N1-N3 for a second model (Anima Turbo v1.1), before its setup and run |
| 57fc8ca | b25c5ab | comfyui: the DF11 test node takes the Extended node's pin_memory (was always on); driver --no-pin-memory, run script NOPIN |
| ebc2d5f | c389bf1 | gtx1050ti_comfyui: predictions for run 3c (run 3b with the node's pin_memory off), before it |
| 8153752 | 53a867d | comfyui: the driver stops after a CUDA error and takes --cases; a device guard in the DF11 test node (logs each unit's devices, refuses a unit off the GPU); pod/lumina_kernels_gtx1050ti.sh (the kernels alone on Lumina's files); local checks and mutants in comfyui/selftest |
| 1357435 | b63b888 | gtx1050ti_comfyui: run 2 (BF16 ran; DF11 official illegal memory access, a unit on the CPU in the log); predictions H3, K1, K2 and for run 3b, before those runs |
| 81ad3c2 | e0ebb5c | pr43 CLAIMS: the fail-loud change refuses Lumina-Image-2.0 in ComfyUI-DFloat11-Extended (norm_final.weight); the corrected rule on the clone's branch idx8 |
| 083eeed | 4e5add0 | gtx1050ti_comfyui: note on run 1's two failures before run 2; run script: --disable-pinned-memory, per-run file names |
| 9d193dd | 044a1bb | pod/run_comfyui_gtx1050ti.sh: the clone's idx8 check, then ComfyUI with the clone as dfloat11 and comfyui_test.py |
| 1493e4e | 7543bd4 | pod/setup_comfyui_gtx1050ti.sh: ComfyUI, the Extended node, a torch 2.14.1 venv, Lumina-Image-2.0 and its DF11/idx8 files on the desktop |
| b953cf8 | 4676a8e | check_idx8_clone.py (the clone's idx8 decoder against the source, with a mutant); comfyui/: test nodes (BF16 reference loader on the DF11 loader's dtype path, DF11 loader with a decoder choice) and comfyui_test.py (adapted from df11pack's ComfyUI load test) |
| a32a732 | e8f1cac | gtx1050ti_comfyui: predictions before the ComfyUI run (DF11 official/v2 and idx8 against a BF16 reference, Lumina-Image-2.0) and the clone's idx8 decoder check |
| 73feca7 | da62fe6 | pod/ncu_gtx1050ti.sh: the path scrub uses $HOME instead of a literal home directory (NORMS 7.3); the run used the literal form |
| a8ef4c2 | eb446dc | gtx1050ti: first GPU run of the WeightLab/dfloat11 clone (exact, kernel 1.90x, per token set by the host), prediction tally, ncu not possible on Pascal; SPEED_ACROSS_GPUS.md: why the ratio differs between GPUs (H1, evidence, what is open); README status and Tested on |
