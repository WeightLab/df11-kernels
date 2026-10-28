# Rewritten commit hashes (2026-10-28)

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
