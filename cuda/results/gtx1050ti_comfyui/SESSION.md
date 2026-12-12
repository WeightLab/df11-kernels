# ComfyUI on the author's desktop, GTX 1050 Ti, 2026-10-26

DF11 (official kernel and v2) and idx8 inside ComfyUI, through mingyi456/ComfyUI-DFloat11-Extended (6bb020e) with the
WeightLab/dfloat11 clone (branch idx8, 3a80524) as the `dfloat11` package. Machine as in `../gtx1050ti/SESSION.md`:
GTX 1050 Ti (compute capability 6.1, 4 GiB), driver 560.94, WSL2, 23 GiB of RAM in WSL; ComfyUI cdf272f3
(2026-10-26), torch 2.14.1+cu126, cupy-cuda12x 14.2.0 (`pip_freeze_comfyui.txt`). Own hardware, no cost. Predictions:
`PREDICTIONS.md`, each part committed before its runs. Times in the GPU monitor files are local time (UTC+1); the
logs use UTC.

Models (sha256 in `models_sha256.txt`, `models_sha256_anima.txt`):

- Lumina-Image-2.0, Comfy-Org/Lumina_Image_2.0_Repackaged at 5b072540 (2.60 billion weights in 30 DF11 units);
  df11pack 0.1.2 wrote the DF11 file, with the sha256 of mingyi456's release (mingyi456/Lumina-Image-2.0-DF11-ComfyUI
  at f1f19eff, `lumina_2_model_bf16-DF11.safetensors`, cf33f6d2...98d2), and the idx8 file.
- Anima Turbo v1.1, circlestone-labs/Anima at f973fc41; df11pack's DF11 file has the sha256 of mingyi456's release of
  the same file (mingyi456/Anima-DF11-ComfyUI at d8a6090f, `anima-turbo-v1.1-DF11.safetensors`, 54d1972a...5c26),
  and an idx8 file. Both release hashes read from the Hugging Face API on 2026-10-26 (LFS sha256), full hash compared.

Workflows (`../../comfyui/comfyui_test.py`): 512 x 512, 8 steps, euler, seed 20260929 (another seed once); Lumina CFG 4,
Anima CFG 1. Each run: the BF16 reference (`WeightLabBF16Loader`), DF11 official, DF11 v2, idx8, each twice, and the
reference with another seed. Images compared pixel for pixel.

## Runs, in order (UTC)

| run | when | settings | outcome |
|---|---|---|---|
| A1 | 15:08 | `check_idx8_clone.py` on Qwen3-0.6B | 28/28 bit for bit, mutant 0/28, 52.47 ms |
| 1 | 15:09-15:17 | cpu_offload off | every prompt failed: BF16 "out of memory" after 297 "Pin error"; DF11/idx8 refused by the clone's loader (`norm_final.weight`) |
| 2 | 15:25-21:26 | `--disable-pinned-memory`, loader fix (clone 3a80524) | BF16 ran; DF11 official: illegal memory access; ComfyUI's worker died, the other 7 prompts waited out 3600 s each; stopped by hand (test exit 143) |
| kernels | 21:50-21:53 | `pod/lumina_kernels_gtx1050ti.sh`, outside ComfyUI | all 30 Lumina units bit for bit, official, v2 and idx8 |
| 3a | 21:53-21:56 | DF11 official only, cpu_offload off, device guard | guard refused: every tensor of the unit on the CPU |
| 3b | 21:56-22:00 | cpu_offload on, pin_memory on | BF16 ran; DF11 load failed, "out of memory" in `pin_memory()` |
| 3c | 22:02-22:23 | cpu_offload on, pin_memory off | **pass**: 7/7 images equal the reference |
| anima1 | 22:23-22:45 | Anima setup (to 22:37), then as 3c | **pass**: 7/7 images equal the reference |
| 4a | 2026-10-27 11:15-11:20 | official `dfloat11` 0.5.0 (PyPI), mingyi456's node directly, cpu_offload off | DF11: illegal memory access, as run 2 |
| 4b | 11:20-11:24 | the clone at 7f8a8ac (device check), otherwise as 4a | DF11: the clone's RuntimeError, no CUDA error; the next prompt ran |
| 5a | 12:53-13:15 | the clone at 6f3d820 (device check), otherwise as 3c | **pass**: 7/7 images equal the reference |
| 5b | 13:15-13:18 | `e2e_clone.py`, Qwen3-0.6B, clone 6f3d820 | same tokens as 2026-10-26, 28/28 modules, mutant 0/28 |
| 6a | 2026-10-27 | ComfyUI's dynamic VRAM on (its default), cpu_offload off | DF11/idx8: every unit on the CPU, refused by the test node's guard; no CUDA error |
| 6b | 2026-10-27 | dynamic VRAM on, cpu_offload on, pin_memory off | **pass**: 7/7 images equal this run's reference |
| 7 | 2026-10-27 | as 6b, DF11 v2 only, cpu_offload_blocks 24, 18, 12, 6, 3 | 24 and 18: both prompts equal the reference; 12: the first; 6 and 3: none (units left on the CPU, refused) |
| 8 | 2026-10-27 | as 7 at cpu_offload_blocks 18, 12, 6, with the test node's memory log | as run 7 at each N; a prompt runs exactly when ComfyUI makes the DF11 load full |
| 9 | 2026-10-27 | as 8 with the test node's automatic split (cpu_offload_blocks -1) | **pass**: both prompts equal the reference, 16 of 30 units whole each time |
| 10a | 2026-10-27 | Anima, as 9 (automatic split) | DF11: 22 of 36 units whole, both prompts ran, same image; the BF16 reference failed in the test node's BF16 loader ("Cannot copy out of meta tensor"), so nothing compared |
| 10b | 2026-10-27 | Lumina, as 9 with the server's cache on, `--seeds` (4 seeds) | **pass**: 4 of 4 DF11 images equal the BF16 image of their seed |
| 10c | 2026-10-27 | Anima as 10a with the BF16 loader fixed; then Lumina's BF16 reference alone | **pass**: Anima's 2 DF11 images equal the BF16 reference, other seed differs; Lumina's reference unchanged (97eaa04d...) |

## Results (measured)

ComfyUI, run 3c (Lumina, `comfyui_test_run3c.json`) and anima1 (`comfyui_test_anima1.json`): every DF11 and idx8
image, first run and repeat, has the pixel hash of the BF16 reference (0 pixels differ); the other seed differs in
262,137 of 262,144 pixels in both; the sampler executed in every prompt. The device guard logged 179 (Lumina) and 216
(Anima) decoded units, all with tables on `cuda:0` and the two streams offloaded; no error in either server log.
(Corrected 2026-10-27: 179 and 216 are the guard's log lines, not distinct units. The guard keys a unit by `id()`,
and a unit of a reloaded model can get the address of a freed one from the previous load, so it is not logged
again: each of run 3c's six DF11/idx8 loads logged 29 or 30 of Lumina's 30 units.)

Sampler time for 8 steps (tqdm totals in `comfyui_server_*.log`, whole seconds):

| | BF16 | DF11 official | DF11 v2 | idx8 |
|---|---|---|---|---|
| Lumina, first / repeat | 81 / 81 | 106 / 89 | 85 / 88 | 103 / 91 |
| Anima, first / repeat | 32 / 32 | 33 / 33 | 29 / 32 | 33 / 32 |

Kernels alone on Lumina's units (CUDA_LAUNCH_BLOCKING=1, SM clock 1657-1708 MHz, `bench_lumina.json`,
`check_idx8_clone_lumina.json`), summed over 30 units, median of 20 per unit: official 318.98 ms, v2 (11 bits)
175.33 ms (official / v2 = 1.82), idx8 240.56 ms; all bit for bit against the BF16 file; the idx8 minlen mutant
differs on all 30 units.

Run 4 (2026-10-27; `comfyui_test_run4a.json`, `comfyui_test_run4b.json`, server logs of the same names), Lumina,
case df11_extended (mingyi456's DFloat11ModelLoaderAdvanced, no test-node wrapper), cpu_offload off, between the
reference and the other seed:

- 4a, `dfloat11` 0.5.0 from PyPI (wheel sha256 85e83fbeeb086549..., `run.log`; installed alone, first on PYTHONPATH,
  no other `dfloat11` in the venv): the model loaded ("Cannot find module path for norm_final.weight", once), then
  the first sampler step logged "Allocated 77856768 bf16 on device cpu" and failed with "CUDA error: an illegal
  memory access was encountered" (torch.AcceleratorError in KSampler). The driver stopped; ref_other_seed not run.
- 4b, the clone at 7f8a8ac: the model loaded (`norm_final.weight` reported as unused), and the first decode raised
  "RuntimeError: DFloat11 unit not on one CUDA device: luts cpu, encoded_exponent cpu, sign_mantissa cpu,
  output_positions cpu, gaps cpu. ..."; no "CUDA error" in the server log. ref_other_seed ran after it, with the
  pixel hash of run 3c's other seed (81440915...), different from the reference's (c50fc89a..., also in 4a and 4b).

Run 5 (2026-10-27), the clone with the device check on the paths that must work:

- 5a (`comfyui_test_run5.json`): pass; all 7 DF11 and idx8 images and repeats with the reference's pixel hash
  (c50fc89a...), the other seed with run 3c's (81440915...); no "not on one CUDA device" in the server log; the guard
  logged 175 lines, all with tables on `cuda:0` (28 to 30 per load, as explained above).
- 5b (`e2e_clone_qwen3-0.6b_run5.json`): same 128 tokens with official and v2, equal to those of 2026-10-26 for both;
  28/28 modules the same bits, mutant 0/28; 89.08 ms per token official, 83.20 v2 (2026-10-26: 88.49 and 81.55;
  +0.7% and +2.0%). Peak GPU memory 1.108 GB.

Run 6 (2026-10-27, `comfyui_test_run6a.json`, `comfyui_test_run6b.json`), ComfyUI's dynamic VRAM left on (runs 1-5
had `--disable-dynamic-vram`); the server logs "DynamicVRAM support detected and enabled" (comfy-aimdo 0.6.0):

- The reference changed: pixel hash 97eaa04d... in 6a and 6b (run 3c: c50fc89a...), and the other seed 0b1cdbb6...
  (3c: 81440915...). The logs show one difference before sampling: the Gemma text encoder ran on the CPU in run 3c
  ("CLIP/text encoder model load device: cpu") and on `cuda:0` here. Hypothesis: the conditioning differs in its last
  bits between the two devices, and so does every image; the diffusion model's own load is the same ("loaded
  partially", about 1.98 GB on the GPU).
- 6a, cpu_offload off: Extended's loader, with dynamic VRAM, leaves every DF11 unit on the CPU; the test node's guard
  refused the 6 DF11/idx8 prompts before the clone's own check could ("[weightlab] DFloat11 unit not on a CUDA
  device", 6 times); no CUDA error; the 3 BF16 prompts ran.
- 6b, cpu_offload on: pass; DF11 official, v2 and idx8, first run and repeat, equal this run's reference; the other
  seed differs. Prompt seconds: ref 94.8, official 114.0 / 95.3, v2 94.0 / 91.5, idx8 140.2 / 123.2.

Run 7 (2026-10-27, `comfyui_test_run7_b<N>.json`, server logs and GPU monitors of the same names): as 6b, DF11 v2
only, two prompts per N, the node's cpu_offload_blocks N (N units offloaded, the other 30 - N whole on the GPU).
Sampler time is tqdm's total for 8 steps (whole seconds); 6b is N = all.

| N offloaded | units whole on the GPU | prompt 1 | prompt 2 | sampler s (1 / 2) | peak GPU memory MiB |
|---|---|---|---|---|---|
| all (6b) | 0 | equal | equal | 84 / 84 | 3733 (whole run 6b) |
| 24 | 6 | equal | equal | 84 / 82 | 3642 |
| 18 | 12 | equal | equal | 80 / 80 | 3721 |
| 12 | 18 | equal | refused | 79 / - | 3407 |
| 6 | 24 | refused | refused | - | 3407 |
| 3 | 27 | refused | refused | - | 3279 |

"equal": the reference's pixel hash (97eaa04d...); "refused": the test node's guard found the DF11 units entirely on
the CPU (`luts` on the CPU) and raised before any launch, as in 6a; no "out of memory" and no CUDA error in any log.
When the units that stay whole do not fit, the model is not loaded to the GPU at all (as without cpu_offload), rather
than failing for memory. N = 12 fitted once and not after the first prompt (hypothesis: memory held after the first
prompt changed ComfyUI's estimate). Keeping 12 units whole on the GPU (N = 18) saved 4 s of 84 per prompt (about
5%).

Run 8 (2026-10-27, `comfyui_test_run8_b<N>.json`, server logs of the same names, lines `[weightlab] mem`; test node
943e06f, df11-kernels 5352d21): run 7 repeated at N = 18, 12, 6 with the node's memory log. All numbers in bytes,
measured.

| N offloaded | model_size | prompt | budget (used + extra) | full load | units' tables on CUDA | outcome |
|---|---|---|---|---|---|---|
| 18 | 1,489,082,316 | 1 | 1,668,927,755 | yes | 30 of 30 | equal, sampler 80 s |
| 18 | | 2 | 1,827,787,019 | yes | 30 of 30 | equal, 83 s |
| 12 | 2,187,332,843 | 1 | 2,206,282,507 | yes | 30 of 30 | equal, 79 s |
| 12 | | 2 | 2,029,597,451 | no | 0 of 30 | refused |
| 6 | 2,883,532,103 | 1 | 2,206,282,507 | no | 0 of 30 | refused |
| 6 | | 2 | 2,197,185,239 | no | 0 of 30 | refused |

- The mechanism: ComfyUI's budget is the free memory less a fixed 1,278,423,860 (0.8 GiB + 400 MiB,
  `minimum_inference_memory`; the difference free - extra in all six calls). When `used + extra` exceeds model_size,
  the load is full and every unit goes to the GPU; otherwise Extended's partial load moves none of the units (they
  sit in modules its `_load_list` skips), the model stays on the CPU and the clone's check refuses it.
- model_size is the other weights (18,573,344), the rest of the unit modules (69,672,348) and the streams of the
  units kept whole: 116.4-116.7 MB per whole unit on average (1,400,836,624 for 12, 2,099,087,151 for 18,
  2,795,286,411 for 24).
- N = 12: prompt 1 fitted by 18,949,664 bytes. Before prompt 2 the free memory was 176,685,056 lower, about the
  clone's decode buffer (87,293,952 bf16 = 174,587,904 bytes, the largest unit, logged "Allocated" in prompt 1),
  which `TensorManager` keeps between prompts (hypothesis for the cause: the drop exceeds it by exactly 2,097,152, 2 MiB).
  So the first prompt is budgeted without the buffer and later ones with it.
- Peak GPU memory (nvidia-smi, 2 s samples): 3466 MiB (N = 18), 3756 (12), 3531 (6).

Run 9 (2026-10-27, `comfyui_test_run9_bauto.json`, server log of the same name; test node fbceb3f, df11-kernels
d67e579): as run 8 with cpu_offload_blocks -1. Bytes, measured.

| prompt | budget | reserve (decode buffer missing) | units whole | model_size | full load | outcome |
|---|---|---|---|---|---|---|
| 1 | 2,206,282,507 | 174,587,904 | 16 of 30 | 1,926,250,779 | yes | equal, sampler 79 s |
| 2 | 2,029,597,451 | 0 | 16 of 30 | 1,926,250,779 | yes | equal, 84 s |

- The split leaves 105,443,824 and 103,346,672 bytes of the budget unused (less than one unit's streams); prompt 1's
  budget equals run 8's at N = 12 and 6, so reporting the all-whole size first got the largest budget seen here.
- No refusal, no "out of memory", no error line in the server log. Peak GPU memory 3503 MiB (nvidia-smi, 2 s).
- Speed: 79 and 84 s against 80 and 83 s at N = 18 (run 8): no difference these whole-second, two-prompt timings
  resolve. On this GPU the gain of the automatic split is that no value has to be found by hand, not speed.

Run 10 (2026-10-27, `comfyui_test_run10a.json`, `comfyui_test_run10b.json`, server logs of the same names;
df11-kernels 50b6a25). Bytes and seconds, measured; prompt times are ComfyUI's "Prompt executed".

10a, Anima, automatic split, `--cache-none`:

| prompt | budget | reserve | units whole | model_size | full load | outcome |
|---|---|---|---|---|---|---|
| ref (BF16) | | | | | | failed in WeightLabBF16Loader: `model.to()` on a model built on the meta device |
| df11_v2 | 2,206,282,507 | 138,412,032 | 22 of 36 | 2,055,260,855 | yes | ran, 67.36 s (sampler 29 s) |
| df11_v2_again | 1,999,975,179 | 0 | 22 of 36 | 1,984,429,534 | yes | ran, same pixels (19b85679...), 33.87 s (28 s) |
| ref_other_seed (BF16) | | | | | | failed, as ref |

- Anima's units differ in size (22.3 to 96.5 MB of streams), so the same count of 22 is a different set of units in
  the two prompts (model_size 71 MB apart). Prompt 2's budget was 206,307,328 lower, more than the decode buffer
  (138,412,032).
- The BF16 failure is in the test node, not in DF11: under dynamic VRAM, ComfyUI builds Anima (not Lumina) partly on
  the meta device, and the node's loader called `.to()` where ComfyUI's own loader does not (it skips `.to()` for a
  CPU offload device and assigns the weights). Runs 1-5 had dynamic VRAM off (hypothesis: why Anima passed in
  `anima1`). Fixed after this run; the DF11 images still need a reference (run 10c).

10b, Lumina, automatic split, the server's cache on, seeds 20260929-20260932:

| prompt | loads the DF11 model | units whole | prompt s | sampler s | equals BF16 of its seed |
|---|---|---|---|---|---|
| DF11 20260929 | yes (budget 2,206,282,507, reserve 174,587,904) | 16 | 166.97 | 81 | yes (97eaa04d..., run 6's reference) |
| DF11 20260930 | yes (2,029,597,451, reserve 0) | 16 | 81.25 | 85 | yes |
| DF11 20260931 | yes (2,029,597,451) | 16 | 79.40 | 81 | yes |
| BF16 20260929-32 | | | 133.37, 79.67, 79.25, 87.39 | 83, 83, 82, 96 | (the references; all four differ) |
| DF11 20260932 | yes (2,029,597,451) | 16 | 111.36 | 83 | yes |

- With the cache on, the loader and text encoding were served from the cache, but the DF11 model was loaded again for
  every prompt: loading the VAE to decode unloads it on this GPU (each DF11 prompt logs "Requested to load
  AutoencodingEngine" and the next one an `auto:` split with nothing loaded). The reload cost no visible time:
  prompts 2 and 3 took 81.25 and 79.40 s, less than their tqdm sampler totals (85 and 81 s; why the two clocks
  disagree by up to 4 s was not identified).
- The DF11 model reloaded after the four BF16 prompts got the same 16 units.
- Peak GPU memory (nvidia-smi, 2 s): 3244 MiB (10a), 3808 MiB (10b).

Run 10c (2026-10-27, `comfyui_test_run10c_anima.json`, `comfyui_test_run10c_lumina.json`; test node 83026ae,
df11-kernels b7b2578): Anima as 10a, then Lumina's BF16 reference on its own server.

| case | pixels | prompt s | split |
|---|---|---|---|
| Anima ref (BF16) | 19b85679... | 92.14 | |
| Anima df11_v2 | 19b85679..., 0 pixels differ | 61.16 | budget 2,204,185,355, reserve 138,412,032, 22 of 36 whole, model_size 2,055,260,855 |
| Anima df11_v2_again | 19b85679..., 0 pixels differ | 33.89 | budget 1,999,975,179, reserve 0, 22 of 36, 1,984,429,534 |
| Anima ref_other_seed | ffa9c6e5..., 262,142 of 262,144 pixels differ | 33.22 | |
| Lumina ref (BF16) | 97eaa04d... (run 6's reference) | (test 210.6) | |

No error and no weight left on meta in either server log. The Lumina file's `pass` is false only because a single
case has no other seed to compare with (the driver's rule); its hash is the check.

## Predictions against the results

| prediction | result | |
|---|---|---|
| A1 bit for bit, mutant differs, time within 15% of 47.71 ms (1341 MHz) | 28/28, mutant 0/28, 52.47 ms (+10.0%) at 1303 MHz | right |
| C1 runs with the clone; offload if the model does not fit | runs only with cpu_offload (and pinning off under WSL2) | right, after runs 1-3b |
| C2 official, v2, idx8 reproduce the reference; repeats equal; other seed differs | 3c: all | right |
| C3 v2 sampler time within 5% of official | 85 vs 106 s, then 88 vs 89 s | undecided: the two runs disagree |
| H3 run 2's fault: a unit on the CPU, not the kernels | K1 and K2 below | right |
| K1 kernels alone exact on Lumina, no CUDA error; official / v2 1.6-2.1 | 30/30 each, 1.82 | right |
| K2 guard refuses a CPU unit, no illegal access | refused, all tensors on the CPU | right |
| run 3b/3c: tables on the GPU with cpu_offload, guard passes | 3c and anima1: all units on `cuda:0` | right (3c; 3b failed earlier, at pinning) |
| N1 Anima DF11 file equals mingyi456's release | same sha256 | right |
| N2 Anima as C1/C2 | all 7 equal, other seed differs | right |
| N3 Anima v2 within 5% of official | 29 vs 33 s, then 32 vs 33 s | undecided, as C3 |
| P1 official 0.5.0 in mingyi456's node, no cpu_offload: loads, then illegal memory access after "Allocated ... on device cpu" | as predicted | right |
| P2 the clone's check: RuntimeError, no CUDA error, the next prompt runs and differs from ref | as predicted | right |
| Q1 run 5a as 3c: pass, hashes as 3c, no RuntimeError; guard logs 179 units | pass, same hashes, no RuntimeError; 175 log lines | right, except the count: 179 was not a unit count (see the correction above), so that part was ill-founded |
| Q2 Qwen3-0.6B: same tokens, 28/28, mutant 0/28, tokens as 2026-10-26, ms per token within 10% | all; +0.7% and +2.0% | right |
| R1 dynamic VRAM comes up under WSL2 | "DynamicVRAM support detected and enabled" | right |
| R2 the reference keeps run 3c's hash | 97eaa04d..., not c50fc89a... | wrong: the text encoder moved from the CPU to the GPU (hypothesis for the cause, above) |
| R3 6a: DF11 images equal the reference; if not, a refusal, never an illegal access | units on the CPU, refused; no CUDA error | wrong in its main part; its fallback right |
| R4 6b as R3 | pass | right |
| S1 every completed prompt has run 6's reference hash | 5 of 5 completed prompts | right |
| S2 time falls as N falls, by at most about 10% (estimate 3-4 s of 92) | 84 to 80 s of sampler time (about 5%) | right |
| S3 24 and 18 run; smallest N that runs 12 or 18; 6 and 3 fail with out of memory | 24, 18 run; 12 once; 6 and 3 fail, by units left on the CPU, not out of memory | right on which N run; wrong on how the others fail |
| T1 a completed prompt had a full load; a refused one a partial load, with no unit's tables on CUDA | 3 of 3 and 3 of 3 | right |
| T2 full_load exactly when `used + extra > model_size` | 6 of 6 calls | right |
| T3 model_size falls 100-110 MB per offloaded unit | 116.4 MB per unit (698,250,527 for 6) | wrong: the exponent stream is about 3.9-4.0 bits per weight, not 2.3-3.3 (estimate from the per-unit total) |
| T4 N = 12: budget above model_size in prompt 1, below in prompt 2, lower in prompt 2 | as predicted (by 176,685,056 bytes) | right |
| T5 every completed prompt has the reference hash | 3 of 3 | right |
| U1 both prompts complete with the reference hash; no refusal, no out of memory | as predicted | right |
| U2 prompt 1: budget 2,206,282,507, reserve 174,587,904, 16 units whole (15-17) | exactly these | right |
| U3 prompt 2: budget about 176.7 MB lower, reserve 0, same number of units | 176,685,056 lower, 0, 16 | right |
| U4 sampler time 75-83 s per prompt | 79 and 84 s | wrong by 1 s on prompt 2 (N = 18 gave 83 s in run 8: the spread between prompts is larger than the gain) |
| V1 Anima pass | DF11 ran twice with the same pixels; no reference (BF16 loader failed) | undecided in 10a (a test-node bug); right in 10c (X2) |
| V2 budget 2,106-2,306 MB, reserve 138,412,032, model_size within 96.5 MB of budget less reserve | 2,206,282,507; 138,412,032; 12,609,620 below | right |
| V3 22 to 28 of 36 units whole | 22 | right (at the low end) |
| V4 prompt 2: reserve 0, budget lower by about the buffer, same count or one more | 0; lower by 206,307,328 (buffer 138,412,032); 22 | right except the budget drop, 67.9 MB more than the buffer (cause not identified) |
| W1 Lumina, cache on: each DF11 image equals the BF16 image of its seed; references differ; 20260929 has 97eaa04d... | 4 of 4; yes; yes | right |
| W2 the first three DF11 prompts load the model once; prompts 2 and 3 within their sampler time plus 15 s | loaded three times (the VAE unloads it); 81.25 and 79.40 s | wrong on the loading (the VAE's load was not foreseen); right on the time |
| W3 the last DF11 prompt loads the model again, 16 or 17 units whole | again, 16 | right |
| X1 the fixed loader loads Anima under dynamic VRAM, no weight on meta | as predicted | right |
| X2 both Anima DF11 images equal the reference and 10a's pixels; other seed differs | as predicted | right (and V1 with it) |
| X3 Lumina's reference keeps 97eaa04d... | as predicted | right |
| X4 20 to 24 of 36 units whole | 22 and 22 | right |

## What this says

- On this GPU (compute capability 6.1) and these two models, the clone's official kernel, its v2 decoder and its
  idx8 decoder give inside ComfyUI the same image as the BF16 weights, bit for bit at the pixel level.
- The failures were not in the kernels. On a 4 GiB GPU, without the node's cpu_offload, ComfyUI kept the DF11 model
  on the CPU, and the clone launched the GPU kernel with host pointers (illegal memory access, run 2). The official
  `dfloat11` 0.5.0 does the same in mingyi456's node (run 4a): the fault is in the shared decode path, not in the
  clone's changes. ~~The clone does not check the device of a unit before the launch; our test node now does
  (`comfyui/weightlab_nodes`).~~ Since 2026-10-27 the clone checks it and raises a RuntimeError that ComfyUI survives
  (run 4b). Under WSL2,
  memory pinning fails and CUDA reports it as "out of memory" (runs 1 and 3b).
- Sampler time: these runs cannot separate the decoders. With cpu_offload, every step copies the compressed streams
  from host memory, and the first DF11 run after a load is slower than its repeat; whole-second totals of two runs do
  not resolve a few percent.
- idx8 is slower than v2 here as a kernel (240.56 vs 175.33 ms), as on Qwen3-0.6B ([idx8-kernels `cuda/results/gtx1050ti/SESSION.md`](https://github.com/WeightLab/idx8-kernels/blob/main/cuda/results/gtx1050ti/SESSION.md)).

Scripts as they ran: `pod/setup_comfyui_gtx1050ti.sh`, `pod/setup_anima_gtx1050ti.sh`, `pod/run_comfyui_gtx1050ti.sh`
(variables in `run.log`'s start lines), `pod/lumina_kernels_gtx1050ti.sh`; the outer logs in `outer_logs/`.
