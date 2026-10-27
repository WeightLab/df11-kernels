# Predictions before the ComfyUI run on the GTX 1050 Ti (author's desktop)

Written 2026-10-26, before any of these runs; committed before them. Same desktop as `../gtx1050ti/` (GTX 1050 Ti,
compute capability 6.1, 4 GiB, WSL2, 23 GiB of RAM in WSL). Code: the WeightLab/dfloat11 clone at its branch idx8
(the v2 decoder and an idx8 decoder, `dfloat11/decoder_idx8.py`, from idx8-kernels' decode_idx8_v4s3 at 256
threads) in place of the `dfloat11` package; ComfyUI master and mingyi456/ComfyUI-DFloat11-Extended (6bb020e) as
cloned on the day; `comfyui/weightlab_nodes` and `comfyui/comfyui_test.py` of this repository. Model:
Comfy-Org/Lumina_Image_2.0_Repackaged at 5b072540ef86570fecb8249c505f23d5bdeb88cd (diffusion model, Gemma 2 2B text
encoder, VAE), compressed by df11pack to DF11 (`--arch lumina2-comfyui`) and to idx8 (`--index idx8 --idx8-block
64`). Workflow: one prompt, 512 x 512, 8 steps, euler, cfg 4, seed 20260929 (another seed once).

- A1. `check_idx8_clone.py` on Qwen3-0.6B (the idx8 files of `../../../../idx8-kernels/cuda/results/gtx1050ti/`):
  every unit bit for bit against the source through the clone's prepare_unit/decode_unit; the minlen mutant differs
  on every unit; the total time within 15% of idx8-kernels' v4 at 256 threads measured at the same SM clock (47.71 ms
  at 1341 MHz).
- C1. ComfyUI with the Extended node runs on this GPU with the clone in place of `dfloat11`. Hypothesis: the DF11
  model (about 3.6 GB) may not fit in 4 GiB next to the activations; then the run is repeated with the node's
  cpu_offload, and that is recorded.
- C2. The reference image (BF16 weights through WeightLabBF16Loader) is reproduced pixel for pixel by: DF11 with the
  official kernel, DF11 with v2, and idx8; every repeat equals its first run; the other seed differs.
- C3. Sampler time per image with DF11 v2 within 5% of the official kernel's: per step the decode of the 2.6 billion
  weights (about 0.34 s with the official kernel, scaled from Qwen3-0.6B's 56.63 ms per 440 million weights, an
  estimate) is small against the transformer's compute (about 10 s per step at about 1.1 TFLOP/s of BF16, an
  estimate), so the faster kernel cannot show here.

## Added 2026-10-26, after run 1 (15:09-15:17 UTC), before run 2

Run 1 failed in every prompt, for two reasons (`run.log`, `comfyui_server_run1.log`):

- BF16 reference: "CUDA error: out of memory" in the sampler, after 297 "Pin error." warnings. Hypothesis: WSL2
  refuses ComfyUI's pinning of host memory, and CUDA reports that as out of memory; not a real lack of GPU memory.
  Run 2 starts the server with `--disable-pinned-memory`. If the error remains, the hypothesis is wrong.
- DF11 and idx8: the clone refused to load ("no module 'norm_final' in the model"): Lumina's checkpoint holds
  `norm_final.weight`, which ComfyUI's NextDiT does not have (ComfyUI's own load reports it as "unet unexpected" and
  ignores it). The clone's fail-instead-of-partial-load rule counted it as a problem although no model weight was
  left unloaded. On branch idx8 (not main), a tensor without a module is now an error only when some model weight is
  also left unloaded, or when it belongs to a DFloat11 unit (tests/test_unexpected.py, mutants U1-U4).

The predictions above stand as written for run 2. A1 was measured in run 1 (`check_idx8_clone.log`).

## Added 2026-10-26, after run 2 (15:25-21:26 UTC), before the kernel check and run 3

Run 2 (`comfyui_server_run2.log`, `comfyui_test_run2.log`): the BF16 reference ran (204.3 s), so the pinning
hypothesis above held. DF11 with the official kernel failed in the first sampler step with "CUDA error: an illegal
memory access was encountered"; ComfyUI's worker thread died with it, and every later prompt waited out the 3600 s
deadline (the driver now stops after a CUDA error). Just before the error the server log shows "Allocated 77856768
bf16 on device cpu": the clone's decode hook found the unit's `luts` on the CPU and allocated its output there.

- H3 (hypothesis). Run 2's fault is not in the kernels: ComfyUI left the DF11 model's units (at least one) on the CPU
  (it loads a model that does not fit partially; the BF16 model was loaded 2006 MB on the GPU, 2972 MB offloaded),
  and the hook launched a GPU kernel with host pointers. Checks:
  - K1. Outside ComfyUI (`pod/lumina_kernels_gtx1050ti.sh`, CUDA_LAUNCH_BLOCKING=1): the official kernel and v2
    (11 bits) decode all 30 units of the Lumina DF11 file bit for bit against the BF16 file, with no CUDA error; the
    idx8 kernel all 30 units of the idx8 file, and its minlen mutant differs on every unit. Official / v2 between
    1.6 and 2.1 (1.90 on Qwen3-0.6B, `../gtx1050ti/SESSION.md`).
  - K2. Run 3a, DF11 official alone, cpu_offload off, with the device guard of `comfyui/weightlab_nodes`: the guard
    refuses a unit whose `luts` are on the CPU, and no illegal memory access happens. H3 is refuted if the guard
    passes every unit and the illegal memory access recurs.
- Run 3b, every case with the node's cpu_offload (the README's setting for small GPUs): C1-C3 as written above.
  Hypothesis: with cpu_offload the units' `luts` are on the GPU and only the streams are copied in per unit, so the
  guard passes and no CUDA error happens. If the guard refuses here too, the node's model placement on this GPU is
  the problem, not the kernels, and that is recorded as the result.

## Added 2026-10-26, after the kernel check and runs 3a and 3b (21:41-22:00 UTC), before run 3c

Outcomes are written in SESSION.md; in short: K1 and K2 as predicted; run 3b failed while loading, "CUDA error: out
of memory" in `pin_memory()` of the clone's offload path, because our test node passed the Extended node's
pin_memory=True (our choice, not the node's default behaviour hidden from us); the BF16 reference ran first and equals
run 2's image (same pixel hash). Run 3c is run 3b with the node's pin_memory off (`NOPIN=1`). The prediction written
for run 3b applies to run 3c unchanged; besides, the loader's progress line must not say "memory pinned" (the option
has its effect).

## Added 2026-10-26, during run 3c, before the Anima setup and run (a second model, at the author's request)

Model: Anima Turbo v1.1 (circlestone-labs/Anima at f973fc41ec7545364ac9776c2440285f43ff2a30,
`split_files/diffusion_models/anima-turbo-v1.1.safetensors`, 4.18 GB; text encoder qwen_3_06b_base, VAE
qwen_image_vae), a Cosmos-based model with an LLM adapter, so units of another architecture than Lumina's. Compressed
by df11pack (`--arch anima-comfyui`, and `--index idx8 --idx8-block 64`; `pod/setup_anima_gtx1050ti.sh`). Workflow
(`comfyui_test.py --model anima`): 512 x 512, 8 steps, euler, CFG 1 (the card's Turbo settings), AuraFlow shift 3 and
CLIP type of mingyi456's Anima workflow, seed 20260929. Run as run 3c: cpu_offload on, pin_memory off.

- N1. The DF11 file df11pack writes has the sha256 of mingyi456's release of the same file
  (`anima-turbo-v1.1-DF11.safetensors`, LFS sha256 starting 54d1972a090c2f8b), as Lumina's did.
- N2. C1 and C2 as written for Lumina: the BF16 reference runs; DF11 with the official kernel, DF11 with v2 and idx8
  reproduce it pixel for pixel; repeats equal their first run; the other seed differs; the device guard passes every
  unit.
- N3. Sampler time of DF11 v2 within 5% of the official kernel's (as C3).

## Added 2026-10-27, before run 4 (the official `dfloat11` package, and the clone's device check)

Run 2's illegal memory access came from the clone's `_decode_unit`, which LeanModels' `dfloat11` 0.5.0 shares: the
output buffer is allocated on `module.luts.device` and the kernel launched without checking that device. The clone
(WeightLab/dfloat11 7f8a8ac, main, 2026-10-27) now checks it (`_check_on_gpu`, tests/test_device.py, CPU only so far).
Run 4 goes through mingyi456's own DFloat11ModelLoaderAdvanced (`comfyui_test.py --extended`, case df11_extended; no
test-node wrapper, no guard), Lumina-Image-2.0, cpu_offload off, `--disable-pinned-memory`, cases ref, df11_extended,
ref_other_seed.

- P1. Run 4a, the official package: `dfloat11` 0.5.0 from PyPI (wheel sha256 85e83fbeeb086549..., installed alone
  into a folder put first on PYTHONPATH). It loads Lumina's DF11 file (0.5.0 prints "Cannot find module path" for
  `norm_final.weight` and goes on), then df11_extended fails in the first sampler step with a CUDA error (an illegal
  memory access, as run 2), after an "Allocated ... bf16 on device cpu" line; the driver stops there. If it runs to an
  image instead, 0.5.0 places the model differently from the clone in this node, and run 2's cause is the clone's
  alone.
- P2. Run 4b, the clone at 7f8a8ac: df11_extended fails with the clone's RuntimeError ("DFloat11 unit not on one
  CUDA device", `luts cpu`), with no CUDA error in the server log; the worker survives, so ref_other_seed runs after it
  and its image differs from ref's.

## Added 2026-10-27, after run 4, before run 5 (the clone with the device check, on the path that must work)

Run 4b exercised only the refusal. Run 5 repeats on the GPU what passed before the check, with the clone at 6f3d820
(main; the code of 7f8a8ac plus a CHANGELOG line):

- Q1. Run 5a, as run 3c (Lumina, cpu_offload on, pin_memory off, all 9 cases): pass, every DF11 and idx8 image and
  repeat with the reference's pixel hash (c50fc89a...); the other seed with run 3c's (81440915...); no RuntimeError
  from `_check_on_gpu`; the test node's guard logs 179 units, all tables on `cuda:0`.
- Q2. Run 5b, `e2e_clone.py` on Qwen3-0.6B (the files of `../gtx1050ti/`, transformers through `from_pretrained`,
  no offload): same tokens with official and v2, 28/28 modules the same bits, mutant 0/28; the 128 generated tokens
  equal those of 2026-10-26 (`../gtx1050ti/e2e_clone_qwen3-0.6b.json`); ms per token within 10% of that run's
  (88.49 official, 81.55 v2): the check adds a few Python attribute reads per unit, small against about 3 ms per
  unit of decode and matmul at this size (an estimate).

## Added 2026-10-27, after run 5, before run 6 (ComfyUI's dynamic VRAM, its default)

Runs 1-5 started ComfyUI with `--disable-dynamic-vram`. Without it, ComfyUI (cdf272f3) uses comfy-aimdo (0.6.0
installed) to place weights on demand, and Extended's loader then builds the model with its `custom_ops`
(`dynamic_vram_compatibility`, the value our test node passes) and does not move it to the offload device first.
This is the setting most users of the node meet. Run 6: Lumina, all 9 cases, clone 6f3d820, `--disable-pinned-memory`
kept (WSL2); 6a with cpu_offload off, 6b with cpu_offload on and pin_memory off.

- R1. Dynamic VRAM comes up under WSL2: the server log has no "No working comfy-aimdo install detected" and no
  "Dynamic vram disabled" line.
- R2. The BF16 reference has run 3c's pixel hash (c50fc89a...): dynamic VRAM changes where weights live, not the
  arithmetic (a hypothesis; if the hash differs, the DF11 cases are compared with this run's own reference).
- R3. 6a: every DF11 and idx8 image and repeat equals the reference, the other seed differs (Extended's dynamic-VRAM
  path was written for this). Refuted if any case fails; if it fails, it fails with the clone's RuntimeError (a unit
  off the GPU), never with an illegal memory access.
- R4. 6b: as R3.

## Added 2026-10-27, after run 6, before run 7 (how many units can stay on the GPU: cpu_offload_blocks)

Run 7: as run 6b (dynamic VRAM on, cpu_offload on, pin_memory off, clone 6f3d820), DF11 v2 only (cases df11_v2,
df11_v2_again), with the node's cpu_offload_blocks N = 24, 18, 12, 6, 3 (N units offloaded, in checkpoint order; the
other 30 - N kept whole on the GPU), one server per N. Run 6b is N = all (0): v2 94.0 s, then 91.5 s per prompt.
Each of Lumina's 30 units holds 77,856,768 weights, about 107 MB compressed (11 bits per weight, an estimate from
DF11's ratio).

- S1. Every prompt that completes has run 6's reference hash (97eaa04d...).
- S2. Prompt time falls as N falls, but by at most about 10% of run 6b's: per prompt the offloaded streams are copied
  8 times (8 steps, cond and uncond in one batch), about 3.2 GB each time at N = 30, which at the 6-10 GB/s of PCIe
  3.0 x16 is 0.3-0.5 s per step, roughly 3-4 s of about 92 s per prompt (an estimate).
- S3. N = 24 and 18 run; the smallest N that runs is 12 or 18 (30 - N units of about 107 MB, next to the about 2 GB
  ComfyUI reported usable for the model in run 6); N = 6 and 3 fail with "out of memory" (and the driver stops that N).

## Added 2026-10-27, after run 7, before run 8 (why too few offloaded units leave the model on the CPU)

Reading ComfyUI (cdf272f3) and Extended: `load_models_gpu` gives the DF11 model patcher a budget, the free memory less
`minimum_memory_required` (model_management.py:1025); `partially_load` makes the load full only when
`used + extra > model_size()` (model_patcher.py:1296); otherwise Extended's `load` moves only the modules of
`_load_list` that fit, and that list skips modules whose children hold parameters (dfloat11_custom.py:160-165), which
is where a unit's tensors are registered. Run 8 repeats run 7 at N = 18, 12, 6 (two prompts each, DF11 v2) with the
test node's memory log (node commit after a34e2b6), which changes nothing.

- T1. Each prompt that completes had a full load, and each refused prompt had a partial one, after which no unit's
  tables are on CUDA (0 of 30 or more).
- T2. In every logged call, full_load is True exactly when `used + extra > model_size`.
- T3. model_size falls by 100-110 MB per unit offloaded (its two streams: 77,856,768 bytes of sign_mantissa, plus
  the exponent stream at 2.3-3.3 bits per weight, an estimate), so by 0.60-0.66 GB from N = 12 to N = 18 and again from
  6 to 12.
- T4. At N = 12 the budget (`used + extra`) is above model_size in prompt 1 and below it in prompt 2, and lower in
  prompt 2 than in prompt 1 (run 7's hypothesis: memory held after the first prompt).
- T5. Every completed prompt has run 6's reference hash (97eaa04d...).

## Added 2026-10-27, after run 8, before run 9 (the test node's automatic split, cpu_offload_blocks -1)

Run 9: as run 8 (dynamic VRAM on, cpu_offload on, pin_memory off, clone 6f3d820, DF11 v2, cases df11_v2 and
df11_v2_again) with the node's cpu_offload_blocks -1 (test node fbceb3f): every unit loaded offloaded, the patcher
reporting the all-whole size (about 3.58 GB), then at each load as many units whole, in module order, as keep
model_size below ComfyUI's budget less the missing part of the decode buffer. From run 8: other weights and unit
tables 88,245,692 bytes, streams 116.4-116.7 MB per unit on average.

- U1. Both prompts complete with run 6's reference hash (97eaa04d...); no refusal, no "out of memory".
- U2. Prompt 1: budget 2,206,282,507 (as run 8's prompt 1 at N = 12 and 6, where ComfyUI could not free as much as
  it was asked for), reserve 174,587,904, 16 units whole (15-17: the units are not all the same size).
- U3. Prompt 2: budget lower by about 176.7 MB (the decode buffer kept), reserve 0, the same number of whole units.
- U4. Sampler time 75-83 s per prompt: at most run 8's N = 18 (80 and 83 s), by little (2 to 4 more units whole
  than N = 18's 12; run 7 gained 4 s from 0 to 12 whole).

## Added 2026-10-27, after run 9, before run 10 (the automatic split on Anima, and with ComfyUI's cache on)

From the DF11 files' headers (read on the desktop, 2026-10-27): Anima has 36 units, 28 of 69,206,016 weights, one of
32,899,072 and 7 of 16,777,216; streams 2,822,858,713 bytes in all (22,286,864 to 96,506,447 per unit), tables
58,168,576, other tensors 5,921,792. Lumina: 30 units, 28 of 87,293,952 weights and 2 of 77,856,768 (not 30 of
77,856,768, as the note before S1 said), streams 103,055,479 to 117,642,096 per unit.

Run 10a: Anima, as run 9 (dynamic VRAM, cpu_offload, pin_memory off, cpu_offload_blocks -1, --cache-none), cases
ref, df11_v2, df11_v2_again, ref_other_seed.

- V1. Pass: both DF11 images equal this run's BF16 reference, the other seed differs; no refusal, no out of memory.
- V2. Prompt 1: budget 2,106-2,306 MB (run 9's 2,206,282,507 within 100 MB: the free memory once ComfyUI has
  unloaded everything it can), reserve 138,412,032 (the largest unit's buffer), model_size after the split within
  96.5 MB (the largest unit's streams) below budget less reserve.
- V3. 22 to 28 of the 36 units whole (about 1.9-2.0 GB of the 2.82 GB of streams fit; the count depends on which
  units come first in module order).
- V4. Prompt 2: reserve 0, budget lower by about the buffer, the same number of whole units or one more.

Run 10b: Lumina, as run 9 but with the server's cache on (no --cache-none), comfyui_test.py --seeds 20260929 20260930
20260931 20260932: DF11 v2 with the first three seeds, BF16 with all four, DF11 v2 with the last.

- W1. Pass: each DF11 image equals the BF16 image of its seed, the four BF16 images differ, every sampler executed;
  seed 20260929's images have run 6's reference hash (97eaa04d...).
- W2. The first three DF11 prompts load the model once: one `[weightlab] auto:` line for them, and prompts 2 and 3
  each take at most their sampler time plus 15 s.
- W3. The last DF11 prompt loads the model again (the BF16 prompts unloaded it): a second `auto:` line, 16 or 17
  units whole (the reloaded patcher asks ComfyUI for its split's size, 1.93 GB, and ComfyUI frees at least
  1.1 times that plus its reserve, which leaves a budget of about 2.1 GB or more).

## Added 2026-10-27, after run 10, before run 10c (Anima again, with the BF16 loader fixed in 83026ae)

Run 10c: Anima as 10a (cases ref, df11_v2, df11_v2_again, ref_other_seed), then Lumina's BF16 reference alone
(case ref), each on its own server, test node 83026ae.

- X1. The fixed loader loads Anima's BF16 model under dynamic VRAM: no error, no weight left on the meta device.
- X2. Both Anima DF11 images equal this run's BF16 reference and have run 10a's pixels (19b85679...); the other seed
  differs.
- X3. Lumina's BF16 reference keeps run 6's hash (97eaa04d...): no Lumina weight is on meta, so the loader's only
  change for it is a skipped `.to()` to the CPU, where the weights already are.
- X4. 20 to 24 of Anima's 36 units whole in each DF11 prompt (10a: 22; the BF16 prompt before them may change the
  budget).
