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
