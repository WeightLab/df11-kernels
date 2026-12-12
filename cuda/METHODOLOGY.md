# Methodology

Written 2026-12-12 from the code, `RESULTS.md` and the session folders; it describes the work as done from 2026-09-27
to 2026-12-12. Each result's own conditions are in its session folder; where those disagree with this file, the
session folder is the record.

## Question

Can a GPU decoder read **standard DFloat11 files** (as the official compressor or df11pack writes them, unchanged),
give the same weights bit for bit, and take less time than DFloat11's own kernel? Then: does it stay exact and faster
inside a runtime (the `dfloat11` package, the WeightLab clone, ComfyUI), and on GPUs other than the ones it was
written on?

## Data

- Models: Qwen3-0.6B (revision c1899de where a session records it; the 2026-09-27 pod runs fetched
  `main`) and Qwen3-8B compressed by df11pack (0.1.0 default mode for the first runs;
  each session names its version and command); the official DF11 releases of DeepSeek-R1-Distill-Llama-8B,
  Mistral-Nemo-Instruct-2407, Phi-4-reasoning-plus, Qwen3-4B, Qwen3-8B and Gemma-3-4B-it; Qwen3-30B-A3B compressed with df11pack during the PR #43 session; Lumina-Image-2.0
  and Anima Turbo v1.1 for ComfyUI. Revisions and checksums in each session's log or `inputs_sha256.txt`.
- The configs of the 45 repositories at huggingface.co/DFloat11 (`results/transformers5/df11_configs/`, 2026-09-27).
- Synthetic units in `testdata/` (large exponents) and small random-weight MoE models built by the scripts in
  `dfloat11_fix/` and `pr43/`.
- None of the model weights is committed.

## Hardware and software

Rented single-GPU pods (RunPod): A40, RTX 3090, RTX A5000, L40S, A100 SXM 80 GB. Locally: a GTX 1050 Ti (the author's
desktop, under WSL2) and an AMD Radeon Vega iGPU (gfx90c). One AMD Instinct MI300X VF (AMD Developer Cloud droplets).
cupy compiles the kernels at run time (NVRTC; hiprtc on AMD). The official kernel is `decode.ptx` from the installed
`dfloat11` 0.5.0 (NVIDIA only). torch, transformers, cupy, driver and CUDA versions per session in `pip_freeze_*.txt`,
`conditions.txt` or `SESSION.md`; the pod type, cost and duration are recorded in the session folders that have a
`SESSION.md` or `README.md`, and missing for the first runs (`results/run_*.log` only).

## Correctness protocol

- Every decoded unit is compared bit for bit with the source BF16 weights (`bench.py`, `check_idx8_clone.py`), not
  only with the official kernel's output.
- Inside a runtime: the same greedy tokens as the official kernel, and every compressed module decoded by both kernels
  and compared bit for bit (`e2e_dfloat11.py`, `e2e_clone.py`); in ComfyUI, the image compared pixel for pixel with a
  BF16 reference built the same way (`comfyui/comfyui_test.py`), plus a repeat and another seed that must differ.
- Token comparisons are made on one GPU: greedy tokens can differ between GPUs with byte-identical weights
  (`RESULTS.md` section 4).
- Fused kernels: the largest error within 2^-8 of the largest |y| of a float64 product, the same bits on a rerun, a sign-flip mutant caught.
- CPU tests (`test_reference.py`, `test_integration.py`, `test_hostref.py`, `test_fused.py`) and one-line mutants the
  tests must fail on (`run_mutants.py`, `dfloat11_fix/run_mutants.py`).
- GPU checks that only show a difference when something goes wrong carry a positive control where one could be made
  (the stream sessions of 2026-12-12).

## Timing protocol

- Kernel alone (`bench.py`): per unit, CUDA events around each launch, 3 warm-up launches, median of 20 (`--repeat`);
  the total is the sum of the per-unit medians. Output checked against the source before timing. On AMD a BF16
  device-to-device copy of the same size takes the official kernel's column.
- Per token (`e2e_dfloat11.py`, `e2e_clone.py`): 512-token prompt, greedy generation of 128 tokens, wall time with
  synchronisation; median of 3 runs; (generation - prefill) / 127.
- Host time per launch: `time_adapter.py`. Memory floor: `floor.py`.
- Ratios are written official kernel's time / ours unless a section says otherwise.

## Threats to validity

- Most results are one model on one GPU; `RESULTS.md` gives the scope of each. The speed ratio differs between GPUs
  (0.64x of the official kernel's time on the RTX 3090, 1.03-1.04x on the L40S); `SPEED_ACROSS_GPUS.md` holds the
  hypothesis, not a measurement that settles it.
- Rented GPUs vary: the official kernel's time varied 2.6% between two A40 runs, and 2-3% between MI300X droplets.
- The GTX 1050 Ti runs under WSL2 on a desktop whose CPU limits per-token times; stream and race results there may not
  hold on native Linux.
- The official kernel's `gaps` over-read faults only depending on where the buffer lands in memory, so a run without a
  fault shows nothing about it.
- The scripts in `pod/` and `pr43/run_pr43.sh` expect the layout of the time they ran (`README.md`).

## Reproducing

`README.md`, "Reproduce", for the commands; each session folder names its script and commit.
