# Results

Every result of `cuda/`, by date. Measured unless marked. Each section names its data; a session folder's own
`SESSION.md` or `README.md` is the full record, and where the two disagree the session folder is right. Sections 1-3, 5,
9, 10, 12 and the Corrections were moved here from `README.md` on 2026-12-12 with their numbers unchanged (section 2
then corrected to the mutant run its file holds); section 6 was rewritten from the idx8-kernels data it cites; the
others summarise session folders that the README did not cover. How the measurements were made: `METHODOLOGY.md`.

## 1. The decoder alone, A40 and RTX 3090 (2026-09-27)

Data: `results/bench_qwen3-8b_A40.json`, `results/bench_qwen3-0.6b_A40.json`,
`results/bench_qwen3-8b_GeForce_RTX_3090_v2.json`, `results/bench_qwen3-0.6b_GeForce_RTX_3090_v2.json`, run logs
`results/run_*.log`; predictions and their check `results/PREDICTIONS.md`.

The first version was slower than the official kernel (0.82x on an A40, Qwen3-8B) until its shared memory was cut.
Version 2 (11-bit tables) decodes the whole of Qwen3-8B in 40.4 ms against 63.5 ms for the official kernel on an RTX
3090 (1.57x faster), and Qwen3-0.6B 1.47x faster. Every unit bit for bit against the source weights, as the official
kernel's.

| decoder (Qwen3-8B, RTX 3090) | ms | official / this |
|---|---|---|
| official DFloat11 kernel | 63.46 | 1.00x |
| version 1 (one pass, 12-bit tables, ~55 KB shared) | 72.96 | 0.87x |
| version 2, 12-bit tables | 48.67 | 1.30x |
| **version 2, 11-bit tables (default)** | **40.42** | **1.57x** |
| version 2, 10-bit tables | 40.74 | 1.56x |

Table run at commit d69bb65 (0823fe0 before the 2026-12-12 regeneration; `VARIANTS="1:12 2:12 2:11 2:10" TAG=_v2 bash pod/run.sh`).

## 2. CPU checks and mutants (2026-09-27)

Data: `results/mutants.txt`. `test_reference.py` on df11pack's DF11 output of Qwen3-0.6B (revision c1899de,
`df11pack compress SRC --arch qwen3-4b -o DF11_DIR`; not committed):

- DF11 decoding as `decode.cu` does it, window group by window group, gives the source weights bit for bit, and each
  group's count lands on the next group's `output_positions`; the last group counts the end-of-data code and padding
  past the last weight (28 extra codes in the unit checked), which the kernel cuts at `n_elements` as `decode.cu` does.
- The new window logic (three codes per lookup, cut at the window's end) gives the same codes as the plain decoding
  on 1,200 windows, over 100 of them with a lookup that crosses the window's end.
- The tests fail on every one of 19 one-line mutants (`run_mutants.py`, run of 2026-09-28 at 8dc779b, 2177a13 before
  the regeneration, plus the then uncommitted launch-argument cache; it replaced
  the first run's 13): eleven in `reference.py` (the gap's bit offset, the window's end, the mantissa mask, the end tests
  of the 2nd and 3rd codes, the end-of-window cut, and five in the row and segment logic) and eight in `integration.py`
  (the launch-argument cache's key, argument order, gap count, module cleared after a hook, the fallback outside a hook,
  unpatch, a second patch, which object's tables).

## 3. Inside the official `dfloat11` package, A40 (2026-09-27, adapter 2026-09-28)

Data: `results/e2e/` (`SESSION.md`), `results/adapter/`; predictions `results/PREDICTIONS.md`,
`results/adapter/PREDICTIONS.md`.

dfloat11 0.5.0 on transformers 4.57.6 (`integration.py`, 2026-09-27), greedy generation, 512-token prompt, 128 new tokens: Qwen3-8B 85.0 ms per token
against 107.1 with the package's own kernel (official / patched 1.26x); same tokens, and all 38 compressed modules
decoded bit for bit as the package's kernel decodes them; same peak GPU memory (12.5 GB). Qwen3-0.6B: 0.98x, the
patched package 2% slower (26.8 against 26.2 ms per token), same tokens.

~~Our hypothesis: the adapter adds Python per launch.~~ Measured 2026-09-28 on an A40 (`results/adapter/`; transformers
5.17.0 with the fix of section 4, so not the setting of the paragraph above): the
adapter takes 14.1 µs of host time per launch against the package's 5.9; with a per-module cache of the launch
arguments (now the default), 8.6 µs. That is 0.075 ms per token of the 0.51 ms gap that remains with the cache (27.57
against 28.08 ms, 0.98x), so the launch call explains at most about 15% of it; the rest is not explained, and is
within the 2.6% the official kernel's time varied between two runs.

## 4. dfloat11 0.5.0 on newer transformers, and a fix (2026-09-27)

Data: `results/transformers5/README.md` (the problem), `results/dfloat11_fix/README.md` (GPU checks of the fix, RTX
A5000 and RTX 3090), `results/dfloat11_fix2/`; predictions `dfloat11_fix/PREDICTIONS.md`.

- dfloat11 0.5.0 places the DF11 tensors itself, by the names they had in transformers 4.51.3. On the 45 official
  releases' configs (built on the meta device): the 16 dense text models find all their units on 4.51.3, 4.57.6 and
  5.17.0 (on 5.x once the import of `no_init_weights` is fixed); Gemma 3 4B/12B/27B find 0 units and OmniGen2-mllm 1
  of 71 from transformers 4.52 on, without an error. 25 of the 45 were not checked (diffusers models, BAGEL, the older
  0.1.0 layout).
- The fix (now in [dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab), sent upstream as
  LeanModels/DFloat11 PR #43): on Gemma-3-4B-it-DF11 and Qwen3-8B-DF11 the fixed package on 4.51.3, 4.57.6 and 5.17.0
  loads every decoded unit and every other parameter byte-identical (SHA-256) to the original on 4.51.3, with the same
  tokens on the same GPU; small Qwen3-MoE and Mixtral models (random weights) give logits bit-identical to
  transformers' own BF16 load.
- Greedy tokens depend on the GPU: the original package on 4.51.3 gives different Qwen3-8B tokens on the A5000 and the
  RTX 3090 with byte-identical weights, so token comparisons are made on one GPU.

## 5. Three more families, L40S (2026-09-28)

Data: `results/families/`; session record in idx8-kernels,
[`cuda/results/families/SESSION.md`](https://github.com/WeightLab/idx8-kernels/blob/main/cuda/results/families/SESSION.md).

On DeepSeek-R1-Distill-Llama-8B, Mistral-Nemo-Instruct-2407 and Phi-4-reasoning-plus (their official DF11 releases),
every unit bit for bit against the source; the decoder takes 1.03-1.04x the official kernel's time on this GPU (41.81
against 40.31 ms on the Llama model), where on the RTX 3090 (section 1) it took 0.64x. Inside the `dfloat11` package
(with the fix of section 4, transformers 5.17): same tokens as the official kernel and every module the same bits on
all three; 2-3% slower per token. On Mistral-Nemo this run found a read past the end of `gaps` in the official kernel
that can fault ("illegal memory access") depending on where the buffer lands in memory
(`results/families/gaps_overread_nemo12b_L40S.json`; the faulting module, model.layers.21, was located with
`dfloat11_fix/find_faulting_module.py`, recorded in idx8-kernels
[`cuda/results/families/SESSION.md`](https://github.com/WeightLab/idx8-kernels/blob/main/cuda/results/families/SESSION.md)); our decoder guards that read.

## 6. A fused decode + matrix-vector kernel, tried (2026-09-28; variant 4 2026-10-19 and 2026-11-25)

Data: idx8-kernels [`cuda/results/df11_fused/`](https://github.com/WeightLab/idx8-kernels/tree/main/cuda/results/df11_fused)
(RTX A5000, Qwen3-8B); variant 4: `results/fused4/PREDICTIONS.md`, `results/mi300x/fused4_qwen3-0.6b_MI300X_VF.json`.

A fused kernel for standard DF11 files (`df11_kernels.py` `Df11FusedMatvec`, `bench_fused.py`, `test_fused.py`)
decodes each window group in shared memory and multiplies without writing the weights (run by `pod/run_fused.sh`). It gave the right results
(the largest error within 2^-8 of the largest |y| of a float64 product) but the best variant took 3.07x the time of
cuBLAS's BF16 matvec: the two decode passes the DF11 format needs took 1.85x cuBLAS's matvec time on their own. Set aside; idx8's index removes that cost.

Variant 4 (one decode pass into a per-thread buffer; predictions F1-F4 written 2026-10-19 before the code) ran only on
the MI300X (2026-11-25, Qwen3-0.6B): output identical to variant 3 on all 28 units, mutants caught (F1 hit); 6.74 ms
against variant 3's 6.50 ms in a separate run of the same session (variant 4 without torch). F2-F4, for NVIDIA GPUs,
were not run.

## 7. Checks for LeanModels/DFloat11 PR #43, A100 (2026-09-30)

Data: `results/pr43/SESSION.md` (the full table), scripts in `pr43/`, predictions `pr43/PREDICTIONS.md`.

- The official kernel reads `gaps` one byte past its end, by the grid's last thread (compute-sanitizer, Qwen3-4B-DF11
  unit 0; also with a plain `from_pretrained` and one forward, allocator pool off). Padding `gaps` with 8 bytes (0x00
  or 0xFF) removes the report; the output is the same SHA-256 in every mode.
- From the headers and the launch arithmetic alone (CPU, no GPU, 2026-09-29, `results/dfloat11_fix/gaps_bound.txt`): in all 973 units of 20 official
  releases the official kernel's last thread reads exactly 1 byte past the end of `gaps`.
- The import fix alone (a version check) gives Qwen3-8B-DF11 units, parameters and tokens identical to 0.5.0 on
  4.51.3, on transformers 4.51.3, 4.57.6, 5.0.0 and 5.17.0.
- Failing loudly: on 5.17.0, Gemma 3 x3 and OmniGen2-mllm raise the new error instead of loading partially; the 16
  dense releases load.
- Qwen3-30B-A3B on 5.17.0 with routed experts: 64 tokens identical to BF16, 155.0 against 65.2 ms per token. Decoding
  all experts per step instead of the routed ones: 202.5 against 21.7 ms of decode (9.3x; decode only, not end to end).

## 8. AMD Radeon Vega iGPU (gfx90c), HIP (2026-10-17)

Data: `results/ryzen5500u_gfx90c/`; session record and predictions in idx8-kernels,
[`cuda/results/ryzen5500u_gfx90c/README.md`](https://github.com/WeightLab/idx8-kernels/blob/main/cuda/results/ryzen5500u_gfx90c/README.md).

Qwen3-0.6B, 28 units: v2 at 10, 11 and 12 table bits and v1 at 12 bit for bit; a wave64 mutant (lanes and shuffles 64
wide) caught on 3 units; fused variants 1-3 within 2^-8 of the largest |y| of a float64 product (largest 2.86e-3), the same bits on a rerun, mutant
caught. Correctness only; the official kernel (PTX) cannot run on AMD.

## 9. GTX 1050 Ti, the author's desktop (2026-10-26)

Data: `results/gtx1050ti/SESSION.md`, predictions `results/gtx1050ti/PREDICTIONS.md`.

First run below compute capability 8.0 (6.1) and first GPU run of the WeightLab/dfloat11 clone (now
[dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab)) with v2 integrated. Qwen3-0.6B: every unit bit
for bit against the source, both kernels; kernel alone 1.90x the official kernel (29.77 against 56.63 ms); inside the
clone the same tokens and all 28 modules the same bits, 1.085x per token, a figure set by this desktop's CPU (the BF16
model needs 72.16 ms per token alone).

## 10. ComfyUI on the same GTX 1050 Ti (2026-10-26 to 2026-10-27)

Data: `results/gtx1050ti_comfyui/SESSION.md` (runs 1-10c), predictions `results/gtx1050ti_comfyui/PREDICTIONS.md`;
node `comfyui/weightlab_nodes/`.

Through mingyi456's ComfyUI-DFloat11-Extended with the clone in place of `dfloat11`, Lumina-Image-2.0 and Anima Turbo
v1.1, 512 x 512, 8 steps, one seed: DF11 with the official kernel, DF11 with v2 and idx8 each give the BF16 reference
image pixel for pixel (first run and repeat; another seed differs). Decoder alone on Lumina's 30 units: bit for bit,
official, v2 and idx8; v2 1.82x the official kernel. idx8 files are not standard DF11 files.

- Only with the node's cpu_offload: without it, on this 4 GiB GPU, ComfyUI left the units on the CPU and the clone
  launched the kernel with host pointers (illegal memory access). The official `dfloat11` 0.5.0 fails the same way in
  that node (run 4a); the clone now refuses such a unit with a RuntimeError that ComfyUI survives (run 4b).
- With ComfyUI's dynamic VRAM (its default) cpu_offload is still needed (run 6); keeping 12 of Lumina's 30 units whole
  on the GPU (cpu_offload_blocks 18) is the most that fitted reliably, about 5% faster (run 7).
- Why: ComfyUI moves the DF11 model to the GPU only when its budget exceeds the model's size, else no unit at all (run
  8). The test node's cpu_offload_blocks -1 chooses the split from that budget at each load: 16 units whole, both
  prompts equal the reference, no value set by hand (run 9); also on Anima (22 of 36 units whole, run 10c) and with
  ComfyUI's cache on (4 seeds, run 10b).

Only on this GPU. Sampler times do not separate the decoders here.

## 11. AMD Instinct MI300X (2026-11-25 and 2026-11-26)

Data: `results/mi300x/` (session record and predictions D1-D4 in idx8-kernels,
[`cuda/results/mi300x/`](https://github.com/WeightLab/idx8-kernels/tree/main/cuda/results/mi300x)), `results/mi300x3/README.md`
(predictions `results/mi300x3/PREDICTIONS.md`).

- Session 1 (2026-11-25): v2 at 10, 11, 12 bits and v1 at 12 bit for bit on Qwen3-0.6B (D1 hit); fused variants 1-3
  within tolerance (D2 hit). Qwen3-8B: v2 at 11 bits 20.97 ms, at 12 bits 30.54, v1 at 12 bits 29.20; BF16 copy 9.42.
  DF11 fused variant 3 39.32 ms against idx8's fused kernel 2 13.42 ms (D4 hit); D3 (idx8 faster than DF11 v2 by
  1.1-2.0x) missed: 1.06 by raw time across two runs.
- Table bits (2026-11-26, Qwen3-8B, two rounds): 9 bits 17.97 ms, **10 bits 17.65**, 11 (default) 20.44-20.45, 12
  30.17-30.22; every unit bit for bit. 10 bits is 1.16x faster than 11 here; the default is unchanged, a per-GPU
  choice is open. Differences of 2-3% between droplets are of the order of 9 against 10 bits, not of 10 against 11.
- Memory floor (Qwen3-8B, 27,319,329,893 bytes read and written): 7.300 ms. v2 at 9-12 bits takes 2.42-4.13x the
  floor: limited by its own work, not by memory, as `SPEED_ACROSS_GPUS.md` H1 expects for a GPU with little compute
  per byte. The official kernel cannot run here.

## 12. The decode launch stream, GTX 1050 Ti (2026-12-12)

Data: `results/gtx1050ti_stream/SESSION.md`, `results/gtx1050ti_stream_forward/SESSION.md`,
`results/gtx1050ti_stream_control/SESSION.md`, each with its `PREDICTIONS.md`.

After LeanModels/DFloat11 issue #44: the clone before its stream change replays a captured CUDA graph without the
decode (8 units: 0 of 8 equal to eager; whole-model logits cosine 0.3256), silently; after it
([dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab) 614f1a4, the decode launched on PyTorch's
current stream) graph replay equals eager bit for bit, official and v2. The issue's second case (a race on a
non-default stream) cannot be tested here: no case tried differed, before or after the change, and a race injected on
purpose did not show inside the forward either, though streams overlap on this machine (WSL2). Qwen3-0.6B, one GPU.

## 13. dfloat11-weightlab after its review fixes, GTX 1050 Ti (2026-12-12)

Data: `results/gtx1050ti_head/SESSION.md`; predictions `results/gtx1050ti_head/PREDICTIONS.md`.

dfloat11-weightlab 2b738b0 (kernels loaded once per GPU, v2's tables copied on PyTorch's stream), Qwen3-0.6B: stream
checks as in section 12 all equal (8 of 8 units, whole-model graph logits bit for bit, official and v2); the same 128
tokens with v2 and the official kernel, 28 of 28 modules the same bits; the idx8 path, 28 units bit for bit against
the source. All four predictions hit. One GPU, one model.

## Corrections

*2026-10-04:* `tables.fast_lut` (behind `multi_lut` and the new kernel's lookups, 12- and 11-bit) was wrong for some
DF11 tables. It decoded each window followed by zeros, assuming a prefix code decodes the same whatever follows it;
after a code longer than the table the zeros can reach a position the official encoder fills with a leftover byte, and
return a wrong short code. Found in [idx8-kernels/intel](https://github.com/WeightLab/idx8-kernels/tree/main/intel)
(its RESULTS section 5) on a synthetic unit with large exponents; fixed the same day (an entry is kept only if every
value of the next bits, up to 16, gives the same symbol within the first two tables). `testdata/` and
`test_reference.LargeExponents`, which fail on the old version. No result here is affected: every unit was decoded bit
for bit against the source, and on the 28 Qwen3-0.6B units (df11pack default, the official tables) the fixed tables
equal the old ones at 12 and 11 bits.
