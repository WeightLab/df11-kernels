# dfloat11-weightlab at its review-fix commits, GTX 1050 Ti, 2026-12-12

Question: do the GPU paths that dfloat11-weightlab changed after 614f1a4 (the last commit run on a GPU) still decode
exactly? Run at dfloat11-weightlab 2b738b0, which contains 74f8613: each kernel loaded once per GPU on first use
(`decode.ptx` no longer at import), v2's lookup tables copied on PyTorch's current stream, pinned idx8 copies kept
pinned. Predictions: `PREDICTIONS.md` (committed dca7973, before the run). Script `pod/run_head_gtx1050ti.sh` (dca7973):
`stream_check.py`, `e2e_clone.py`, `check_idx8_clone.py`.

Machine: the author's desktop, NVIDIA GeForce GTX 1050 Ti (compute capability 6.1, 4 GiB), driver 560.94, WSL2,
torch 2.14.1+cu126, cupy 14.2.0, transformers 5.17.0 (`conditions.txt`, `pip_freeze.txt`). Own hardware, no cost.
Model: Qwen/Qwen3-0.6B (c1899de) compressed by df11pack 0.1.2, standard DF11 and `--index idx8 --idx8-block 64`
(`inputs_sha256.txt`). One run, 16:32-16:36 UTC (`run.log`), the SSH session held open.

## Results (measured)

| check | data | result |
|---|---|---|
| stream_check, 8 units, official and v2 | `stream.json` | unit graph replay equal to eager 8 of 8, side stream 8 of 8, whole-model graph logits equal to eager bit for bit (64 tokens), both decoders; no error |
| e2e_clone, 512-token prompt, 128 tokens | `e2e_clone.json` | same tokens with v2 and the official kernel; 28 of 28 modules the same bits; mutant identical on 0 of 28 |
| check_idx8_clone, 28 idx8 units | `check_idx8_clone.json` | every unit bit for bit against the source weights; mutant identical on 0 units |

Per token, official 89.66 ms against v2 85.29 ms (1.051x) in this run; 2026-10-26 gave 1.085x (`../gtx1050ti/`). Not
a speed comparison: one run each, and this desktop's CPU sets much of the per-token time.

## Against the predictions

- H1: hit. H2: hit. H3: hit. H4 (no error at first use; stream_check warms up eagerly before capture): hit.

## Reading

The post-review code of dfloat11-weightlab decodes exactly on this GPU, as 614f1a4 did, in all three checks, and the
idx8 path now has a GPU run inside the package outside ComfyUI. Scope: one GPU, one model; not run on more than one
GPU, so the per-GPU kernel loading is checked here only for a single device.
