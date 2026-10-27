# Local checks of comfyui_test.py and the device guard (2026-10-26, CPU, no ComfyUI)

`fake_server.py` answers every prompt with an error, the first with a CUDA error. `guard_check.py` loads
`weightlab_nodes/__init__.py` with stand-ins for ComfyUI's modules and decodes a unit whose tensors are on the CPU.
Mutants made by editing a copy: the driver without the `break` after the CUDA error; the guard with its condition
replaced by `if False:`. Output, transcribed from the terminal (weaker evidence than a data file, NORMS 1.2):

| check | observed |
|---|---|
| driver, full plan | 1 case run, 8 not run, `stopped`: "after ref: CUDA error, the server's worker is dead" |
| driver mutant (no stop) | 9 cases run, 0 not run |
| driver `--cases df11_official idx8` | df11_official run, idx8 not run (stopped), compare: "no reference among the cases run" |
| driver `--cases nope` | exit 1, "unknown cases: ['nope']" |
| driver `--extended --cases ref df11_extended ref_other_seed` (2026-10-27, a recording server that fails every prompt with a RuntimeError) | 3 cases run in that order, none stopped; df11_extended sent `DFloat11ModelLoaderAdvanced` with the five inputs of Extended 6bb020e |
| driver `--cpu-offload --offload-blocks 12 --extended --cases df11_v2 df11_extended`, then `--cases df11_v2` (2026-10-27, recording server) | both loaders sent `cpu_offload_blocks` 12 (and cpu_offload true); without the options, 0 and false |
| driver `--cases df11_extended` without `--extended` | exit 1, "unknown cases: ['df11_extended']" |
| driver `--seeds 20260929 20260930 20260931 20260932` (2026-10-27, `image_server.py` on the desktop, which has PIL: images coloured by seed) | pass; 8 prompts in the order DF11 x3, BF16 x4, DF11 (the last seed) |
| driver `--seeds` mutants of the server: DF11 image of 20260930 / of 20260932 altered; one image for every seed; sampler marked cached | each exit 1: that seed not identical / references_differ false / all_executed false |
| driver `--seeds 5` and `--seeds 5 5` | exit 1, "--seeds needs at least two different seeds" |
| BF16 loader (2026-10-27, `bf16_check.py`): a model built on the meta device; a weight the checkpoint lacks | weights loaded; RuntimeError naming the weight |
| BF16 loader mutants: no assign; the meta check dropped; `.to()` kept for a CPU offload device | FAIL (weight left on meta, raised); FAIL (no error); FAIL ("Cannot copy out of meta tensor", run 10a's error) |
| guard, unit on the CPU | refused (RuntimeError), the inner decode not called; wrapping twice wraps once |
| guard mutant | not refused, the inner decode called |
| memory log (2026-10-27, `memlog_check.py`): size split of a stand-in model, a stand-in patcher wrapped twice | PASS: 466 = 300 + 150 + 16, one line per call |
| auto split (2026-10-27, `auto_check.py`): 11 checks on a three-unit stand-in model (split for a budget, the strict boundary, decode buffer held / too small / missing, a shrinking budget, the round trip of a unit's streams, the size with every unit whole, the wrapper's conditions) | PASS |
| auto split mutants: reserve ignored; `<=` for `<`; offloaded dict kept on a whole unit; reserve not reduced by the held buffer; split also on a loaded model; size not updated; stop after the first whole unit; whole size counting the whole units twice | each FAIL (1 to 10 checks) |
| memory log mutants: every unit counted whole; the wrap-once flag ignored; the unit streams not subtracted from the unit modules | AttributeError (exit 1); FAIL; FAIL |

    python3 fake_server.py &   # port 8199
    python3 ../comfyui_test.py --url http://127.0.0.1:8199 --bf16 a --df11 b --idx8 c --clip d --vae e --out o.json
    python guard_check.py ../weightlab_nodes/__init__.py   # needs torch
    python memlog_check.py ../weightlab_nodes              # needs torch
    python auto_check.py ../weightlab_nodes                # needs torch
    python bf16_check.py ../weightlab_nodes                # needs torch
    python image_server.py [--df11-off SEED] [--one-colour] [--cached] &   # port 8199, needs PIL
    python ../comfyui_test.py --url http://127.0.0.1:8199 --bf16 a --df11 b --clip d --vae e --seeds 1 2 3 4 --out o.json
