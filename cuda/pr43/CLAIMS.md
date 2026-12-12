# DFloat11 PR #43: every review point, checked

Working document of 2026-09-30, for the author's reply to mingyi456; kept as written then, with dated notes.
**2026-12-12:** the author answered each review thread and closed the PR
(https://github.com/LeanModels/DFloat11/pull/43#issuecomment-7657048247); the replies drew on this file. The split
branches below were never pushed; the work continued in
[dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab). Data: `../results/pr43/` (session log
`SESSION.md`), predictions `PREDICTIONS.md` (committed before the run).

Each point: what he said (his words), whether he is right, the evidence, and what a
reply could say.

## 1. "Break up the scope"

> I would like to very strongly recommend that you break up the scope for this PR. There
> are too many different changes, and different types of changes for any human to
> review this cleanly.

**He is right.** The PR mixed six kinds of change (the transformers 5 import, `dtype`,
checkpoint renaming, MoE loading, fail-loudly errors, `pkg_resources`) and grew after it
was opened, by two commits pushed to its branch (gaps padding, a README note).

Done locally, as separate branches from upstream master, each one kind of change and
each tested alone (`../results/pr43/`):

| branch | change | size | tested |
|---|---|---|---|
| pr43-a-import | import `no_init_weights` by transformers major version | +8/-1 | S3 on 4 versions; S4 Qwen3-8B-DF11 on 4 versions: units, parameters, tokens identical to 0.5.0 on 4.51.3 |
| pr43-b-fail-loud | raise one ValueError listing tensors that could not be placed, instead of printing | +16/-4 | S5 on the 20 releases (no false alarm on 4.51.3); S6 tiny MoE |
| pr43-c-gaps | pad `gaps` by 8 zero bytes in the loader and in compress_model's check | +8 | S1, S1b, S2 (sanitizer), S7 |

Dropped: renaming, MoE loading, `dtype`, `pkg_resources`, the README note.

One ordering fact for any reply: A without B makes some checkpoints load *silently*
wrong on transformers 5 (S6: a Qwen3-MoE DF11 loads 4 of 36 units, no error; S5: Gemma 3
and OmniGen2-mllm place none). Today 5.x at least fails with an ImportError. So A and B
belong together (or B first).

## 2. "Is the illegal memory access legitimate? Has a human independently verified it?"

**It is legitimate, and now shown deterministically, with a command anyone can run.**
No human has reproduced it independently; everything was done with Claude Code under
the author's direction, and a reply should say so.

- What: `decode.cu` line 85 reads `gaps[thread_id * 5 / 8 + 1]` with no bound. For the
  grid's last thread that index is exactly `len(gaps)`: one byte past the end, in every
  compressed unit (973 of 973 units of the 20 official releases, from file headers:
  `../results/dfloat11_fix/gaps_bound.txt`).
- NVIDIA compute-sanitizer (memcheck), stock dfloat11 0.5.0 from PyPI:
  - one unit of DFloat11/Qwen3-4B-DF11, each buffer its own exact-size allocation (S1):
    "Invalid __global__ read of size 1 bytes ... by thread (511,0,0) in block (8095,0,0)
    ... 1 bytes after the nearest allocation ... of size 2590720 bytes": the last thread
    of the last block, the byte right after `gaps` (2,590,720 bytes = 5 x 4,145,152 / 8);
  - the plain workflow, `DFloat11Model.from_pretrained` + one forward, nothing patched,
    torch's allocator pool off (S2): the same 1-byte invalid read. With the padding: 0.
- It never changes a value: padding with 0x00 or 0xFF gives the same output bytes, equal
  to the source weights, and so does the unpadded decode when it runs (S1b).
- Why it rarely crashes: normally the byte after `gaps` is still inside some allocation.
  The crash needs `gaps` to end exactly where its memory segment ends; that was seen once
  (Mistral-Nemo-DF11 on an L40S, after loading and freeing a model; our own harness).
- To reproduce (one GPU, a few minutes; `pr43/sanitizer_plain.py`):
  `PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck python sanitizer_plain.py --repo DFloat11/Qwen3-4B-DF11`

## 3. try/except for no_init_weights

> It feels wrong to use try-except for this, when you can simply check the
> `transformers` version [...] Another alternative method of checking might be to use
> `if hasattr(transformers.initialization, "no_init_weights"):`

**He is right about try/except; his exact `hasattr` line would not work.**
`transformers.initialization` does not exist in transformers 4.x (checked in 4.51.3,
4.52.1, 4.57.6 sources), so `hasattr(transformers.initialization, ...)` raises there. The
narrow form that works on both is his first suggestion, the version check:

```python
import transformers
from packaging import version
if version.parse(transformers.__version__).major >= 5:
    from transformers.initialization import no_init_weights
else:
    from transformers.modeling_utils import no_init_weights
```

Tested (S3, S4) on 4.51.3, 4.57.6, 5.0.0, 5.17.0: the right module each time; weight
initialisation skipped (18 init calls without the context, 0 with); BF16 parameters; the
branches swapped fail to import (the test can fail); version strings with rc/dev parse;
Qwen3-8B-DF11 on the GPU gives the same decoded units, parameters and tokens as 0.5.0 on
4.51.3. The `dtype` change is not needed: `torch_dtype=` still works on all four (a
deprecation warning on 5.x). The same try/except pattern also chose the 4.x/5.x path of
the renaming code in the PR; that code is dropped.

## 4. The renaming code

> Honestly, I think this might be unnecessary. For Qwen2.5-VL-7B-Instruct-DF11, I simply
> made 2 versions using different versions of `transformers` [...] this approach might
> have the potential to introduce bugs due to the complexity making it difficult for me
> to easily verify, and also future `transformers` updates might break this anyway.

**He is right.** The renaming code (transformers' conversion rules applied to DF11 unit
names, plus shape inference by trial conversion with `except RuntimeError`) is the
hardest part to verify, and a later transformers release can break it. His alternative
exists and works for his releases: Qwen2.5-VL-7B-Instruct-DF11 has a `transformers-v4.51`
branch next to `main`.

What the data adds: without renaming, the affected official releases (Gemma 3
4B/12B/27B, OmniGen2-mllm) cannot load on transformers >= 4.52. On 4.57.6 dfloat11 0.5.0
already stops with a KeyError; on 5.x, once the import is fixed, it loads them with
nothing placed and no error (S5). The fail-loudly change (branch B) turns that into a
clear ValueError naming the tensors. So "fail loudly + versioned checkpoints / pinned
transformers" covers the problem without renaming code.

## 5. MoE

> Exactly which MoE models are you talking about? I remember successfully compressing
> deepseek-ai/DeepSeek-OCR [...] I also tried to compress NucleusAI/Nucleus-Image, but the
> expert tensors were packed together into a single 3D tensor [...] So currently I am
> unconvinced that a solution of this scale is necessary.

> [...] only supporting Mixtral (which is outdated) and Qwen3Moe is not enough, and trying
> to support all MoEs in this form is rather impractical in terms of development effort
> required. [...] To me, it should suffice to simply decompress all the experts [...]

**His facts are right, and so is his conclusion for this project.**

- "Which MoE models": no official DFloat11 release is a transformers MoE. The problem is
  MoE checkpoints users compress themselves (Qwen3-MoE, Mixtral) and load on
  transformers 5, which stores experts as fused 3D parameters.
- DeepSeek-OCR-DF11 (his): its units are whole layers with each expert as its own
  `nn.Linear` (the model's remote code), so dfloat11 0.5.0 loads it; the card pins
  transformers 4.46.3. Checked from the release's config and headers, not run.
- Nucleus-Image: its experts are single 3D tensors (`experts.gate_up_proj`
  [64, 2048, 2688]), checked from the headers.
- The PR supported only experts converted by stacking and concatenation (Qwen2/3-MoE,
  Mixtral): narrow, as he says.
- The PR's approach does work on a real model, new data: the fix branch on
  Qwen3-30B-A3B (transformers 5.17, A100) generated 64 tokens identical to BF16, at
  155.0 ms/token against BF16's 65.2, in 44.4 GB against 61.2 (S8). Loading its 6,195
  per-expert files took 40 min (dfloat11's loader looks up parameters per tensor).
- His "just decompress all experts": correct and general. A layer's fused expert
  tensors can be one DF11 unit whose decoded bytes are exactly transformers' fused
  parameters (checked on Qwen3-30B-A3B layer 0: gate_up_proj and down_proj identical by
  SHA-256). The cost: 9.3x the decoding per token, 202.5 ms against 21.7 ms on an A100
  (29.0 B weights against 1.8 B per step; decode only, S8). End to end that would be
  roughly 155 - 22 + 202 = 335 ms/token (an estimate, not measured).
- Not checked: his statement that compressing 3D tensors works as is (the official
  compress_model takes `.weight` of each attribute; a Parameter has none, so it likely
  needs a change like his Conv2d one).

A reply can agree: MoE support does not belong in a small PR; if it is ever wanted, his
approach is the simpler one, with the cost stated.

### Does "decompress all experts" still work like a MoE? (the author's question, 2026-09-30)

Partly. The arithmetic stays MoE: after decompressing, transformers still multiplies
only by the experts the router picked (8 of 128 per layer in Qwen3-30B-A3B). The
decompression becomes dense: every generated token decodes all 128 experts of every
layer. For one-token-at-a-time generation that is the expensive part (reading and
producing weights, not the multiplications), and it is exactly what makes a MoE fast: a
token touches about 3 B of its 30 B weights.

| Qwen3-30B-A3B, A100 80 GB, transformers 5.17 | per generated token |
|---|---|
| BF16, whole model (measured, S8) | 65.2 ms |
| DF11, routed experts decoded (the PR's way, measured end to end, S8) | 155.0 ms; decoding 21.7 ms for 1.8 B weights |
| DF11, all experts decoded (his way) | decoding 202.5 ms for 29.0 B weights (measured, decode only); about 335 ms end to end (estimate: 155.0 - 21.7 + 202.5, not measured) |

Where the difference shrinks: the prompt (many tokens already use nearly all experts, so
both decode almost everything) and large batches (most experts used every step). Memory
is not the issue: one layer is decoded at a time into a shared buffer, so it keeps DF11's
memory saving and loses the speed.

Why his position is reasonable for his project: simpler and general (any model that
stores experts as 3D tensors, such as Nucleus-Image or transformers 5 models), and he says
transformers is not built for speed; fast runtimes (llama.cpp, vLLM) would do their own.

A fair sentence for a reply: "You're right that decompressing all experts is simpler and
more general. The cost is about 9x more decoding per generated token (202 ms against 22 ms
on Qwen3-30B-A3B, A100): the maths stays MoE, but the decompression works like a dense
model."

## 6. The README commit

> Surely this is should not be part of your PR right? You expect this to be merged into
> the main repo?

**He is right.** The README note (commit a3dd379, "this branch only") was pushed to the
fork's branch after the PR was opened, so it became part of the PR by accident. It was
never meant for upstream. None of the split branches has it.

## 7. "Recalibrate"

> I think you need to get Claude to recalibrate for a moment, honestly. The scope of the
> PR seems to be getting more out of hand with each commit.

**Fair.** The PR grew after it was opened by pushing to its branch. The split above is
the recalibration: one kind of change per branch, each tested alone, the rest dropped.
~~Nothing further is pushed or posted until the author decides.~~ 2026-12-12: the PR was closed by the author.

## Added 2026-10-26: the fail-loud change and ComfyUI

The fail-instead-of-partial-load change (split branch pr43-b-fail-loud, as in 33b25b8) raises on every checkpoint
tensor it cannot place. In ComfyUI with mingyi456/ComfyUI-DFloat11-Extended (6bb020e), Lumina-Image-2.0's file holds
`norm_final.weight`, which ComfyUI's NextDiT has no module for (ComfyUI's own loader ignores it as unexpected), so
the change refuses a model that loads correctly without it (`../results/gtx1050ti_comfyui/`, run 1). Corrected rule,
on WeightLab/dfloat11 (now dfloat11-weightlab) branch idx8 (3a80524): an error only when a model weight is also left unloaded, or when the
tensor belongs to a DFloat11 unit. The table above checks b for false alarms on the 20 transformers releases
(S5, "no false alarm on 4.51.3"); that check did not cover ComfyUI or diffusers files.
