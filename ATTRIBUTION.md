# Attribution

Outside work this repository uses, as code, data, format or idea. Our code is MIT (`LICENSE`).

- **LeanModels/DFloat11** (Apache-2.0, https://github.com/LeanModels/DFloat11): the DFloat11 format and its decoder
  `decode.cu`, which the new decoders read and are measured against. No upstream source is copied here; the official
  kernel (`decode.ptx`) is loaded from the installed `dfloat11` package and not redistributed (`cuda/README.md`,
  "Licence"; `cuda/df11_kernels.py`).
- **WeightLab/idx8-kernels** (MIT, same author): `cuda/hostref.py`, `cuda/test_hostref.py`, `cuda/df11format.py`,
  `cuda/tables.py` and the launch helpers in `cuda/df11_kernels.py` were copied from it; `intel/` was made there and
  moved here on 2026-10-04 (each file's docstring says which).
- **WeightLab/df11pack** (MIT, same author): `cuda/comfyui/comfyui_test.py` is adapted from its
  `gpu_session/comfyui_load_test.py`; the test DF11 files were made with it.
- **mingyi456/ComfyUI-DFloat11-Extended** (https://github.com/mingyi456/ComfyUI-DFloat11-Extended, no licence file
  found on 2026-12-12): the test node in `cuda/comfyui/weightlab_nodes/` calls its `DFloat11ModelLoaderAdvanced` at
  run time and builds the BF16 reference the way its `DFloat11ModelLoader` does; none of its code is copied.
- **ComfyUI** (GPL-3.0, https://github.com/comfyanonymous/ComfyUI): the test node runs inside it and imports its
  modules (`comfy.*`, `folder_paths`). ComfyUI is not redistributed here and none of its code is copied: the BF16
  loader calls ComfyUI's API in the order its `comfy.sd.load_diffusion_model_state_dict` does (checked against
  ComfyUI master on 2026-12-12). Licence of the node (checked 2026-12-12, the FSF's reading, not legal advice): a
  plug-in that makes function calls into the main program and shares its data structures forms one combined program
  with it (GPL FAQ #GPLPlugins), and such a plug-in must be licensed "under the GPL or a GPL-compatible free software
  license" (#GPLAndPlugins); the FSF lists the Expat (MIT) licence as GPL-compatible (license list, #Expat). The node
  therefore stays MIT; anyone who distributes it together with ComfyUI distributes the combination under GPL-3.0.
- **Model outputs** in `cuda/results/gtx1050ti_comfyui/png_*`: images generated with Lumina-Image-2.0 (Alpha-VLLM,
  Apache-2.0, https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) and Anima Turbo (circlestone-labs/Anima, CircleStone
  Labs Non-Commercial License v1.2, https://huggingface.co/circlestone-labs/Anima; its §2(e): outputs "may be used for
  any purpose (including for commercial purposes)"), both licences read on 2026-12-12.
- **Models measured** (Qwen3, DeepSeek-R1-Distill-Llama-8B, Mistral-Nemo-Instruct-2407, Phi-4-reasoning-plus, and the
  official DFloat11 releases): not redistributed; each result names the model and revision it used.
