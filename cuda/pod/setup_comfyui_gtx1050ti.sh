#!/usr/bin/env bash
# Desktop (GTX 1050 Ti, WSL2) setup for results/gtx1050ti_comfyui, 2026-10-26: ComfyUI and the Extended node (their
# commits recorded), a venv with torch 2.14.1+cu126, the Lumina-Image-2.0 files, and df11pack's DF11 and idx8 files.
# Variables: B (work directory), BIN (df11pack binary), R (results directory).
set -uo pipefail
B=${B:?}; BIN=${BIN:?}; R=${R:?}
mkdir -p $B $R; cd $B
LOG=$R/setup.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "setup start"
[ -d ComfyUI ] || git clone -q https://github.com/comfyanonymous/ComfyUI
N=ComfyUI/custom_nodes/ComfyUI-DFloat11-Extended
[ -d $N ] || git clone -q https://github.com/mingyi456/ComfyUI-DFloat11-Extended $N
log "ComfyUI $(git -C ComfyUI rev-parse HEAD) $(git -C ComfyUI log -1 --format=%ci)"
log "Extended $(git -C $N rev-parse HEAD) $(git -C $N log -1 --format=%ci)"
[ -x cvenv/bin/python ] || python3 -m venv cvenv
cvenv/bin/pip install -q torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 2>&1 | tail -1
cvenv/bin/pip install -q -r ComfyUI/requirements.txt 2>&1 | tail -1
cvenv/bin/pip install -q cupy-cuda12x 'dahuffman==0.4.2' accelerate 2>&1 | tail -1
cvenv/bin/pip freeze > $R/pip_freeze_comfyui.txt
cvenv/bin/python -c "import torch;print('torch',torch.__version__,torch.cuda.is_available())" | tee -a "$LOG"
REV=5b072540ef86570fecb8249c505f23d5bdeb88cd
for f in split_files/diffusion_models/lumina_2_model_bf16.safetensors:diffusion_models \
         split_files/text_encoders/gemma_2_2b_fp16.safetensors:text_encoders split_files/vae/ae.safetensors:vae; do
    d=ComfyUI/models/${f##*:}; n=$(basename ${f%%:*})
    [ -f $d/$n ] || cvenv/bin/python -c "
from huggingface_hub import hf_hub_download; import shutil
p = hf_hub_download('Comfy-Org/Lumina_Image_2.0_Repackaged', '${f%%:*}', revision='$REV', local_dir='$B/lumina')
shutil.move(p, '$d/$n')" 2>&1 | tail -1
done
M=ComfyUI/models/diffusion_models
[ -f $M/lumina2_df11.safetensors ] || { $BIN compress $M/lumina_2_model_bf16.safetensors --arch lumina2-comfyui -o $B/lumina_df11 2>&1 | grep -v -i warn | tail -2 | tee -a "$LOG"; mv $B/lumina_df11/*.safetensors $M/lumina2_df11.safetensors; }
[ -f $M/lumina2_idx8.safetensors ] || { $BIN compress $M/lumina_2_model_bf16.safetensors --arch lumina2-comfyui --index idx8 --idx8-block 64 -o $B/lumina_idx8 2>&1 | grep -v -i warn | tail -2 | tee -a "$LOG"; mv $B/lumina_idx8/*.safetensors $M/lumina2_idx8.safetensors; }
(cd ComfyUI/models && sha256sum diffusion_models/* text_encoders/* vae/* | grep -v put_ | sed 's|  .*/|  |') > $R/models_sha256.txt
ls -la $M | tee -a "$LOG"
log "df11pack $($BIN --version)"
log "setup done"
