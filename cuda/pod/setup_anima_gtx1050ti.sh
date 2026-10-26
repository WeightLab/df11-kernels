#!/usr/bin/env bash
# Desktop (GTX 1050 Ti, WSL2), after setup_comfyui_gtx1050ti.sh, 2026-10-26: a second model for results/gtx1050ti_comfyui,
# Anima Turbo v1.1 (circlestone-labs/Anima, ComfyUI single files), and df11pack's DF11 and idx8 files of it. mingyi456
# released a DF11 of the same file (mingyi456/Anima-DF11-ComfyUI, anima-turbo-v1.1-DF11.safetensors, LFS sha256
# 54d1972a090c2f8b...); the sha256 of ours is logged next to it.
# Variables: B (setup's work directory), BIN (df11pack binary), R (results directory).
set -uo pipefail
B=${B:?}; BIN=${BIN:?}; R=${R:?}
cd $B
LOG=$R/setup_anima.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "anima setup start"
REV=f973fc41ec7545364ac9776c2440285f43ff2a30
for f in split_files/diffusion_models/anima-turbo-v1.1.safetensors:diffusion_models \
         split_files/text_encoders/qwen_3_06b_base.safetensors:text_encoders split_files/vae/qwen_image_vae.safetensors:vae; do
    d=ComfyUI/models/${f##*:}; n=$(basename ${f%%:*})
    [ -f $d/$n ] || cvenv/bin/python -c "
from huggingface_hub import hf_hub_download; import shutil
p = hf_hub_download('circlestone-labs/Anima', '${f%%:*}', revision='$REV', local_dir='$B/anima')
shutil.move(p, '$d/$n')" 2>&1 | tail -1
done
M=ComfyUI/models/diffusion_models
[ -f $M/anima_df11.safetensors ] || { $BIN compress $M/anima-turbo-v1.1.safetensors --arch anima-comfyui -o $B/anima_df11 2>&1 | grep -v -i warn | tail -2 | tee -a "$LOG"; mv $B/anima_df11/*.safetensors $M/anima_df11.safetensors; }
[ -f $M/anima_idx8.safetensors ] || { $BIN compress $M/anima-turbo-v1.1.safetensors --arch anima-comfyui --index idx8 --idx8-block 64 -o $B/anima_idx8 2>&1 | grep -v -i warn | tail -2 | tee -a "$LOG"; mv $B/anima_idx8/*.safetensors $M/anima_idx8.safetensors; }
(cd ComfyUI/models && sha256sum diffusion_models/anima* text_encoders/qwen_3_06b_base.safetensors vae/qwen_image_vae.safetensors | sed 's|  .*/|  |') > $R/models_sha256_anima.txt
cat $R/models_sha256_anima.txt | tee -a "$LOG"
log "mingyi456 anima-turbo-v1.1-DF11.safetensors LFS sha256 prefix 54d1972a090c2f8b"
log "df11pack $($BIN --version)"
log "anima setup done"
