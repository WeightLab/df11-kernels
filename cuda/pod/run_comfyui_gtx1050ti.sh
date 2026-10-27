#!/usr/bin/env bash
# results/gtx1050ti_comfyui (2026-10-26), after setup_comfyui_gtx1050ti.sh: A1 (the clone's idx8 decoder on Qwen3-0.6B),
# then ComfyUI with the clone (branch idx8) as `dfloat11`, comfyui_test.py against a server with --cache-none.
# Variables: B (setup's work directory), C (this folder), D (the clone), Q (df11-kernels' gtx1050ti work directory),
# OFFLOAD (1: the DF11 loader's cpu_offload), TAG (names this run's files), FLAGS (more server flags), CASES (a subset
# of comfyui_test.py's cases; all when empty), NOPIN (1: the node's pin_memory off; run 3b, 2026-10-26, failed
# with pinning on: "CUDA error: out of memory" in pin_memory()), MODEL (lumina, the default, or anima: the files
# setup_anima_gtx1050ti.sh adds), EXT (1: comfyui_test.py --extended, run 4, 2026-10-27; D may then be a folder
# holding the official `dfloat11` package instead of the clone), DYN (1: ComfyUI's dynamic VRAM left on, its default
# when comfy-aimdo works; runs 1-5 had --disable-dynamic-vram; run 6, 2026-10-27), BLOCKS (the node's
# cpu_offload_blocks, with OFFLOAD=1; 0, the default, offloads every unit; -1 the test node's automatic split, run 9),
# CACHE (0: the server's cache on, as ComfyUI is normally run; 1, the default, --cache-none; run 10b, 2026-10-27),
# SEEDS (comfyui_test.py --seeds, for CACHE=0).
# Run 1 (2026-10-26 15:09) had no --disable-pinned-memory: WSL2 refused the pinning (297 "Pin error"), and the
# BF16 runs ended in "CUDA error: out of memory"; it is now on by default in FLAGS.
set -uo pipefail
B=${B:?}; C=${C:?}; D=${D:?}; Q=${Q:?}; OFFLOAD=${OFFLOAD:-0}; TAG=${TAG:-run$OFFLOAD}
FLAGS=${FLAGS:---disable-pinned-memory}; CASES=${CASES:-}; NOPIN=${NOPIN:-0}; MODEL=${MODEL:-lumina}; EXT=${EXT:-0}; DYN=${DYN:-0}; BLOCKS=${BLOCKS:-0}
CACHE=${CACHE:-1}; SEEDS=${SEEDS:-}
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6
R=$C/results/gtx1050ti_comfyui; mkdir -p $R; PY=$B/cvenv/bin/python
LOG=$R/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "start $TAG; df11-kernels $(cat $C/COMMIT); clone $(cat $D/COMMIT); offload $OFFLOAD; flags $FLAGS; cases ${CASES:-all}; nopin $NOPIN; model $MODEL; ext $EXT; dyn $DYN; blocks $BLOCKS; cache-none $CACHE; seeds ${SEEDS:-none}"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -l 2 > $R/gpu_monitor_$TAG.csv 2>&1 &
MON=$!
if [ ! -f $R/check_idx8_clone_qwen3-0.6b.json ]; then
    log "A1"
    (cd $C && PYTHONPATH=$D $PY check_idx8_clone.py --idx8 $Q/idx8_06 --source $Q/src06 \
        --out $R/check_idx8_clone_qwen3-0.6b.json > $R/check_idx8_clone.log 2>&1)
    log "A1 exit $?"; tail -12 $R/check_idx8_clone.log | tee -a "$LOG"
fi
rm -rf $B/ComfyUI/custom_nodes/weightlab_nodes; cp -r $C/comfyui/weightlab_nodes $B/ComfyUI/custom_nodes/
cd $B/ComfyUI
PYTHONPATH=$D $PY main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch $([ "$CACHE" = 1 ] && echo --cache-none) $([ "$DYN" = 1 ] || echo --disable-dynamic-vram) $FLAGS \
    > $R/comfyui_server_$TAG.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8188/system_stats && break; sleep 5; done
log "server up after ~$((i * 5)) s (pid $SRV)"
X=""; [ "$OFFLOAD" = 1 ] && X="--cpu-offload"; [ -n "$CASES" ] && X="$X --cases $CASES"; [ "$NOPIN" = 1 ] && X="$X --no-pin-memory"; [ "$EXT" = 1 ] && X="$X --extended"; X="$X --offload-blocks $BLOCKS"; [ -n "$SEEDS" ] && X="$X --seeds $SEEDS"
if [ "$MODEL" = anima ]; then
    F="--bf16 anima-turbo-v1.1.safetensors --df11 anima_df11.safetensors --idx8 anima_idx8.safetensors"
    F="$F --clip qwen_3_06b_base.safetensors --vae qwen_image_vae.safetensors --model anima"
else
    F="--bf16 lumina_2_model_bf16.safetensors --df11 lumina2_df11.safetensors --idx8 lumina2_idx8.safetensors"
    F="$F --clip gemma_2_2b_fp16.safetensors --vae ae.safetensors"
fi
$PY $C/comfyui/comfyui_test.py $F $X \
    --out $R/comfyui_test_$TAG.json > $R/comfyui_test_$TAG.log 2>&1
log "test exit $?"; tail -40 $R/comfyui_test_$TAG.log | tee -a "$LOG"
grep -E "Prompt executed|weightlab|DFloat11:|Error|error|Allocated|aimdo|ynamic|loaded" $R/comfyui_server_$TAG.log | tail -40 | tee -a "$LOG"
mkdir -p $R/png_$TAG && mv output/*.png $R/png_$TAG/ 2>/dev/null
kill $SRV; kill $MON
log "ALL DONE"
