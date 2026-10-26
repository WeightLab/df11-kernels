#!/usr/bin/env bash
# results/gtx1050ti_comfyui (2026-10-26, after run 2's illegal memory access): the kernels alone on the Lumina-Image-2.0
# files ComfyUI loads, outside ComfyUI, with CUDA_LAUNCH_BLOCKING=1 so a fault is reported at its launch: bench.py
# (official decode.ptx from the clone, and v2 at 11 bits) on the DF11 file, check_idx8_clone.py on the idx8 file, every
# unit against the BF16 file. The units' weight order is df11pack's lumina2-comfyui definition
# (data/architectures/lumina2-comfyui.toml), written here as the config.json both scripts read.
# Variables: B (setup's work directory), C (this folder), D (the clone).
set -uo pipefail
B=${B:?}; C=${C:?}; D=${D:?}
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6 CUDA_LAUNCH_BLOCKING=1
R=$C/results/gtx1050ti_comfyui; PY=$B/cvenv/bin/python; M=$B/ComfyUI/models/diffusion_models; W=$B/lumina_units
LOG=$R/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "lumina kernels; df11-kernels $(cat $C/COMMIT); clone $(cat $D/COMMIT)"
rm -rf $W; mkdir -p $W/src $W/df11 $W/idx8
ln -s $M/lumina_2_model_bf16.safetensors $W/src/; ln -s $M/lumina2_df11.safetensors $W/df11/; ln -s $M/lumina2_idx8.safetensors $W/idx8/
cat > $W/df11/config.json <<'EOF'
{"dfloat11_config": {"pattern_dict": {
 "noise_refiner\\.\\d+": ["attention.qkv", "attention.out", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.1"],
 "context_refiner\\.\\d+": ["attention.qkv", "attention.out", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"],
 "layers\\.\\d+": ["attention.qkv", "attention.out", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "adaLN_modulation.1"]}}}
EOF
cp $W/df11/config.json $W/idx8/
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -l 1 > $R/gpu_monitor_lumina_kernels.csv 2>&1 &
MON=$!
(cd $C && PYTHONPATH=$D $PY bench.py --df11 $W/df11 --source $W/src --variants 2:11 \
    --out $R/bench_lumina.json > $R/bench_lumina.log 2>&1)
log "bench exit $?"; tail -22 $R/bench_lumina.log | tee -a "$LOG"
(cd $C && PYTHONPATH=$D $PY check_idx8_clone.py --idx8 $W/idx8 --source $W/src \
    --out $R/check_idx8_clone_lumina.json > $R/check_idx8_clone_lumina.log 2>&1)
log "idx8 exit $?"; tail -14 $R/check_idx8_clone_lumina.log | tee -a "$LOG"
kill $MON
log "lumina kernels done"
