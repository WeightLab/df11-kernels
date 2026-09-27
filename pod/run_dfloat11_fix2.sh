#!/usr/bin/env bash
# Second GPU check of the DFloat11 fix (stage 2, fused MoE experts): the small Qwen3-MoE and
# Mixtral test models (in $MODELS, made by the scripts in results/dfloat11_fix/README.md)
# against their BF16 weights on the GPU, and the official releases again, compared with the
# baseline of the first run (results/dfloat11_fix/*_original_4.51.3.json). Output: results/dfloat11_fix2/.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}; FIX=${FIX:-/root/DFloat11}; MODELS=${MODELS:-/root/models}
R=results/dfloat11_fix2; mkdir -p $R $W $X
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/ /_/g')
LOG=$R/run_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start, commit $(cat COMMIT 2>/dev/null || echo unknown), fix $(cat $FIX/COMMIT 2>/dev/null || echo unknown); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv -l 5 > $R/gpu_monitor_$G.csv 2>&1 &
export HF_HOME=$W/hf
for v in 4.57.6 5.17.0; do
    V=$X/venv-$v
    [ -x $V/bin/python ] || python3 -m venv --system-site-packages $V
    $V/bin/pip install -q "transformers==$v" accelerate "dahuffman==0.4.2" cupy-cuda12x safetensors tqdm 2>&1 | tail -1
    $V/bin/pip freeze > $R/pip_freeze_$v.txt
done
for v in 4.57.6 5.17.0; do
    for m in smoe smix; do
        log "$m, dfloat11 fixed, transformers $v"
        PYTHONPATH=$FIX $X/venv-$v/bin/python -P dfloat11_fix/gpu_moe_check.py $MODELS/$m $MODELS/${m}_df11 \
            --out $R/${m}_fixed_$v.json 2>&1 | grep -v -E "Warning|warn|it/s\]" | tail -3 | tee -a "$LOG"
    done
done
for repo in DFloat11/gemma-3-4b-it-DF11 DFloat11/Qwen3-8B-DF11; do
    n=${repo#DFloat11/}
    for v in 4.57.6 5.17.0; do
        log "$n, dfloat11 fixed, transformers $v"
        PYTHONPATH=$FIX $X/venv-$v/bin/python -P dfloat11_fix/gpu_check.py --repo $repo --out $R/${n}_fixed_$v.json 2>&1 \
            | grep --line-buffered -v -E "Warning|warn|it/s\]|^\s*$" | tail -2 | tee -a "$LOG"
    done
    python3 dfloat11_fix/compare.py results/dfloat11_fix/${n}_original_4.51.3.json $R/${n}_fixed_4.57.6.json \
        $R/${n}_fixed_5.17.0.json 2>&1 | tee -a "$LOG"
done
log "ALL DONE"
