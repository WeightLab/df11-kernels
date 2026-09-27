#!/usr/bin/env bash
# The DFloat11 transformers-compat fix on a GPU (dfloat11_fix/gpu_check.py), on two official
# releases: DFloat11/gemma-3-4b-it-DF11 (renamed in transformers >= 4.52) and
# DFloat11/Qwen3-8B-DF11. Baseline: the original dfloat11 0.5.0 on transformers 4.51.3.
# Needs the fixed DFloat11 source in $FIX (a copy of the fix/transformers-compat branch).
# Output: results/dfloat11_fix/.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}; FIX=${FIX:-/root/DFloat11}
R=results/dfloat11_fix; mkdir -p $R $W $X
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/ /_/g')
LOG=$R/run_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start, commit $(cat COMMIT 2>/dev/null || echo unknown), fix $(cat $FIX/COMMIT 2>/dev/null || echo unknown); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv -l 5 > $R/gpu_monitor_$G.csv 2>&1 &
export HF_HOME=$W/hf HF_HUB_ENABLE_HF_TRANSFER=0
for v in 4.51.3 4.57.6 5.17.0; do
    V=$X/venv-$v
    [ -x $V/bin/python ] || python3 -m venv --system-site-packages $V
    $V/bin/pip install -q "transformers==$v" accelerate "dahuffman==0.4.2" cupy-cuda12x safetensors tqdm 2>&1 | tail -1
    $V/bin/pip install -q --no-deps "dfloat11==0.5.0" 2>&1 | tail -1
    $V/bin/pip freeze > $R/pip_freeze_$v.txt
done
run() {   # transformers version, original|fixed, repo
    local v=$1 d=$2 repo=$3 n=${3#DFloat11/}
    local PP=""; [ $d = fixed ] && PP=$FIX
    log "$n, dfloat11 $d, transformers $v"
    PYTHONPATH=$PP $X/venv-$v/bin/python -P dfloat11_fix/gpu_check.py --repo $repo --out $R/${n}_${d}_$v.json 2>&1 \
        | grep --line-buffered -v -E "Warning|warn|it/s\]|^\s*$" | tail -5 | tee -a "$LOG"
}
for repo in DFloat11/gemma-3-4b-it-DF11 DFloat11/Qwen3-8B-DF11; do
    run 4.51.3 original $repo
    run 4.51.3 fixed $repo
    run 4.57.6 fixed $repo
    run 5.17.0 fixed $repo
    run 5.17.0 original $repo   # the failure being fixed, on the real release
    n=${repo#DFloat11/}
    python3 dfloat11_fix/compare.py $R/${n}_original_4.51.3.json $R/${n}_fixed_4.51.3.json $R/${n}_fixed_4.57.6.json \
        $R/${n}_fixed_5.17.0.json $R/${n}_original_5.17.0.json 2>&1 | tee -a "$LOG"
done
log "ALL DONE"
