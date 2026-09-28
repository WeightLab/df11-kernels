#!/usr/bin/env bash
# The fused DF11 decode + matvec (df11_kernels.py Df11FusedMatvec, bench_fused.py) on standard
# DF11 files written by df11pack 0.1.0 in its default mode: Qwen3-0.6B (layers) first, a quick
# check, then Qwen3-8B. Output: results/fused/ (the 2026-09-28 run was moved to idx8-decode, results/df11_fused/).
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}
R=results/fused; mkdir -p $R $W $X
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/ /_/g')
LOG=$R/run_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start, commit $(cat COMMIT 2>/dev/null || echo unknown); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor_$G.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub 2>&1 | tail -1
$X/venv/bin/pip install -q "dfloat11==0.5.0" --no-deps 2>&1 | tail -1         # decode.ptx, for the official decode
PY=$X/venv/bin/python
$X/venv/bin/pip freeze > $R/pip_freeze_$G.txt
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
fetch() {
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', max_workers=16)" 2>&1 | tail -1
}
fetch Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca $W/src06
[ -d $W/df11_06 ] || $BIN compress $W/src06 --arch qwen3-4b -o $W/df11_06 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
log "CPU tests of the row split (test_fused) on Qwen3-0.6B"
DF11_DIR=$W/df11_06 SOURCE_DIR=$W/src06 $PY -B -m unittest test_fused 2>&1 | tail -3 | tee -a "$LOG"
log "Qwen3-0.6B"
$PY bench_fused.py --df11 $W/df11_06 --source $W/src06 --out $R/fused_qwen3-0.6b_$G${TAG:-}.json 2>&1 | grep -v -i warn | tee -a "$LOG"
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $W/src8
[ -d $W/df11_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/df11_8b 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
log "Qwen3-8B"
$PY bench_fused.py --df11 $W/df11_8b --source $W/src8 --out $R/fused_qwen3-8b_$G${TAG:-}.json 2>&1 | grep -v -i warn | tee -a "$LOG"
log "ALL DONE"
