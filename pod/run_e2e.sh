#!/usr/bin/env bash
# End to end through the official dfloat11 package (e2e_dfloat11.py): Qwen3-0.6B, then
# Qwen3-8B, compressed by df11pack 0.1.0 in its default mode, generating with the
# package's kernel and then with integration.patch_dfloat11(). Output: results/e2e/.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}
R=results/e2e; mkdir -p $R $W $X
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/ /_/g')
LOG=$R/run_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start, commit $(cat COMMIT 2>/dev/null || echo unknown); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor_$G.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
# transformers 4: dfloat11 0.5.0 does not import with transformers 5
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub accelerate 'transformers==4.57.6' "dfloat11==0.5.0" 2>&1 | tail -1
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
e2e() {   # name, DF11 dir, source dir
    log "$1"
    $PY e2e_dfloat11.py --df11 $2 --tokenizer $3 --out $R/e2e_$1_$G.json 2>&1 \
        | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"
}
# Qwen3-0.6B first: a few minutes, and it shows whether the patch works in this package.
fetch Qwen/Qwen3-0.6B main $W/src06
[ -d $W/df11_06 ] || $BIN compress $W/src06 --arch qwen3-4b -o $W/df11_06 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
e2e qwen3-0.6b $W/df11_06 $W/src06
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $W/src8
[ -d $W/df11_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/df11_8b 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
e2e qwen3-8b $W/df11_8b $W/src8
log "ALL DONE"
