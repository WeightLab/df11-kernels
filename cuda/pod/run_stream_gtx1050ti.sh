#!/usr/bin/env bash
# Decode launch stream check (LeanModels/DFloat11 issue #44) on the author's desktop (GTX 1050 Ti, WSL2), 2026-12-12.
# Predictions: results/gtx1050ti_stream/PREDICTIONS.md. Expects this folder at $C, the clone before the change at
# $D_OLD and after it at $D_NEW (each with a COMMIT file), a venv at $V with torch (CUDA) and cupy, a work dir $W.
set -uo pipefail
C=${C:?}; D_OLD=${D_OLD:?}; D_NEW=${D_NEW:?}; V=${V:?}; W=${W:?}
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6
cd "$C" || exit 1; R=results/gtx1050ti_stream; mkdir -p $R $W
LOG=$R/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "start; df11-kernels $(cat COMMIT); clone before $(cat $D_OLD/COMMIT), after $(cat $D_NEW/COMMIT)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -l 1 > $R/gpu_monitor.csv 2>&1 &
MON=$!
PY=$V/bin/python
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
  $PY -c "import torch,cupy,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda,'cupy',cupy.__version__,'transformers',transformers.__version__)"
  echo "df11-kernels $(cat COMMIT)"; echo "clone before $(cat $D_OLD/COMMIT)"; echo "clone after $(cat $D_NEW/COMMIT)"; } > $R/conditions.txt 2>&1
$V/bin/pip freeze > $R/pip_freeze.txt
BIN=$W/bin/df11pack
[ -x $BIN ] || { mkdir -p $W/bin && tar -C $W/bin -xzf <(curl -sSfL https://github.com/WeightLab/df11pack/releases/download/v0.1.2/df11pack-v0.1.2-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $W/bin -name df11pack -type f | head -1)
REV=c1899de289a04d12100db370d81485cdf75e47ca
[ -f $W/src06/model.safetensors ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-0.6B', revision='$REV', local_dir='$W/src06')" 2>&1 | tail -1
[ -d $W/df11_06 ] || $BIN compress $W/src06 --arch qwen3-4b -o $W/df11_06 2>&1 | grep -v -i warn | tail -2 | tee -a "$LOG"
(cd $W/src06 && sha256sum *.safetensors config.json; cd $W/df11_06 && sha256sum * ) > $R/inputs_sha256.txt
for side in before after; do
    D=$D_OLD; [ $side = after ] && D=$D_NEW
    log "stream_check, clone $side"
    PYTHONPATH=$D $PY stream_check.py --df11 $W/df11_06 --out $R/stream_$side.json > $R/stream_$side.log 2>&1
    rc=$?
    log "stream_check $side exit $rc"
    grep -E "^(official|v2) |all_pass" $R/stream_$side.log | tee -a "$LOG"
done
kill $MON
log "ALL DONE"
