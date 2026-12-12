#!/usr/bin/env bash
# dfloat11-weightlab at its review-fix commits on the author's desktop (GTX 1050 Ti, WSL2), 2026-12-12: stream_check,
# e2e_clone and check_idx8_clone. Predictions: results/gtx1050ti_head/PREDICTIONS.md. Expects this folder at $C, the
# clone at $D (with a COMMIT file), a venv at $V with torch (CUDA) and cupy, a work dir $W.
set -uo pipefail
C=${C:?}; D=${D:?}; V=${V:?}; W=${W:?}
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6
cd "$C" || exit 1; R=results/gtx1050ti_head; mkdir -p $R $W
LOG=$R/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "start; df11-kernels $(cat COMMIT); clone $(cat $D/COMMIT)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -l 1 > $R/gpu_monitor.csv 2>&1 &
MON=$!
PY=$V/bin/python
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
  $PY -c "import torch,cupy,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda,'cupy',cupy.__version__,'transformers',transformers.__version__)"
  echo "df11-kernels $(cat COMMIT)"; echo "dfloat11-weightlab $(cat $D/COMMIT)"; } > $R/conditions.txt 2>&1
$V/bin/pip freeze > $R/pip_freeze.txt
BIN=$W/bin/df11pack
[ -x $BIN ] || { mkdir -p $W/bin && tar -C $W/bin -xzf <(curl -sSfL https://github.com/WeightLab/df11pack/releases/download/v0.1.2/df11pack-v0.1.2-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $W/bin -name df11pack -type f | head -1)
REV=c1899de289a04d12100db370d81485cdf75e47ca
[ -f $W/src06/model.safetensors ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-0.6B', revision='$REV', local_dir='$W/src06')" 2>&1 | tail -1
[ -d $W/df11_06 ] || $BIN compress $W/src06 --arch qwen3-4b -o $W/df11_06 2>&1 | grep -v -i warn | tail -2 | tee -a "$LOG"
[ -d $W/idx8_06 ] || $BIN compress $W/src06 --arch qwen3-4b --index idx8 --idx8-block 64 -o $W/idx8_06 2>&1 \
    | grep -v -i warn | tail -2 | tee -a "$LOG"
(cd $W/src06 && sha256sum *.safetensors config.json; cd $W/df11_06 && sha256sum *; cd $W/idx8_06 && sha256sum *) \
    > $R/inputs_sha256.txt
log "stream_check"
PYTHONPATH=$D $PY stream_check.py --df11 $W/df11_06 --out $R/stream.json > $R/stream.log 2>&1
rc=$?; log "stream_check exit $rc"; grep -E "^(official|v2) |all_pass" $R/stream.log | tee -a "$LOG"
log "e2e_clone"
PYTHONPATH=$D $PY e2e_clone.py --df11 $W/df11_06 --tokenizer $W/src06 --out $R/e2e_clone.json > $R/e2e_clone.log 2>&1
rc=$?; log "e2e_clone exit $rc"; tail -6 $R/e2e_clone.log | tee -a "$LOG"
log "check_idx8_clone"
PYTHONPATH=$D $PY check_idx8_clone.py --idx8 $W/idx8_06 --source $W/src06 --out $R/check_idx8_clone.json \
    > $R/check_idx8_clone.log 2>&1
rc=$?; log "check_idx8_clone exit $rc"; tail -4 $R/check_idx8_clone.log | tee -a "$LOG"
kill $MON
log "ALL DONE"
