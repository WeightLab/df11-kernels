#!/usr/bin/env bash
# First GPU run of the WeightLab/dfloat11 clone (now WeightLab/dfloat11-weightlab), on the author's desktop (GTX 1050 Ti, WSL2), 2026-10-26.
# Predictions: results/gtx1050ti/PREDICTIONS.md. Expects this folder at $C, the clone at $D, and a venv at $V with
# torch (CUDA). Output: results/gtx1050ti/.
set -uo pipefail
C=${C:?}; D=${D:?}; V=${V:?}; W=${W:?}
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6
cd $C; R=results/gtx1050ti; mkdir -p $R $W
LOG=$R/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "start; df11-kernels $(cat COMMIT); clone $(cat $D/COMMIT)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 1 > $R/gpu_monitor.csv 2>&1 &
MON=$!
$V/bin/pip install -q cupy-cuda12x 'dahuffman==0.4.2' tqdm 2>&1 | tail -1
PY=$V/bin/python
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,clocks.max.sm,clocks.max.mem --format=csv
  nvcc --version | tail -2; $PY -c "import torch,cupy;print('torch',torch.__version__,'cuda',torch.version.cuda,'cupy',cupy.__version__)"
  echo "df11-kernels $(cat COMMIT)"; echo "WeightLab/dfloat11 $(cat $D/COMMIT)"; } > $R/conditions.txt 2>&1
$V/bin/pip freeze > $R/pip_freeze.txt
BIN=$W/bin/df11pack
[ -x $BIN ] || { mkdir -p $W/bin && tar -C $W/bin -xzf <(curl -sSfL https://github.com/WeightLab/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $W/bin -name df11pack -type f | head -1)
REV=c1899de289a04d12100db370d81485cdf75e47ca
[ -f $W/src06/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-0.6B', revision='$REV', local_dir='$W/src06')" 2>&1 | tail -1
[ -d $W/df11_06 ] || $BIN compress $W/src06 --arch qwen3-4b -o $W/df11_06 2>&1 | grep -v -i warn | tail -2 | tee -a "$LOG"
(cd $W/src06 && sha256sum *.safetensors config.json; cd $W/df11_06 && sha256sum * ) > $R/inputs_sha256.txt
log "bench, version 2 at 10/11/12 bits"
$PY bench.py --df11 $W/df11_06 --source $W/src06 --variants 2:11 2:10 2:12 --out $R/bench_qwen3-0.6b.json 2>&1 \
    | grep -v -i warn | tee $R/bench_qwen3-0.6b.log | tee -a "$LOG"
log "bench exit ${PIPESTATUS[0]}"
log "version 1 (P3: expected not to launch), one unit"
$PY bench.py --df11 $W/df11_06 --source $W/src06 --units 1 --variants 1:12 > $R/bench_v1.log 2>&1
log "bench v1 exit $?"; tail -3 $R/bench_v1.log | tee -a "$LOG"
log "e2e, clone"
PYTHONPATH=$D $PY e2e_clone.py --df11 $W/df11_06 --tokenizer $W/src06 --out $R/e2e_clone_qwen3-0.6b.json 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee $R/e2e_clone.log | tee -a "$LOG"
log "e2e exit ${PIPESTATUS[0]}"
kill $MON
log "ALL DONE"
