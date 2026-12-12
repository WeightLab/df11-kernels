#!/usr/bin/env bash
# Positive control for the non-default-stream check (LeanModels/DFloat11 issue #44), the author's desktop, 2026-12-12.
# Predictions: results/gtx1050ti_stream_control/PREDICTIONS.md. Same inputs as run_stream_gtx1050ti.sh: this folder at
# $C, clones at $D_OLD and $D_NEW (each with a COMMIT file), venv $V, work dir $W holding df11_06 from that run.
set -uo pipefail
C=${C:?}; D_OLD=${D_OLD:?}; D_NEW=${D_NEW:?}; V=${V:?}; W=${W:?}
cd "$C" || exit 1; R=results/gtx1050ti_stream_control; mkdir -p $R
LOG=$R/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "start; df11-kernels $(cat COMMIT); clone before $(cat $D_OLD/COMMIT), after $(cat $D_NEW/COMMIT)"
[ -f $W/df11_06/config.json ] || { log "missing $W/df11_06 (run run_stream_gtx1050ti.sh first)"; exit 1; }
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -l 1 > $R/gpu_monitor.csv 2>&1 &
MON=$!
PY=$V/bin/python
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
  $PY -c "import torch,cupy,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda,'cupy',cupy.__version__,'transformers',transformers.__version__)"
  echo "df11-kernels $(cat COMMIT)"; echo "clone before $(cat $D_OLD/COMMIT)"; echo "clone after $(cat $D_NEW/COMMIT)"; } > $R/conditions.txt 2>&1
(cd $W/df11_06 && sha256sum *) > $R/inputs_sha256.txt
for side in before after; do
    D=$D_OLD; [ $side = after ] && D=$D_NEW
    log "stream_control_check (warm ${WARM:-0}), clone $side"
    PYTHONPATH=$D $PY stream_control_check.py --df11 $W/df11_06 --warm ${WARM:-0} --out $R/control${TAG:-}_$side.json > $R/control${TAG:-}_$side.log 2>&1
    rc=$?
    log "stream_control_check $side exit $rc"
    grep -E "^(official|v2|C3) " $R/control${TAG:-}_$side.log | tee -a "$LOG"
done
kill $MON
log "ALL DONE"
