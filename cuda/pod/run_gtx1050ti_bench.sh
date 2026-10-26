#!/usr/bin/env bash
# Second part of the 2026-10-26 desktop session: bench.py (rerun: in run_gtx1050ti.sh it found no installed dfloat11
# package for decode.ptx, so it now takes the clone's, sha256 in conditions_bench.txt) and floor.py. Same layout and
# variables as run_gtx1050ti.sh, whose work directory it reuses. Output: results/gtx1050ti/.
set -uo pipefail
C=${C:?}; D=${D:?}; V=${V:?}; W=${W:?}
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6
cd $C; R=results/gtx1050ti; PY=$V/bin/python
LOG=$R/run_bench.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "start; df11-kernels $(cat COMMIT); clone $(cat $D/COMMIT)"
{ date -u +%FT%TZ; sha256sum $D/dfloat11/decode.ptx | sed "s| .*/| |"; echo "df11-kernels $(cat COMMIT)"; } > $R/conditions_bench.txt
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 1 > $R/gpu_monitor_bench.csv 2>&1 &
MON=$!
log "bench, version 2 at 11/10/12 bits"
PYTHONPATH=$D $PY bench.py --df11 $W/df11_06 --source $W/src06 --variants 2:11 2:10 2:12 \
    --out $R/bench_qwen3-0.6b.json 2>&1 | grep -v -i warn | tee $R/bench_qwen3-0.6b.log | tee -a "$LOG"
log "bench exit ${PIPESTATUS[0]}"
log "version 1 (P3: expected not to launch), one unit"
PYTHONPATH=$D $PY bench.py --df11 $W/df11_06 --source $W/src06 --units 1 --variants 1:12 > $R/bench_v1.log 2>&1
log "bench v1 exit $?"; tail -3 $R/bench_v1.log | tee -a "$LOG"
log "floor"
$PY floor.py --df11 $W/df11_06 --bench $R/bench_qwen3-0.6b.json --out $R/floor_qwen3-0.6b.json 2>&1 \
    | tee $R/floor_qwen3-0.6b.log | tee -a "$LOG"
log "floor exit ${PIPESTATUS[0]}"
kill $MON
log "ALL DONE"
