#!/usr/bin/env bash
# MI300X session 4 (2026-11-26), after the s4 chain (waits for S4_DONE, so no timing overlaps): DF11's memory floor
# (floor.py) on Qwen3-0.6B and Qwen3-8B, compared with the DF11 bit sweep this script redoes first (part 4 of
# idx8-kernels' run_mi300x3.sh stopped on 8 bits; same units).
# A data point for H1 (SPEED_ACROSS_GPUS.md). Predictions: results/mi300x3/PREDICTIONS.md. Run in tmux from
# df11-kernels/cuda. Ends with FLOOR DONE.
set -uo pipefail
W=${W:-/root/w}; PY=${VENV:?VENV}/bin/python; R=results/mi300x3; mkdir -p $R; LOG=$PWD/$R/floor.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
for i in $(seq 720); do grep -q S4_DONE /root/g/out_s4/s4.log 2>/dev/null && break; tmux has-session -t =s4 2>/dev/null || break; sleep 10; done
log "start; df11-kernels $(cat COMMIT 2>/dev/null); $(grep -c S4_DONE /root/g/out_s4/s4.log) S4_DONE"
(while true; do echo "=== $(date -u +%T)"; amd-smi metric -g 0 -u -p -c 2>&1 | grep -E "GFX_ACTIVITY|SOCKET_POWER|GFX_0:|^ +CLK:" | head -4; sleep 2; done) > $R/gpu_monitor_floor.txt 2>&1 &
MON=$!
# The bit sweep of idx8-kernels' run_mi300x3.sh part 4 asked for 8 bits first, outside tables.fast_lut's 9-16, and each of
# its three runs stopped on that assert (2026-11-26); redone here with 9-12 bits, same files and settings otherwise.
log "DF11 v2 9-12 bits, Qwen3-0.6B"
$PY bench.py --df11 $W/df11_06 --source $W/src06 --variants 2:9 2:10 2:11 2:12 1:12 --repeat 3 --out $R/bench_qwen3-0.6b.json < /dev/null >> $LOG 2>&1; rc=$?
log "exit $rc; CHECK 0.6B bit for bit: $($PY -c "import json; print(json.load(open('$R/bench_qwen3-0.6b.json'))['summary']['all_bit_identical'])" 2>/dev/null || echo MISSING)"
for r in 1 2; do
  $PY bench.py --df11 $W/df11_8b --source $W/src8 --variants 2:9 2:10 2:11 2:12 --out $R/bench_qwen3-8b_r$r.json < /dev/null >> $LOG 2>&1; rc=$?
  log "exit $rc; TIME DF11 8B r$r: $($PY -c "import json; d = json.load(open('$R/bench_qwen3-8b_r$r.json')); print({k: round(v, 3) for k, v in d['summary']['total_ms'].items()}, d['summary']['all_bit_identical'])" 2>/dev/null || echo MISSING)"
done
for m in "0.6b $W/df11_06 bench_qwen3-0.6b.json" "8b $W/df11_8b bench_qwen3-8b_r1.json"; do
  set -- $m; log "floor qwen3-$1"
  $PY floor.py --df11 $2 --bench $R/$3 --out $R/floor_qwen3-$1.json < /dev/null >> $LOG 2>&1; rc=$?; log "exit $rc: floor qwen3-$1"
done
kill $MON 2>/dev/null; log "FLOOR DONE"
