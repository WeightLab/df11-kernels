#!/usr/bin/env bash
# One GPU session settling mingyi456's review points on DFloat11 PR #43 (2026-09-30).
# Predictions: pr43/PREDICTIONS.md, committed before the run. Nothing here posts anything.
# Layout on the pod: /root/df11-new-decoders (this repo), /root/df11pack (to build the
# command), /root/dfl/<branch>/dfloat11 (the DFloat11 branches, from git archive).
#   S1 the gaps over-read under compute-sanitizer, one unit, exact buffers (0.5.0's kernel)
#   S2 the plain workflow (from_pretrained + one forward) under compute-sanitizer, 0.5.0
#      and the gaps branch
#   S3 the import fix alone (pr43-a-import) on transformers 4.51.3, 4.57.6, 5.0.0, 5.17.0
#   S4 the import fix on a real release (Qwen3-8B-DF11) against 0.5.0 on 4.51.3
#   S5 fail loudly (pr43-b-fail-loud, pr43-ab): the 20 official releases, headers only
#   S6 a tiny MoE on transformers 5.17: import fix alone vs import + fail loudly
#   S7 compress_model's correctness check with the gaps branch (its padding hunk)
#   S8 Qwen3-30B-A3B: BF16 control; the fix branch end to end (routed experts); the cost
#      of decoding routed experts vs all experts
set -uo pipefail
cd /root/df11-new-decoders || exit 1
R=results/pr43; mkdir -p $R; W=/root/w; X=/root/x; mkdir -p $W $X
LOG=$PWD/$R/session.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
[ -s COMMIT ] || { echo "FAILED: no COMMIT file"; exit 1; }
log "start; df11-new-decoders $(cat COMMIT); DFloat11 branches $(cat /root/dfl/BRANCHES); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 5 > $R/gpu_monitor.csv 2>&1 &
MON=$!
CS=$(command -v compute-sanitizer || ls /usr/local/cuda*/bin/compute-sanitizer 2>/dev/null | head -1)
[ -x "$CS" ] || { log "FAILED: no compute-sanitizer"; exit 1; }
log "compute-sanitizer: $($CS --version | tail -1)"

venv() {   # name transformers-version
    local v=$X/v$1
    [ -x $v/bin/python ] || python3 -m venv --system-site-packages $v
    $v/bin/pip install -q "transformers==$2" accelerate safetensors 'dahuffman==0.4.2' cupy-cuda12x \
        huggingface_hub numpy packaging || { log "FAILED: pip ($1)"; exit 1; }
    $v/bin/pip install -q --no-deps 'dfloat11==0.5.0' || { log "FAILED: pip dfloat11 ($1)"; exit 1; }
    $v/bin/pip freeze > $R/pip_freeze_$1.txt
}
venv 451 4.51.3; venv 457 4.57.6; venv 500 5.0.0; venv 517 5.17.0
P451=$X/v451/bin/python; P457=$X/v457/bin/python; P517=$X/v517/bin/python
B=/root/dfl                      # B/<branch> holds a dfloat11 package; PYTHONPATH=$B/<branch>

# S1
for m in exact 00 ff; do
    log "S1 sanitizer, one unit, gaps $m"
    $CS --tool memcheck --print-limit 100 $P451 -P pr43/sanitizer_gaps.py --gaps $m --out $R/s1_gaps_$m.json \
        > $R/s1_gaps_$m.log 2>&1
    log "  exit $?; invalid reads reported: $(grep -c 'Invalid __global__ read' $R/s1_gaps_$m.log)"
done

# S2
for b in release pr43-c-gaps; do
    pp=""; [ $b = release ] || pp=$B/$b
    log "S2 sanitizer, plain from_pretrained + forward, dfloat11 $b"
    PYTHONPATH=$pp PYTORCH_NO_CUDA_MEMORY_CACHING=1 $CS --tool memcheck --print-limit 100000 \
        $P451 -P pr43/sanitizer_plain.py --repo DFloat11/Qwen3-4B-DF11 > $R/s2_plain_$b.log 2>&1
    log "  exit $?; invalid reads reported: $(grep -c 'Invalid __global__ read' $R/s2_plain_$b.log); of 1 byte: $(grep -A1 'Invalid __global__ read' $R/s2_plain_$b.log | grep -c 'size 1')"
done

# S3
for v in 451 457 500 517; do
    py=$X/v$v/bin/python
    log "S3 import fix, transformers $v"
    PYTHONPATH=$B/pr43-a-import $py -P pr43/import_check.py --out $R/s3_import_$v.json > $R/s3_import_$v.log 2>&1
    log "  exit $?"
done

# S4
log "S4 Qwen3-8B-DF11: 0.5.0 on 4.51.3 (baseline), the import fix on 4.51.3, 4.57.6, 5.0.0, 5.17.0"
$P451 -P dfloat11_fix/gpu_check.py --repo DFloat11/Qwen3-8B-DF11 --out $R/s4_release_451.json > $R/s4_release_451.log 2>&1
log "  baseline exit $?"
for v in 451 457 500 517; do
    PYTHONPATH=$B/pr43-a-import $X/v$v/bin/python -P dfloat11_fix/gpu_check.py --repo DFloat11/Qwen3-8B-DF11 \
        --out $R/s4_import_$v.json > $R/s4_import_$v.log 2>&1
    log "  import fix, $v: exit $?"
done
$P451 dfloat11_fix/compare.py $R/s4_release_451.json $R/s4_import_*.json | tee -a "$LOG"

# S5 (headers only: no weights)
log "S5 fail loudly on the 20 releases"
REPOS=$(awk 'NR>2 && $1 ~ /-DF11$/ {print "DFloat11/"$1}' results/transformers5/release_load_check.txt | sort -u)
$P451 dfloat11_fix/fetch_headers.py $W/headers.json $REPOS > $R/s5_fetch.log 2>&1 || { log "FAILED: fetch headers"; exit 1; }
for combo in "451 pr43-b-fail-loud" "457 pr43-b-fail-loud" "517 pr43-ab" "451 release" "457 release"; do
    set -- $combo; pp=""; [ $2 = release ] || pp=$B/$2
    PYTHONPATH=$pp $X/v$1/bin/python -P dfloat11_fix/release_load_check.py $W/headers.json \
        results/transformers5/df11_configs $REPOS > $R/s5_${2}_$1.txt 2>&1
    log "  $2 on $1: exit $?"
done

# S6
log "S6 tiny MoE"
command -v cargo > /dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null 2>&1; }
export PATH=$HOME/.cargo/bin:$PATH
(cd /root/df11pack && cargo build --release -q) || { log "FAILED: cargo build"; exit 1; }
BIN=/root/df11pack/target/release/df11pack
$P457 -P pr43/moe_silent_check.py make $W/tmoe > $R/s6_make.log 2>&1 || { log "FAILED: make tmoe"; exit 1; }
$BIN compress $W/tmoe --arch pr43/arch/qwen3-moe-per-expert.toml -o $W/tmoe_df11 > $R/s6_compress.log 2>&1 \
    || { log "FAILED: compress tmoe"; exit 1; }
for b in pr43-a-import pr43-ab; do
    PYTHONPATH=$B/$b $P517 -P pr43/moe_silent_check.py load $W/tmoe_df11 --out $R/s6_$b.json > $R/s6_$b.log 2>&1
    log "  $b: exit $?"
done

# S7
log "S7 compress_model's correctness check, gaps branch, transformers 4.51.3"
PYTHONPATH=$B/pr43-c-gaps $P451 -P pr43/compress_gpu_check.py $W/cc_out > $R/s7_compress_check.log 2>&1
log "  exit $?"

# S8
S=$W/qwen3-30b-a3b; QREV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39   # as idx8-decode's Result 9
log "S8 Qwen3-30B-A3B download"
$P517 -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-30B-A3B', revision='$QREV', local_dir='$S', max_workers=16)" > $R/s8_download.log 2>&1 \
    || { log "FAILED: download"; exit 1; }
log "S8 BF16 control (transformers 5.17)"
$P517 -P pr43/moe_e2e.py --mode bf16 --source $S --out $R/s8_bf16.json > $R/s8_bf16.log 2>&1 || { log "FAILED: bf16 control"; exit 1; }
log "S8 compress: per expert, and one unit per layer of experts"
$BIN compress $S --arch pr43/arch/qwen3-moe-per-expert.toml -o $W/q30_per_expert > $R/s8_compress_per_expert.log 2>&1 \
    || { log "FAILED: compress per expert"; exit 1; }
$BIN compress $S --arch pr43/arch/qwen3-moe-layer-experts.toml -o $W/q30_per_layer > $R/s8_compress_per_layer.log 2>&1 \
    || { log "FAILED: compress per layer"; exit 1; }
log "S8 the fix branch end to end (routed experts)"
PYTHONPATH=$B/fix-transformers-compat $P517 -P pr43/moe_e2e.py --mode df11 --df11 $W/q30_per_expert --source $S \
    --control $R/s8_bf16.json --out $R/s8_df11_routed.json > $R/s8_df11_routed.log 2>&1
log "  exit $?"
log "S8 decode cost per step: routed vs all experts"
$P517 -P pr43/moe_decode_cost.py --per-expert $W/q30_per_expert --per-layer $W/q30_per_layer \
    --control $R/s8_bf16.json --out $R/s8_decode_cost.json > $R/s8_decode_cost.log 2>&1
log "  exit $?"
kill $MON
sed -i "s#$W/#<workdir>/#g; s#$X/#<x>/#g; s#/root/#<root>/#g" $R/*.log $R/*.txt 2>/dev/null
log "ALL DONE"
