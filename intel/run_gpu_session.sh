#!/usr/bin/env bash
# One GPU session on the Intel HD Graphics 500 machine. Run from the code directory, with
# ../work/qwen3-0.6b-df11 and ../source/model.safetensors next to it (see METHODOLOGY.md).
# Writes everything to results/hd500_<date>/ (fetched back afterwards). VARIANTS (DF11
# variants, space-separated) are checked bit for bit with both drivers; CONFIGS
# (variant:work-group size, comma-separated) are timed; VARIANTS="" skips the checks,
# SKIP_MUTANTS=1 the mutants, SKIP_BENCH=1 the timing. MUTANT_ONLY runs one mutant (by name),
# MUTANT_REPEAT times. A copy of idx8-kernels/intel/run_gpu_session.sh (commit c372b31)
# reduced to the DF11 steps.
set -u
PY=${PY:-$HOME/venvs/opencl/bin/python}
OUT=results/hd500_$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
ln -sfn ../work work
export IDX8_SOURCE=$PWD/../source
cond() {  # machine state, recorded before and after
  { date -u +%FT%TZ; uptime; free -m; } >> "$OUT/conditions_$1.txt"
}
{
  echo "commit $(cat COMMIT)"; uname -a; grep -m1 "model name" /proc/cpuinfo
  "$PY" -c "import sys, numpy, pyopencl; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'pyopencl', pyopencl.VERSION_TEXT)"
  RUSTICL_ENABLE=iris clinfo -l
} > "$OUT/env.txt" 2>&1
cond before
step() {  # name, command...: run, log, keep going
  local name=$1; shift
  echo "== $name: $*" | tee -a "$OUT/session.log"
  ( "$@" ) > "$OUT/$name.txt" 2>&1
  echo "   exit $?" | tee -a "$OUT/session.log"
}
step tests_intel env OPENCL_PLATFORM="Intel(R) OpenCL" "$PY" -m unittest -v test_df11_cl
[ -n "${SKIP_MUTANTS:-}" ] || step mutants_intel "$PY" mutants.py --platform "Intel(R) OpenCL" ${MUTANT_ONLY:+--only "$MUTANT_ONLY"}
for r in $(seq 2 "${MUTANT_REPEAT:-1}"); do
  step mutants_intel_repeat"$r" "$PY" mutants.py --platform "Intel(R) OpenCL" ${MUTANT_ONLY:+--only "$MUTANT_ONLY"}
done
for v in ${VARIANTS-df11p df11m11 df11m12}; do
  step check_df11_intel_"$v" "$PY" check_df11.py work/qwen3-0.6b-df11 ../source --platform "Intel(R) OpenCL" --variant "$v" --out "$OUT/check_df11_intel_$v.json"
  step check_df11_rusticl_"$v" env RUSTICL_ENABLE=iris "$PY" check_df11.py work/qwen3-0.6b-df11 ../source --platform rusticl --variant "$v" --out "$OUT/check_df11_rusticl_$v.json"
done
[ -n "${SKIP_BENCH:-}" ] || step bench_df11_intel "$PY" bench_df11.py work/qwen3-0.6b-df11 ../source --platform "Intel(R) OpenCL" --configs "${CONFIGS:-df11m11:256}" --out "$OUT/bench_df11_intel.json"
cond after
echo "ALL DONE $OUT" | tee -a "$OUT/session.log"
