B=$HOME/compression/runs/df11_gtx1050ti; C=$B/code/df11k/cuda; R=$C/results/gtx1050ti
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6
cd $C
{ echo "[$(date -u +%FT%TZ)] ncu $(ncu --version | tail -1)"
PYTHONPATH=$B/code/dfloat11 ncu --section SpeedOfLight --section Occupancy --section LaunchStats -k regex:"^(decode|df11_decode_fast2)$" -c 6 \
  $HOME/venv_gpu/bin/python bench.py --df11 $B/work/df11_06 --source $B/work/src06 --units 3 --repeat 1 --variants 2:11 2>&1
echo "[$(date -u +%FT%TZ)] exit $?"; } > $R/ncu_sol.log 2>&1
grep -v -i warn $R/ncu_sol.log | sed 's|/home/<wsl-user>/|~/|g' | head -150
