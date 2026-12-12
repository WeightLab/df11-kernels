set -u
B=$HOME/compression/runs/df11_gtx1050ti; C=$B/code/df11k/cuda; R=$C/results/gtx1050ti
cp <work>/bf16_token.py $C/;  # <work>: the author's working copy (path removed 2026-12-12); not runnable as written
 echo e819c68 > $C/COMMIT
cd $C
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv -l 1 > $R/gpu_monitor_bf16.csv 2>&1 &
M=$!
echo "[$(date -u +%FT%TZ)] bf16_token, df11-kernels e819c68" | tee $R/bf16_token.log
$HOME/venv_gpu/bin/python bf16_token.py --model $B/work/src06 --out $R/bf16_token_qwen3-0.6b.json 2>&1 | grep -v -E "Warning|Loading|generation flags|Setting" | tee -a $R/bf16_token.log
echo "[$(date -u +%FT%TZ)] exit ${PIPESTATUS[0]}" | tee -a $R/bf16_token.log
kill $M
awk -F', ' 'NR>1 {print $6}' $R/gpu_monitor_bf16.csv | sort | uniq -c | sort -k2 -n | tail -15
