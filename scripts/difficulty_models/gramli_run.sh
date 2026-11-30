#!/usr/bin/env bash
# Wait up to 20 min for ~7 GB of free GPU, then serve the Gramli LoRA and score (partial offload if the room never comes).
cd ~/llm_routing
LOG=runs/logs/gramli.log; : > $LOG
start=$(date +%s); NGL=99; CTX=32768; PAR=16
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); free=$((15360 - used))
  echo "$(date -u +%H:%M:%S) free ${free} MiB" >> $LOG
  [ $free -ge 7000 ] && break
  if [ $(( $(date +%s) - start )) -ge 1200 ]; then NGL=$(( (free - 1200) / 140 )); [ $NGL -lt 0 ] && NGL=0; CTX=8192; PAR=8; break; fi
  sleep 30
done
echo "serving: ngl=$NGL par=$PAR ctx=$CTX" >> $LOG
bash scripts/difficulty_models/gramli_serve.sh $NGL $PAR $CTX >> $LOG 2>&1 || { echo SERVE_FAILED >> $LOG; exit 1; }
left=$(( 55 - ( $(date +%s) - start ) / 60 )); [ $left -lt 5 ] && left=5
nice -n 5 taskset -c 0,1 .venv_bert/bin/python scripts/difficulty_models/gramli.py --url http://127.0.0.1:8097 --minutes $left --workers $PAR >> $LOG 2>&1
docker rm -f llmr_gramli >/dev/null 2>&1
echo GRAMLI_DONE >> $LOG
