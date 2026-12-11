#!/usr/bin/env bash
# Queue for repo-pipeline cells (prepare + adapt + evaluate). At most MAXJ concurrent cells, and a new cell starts only
# when the GPU has >= MINFREE MiB free (shared with the Mirage jobs; an OOM run is never resumed, see xr2s_runs/_failed).
B=/mnt/data-hdd/chiyounk/xbench2; Q=$B/xr2s_runs/queue.txt; R=$B/xr2s_runs; L=$B/logs/xr2s; MAXJ=${MAXJ:-3}; MINFREE=${MINFREE:-5000}
while read -r j; do
  [ -z "$j" ] && continue
  [ -f "$R/$j/EVALUATION_FINISHED.json" ] && continue
  [ -e "$R/$j" ] && { echo "$(date +%T) skip existing $j" >> $L/_sched.log; continue; }
  while [ "$(pgrep -u chiyounk -fc 'python3 -u xb_run.py')" -ge "$MAXJ" ] || \
        [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt "$MINFREE" ]; do sleep 30; done
  IFS=_ read -r task robot seed <<< "$j"
  ( $B/run_xr2s.sh $L/$j.log prepare --task $task --robot $robot --run-dir $R/$j --config $R/cfg/${task}_${seed}.json && \
    $B/run_xr2s.sh $L/$j.log run --run-dir $R/$j ) &
  echo "$(date +%T) launched $j" >> $L/_sched.log
  sleep 180
done < $Q
wait
echo "$(date +%T) ALLDONE" >> $L/_sched.log
