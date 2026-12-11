#!/usr/bin/env bash
# Queue for the 2026-12-09 stage-analysis runs (repo ablations + xbench variants). Job = task_robot_sN_G.
# At most MAXJ concurrent xb_run cells; a new one starts only when the GPU has >= MINFREE MiB free. Never resumes a
# directory that already exists (crashed runs are moved by hand to xr2s_abl/_failed).
B=/mnt/data-hdd/chiyounk/xbench2; Q=$B/xr2s_abl/queue.txt; R=$B/xr2s_abl; L=$B/logs/abl; MAXJ=${MAXJ:-6}; MINFREE=${MINFREE:-4500}
export XB_EVAL_TRACE=1 OMP_NUM_THREADS=3
mapfile -t JOBS < $Q
for j in "${JOBS[@]}"; do
  [ -z "$j" ] && continue
  [ -e "$R/$j" ] && { echo "$(date +%T) skip existing $j" >> $L/_sched.log; continue; }
  while [ "$(pgrep -u chiyounk -fc 'python3 -u xb_run.py')" -ge "$MAXJ" ] || \
        [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -lt "$MINFREE" ]; do sleep 30; done
  IFS=_ read -r task robot seed grp <<< "$j"
  ( $B/run_xr2s.sh $L/$j.log prepare --task $task --robot $robot --run-dir $R/$j --config $R/cfg/${task}_${seed}_${grp}.json && \
    $B/run_xr2s.sh $L/$j.log run --run-dir $R/$j ) &
  echo "$(date +%T) launched $j" >> $L/_sched.log
  sleep 120
done
wait
echo "$(date +%T) ALLDONE" >> $L/_sched.log
