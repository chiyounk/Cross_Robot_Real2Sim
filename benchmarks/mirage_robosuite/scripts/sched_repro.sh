#!/usr/bin/env bash
# Launch Mirage repro jobs from queue.txt in order, keeping at most MAXJ jobs running (counted by source-server processes).
# Skips jobs that are complete or already running. naive/mirage use the official runner; simcp uses the cross-painting copy.
B=/mnt/data-hdd/chiyounk/xbench2; R=$B/mirage_runs/repro; L=$B/logs/repro; MAXJ=${MAXJ:-8}
while read -r j; do
  [ -z "$j" ] && continue
  c=$(python3 $B/mirage_count.py $R/$j/target.txt 2>/dev/null); [ -n "$c" ] && [ "$c" != PARTIAL ] && continue
  pgrep -u chiyounk -f "repro/cfg/$j.yaml" >/dev/null && continue
  while [ "$(pgrep -u chiyounk -fc evaluate_policy_demo_source_robot_server)" -ge "$MAXJ" ]; do sleep 15; done
  rm -rf $R/$j
  case $j in *_simcp_*) run=$B/run_mirage_simcp.sh;; *) run=$B/run_mirage.sh;; esac
  setsid nohup $run $R/cfg/$j.yaml $L/$j.log > /dev/null 2>&1 < /dev/null &
  echo "$(date -u +%T) launched $j" >> $L/_sched.log
  sleep 20
done < $R/queue.txt
while pgrep -u chiyounk -f evaluate_policy_demo_source_robot_server >/dev/null; do sleep 30; done
echo "ALLDONE $(date -u +%FT%TZ)" >> $L/_runner.log
