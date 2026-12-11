#!/usr/bin/env bash
# Launch SmolVLA Mirage jobs from mirage_runs/vla/queue.txt ("name mode"), at most MAXJ concurrent (counted by source-server processes).
B=/mnt/data-hdd/chiyounk/xbench2; V=$B/mirage_runs/vla; L=$B/logs/vla; MAXJ=${MAXJ:-6}
while read -r j mode; do
  [ -z "$j" ] && continue
  f=$V/$j/target.txt; [ "$mode" = source ] && f=$V/$j/source.txt
  c=$(python3 $B/mirage_count.py $f 2>/dev/null); [ -n "$c" ] && [ "$c" != PARTIAL ] && continue
  pgrep -u chiyounk -f "vla/$j( |$)|cfg/$j\.yaml" >/dev/null && continue
  while [ "$(pgrep -u chiyounk -fc evaluate_policy_demo_source_robot_serve[r])" -ge "$MAXJ" ]; do sleep 15; done
  rm -rf "${V:?}/${j:?}"
  case $mode in
    source) set -- ${j//_/ }; setsid nohup $B/run_vla_source.sh $1 ${4#s} $V/$j $L/$j.log > /dev/null 2>&1 < /dev/null & ;;
    simcp) setsid nohup $B/run_mirage_vla.sh $V/cfg/$j.yaml $L/$j.log simcp > /dev/null 2>&1 < /dev/null & ;;
    *) setsid nohup $B/run_mirage_vla.sh $V/cfg/$j.yaml $L/$j.log > /dev/null 2>&1 < /dev/null & ;;
  esac
  echo "$(date -u +%T) launched $j ($mode)" >> $L/_sched.log
  sleep 25
done < $V/queue.txt
while pgrep -u chiyounk -f evaluate_policy_demo_source_robot_serve[r] >/dev/null; do sleep 30; done
echo "ALLDONE $(date -u +%FT%TZ)" >> $L/_sched.log
