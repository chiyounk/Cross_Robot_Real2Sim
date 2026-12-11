#!/usr/bin/env bash
# Run the ROS-free Mirage cross-painting configs in jobs_simcp.txt, 2 at a time; skip jobs whose target.txt has all rollouts.
B=/mnt/data-hdd/chiyounk/xbench2; R=$B/mirage_runs/repro
cd $R
xargs -P 2 -I{} bash -c 'if [ "$(python3 '"$B"'/mirage_count.py '"$R"'/{}/target.txt 2>/dev/null)" != "" ] && [ "$(python3 '"$B"'/mirage_count.py '"$R"'/{}/target.txt 2>/dev/null)" != PARTIAL ]; then exit 0; fi; rm -rf '"$R"'/{}; '"$B"'/run_mirage_simcp.sh '"$R"'/cfg/{}.yaml '"$B"'/logs/repro/{}.log' < jobs_simcp.txt
echo ALLDONE_SIMCP $(date -u +%FT%TZ) >> $B/logs/repro/_runner.log
