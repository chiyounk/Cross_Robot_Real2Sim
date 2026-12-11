#!/usr/bin/env bash
# Run all Mirage reproduction configs in jobs.txt, 4 at a time; skip jobs that already have target.txt.
B=/mnt/data-hdd/chiyounk/xbench2; R=$B/mirage_runs/repro
cd $R
xargs -P 4 -I{} bash -c 'if [ -s '"$R"'/{}/target.txt ]; then exit 0; fi; rm -rf '"$R"'/{}; '"$B"'/run_mirage.sh '"$R"'/cfg/{}.yaml '"$B"'/logs/repro/{}.log' < jobs.txt
echo ALLDONE $(date -u +%FT%TZ) >> $B/logs/repro/_runner.log
