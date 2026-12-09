#!/bin/bash
# Part B of the reproduction: out-of-distribution retraining and network-size transfer (Section VII-E).
# Usage: bash tools/run_part_b.sh /path/to/python
set -e
PY=${1:-python3}
for g in cat geo; do
  $PY -W ignore src/ood.py fit $g > /dev/null
  $PY -W ignore src/ood.py run $g 0 1 > /dev/null
  echo "out-of-distribution group '$g' re-run"
done
for t in small large; do
  $PY -W ignore src/netsize.py $t 0 1 > /dev/null
  cp outputs/records_${t}_test_w0.jsonl outputs/records_${t}_test.jsonl
  echo "network '$t' re-run"
done
$PY -W ignore src/final_report.py > /dev/null && echo "tables rebuilt"
