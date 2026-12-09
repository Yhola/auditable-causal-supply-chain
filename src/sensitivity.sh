#!/bin/sh
# Prespecified stress tests of FROZEN policies: A buffers x0.5, B backorder cost x2, C both. Same 400 test cases.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 ACSC_SKIP_DO=1
for spec in ${SCENARIOS:-sensA sensB sensC}; do
  set -- $spec   # buffers and backorder cost come from data/processed/network_$1/sim_override.json
  python3 -W ignore src/cases.py run $1 all 0 2 & python3 -W ignore src/cases.py run $1 all 1 2; wait
  n=$(ls data/processed/cases/$1 | wc -l); [ "$n" -eq 400 ] || { echo "$1 truth incomplete ($n)" >> outputs/sensitivity.log; exit 1; }
  python3 -W ignore src/netsize.py $1 0 2 & python3 -W ignore src/netsize.py $1 1 2; wait
  cat outputs/records_$1_test_w0.jsonl outputs/records_$1_test_w1.jsonl > outputs/records_$1_test.jsonl
  echo "$1 done" >> outputs/sensitivity.log
done
