#!/usr/bin/env bash
# ./run.sh   regions, metrics, Table S1, statistics, Figures 1-3 and the repeat scans
set -euo pipefail
cd "$(dirname "$0")/src"
python3 regions.py patients
python3 regions.py controls
python3 metrics.py
python3 table_S1.py
python3 stats.py
for f in fig1 fig2 fig3; do python3 "$f.py"; done
if [ -f "${DATA:-../data}/private/followup.csv" ]; then python3 followup.py; fi
