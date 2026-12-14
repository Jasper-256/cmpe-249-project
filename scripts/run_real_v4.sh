#!/usr/bin/env bash
# Real-v4 overnight driver (docs/real-v4-preregistration.md). Order: proposed arm and
# controls at seed 249 first, then seed replication, then AdaBN, prediction, scoring.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
LOG=checkpoints/real_v4.log
mkdir -p checkpoints
echo "real-v4 start $(date)" | tee -a "$LOG"
for job in "st-sat 249" "st-none 249" "st-rand 249" "st-sat 250" "st-sat 251"; do
  set -- $job
  echo "train $1 seed $2 $(date +%T)" | tee -a "$LOG"
  $PY -W ignore scripts/selftrain_events.py train --arm "$1" --seed "$2" >> "$LOG" 2>&1 || echo "FAILED train $1 $2" | tee -a "$LOG"
done
$PY -W ignore scripts/selftrain_events.py adabn >> "$LOG" 2>&1 || echo "FAILED adabn" | tee -a "$LOG"
$PY -W ignore scripts/selftrain_events.py predict --arms ev-ref-s249 ev-ref-s250 ev-ref-s251 ev-adabn-s249 \
  ev-st-sat-s249 ev-st-sat-s250 ev-st-sat-s251 ev-st-none-s249 ev-st-rand-s249 >> "$LOG" 2>&1 || echo "FAILED predict" | tee -a "$LOG"
echo "score $(date +%T)" | tee -a "$LOG"
$PY -W ignore scripts/score_real_v4.py --confirm-preregistered 2>&1 | tee -a "$LOG" || echo "FAILED score" | tee -a "$LOG"
echo "real-v4 done $(date)" | tee -a "$LOG"
