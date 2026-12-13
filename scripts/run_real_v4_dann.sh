#!/usr/bin/env bash
# Real-v4 amendment driver: wait for run_real_v4.sh, add the DANN arm, then score once.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
LOG=checkpoints/real_v4.log
until grep -q "real-v4 done" "$LOG" 2>/dev/null; do sleep 60; done
echo "dann $(date +%T)" | tee -a "$LOG"
$PY -W ignore scripts/selftrain_events.py dann --seed 249 >> "$LOG" 2>&1 || echo "FAILED dann" | tee -a "$LOG"
$PY -W ignore scripts/selftrain_events.py predict --arms ev-dann-s249 >> "$LOG" 2>&1 || echo "FAILED predict dann" | tee -a "$LOG"
echo "score (amended) $(date +%T)" | tee -a "$LOG"
$PY -W ignore scripts/score_real_v4.py --confirm-preregistered 2>&1 | tee -a "$LOG" || echo "FAILED score" | tee -a "$LOG"
echo "real-v4 amended done $(date)" | tee -a "$LOG"
