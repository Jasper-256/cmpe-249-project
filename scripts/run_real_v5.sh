#!/usr/bin/env bash
# Real-v5 overnight driver (docs/real-v5-preregistration.md): event memory and round-2
# self-training, then one scoring. Run only after the pre-registration is committed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
ST="$PY -W ignore scripts/selftrain_events.py"
LOG=checkpoints/real_v5.log
mkdir -p checkpoints
for obj in cassini satty soho; do
  [ -f "data/fresh/cache/temporal-v1/real-$obj/manifest.json" ] || { echo "missing temporal cache $obj" | tee -a "$LOG"; exit 1; }
done
echo "real-v5 start $(date)" | tee -a "$LOG"
$ST predict-adapt --arms ev-st-sat-s249 >> "$LOG" 2>&1 || echo "FAILED predict-adapt st-sat" | tee -a "$LOG"
$ST train --arm tst1 --seed 249 >> "$LOG" 2>&1 || echo "FAILED train tst1" | tee -a "$LOG"
$ST predict-adapt --arms ev-tst1-s249 >> "$LOG" 2>&1 || echo "FAILED predict-adapt tst1" | tee -a "$LOG"
for job in "st2 249" "tst2 249" "tst2 250" "tst2 251"; do
  set -- $job
  echo "train $1 seed $2 $(date +%T)" | tee -a "$LOG"
  $ST train --arm "$1" --seed "$2" >> "$LOG" 2>&1 || echo "FAILED train $1 $2" | tee -a "$LOG"
done
$ST predict --arms ev-tst1-s249 ev-st2-s249 ev-tst2-s249 ev-tst2-s250 ev-tst2-s251 >> "$LOG" 2>&1 || echo "FAILED predict" | tee -a "$LOG"
echo "score $(date +%T)" | tee -a "$LOG"
$PY -W ignore scripts/score_real_v4.py --confirm-preregistered \
  --config configs/experiments/real_v5_comparisons.yaml --prereg docs/real-v5-preregistration.md \
  --out outputs/real-v5 --frames checkpoints/real-v5 2>&1 | tee -a "$LOG" || echo "FAILED score" | tee -a "$LOG"
echo "real-v5 done $(date)" | tee -a "$LOG"
