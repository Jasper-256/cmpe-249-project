#!/usr/bin/env bash
# Third real look (events-v1), pre-registered in docs/real-v3-preregistration.md.
# Waits for the events-v1 runner (Windows PID given as $1, optional), retries any
# failed run once, freezes the matrix, evaluates each frozen checkpoint once on
# the real sequences, then analyses under both pose solvers. Safe to rerun.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
OUT=outputs/real-v3
LOG=checkpoints/real_v3.log
mkdir -p "$OUT"
if [ -n "${1:-}" ]; then
  echo "waiting for events-v1 runner pid $1 $(date)" | tee -a "$LOG"
  powershell -NoProfile -Command "try { Wait-Process -Id $1 -ErrorAction Stop } catch {}"
fi
echo "events-v1 retry pass $(date)" | tee -a "$LOG"
$PY scripts/run_matrix.py configs/experiments/events_v1.yaml >> checkpoints/events_v1.log 2>&1
echo "real-v3 start $(date)" | tee -a "$LOG"
if [ ! -f "$OUT/freeze_manifest.json" ]; then
  $PY scripts/freeze_manifest.py configs/experiments/events_v1.yaml --output "$OUT/freeze_manifest.json" 2>&1 | tee -a "$LOG"
  [ -f "$OUT/freeze_manifest.json" ] || { echo "freeze refused; stopping" | tee -a "$LOG"; exit 1; }
fi
# Seed-249 reference: reuse the round-2 real predictions unchanged (no new evaluation).
for obj in cassini satty soho; do
  [ -d "$OUT/s2r-u-event-activity-$obj" ] || cp -r "outputs/real-v2/s2r-u-event-activity-$obj" "$OUT/"
done
$PY -c "import json;print('\n'.join(r['run_dir'] for r in json.load(open('$OUT/freeze_manifest.json'))['runs'].values()))" \
  | tr -d '\r' > checkpoints/real_v3_runs.txt
while IFS= read -r run_dir; do
  [ -n "$run_dir" ] || continue
  name=$(basename "$run_dir")
  [ -f "$OUT/$name/real_report.json" ] && continue
  echo "evaluate $name $(date +%T)" | tee -a "$LOG"
  $PY -W ignore scripts/evaluate_real.py "$run_dir" --confirm-frozen --manifest "$OUT/freeze_manifest.json" \
    --output-dir "$OUT" < /dev/null >> "$LOG" 2>&1 || echo "FAILED $name" | tee -a "$LOG"
done < checkpoints/real_v3_runs.txt
missing=0
while IFS= read -r run_dir; do
  [ -n "$run_dir" ] || continue
  [ -f "$OUT/$(basename "$run_dir")/real_report.json" ] || { echo "MISSING $(basename "$run_dir")" | tee -a "$LOG"; missing=$((missing+1)); }
done < checkpoints/real_v3_runs.txt
echo "completeness: $missing frozen runs without a real report" | tee -a "$LOG"
for condition in primary primary_ransac; do
  $PY scripts/analyze_real.py configs/experiments/events_v1_comparisons.yaml \
    --real-dir "$OUT" --runs-dir outputs/runs/events-v1 outputs/runs/sim2real-hrnet \
    --condition "$condition" --output "$OUT/analysis_${condition}.json" < /dev/null 2>&1 \
    | tee -a "$LOG" || echo "FAILED analysis $condition" | tee -a "$LOG"
  $PY scripts/summarize_real_v3.py --condition "$condition" 2>&1 | tee -a "$LOG" \
    || echo "FAILED summary $condition" | tee -a "$LOG"
done
echo "real-v3 done $(date)" | tee -a "$LOG"
