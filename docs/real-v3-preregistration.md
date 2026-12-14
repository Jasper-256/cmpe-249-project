# Pre-registration: third real look (events-v1)

Written 2026-11-24, before any events-v1 checkpoint is evaluated on real data.
Committed with `configs/experiments/events_v1_comparisons.yaml`,
`scripts/run_real_v3.sh` and `scripts/summarize_real_v3.py`.

## Why a third look

The events-v1 arms change how synthetic training events look (support filter,
real-like haze noise, event dropout) to close the gap to real event maps found
in the event-branch audit. They make synthetic validation harder on purpose, so
synthetic numbers cannot show whether they worked. Only the real sequences can.

Look ledger for the 24 real FRESH sequences:
1. main_v1 (round 1, no augmentation).
2. sim2real-v1 (round 2, `outputs/real-v2`).
3. events-v1 (this look, `outputs/real-v3`). No further look is planned for the course.

## What is evaluated

- All 33 runs in `configs/experiments/events_v1.yaml`, frozen with
  `scripts/freeze_manifest.py` after the matrix completes. Each checkpoint is
  evaluated once with `scripts/evaluate_real.py` (same crops, solver and metrics
  as round 2).
- Seed-249 reference: the round-2 run `s2r-u-event-activity`. Its existing
  real-v2 predictions are copied unchanged; it is not evaluated again.
- Seeds 250 and 251 references: `ev-a0-activity-s250/251`, same recipe as the
  seed-249 reference.
- Event-only models only. No fusion model is trained or evaluated in this look,
  and no events-v1 augmentation is promoted into fusion on the basis of it.

## Analysis (fixed now)

- Metric: sequence-mean absolute rotation error (ARE) over the 24 sequences,
  primary; sequence-mean translation error (ATE), secondary. EPnP primary,
  RANSAC secondary.
- Comparisons: each arm minus the same-seed reference, 3 arms by 3 seeds = 9
  paired sequence bootstraps (10,000 resamples), Holm-adjusted across the 9.
- Claim rule per arm (ARE): **improves** if the difference is negative for all
  three seeds and Holm p < 0.05 for at least two; **worse** with the signs
  reversed; otherwise **inconclusive**.
- Descriptive, not claims: pooled rotation success below 10 degrees, the
  author harsh and low-motion slices, the magnitude-encoding test-time swap
  (from `evaluate_real.py`), seed spread. The activity64 test-time swap
  mentioned in earlier notes is not run (no evaluation support; dropped).
- The SOHO symmetric rescore stays post-hoc and is not part of this look.

## What it cannot show

Event-only models were near chance on real data in round 2 (108.6 deg, chance
126.5 deg). Even an "improves" verdict says only that the arm narrows the event
gap, not that event-RGB fusion becomes useful.
