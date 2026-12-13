# Pre-registration: fifth real look (event memory and second-round self-training)

Written 2026-12-13, before any v5 model is trained or scored. Commit it together
with:
- `src/saga_pose/data/temporal.py`
- `src/saga_pose/training/crossmodal.py` (`pseudo_labels_round2`)
- `scripts/selftrain_events.py`
- `configs/experiments/real_v5_comparisons.yaml`
- `scripts/run_real_v5.sh`

## Why

Real-v4 (summary in `outputs/real-v4/summary.json`) showed three things:

1. **Self-training made the event branch much better.** Error fell from 98° to 70°, at all three seeds, and beat AdaBN and DANN by 23–25°.
2. **Events still trail RGB.** They sit at about 70° against 18°, so fusion did not beat RGB alone.
3. **Low-motion frames stayed near chance.** Every event model scored about 108° there.

This study targets the two remaining causes. Both are changes to the method,
not augmentation.

## Event memory (temporal accumulation)

A label-free check on real low-motion frames measured the object-to-background
event activity ratio, taking the object as the RGB teacher's keypoint box.

- **Short windows do not help.** Up to 0.4 s, ratios are 0.98–2.1, no better than one frame (0.93–1.83).
- **Longer memory does.** Windows of 0.5–3 s reach 1.75–2.91. When nothing moves, the edges from the last motion are still where the object is.

The input becomes 3 channels, each the mean warped event activity over a window:

| Channel | Frames | Time |
| --- | --- | --- |
| 0 | t | now |
| 1 | t−1 .. t−15 | last 0.5 s |
| 2 | t−16 .. t−90 | 0.5–3 s ago |

**Warping.** Neighbours are warped into the current crop by an exact scale and shift.

**Real neighbours** are consecutive frames of the same sequence; no labels are used.

**Synthetic neighbours** are limited to 3° from the current rotation, because the renders turn 1° per frame and a 3 s window would be a 90° smear. An empty window copies the previous channel.

**Caching.** Real maps are precomputed once into `data/fresh/cache/temporal-v1`, with a manifest.

**Initialization.** The model starts from the same single-frame weights as before; only the input changes.

## Second self-training round

**Pseudo-labels.** RANSAC-EPnP runs over two correspondence sets:

- the saturation-masked RGB teacher keypoints, masked exactly as in round 1;
- the round-1 event student's keypoints on its own adaptation fold.

**Acceptance.** A frame is accepted if the solve is valid and the inliers, from either source, number at least 60% of the landmarks. The accepted pose is projected to every landmark.

This lets frames whose RGB keypoints are mostly saturated be labelled when the
event student agrees with geometry.

**Which student supplies the second set:**

| Round-2 arm | Uses predictions from |
| --- | --- |
| `st2` (single frame) | `ev-st-sat-s249` (real-v4 models) |
| `tst2` (event memory) | `ev-tst1-s249`, for all three seeds |

Students are retrained from the same initialization, `ev-noise-s{seed}`.

## Fixed settings

Everything else is identical to real-v4:

- **Folds:** cross-trajectory folds A/B.
- **Teacher:** `s2r-u-rgb-tss`.
- **Optimizer:** AdamW, LR 2e-4, weight decay 1e-4, warm-up 50 steps, cosine decay.
- **Schedule:** 6 epochs, batches of 16 real frames plus 16 synthetic.
- **Augmentation:** `sim2real-v1` for real batches and `sim2real-v1-native-noise` for synthetic ones.
- **Checkpoint:** the final checkpoint, with no selection.
- **Threshold:** a 64-frame minimum.

The scoring is identical too: `scripts/score_real_v4.py` run with this config,
writing to `outputs/real-v5`.

## Arms and hypotheses

**New arms:**
- `ev-tst1-s249`
- `ev-st2-s249`
- `ev-tst2-s{249,250,251}`

**Reference arms** (real-v4 predictions, reused unchanged):
- `ev-st-sat-s{249,250,251}`
- `ev-ref-s249`

**Primary family (Holm across M1–M6):**

| ID | Comparison | Subset |
| --- | --- | --- |
| M1 | tst1 − st-sat | low motion |
| M2 | tst1 − st-sat | all frames |
| M3 | st2 − st-sat | all frames |
| M4 | tst2 − st-sat | all frames; holds only if R250 and R251 are also negative |
| M5 | clipgate(RGB, tst2) − RGB | harsh light |
| M6 | clipgate(RGB, tst2) − RGB | all frames |

A comparison is claimed only if its Holm-adjusted p < 0.05 and the difference is
negative. Secondary comparisons S1–S6 are descriptive.

## Look ledger

1. main_v1
2. sim2real-v1
3. events-v1
4. real-v4
5. **This study (real-v5).**

**What informed the design:**
- The real-v4 results.
- Label-free statistics of real inputs, namely the event-memory window check.

**What did not:** no real label is read before scoring. The settings were fixed
before any v5 model trained.

## What it cannot show

- **One dataset, one teacher.**
- **Crops still use the annotation box.**
- **Round 2 reuses one round-1 student for all seeds.**
- **Synthetic frames teach little about memory.** Their memory channels are near-copies of the current frame, so the student learns to use memory mainly from real pseudo-labelled frames.
