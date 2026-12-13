# Pre-registration: fourth real look (saturation-aware cross-modal self-training)

Written 2026-12-13, before any model in this study is trained or scored on real
labels. Committed with `src/saga_pose/training/crossmodal.py`,
`scripts/selftrain_events.py`, `scripts/score_real_v4.py`,
`configs/experiments/real_v4_comparisons.yaml` and `scripts/run_real_v4.sh`.

## Why

Rounds 1–3 showed that the bottleneck is the event branch, not the fusion rule.
Synthetic-trained event models are near chance on real data (98° rotation error
vs 18° for RGB alone, SOHO scored up to its half-turn symmetry). Real event
frames look nothing like simulated ones (object-to-background contrast 37× vs
2×), and making the simulated events noisier recovered only 10–18°.
Augmentation alone will not make events useful.

FRESH records RGB and events through one beam splitter, so every real RGB pixel
has an aligned event pixel, and the synthetic-trained RGB model already works on
unsaturated real frames. This study uses the RGB model as a teacher for the
event model on **unlabeled** real pairs. The RGB clipping map decides which
teacher keypoints to trust. Rigid-body geometry fills in the rest, so the event
student is supervised exactly where the RGB camera is blind.

## Prior art and claim scope (literature check 2026-12-13)

- **Frame-to-event pseudo-labels on paired data:**
  - Chen, CVPRW 2018
  - network grafting, ECCV 2020
  - ESS, ECCV 2022
  - CMDA, ICCV 2023
- **PnP-filtered, reprojected keypoint pseudo-labels:** Wang et al. 2212.12103 and Pérez-Villar et al. 2212.13415 (the SPEC2021 winners).
- **BatchNorm and adversarial adaptation for event spacecraft pose:** 2611.09717.

The claim is limited to the combination and to evidence: using the RGB
saturation map as a per-keypoint trust mask inside a geometry-checked
cross-modal teacher. It is tested against unmasked self-training, a random mask
of matched coverage, and AdaBN. It is the first sim-to-real adaptation of
event-based spacecraft pose that uses aligned real RGB as the teacher. We do
not claim a new mechanism.

## Protocol

### Folds

The protocol tests generalisation across trajectories.

- **Fold A:** adapt on trajectories 1–2 of every sequence (unlabeled), test on 3–4.
- **Fold B:** the reverse.

Every real frame is predicted once, by the model that never saw its trajectory.
Real labels are read only by `score_real_v4.py`.

### Teacher

The round-2 RGB-only model (`s2r-u-rgb-tss`, synthetic-trained, seed 249). We
use its saved real keypoints, which are label-free outputs.

### Pseudo-labels

Settings, frozen in `PseudoLabelConfig`:

1. Discard teacher keypoints whose 16×16 clipping-map cell is more than 50% clipped.
2. Run RANSAC-EPnP at 4 px with at least 6 distinct inlier landmarks.
3. Require at least 60% of the surviving keypoints to be inliers.
4. Project the accepted pose to all landmarks.

The minimum is 64 accepted frames per object and fold; below that, the model
stays at its initialization.

Label-free coverage measured before this document (adaptation frames, folds A/B):

| Object | Saturation mask | No mask | Random mask |
| --- | --- | --- | --- |
| Cassini | 1078/1038 | 1078/953 | 1078/997 |
| Satty | 1043/747 | 959/635 | 971/702 |
| SOHO | 350/523 | 253/381 | 356/504 |

### Student

- **Initialization:** the round-3 native-scale-noise event model (`ev-noise-s{seed}`), per object.
- **Optimizer:** AdamW with LR 2e-4, weight decay 1e-4, 50 warm-up steps, then cosine decay.
- **Length:** 6 epochs over the accepted real frames, with batch 16.
- **Batches:** each step adds a synthetic labelled batch of 16 (the anchor).
- **Augmentation:** real batches use `sim2real-v1`; synthetic batches use `sim2real-v1-native-noise`.
- **Checkpoint:** the final one. No selection.

### Arms

| Arm | Description |
| --- | --- |
| `ev-ref` (seeds 249–251) | The unadapted initialization |
| `ev-adabn-s249` | BatchNorm statistics re-estimated on the adaptation fold |
| `ev-st-sat` (seeds 249–251) | Proposed: saturation mask |
| `ev-st-none-s249` | No mask |
| `ev-st-rand-s249` | Random mask with matched discard rate |

**Fusion, at test time:**

- `clipgate`: per keypoint, use RGB unless its cell is more than 50% clipped, otherwise use the event estimate.
- `union`: FRESH-style RANSAC over both keypoint sets.

**Solver:** RANSAC-EPnP at 4 px for every arm, including RGB alone.

### Metric

- **Primary:** rotation error, with SOHO scored up to its fitted half-turn symmetry.
- **Also reported:** the unadjusted rotation error, translation error, the share of frames within 10° rotation, and PnP validity.
- **Subsets:** all frames, the authors' harsh slice, and the low-motion slice.
- **Statistics:** per-sequence paired bootstrap (10,000 resamples, seed 249), with Holm correction across H1–H6.

## Hypotheses and claim rules

| ID | Comparison | Claim if Holm p < 0.05 and negative |
| --- | --- | --- |
| H1 | ev-st-sat − ev-ref, all frames | Self-training makes the event branch usable. Also requires all three seeds to be negative (R250, R251). |
| H2 | clipgate(RGB, ev-st-sat) − RGB, harsh | Events now help where RGB is blown out |
| H3 | clipgate(RGB, ev-st-sat) − RGB, all frames | Fusion beats RGB alone overall |
| H4 | ev-st-sat − ev-st-none | The saturation mask matters |
| H5 | ev-st-sat − ev-st-rand | Matters beyond coverage |
| H6 | ev-st-sat − ev-adabn | Beats normalization adaptation |

The secondary comparisons S1–S6 are descriptive. A positive or non-significant
result is reported as such.

## Look ledger

1. main_v1
2. sim2real-v1
3. events-v1
4. **This study (real-v4).**

The study design was informed by the earlier looks (the event-gap diagnosis);
this is disclosed. Settings were fixed before any real label was read for these
models. The only real-data quantities seen beforehand are label-free: teacher
coverage, and student–teacher agreement in a 1-epoch plumbing smoke run.

## What it cannot show

- One dataset and one teacher seed.
- Crops still use the annotation box.
- Pseudo-labels exist mainly on frames where RGB is consistent, so harsh frames are under-represented in adaptation. Coverage is reported.

## Amendment (2026-12-13, before any real-v4 scoring)

The literature check lists DANN feature alignment as a must-have baseline, so it is
added before any model in this study has been scored:

- **Arm `ev-dann-s249`.** Same initialization, steps, batch sizes and augmentation as the self-training arms. Real adaptation-fold batches carry no labels.
- **Domain classifier.** On the two coarsest pyramid levels, global-average pooled, through an MLP (256 units, dropout 0.5).
- **Gradient reversal.** Uses the standard schedule 2 / (1 + exp(−10p)) − 1.
- **Domain-loss scale.** Set by a label-free rule fixed now: at step 0 the domain term is scaled to the task term's magnitude, then the scale stays frozen. A smoke run showed weight 1 would make the domain term about 400× the heatmap loss, a strawman.
- **New primary contrast.** H7 (ev-st-sat − ev-dann, all frames) joins the Holm family, which now holds 7 contrasts.

The overnight driver started before this amendment, so its built-in scoring step
fails (DANN keypoints missing) and writes no summary. `scripts/run_real_v4_dann.sh`
waits for that driver, trains and predicts DANN, then runs the single scoring.
