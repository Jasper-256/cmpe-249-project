# Response to the AI peer review

Date: 2026-12-14. Revision of `paper/main.tex` (compiled `paper/main.pdf`) in reply to
[`ai-peer-review.md`](ai-peer-review.md). The authors chose to apply all seven items
below. Every new number comes from committed files; the new re-analysis is
`scripts/robustness_real_v4_v5.py`, which writes `outputs/robustness/real_v4_v5.json`.

## Changes

**1. Translation claims (must).** The reviewer was right, and the problem was larger
than flagged. Mean translation error under RANSAC-EPnP is dominated by a few failed or
wrong solves: RGB alone has a 202 mm mean but a 21 mm median. Changes:
- Removed "lowest translation error of any model" and "first point where events add
  to RGB".
- The results table now reports median rotation and median translation error.
- The progress figure's translation panel shows medians.
- The text states that union fusion beats RGB's mean error for 11 of 15 event
  students. That includes the unadapted one, so the effect comes from the union
  step, not from adaptation.
- Union fusion's median (24 mm) is no better than RGB's (21 mm).
- Event-only translation is no longer called "at the level of RGB": its median is
  57 mm against RGB's 21 mm.
- The table caption points to the 88 mm EPnP+LM result for RGB.

**2. Overclaims (must).**
- "Usable" became "improves", with the 23% vs 71% share of frames within 10°.
- "Removes the low-motion failure" became "reduces", with 10% of low-motion frames
  within 10°.
- The title now states the paper's actual finding: "The Event Branch Limits Sim-to-Real
  Event–RGB Spacecraft Pose Estimation".

**3. Test-informed choices (must).** A new "Test-informed choices" paragraph in the
evaluation protocol discloses four choices:
1. The SOHO axis was fitted post hoc on test predictions.
2. The student is initialised from the look-3 arm with the best real error.
3. Look 3's "no further look" plan changed.
4. Adaptation uses unlabeled frames from the test sequences.

The SOHO section now says the axis was "fitted to these predictions" instead of
"fixed". The limitations section refers back to this paragraph.

**4. Robustness re-analysis (must).** All 13 primary contrasts were re-run from the
saved per-frame errors, using the same bootstrap and the same Holm families. The
script first reproduces the committed results exactly. New Table VIII and Sec. IV-E
report the outcome:
- Every conclusion keeps its sign.
- Self-training (H1, H6, H7), event memory on low motion (M1), and the clip-gated
  fusion penalty overall (H3, M6) stay significant under both raw scoring and
  Cassini + Satty only.
- On Cassini + Satty only, M2 (p = 0.085) and M4 (p = 0.142) lose significance.
- Without the symmetry, H2 loses significance and RANSAC-union fusion ties RGB in
  rotation (+0.2°).

The paper labels this analysis post hoc.

**5. Rename the method (must).** "Saturation-aware cross-modal self-training" is now
"geometry-checked cross-modal self-training". The saturation mask is described as a
design choice that was tested and found to matter only through coverage. The
contribution list is scoped to the combination plus the controlled evidence.

**6. One paper (should).**
- Removed the Part I / Part II labels.
- Restructured Section IV as fusion study → diagnosis → improving the event branch →
  fusion with the improved branch → robustness → cost.
- Compressed the fusion study (the round-1 and intervention text is shorter).
- Kept two clearly labelled protocols rather than re-scoring the fusion study,
  because re-scoring would read the test labels again for no new claim.

**7. FRESH's adapted baselines (should).** Added Sec. V-C. The values were read
verbatim from Table 2 of arXiv:2507.05698v3, rotation success within 10°,
per-sequence average:

| Model | Success within 10° |
|---|---|
| RGB | 0.36 |
| Events | 0.33 |
| RANSAC fusion | 0.55 |
| RGB-UDA | 0.52 |
| Event-ζ (certifiable test-time self-supervision) | 0.61 |

Correction to the review: it gave Event-ζ as 0.45, but 0.45 is RGB-UDA's value on the
harsh/low-motion subset. The new section also names our event pipeline (the coarse
synthetic event encoding) as a likely weakness and certifiable TTA as a baseline we
did not reproduce.

## Not done

- **A second, untouched real dataset (nice).** This needs new experiments and is
  listed as future work.
- **Label-free check of the synthetic event encoding.** This is named as a next step,
  not run.
- **Minor note on the look-4 pre-registration's "10–18°" figure.** The pre-registration
  is a committed historical document and was not edited. The paper uses the correct
  values from the look-3 evidence (14.0–20.9°).
