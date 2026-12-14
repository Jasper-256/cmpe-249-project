# AI peer review

**Date:** 2026-12-14
**Manuscript:** *When Trust Is Not Enough: Repairing the Event Branch for Sim-to-Real Event–RGB Spacecraft Pose Estimation* (`paper/main.tex`, `paper/main.pdf`, 10 pages)
**Disclosure:** This review was written by an AI model (Claude), acting as a reviewer at the authors' request. It is not a human referee report.

---

## Summary of the submission

The paper asks whether a learned event–RGB fusion network for spacecraft pose estimation transfers better from synthetic to real data when it is told where the RGB image is clipped. On FRESH, with HRNet keypoint models trained only on synthetic data, a pre-registered matrix of seven fusion rules says no. The clipping gate is 4.3° worse than a parameter-matched constant gate. Rules that win on synthetic glare lose on real data, and RGB alone beats every fusion rule. Label-free statistics of the event inputs, together with a near-chance event-only model, point to the event branch as the cause. The second half repairs that branch without real labels. A frozen synthetic-trained RGB model labels unlabeled real frames through the beam splitter, keypoints in clipped cells are dropped, a RANSAC-EPnP check accepts frames, and the accepted pose is reprojected into full pseudo-labels for an event student, trained across trajectory folds. A 3 s event memory is then added for low-motion frames. Self-training lowers event-only rotation error from 98° to 70° and beats AdaBN and DANN. Memory lowers low-motion error from 108° to 70°. The saturation mask does no better than a random mask of equal size, and fused rotation still trails RGB alone.

## Recommendation

**Major revision.** The experimental discipline is unusually good: pre-registration, parameter-matched controls, interventions, a committed evidence trail, and negative results reported in full. The two core findings (the gate fails against its control; cross-modal pseudo-labels beat AdaBN and DANN by a wide margin) are well supported. Three things stand between this and acceptance. Several headline claims, especially on translation and on the "repaired" event branch, go beyond the evidence or contradict it. The Part II test protocol was shaped by earlier looks at the test labels in ways the paper does not fully disclose. And the paper has not yet decided what single story it tells.

**As a course final report:** strong. It meets every course requirement: a testable claim, controlled ablations, recent baselines, system metrics, honest negatives, verified references and mostly vector figures. It is well above the usual standard for a semester project. The must-fix items below are worth doing before submission anyway, because a grader who checks Table III against the translation paragraph will notice the inconsistency.

## Strengths

1. **Controls that isolate the claim.** The constant-gate control is the same module with s := 0: same parameters, same initialization stream. This is the right test of "physics vs. capacity" and rarely done this cleanly. Test-time interventions (shuffle s, s = 0, gates = 0.5) give direction to the effect, and they leave the non-clipping models unchanged, which also checks the code.
2. **Pre-registration with a real audit trail.** Comparison families, claim rules and seed-replication rules are committed in `configs/experiments/*_comparisons.yaml` and `docs/real-v*-preregistration.md`. They match what the paper reports (see the integrity table). The DANN amendment was added and documented before scoring.
3. **Honest negative results.** H5 (saturation mask = random mask), M3 (second round adds nothing) and H2/H3/M5/M6 (fusion still loses to RGB) are all in the abstract or the main text, not buried.
4. **A good diagnostic arc.** Pose coverage in round 1 (zero-roll training poses), then the event-input gap (contrast 37× vs 1.9×, 3 vs 256 grey levels), then the failure of event-side augmentation, then cross-modal supervision. Each step is motivated by the one before it.
5. **Reproducibility.** Every number is a macro generated from committed JSON, and `paper/README.md` maps each table to its source. My spot-checks found the macros faithful to the evidence.
6. **Readable prose.** Short sentences and claim-first paragraph leads. There is little AI-style padding.

## Major concerns

**M1. The translation claims are contradicted by the paper's own evidence.** (Sec. IV-E; abstract; contribution 3; Fig. 8 caption; conclusion.)
- "Union fusion with the full student has the lowest translation error of any model (161 mm)." This is false on two counts. In `outputs/real-v4/summary.json`, union fusion with the *random-mask* student reaches 150 mm, and union with the seed-251 memory student (`real-v5`) reaches 155 mm. Table III of the same paper reports RGB-only ATE of **88 mm** under EPnP+LM on the same 7,894 frames.
- "Event memory brings event translation error (217 mm) to the level of RGB (202 mm)." The 202 mm is RGB under RANSAC-EPnP. The same RGB model under EPnP+LM gets 88 mm (`paper/generated/tab_ransac.tex`: 88 → 202 mm). The comparison uses a degraded RGB baseline.
- "This is the first point in the study where events measurably add to RGB." Union fusion with the *unadapted* synthetic event model already gives 187 mm, below RGB's 202 mm (`union:ev-ref-s249`), and union with AdaBN gives 173 mm. Whatever union fusion does for translation, it does not come from self-training or memory. Union ATE also varies widely across seeds (175 / 233 / 168 mm for `ev-st-sat`).
- Pooled-mean ATE is dominated by a few catastrophic solves, which probably explains the large EPnP/RANSAC gap.
- **Fix:** Report median ATE next to the mean. Give RGB under both solvers wherever translation is compared. Delete "lowest translation error of any model" and "first point where events add". Restate the translation result as descriptive and solver-dependent, or remove it from the abstract.

**M2. "Usable" and "removes the low-motion failure" overstate what happened.** (Heading of Sec. IV-D, contribution 3, abstract, conclusion, Fig. 8 caption.)
- After self-training, the event branch has 69.6° mean error and 23% of frames within 10° (RGB: 71%).
- With memory, the share within 10° is **22%**, no higher than without memory. On low-motion frames it is 10%, against 69% for RGB.
- So memory mainly turns catastrophic errors into large ones; it does not produce accurate poses. "Usable" is the pre-registered H1 label, but the paper should not adopt it as a finding.
- **Fix:** Use "substantially less wrong" language. Report the share within 10° and the median ARE alongside means in the abstract. Say plainly that the event student is still far from RGB-level accuracy.

**M3. The Part II test protocol was informed by test labels, and the paper under-discloses this.** (Sec. III-D, III-F, V-A, V-C.)
- *Symmetry axis.* `outputs/diagnostics/soho/symmetry_rescore.json` states the half-turn axis was "fitted on round-2 soho-4 predictions" against real labels. The P2 primary metric therefore uses an axis fitted on the test set. The paper describes it only as "a fixed body axis". This metric change moves RGB from 31.6° to 17.6°, but moves the event reference only from 105.7° to 98.0°.
- *Student initialization.* The student starts from "the best synthetic event model of our third look". "Best" was decided on real test labels in look 3.
- *Number of looks.* The look-3 pre-registration says "No further look is planned for the course"; two more followed.
- *Adaptation data.* Part II adapts on unlabeled frames from the test sequences themselves (other trajectories, same sessions). This is transductive within-dataset adaptation, not a clean held-out evaluation.
- "Neither part's conclusions depend on SOHO" is asserted but never shown.
- **Fix:** State each of these points in Sec. III-F. Recompute all 13 Part II contrasts on raw ARE and without SOHO. This is a re-analysis of existing predictions, not a new look, and it can go in a short table or appendix. Describe Part II as development on FRESH with no untouched test set left.

**M4. The headline contribution is named after the component that does nothing.** (Contribution 2, title of Sec. III-D, Fig. 3, conclusion.)
- "Saturation-aware cross-modal self-training" credits the saturation mask, yet H5 shows the mask equals a random mask of equal coverage. By the paper's own analysis, what works is geometry-checked cross-modal pseudo-labelling.
- The remaining components are established. Frame-to-event pseudo-labels: Chen 2018, ESS, CMDA. PnP-filtered, reprojected keypoint pseudo-labels: the SPEC2021 winners. Multi-window event accumulation: standard.
- The novelty is therefore applying aligned-RGB supervision to event spacecraft pose, plus the controlled evidence. That is a legitimate contribution, but a narrower one.
- **Fix:** Rename the method (e.g. "geometry-checked cross-modal self-training"). Move "saturation-aware" to the list of tested-and-null components, and scope the novelty claim to match.

**M5. Missing comparisons to the closest prior results.** (Sec. II, Sec. IV-B "Reference to published numbers".)
- FRESH's Table 2 reports two adapted baselines that are the natural comparators for Part II: RGB-UDA (0.52 rotation success) and *Event-ζ*, an event model with certifiable test-time self-supervision on the real sequences (0.45). The paper quotes only the unadapted 0.36 / 0.33 / 0.55.
- FRESH's *unadapted* event model reaches 0.33, while this paper's repaired student reaches about 22% of frames. Protocols differ and the paper says so. Even so, the comparison suggests the "event branch does not transfer" problem may be partly specific to this pipeline.
- Table VI points the same way: native synthetic event frames have 3 grey levels and no negative polarity, real frames have 256 levels and 2.9% negative-polarity pixels. That looks like a representation or preprocessing mismatch the authors could check label-free.
- **Fix:** Quote FRESH's adapted baselines, and discuss certifiable TTA [17] as the closest event-side alternative. Add a paragraph that checks, without labels, whether the synthetic-vs-real encoding mismatch is a conversion artefact. If time allows, run [17] as a baseline (this needs new real-test experiments; flag it as future work otherwise).

**M6. The paper is two studies under one roof.** It needs one spine (see the structure answer below). The current Part I / Part II framing creates three problems:
- Two protocols (P1/P2) whose tables are "not directly comparable".
- A title about the repair while the abstract's question is about the gate.
- A conclusion whose original goal (events rescue RGB under glare) is not met by either part.

## Minor concerns

1. Tables report pooled-frame means, while tests use sequence means. Mixing them causes small inconsistencies: the abstract's 98.0 → 69.6 is 28.4°, but "about 30°" in contribution 2 is H1's 29.8°; "39.0° better in total" is not the pre-registered S6, which is 38.5° (`real-v5` S6). Pick one aggregation for headline numbers.
2. The bootstrap resamples 24 sequences, but models are trained per object, so effects are clustered within 3 objects. Report per-object deltas, or use a bootstrap stratified by object.
3. Mean ARE with a default identity pose on failure is dominated by near-180° flips. Add median ARE and an accuracy-threshold curve.
4. Fig. 3 caption says "the student sees three event-memory channels"; this is true only for the memory arms.
5. Table VII: "bold = best event-only value" is applied to ARE columns only. Bold the ≤10° column too, or say which columns the rule covers.
6. Units of pseudo-label error (2.4–3.3 px) are unclear: 256 px crop or 64 px heatmap?
7. The abstract says "with pre-registered tests and three seeds … beats AdaBN and DANN", but the baseline arms are single-seed. Say so.
8. "A label-free analysis traces the reversal to the event branch": the input statistics are label-free, but the attribution rests on the labelled event-only result. Soften to "label-free statistics explain why".
9. The system table lacks peak VRAM and throughput (the project's own protocol requires them). Part II's deployment cost (90 warps per frame) is described but not timed. Latency is measured on an M1 while training ran on an RTX 5060, so either justify the mix or use one device.
10. Fig. 7 is a raster panel with illegible axis labels. Re-export it, or drop it in favour of Fig. 6.
11. "Video:" prints empty in the author block (known TODO).
12. Ten pages with 8 tables and 9 figures is heavy. Tables V, VI and VIII could move to a supplement without loss.
13. Look 3: the support-filter arm also met its "improves" rule (8.7–11.0°), but the text mentions only native noise and dropout.
14. Jargon to define or drop: "look", P1/P2, TSS, "tst/st2" arm names in figures, "joint".
15. References: UE-Pose (ASR 2026) and Janga et al. (arXiv 2611.09717) are recent. I confirmed that Janga exists and that UE-Pose is cited by other 2026 papers, but I could not read UE-Pose itself. Confirm that its "evidential uncertainty" description is accurate.

## Integrity spot-check

| # | Claim in paper | Source checked | Result |
|---|---|---|---|
| 1 | Event-only 98.0° → 69.6° (abstract) | `outputs/real-v4/summary.json` (`ev-ref-s249` 98.02, `ev-st-sat-s249` 69.6) | Match |
| 2 | H1 −29.8° [−40.9, −19.7]; seeds 250/251 −30.8°, −34.4° | `real-v4` H1, R250, R251 | Match |
| 3 | Beats AdaBN/DANN by 23–25° (H6 −25.1, H7 −23.6) | `real-v4` H6, H7 | Match |
| 4 | H4 −1.7°, Holm p = 0.025; H5 +0.1°, p = 0.851 | `real-v4` H4, H5 | Match |
| 5 | Low motion 108.4° → 70.0° (M1 −38.7°) | `outputs/real-v5/summary.json` M1, `ev-tst1-s249` | Match |
| 6 | M4 −8.7 / −6.5 / −9.9 at three seeds | `real-v5` M4, R250, R251 | Match |
| 7 | Fusion trails RGB: H2 +6.9, H3 +3.8, M5 +9.2, M6 +4.6 | `real-v4`, `real-v5` | Match |
| 8 | Coverage 54 / 58 / 61 / 75 / 84%; 72 runs, 7.2 GPU-h | `outputs/selftrain/records/*.json` (4259, 4581, 4779, 5952, 6616 of 7894 frames; 7.17 h) | Match |
| 9 | Clip gate vs control +4.3° [1.9, 7.1], Holm 0.001; attention vs mean +10.3° | `outputs/real-v2/analysis_primary.json`; Holm recomputed over the 8-comparison family | Match |
| 10 | Primary +0.8° [−1.7, 3.5], p = 0.55 | `real-v2` primary | Match |
| 11 | Look 3: native noise 14.0–20.9° better, still 85–92° | `outputs/real-v3/analysis_primary.json` (−20.9, −14.0, −20.1; 89.1, 91.7, 85.3) | Match |
| 12 | "Union fusion with the full student has the lowest translation error of any model (161 mm)" | `real-v4`: `union:ev-st-rand-s249` 150 mm; `real-v5`: `union:ev-tst2-s251` 155 mm; Table III RGB EPnP 88 mm | **Mismatch** |
| 13 | "First point where events measurably add to RGB" (translation) | `real-v4`: `union:ev-ref-s249` (unadapted) 187 mm < RGB 202 mm | **Not supported as attributed** |
| 14 | Event ATE 217 mm "at the level of RGB (202 mm)" | `tab_ransac.tex`: the same RGB model is 88 mm with EPnP, 202 mm with RANSAC | **Selective baseline** |
| 15 | SOHO half-turn "about a fixed body axis" | `outputs/diagnostics/soho/symmetry_rescore.json`: "axis fitted on round-2 soho-4 predictions" | **Under-disclosed** |
| 16 | Pre-registered H1–H7 family, claim rules, DANN amendment | `docs/real-v4-preregistration.md`, `real_v4_comparisons.yaml` | Match |
| 17 | Pre-registered M1–M6, M4 seed rule | `docs/real-v5-preregistration.md`, `real_v5_comparisons.yaml` | Match |
| 18 | Part I 8-comparison Holm family and primary | `configs/experiments/sim2real_v1_comparisons.yaml` | Match |
| 19 | Five looks, each pre-registered | Look-3 pre-registration: "No further look is planned for the course"; looks 4–5 followed | Match, but the change of plan is not disclosed |
| 20 | FRESH quote and 0.36 / 0.33 / 0.55 success | arXiv 2507.05698v3 (Table 2, accessed 2026-12-14) | Match; FRESH's adapted baselines (0.52, 0.45) are omitted |
| 21 | References: FRESH (AST 168, 111039), Wang et al. TAES self-training, Janga et al. arXiv 2611.09717 | arXiv / OpenAlex / web search | Exist and match the bib entries; UE-Pose found only as a citation in another paper |

Minor document-level note: the motivation section of `docs/real-v4-preregistration.md` says noisier synthetic events "recovered only 10–18°", whereas the look-3 evidence is 14.0–20.9°. This does not affect the paper.

## One paper or two?

As written, it reads as two papers joined by a hinge sentence ("a trust rule cannot help if the trusted sensor is wrong"). The hinge is a good one, and that is the case for keeping a single paper. Its unifying object is not the gate but **the sim-to-real gap of the event branch in event–RGB fusion**. Part I shows the gap is decisive and that fusion rules cannot route around it. Part II measures how much aligned unlabeled RGB can close it, and shows that even then fusion does not beat RGB in rotation.

For a journal, I would restructure around that object:

1. **One question in the title and abstract:** "Why does learned event–RGB fusion fail to transfer, and can aligned RGB fix the event branch?" Drop the Part I / Part II labels and present one arc: fusion study → diagnosis → repair → what is still missing.
2. **Compress the fusion study** to one results table, one figure (Fig. 5) and the gate-vs-control and intervention results. Move round 1, the system table, the event-statistics table and look 3 to a supplement.
3. **Use one evaluation protocol.** Re-score Part I under P2's solver, or Part II under P1. Both are re-analyses of existing predictions, not new looks. Keep raw ARE as primary, with the symmetric score as a sensitivity analysis.
4. **Make the honest headline the conclusion:** the physics-based trust signal is null twice; cross-modal pseudo-labels are the effective ingredient; event-only accuracy is still far from RGB.

The alternative is two papers. One would be a negative-result fusion study, publishable now as a short letter or workshop paper. The other would be a cross-modal self-training paper, which needs a second dataset (e.g. SPADES) as a genuinely untouched test set and a comparison with certifiable TTA before it would survive review. For the course deadline, keep one paper and apply items 1 and 4.

## Suggestions for acceptance

1. **[must]** Correct the translation claims (M1): remove "lowest translation error of any model" and "first point where events add", report median ATE, and show RGB under both solvers wherever ATE is compared. *(Re-analysis only.)*
2. **[must]** Replace "usable" and "removes the low-motion failure" with calibrated wording, and put the ≤10° rates (23% / 22% vs 71%) in the abstract (M2).
3. **[must]** Disclose in Sec. III-F that the SOHO symmetry axis was fitted on test predictions, that the student initialization was selected on look-3 test results, that the plan to stop after look 3 changed, and that adaptation uses unlabeled frames from the test sequences (M3).
4. **[must]** Recompute the 13 Part II contrasts on raw ARE and without SOHO, and report them in a small table. This backs up "neither part depends on SOHO". *(Re-analysis of existing predictions.)*
5. **[must]** Rename the method so the null saturation mask is not the headline, and scope the novelty to the combination plus the controlled evidence (M4).
6. **[should]** Cite FRESH's adapted baselines (RGB-UDA 0.52, Event-ζ 0.45), discuss certifiable TTA, and check label-free whether the synthetic event encoding (3 grey levels, no negative polarity) is a conversion artefact of this pipeline (M5).
7. **[should]** Restructure into one arc, with a single protocol and a compressed fusion study (see the structure answer).
8. **[should]** Use one aggregation (pooled or sequence-mean) for headline numbers, and add median ARE.
9. **[should]** Add per-object or object-stratified uncertainty to the Part II contrasts.
10. **[should]** Complete the system metrics: peak VRAM, throughput, one device, and measured Part II memory latency.
11. **[nice]** Re-export Fig. 7 as a legible panel or drop it; move Tables V, VI and VIII to a supplement.
12. **[nice]** Fix the Table VII bold rule, the Fig. 3 caption, the pseudo-label error units and the empty video link.
13. **[nice]** Add a supervised real-label upper bound for the event student (labels on the adaptation fold, test on held-out trajectories) to show how much headroom the pseudo-labels leave. *(Needs a new real-test experiment.)*
14. **[nice]** Run the self-trained event branch on SPADES or another real event dataset as an untouched test. *(Needs new experiments; it is the strongest single addition for a journal version.)*
