# Final report (CMPE 249, Fall 2026)

`main.pdf` is the compiled final report, *When Trust Is Not Enough: The Event
Branch Limits Sim-to-Real Event–RGB Spacecraft Pose Estimation*.

The fusion study (Jasper's draft on the `final-report` branch) is the controlled,
pre-registered study of fusion rules. The adaptation study adds geometry-checked
cross-modal self-training and event memory for the event branch (real looks 3–5).
The paper was revised after an AI peer review: see `docs/reviews/`.

Every number, table and plot is generated from files committed under
`outputs/`. No result value is typed into the LaTeX by hand. The exceptions are
the label-free window ratios in Sec. III-E, which are quoted from
`docs/real-v5-preregistration.md` (committed before scoring).

## Rebuild

From the repository root (Python 3.12 via `uv`; torch and timm are needed only
for the profiling step):

```bash
# 1. Inference cost table (random weights; latency does not depend on weights)
PYTHONPATH=src uv run python paper/scripts/profile_inference.py   # -> paper/data/inference_profile.json
# 2. Raster qualitative panels cropped from committed figures
uv run python paper/scripts/crop_raster_figures.py
# 3. Fusion-study macros, tables and vector plots
uv run python paper/scripts/make_paper_assets.py                  # -> generated/numbers.tex, figures/
# 4. Adaptation-study macros, tables and vector plots (add --memory-panel to redraw Fig. 4,
#    which needs the local FRESH crop and event-memory caches)
uv run python scripts/robustness_real_v4_v5.py                  # optional: output is committed; needs local per-frame errors
uv run python paper/scripts/make_selftrain_assets.py              # -> generated/numbers_selftrain.tex, figures/
# 5. Method diagram (TikZ source) and the paper
cd paper/figsrc && latexmk -pdf method.tex && cp method.pdf ../figures/ && cd ..
latexmk -pdf main.tex          # or: tectonic main.tex
```

## Where each result comes from

| Paper element | Source in the repository |
| --- | --- |
| Table III, Fig. 5 (fusion study, round-2 results) | `outputs/report/progress_data.json` (`current_study`), `outputs/real-v2/*/real_report.json` |
| Table IV (fusion study, pre-registered comparisons) | `outputs/real-v2/analysis_primary.json`, `analysis_primary_ransac.json`; comparisons fixed in `configs/experiments/sim2real_v1_comparisons.yaml`; checkpoints hashed in `outputs/real-v2/freeze_manifest.json` |
| Table V (interventions), gate values | `analysis_primary.json` (`interventions`), real reports (`gate_mean_*`) |
| Round 1 (Sec. IV-A) | `outputs/real/*/real_report.json`, `outputs/report/progress_data.json`, `outputs/sim2real/baseline_gap.json` (roll check); pose-coverage statistics: `docs/research-log.md` (2026-11-15) |
| Table VI, Figs. 6–7 (event gap) | `outputs/diagnostics/event_stats/summary.json` (`scripts/event_gap_stats.py`), `outputs/diagnostics/event_audit/alignment_summary.json` |
| Event-side augmentation (look 3, Sec. IV-C) | `outputs/real-v3/analysis_primary.json`; pre-registration `docs/real-v3-preregistration.md`, `configs/experiments/events_v1_comparisons.yaml`; runs `outputs/runs/events-v1/` |
| Table VII, Figs. 8–9 (adaptation study) | `outputs/real-v4/summary.json`, `outputs/real-v5/summary.json` (written once by `scripts/score_real_v4.py`); pre-registrations `docs/real-v4-preregistration.md`, `docs/real-v5-preregistration.md`; comparisons `configs/experiments/real_v4_comparisons.yaml`, `real_v5_comparisons.yaml` |
| Table VIII (robustness), medians in Table VII and Fig. 8 | `outputs/robustness/real_v4_v5.json` from `scripts/robustness_real_v4_v5.py` (post hoc; reproduces the committed summaries exactly, then re-scores raw and without SOHO) |
| FRESH adapted baselines (Sec. V-C) | Table 2 of arXiv:2507.05698v3, read 2026-12-14 |
| Pseudo-label coverage, training time (Sec. IV-D, IV-F) | `outputs/selftrain/records/*.json` (one per adapted model and fold) |
| Post-hoc pseudo-label accuracy | `pseudo_label_accuracy_post_hoc` in `outputs/real-v4/summary.json` |
| Real-frame predictions used for scoring | `outputs/selftrain/keypoints/*.npz`, `outputs/selftrain/adapt_keypoints/*.npz` |
| Fig. 3 (method), Fig. 1 (fusion model) | `paper/figsrc/method.tex`; Fig. 1 is inline TikZ in `main.tex` |
| Fig. 4 (event memory examples) | `make_selftrain_assets.py --memory-panel` (frame rule in its docstring) |
| Table VIII (system cost) | `paper/data/inference_profile.json`, `outputs/runs/*/*-ledger.json` |
| SOHO analysis (Sec. V-A) | `outputs/diagnostics/soho/soho_forensics.json`, `symmetry_rescore.json` |
| References | `paper/references.bib` (each entry checked against Crossref, arXiv, publisher or OpenReview records) |

Training, evaluation and analysis code is in `src/saga_pose/` and `scripts/`.
The fusion study uses `train.py`, `run_matrix.py`, `freeze_manifest.py`, `evaluate_real.py`
and `analyze_real.py`. The adaptation study uses `selftrain_events.py` and `score_real_v4.py`,
driven by `run_real_v4.sh`, `run_real_v4_dann.sh` and `run_real_v5.sh`.
