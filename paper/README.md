# Final report (CMPE 249, Fall 2026)

`main.pdf` is the compiled final report, *Glare-Aware Event–RGB Fusion Does Not
Transfer: A Controlled Sim-to-Real Study for Spacecraft Pose Estimation*.

Every number, table, and plot in the paper is generated from files committed
under `outputs/`. No value is typed into the LaTeX by hand.

## Rebuild

From the repository root (Python 3.12 with numpy, matplotlib, pillow; torch and
timm only for the profiling step):

```bash
# 1. Inference cost table (random weights; latency does not depend on weights)
PYTHONPATH=src python paper/scripts/profile_inference.py   # -> paper/data/inference_profile.json
# 2. Raster qualitative panels cropped from committed figures
python paper/scripts/crop_raster_figures.py
# 3. All macros, tables, and vector plots
python paper/scripts/make_paper_assets.py                  # -> paper/generated/, paper/figures/
# 4. Compile
cd paper && latexmk -pdf main.tex
```

## Where each result comes from

| Paper element | Source in the repository |
| --- | --- |
| Table II, Fig. 3 (round-2 synthetic and real results) | `outputs/report/progress_data.json` (`current_study`), `outputs/real-v2/*/real_report.json` |
| Table III (pre-registered comparisons) | `outputs/real-v2/analysis_primary.json`, `analysis_primary_ransac.json`; comparisons fixed in `configs/experiments/sim2real_v1_comparisons.yaml`; checkpoints hashed in `outputs/real-v2/freeze_manifest.json` |
| Table IV (interventions), gate values | `analysis_primary.json` (`interventions`), real reports (`gate_mean_*`) |
| Solver ablation (RANSAC) | `primary_ransac` entries of the real reports |
| Round 1 (Sec. IV-A) | `outputs/real/*/real_report.json`, `outputs/report/progress_data.json` (`seeds`, `analyses`), `outputs/sim2real/baseline_gap.json` (roll check), `outputs/geometric/solver_control.json`; pose-coverage statistics: `docs/research-log.md` (2026-11-15) |
| Table V (system cost) | `paper/data/inference_profile.json`, `outputs/runs/*/*-ledger.json` |
| Table VI, Figs. 4–5 (event gap) | `outputs/diagnostics/event_stats/summary.json` (`scripts/event_gap_stats.py`), `outputs/diagnostics/event_audit/alignment_summary.json` |
| SOHO analysis (Sec. V-B) | `outputs/diagnostics/soho/soho_forensics.json`, `symmetry_rescore.json` |
| Clipping prevalence on real crops | `outputs/real/clipping_prevalence.json` |
| References | `paper/references.bib` (each entry checked against Crossref, arXiv, publisher, or OpenReview records) |

Training, evaluation, and analysis code lives in `src/saga_pose/` and
`scripts/` (`train.py`, `run_matrix.py`, `freeze_manifest.py`, `evaluate_real.py`,
`analyze_real.py`); experiment matrices are in `configs/experiments/`.
