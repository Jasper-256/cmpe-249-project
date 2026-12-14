# When Trust Is Not Enough: The Event Branch Limits Sim-to-Real Event–RGB Spacecraft Pose Estimation

Semester project for **CMPE 249: Intelligent Autonomous Systems**, Fall 2026, San José State University.

- **Final report:** [`paper/main.pdf`](paper/main.pdf), IEEE conference format. Every number traces to a committed file; see [`paper/README.md`](paper/README.md).
- **AI peer review:** [`docs/reviews/ai-peer-review.pdf`](docs/reviews/ai-peer-review.pdf). It contains a journal-style review of an earlier draft and our response; the revision applied its fixes.
- **Video demo:** https://www.youtube.com/watch?v=jI_4L8scBVE
- **Team:** Advait Shinde, Jasper Morgal

## What this project found

Event cameras keep seeing edges where sunlight saturates an RGB camera. We asked
whether telling a learned event–RGB fusion network *where* the RGB image is
clipped helps it trust the right sensor on real data (FRESH dataset, trained on
synthetic data only).

1. **Clipping-aware fusion: no.** In a controlled, pre-registered matrix of seven fusion rules, a
   clipping-aware gate is worse than a parameter-matched control. The synthetic
   ranking of fusion rules reverses on real sequences, and RGB alone beats every
   fusion rule. Label-free statistics trace the failure to the simulated event
   branch, which is near chance on real data.
2. **Improve the sensor, not the rule.** Geometry-checked cross-modal
   self-training: a frozen RGB model labels unlabeled real frames from other
   trajectories through the pixel-aligned beam splitter. RANSAC-PnP checks each
   frame, and the accepted pose is projected into complete pseudo-labels for the
   event branch. An event memory of the last 3 s handles low motion.
   - Event-only rotation error falls from 98° to 70°, 23–25° better than AdaBN and DANN.
   - Event memory lowers it further to 59°, and on low-motion frames from 108° to 70°.
   - Median event translation error falls from 712 to 57 mm (RGB: 21 mm).
   - The event branch is still far from RGB, and fusion does not beat RGB alone.
   - Masking clipped teacher keypoints is no better than masking random ones.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/saga_pose/` | Library: FRESH data contract and caches (`data/`), models and fusion rules (`models/`), training (`training/`, including `crossmodal.py` for self-training), evaluation and pose solvers (`evaluation/`) |
| `scripts/` | Command-line entry points for caching, training, freezing, real evaluation, self-training and analysis |
| `configs/experiments/` | Experiment matrices and the pre-registered comparison files for each real look |
| `docs/` | Proposal, roadmap, literature survey, research log, and the pre-registrations for real looks 3–5 |
| `outputs/` | Lightweight, committed results: per-run reports, real-test summaries (`real/`, `real-v2` … `real-v5`), self-training records and predictions (`selftrain/`), diagnostics |
| `paper/` | LaTeX source, generated tables and macros, vector figures, and the scripts that build them |
| `tests/` | Unit tests (data contract, geometry, fusion modules, self-training, event memory) |

Raw data, caches and checkpoints are kept out of Git (`data/`, `checkpoints/`).

## Setup

Python 3.12 with [`uv`](https://docs.astral.sh/uv/) and a locked CUDA-enabled PyTorch stack:

```bash
uv sync --all-groups --all-extras
uv run python scripts/verify_environment.py
```

Download FRESH ([Zenodo record 15861758](https://zenodo.org/records/15861758)) and
build the crop caches:

```bash
uv run python scripts/download_fresh.py      # into data/fresh/raw (read zero-copy from the archives)
uv run python scripts/prepare_fresh.py
uv run python scripts/build_crop_cache.py
```

## Reproducing the results

**Fusion study (synthetic training, frozen real evaluation).**

```bash
uv run python scripts/run_matrix.py configs/experiments/sim2real_v1.yaml       # train the fusion matrix
bash scripts/run_real_v2.sh       # freeze (SHA-256 manifest), evaluate each checkpoint once, run comparisons
```

`scripts/train.py` trains a single configuration. `scripts/evaluate_real.py`
refuses unfrozen or changed checkpoints. `scripts/analyze_real.py` runs the
paired bootstrap with Holm correction.

**Adaptation study (cross-modal self-training and event memory).** Each driver trains
every arm on cross-trajectory folds, predicts on the held-out trajectories, then
scores once with `scripts/score_real_v4.py`. The scorer refuses to run unless
the pre-registration is committed, and refuses to overwrite an existing summary.

Look 5 first needs the event-memory cache (1.5 GB), built once per object:

```bash
uv run python -c "from pathlib import Path; import torch; from saga_pose.data.cache import FreshCropCacheDataset as C; from saga_pose.data.temporal import precompute; [precompute(C(Path(f'data/fresh/cache/crop-v2/real-{o}')), 'frames', Path(f'data/fresh/cache/temporal-v1/real-{o}'), torch.device('cuda')) for o in ('cassini','satty','soho')]"
```

```bash
uv run python scripts/selftrain_events.py train --arm st-sat --seed 249   # one arm
bash scripts/run_real_v4.sh && bash scripts/run_real_v4_dann.sh            # look 4
bash scripts/run_real_v5.sh                                                # look 5 (event memory)
```

The post hoc robustness re-analysis (raw rotation error, Cassini + Satty only,
medians) reuses the saved per-frame errors:

```bash
uv run python scripts/robustness_real_v4_v5.py   # -> outputs/robustness/real_v4_v5.json
```

**Inference** on a cached real sequence is the `predict` stage of
`selftrain_events.py` (event branch) or `evaluate_real.py` (fusion models). Both
write keypoints and poses per frame.

**Paper.** See [`paper/README.md`](paper/README.md) for the table- and
figure-to-file map and the rebuild commands.

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest
```

## Background documents

[Project proposal](docs/project-proposal.md) ·
[research roadmap](docs/research-roadmap.md) ·
[literature survey](docs/literature-survey.md) ·
[research log](docs/research-log.md) ·
[original proposal diagram](docs/assets/proposal-architecture.png)
