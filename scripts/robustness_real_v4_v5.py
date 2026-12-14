"""Robustness re-analysis of the real-v4 and real-v5 contrasts (post hoc, added after review).

Recomputes every pre-registered contrast of looks 4 and 5 from the per-frame errors
that ``score_real_v4.py`` saved (``checkpoints/real-v4``, ``checkpoints/real-v5``),
with the same paired per-sequence bootstrap (10,000 resamples, seed 249) and Holm
correction within each look's primary family, under three scorings:

- ``primary``: as pre-registered (SOHO up to its fitted half-turn). Must reproduce the
  committed summaries exactly; the script stops otherwise.
- ``raw``: unadjusted rotation error on all 24 sequences.
- ``no_soho``: the 16 Cassini and Satty sequences only (raw and primary coincide there).

It also records, per method, mean and median translation error, mean translation error
over valid solves, median rotation error and the valid-solve rate, because means under
RANSAC-EPnP are dominated by a few large outliers.

No model is trained or run and no new prediction is made; real labels enter only
through the saved per-frame errors and the authors' slice lists. Writes
``outputs/robustness/real_v4_v5.json``.

Usage (from the repository root):
    uv run python scripts/robustness_real_v4_v5.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from saga_pose.data.archives import open_fresh_archive
from saga_pose.data.cache import FreshCropCacheDataset
from saga_pose.data.real import load_real_slices, slice_mask

OBJECTS = ("cassini", "satty", "soho")
CACHE = Path("data/fresh/cache/crop-v2")
RESAMPLES, SEED = 10_000, 249
LOOKS = {
    "real-v4": ("configs/experiments/real_v4_comparisons.yaml", "checkpoints/real-v4"),
    "real-v5": ("configs/experiments/real_v5_comparisons.yaml", "checkpoints/real-v5"),
}
OUT = Path("outputs/robustness/real_v4_v5.json")


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjustment (identical to score_real_v4._holm)."""
    order = sorted(pvalues, key=pvalues.get)  # type: ignore[arg-type]
    adjusted, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def frame_meta() -> dict[str, np.ndarray]:
    """Sequence and slice labels per frame, concatenated in the scorer's object order."""
    with open_fresh_archive("real", Path("data/fresh/raw")) as archive:
        slices = load_real_slices(archive)
    seq_all, harsh_all, low_all = [], [], []
    for obj in OBJECTS:
        cache = FreshCropCacheDataset(CACHE / f"real-{obj}")
        seqs = np.asarray(cache.sequences)
        frames = np.asarray(cache.array("frame_number")).astype(np.int64)
        harsh = np.zeros(len(seqs), bool)
        low = np.zeros(len(seqs), bool)
        for s in set(seqs.tolist()):
            m = seqs == s
            harsh[m] = slice_mask(frames[m], slices[s]["harsh"])
            low[m] = slice_mask(frames[m], slices[s]["low-motion"])
        seq_all.append(seqs)
        harsh_all.append(harsh)
        low_all.append(low)
    return {
        "sequence": np.concatenate(seq_all),
        "harsh": np.concatenate(harsh_all),
        "low_motion": np.concatenate(low_all),
    }


def errors(frames_dir: Path, method: str, key: str) -> np.ndarray:
    name = method.replace(":", "_")
    return np.concatenate([np.load(frames_dir / f"{name}-{o}.npz")[key] for o in OBJECTS])


def paired(
    a: np.ndarray, b: np.ndarray, seq: np.ndarray, mask: np.ndarray, keep_seq: list[str]
) -> dict[str, Any]:
    """Score_real_v4.paired, restricted to the sequences in keep_seq."""
    idx = np.random.default_rng(SEED).integers(0, len(keep_seq), size=(RESAMPLES, len(keep_seq)))

    def per_seq(v: np.ndarray) -> np.ndarray:
        return np.array(
            [v[(seq == s) & mask].mean() if np.any((seq == s) & mask) else np.nan for s in keep_seq]
        )

    diff = per_seq(a) - per_seq(b)
    keep = ~np.isnan(diff)
    boots = np.nanmean(np.where(keep[idx], diff[idx], np.nan), axis=1)
    p = float(min(1.0, 2 * min((boots >= 0).mean(), (boots <= 0).mean())))
    return {
        "diff_deg": float(diff[keep].mean()),
        "ci95": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
        "p_boot": p,
        "n_sequences": int(keep.sum()),
    }


def main() -> None:
    meta = frame_meta()
    seq = meta["sequence"]
    all_seq = sorted(set(seq.tolist()))
    no_soho = [s for s in all_seq if not s.startswith("soho")]
    variants = {
        "primary": ("rot", all_seq),
        "raw": ("rot_raw", all_seq),
        "no_soho": ("rot", no_soho),
    }
    result: dict[str, Any] = {
        "note": (
            "post hoc robustness re-analysis added after the AI peer review "
            "(docs/reviews/ai-peer-review.md); same bootstrap and Holm family as the "
            "pre-registered scoring; no new predictions"
        ),
        "looks": {},
    }
    for look, (config_path, frames_path) in LOOKS.items():
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        committed = json.loads(Path(f"outputs/{look}/summary.json").read_text(encoding="utf-8"))
        frames_dir = Path(frames_path)
        out: dict[str, Any] = {}
        for variant, (key, keep_seq) in variants.items():
            comps = {}
            for c in config["comparisons"]:
                mask = {
                    "overall": np.ones(len(seq), bool),
                    "harsh": meta["harsh"],
                    "low_motion": meta["low_motion"],
                }[c["subset"]]
                comps[c["id"]] = {
                    "candidate": c["candidate"],
                    "baseline": c["baseline"],
                    "subset": c["subset"],
                    "primary": bool(c.get("primary")),
                    **paired(
                        errors(frames_dir, c["candidate"], key),
                        errors(frames_dir, c["baseline"], key),
                        seq,
                        mask,
                        keep_seq,
                    ),
                }
            family = {k: v["p_boot"] for k, v in comps.items() if v["primary"]}
            for k, p in holm(family).items():
                comps[k]["p_holm"] = p
            out[variant] = comps
        for cid, c in out["primary"].items():  # must reproduce the committed scoring
            ref = committed["comparisons"][cid]
            assert abs(c["diff_deg"] - ref["diff_deg"]) < 1e-9, (look, cid)
            assert abs(c["p_boot"] - ref["p_boot"]) < 1e-12, (look, cid)
        translation = {}
        for f in sorted(frames_dir.glob("*-cassini.npz")):
            name = f.name[: -len("-cassini.npz")]
            t = errors(frames_dir, name, "trans")
            r = errors(frames_dir, name, "rot")
            v = errors(frames_dir, name, "valid").astype(bool)
            translation[name.replace("_", ":", 1) if "_ev-" in name else name] = {
                "ate_mean_mm": float(1000 * t.mean()),
                "ate_median_mm": float(1000 * np.median(t)),
                "ate_mean_valid_mm": float(1000 * t[v].mean()),
                "are_median_deg": float(np.median(r)),
                "valid_pct": float(100 * v.mean()),
            }
        out["per_method"] = translation
        result["looks"][look] = out
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for look, out in result["looks"].items():
        for cid in out["primary"]:
            row = [f"{look} {cid:5s}"]
            for v in variants:
                c = out[v][cid]
                row.append(f"{v}: {c['diff_deg']:+6.1f} p={c.get('p_holm', c['p_boot']):.3f}")
            print("  ".join(row))


if __name__ == "__main__":
    main()
