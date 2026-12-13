"""Real-v4 scoring: the single real-label evaluation of the cross-modal self-training study.

Pre-registered in docs/real-v4-preregistration.md (comparisons in
configs/experiments/real_v4_comparisons.yaml). Refuses to run unless that file is
committed and unchanged, and refuses to overwrite an existing summary.

Every arm is solved with the same RANSAC-EPnP (4 px). Rotation error on SOHO is
scored up to the fitted half-turn symmetry (outputs/diagnostics/soho/soho_forensics.json);
the unadjusted error is reported alongside. Every frame is predicted by the fold
model that did not adapt on its trajectory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from saga_pose.data.archives import open_fresh_archive
from saga_pose.data.cache import FreshCropCacheDataset
from saga_pose.data.real import load_real_slices, slice_mask
from saga_pose.evaluation.geometric import ransac_pose_from_sets
from saga_pose.evaluation.pose import pose_error_arrays
from saga_pose.training.crossmodal import clip_gated_keypoints, keypoint_clipping, project_landmarks

OBJECTS = ("cassini", "satty", "soho")
CACHE = Path("data/fresh/cache/crop-v2")
KEYPOINTS = Path("outputs/selftrain/keypoints")
OUT = Path("outputs/real-v4")
FRAMES = Path("checkpoints/real-v4")
CONFIG = Path("configs/experiments/real_v4_comparisons.yaml")
RESAMPLES, SEED = 10_000, 249


def _committed(path: Path) -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(path)], capture_output=True, text=True
    )
    if status.strip() or tracked.returncode != 0:
        raise SystemExit(f"{path} must be committed and unchanged before scoring")


def _rotation_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rel = np.einsum("nji,njk->nik", a, b)
    return np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)))


def _holm(pvalues: dict[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=pvalues.get)  # type: ignore[arg-type]
    adjusted, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def main() -> int:
    global OUT, FRAMES, CONFIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-preregistered", action="store_true", required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/fresh/raw"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--prereg", type=Path, default=Path("docs/real-v4-preregistration.md"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--frames", type=Path, default=FRAMES)
    args = parser.parse_args()
    CONFIG, OUT, FRAMES = args.config, args.out, args.frames
    _committed(CONFIG)
    _committed(args.prereg)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "summary.json").is_file():
        raise SystemExit("real-v4 has already been scored; refusing to re-score")
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    event_arms: list[str] = config["event_arms"]
    axis = np.asarray(
        json.loads(Path("outputs/diagnostics/soho/soho_forensics.json").read_text())[
            "fitted_flip_axis_body_soho4"
        ]
    )
    axis = axis / np.linalg.norm(axis)
    flip = 2.0 * np.outer(axis, axis) - np.eye(3)
    with open_fresh_archive("real", args.raw_root) as archive:
        slices = load_real_slices(archive)

    # per-frame errors for every method, concatenated over objects
    methods: dict[str, dict[str, list[np.ndarray]]] = {}
    meta: dict[str, list[np.ndarray]] = {"sequence": [], "harsh": [], "low_motion": []}
    pseudo_check: dict[str, Any] = {}

    def add(
        name: str, rot: np.ndarray, rot_raw: np.ndarray, trans: np.ndarray, valid: np.ndarray
    ) -> None:
        entry = methods.setdefault(name, {"rot": [], "rot_raw": [], "trans": [], "valid": []})
        entry["rot"].append(rot)
        entry["rot_raw"].append(rot_raw)
        entry["trans"].append(trans)
        entry["valid"].append(valid)

    for obj in OBJECTS:
        cache = FreshCropCacheDataset(CACHE / f"real-{obj}")
        ids = np.asarray(cache.sample_ids)
        truth = np.asarray(cache.array("pose_object_to_camera_mm")).astype(np.float64)
        landmarks = np.asarray(cache.array("landmarks_object_mm")).astype(np.float64)
        intrinsics = np.asarray(cache.array("intrinsics")).astype(np.float64)
        clipping = np.asarray(cache.array("clipping_ratio")).astype(np.float64)
        sequences = np.asarray(cache.sequences)
        frames = np.asarray(cache.array("frame_number")).astype(np.int64)
        harsh = np.zeros(len(ids), bool)
        low = np.zeros(len(ids), bool)
        for seq in set(sequences.tolist()):
            m = sequences == seq
            harsh[m] = slice_mask(frames[m], slices[seq]["harsh"])
            low[m] = slice_mask(frames[m], slices[seq]["low-motion"])
        meta["sequence"].append(sequences)
        meta["harsh"].append(harsh)
        meta["low_motion"].append(low)
        teacher = np.load(Path(f"outputs/real-v2/s2r-u-rgb-tss-{obj}") / "frames_primary.npz")
        index = {s: i for i, s in enumerate(ids)}
        rgb = np.full((len(ids), landmarks.shape[1], 2), np.nan)
        rgb[[index[str(s)] for s in teacher["sample_id"]]] = teacher["predicted_keypoints_xy"]
        sets: dict[str, list[np.ndarray]] = {"rgb": [rgb]}
        for arm in event_arms:
            z = np.load(KEYPOINTS / f"{arm}-{obj}.npz")
            if not np.array_equal(z["sample_id"], ids):
                raise ValueError(f"{arm}-{obj}: sample order mismatch")
            ev = z["keypoints_xy"].astype(np.float64)
            sets[arm] = [ev]
            sets[f"union:{arm}"] = [rgb, ev]
            sets[f"clipgate:{arm}"] = [clip_gated_keypoints(rgb, ev, clipping)]
        for name, keypoint_sets in sets.items():
            poses, valid, _ = ransac_pose_from_sets(
                keypoint_sets, landmarks, intrinsics, threshold_px=4.0
            )
            errors = pose_error_arrays(truth, poses)
            rot_raw = errors["rotation_error_deg"]
            rot = (
                np.minimum(rot_raw, _rotation_angle(poses[:, :3, :3], truth[:, :3, :3] @ flip))
                if obj == "soho"
                else rot_raw
            )
            add(name, rot, rot_raw, errors["translation_error_m"], valid)
            np.savez_compressed(
                (FRAMES.mkdir(parents=True, exist_ok=True) or FRAMES)
                / f"{name.replace(':', '_')}-{obj}.npz",
                rot=rot,
                rot_raw=rot_raw,
                trans=errors["translation_error_m"],
                valid=valid,
            )
        # Diagnostic (post-look): pseudo-label accuracy on adaptation frames vs ground truth.
        from saga_pose.training.crossmodal import (
            FOLDS,
            PseudoLabelConfig,
            fold_masks,
            pseudo_labels,
        )

        truth_xy = project_landmarks(truth, landmarks, intrinsics)
        for mode in ("saturation", "none", "random"):
            errs = []
            for fold in FOLDS:
                adapt, _ = fold_masks(sequences, fold)
                rows = np.flatnonzero(adapt)
                acc, lab, _ = pseudo_labels(
                    rgb[rows],
                    clipping[rows],
                    landmarks[rows],
                    intrinsics[rows],
                    mode,
                    PseudoLabelConfig(),
                )
                errs.append(np.linalg.norm(lab[acc] - truth_xy[rows][acc], axis=-1).ravel())
            e = np.concatenate(errs) if errs else np.zeros(0)
            pseudo_check[f"{obj}:{mode}"] = {
                "median_px": float(np.median(e)),
                "p90_px": float(np.percentile(e, 90)),
                "n_keypoints": int(e.size),
            }
        clip_kp = keypoint_clipping(rgb, clipping)
        pseudo_check[f"{obj}:rgb_keypoint_clipped_share"] = float((clip_kp > 0.5).mean())

    seq = np.concatenate(meta["sequence"])
    harsh = np.concatenate(meta["harsh"])
    low = np.concatenate(meta["low_motion"])
    table = {
        name: {k: np.concatenate(v) for k, v in entry.items()} for name, entry in methods.items()
    }
    seq_names = sorted(set(seq.tolist()))
    idx = np.random.default_rng(SEED).integers(0, len(seq_names), size=(RESAMPLES, len(seq_names)))

    def per_seq(name: str, mask: np.ndarray, key: str = "rot") -> np.ndarray:
        values = table[name][key]
        return np.array(
            [
                values[(seq == s) & mask].mean() if np.any((seq == s) & mask) else np.nan
                for s in seq_names
            ]
        )

    def summarise(name: str) -> dict[str, Any]:
        e = table[name]
        out: dict[str, Any] = {}
        for label, mask in (
            ("overall", np.ones_like(harsh)),
            ("harsh", harsh),
            ("low_motion", low),
        ):
            out[label] = {
                "are_pooled_deg": float(e["rot"][mask].mean()),
                "are_raw_pooled_deg": float(e["rot_raw"][mask].mean()),
                "are_seq_mean_deg": float(np.nanmean(per_seq(name, mask))),
                "rot10_pct": float(100 * (e["rot"][mask] < 10).mean()),
                "ate_pooled_m": float(e["trans"][mask].mean()),
                "pnp_valid_pct": float(100 * e["valid"][mask].mean()),
                "frames": int(mask.sum()),
            }
        return out

    def paired(a: str, b: str, subset: str) -> dict[str, float]:
        mask = {"overall": np.ones_like(harsh), "harsh": harsh, "low_motion": low}[subset]
        d = per_seq(a, mask) - per_seq(b, mask)
        keep = ~np.isnan(d)
        d = d[keep]
        boots = np.nanmean(
            np.where(keep[idx], (per_seq(a, mask) - per_seq(b, mask))[idx], np.nan), axis=1
        )
        p = float(min(1.0, 2 * min((boots >= 0).mean(), (boots <= 0).mean())))
        return {
            "diff_deg": float(d.mean()),
            "ci95": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
            "p_boot": p,
            "n_sequences": int(keep.sum()),
        }

    comparisons = {
        c["id"]: {**c, **paired(c["candidate"], c["baseline"], c["subset"])}
        for c in config["comparisons"]
    }
    family = {k: v["p_boot"] for k, v in comparisons.items() if v.get("primary")}
    for k, p in _holm(family).items():
        comparisons[k]["p_holm"] = p
    summary = {
        "note": "real-v4, fourth real look; see docs/real-v4-preregistration.md",
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip(),
        "methods": {name: summarise(name) for name in table},
        "comparisons": comparisons,
        "pseudo_label_accuracy_post_hoc": pseudo_check,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for k, v in comparisons.items():
        low, high = v["ci95"]
        holm = v.get("p_holm", float("nan"))
        print(f"{k}: {v['diff_deg']:+.2f} [{low:+.2f}, {high:+.2f}] p_holm={holm:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
