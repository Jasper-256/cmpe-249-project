"""Saturation-aware cross-modal self-training (RGB teacher -> event student) on real pairs.

FRESH records RGB and events through one beam splitter, so every real RGB pixel
has an aligned event pixel. A synthetic-trained RGB keypoint model works on
real frames where the image is not saturated; the synthetic-trained event model
does not work on real events at all. This module turns the RGB model into a
teacher for the event model on *unlabeled* real pairs:

1. Teacher keypoints that fall in saturated cells of the RGB clipping map are
   discarded (the saturation mask), because a clipped region carries no reliable
   image evidence.
2. A rigid-body check: RANSAC-EPnP over the surviving keypoints must find a
   consistent pose (frozen 4 px threshold, at least 6 distinct landmarks and an
   inlier share of at least ``min_inlier_fraction``). Frames that fail are dropped.
3. The accepted pose is projected back through the known 3D landmarks, giving a
   complete pseudo-label: keypoints in clipped regions are filled in by geometry.
   This is where the event student is taught what the RGB camera cannot see.

No real ground truth is read anywhere in this module.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray

from saga_pose.evaluation.geometric import ransac_pose_from_sets

MaskMode = Literal["saturation", "none", "random"]
CLIP_GRID = 16
CROP_SIZE = 256

# Cross-trajectory folds: adapt (unlabeled) on two trajectories, test on the other two.
FOLDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "A": (frozenset({"1", "2"}), frozenset({"3", "4"})),
    "B": (frozenset({"3", "4"}), frozenset({"1", "2"})),
}


def trajectory(sequence: str) -> str:
    """Trajectory index of a FRESH real sequence name, e.g. 'cassini-3-far' -> '3'."""
    parts = sequence.split("-")
    if len(parts) != 3:
        raise ValueError(f"unexpected sequence name {sequence!r}")
    return parts[1]


def fold_masks(sequences: Iterable[str], fold: str) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Boolean (adapt, test) masks over frames for one fold; they partition the frames."""
    adapt_set, test_set = FOLDS[fold]
    trajectories = np.asarray([trajectory(name) for name in sequences])
    adapt = np.isin(trajectories, list(adapt_set))
    test = np.isin(trajectories, list(test_set))
    if np.any(adapt & test) or not np.all(adapt | test):
        raise ValueError("fold masks must partition the frames")
    return adapt, test


def keypoint_clipping(
    keypoints_xy: NDArray[np.float64], clipping: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Clipped fraction of the 16x16 clipping-map cell under each keypoint, (N, J).

    Keypoints outside the crop get 1.0 (no usable image evidence there).
    """
    count, joints = keypoints_xy.shape[:2]
    cell = CROP_SIZE / CLIP_GRID
    columns = np.floor(keypoints_xy[..., 0] / cell).astype(np.int64)
    rows = np.floor(keypoints_xy[..., 1] / cell).astype(np.int64)
    inside = (columns >= 0) & (columns < CLIP_GRID) & (rows >= 0) & (rows < CLIP_GRID)
    values = np.ones((count, joints), dtype=np.float64)
    frame = np.broadcast_to(np.arange(count)[:, None], (count, joints))
    values[inside] = clipping[frame[inside], rows[inside], columns[inside]]
    return values


def project_landmarks(
    poses_mm: NDArray[np.float64],
    landmarks_mm: NDArray[np.float64],
    intrinsics: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Project (N, J, 3) object landmarks with (N, 4, 4) object-to-camera poses; (N, J, 2)."""
    camera = np.einsum("nij,nkj->nki", poses_mm[:, :3, :3], landmarks_mm) + poses_mm[:, None, :3, 3]
    depth = camera[..., 2:3]
    homogeneous = np.einsum("nij,nkj->nki", intrinsics, camera)
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = homogeneous[..., :2] / homogeneous[..., 2:3]
    projected[np.broadcast_to(depth <= 0.0, projected.shape)] = np.nan
    return np.asarray(projected, dtype=np.float64)


@dataclass(frozen=True)
class PseudoLabelConfig:
    """Frozen before any real evaluation (docs/real-v4-preregistration.md)."""

    clip_threshold: float = 0.5
    ransac_threshold_px: float = 4.0
    min_inlier_fraction: float = 0.6
    random_seed: int = 249


def teacher_mask(
    keypoint_clip: NDArray[np.float64],
    mode: MaskMode,
    config: PseudoLabelConfig,
    *,
    match_rate: float | None = None,
) -> NDArray[np.bool_]:
    """Which teacher keypoints to discard, (N, J).

    ``saturation`` discards keypoints in cells clipped above the threshold;
    ``none`` keeps all; ``random`` discards keypoints at random with probability
    ``match_rate`` (the saturation mode's discard rate on the same frames), the
    matched-coverage control.
    """
    if mode == "saturation":
        return keypoint_clip > config.clip_threshold
    if mode == "none":
        return np.zeros(keypoint_clip.shape, dtype=np.bool_)
    if match_rate is None:
        raise ValueError("random mode needs the saturation discard rate to match")
    generator = np.random.default_rng(config.random_seed)
    return generator.random(keypoint_clip.shape) < match_rate


def pseudo_labels(
    teacher_keypoints_xy: NDArray[np.float64],
    clipping: NDArray[np.float64],
    landmarks_mm: NDArray[np.float64],
    intrinsics: NDArray[np.float64],
    mode: MaskMode,
    config: PseudoLabelConfig | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], dict[str, float]]:
    """Return (accepted frames, complete pseudo-keypoints, summary statistics)."""
    config = config or PseudoLabelConfig()
    keypoint_clip = keypoint_clipping(teacher_keypoints_xy, clipping)
    saturation_rate = float((keypoint_clip > config.clip_threshold).mean())
    discard = teacher_mask(keypoint_clip, mode, config, match_rate=saturation_rate)
    kept = teacher_keypoints_xy.copy()
    kept[discard] = np.nan
    poses, valid, inlier_fraction = ransac_pose_from_sets(
        [kept], landmarks_mm, intrinsics, threshold_px=config.ransac_threshold_px
    )
    # The solver reports inliers over all J keypoints; the acceptance rule uses the
    # share of the keypoints that survived the mask, so masking is not penalised twice.
    joints = teacher_keypoints_xy.shape[1]
    surviving = np.maximum((~discard).sum(axis=1), 1)
    accepted = valid & (inlier_fraction * joints / surviving >= config.min_inlier_fraction)
    labels = project_landmarks(poses, landmarks_mm, intrinsics)
    accepted &= np.all(np.isfinite(labels), axis=(1, 2))
    stats = {
        "frames": float(len(accepted)),
        "accepted": float(accepted.sum()),
        "accepted_fraction": float(accepted.mean()) if len(accepted) else 0.0,
        "discarded_keypoint_fraction": float(discard.mean()),
        "saturation_rate": saturation_rate,
    }
    return accepted, labels, stats


def pseudo_labels_round2(
    teacher_keypoints_xy: NDArray[np.float64],
    student_keypoints_xy: NDArray[np.float64],
    clipping: NDArray[np.float64],
    landmarks_mm: NDArray[np.float64],
    intrinsics: NDArray[np.float64],
    config: PseudoLabelConfig | None = None,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], dict[str, float]]:
    """Round-2 pseudo-labels from the RGB teacher and the round-1 event student together.

    RGB keypoints are saturation-masked as in round 1; the student's keypoints are
    added as a second correspondence set and RANSAC-EPnP picks the consistent subset
    across both. A frame is accepted when the solve is valid and the inliers (from
    either source) number at least ``min_inlier_fraction`` of the landmarks, so a
    harsh frame with few trustworthy RGB points can still be labelled when the event
    student agrees with them. The accepted pose is projected to every landmark.
    """
    config = config or PseudoLabelConfig()
    keypoint_clip = keypoint_clipping(teacher_keypoints_xy, clipping)
    discard = keypoint_clip > config.clip_threshold
    kept = teacher_keypoints_xy.copy()
    kept[discard] = np.nan
    poses, valid, inlier_fraction = ransac_pose_from_sets(
        [kept, student_keypoints_xy],
        landmarks_mm,
        intrinsics,
        threshold_px=config.ransac_threshold_px,
    )
    joints = teacher_keypoints_xy.shape[1]
    inliers = inlier_fraction * 2 * joints
    accepted = valid & (inliers >= config.min_inlier_fraction * joints)
    labels = project_landmarks(poses, landmarks_mm, intrinsics)
    accepted &= np.all(np.isfinite(labels), axis=(1, 2))
    stats = {
        "frames": float(len(accepted)),
        "accepted": float(accepted.sum()),
        "accepted_fraction": float(accepted.mean()) if len(accepted) else 0.0,
        "discarded_keypoint_fraction": float(discard.mean()),
        "saturation_rate": float(discard.mean()),
    }
    return accepted, labels, stats


@torch.no_grad()
def adapt_batchnorm(model: torch.nn.Module, batches: Iterable[torch.Tensor]) -> int:
    """AdaBN: re-estimate every BatchNorm's running statistics on unlabeled inputs.

    ``batches`` yield already-normalized model inputs. Returns the frames seen.
    """
    norms = [
        module
        for module in model.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None  # cumulative average over all adaptation batches
    was_training = model.training
    model.train()
    seen = 0
    for inputs in batches:
        model(inputs)
        seen += int(inputs.shape[0])
    model.train(was_training)
    return seen


def clip_gated_keypoints(
    rgb_xy: NDArray[np.float64],
    event_xy: NDArray[np.float64],
    clipping: NDArray[np.float64],
    clip_threshold: float = 0.5,
) -> NDArray[np.float64]:
    """Per keypoint: keep the RGB estimate unless its cell is clipped, then use events."""
    use_event = keypoint_clipping(rgb_xy, clipping) > clip_threshold
    return np.asarray(np.where(use_event[..., None], event_xy, rgb_xy), dtype=np.float64)
