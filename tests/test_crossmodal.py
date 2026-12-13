import numpy as np
import torch

from saga_pose.training.crossmodal import (
    PseudoLabelConfig,
    adapt_batchnorm,
    clip_gated_keypoints,
    fold_masks,
    keypoint_clipping,
    project_landmarks,
    pseudo_labels,
    teacher_mask,
)


def _scene(
    count: int = 4, joints: int = 12
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    landmarks = rng.uniform(-80.0, 80.0, size=(joints, 3))
    pose = np.eye(4)
    pose[:3, 3] = [0.0, 0.0, 1000.0]
    poses = np.repeat(pose[None], count, axis=0)
    intrinsics = np.repeat(
        np.array([[800.0, 0, 128], [0, 800.0, 128], [0, 0, 1]])[None], count, axis=0
    )
    landmarks_n = np.repeat(landmarks[None], count, axis=0)
    return poses, landmarks_n, intrinsics, project_landmarks(poses, landmarks_n, intrinsics)


def test_fold_masks_partition() -> None:
    names = ["cassini-1-close", "cassini-2-far", "cassini-3-close", "cassini-4-far"]
    adapt, test = fold_masks(names, "A")
    assert adapt.tolist() == [True, True, False, False]
    assert (adapt ^ test).all()


def test_keypoint_clipping_reads_cell_and_marks_outside() -> None:
    clipping = np.zeros((1, 16, 16))
    clipping[0, 2, 3] = 0.7  # row 2, column 3
    points = np.array([[[3 * 16 + 1.0, 2 * 16 + 1.0], [-5.0, 10.0]]])
    values = keypoint_clipping(points, clipping)
    assert np.allclose(values, [[0.7, 1.0]])


def test_pseudo_labels_recover_clean_projection_and_fill_masked_points() -> None:
    _, landmarks, intrinsics, truth = _scene()
    teacher = truth.copy()
    clipping = np.zeros((len(truth), 16, 16))
    # Corrupt one keypoint per frame and saturate its cell: the mask must drop it and
    # geometry must restore it in the pseudo-label.
    teacher[:, 0] += 40.0
    for index, (x, y) in enumerate(teacher[:, 0]):
        clipping[index, int(y // 16), int(x // 16)] = 1.0
    accepted, labels, stats = pseudo_labels(teacher, clipping, landmarks, intrinsics, "saturation")
    assert accepted.all()
    assert np.abs(labels - truth).max() < 0.5
    assert stats["discarded_keypoint_fraction"] > 0


def test_random_mask_matches_rate() -> None:
    keypoint_clip = np.zeros((2000, 10))
    keypoint_clip[:, :3] = 1.0
    config = PseudoLabelConfig()
    rate = float((keypoint_clip > config.clip_threshold).mean())
    random = teacher_mask(keypoint_clip, "random", config, match_rate=rate)
    assert abs(random.mean() - 0.3) < 0.02


def test_clip_gated_keypoints_swaps_only_clipped() -> None:
    rgb = np.array([[[10.0, 10.0], [100.0, 100.0]]])
    event = np.array([[[11.0, 11.0], [90.0, 90.0]]])
    clipping = np.zeros((1, 16, 16))
    clipping[0, 6, 6] = 0.9  # cell of the second RGB keypoint
    fused = clip_gated_keypoints(rgb, event, clipping)
    assert np.allclose(fused, [[[10.0, 10.0], [90.0, 90.0]]])


def test_adapt_batchnorm_updates_running_stats() -> None:
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4))
    model.eval()
    batches = [torch.randn(8, 3, 4, 4) + 5.0 for _ in range(3)]
    seen = adapt_batchnorm(model, batches)
    assert seen == 24
    assert not model.training
    assert float(model[1].running_mean.abs().mean()) > 0.0


def test_round2_labels_frame_when_rgb_is_mostly_clipped() -> None:
    from saga_pose.training.crossmodal import pseudo_labels_round2

    _, landmarks, intrinsics, truth = _scene(count=2, joints=12)
    clipping = np.ones((2, 16, 16))  # every RGB keypoint saturated: round 1 cannot label
    rgb = truth + 30.0
    student = truth.copy()
    student[:, :3] += 50.0  # a few bad event keypoints; RANSAC must reject them
    accepted_r1, _, _ = pseudo_labels(rgb, clipping, landmarks, intrinsics, "saturation")
    accepted, labels, _ = pseudo_labels_round2(rgb, student, clipping, landmarks, intrinsics)
    assert not accepted_r1.any()
    assert accepted.all()
    assert np.abs(labels - truth).max() < 0.5
