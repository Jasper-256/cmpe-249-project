"""Event memory: stack the current event frame with older ones into a 3-channel input.

A single 1/30 s event frame is nearly empty when the target barely moves (FRESH
low-motion frames). A label-free check (2026-12-13; object/background activity
ratio inside the RGB teacher's keypoint box, real low-motion frames) showed that
short windows do not help: 0.4 s gives ratios of 0.98-2.1, no better than one
frame. Longer memory does: 0.5-3 s gives 1.75-2.91. When nothing moves, the edges
from the last motion are still where the object is. Channels, ending at frame t:

    channel 0: frame t                          (now)
    channel 1: frames t-1 .. t-15               (last 0.5 s)
    channel 2: frames t-16 .. t-90              (0.5 s to 3 s ago)

each the mean warped event activity over the window. Each crop is centred on its
own box, so every neighbour is warped into the current crop's pixel frame (exact
scale and shift: crops are axis-aligned squares resized to 256 px). An empty
window copies the previous channel.

Neighbours. Real sequences use consecutive frame numbers in the same sequence (no
labels). The synthetic split is one render sequence turning 1 degree per frame, so
a 3 s synthetic window would be a 90 degree smear that real data never shows;
synthetic neighbours are kept only within 3 degrees of the current ground-truth
rotation (training labels). Synthetic memory channels are therefore close copies
of the current frame, and the student learns to use memory from real frames.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from saga_pose.data.cache import FreshCropCacheDataset
from saga_pose.data.dataset import FreshItem

WINDOWS: tuple[tuple[int, ...], ...] = ((0,), tuple(range(1, 16)), tuple(range(16, 91)))
Continuity = Literal["frames", "pose"]
MAX_SYNTHETIC_DEG = 3.0
VERSION = "temporal-v1"


def _rotation_deg(a: np.ndarray, b: np.ndarray) -> float:
    cos = (np.trace(a.T @ b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def crop_to_crop_grid(current: np.ndarray, neighbour: np.ndarray, size: int = 256) -> torch.Tensor:
    """Sampling grid (1, size, size, 2) that reads a neighbour crop in the current crop's frame.

    Boxes are (x0, y0, x1, y1) squares in source pixels; ``align_corners=False``.
    """
    cx0, cy0, cx1, cy1 = (float(v) for v in current)
    nx0, ny0, nx1, ny1 = (float(v) for v in neighbour)
    cw, ch, nw, nh = cx1 - cx0, cy1 - cy0, nx1 - nx0, ny1 - ny0
    axis = (torch.arange(size, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
    gx = (cw / nw) * axis + (2.0 * (cx0 - nx0) / nw + cw / nw - 1.0)
    gy = (ch / nh) * axis + (2.0 * (cy0 - ny0) / nh + ch / nh - 1.0)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    return torch.stack((grid_x, grid_y), dim=-1)[None]


def neighbour_table(base: FreshCropCacheDataset, continuity: Continuity) -> np.ndarray:
    """(N, max_step + 1) rows of usable neighbours at each step back, -1 if none."""
    sequences = np.asarray(base.sequences)
    frames = np.asarray(base.array("frame_number")).astype(np.int64)
    lookup = {
        (str(s), int(f)): row for row, (s, f) in enumerate(zip(sequences, frames, strict=True))
    }
    rotations = (
        np.asarray(base.array("pose_object_to_camera_mm"))[:, :3, :3].astype(np.float64)
        if continuity == "pose"
        else None
    )
    steps = max(max(window) for window in WINDOWS)
    table = np.full((len(frames), steps + 1), -1, dtype=np.int64)
    for row, (sequence, frame) in enumerate(zip(sequences, frames, strict=True)):
        table[row, 0] = row
        for step in range(1, steps + 1):
            other = lookup.get((str(sequence), int(frame) - step))
            if other is None:
                break  # a window only reaches back through a contiguous run
            if rotations is not None and (
                _rotation_deg(rotations[row], rotations[other]) > MAX_SYNTHETIC_DEG
            ):
                break
            table[row, step] = other
    return table


def temporal_map(
    row: int,
    table: np.ndarray,
    activity: np.ndarray,
    crops: np.ndarray,
    device: torch.device | None = None,
) -> torch.Tensor:
    """The (3, H, W) event-memory map for one frame, values in [0, 1]."""
    device = device or torch.device("cpu")
    channels: list[torch.Tensor] = []
    for window in WINDOWS:
        others = [int(table[row, step]) for step in window if table[row, step] >= 0]
        if not others:
            channels.append(
                channels[-1] if channels else torch.zeros(activity.shape[-2:], device=device)
            )
            continue
        images = torch.as_tensor(
            np.stack([np.asarray(activity[o]) for o in others]), dtype=torch.float32
        )
        images = (images.to(device) / 255.0).reshape(len(others), 1, *activity.shape[-2:])
        grids = torch.cat(
            [crop_to_crop_grid(crops[row], crops[o], activity.shape[-1]) for o in others]
        )
        warped = F.grid_sample(
            images, grids.to(device), mode="bilinear", padding_mode="zeros", align_corners=False
        )
        channels.append(warped[:, 0].mean(dim=0))
    return torch.stack(channels)


def precompute(
    base: FreshCropCacheDataset, continuity: Continuity, out_dir: Path, device: torch.device
) -> Path:
    """Write ``event_temporal_uint8.npy`` (N, 3, H, W) plus a manifest; returns the array path."""
    table = neighbour_table(base, continuity)
    activity = base.array("event_activity_uint8")
    crops = np.asarray(base.array("crop_xyxy")).astype(np.float64)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "event_temporal_uint8.npy"
    array = np.lib.format.open_memmap(
        target, mode="w+", dtype=np.uint8, shape=(len(table), 3, *activity.shape[-2:])
    )
    for row in range(len(table)):
        array[row] = (
            (temporal_map(row, table, activity, crops, device) * 255.0)
            .round()
            .clamp(0, 255)
            .byte()
            .cpu()
            .numpy()
        )
    array.flush()
    manifest = {
        "version": VERSION,
        "windows": [list(window) for window in WINDOWS],
        "continuity": continuity,
        "max_synthetic_deg": MAX_SYNTHETIC_DEG,
        "frames": len(table),
        "sample_ids_sha256": hashlib.sha256("\n".join(base.sample_ids).encode()).hexdigest(),
        "source_manifest_sha256": hashlib.sha256(
            (base.cache_root / "manifest.json").read_bytes()
        ).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


class TemporalEventDataset(Dataset[FreshItem]):
    """Wrap a crop cache and add ``event_temporal`` (3, 256, 256) to every item.

    With ``precomputed`` (a directory written by :func:`precompute`), maps are read
    from disk after checking the sample order; otherwise they are built on the fly.
    """

    def __init__(
        self, base: FreshCropCacheDataset, continuity: Continuity, precomputed: Path | None = None
    ) -> None:
        self.base = base
        self.sample_ids = base.sample_ids
        self.sequences = base.sequences
        self.precomputed = precomputed
        self._stored: np.ndarray | None = None
        self._activity: np.ndarray | None = None
        if precomputed is not None:
            manifest = json.loads((precomputed / "manifest.json").read_text(encoding="utf-8"))
            digest = hashlib.sha256("\n".join(base.sample_ids).encode()).hexdigest()
            if manifest["sample_ids_sha256"] != digest or manifest["version"] != VERSION:
                raise ValueError(f"{precomputed}: temporal cache does not match this dataset")
        else:
            self.table = neighbour_table(base, continuity)
            self.crops = np.asarray(base.array("crop_xyxy")).astype(np.float64)

    def __getstate__(self) -> dict[str, object]:
        # Memory maps are reopened in each DataLoader worker instead of being pickled.
        state = dict(self.__dict__)
        state["_stored"] = None
        state["_activity"] = None
        return state

    def __len__(self) -> int:
        return len(self.base)

    def array(self, key: str) -> np.ndarray:
        return np.asarray(self.base.array(key))

    def temporal_map(self, row: int) -> torch.Tensor:
        if self.precomputed is not None:
            if self._stored is None:
                self._stored = np.load(self.precomputed / "event_temporal_uint8.npy", mmap_mode="r")
            return torch.as_tensor(np.array(self._stored[row]), dtype=torch.float32) / 255.0
        if self._activity is None:
            self._activity = self.base.array("event_activity_uint8")
        return temporal_map(row, self.table, self._activity, self.crops)

    def __getitem__(self, index: int) -> FreshItem:
        item = dict(self.base[index])
        item["event_temporal"] = self.temporal_map(index)
        return item  # type: ignore[return-value]
