"""Saturation-aware cross-modal self-training of the event branch (real-v4 study).

Stages (pre-registered in docs/real-v4-preregistration.md):

  train   --arm ARM --seed S                      self-train event students per object and fold
          (st-sat|st-none|st-rand: real-v4; tst1|st2|tst2: real-v5, event memory and round 2)
  adabn                                          AdaBN baseline per object and fold
  predict                                        test-fold keypoints of every event arm (label-free)
  predict-adapt                                  adaptation-fold keypoints of a round-1 arm,
                                                 label-free; the student half of round 2
  score   --confirm-preregistered                the single real-label evaluation (fourth look)

Training and prediction read real RGB, real events and the real clipping map,
never real labels. Every real frame is predicted by the model of the fold that
did NOT adapt on its trajectory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from saga_pose.data.cache import FreshCropCacheDataset
from saga_pose.data.dataset import FreshItem
from saga_pose.data.sim2real import augment_batch, augment_config
from saga_pose.data.temporal import TemporalEventDataset
from saga_pose.models.heatmaps import decode_heatmap_argmax
from saga_pose.training.crossmodal import (
    FOLDS,
    MaskMode,
    PseudoLabelConfig,
    adapt_batchnorm,
    fold_masks,
    pseudo_labels,
    pseudo_labels_round2,
)
from saga_pose.training.engine import ModelSpec, build_model, forward, heatmap_loss, protocol_inputs

OBJECTS = ("cassini", "satty", "soho")
CACHE = Path("data/fresh/cache/crop-v2")
TEACHER = "outputs/real-v2/s2r-u-rgb-tss-{obj}"  # synthetic-trained RGB model, round 2
STUDENT_INIT = "outputs/runs/events-v1/ev-noise-s{seed}-{obj}"  # best round-3 event arm
TEMPORAL = Path("data/fresh/cache/temporal-v1")


@dataclass(frozen=True)
class Arm:
    mode: MaskMode
    temporal: bool = False
    source: str | None = None  # round-1 arm whose adaptation-fold keypoints join round 2


ARMS: dict[str, Arm] = {
    "st-sat": Arm("saturation"),
    "st-none": Arm("none"),
    "st-rand": Arm("random"),
    "tst1": Arm("saturation", temporal=True),
    "st2": Arm("saturation", source="ev-st-sat-s249"),
    "tst2": Arm("saturation", temporal=True, source="ev-tst1-s249"),
}
ARM_MODES: dict[str, MaskMode] = {name: arm.mode for name, arm in ARMS.items()}
OUT = Path("outputs/selftrain")
CKPT = Path("checkpoints/selftrain")
MIN_ACCEPTED = 64

# Frozen training settings (identical for every self-training arm).
EPOCHS = 6
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
BATCH = 16
WARMUP = 50
REAL_AUGMENT = "sim2real-v1"
SYN_AUGMENT = "sim2real-v1-native-noise"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


class PseudoLabelled(Dataset[FreshItem]):
    """Real frames with pseudo-keypoints in place of the (never read) labels."""

    def __init__(self, base: Dataset[FreshItem], rows: np.ndarray, labels: np.ndarray) -> None:
        self.base, self.rows, self.labels = base, rows, labels

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> FreshItem:
        item = dict(self.base[int(self.rows[index])])
        item["keypoints_xy"] = torch.as_tensor(self.labels[index], dtype=torch.float32)
        return cast(FreshItem, item)


def _teacher(obj: str, cache: FreshCropCacheDataset) -> tuple[np.ndarray, np.ndarray]:
    """Teacher keypoints aligned to cache order, plus the cache rows (identity)."""
    frames = np.load(Path(TEACHER.format(obj=obj)) / "frames_primary.npz")
    index = {sample: row for row, sample in enumerate(cache.sample_ids)}
    rows = np.asarray([index[str(sample)] for sample in frames["sample_id"]])
    keypoints = np.full((len(cache), frames["predicted_keypoints_xy"].shape[1], 2), np.nan)
    keypoints[rows] = frames["predicted_keypoints_xy"]
    if np.isnan(keypoints).any():
        raise ValueError(f"{obj}: teacher predictions do not cover every real frame")
    return keypoints, np.arange(len(cache))


def _real(obj: str, temporal: bool) -> Dataset[FreshItem]:
    cache = FreshCropCacheDataset(CACHE / f"real-{obj}")
    if not temporal:
        return cache
    return TemporalEventDataset(cache, "frames", precomputed=TEMPORAL / f"real-{obj}")


def _synthetic(obj: str, temporal: bool) -> Dataset[FreshItem]:
    cache = FreshCropCacheDataset(CACHE / f"{obj}-train")
    return TemporalEventDataset(cache, "pose") if temporal else cache


def _student(
    obj: str, seed: int, device: torch.device, temporal: bool = False
) -> tuple[torch.nn.Module, ModelSpec, Path]:
    run = Path(STUDENT_INIT.format(seed=seed, obj=obj))
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    spec = ModelSpec(**report["spec"])
    if temporal:
        # Same weights; the input becomes the 3-channel event-memory map.
        spec = replace(spec, event_representation="temporal")
    checkpoint = Path(report["provenance"]["checkpoint"])
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    joints = int(
        np.load(Path(TEACHER.format(obj=obj)) / "frames_primary.npz")[
            "predicted_keypoints_xy"
        ].shape[1]
    )
    model = build_model(spec, joints, pretrained=False).to(device)
    model.load_state_dict(state["model"])
    return model, spec, checkpoint


def _array(cache: FreshCropCacheDataset, key: str) -> np.ndarray:
    return np.asarray(cache.array(key)).astype(np.float64)


def make_pseudo(
    obj: str, fold: str, mode: MaskMode, source: str | None = None
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    cache = FreshCropCacheDataset(CACHE / f"real-{obj}")
    teacher, _ = _teacher(obj, cache)
    adapt, _ = fold_masks(cache.sequences, fold)
    rows = np.flatnonzero(adapt)
    if source is not None:
        stored = np.load(OUT / "adapt_keypoints" / f"{source}-{obj}-{fold}.npz")
        if not np.array_equal(stored["rows"], rows):
            raise ValueError(f"{source}-{obj}-{fold}: adaptation rows differ")
        accepted, labels, stats = pseudo_labels_round2(
            teacher[rows],
            stored["keypoints_xy"].astype(np.float64),
            _array(cache, "clipping_ratio")[rows],
            _array(cache, "landmarks_object_mm")[rows],
            _array(cache, "intrinsics")[rows],
            PseudoLabelConfig(),
        )
        return rows[accepted], labels[accepted], stats
    accepted, labels, stats = pseudo_labels(
        teacher[rows],
        _array(cache, "clipping_ratio")[rows],
        _array(cache, "landmarks_object_mm")[rows],
        _array(cache, "intrinsics")[rows],
        mode,
        PseudoLabelConfig(),
    )
    return rows[accepted], labels[accepted], stats


def _warmup_cosine(total: int) -> Any:
    def factor(step: int) -> float:
        warm = min(1.0, (step + 1) / WARMUP)
        return warm * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))

    return factor


def _cycle(loader: DataLoader[FreshItem]) -> Any:
    while True:
        yield from loader


def train(arm: str, seed: int) -> None:
    device = torch.device("cuda")
    arm_spec = ARMS[arm]
    mode = arm_spec.mode
    for obj in OBJECTS:
        for fold in FOLDS:
            name = f"ev-{arm}-s{seed}-{obj}-{fold}"
            out = CKPT / name
            if (out / "model.pt").is_file():
                print(f"skip {name}", flush=True)
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            rows, labels, stats = make_pseudo(obj, fold, mode, arm_spec.source)
            model, spec, init_ckpt = _student(obj, seed, device, arm_spec.temporal)
            out.mkdir(parents=True, exist_ok=True)
            record: dict[str, Any] = {
                "name": name,
                "arm": arm,
                "mode": mode,
                "temporal": arm_spec.temporal,
                "round2_source": arm_spec.source,
                "seed": seed,
                "object": obj,
                "fold": fold,
                "pseudo": stats,
                "accepted_adapt_frames": len(rows),
                "init_checkpoint": str(init_ckpt),
                "init_checkpoint_sha256": _sha256(init_ckpt),
                "git_commit": _git_commit(),
                "spec": spec.as_dict(),
                "settings": {
                    "epochs": EPOCHS,
                    "lr": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "batch": BATCH,
                    "warmup": WARMUP,
                    "real_augment": REAL_AUGMENT,
                    "syn_augment": SYN_AUGMENT,
                    "pseudo_config": PseudoLabelConfig().__dict__,
                },
            }
            started = time.perf_counter()
            if len(rows) < MIN_ACCEPTED:
                record["trained"] = (
                    False  # pre-registered rule: too few pseudo-labels, keep the init
                )
            else:
                real = PseudoLabelled(_real(obj, arm_spec.temporal), rows, labels)
                synthetic = _synthetic(obj, arm_spec.temporal)
                generator = torch.Generator().manual_seed(seed)
                real_loader = DataLoader(
                    real,
                    batch_size=BATCH,
                    shuffle=True,
                    drop_last=True,
                    generator=generator,
                    num_workers=2,
                )
                syn_loader = DataLoader(
                    synthetic,
                    batch_size=BATCH,
                    shuffle=True,
                    drop_last=True,
                    generator=torch.Generator().manual_seed(seed + 1),
                    num_workers=2,
                )
                steps = EPOCHS * max(1, len(real) // BATCH)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
                )
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _warmup_cosine(steps))
                real_cfg, syn_cfg = augment_config(REAL_AUGMENT), augment_config(SYN_AUGMENT)
                aug_gen = torch.Generator().manual_seed(seed + 7919)
                real_iter, syn_iter = _cycle(real_loader), _cycle(syn_loader)
                losses: list[float] = []
                for step in range(steps):
                    model.train()
                    loss = torch.zeros((), device=device)
                    for batch, cfg, protocol in (
                        (next(real_iter), real_cfg, "natural"),
                        (next(syn_iter), syn_cfg, "tss"),
                    ):
                        inputs = protocol_inputs(batch, spec, protocol)  # type: ignore[arg-type]
                        inputs, keypoints, _ = augment_batch(
                            inputs, batch["keypoints_xy"], cfg, aug_gen, event_neutral=0.0
                        )
                        prediction = cast(torch.Tensor, forward(model, spec, inputs, device))
                        loss = loss + heatmap_loss(prediction.float(), keypoints.to(device))
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"{name}: non-finite loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
                    losses.append(float(loss.detach()))
                    if step % 100 == 0:
                        print(
                            f"{name} step {step}/{steps} loss {np.mean(losses[-100:]):.5f}",
                            flush=True,
                        )
                record["trained"] = True
                record["steps"] = steps
                record["final_loss_mean_last100"] = float(np.mean(losses[-100:]))
            record["elapsed_seconds"] = time.perf_counter() - started
            torch.save({"model": model.state_dict(), "spec": spec.as_dict()}, out / "model.pt")
            (out / "record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"done {name} accepted={len(rows)} trained={record['trained']}", flush=True)


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, strength: float) -> torch.Tensor:  # type: ignore[override]
        ctx.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore[override]
        return -ctx.strength * grad, None


def dann(seed: int) -> None:
    """DANN baseline (Ganin & Lempitsky 2015): adversarial synthetic-vs-real feature alignment.

    Same init, steps, batch sizes and augmentation as the self-training arms, but the
    real batches carry no pseudo-labels: only a domain classifier on the two coarsest
    pyramid levels (global average pooled), behind a gradient-reversal layer with
    the standard schedule 2 / (1 + exp(-10 p)) - 1. Settings fixed before scoring.
    """
    from saga_pose.models.heatmaps import fuse_pyramid

    device = torch.device("cuda")
    for obj in OBJECTS:
        cache = FreshCropCacheDataset(CACHE / f"real-{obj}")
        for fold in FOLDS:
            name = f"ev-dann-s{seed}-{obj}-{fold}"
            out = CKPT / name
            if (out / "model.pt").is_file():
                continue
            torch.manual_seed(seed)
            model, spec, init_ckpt = _student(obj, seed, device)
            single = cast(Any, model)
            channels = int(sum(single.feature_channels[-2:]))
            head = torch.nn.Sequential(
                torch.nn.Linear(channels, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.5),
                torch.nn.Linear(256, 1),
            ).to(device)
            adapt, _ = fold_masks(cache.sequences, fold)
            real = Subset(cache, np.flatnonzero(adapt).tolist())
            synthetic = FreshCropCacheDataset(CACHE / f"{obj}-train")
            real_loader = DataLoader(
                real,
                batch_size=BATCH,
                shuffle=True,
                drop_last=True,
                generator=torch.Generator().manual_seed(seed),
                num_workers=2,
            )
            syn_loader = DataLoader(
                synthetic,
                batch_size=BATCH,
                shuffle=True,
                drop_last=True,
                generator=torch.Generator().manual_seed(seed + 1),
                num_workers=2,
            )
            steps = EPOCHS * max(1, len(real) // BATCH)
            optimizer = torch.optim.AdamW(
                list(model.parameters()) + list(head.parameters()),
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _warmup_cosine(steps))
            real_cfg, syn_cfg = augment_config(REAL_AUGMENT), augment_config(SYN_AUGMENT)
            aug_gen = torch.Generator().manual_seed(seed + 7919)
            real_iter, syn_iter = _cycle(real_loader), _cycle(syn_loader)
            started = time.perf_counter()
            losses: list[float] = []
            for step in range(steps):
                model.train()
                head.train()
                strength = 2.0 / (1.0 + math.exp(-10.0 * step / steps)) - 1.0
                syn_batch, real_batch = next(syn_iter), next(real_iter)
                syn_in, syn_kp, _ = augment_batch(
                    protocol_inputs(syn_batch, spec, "tss"),
                    syn_batch["keypoints_xy"],
                    syn_cfg,
                    aug_gen,
                    event_neutral=0.0,
                )
                real_in, _, _ = augment_batch(
                    protocol_inputs(real_batch, spec, "natural"),
                    real_batch["keypoints_xy"],  # transformed but never used as a target
                    real_cfg,
                    aug_gen,
                    event_neutral=0.0,
                )
                inputs = torch.cat([syn_in["event"], real_in["event"]]).to(device)
                features = single.pyramid_features(single.normalize(inputs))
                heatmaps = single.head(fuse_pyramid(features[: len(features)], single.lateral))
                task = heatmap_loss(heatmaps[:BATCH].float(), syn_kp.to(device))
                pooled = torch.cat([level.mean(dim=(2, 3)) for level in features[-2:]], dim=1)
                logits = head(_GradientReversal.apply(pooled, strength)).squeeze(1)
                domain_target = torch.cat([torch.zeros(BATCH), torch.ones(BATCH)]).to(device)
                domain = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits.float(), domain_target
                )
                if step == 0:
                    # Label-free scale rule (fixed before scoring): the domain term starts at
                    # the task term's magnitude, then the scale stays frozen.
                    domain_scale = float(task.detach()) / max(float(domain.detach()), 1e-8)
                loss = task + domain_scale * domain
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{name}: non-finite loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach()))
                if step % 100 == 0:
                    print(
                        f"{name} step {step}/{steps} loss {np.mean(losses[-100:]):.5f}", flush=True
                    )
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "spec": spec.as_dict()}, out / "model.pt")
            record = {
                "name": name,
                "steps": steps,
                "adapt_frames": len(real),
                "domain_scale": domain_scale,
                "init_checkpoint": str(init_ckpt),
                "elapsed_seconds": time.perf_counter() - started,
                "final_loss_mean_last100": float(np.mean(losses[-100:])),
                "git_commit": _git_commit(),
            }
            (out / "record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"done {name}", flush=True)


@torch.no_grad()
def _predict(
    model: torch.nn.Module,
    spec: ModelSpec,
    cache: Dataset[FreshItem],
    rows: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(Subset(cache, rows.tolist()), batch_size=32, shuffle=False, num_workers=2)
    out: list[np.ndarray] = []
    for batch in loader:
        inputs = protocol_inputs(batch, spec, "natural")
        heatmaps = cast(torch.Tensor, forward(model, spec, inputs, device))
        out.append(decode_heatmap_argmax(heatmaps.float())[0].cpu().double().numpy())
    return np.concatenate(out)


def adabn() -> None:
    device = torch.device("cuda")
    for obj in OBJECTS:
        cache = FreshCropCacheDataset(CACHE / f"real-{obj}")
        for fold in FOLDS:
            out = CKPT / f"ev-adabn-s249-{obj}-{fold}"
            if (out / "model.pt").is_file():
                continue
            model, spec, init_ckpt = _student(obj, 249, device)
            adapt, _ = fold_masks(cache.sequences, fold)
            loader = DataLoader(
                Subset(cache, np.flatnonzero(adapt).tolist()),
                batch_size=32,
                shuffle=False,
                num_workers=2,
            )
            single = cast(Any, model)
            batches = (
                single.normalize(protocol_inputs(b, spec, "natural")["event"].to(device))
                for b in loader
            )
            seen = adapt_batchnorm(model, batches)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "spec": spec.as_dict()}, out / "model.pt")
            (out / "record.json").write_text(
                json.dumps({"frames_seen": seen, "init_checkpoint": str(init_ckpt)}, indent=2),
                encoding="utf-8",
            )
            print(f"adabn {obj} {fold} frames={seen}", flush=True)


def _fold_model(
    arm: str, obj: str, fold: str, joints: int, device: torch.device
) -> tuple[torch.nn.Module, ModelSpec]:
    if arm.startswith("ev-ref"):
        model, spec, _ = _student(obj, int(arm.rsplit("s", 1)[1]), device)
        return model, spec
    state = torch.load(
        CKPT / f"{arm}-{obj}-{fold}" / "model.pt", map_location=device, weights_only=True
    )
    spec = ModelSpec(**state["spec"])
    model = build_model(spec, joints, pretrained=False).to(device)
    model.load_state_dict(state["model"])
    return model, spec


def _joints(obj: str) -> int:
    frames = np.load(Path(TEACHER.format(obj=obj)) / "frames_primary.npz")
    return int(frames["predicted_keypoints_xy"].shape[1])


def predict_adapt(arms: list[str]) -> None:
    """Adaptation-fold keypoints of round-1 arms (label-free): the student half of round 2.

    Each fold's model predicts the frames it adapted on, which is what self-training
    round 2 uses; these predictions are never scored.
    """
    device = torch.device("cuda")
    (OUT / "adapt_keypoints").mkdir(parents=True, exist_ok=True)
    for obj in OBJECTS:
        cache = FreshCropCacheDataset(CACHE / f"real-{obj}")
        for arm in arms:
            for fold in FOLDS:
                target = OUT / "adapt_keypoints" / f"{arm}-{obj}-{fold}.npz"
                if target.is_file():
                    continue
                adapt, _ = fold_masks(cache.sequences, fold)
                rows = np.flatnonzero(adapt)
                model, spec = _fold_model(arm, obj, fold, _joints(obj), device)
                data = _real(obj, spec.event_representation == "temporal")
                keypoints = _predict(model, spec, data, rows, device)
                np.savez_compressed(target, rows=rows, keypoints_xy=keypoints.astype(np.float32))
                print(f"adapt-predicted {arm} {obj} {fold}", flush=True)


def predict(arms: list[str]) -> None:
    """Write outputs/selftrain/keypoints/<arm>-<obj>.npz in cache order (label-free)."""
    device = torch.device("cuda")
    (OUT / "keypoints").mkdir(parents=True, exist_ok=True)
    for obj in OBJECTS:
        cache = FreshCropCacheDataset(CACHE / f"real-{obj}")
        for arm in arms:
            target = OUT / "keypoints" / f"{arm}-{obj}.npz"
            if target.is_file():
                continue
            joints = int(
                np.load(Path(TEACHER.format(obj=obj)) / "frames_primary.npz")[
                    "predicted_keypoints_xy"
                ].shape[1]
            )
            keypoints = np.full((len(cache), joints, 2), np.nan)
            for fold in FOLDS:
                _, test = fold_masks(cache.sequences, fold)
                rows = np.flatnonzero(test)
                model, spec = _fold_model(arm, obj, fold, joints, device)
                data = _real(obj, spec.event_representation == "temporal")
                keypoints[rows] = _predict(model, spec, data, rows, device)
            np.savez_compressed(
                target,
                sample_id=np.asarray(cache.sample_ids),
                keypoints_xy=keypoints.astype(np.float32),
            )
            print(f"predicted {arm} {obj}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--arm", choices=sorted(ARM_MODES), required=True)
    tr.add_argument("--seed", type=int, default=249)
    sub.add_parser("adabn")
    da = sub.add_parser("dann")
    da.add_argument("--seed", type=int, default=249)
    pr = sub.add_parser("predict")
    pr.add_argument("--arms", nargs="+", required=True)
    pa = sub.add_parser("predict-adapt")
    pa.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.arm, args.seed)
    elif args.stage == "adabn":
        adabn()
    elif args.stage == "dann":
        dann(args.seed)
    elif args.stage == "predict-adapt":
        predict_adapt(args.arms)
    else:
        predict(args.arms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
