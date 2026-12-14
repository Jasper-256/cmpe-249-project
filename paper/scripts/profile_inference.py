"""Inference cost of every round-2 model architecture (paper Table: system metrics).

Builds each model with random weights (latency, FLOPs and parameter counts do
not depend on the weight values), runs batch-1 forward passes on 256x256 crops,
and records parameters, fusion parameters, forward FLOPs, and median latency on
CPU and (if present) Apple MPS. Accuracy is not measured here.

Usage: PYTHONPATH=src python paper/scripts/profile_inference.py
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from saga_pose.models.fusion import FusionHeatmapRegressor
from saga_pose.models.heatmaps import HRNetHeatmapRegressor

BACKBONE = "hrnet_w18_small_v2.ms_in1k"
J = 18  # Cassini/Satty keypoints (SOHO: 26; only the last 1x1 conv changes)
RULES = [
    ("rgb_only", None),
    ("mean", "mean"),
    ("content_gate", "content_gate"),
    ("content_clip_gate", "content_clip_gate"),
    ("clip_gate", "clip_gate"),
    ("clip_gate_constant", "clip_gate_constant"),
    ("attention", "attention"),
    ("attention_clip", "attention_clip"),
]
OUT = Path("paper/data/inference_profile.json")


def build(rule: str | None) -> torch.nn.Module:
    torch.manual_seed(249)
    if rule is None:
        return HRNetHeatmapRegressor(J, pretrained=False).eval()
    return FusionHeatmapRegressor(J, backbone_name=BACKBONE, fusion=rule, pretrained=False).eval()


def inputs(rule: str | None, device: str) -> tuple:
    g = torch.Generator().manual_seed(0)
    rgb = torch.rand(1, 3, 256, 256, generator=g).to(device)
    if rule is None:
        return (rgb,)
    ev = torch.rand(1, 3, 256, 256, generator=g).to(device)
    s = torch.rand(1, 16, 16, generator=g).to(device)
    return (rgb, ev, s)


def latency_ms(model: torch.nn.Module, args: tuple, device: str, warmup: int, reps: int) -> dict:
    times = []
    with torch.inference_mode():
        for i in range(warmup + reps):
            if device == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            model(*args)
            if device == "mps":
                torch.mps.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1e3)
    return {
        "median_ms": statistics.median(times),
        "p90_ms": sorted(times)[int(0.9 * len(times)) - 1],
        "reps": reps,
    }


def main() -> None:
    torch.set_num_threads(4)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    rows = []
    for name, rule in RULES:
        model = build(rule)
        params = sum(p.numel() for p in model.parameters())
        fusion_params = model.fusion_parameter_count() if rule is not None else 0
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            model(*inputs(rule, "cpu"))
        row = {
            "model": name,
            "params": params,
            "fusion_params": fusion_params,
            "gflops": fc.get_total_flops() / 1e9,
        }
        for dev in devices:
            m = model.to(dev)
            row[dev] = latency_ms(m, inputs(rule, dev), dev, warmup=10, reps=50)
            model = m.to("cpu")
        rows.append(row)
        print(name, row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "note": (
                    "random weights; batch 1; 256x256 RGB and event crops, "
                    "16x16 clipping grid; J=18"
                ),
                "torch": torch.__version__,
                "machine": platform.platform(),
                "processor": platform.processor(),
                "cpu_threads": torch.get_num_threads(),
                "rows": rows,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
