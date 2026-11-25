"""Apply the pre-registered events-v1 claim rule to the real-v3 analysis.

Reads outputs/real-v3/analysis_<condition>.json (from analyze_real.py) and the
per-object real reports, and writes outputs/real-v3/summary_<condition>.json:
per arm and seed, the paired sequence-mean ARE/ATE difference against the
same-seed reference with its Holm-adjusted p-value, pooled real metrics for
every run, and the verdict under the rule in docs/real-v3-preregistration.md:

An arm improves real event-only rotation accuracy if its ARE difference is
negative for all three seeds and Holm-significant (p < 0.05) for at least two.
It is worse if the same holds with the sign reversed. Otherwise: inconclusive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ARMS = ("support", "noise", "drop")
SEEDS = (249, 250, 251)
OBJECTS = ("cassini", "satty", "soho")
REFERENCE = {249: "s2r-u-event-activity", 250: "ev-a0-activity-s250", 251: "ev-a0-activity-s251"}


def pooled(real_dir: Path, method: str, condition: str) -> dict[str, float]:
    frames = are = rot10 = 0.0
    for name in OBJECTS:
        report = json.loads((real_dir / f"{method}-{name}" / "real_report.json").read_text())
        overall = report["results"][condition]["analysis"]["overall_frames"]
        n = overall["frames"]
        frames += n
        are += overall["are_degrees_mean"] * n
        rot10 += overall["success_rotation_below_10_deg"] * n
    return {"frames": frames, "are_deg_frame_mean": are / frames, "rot10_pct": 100 * rot10 / frames}


def verdict(rows: list[dict[str, Any]]) -> str:
    diffs = [row["delta_are_deg"] for row in rows]
    significant = [row["p_holm_are"] < 0.05 for row in rows]
    if all(d < 0 for d in diffs) and sum(significant) >= 2:
        return "improves"
    if all(d > 0 for d in diffs) and sum(significant) >= 2:
        return "worse"
    return "inconclusive"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-dir", type=Path, default=Path("outputs/real-v3"))
    parser.add_argument("--condition", default="primary")
    args = parser.parse_args()
    analysis = json.loads((args.real_dir / f"analysis_{args.condition}.json").read_text())
    lookup = {(c["candidate"], c["baseline"]): c for c in analysis["comparisons"]}
    result: dict[str, Any] = {
        "condition": args.condition,
        "rule": __doc__.split("\n\n")[2].strip(),
        "analysis_provenance": analysis["provenance"],
        "arms": {},
        "runs": {},
    }
    for seed in SEEDS:
        result["runs"][REFERENCE[seed]] = pooled(args.real_dir, REFERENCE[seed], args.condition)
    for arm in ARMS:
        rows = []
        for seed in SEEDS:
            method = f"ev-{arm}-s{seed}"
            comparison = lookup[(method, REFERENCE[seed])]["overall"]
            rows.append(
                {
                    "seed": seed,
                    "delta_are_deg": comparison["are_deg"]["mean_difference"],
                    "ci95_are_deg": comparison["are_deg"]["ci95"],
                    "p_holm_are": comparison["are_deg"]["p_holm_tss_family"],
                    "delta_ate_m": comparison["ate_m"]["mean_difference"],
                    "ci95_ate_m": comparison["ate_m"]["ci95"],
                    "p_holm_ate": comparison["ate_m"]["p_holm_tss_family"],
                }
            )
            result["runs"][method] = pooled(args.real_dir, method, args.condition)
        result["arms"][arm] = {"seeds": rows, "verdict_are": verdict(rows)}
    out = args.real_dir / f"summary_{args.condition}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for arm, entry in result["arms"].items():
        deltas = ", ".join(f"{row['delta_are_deg']:+.1f}" for row in entry["seeds"])
        print(f"{arm}: dARE by seed [{deltas}] -> {entry['verdict_are']}")
    print(f"summary: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
