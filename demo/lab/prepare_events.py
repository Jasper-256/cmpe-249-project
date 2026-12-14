"""Extract event statistics and the original example figure from the published audit."""

import json
import subprocess
from pathlib import Path

REV = "b2aae6b1617b9e1da497930dbcf1e733bcd098ba"
SRC = Path(__file__).resolve().parent / "src"


def read(name):
    return subprocess.check_output(
        ["git", "show", f"{REV}:outputs/diagnostics/event_stats/{name}"], cwd=SRC
    )


def main():
    groups = json.loads(read("summary.json"))["crop_representation"]
    records = {}
    for target in ("pooled", "cassini", "satty", "soho"):
        records[target] = {}
        for group in ("synthetic", "sim2real", "real"):
            data = groups[group][target]
            records[target][group] = {
                "frames": data["object_contrast"]["n"],
                "contrast": data["object_contrast"]["median"],
                "isolated": data["isolated_fraction"]["median"],
            }
    (SRC / "event-stats.json").write_text(json.dumps(records, indent=2) + "\n")
    (SRC / "event-examples.png").write_bytes(read("fig1_activity_examples.png"))


if __name__ == "__main__":
    main()
