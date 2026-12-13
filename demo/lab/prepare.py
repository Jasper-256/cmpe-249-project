"""Rebuild compact geometry and pooled metrics. Run in demo/lab (see README)."""

import base64
import gzip
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import fast_simplification
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

REV = "0a8a148c4f8be233dd872764dad5dbcbe61b545d"


def report(path):
    return json.loads(subprocess.check_output(["git", "show", f"{REV}:outputs/{path}"]))


def results():
    rows = []
    for row in report("report/progress_data.json")["real_v2"]["rows"]:
        totals = np.zeros(5)
        training = set()
        targets = {}
        for craft in ("cassini", "satty", "soho"):
            run = row["method"] + "-" + craft
            sim = report(f"runs/sim2real-hrnet/{run}/report.json")["outcome"]["evaluations"][
                "validation_tss_sim2real"
            ]
            run_report = report(f"real-v2/{run}/real_report.json")
            # Glare augmentation applies to RGB, leaving the event stream unchanged.
            training.add(
                None
                if run_report["spec"]["modality"] == "event"
                else {"natural": False, "tss": True}[run_report["training_protocol"]]
            )
            lab = run_report["results"]["primary"]["pose"]
            m, n = sim["frame_count"], lab["frame_count"]
            scores = lab["all_frames"]
            targets[craft] = dict(
                sim=sim["pose"]["all_frames"]["are_degrees_mean"],
                real=scores["are_degrees_mean"],
                validation=m,
                frames=n,
                sequences=len(
                    run_report["results"]["primary"]["analysis"]["sequence_mean_are_deg"]
                ),
            )
            totals += [
                m,
                n,
                m * sim["pose"]["all_frames"]["are_degrees_mean"],
                n * scores["are_degrees_mean"],
                100 * n * scores["success_joint_10_deg_10_mm"],
            ]
        m, n, s, r, j = totals
        assert (m, n) == (1920, 7894)
        vals = [s / m, r / n, j / n]
        assert np.allclose(vals, [row["synthetic_glare_are_deg"], row["are_deg"], row["joint_pct"]])
        assert len(training) == 1
        rows.append(
            dict(
                name=row["label"],
                glare=training.pop(),
                sim=vals[0],
                real=vals[1],
                success=vals[2],
                targets=targets,
            )
        )
    assert len(rows) == 11
    Path("src/results.json").write_text(json.dumps(rows, indent=2) + "\n")


def stl(z, name):
    return (
        np.frombuffer(z.read("models/" + name + ".stl"), np.dtype("3f,(3,3)f,u2"), offset=84)["f1"]
        .reshape(-1, 3)
        .astype(float)
    )


def mesh(tri):
    points, idx = np.unique(tri.round(4), axis=0, return_inverse=True)
    return points, idx.reshape(-1, 3).astype(np.int32)


def pack(points, faces, limit):
    if len(faces) > limit:
        points, faces = fast_simplification.simplify(
            points.astype("d"), faces.astype("i"), target_count=limit
        )
    # Right-handed, centred model space. The widest span is two units.
    points = (points - (points.max(0) + points.min(0)) / 2) * (2 / np.ptp(points, axis=0).max())
    assert len(points) < 65536
    buf = (
        len(points).to_bytes(4, "little")
        + (points * 32767).round().astype("<i2").tobytes()
        + faces.astype("<u2").tobytes()
    )
    return base64.b64encode(gzip.compress(buf, mtime=0)).decode()


def models(z):
    soho = np.vstack(
        [
            stl(z, "soho/soho-scaled-" + n)
            for n in ["base", "mid", "top-with-tripod-slot", "wing-left", "wing-right"]
        ]
    )
    satty = stl(z, "satty/satty") * 1000
    # Cassini print parts come unassembled. Reconstruct the surface of the aligned FRESH cloud.
    cloud = np.array(json.loads(z.read("models/cassini/dense.json"))["dense_points"])
    coords = np.rint((cloud - cloud.min(0)) / 1.6).astype(int) + 5
    grid = np.zeros(coords.max(0) + 6, dtype="f")
    grid[tuple(coords.T)] = 1
    points, faces, *_ = marching_cubes(
        gaussian_filter(grid, 0.97), 0.185, gradient_direction="ascent"
    )
    points = points[:, [2, 0, 1]] * [-1, 1, -1]
    data = dict(
        SOHO=pack(*mesh(soho), 34500),
        Cassini=pack(points, faces, 30000),
        Satty=pack(*mesh(satty), 38000),
    )
    Path("src/geometry.json").write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    assert hashlib.md5(path.read_bytes()).hexdigest() == "12072f9b7bf11cc0ae3d959cc5564aae"
    with zipfile.ZipFile(path) as z:
        models(z)
    results()
