"""Generate every number, table, and plot in the final paper from committed outputs.

Reads only files under ``outputs/`` (and ``paper/data/inference_profile.json``),
writes LaTeX tables and macros to ``paper/generated/`` and vector figures to
``paper/figures/``. Nothing is trained or evaluated here.

Usage (from the repository root):
    python paper/scripts/make_paper_assets.py
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Match the paper's Times body text (shared with make_selftrain_assets.py).
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    }
)

ROOT = Path(".")
OUT = ROOT / "paper" / "generated"
FIG = ROOT / "paper" / "figures"
REAL_V2 = ROOT / "outputs" / "real-v2"
REAL_V1 = ROOT / "outputs" / "real"
OBJECTS = ("cassini", "satty", "soho")
CHANCE_ARE_DEG = 126.5  # mean angle of a uniformly random rotation (used in earlier reports)

# Round-2 (sim2real-v1) models in table order.
R2 = [
    ("RGB only", "s2r-u-rgb-tss", "base"),
    ("Event only", "s2r-u-event-activity", "base"),
    ("Mean", "s2r-f-mean-tss-activity", "fusion"),
    ("Content gate", "s2r-f-content_gate-tss-activity", "fusion"),
    ("Content + clipping gate", "s2r-f-content_clip_gate-tss-activity", "clip"),
    ("Clipping gate (proposed)", "s2r-f-clip_gate-tss-activity", "clip"),
    ("Constant control", "s2r-f-clip_gate_constant-tss-activity", "fusion"),
    ("Coarse attention", "s2r-f-attention-tss-activity", "fusion"),
    ("Attention + clipping bias", "s2r-f-attention_clip-tss-activity", "clip"),
    ("RGB only, clean-trained", "s2r-u-rgb-natural", "clean"),
    ("Mean, clean-trained", "s2r-f-mean-natural-activity", "clean"),
]
SHORT = {m: lab for lab, m, _ in R2}
SHORT.update(
    {
        "s2r-f-clip_gate-tss-activity": "Clipping gate",
        "s2r-u-rgb-natural": "RGB only, clean",
        "s2r-f-mean-natural-activity": "Mean, clean",
    }
)

macros: dict[str, str] = {}


def macro(name: str, value: str) -> None:
    assert name.isalpha(), name
    macros[name] = value
    if value.startswith("+") or value.startswith("$-$"):  # unsigned twin for prose
        macros[name + "Abs"] = value.lstrip("+").replace("$-$", "")


def f1(x: float) -> str:
    return f"{x:.1f}"


def sgn(x: float, nd: int = 1) -> str:
    if abs(x) < 0.5 * 10 ** (-nd):
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}".replace("-", "$-$")


def num(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace("-", "$-$")


def load(p: Path | str) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- round-2 real
def real_rows(base: Path, methods: list[str]) -> dict[str, dict]:
    """Exact frame-weighted pooling over the three per-object models."""
    rows = {}
    for m in methods:
        acc = {
            "n": 0,
            "are": 0.0,
            "ate": 0.0,
            "r10": 0.0,
            "t10": 0.0,
            "j": 0.0,
            "rs_are": 0.0,
            "rs_ate": 0.0,
            "rs_r10": 0.0,
            "rs_t10": 0.0,
            "rs_valid": 0.0,
            "gate_c": 0.0,
            "gate_u": 0.0,
            "gate_n": 0,
        }
        per = {}
        for obj in OBJECTS:
            p = base / f"{m}-{obj}" / "real_report.json"
            if not p.is_file():
                raise FileNotFoundError(p)
            rep = load(p)["results"]
            pose = rep["primary"]["pose"]
            a, n = pose["all_frames"], pose["frame_count"]
            acc["n"] += n
            acc["are"] += n * a["are_degrees_mean"]
            acc["ate"] += n * a["absolute_translation_error_m_mean"]
            acc["r10"] += n * a["success_rotation_below_10_deg"]
            acc["t10"] += n * a["success_translation_below_10_mm"]
            acc["j"] += n * a["success_joint_10_deg_10_mm"]
            per[obj] = {
                "are": a["are_degrees_mean"],
                "median": a["are_degrees_median"],
                "joint": a["success_joint_10_deg_10_mm"],
                "n": n,
            }
            if "primary_ransac" in rep:
                o = rep["primary_ransac"]["analysis"]["overall_frames"]
                acc["rs_are"] += n * o["are_degrees_mean"]
                acc["rs_ate"] += n * o["ate_m_mean"]
                acc["rs_r10"] += n * o["success_rotation_below_10_deg"]
                acc["rs_t10"] += n * o["success_translation_below_10_mm"]
                acc["rs_valid"] += n * o["pnp_valid_fraction"]
            g = rep["primary"].get("gate_mean_clipped_patches")
            if g is not None:
                acc["gate_c"] += n * g
                acc["gate_u"] += n * rep["primary"]["gate_mean_unclipped_patches"]
                acc["gate_n"] += n
        n = acc["n"]
        row = {
            k: acc[k] / n
            for k in (
                "are",
                "ate",
                "r10",
                "t10",
                "j",
                "rs_are",
                "rs_ate",
                "rs_r10",
                "rs_t10",
                "rs_valid",
            )
        }
        row["frames"] = n
        row["per"] = per
        if acc["gate_n"]:
            row["gate_clipped"] = acc["gate_c"] / acc["gate_n"]
            row["gate_unclipped"] = acc["gate_u"] / acc["gate_n"]
        rows[m] = row
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    progress = load(ROOT / "outputs/report/progress_data.json")
    syn = {r["method"]: r for r in progress["current_study"]["rows"]}
    methods = [m for _, m, _ in R2]
    real = real_rows(REAL_V2, methods)
    frames = real[methods[0]]["frames"]
    macro("RealFrames", f"{frames:,}")

    # ---------------- Table: round-2 synthetic + real (main results)
    lines = []
    best_real = min(real[m]["are"] for m in methods)
    for lab, m, _kind in R2:
        s, r = syn[m], real[m]
        cells = [
            lab,
            f1(s["clean"]["are_deg"]),
            f1(s["glare"]["are_deg"]),
            f1(r["are"]) if r["are"] > best_real else r"\textbf{" + f1(r["are"]) + "}",
            f"{1000 * r['ate']:.0f}",
            f"{100 * r['r10']:.1f}",
            f"{100 * r['j']:.1f}",
            f1(r["per"]["cassini"]["are"]),
            f1(r["per"]["satty"]["are"]),
            f1(r["per"]["soho"]["are"]),
        ]
        row = " & ".join(cells) + r" \\"
        if m == "s2r-f-clip_gate-tss-activity":
            row = r"\rowcolor{hl}" + row
        if m == "s2r-u-rgb-natural":
            lines.append(r"\midrule")
        lines.append(row)
    (OUT / "tab_main.tex").write_text("\n".join(lines) + "\n")

    # macros for main results
    def key(m: str) -> str:
        return {
            "s2r-u-rgb-tss": "Rgb",
            "s2r-u-event-activity": "Event",
            "s2r-f-mean-tss-activity": "Mean",
            "s2r-f-content_gate-tss-activity": "Content",
            "s2r-f-content_clip_gate-tss-activity": "ContentClip",
            "s2r-f-clip_gate-tss-activity": "Clip",
            "s2r-f-clip_gate_constant-tss-activity": "Const",
            "s2r-f-attention-tss-activity": "Attn",
            "s2r-f-attention_clip-tss-activity": "AttnClip",
            "s2r-u-rgb-natural": "RgbClean",
            "s2r-f-mean-natural-activity": "MeanClean",
        }[m]

    for m in methods:
        k = key(m)
        r, s = real[m], syn[m]
        macro(f"Real{k}Are", f1(r["are"]))
        macro(f"Real{k}Ate", f"{1000 * r['ate']:.0f}")
        macro(f"Real{k}RotTen", f"{100 * r['r10']:.0f}")
        macro(f"Real{k}Joint", f"{100 * r['j']:.1f}")
        macro(f"Real{k}Cassini", f1(r["per"]["cassini"]["are"]))
        macro(f"Real{k}Satty", f1(r["per"]["satty"]["are"]))
        macro(f"Real{k}Soho", f1(r["per"]["soho"]["are"]))
        macro(f"Syn{k}Glare", f1(s["glare"]["are_deg"]))
        macro(f"Syn{k}Clean", f1(s["clean"]["are_deg"]))
        macro(f"RansacReal{k}Are", f1(r["rs_are"]))
        macro(f"RansacReal{k}TransTen", f"{100 * r['rs_t10']:.0f}")
    fusion_tss = [m for _, m, kind in R2 if kind in ("fusion", "clip")]
    lo = min(real[m]["are"] for m in fusion_tss)
    hi = max(real[m]["are"] for m in fusion_tss)
    macro("RealFusionMin", f1(lo))
    macro("RealFusionMax", f1(hi))
    soho_all = [real[m]["per"]["soho"]["are"] for m in methods if m != "s2r-u-event-activity"]
    macro("RealSohoMin", f"{min(soho_all):.0f}")
    macro("RealSohoMax", f"{max(soho_all):.0f}")
    macro("RealRgbCassiniMedian", f1(real["s2r-u-rgb-tss"]["per"]["cassini"]["median"]))
    macro("RealRgbSattyJoint", f"{100 * real['s2r-u-rgb-tss']['per']['satty']['joint']:.0f}")
    macro("RealRgbCassiniJoint", f"{100 * real['s2r-u-rgb-tss']['per']['cassini']['joint']:.0f}")
    macro("RealRgbSohoJoint", f"{100 * real['s2r-u-rgb-tss']['per']['soho']['joint']:.1f}")
    macro("RealRgbTransTen", f"{100 * real['s2r-u-rgb-tss']['t10']:.0f}")

    # Gate values (real vs synthetic TSS validation) for the clipping gate.
    g = real["s2r-f-clip_gate-tss-activity"]
    macro("GateRealClipped", f"{g['gate_clipped']:.2f}")
    macro("GateRealUnclipped", f"{g['gate_unclipped']:.2f}")
    syn_gates = []
    for obj in OBJECTS:
        rep = load(
            ROOT / f"outputs/runs/sim2real-hrnet/s2r-f-clip_gate-tss-activity-{obj}/report.json"
        )
        ev = rep["outcome"]["evaluations"]["validation_tss"]
        syn_gates.append((ev["frame_count"], ev["gate_mean_clipped_patches"]))
    n = sum(a for a, _ in syn_gates)
    macro("GateSynClipped", f"{sum(a * b for a, b in syn_gates) / n:.2f}")

    # ---------------- Pre-registered comparisons
    ana = load(REAL_V2 / "analysis_primary.json")
    ana_rs = load(REAL_V2 / "analysis_primary_ransac.json")
    rs_index = {(c["candidate"], c["baseline"]): c for c in ana_rs["comparisons"]}
    lines = []
    for c in ana["comparisons"]:
        cand, base = c["candidate"], c["baseline"]
        o = c["overall"]["are_deg"]
        ot = c["overall"]["ate_m"]
        h = c["harsh"]["are_deg"]
        fam = c["family"]
        if fam == "primary":
            p = f"{o['p_two_sided']:.2f}\\textsuperscript{{P}}"
        elif fam == "exploratory":
            p = "expl."
        else:
            ph = o["p_holm_tss_family"]
            p = "$<$0.001" if ph < 0.001 else f"{ph:.3f}"
        rs = rs_index[(cand, base)]["overall"]["are_deg"]["mean_difference"]
        lab = f"{SHORT[cand]} vs.\\ {SHORT[base]}"
        lines.append(
            f"{lab} & {sgn(o['mean_difference'])} "
            f"[{num(o['ci95'][0])}, {num(o['ci95'][1])}] & {p} & "
            f"{sgn(1000 * ot['mean_difference'], 0)} & {sgn(h['mean_difference'])} & {sgn(rs)} \\\\"
        )
        if fam == "primary":
            lines.append(r"\midrule")
    (OUT / "tab_comparisons.tex").write_text("\n".join(lines) + "\n")

    def comp(cand: str, base: str, a: dict = ana) -> dict:
        for c in a["comparisons"]:
            if c["candidate"] == cand and c["baseline"] == base:
                return c
        raise KeyError((cand, base))

    pc = comp("s2r-f-content_clip_gate-tss-activity", "s2r-f-content_gate-tss-activity")["overall"]
    macro("PrimDiff", sgn(pc["are_deg"]["mean_difference"]))
    macro("PrimLo", num(pc["are_deg"]["ci95"][0]))
    macro("PrimHi", num(pc["are_deg"]["ci95"][1]))
    macro("PrimP", f"{pc['are_deg']['p_two_sided']:.2f}")
    macro("PrimAteDiff", sgn(1000 * pc["ate_m"]["mean_difference"]))
    named = {
        "ClipConst": ("s2r-f-clip_gate-tss-activity", "s2r-f-clip_gate_constant-tss-activity"),
        "ClipMean": ("s2r-f-clip_gate-tss-activity", "s2r-f-mean-tss-activity"),
        "ClipContent": ("s2r-f-clip_gate-tss-activity", "s2r-f-content_gate-tss-activity"),
        "AttnMean": ("s2r-f-attention-tss-activity", "s2r-f-mean-tss-activity"),
        "AttnClipAttn": ("s2r-f-attention_clip-tss-activity", "s2r-f-attention-tss-activity"),
        "MeanRgb": ("s2r-f-mean-tss-activity", "s2r-u-rgb-tss"),
        "MeanEvent": ("s2r-f-mean-tss-activity", "s2r-u-event-activity"),
        "RgbGlare": ("s2r-u-rgb-tss", "s2r-u-rgb-natural"),
        "MeanGlare": ("s2r-f-mean-tss-activity", "s2r-f-mean-natural-activity"),
    }
    for k, (cand, base) in named.items():
        c = comp(cand, base)
        o = c["overall"]["are_deg"]
        macro(f"C{k}", sgn(o["mean_difference"]))
        macro(f"C{k}Lo", num(o["ci95"][0]))
        macro(f"C{k}Hi", num(o["ci95"][1]))
        if "p_holm_tss_family" in o:
            ph = o["p_holm_tss_family"]
            macro(f"C{k}P", "<0.001" if ph < 0.001 else f"{ph:.3f}")
        macro(f"C{k}Harsh", sgn(c["harsh"]["are_deg"]["mean_difference"]))
        macro(f"C{k}Rs", sgn(comp(cand, base, ana_rs)["overall"]["are_deg"]["mean_difference"]))

    # ---------------- Interventions (real, sequence-mean ARE / ATE deltas)
    iv = ana["interventions"]
    lines = []
    for m, lab in [
        ("s2r-f-clip_gate-tss-activity", "Clipping gate (proposed)"),
        ("s2r-f-content_clip_gate-tss-activity", "Content + clipping gate"),
        ("s2r-f-attention_clip-tss-activity", "Attention + clipping bias"),
        ("s2r-f-clip_gate_constant-tss-activity", "Constant control"),
        ("s2r-f-content_gate-tss-activity", "Content gate"),
    ]:
        d = iv[m]
        cells = [lab]
        for k in ("clip_shuffle", "clip_zero", "gate_bypass_0.5"):
            cells.append(f"{sgn(d[k]['delta_are_deg'])} / {sgn(1000 * d[k]['delta_ate_m'], 0)}")
        lines.append(" & ".join(cells) + r" \\")
    (OUT / "tab_interventions.tex").write_text("\n".join(lines) + "\n")
    d = iv["s2r-f-clip_gate-tss-activity"]
    macro("IvClipZero", sgn(d["clip_zero"]["delta_are_deg"]))
    macro("IvClipShuffle", sgn(d["clip_shuffle"]["delta_are_deg"]))
    macro("IvClipBypass", sgn(d["gate_bypass_0.5"]["delta_are_deg"]))
    macro("IvClipZeroAte", sgn(1000 * d["clip_zero"]["delta_ate_m"], 0))
    macro(
        "IvContentClipZero",
        sgn(iv["s2r-f-content_clip_gate-tss-activity"]["clip_zero"]["delta_are_deg"]),
    )
    macro(
        "IvContentBypass",
        sgn(iv["s2r-f-content_gate-tss-activity"]["gate_bypass_0.5"]["delta_are_deg"]),
    )
    # sequence-mean real ARE (the unit of the comparisons) for the clipping gate
    macro("SeqClipAre", f1(ana["gaps"]["s2r-f-clip_gate-tss-activity"]["real_are_mean_deg"]))
    macro("SeqMeanAre", f1(ana["gaps"]["s2r-f-mean-tss-activity"]["real_are_mean_deg"]))

    # ---------------- RANSAC solver ablation table (pooled frames)
    lines = []
    for lab, m, kind in R2:
        if kind == "clean":
            continue
        r = real[m]
        lines.append(
            f"{lab} & {f1(r['are'])} & {f1(r['rs_are'])} & "
            f"{1000 * r['ate']:.0f} & {1000 * r['rs_ate']:.0f} & "
            f"{100 * r['t10']:.1f} & {100 * r['rs_t10']:.1f} & {100 * r['rs_valid']:.1f} \\\\"
        )
    (OUT / "tab_ransac.tex").write_text("\n".join(lines) + "\n")

    # ---------------- Round 1: synthetic seeds and real collapse
    for r in progress["seeds"]:
        k = {"u-rgb-tss": "Rgb", "f-mean-tss-activity": "Mean"}.get(r["method"])
        if k:
            macro(f"ROne{k}SeedAre", f1(r["are_mean"]))
            macro(f"ROne{k}SeedSd", f1(r["are_sd"]))
    r1 = {}
    for p in glob.glob(str(REAL_V1 / "*" / "real_report.json")):
        name = Path(p).parent.name
        obj = name.rsplit("-", 1)[1]
        method = name.rsplit("-", 1)[0]
        prim = load(p)["results"]["primary"]
        if "pose" in prim:
            a, n = prim["pose"]["all_frames"], prim["pose"]["frame_count"]
            are, t10 = a["are_degrees_mean"], a["success_translation_below_10_mm"]
        else:  # learning-free geometric baseline stores frame metrics under analysis
            o = prim["analysis"]["overall_frames"]
            n, are, t10 = o["frames"], o["are_degrees_mean"], o["success_translation_below_10_mm"]
        e = r1.setdefault(method, [0, 0.0, 0.0])
        e[0] += n
        e[1] += n * are
        e[2] += n * t10
    full = {
        m: v for m, v in r1.items() if v[0] == frames and not m.startswith("g-")
    }  # learned models
    r1_are = [v[1] / v[0] for v in full.values()]
    r1_t10 = [v[2] / v[0] for v in full.values()]
    macro("ROneReports", str(len(glob.glob(str(REAL_V1 / "*" / "real_report.json")))))
    macro("ROneMethods", str(len(full)))
    macro("ROneAreMin", f"{min(r1_are):.0f}")
    macro("ROneAreMax", f"{max(r1_are):.0f}")
    macro("ROneTransTenMax", f"{100 * max(r1_t10):.1f}")
    macro("ROneRgbAre", f1(r1["u-rgb-tss"][1] / r1["u-rgb-tss"][0]))
    macro("ROneGeoAre", f1(r1["g-ransac-tss"][1] / r1["g-ransac-tss"][0]))
    macro("ROneGeoTransTen", f"{100 * r1['g-ransac-tss'][2] / r1['g-ransac-tss'][0]:.1f}")
    sc = load(ROOT / "outputs/geometric/solver_control.json")
    macro(
        "SolverGeoTss",
        f"{sc['g-ransac-tss (RGB+event keypoints) [tss val]']['ransac']['are_mean']:.2f}",
    )
    macro("SolverMeanTss", f"{sc['f-mean-tss-activity [tss val]']['ransac']['are_mean']:.2f}")
    macro("SolverMeanTssEpnp", f"{sc['f-mean-tss-activity [tss val]']['epnp']['are_mean']:.2f}")
    macro("SolverRgbTss", f"{sc['u-rgb-tss [tss val]']['ransac']['are_mean']:.2f}")
    r1p = progress["analyses"]["primary"]["primary"]["are_deg"]
    macro("ROnePrimDiff", sgn(r1p["mean_difference"]))
    macro("ROnePrimLo", num(r1p["ci95"][0]))
    macro("ROnePrimHi", num(r1p["ci95"][1]))
    gap = load(ROOT / "outputs/sim2real/baseline_gap.json")["runs"]
    plain = [v["natural_plain"]["are_deg"] for v in gap.values()]
    roll = [v["natural_roll"]["are_deg"] for v in gap.values()]
    macro("RollPlainMin", f"{min(plain):.1f}")
    macro("RollPlainMax", f"{max(plain):.1f}")
    macro("RollMin", f"{min(roll):.0f}")
    macro("RollMax", f"{max(roll):.0f}")
    macro("RollModels", str(len(gap)))

    # ---------------- Training compute
    l1 = load(ROOT / "outputs/runs/main-hrnet/main_v1-ledger.json")
    lf = load(ROOT / "outputs/runs/finetune-hrnet/finetune_v1-ledger.json")
    l2 = load(ROOT / "outputs/runs/sim2real-hrnet/sim2real_v1-ledger.json")
    h1 = (sum(v["seconds"] for v in l1.values()) + sum(v["seconds"] for v in lf.values())) / 3600
    h2 = sum(v["seconds"] for v in l2.values()) / 3600
    macro("ROneRuns", str(len(l1) + len(lf)))
    macro("RTwoRuns", str(len(l2)))
    macro("TotalRuns", str(len(l1) + len(lf) + len(l2)))
    macro("ROneHours", f"{h1:.0f}")
    macro("RTwoHours", f"{h2:.0f}")
    macro("TotalHours", f"{h1 + h2:.0f}")
    per_run = {}
    for k, v in l2.items():
        per_run.setdefault(k.rsplit("-", 1)[0], []).append(v["seconds"] / 60)

    # ---------------- System metrics
    prof = load(ROOT / "paper/data/inference_profile.json")
    names = {
        "rgb_only": ("RGB only", "s2r-u-rgb-tss"),
        "mean": ("Mean", "s2r-f-mean-tss-activity"),
        "content_gate": ("Content gate", "s2r-f-content_gate-tss-activity"),
        "content_clip_gate": ("Content + clipping gate", "s2r-f-content_clip_gate-tss-activity"),
        "clip_gate": ("Clipping gate (proposed)", "s2r-f-clip_gate-tss-activity"),
        "clip_gate_constant": ("Constant control", "s2r-f-clip_gate_constant-tss-activity"),
        "attention": ("Coarse attention", "s2r-f-attention-tss-activity"),
        "attention_clip": ("Attention + clipping bias", "s2r-f-attention_clip-tss-activity"),
    }
    lines = []
    for row in prof["rows"]:
        lab, m = names[row["model"]]
        train_min = np.mean(per_run[m])
        fp = row["fusion_params"]
        fps = f"{fp:,}" if fp < 1e6 else f"{fp / 1e6:.2f}\\,M"
        cells = [
            lab,
            f"{row['params'] / 1e6:.2f}",
            fps if row["model"] != "rgb_only" else "--",
            f"{row['gflops']:.1f}",
            f"{row['cpu']['median_ms']:.0f}",
            f"{row['mps']['median_ms']:.0f}",
            f"{train_min:.0f}",
            f1(real[m]["are"]),
        ]
        line = " & ".join(cells) + r" \\"
        if row["model"] == "clip_gate":
            line = r"\rowcolor{hl}" + line
        lines.append(line)
    (OUT / "tab_system.tex").write_text("\n".join(lines) + "\n")
    pr = {r["model"]: r for r in prof["rows"]}
    macro("LatRgb", f"{pr['rgb_only']['cpu']['median_ms']:.0f}")
    macro("LatMean", f"{pr['mean']['cpu']['median_ms']:.0f}")
    macro("LatClip", f"{pr['clip_gate']['cpu']['median_ms']:.0f}")
    macro("FlopsRgb", f"{pr['rgb_only']['gflops']:.1f}")
    macro("FlopsMean", f"{pr['mean']['gflops']:.1f}")
    macro("ParamsClipFusion", f"{pr['clip_gate']['fusion_params']:,}")

    # ---------------- Clipping prevalence on real crops
    cp = load(ROOT / "outputs/real/clipping_prevalence.json")
    macro("ClipPrevalence", f"{100 * cp['pooled']['crops_with_active_patch']:.0f}")
    fr = [cp[o]["median_active_patch_fraction_when_active"] for o in OBJECTS]
    macro("ClipPatchMin", f"{100 * min(fr):.0f}")
    macro("ClipPatchMax", f"{100 * max(fr):.0f}")

    # ---------------- Event-domain gap (label-free)
    ev = load(ROOT / "outputs/diagnostics/event_stats/summary.json")
    cr = ev["crop_representation"]
    groups = [("synthetic", "Synthetic"), ("sim2real", "Synth.+aug."), ("real", "Real")]
    stats = [
        ("object_contrast", "Object contrast (box / background activity)", "{:.1f}"),
        ("background_density", r"Background active share (\%)", "pct2"),
        ("isolated_fraction", r"Isolated active pixels (\%)", "pct"),
        ("object_share", r"Active pixels on the object (\%)", "pct"),
    ]
    lines = []
    for k, lab, fmt in stats:
        cells = [lab]
        for gname, _ in groups:
            v = cr[gname]["pooled"][k]["median"]
            if fmt == "pct":
                cells.append(f"{100 * v:.0f}")
            elif fmt == "pct2":
                cells.append(f"{100 * v:.2f}")
            else:
                cells.append(fmt.format(v))
        lines.append(" & ".join(cells) + r" \\")
    w = [cr[gname]["pooled"]["weak_object_frame_share"] for gname, _ in groups]
    lines.append(
        r"Frames with weak object signal$^\dagger$ (\%) & "
        + " & ".join(f"{100 * x:.0f}" for x in w)
        + r" \\"
    )
    nf = ev["native_frames"]
    ssd, rsd = nf["synthetic_signed_deviation_share"], nf["real_signed_deviation_share"]
    lines.append(r"\midrule")
    lines.append(
        r"Native frames: distinct grey levels & "
        f"{ssd['distinct_values_present']} & -- & {rsd['distinct_values_present']} \\\\"
    )
    lines.append(
        r"Native frames: negative-polarity pixels (\%) & "
        f"{100 * ssd['negative_le_minus_32']:.1f} & -- & "
        f"{100 * rsd['negative_le_minus_32']:.1f} \\\\"
    )
    lines.append(
        r"Native frames: sub-threshold residue (\%) & "
        f"{100 * ssd['abs_1_to_31']:.1f} & -- & {100 * rsd['abs_1_to_31']:.1f} \\\\"
    )
    (OUT / "tab_events.tex").write_text("\n".join(lines) + "\n")
    macro("EvContrastSyn", f"{cr['synthetic']['pooled']['object_contrast']['median']:.0f}")
    macro("EvContrastAug", f"{cr['sim2real']['pooled']['object_contrast']['median']:.1f}")
    macro("EvContrastReal", f"{cr['real']['pooled']['object_contrast']['median']:.1f}")
    macro("EvWeakReal", f"{100 * w[2]:.0f}")
    macro("EvWeakAug", f"{100 * w[1]:.0f}")
    macro("EvNegReal", f"{100 * rsd['negative_le_minus_32']:.1f}")
    macro("EvPosReal", f"{100 * rsd['positive_ge_32']:.1f}")
    macro("EvResidueReal", f"{100 * rsd['abs_1_to_31']:.0f}")
    cov = [ev["coverage"][o]["density"] for o in OBJECTS]
    macro("EvOutsideSynMin", f"{100 * min(c['real_outside_synthetic_p1_p99'] for c in cov):.0f}")
    macro("EvOutsideSynMax", f"{100 * max(c['real_outside_synthetic_p1_p99'] for c in cov):.0f}")
    macro("EvOutsideAugMin", f"{100 * min(c['real_outside_sim2real_p1_p99'] for c in cov):.0f}")
    macro("EvOutsideAugMax", f"{100 * max(c['real_outside_sim2real_p1_p99'] for c in cov):.0f}")
    rates = [v["event_rate_mev_per_s"] for v in ev["raw_streams"].values()]
    macro("EvRateMin", f"{min(rates):.1f}")
    macro("EvRateMax", f"{max(rates):.1f}")
    macro("EvSequences", str(len(ev["raw_streams"])))
    al = load(ROOT / "outputs/diagnostics/event_audit/alignment_summary.json")["sequences"]
    zero_shift = sum(1 for v in al.values() if abs(v["none_dx"]) <= 2 and abs(v["none_dy"]) <= 2)
    macro("EvAlignedSeqs", str(zero_shift))
    macro("EvAlignSeqs", str(len(al)))

    # event-gap figure: quantile boxes per statistic and domain
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.45))
    colors = {"synthetic": "#9aa3ad", "sim2real": "#257de0", "real": "#f47230"}
    panel = [
        ("object_contrast", "object contrast", True, 1.0),
        ("isolated_fraction", "isolated pixels (%)", False, 100.0),
        ("box_density", "active in box (%)", False, 100.0),
    ]
    for ax, (k, title, logx, scale) in zip(axes, panel, strict=True):
        for i, (gname, _glab) in enumerate(groups):
            q = cr[gname]["pooled"][k]
            y = len(groups) - 1 - i
            c = colors[gname]
            ax.plot(
                [q["p05"] * scale, q["p95"] * scale], [y, y], color=c, lw=1.2, solid_capstyle="butt"
            )
            ax.add_patch(
                plt.Rectangle(
                    (q["p25"] * scale, y - 0.28),
                    (q["p75"] - q["p25"]) * scale,
                    0.56,
                    facecolor=c,
                    edgecolor="white",
                    lw=0.8,
                    alpha=0.9,
                )
            )
            ax.plot([q["median"] * scale] * 2, [y - 0.28, y + 0.28], color="black", lw=1.4)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([g for _, g in groups][::-1] if ax is axes[0] else [])
        if logx:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=6.5, pad=3)
        ax.tick_params(labelsize=5.5, length=2, pad=1.5)
        ax.set_ylim(-0.6, len(groups) - 0.4)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.2, w_pad=0.4)
    fig.savefig(FIG / "event_gap.pdf")
    plt.close(fig)

    # ---------------- SOHO forensics
    so = load(ROOT / "outputs/diagnostics/soho/soho_forensics.json")
    rel = so["relative_rotation_by_sequence"]
    img = so["image_evidence"]["by_sequence"]
    sym = so["symmetry"]["real_gt_poses_by_sequence"]
    s4 = ["soho-4-close", "soho-4-far"]
    macro("SohoFlipShareMin", f"{100 * min(rel[s]['frac_error_gt_150'] for s in s4):.0f}")
    macro("SohoFlipShareMax", f"{100 * max(rel[s]['frac_error_gt_150'] for s in s4):.0f}")
    macro("SohoMedErrMin", f"{min(rel[s]['median_rotation_error_deg'] for s in s4):.0f}")
    macro("SohoMedErrMax", f"{max(rel[s]['median_rotation_error_deg'] for s in s4):.0f}")
    macro(
        "SohoAfterFlipMin",
        f"{min(rel[s]['median_error_after_half_turn_deg']['fitted_soho4'] for s in s4):.0f}",
    )
    macro(
        "SohoAfterFlipMax",
        f"{max(rel[s]['median_error_after_half_turn_deg']['fitted_soho4'] for s in s4):.0f}",
    )
    macro(
        "SohoGtBetterMin",
        f"{100 * min(img[s]['iou_rgb_frac_gt_better_than_pred'] for s in s4):.0f}",
    )
    macro(
        "SohoGtBetterMax",
        f"{100 * max(img[s]['iou_rgb_frac_gt_better_than_pred'] for s in s4):.0f}",
    )
    macro("SohoFlipIouMin", f"{min(sym[s]['flip_silhouette_iou_median'] for s in s4):.2f}")
    macro("SohoFlipIouMax", f"{max(sym[s]['flip_silhouette_iou_median'] for s in s4):.2f}")
    other = [s for s in sym if s not in s4]
    macro("SohoFlipIouOtherMin", f"{min(sym[s]['flip_silhouette_iou_median'] for s in other):.2f}")
    macro("SohoFlipIouOtherMax", f"{max(sym[s]['flip_silhouette_iou_median'] for s in other):.2f}")
    cv = so["coverage"]
    macro("SohoCovMax", f"{max(cv[s]['roll_free_nearest_train_deg_median'] for s in s4):.1f}")
    nfr = so["near_flip_rate_mean_over_runs"]["soho"]
    macro("SohoNearFlipRunsMin", f"{100 * min(nfr[s] for s in s4):.0f}")
    macro("SohoNearFlipRunsMax", f"{100 * max(nfr[s] for s in s4):.0f}")
    others = [
        v for o in ("cassini", "satty") for v in so["near_flip_rate_mean_over_runs"][o].values()
    ]
    macro("NearFlipOtherMax", f"{100 * max(others):.0f}")
    rsc = load(ROOT / "outputs/diagnostics/soho/symmetry_rescore.json")["runs"]
    macro("SohoRgbOrig", f1(rsc["s2r-u-rgb-tss-soho"]["original"]["are_mean_deg"]))
    macro("SohoRgbSym", f1(rsc["s2r-u-rgb-tss-soho"]["symmetric"]["are_mean_deg"]))
    syms = [
        v["symmetric"]["are_mean_deg"]
        for k, v in rsc.items()
        if "event" not in k and "natural" not in k
    ]
    macro("SohoSymMin", f"{min(syms):.0f}")
    macro("SohoSymMax", f"{max(syms):.0f}")

    # ---------------- Figure: synthetic-to-real reversal
    order = [m for _, m, k in R2]
    order = sorted(order, key=lambda m: real[m]["are"])
    color = {"base": "#5f6670", "fusion": "#257de0", "clip": "#f47230", "clean": "#b9c0c8"}
    kind = {m: k for _, m, k in R2}
    label = {m: lab for lab, m, _ in R2}
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 3.0), sharey=True, gridspec_kw={"width_ratios": [1, 1.55]}
    )
    ys = np.arange(len(order))[::-1]
    for y, m in zip(ys, order, strict=True):
        c = color[kind[m]]
        v = syn[m]["glare"]["are_deg"]
        ax1.barh(y, v, height=0.62, color=c)
        ax1.text(v + 0.6, y, f"{v:.1f}", va="center", fontsize=6.5)
        r = real[m]
        ax2.barh(y, r["are"], height=0.62, color=c, alpha=0.28)
        ax2.plot([r["are"]] * 2, [y - 0.31, y + 0.31], color=c, lw=1.6)
        for obj, mk in zip(OBJECTS, ("o", "s", "^"), strict=True):
            ax2.plot(r["per"][obj]["are"], y, mk, ms=3.6, mfc=c, mec="white", mew=0.5)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([label[m] for m in order], fontsize=7)
    ax1.set_xlabel("synthetic glare validation, mean ARE (°)", fontsize=7)
    ax2.set_xlabel("real sequences, mean ARE (°); bar = pooled", fontsize=7)
    ax2.axvline(CHANCE_ARE_DEG, color="#999999", lw=0.8, ls=":")
    ax2.text(CHANCE_ARE_DEG - 1, ys[0] + 0.55, "random", fontsize=6, ha="right", color="#777777")
    ax2.set_xlim(0, 132)
    ax1.set_xlim(0, 36)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e8e8e8", lw=0.5)
        ax.set_axisbelow(True)
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=mk,
            ms=4,
            mfc="#5f6670",
            mec="white",
            label=o.upper() if o == "soho" else o.capitalize(),
        )
        for o, mk in zip(OBJECTS, ("o", "s", "^"), strict=True)
    ]
    handles += [
        plt.Rectangle((0, 0), 1, 1, color=color[k], label=t)
        for k, t in [
            ("base", "single sensor"),
            ("fusion", "fusion, no clipping input"),
            ("clip", "fusion with clipping input"),
            ("clean", "trained without glare"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=7,
        fontsize=6.2,
        frameon=False,
        bbox_to_anchor=(0.55, 1.01),
        handlelength=1.0,
        columnspacing=0.9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.6)
    fig.savefig(FIG / "reversal.pdf")
    plt.close(fig)

    # ---------------- write macros
    text = "% Generated by paper/scripts/make_paper_assets.py -- do not edit by hand.\n"
    text += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    (OUT / "numbers.tex").write_text(text)
    print(f"{len(macros)} macros; tables and figures written")


if __name__ == "__main__":
    main()
