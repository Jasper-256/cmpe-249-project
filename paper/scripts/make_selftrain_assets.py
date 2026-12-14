"""Generate the paper's event-branch numbers, tables, and figures (Secs. III-D to IV-E).

Reads only committed files: ``outputs/real-v3/analysis_primary.json``,
``outputs/real-v4/summary.json``, ``outputs/real-v5/summary.json``,
``outputs/selftrain/records/*.json`` and ``outputs/robustness/real_v4_v5.json``
(medians and the post hoc raw / no-SOHO re-analysis). Writes
``paper/generated/numbers_selftrain.tex``, ``tab_selftrain.tex``, ``tab_robust.tex``
and vector figures in ``paper/figures/``.
The optional qualitative panel (``--memory-panel``) also needs the local FRESH
crop and event-memory caches; it reads no labels.

Usage (from the repository root):
    python paper/scripts/make_selftrain_assets.py [--memory-panel]
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(".")
OUT = ROOT / "paper" / "generated"
FIG = ROOT / "paper" / "figures"
V4 = ROOT / "outputs" / "real-v4" / "summary.json"
V5 = ROOT / "outputs" / "real-v5" / "summary.json"
V3 = ROOT / "outputs" / "real-v3" / "analysis_primary.json"
RECORDS = ROOT / "outputs" / "selftrain" / "records"
ROBUST = ROOT / "outputs" / "robustness" / "real_v4_v5.json"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    }
)

GREY, BLUE, GREEN, DARK = "#9aa3ad", "#257de0", "#1b9e77", "#3b4148"

# Method key -> (macro stem, table label, colour, summary file)
METHODS: dict[str, tuple[str, str, str]] = {
    "rgb": ("Rgb", "RGB only (teacher)", DARK),
    "ev-ref-s249": ("Ref", "Synthetic-trained", GREY),
    "ev-adabn-s249": ("Adabn", "+ AdaBN", GREY),
    "ev-dann-s249": ("Dann", "+ DANN", GREY),
    "ev-st-none-s249": ("Nomask", "Self-training, no mask", BLUE),
    "ev-st-rand-s249": ("Rand", "Self-training, random mask", BLUE),
    "ev-st-sat-s249": ("Sat", "Self-training, saturation mask", BLUE),
    "ev-tst1-s249": ("Mem", "Self-training + event memory", GREEN),
    "ev-st2-s249": ("Rtwo", "Self-training, second round", BLUE),
    "ev-tst2-s249": ("Full", "Self-training + memory + second round", GREEN),
}
FUSION = {
    "clipgate:ev-st-sat-s249": ("GateSat", "Clip-gated keypoints"),
    "union:ev-st-sat-s249": ("UnionSat", "RANSAC union"),
    "clipgate:ev-tst2-s249": ("GateFull", "Clip-gated keypoints"),
    "union:ev-tst2-s249": ("UnionFull", "RANSAC union"),
}
SEEDED = {"ev-ref": "Ref", "ev-st-sat": "Sat", "ev-tst2": "Full"}
SUBSETS = {"overall": "All", "harsh": "Harsh", "low_motion": "Low"}
WORD = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven"}

macros: dict[str, str] = {}


def macro(name: str, value: str) -> None:
    assert name.isalpha(), name
    macros[name] = value
    if value.startswith("+") or value.startswith("$-$"):
        macros[name + "Abs"] = value.lstrip("+").replace("$-$", "")


def f1(x: float) -> str:
    return f"{x:.1f}"


def sgn(x: float, nd: int = 1) -> str:
    if abs(x) < 0.5 * 10 ** (-nd):
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}".replace("-", "$-$")


def num(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace("-", "$-$")


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def cid(c: str) -> str:
    """H1 -> Hone, R250 -> Rtwofifty (macro-safe)."""
    if c.startswith("R"):
        return {"R250": "Rtwofifty", "R251": "Rtwofiftyone"}[c]
    return c[0] + WORD[c[1:]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory-panel", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    v4, v5 = load(V4), load(V5)
    methods: dict[str, dict] = {**v4["methods"], **v5["methods"]}
    for k in ("rgb", "ev-ref-s249", "ev-st-sat-s249"):  # shared references must agree
        a, b = v4["methods"][k]["overall"], v5["methods"][k]["overall"]
        assert abs(a["are_pooled_deg"] - b["are_pooled_deg"]) < 1e-9, k

    robust = load(ROBUST)
    med: dict[str, dict] = {}
    for look in ("real-v4", "real-v5"):
        med.update(robust["looks"][look]["per_method"])

    # ---------------- per-method macros
    for key, stem in [(k, v[0]) for k, v in METHODS.items()] + [
        (k, v[0]) for k, v in FUSION.items()
    ]:
        for sub, sname in SUBSETS.items():
            m = methods[key][sub]
            macro(f"Pt{stem}{sname}", f1(m["are_pooled_deg"]))
            macro(f"Pt{stem}{sname}Raw", f1(m["are_raw_pooled_deg"]))
            macro(f"Pt{stem}{sname}Rten", f"{m['rot10_pct']:.0f}")
            macro(f"Pt{stem}{sname}Ate", f"{1000 * m['ate_pooled_m']:.0f}")
            macro(f"Pt{stem}{sname}Valid", f"{m['pnp_valid_pct']:.0f}")
        macro(f"Med{stem}Ate", f"{med[key]['ate_median_mm']:.0f}")
        macro(f"Med{stem}Are", f1(med[key]["are_median_deg"]))
    union = {
        k: 1000 * v["overall"]["ate_pooled_m"] for k, v in methods.items() if k.startswith("union:")
    }
    rgb_ate = 1000 * methods["rgb"]["overall"]["ate_pooled_m"]
    macro("UnionAteMin", f"{min(union.values()):.0f}")
    macro("UnionAteMax", f"{max(union.values()):.0f}")
    macro("UnionCount", str(len(union)))
    macro("UnionBelowRgb", str(sum(a < rgb_ate for a in union.values())))
    macro("UnionRefAte", f"{union['union:ev-ref-s249']:.0f}")
    macro("RgbAteValid", f"{med['rgb']['ate_mean_valid_mm']:.0f}")

    # ---------------- robustness re-analysis (post hoc): raw error, Cassini + Satty only
    robust_rows = []
    for look in ("real-v4", "real-v5"):
        r = robust["looks"][look]
        tag = "Four" if look == "real-v4" else "Five"
        for cmp_id, c in r["primary"].items():
            if not c["primary"]:
                ident = tag + (cid(cmp_id) if cmp_id[0] == "R" else "S" + WORD[cmp_id[1:]])
                for variant, vname in (("raw", "Raw"), ("no_soho", "Nosoho")):
                    cv = r[variant][cmp_id]
                    macro(f"Rob{vname}{ident}", sgn(cv["diff_deg"]))
                    macro(f"Rob{vname}{ident}P", pval(cv["p_boot"]))
                continue
            row = [cmp_id]
            for variant, vname in (("primary", "Pre"), ("raw", "Raw"), ("no_soho", "Nosoho")):
                cv = r[variant][cmp_id]
                macro(f"Rob{vname}{cid(cmp_id)}", sgn(cv["diff_deg"]))
                macro(f"Rob{vname}{cid(cmp_id)}P", pval(cv["p_holm"]))
                cell = f"{sgn(cv['diff_deg'])} ({pval(cv['p_holm']).replace('<', '$<$')})"
                if cv["p_holm"] < 0.05:
                    cell = rf"\textbf{{{cell}}}"
                row.append(cell)
            robust_rows.append(row)
    seeds: dict[str, list[float]] = {}
    for base, stem in SEEDED.items():
        vals = [methods[f"{base}-s{s}"]["overall"]["are_pooled_deg"] for s in (249, 250, 251)]
        seeds[base] = vals
        macro(f"Pt{stem}SeedMean", f1(float(np.mean(vals))))
        macro(f"Pt{stem}SeedSd", f1(float(np.std(vals, ddof=1))))
        macro(f"Pt{stem}SeedMin", f1(min(vals)))
        macro(f"Pt{stem}SeedMax", f1(max(vals)))
    macro("PtFrames", f"{methods['rgb']['overall']['frames']:,}")
    macro("PtHarshFrames", f"{methods['rgb']['harsh']['frames']:,}")
    macro("PtLowFrames", f"{methods['rgb']['low_motion']['frames']:,}")
    ref, full = methods["ev-ref-s249"]["overall"], methods["ev-tst2-s249"]["overall"]
    macro(
        "PtGainTotal",
        f1(ref["are_pooled_deg"] - methods["ev-tst1-s249"]["overall"]["are_pooled_deg"]),
    )
    macro("PtAteDrop", f"{100 * (1 - full['ate_pooled_m'] / ref['ate_pooled_m']):.0f}")

    # ---------------- comparisons
    comps: dict[str, dict] = {}
    for tag, summ in (("v4", v4), ("v5", v5)):
        for cmp_id, c in summ["comparisons"].items():
            key = cmp_id if not cmp_id.startswith(("R", "S")) else f"{tag}{cmp_id}"
            comps[key] = c
            stem = "Cmp" + ("" if key == cmp_id else ("Four" if tag == "v4" else "Five"))
            name = stem + (cid(cmp_id) if cmp_id[0] in "HMR" else "S" + WORD[cmp_id[1:]])
            macro(name, sgn(c["diff_deg"]))
            macro(name + "Lo", num(c["ci95"][0]))
            macro(name + "Hi", num(c["ci95"][1]))
            p = c.get("p_holm", c.get("p_boot"))
            if p is not None:
                macro(name + "P", pval(p))

    # ---------------- events-v1 (third look): augmentation arms vs same-seed reference
    v3 = load(V3)
    by_arm: dict[str, list[float]] = defaultdict(list)
    for c in v3["comparisons"]:
        by_arm[c["candidate"].rsplit("-s", 1)[0]].append(c["overall"]["are_deg"]["mean_difference"])
    for arm, stem in (("ev-noise", "Noise"), ("ev-support", "Support"), ("ev-drop", "Drop")):
        d = by_arm[arm]
        macro(f"VthreeGain{stem}Min", f1(-max(d)))
        macro(f"VthreeGain{stem}Max", f1(-min(d)))
    best = [g["real_are_mean_deg"] for k, g in v3["gaps"].items() if k.startswith("ev-noise")]
    macro("VthreeRuns", str(3 * sum(1 for k in v3["gaps"] if k.startswith("ev-"))))
    macro("SelftrainRuns", str(len(glob.glob(str(RECORDS / "*.json")))))
    macro("VthreeNoiseMin", f"{min(best):.0f}")
    macro("VthreeNoiseMax", f"{max(best):.0f}")

    # ---------------- pseudo-label coverage, post-hoc accuracy, compute
    cover: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    seconds = 0.0
    for p in sorted(glob.glob(str(RECORDS / "*.json"))):
        r = load(Path(p))
        seconds += r.get("elapsed_seconds", 0.0)
        if "pseudo" in r and r.get("seed") == 249:
            cover[r["arm"]][0] += r["pseudo"]["accepted"]
            cover[r["arm"]][1] += r["pseudo"]["frames"]
    for arm, stem in (
        ("st-none", "Nomask"),
        ("st-rand", "Rand"),
        ("st-sat", "Sat"),
        ("st2", "Rtwo"),
        ("tst2", "Full"),
    ):
        a, n = cover[arm]
        macro(f"Cov{stem}", f"{100 * a / n:.0f}")
    macro("SelftrainHours", f1(seconds / 3600))
    macro("CovGainRtwo", f"{100 * (cover['st2'][0] / cover['st-sat'][0] - 1):.0f}")
    macro("CovGainFull", f"{100 * (cover['tst2'][0] / cover['st-sat'][0] - 1):.0f}")
    acc = v4["pseudo_label_accuracy_post_hoc"]
    pmed = [acc[f"{o}:saturation"]["median_px"] for o in ("cassini", "satty", "soho")]
    macro("PseudoMedMin", f1(min(pmed)))
    macro("PseudoMedMax", f1(max(pmed)))
    for mode, stem in (("none", "Nomask"), ("random", "Rand")):
        m2 = [acc[f"{o}:{mode}"]["median_px"] for o in ("cassini", "satty", "soho")]
        macro(f"PseudoMed{stem}Min", f1(min(m2)))
        macro(f"PseudoMed{stem}Max", f1(max(m2)))
    clipped = [acc[f"{o}:rgb_keypoint_clipped_share"] for o in ("cassini", "satty", "soho")]
    macro("TeacherClippedMin", f"{100 * min(clipped):.0f}")
    macro("TeacherClippedMax", f"{100 * max(clipped):.0f}")

    # ---------------- table
    def cells(key: str) -> list[str]:
        o, h, lm = (methods[key][s] for s in SUBSETS)
        return [
            f1(o["are_pooled_deg"]),
            f1(h["are_pooled_deg"]),
            f1(lm["are_pooled_deg"]),
            f1(o["are_raw_pooled_deg"]),
            f"{o['rot10_pct']:.0f}",
            f1(med[key]["are_median_deg"]),
            f"{1000 * o['ate_pooled_m']:.0f}",
            f"{med[key]['ate_median_mm']:.0f}",
        ]

    seed_col = {
        "ev-ref-s249": "ev-ref",
        "ev-st-sat-s249": "ev-st-sat",
        "ev-tst2-s249": "ev-tst2",
    }
    lines = []
    event_keys = [k for k in METHODS if k != "rgb"]
    best = {
        i: min(float(cells(k)[i]) for k in event_keys) for i in (0, 1, 2, 3, 5, 7)
    }  # best event-only value per error column
    for key, (_, label, _) in METHODS.items():
        row = cells(key)
        if key != "rgb":
            row = [
                rf"\textbf{{{v}}}" if i in best and float(v) == best[i] else v
                for i, v in enumerate(row)
            ]
        sc = "--"
        if key in seed_col:
            v = seeds[seed_col[key]]
            sc = f"{np.mean(v):.1f}\\,$\\pm$\\,{np.std(v, ddof=1):.1f}"
        line = f"{label} & " + " & ".join(row) + f" & {sc} \\\\"
        if key in ("ev-tst1-s249", "ev-tst2-s249"):
            line = r"\rowcolor{memc!12}" + line
        lines.append(line)
        if key == "rgb":
            lines.append(r"\midrule \multicolumn{10}{@{}l}{\emph{Event only}} \\")
        if key == "ev-dann-s249":
            lines.append(r"\cmidrule(l){1-10}")
    lines.append(r"\midrule \multicolumn{10}{@{}l}{\emph{RGB + event, fused at test time}} \\")
    for key, (_, label) in FUSION.items():
        student = "self-trained" if "st-sat" in key else "memory + round 2"
        lines.append(f"{label}, {student} & " + " & ".join(cells(key)) + " & -- \\\\")
    (OUT / "tab_selftrain.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    labels = {k: v.split("  ", 1)[1] for k, v in CONTRAST_LABELS.items()}
    (OUT / "tab_robust.tex").write_text(
        "".join(
            f"{r[0]} & {labels[r[0]]} & {r[1]} & {r[2]} & {r[3]} \\\\\n"
            + (r"\midrule" + "\n" if r[0] == "H7" else "")
            for r in robust_rows
        ),
        encoding="utf-8",
    )

    progress_figure(methods, med)
    contrast_figure(comps)
    if args.memory_panel:
        memory_panel()

    text = "% Generated by paper/scripts/make_selftrain_assets.py -- do not edit by hand.\n"
    text += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    (OUT / "numbers_selftrain.tex").write_text(text, encoding="utf-8")
    print(f"{len(macros)} macros; table and figures written")


def _style(ax: plt.Axes) -> None:
    ax.tick_params(labelsize=7, length=2.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)


def ax_max(metric: str) -> float:
    return 900.0 if metric == "ate_median_mm" else 135.0


def progress_figure(methods: dict[str, dict], med: dict[str, dict]) -> None:
    """Event-only rotation error per slice and median translation error; RGB as reference."""

    def val(key: str, sub: str, metric: str) -> float:
        return med[key][metric] if metric == "ate_median_mm" else methods[key][sub][metric]

    rows = [k for k in METHODS if k != "rgb"]
    seed_keys = {"ev-ref-s249": "ev-ref", "ev-st-sat-s249": "ev-st-sat", "ev-tst2-s249": "ev-tst2"}
    panels = [
        ("overall", "All frames", "are_pooled_deg", 1.0),
        ("harsh", "Harsh lighting", "are_pooled_deg", 1.0),
        ("low_motion", "Low motion", "are_pooled_deg", 1.0),
        ("overall", "Median translation error", "ate_median_mm", 1.0),
    ]
    fig, axes = plt.subplots(
        1, 4, figsize=(7.16, 2.55), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 1]}
    )
    ys = np.arange(len(rows))[::-1]
    for ax, (sub, title, metric, scale) in zip(axes, panels, strict=True):
        for y, key in zip(ys, rows, strict=True):
            colour = METHODS[key][2]
            v = val(key, sub, metric) * scale
            ax.barh(y, v, height=0.62, color=colour, alpha=0.22, lw=0)
            ax.plot([v, v], [y - 0.31, y + 0.31], color=colour, lw=1.6, solid_capstyle="butt")
            if key in seed_keys:
                base = seed_keys[key]
                for s, mk in zip((250, 251), ("o", "s"), strict=True):
                    sv = val(f"{base}-s{s}", sub, metric) * scale
                    if sv > 0.97 * ax_max(metric):  # off-scale seed: arrow at the edge
                        ax.plot(0.97 * ax_max(metric), y, ">", ms=3, mfc=colour, mec=colour)
                    else:
                        ax.plot(sv, y, mk, ms=2.6, mfc="white", mec=colour, mew=0.7)
            pts = [v] + (
                [val(f"{seed_keys[key]}-s{s}", sub, metric) * scale for s in (250, 251)]
                if key in seed_keys
                else []
            )
            right = max(x for x in pts if x <= v + 0.12 * ax_max(metric))
            ax.text(
                right + 0.025 * ax_max(metric),
                y,
                f"{v:.0f}",
                fontsize=5.8,
                va="center",
                color="#333",
            )
        rgb = val("rgb", sub, metric) * scale
        ax.axvline(rgb, color=DARK, lw=0.9, ls=(0, (3, 2)))
        ax.text(rgb, len(rows) - 0.35, " RGB", fontsize=6, color=DARK, ha="left", va="bottom")
        ax.set_title(title, fontsize=7.5, pad=10)
        ax.set_ylim(-0.6, len(rows) - 0.1)
        if metric == "ate_median_mm":
            ax.set_xlim(0, ax_max(metric))
            ax.set_xlabel("median ATE (mm)", fontsize=7)
        else:
            ax.set_xlim(0, ax_max(metric))
            ax.set_xlabel("pooled ARE (°)", fontsize=7)
        _style(ax)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([METHODS[k][1] for k in rows], fontsize=6.8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.6, label="baselines (no real supervision)"),
        plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.6, label="cross-modal self-training"),
        plt.Rectangle((0, 0), 1, 1, color=GREEN, alpha=0.6, label="+ event memory"),
        Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=DARK, label="seed 250"),
        Line2D([], [], ls="", marker="s", ms=3, mfc="white", mec=DARK, label="seed 251"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        fontsize=6.4,
        frameon=False,
        bbox_to_anchor=(0.56, 1.02),
        handlelength=1.1,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.5)
    fig.savefig(FIG / "selftrain_progress.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


CONTRAST_LABELS = {
    "H1": "H1  self-training vs synthetic-only",
    "H6": "H6  self-training vs AdaBN",
    "H7": "H7  self-training vs DANN",
    "H4": "H4  saturation mask vs no mask",
    "H5": "H5  saturation mask vs random mask",
    "H2": "H2  clip-gated fusion vs RGB, harsh",
    "H3": "H3  clip-gated fusion vs RGB",
    "M1": "M1  event memory, low motion",
    "M2": "M2  event memory, all frames",
    "M3": "M3  second round, single frame",
    "M4": "M4  memory + second round",
    "M5": "M5  clip-gated fusion vs RGB, harsh",
    "M6": "M6  clip-gated fusion vs RGB",
}


def contrast_figure(comps: dict[str, dict]) -> None:
    """Forest plot of the 13 pre-registered primary contrasts (paired bootstrap, Holm)."""
    order = ["H1", "H6", "H7", "H4", "H5", "H2", "H3", "M1", "M2", "M3", "M4", "M5", "M6"]
    fig, ax = plt.subplots(figsize=(3.45, 3.1))
    ys = []
    y = 0.0
    for i, key in enumerate(order):
        if key == "M1":
            y -= 0.7
        ys.append(y)
        c = comps[key]
        d, (lo, hi), p = c["diff_deg"], c["ci95"], c["p_holm"]
        supported = p < 0.05 and d < 0
        harmful = p < 0.05 and d > 0
        colour = GREEN if supported else ("#c0392b" if harmful else "#7f8790")
        ax.plot([lo, hi], [y, y], color=colour, lw=1.3, solid_capstyle="butt")
        ax.plot(
            d,
            y,
            "o" if supported else ("D" if harmful else "o"),
            ms=4,
            mfc=colour if (supported or harmful) else "white",
            mec=colour,
            mew=1.0,
        )
        ax.text(
            37,
            y,
            f"{d:+.1f}".replace("-", "\u2212"),
            fontsize=6,
            va="center",
            ha="right",
            color="#333",
        )
        ax.text(55, y, pval(p), fontsize=6, va="center", ha="right", color="#333")
        y -= 1
        del i
    ax.axvline(0, color="#444", lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([CONTRAST_LABELS[k] for k in order], fontsize=6.0)
    ax.set_xlim(-50, 56)
    ax.set_xticks([-40, -20, 0, 20])
    ax.set_xlabel(r"$\Delta$ARE (°), candidate $-$ baseline  [95% CI]", fontsize=6.8)
    ax.text(37, ys[0] + 0.9, r"$\Delta$ (°)", fontsize=6, ha="right")
    ax.text(55, ys[0] + 0.9, "Holm $p$", fontsize=6, ha="right")
    ax.text(-49, ys[0] + 0.9, "real-v4", fontsize=6, style="italic", color="#555")
    ax.text(-49, ys[7] + 0.9, "real-v5", fontsize=6, style="italic", color="#555")
    ax.text(-3, ys[-1] - 1.25, "← candidate better", fontsize=5.8, ha="right", color="#555")
    ax.text(3, ys[-1] - 1.25, "candidate worse →", fontsize=5.8, ha="left", color="#555")
    ax.set_ylim(ys[-1] - 1.7, ys[0] + 1.5)
    _style(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "contrasts.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def memory_panel() -> None:
    """RGB crop and the three event-memory channels for one low-motion frame per object.

    Frame rule (fixed, label-free except for the authors' low-motion list): the
    low-motion frame whose current-frame event activity is the median among
    low-motion frames of that object.
    """
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from saga_pose.data.archives import open_fresh_archive
    from saga_pose.data.cache import FreshCropCacheDataset
    from saga_pose.data.real import load_real_slices, slice_mask

    cache_root = ROOT / "data" / "fresh" / "cache"
    with open_fresh_archive("real", ROOT / "data" / "fresh" / "raw") as archive:
        slices = load_real_slices(archive)
    fig, axes = plt.subplots(3, 4, figsize=(3.45, 2.75))
    for r, obj in enumerate(("cassini", "satty", "soho")):
        cache = FreshCropCacheDataset(cache_root / "crop-v2" / f"real-{obj}")
        seqs = np.asarray(cache.sequences)
        frames = np.asarray(cache.array("frame_number")).astype(np.int64)
        low = np.zeros(len(seqs), bool)
        for seq in set(seqs.tolist()):
            m = seqs == seq
            low[m] = slice_mask(frames[m], slices[seq]["low-motion"])
        mem = np.load(
            cache_root / "temporal-v1" / f"real-{obj}" / "event_temporal_uint8.npy", mmap_mode="r"
        )
        idx = np.flatnonzero(low)
        act = np.array([mem[i, 0].mean() for i in idx])
        pick = int(idx[np.argsort(act)[len(act) // 2]])
        rgb = np.asarray(cache.array("rgb_uint8")[pick])
        if rgb.shape[0] == 3:
            rgb = rgb.transpose(1, 2, 0)
        panels = [rgb] + [np.asarray(mem[pick, c]) for c in range(3)]
        for c, img in enumerate(panels):
            ax = axes[r, c]
            if c == 0:
                ax.imshow(img, interpolation="bilinear")
            else:
                ax.imshow(img, cmap="magma", vmin=0, vmax=max(1, np.percentile(panels[3], 99.5)))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
        axes[r, 0].set_ylabel("SOHO" if obj == "soho" else obj.capitalize(), fontsize=6.5)
        print(obj, "frame", pick, seqs[pick], int(frames[pick]))
    for c, t in enumerate(["RGB", "events, now", "0\u20130.5 s ago", "0.5\u20133 s ago"]):
        axes[0, c].set_title(t, fontsize=6.5, pad=2)
    fig.tight_layout(pad=0.2, w_pad=0.15, h_pad=0.15)
    fig.savefig(FIG / "memory_panel.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    main()
