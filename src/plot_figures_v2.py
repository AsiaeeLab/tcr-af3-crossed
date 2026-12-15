"""Print-size NSMB figures from deposited assay and structural summaries.

Run from the deposit with python3 -m src.plot_figures_v2. Each panel's layout
uses points relative to its upper-left corner. Plotted intervals are those
reported for that particular statistic and sampling unit.
"""

from __future__ import annotations

from io import BytesIO
import json
import os
from functools import lru_cache
from pathlib import Path

# ruff: noqa: E402
# Establish the worker's thread limit before importing NumPy or Matplotlib.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

from src.plot_figures import (
    BLUE,
    COOL_ZONE,
    GUIDE,
    INK,
    LIGHT,
    ORANGE,
    Panel,
    SLATE,
    TEAL,
    WARM_ZONE,
    WHITE,
    _arrow,
    _contact_icon,
    _template_array,
    _tile,
    set_style,
)
import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v2"
FIGURES = ROOT / "figures"
CRIMSON = "#B91C1C"
GRAY = "#8797A6"
WIDTH = 510
DPI = 300

COHORTS = (
    ("CRESTA", "-PAE", "CRESTA (−PAE)"),
    ("mhc_matched_updated", "-PAE", "MHC-matched"),
    ("mhc_matched_classI_only", "-PAE", "MHC-matched I"),
    ("IEDB_I", "-PAE", "IEDB I"),
    ("IEDB_II", "-PAE", "IEDB II"),
    ("IMMREP23", "pDockQ2", "IMMREP23 (pDockQ2)"),
    ("IMMREP23", "ipTM", "IMMREP23 (ipTM)"),
)


def table(stem):
    return pd.read_csv(RESULTS / (stem + ".csv"), low_memory=False)


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def s2_rows():
    s2 = table("tier1_table_s2_complete").set_index(["cohort", "score"])
    return s2.loc[[(c, s) for c, s, _ in COHORTS]]


def canvas(height):
    return plt.figure(figsize=(WIDTH / 72, height / 72), dpi=DPI)


class Layout(Panel):
    """Local print coordinates for schematics, figure keys and inset axes."""

    def __init__(self, fig, letter, bounds, title=None):
        super().__init__(fig, letter, bounds, WIDTH, round(fig.get_figheight() * 72))
        left, top, right, bottom = bounds
        self.w, self.h = right - left, bottom - top
        self.art.set(xlim=(0, self.w), ylim=(self.h, 0))
        if title:
            self.heading(title)

    def heading(self, title):
        self.text(0, 6.5, self.letter + ".", 10.5, weight="bold")
        self.text(18, 6.5, title, 8, weight="bold")

    def inset(self, x, y, right, bottom):
        left, top, _, _ = self.bounds
        return self.plot_axes(left + x, top + y, left + right, top + bottom)

    def note(self, x, y, label, **kw):
        self.text(x, y, label, size=7, color=kw.pop("color", SLATE), **kw)

    def legend(self, y, items, x=0):
        """Lay out keys using actual font metrics, in print points."""
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextToPath

        measure = TextToPath()
        font = FontProperties(family="DejaVu Sans", size=7)
        for label, color, marker, hollow in items:
            point(self.art, x + 3, y, color, marker, hollow, ms=3.8)
            self.note(x + 9, y, label)
            x += 16 + measure.get_text_width_height_descent(label, font, False)[0]


def point(ax, x, y, color, marker="o", hollow=False, ms=4, **kw):
    x, y = np.broadcast_arrays(x, y)
    ax.plot(
        x,
        y,
        linestyle="none",
        marker=marker,
        ms=ms,
        mew=0.8,
        mec=color,
        mfc=WHITE if hollow else color,
        zorder=4,
        clip_on=False,
        **kw,
    )


def stem(ax, x0, x1, y, color=LIGHT, width=0.8):
    ax.plot([x0, x1], [y, y], color=color, lw=width, solid_capstyle="round", zorder=2)


def interval(ax, lo, hi, y, color, lw=1):
    """Show an arrowhead when the requested display range cuts off a CI."""
    if not np.isfinite([lo, hi]).all():
        return
    a, b = ax.get_xlim()
    if lo > b or hi < a:
        return
    stem(ax, max(a, lo), min(b, hi), y, color, lw)
    for edge, clipped, marker in [(a, lo < a, "<"), (b, hi > b, ">")]:
        if clipped:
            point(ax, edge, y, color, marker, ms=2.6)


def forest(
    p,
    labels,
    limits,
    ticks,
    xlabel,
    *,
    left,
    top=32,
    right=None,
    bottom=None,
    ref=None,
    ticklabels=None,
    ys=None,
    ylim=None,
):
    bottom = p.h - 26 if bottom is None else bottom
    right = p.w - 5 if right is None else right
    ax = p.inset(left, top, right, bottom)
    ys = np.arange(len(labels)) if ys is None else np.asarray(ys)
    ax.set_xlim(*limits)
    ax.set_ylim(*(ylim if ylim is not None else (ys[-1] + 0.6, ys[0] - 0.6)))
    ax.set_yticks(ys, labels=labels)
    ax.set_xticks(ticks)
    if ticklabels is not None:
        ax.set_xticklabels(ticklabels)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7)
    ax.tick_params(axis="x", pad=2, labelsize=7)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GUIDE, lw=0.42)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=7.3, labelpad=2)
    if ref is not None:
        ax.axvline(ref, color=SLATE, ls=(0, (3, 2)), lw=0.7, zorder=1, clip_on=False)
    return ax


@lru_cache(maxsize=24)
def icon_pixels(kind, color, pixel_size, angle, *, upright=False):
    prefix = {"tcr": "tcr_ectodomain", "phla": "phla_complex"}[kind]
    with Image.open(ROOT / "assets" / "fig1a_icons" / f"{prefix}_{color}.png") as im:
        rgba = im.convert("RGBA")
        alpha = rgba.getchannel("A")
        if upright:
            # Ignore faint pixels outside the ribbons when spacing the interface.
            oriented = rgba.crop(alpha.point(lambda a: a > 5).getbbox())
        else:
            oriented = rgba.crop(alpha.getbbox()).transpose(Image.Transpose.ROTATE_90)
        if angle:
            oriented = oriented.rotate(angle, Image.Resampling.BICUBIC, expand=True)
            oriented = oriented.crop(oriented.getchannel("A").getbbox())
        # Premultiplication keeps transparent pixels from darkening the edges.
        small = oriented.convert("RGBa")
        small.thumbnail((pixel_size, pixel_size), Image.Resampling.LANCZOS)
        return np.asarray(small.convert("RGBA"))


def icon(p, kind, color, x, y, size, angle=0, *, upright=False):
    pixels = icon_pixels(kind, color, round(size * DPI / 72), angle, upright=upright)
    h, w = pixels.shape[:2]
    dx, dy = size * w / max(h, w) / 2, size * h / max(h, w) / 2
    p.art.imshow(
        pixels,
        extent=(x - dx, x + dx, y + dy, y - dy),
        origin="upper",
        interpolation="bilinear",
        aspect="auto",
        zorder=3,
        resample=True,
    )


def upright_icon(p, kind, color, x, y, size):
    """Draw the original orientation, with CDR3 tips down and the groove up."""
    icon(p, kind, color, x, y, size, upright=True)


def crossed(p, left, right, top, bottom, size, labeled=True):
    # Reversing p1/p2 on the right puts both cognate pairings on diagonals.
    for ya, yb in ((top, bottom), (bottom, top)):
        p.art.plot([left, right], [ya, yb], color=BLUE, lw=1.25, zorder=2)
    for y in (top, bottom):
        p.art.plot([left, right], [y, y], color=ORANGE, lw=1, ls=(0, (3, 2)))
    for i, y in enumerate((top, bottom)):
        icon(p, "tcr", ("blue", "orange")[i], left, y, size)
        icon(p, "phla", ("orange", "blue")[i], right, y, size)
        if labeled:
            p.text(left - size / 2 - 2, y, ("r₁", "r₂")[i], 7.5, ha="right")
            p.text(right + size / 2 + 2, y, ("p₂", "p₁")[i], 7.5)


def square_glyph(ax, x, y, color, radius=5):
    xs = np.array([-1, 1, 1, -1, -1]) * radius + x
    ys = np.array([-1, -1, 1, 1, -1]) * radius + y
    ax.plot(xs, ys, lw=0.8, color=color, marker="o", ms=2.4)


def assay_design(p):
    _tile(p.art, 0, 0, 150, 150, WARM_ZONE)
    _tile(p.art, 156, 0, 178, 150, COOL_ZONE)
    p.heading("Star Assay")
    p.note(18, 20, "Cycle rank = 0", color=ORANGE)
    p.text(165, 6.5, "Crossed 2×2 Tetrad", 8, weight="bold")
    p.note(165, 20, "Cycle rank = 1", color=BLUE)
    p.text(342, 6.5, "Structural Resolution", 8, weight="bold")
    p.note(32, 35, "TCR", ha="center")
    p.note(112, 35, "Shared pHLA", ha="center")
    for i, y in enumerate([54, 82, 110]):
        p.art.plot([33, 110], [y, 82], color=SLATE, lw=1.15)
        icon(p, "tcr", ("blue", "orange", "blue")[i], 33, y, 26, (-20, 0, 20)[i])
    icon(p, "phla", "orange", 110, 82, 37)
    p.note(75, 139, "aᵣ, bₚ, V×HLA confound raw scores", ha="center")
    p.note(246, 35, "Shared HLA h₀", ha="center")
    crossed(p, 194, 295, 59, 99, 29)
    for x, color, label, style in [
        (166, BLUE, "Cognate", "-"),
        (237, ORANGE, "Non-cognate", "--"),
    ]:
        p.art.plot([x, x + 9], [119, 119], color=color, ls=style, lw=1)
        p.note(x + 12, 119, label)
    p.text(245, 132, "C(s) = s₁₁ + s₂₂ − s₁₂ − s₂₁", 7.5, ha="center", weight="bold")
    p.note(245, 144, "⇒ aᵣ, bₚ, V×HLA(h₀) cancel", ha="center", color=BLUE)
    cards = [
        ("1. Repertoire graphs", "& 2×2 tetrads"),
        ("2. Fixed-HLA yeast", "& CD69 activation"),
        ("3. Soluble double-mutant", "cycles & MD"),
        ("4. Paired crystal sham", "& 6 predictors"),
    ]
    for i, (l1, l2) in enumerate(cards):
        y = 17 + 33 * i
        _tile(p.art, 340, y, 154, 29, "#F5F8FA")
        x, cy = 353, y + 14.5
        if i == 0:
            square_glyph(p.art, x, cy, BLUE)
        elif i == 1:
            p.art.plot(
                [x - 6, x - 3, x, x + 3, x + 6],
                [cy + 4, cy + 3, cy, cy - 4, cy - 5],
                color=TEAL,
                lw=1.3,
            )
        elif i == 2:
            _contact_icon(p.art, x, cy)
        else:
            _template_array(p.art, x, cy, True)
        p.text(367, y + 9, l1, 7.3, weight="bold")
        p.note(367, y + 20, l2)


def figure_one():
    fig = canvas(448)
    assay_design(Layout(fig, "A", (8, 8, 502, 158)))
    b = Layout(fig, "B", (8, 174, 232, 304), "Tested and Cognate Cycle Rank")
    b.legend(
        20,
        [("Tested (rank in labels)", BLUE, "o", False), ("Cognate", ORANGE, "s", True)],
    )
    graphs = read_json(FIGURES / "fig12_data.json")["repertoire_graphs"]
    audit = read_json(RESULTS / "tier1_iedb_cognate_cycles.json")["pooled"]
    groups = [
        ("CRESTA", "woods_cresta_all_graph", "woods_cresta_cognate_graph"),
        ("MHC-matched", "woods_supp3_all_graph", "woods_supp3_cognate_graph"),
        ("IEDB", "woods_supp2_all_graph", "woods_supp2_cognate_graph"),
        ("IMMREP23", "immrep23_tested_graph", "immrep23_cognate_graph"),
    ]
    labels = [
        f"{label} (rank {graphs[tested]['cycle_rank']:,})"
        for label, tested, _ in groups
    ]
    ticks = [0, 10, 1000, 100000]
    ax = forest(
        b,
        labels,
        (-0.12, 5.45),
        np.log10(1 + np.array(ticks)),
        "Cycle rank (log₁₀[1 + rank])",
        left=102,
        top=41,
        ticklabels=["0", "10", "1,000", "100,000"],
        ref=0,
    )
    for i, (_, tested, cognate) in enumerate(groups):
        nt, nc = graphs[tested]["cycle_rank"], graphs[cognate]["cycle_rank"]
        x, z = np.log10(1 + np.array([nt, nc]))
        stem(ax, z, x, i)
        point(ax, x, i, BLUE)
        point(ax, z, i, ORANGE, "s", True)
        if i == 2:
            assert nc == audit["cycle_rank"]
            edges = graphs[cognate]["m"]
            b.note(
                0,
                32,
                f"IEDB: {nc} / {edges:,} cognates ({nc / edges:.1%})",
                color=ORANGE,
            )
    c = Layout(fig, "C", (246, 174, 502, 304), "Baseline Variance Explained")
    c.legend(
        20, [("In-sample fit", SLATE, "o", True), ("df-adjusted R²", BLUE, "o", False)]
    )
    s2 = s2_rows()
    for j, (column, title) in enumerate(
        [("add", "Receptor + pHLA"), ("prefix", "V-prefix × HLA")]
    ):
        start, end = ((80, 157), (177, 251))[j]
        c.note((start + end) / 2, 33, title, ha="center", weight="bold")
        ax = forest(
            c,
            [s for _, _, s in COHORTS] if j == 0 else [""] * 7,
            (0, 0.8),
            [0, 0.4, 0.8],
            "R²",
            left=start,
            right=end,
            top=39,
        )
        for i, (_, r) in enumerate(s2.iterrows()):
            fit, adj = r[column + "_fit"], r[column + "_adj"]
            stem(ax, adj, fit, i)
            point(ax, fit, i, SLATE, hollow=True)
            point(ax, adj, i, BLUE)
    d = Layout(fig, "D", (8, 314, 244, 440), "CRESTA Baseline Absorption")
    d.legend(
        20,
        [("In-sample fit", ORANGE, "o", False), ("Non-bridge LOO", BLUE, "s", False)],
    )
    features = table("tier1_cresta_multifeature").set_index("score")
    pairs = [
        ("mean_p_tcr_interface_contact_prob", "Pep→TCR contact prob."),
        ("mean_tcr_pmhc_interface_contact_prob", "TCR→pMHC contact prob."),
        ("mean_p_tcr_interface_pae", "−Pep→TCR PAE"),
        ("ptm", "pTM"),
        ("iptm", "ipTM"),
        ("ranking_score", "Ranking score"),
        ("mean_pmhc_tcr_interface_pae", "−pMHC→TCR PAE"),
    ]
    ax = forest(
        d, [s for _, s in pairs], (0, 0.75), [0, 0.25, 0.5, 0.75], "R²", left=97, top=31
    )
    for i, (key, _) in enumerate(pairs):
        r = features.loc[key]
        stem(ax, r.add_loo, r.add_fit, i)
        point(ax, r.add_fit, i, ORANGE)
        point(ax, r.add_loo, i, BLUE, "s")
        if i == 0:
            ax.annotate(
                f"{r.add_fit:.3f} / {r.add_loo:.3f}",
                (0.04, i),
                fontsize=7,
                color=INK,
                va="center",
            )
    e = Layout(fig, "E", (256, 314, 502, 440), "IMMREP23 Held-Out Baseline Fit")

    keys = [
        "CDR3a_pLDDT",
        "CDR3b_pLDDT",
        "pDockQ-AB",
        "norm_ipAE",
        "ipTM",
        "pDockQ2",
        "P(HQ)",
    ]
    ax = forest(
        e,
        [
            "CDR3α pLDDT",
            "CDR3β pLDDT",
            "pDockQ-AB",
            "norm-ipAE",
            "ipTM",
            "pDockQ2",
            "P(HQ)",
        ],
        (-0.34, 0.52),
        [-0.3, 0, 0.25, 0.5],
        "Non-bridge LOO R²",
        left=62,
        top=31,
        ref=0,
    )
    scores = (
        table("tier1_table_s2_complete").query("cohort=='IMMREP23'").set_index("score")
    )
    scales = (
        table("tier1_scale_sensitivity")
        .query("cohort=='IMMREP23' & score=='pdockq2_mean'")
        .set_index("scale")
    )
    e.legend(
        20,
        [
            (
                f"{label} {scales.loc[scale, 'add_loo']:+.3f}".replace("-", "−"),
                col,
                m,
                scale == "probit",
            )
            for scale, label, col, m in [
                ("raw", "pDockQ2 raw", CRIMSON, "^"),
                ("logit", "Logit", TEAL, "D"),
                ("probit", "Probit", SLATE, "s"),
            ]
        ],
    )
    for i, k in enumerate(keys):
        val = scores.loc[k, "add_loo"]
        stem(ax, 0, val, i)
        if k == "pDockQ2":
            stem(ax, val, scales.loc["logit", "add_loo"], i, GRAY)
            for scale, color, marker in [
                ("raw", CRIMSON, "^"),
                ("probit", SLATE, "s"),
                ("logit", TEAL, "D"),
            ]:
                point(
                    ax,
                    scales.loc[scale, "add_loo"],
                    i,
                    color,
                    marker,
                    scale == "probit",
                )
        else:
            point(ax, val, i, BLUE if val >= 0 else CRIMSON)
    return fig


def edge_panel(p, metric, rows):
    auc = metric == "auroc"
    keys = [("Raw", SLATE, "o", True), ("Cycle residual", BLUE, "o", False)]
    if not auc:
        keys.append(("Prevalence", SLATE, "|", False))
    p.legend(20, keys)
    p.note(
        p.w - 1,
        20,
        f"{int(rows.bootstrap_replicates.iloc[0])} draws · 95% CI",
        ha="right",
    )
    ax = forest(
        p,
        [label for _, _, label in COHORTS],
        (0.5, 0.9) if auc else (0, 0.60),
        [0.5, 0.6, 0.7, 0.8, 0.9] if auc else [0, 0.15, 0.30, 0.45, 0.60],
        "Edge AUROC" if auc else "Edge average precision",
        left=83,
        ref=0.5 if auc else None,
    )
    for i, (_, r) in enumerate(rows.iterrows()):
        raw, res = (r[prefix + metric] for prefix in ("raw_", "residual_"))
        ax.plot([raw, res], [i - 0.15, i + 0.15], color=GRAY, lw=0.8)
        for prefix, y, color, open_marker in [
            ("raw_", i - 0.15, SLATE, True),
            ("residual_", i + 0.15, BLUE, False),
        ]:
            k = prefix + metric
            interval(ax, r[k + "_lo"], r[k + "_hi"], y, color, 0.75)
            point(ax, r[k], y, color, hollow=open_marker)
        if not auc:
            point(ax, r.cognates / r.edges, i, SLATE, "|", ms=5)


def corner_key(p, x, y, discordant, color, label):
    for i in range(2):
        for j in range(2):
            marker = "+" if not discordant or i == j else "_"
            point(p.art, x + 6 * j, y + 6 * i, color, marker, ms=4)
    p.note(x + 14, y + 3, label, color=color)


def iedb_intervals(audit):
    """Read deposited same-HLA quartiles or reconstruct them for older audits."""
    fields = ("same_hla_cognate_iqr_abs", "discordant_iqr_abs")
    if all(key in row for row in audit.values() for key in fields):
        return {name: [row[key] for key in fields] for name, row in audit.items()}

    from src.config import get_paths
    from src.repertoire_v2 import (
        PAE as woods_pae,
        WOODS_KEYS,
        collapse,
        tetrad_indices,
        woods_frame,
    )

    source = get_paths().woods_data_dir / "supplementaryTable2.xlsx"
    if not source.is_file():
        return {}
    frame = collapse(woods_frame(pd.read_excel(source, usecols=WOODS_KEYS)))
    values = {}
    for cls in ("I", "II"):
        group = frame[frame.mhc_class == cls]
        score, hla = group[woods_pae].to_numpy(), group.hla.to_numpy()
        values["IEDB_" + cls] = []
        for cognate in (True, False):
            edges = tetrad_indices(group, cognate)
            first, second, cross1, cross2 = edges[
                hla[edges[:, 0]] == hla[edges[:, 1]]
            ].T
            values["IEDB_" + cls].append(
                abs((score[first] - score[cross1]) + (score[second] - score[cross2]))
            )
    values["pooled"] = [
        np.concatenate(v) for v in zip(values["IEDB_I"], values["IEDB_II"])
    ]
    result = {}
    for key, (cog, disc) in values.items():
        r = audit[key]
        if (len(cog), len(disc)) != (r["same_hla_c4"], r["same_hla_discordant_n"]):
            raise ValueError(
                "IEDB tetrad counts disagree with the deposited cycle audit"
            )
        if not np.allclose(
            [np.median(cog), np.median(disc)],
            [r["same_hla_cognate_median_abs"], r["discordant_median_abs"]],
        ):
            raise ValueError("IEDB medians disagree with the deposited cycle audit")
        result[key] = [np.quantile(v, [0.25, 0.75]) for v in (cog, disc)]
    return result


def figure_two():
    fig = canvas(476)
    s2 = s2_rows()
    edge_panel(
        Layout(fig, "A", (8, 8, 248, 152), "Edge Discrimination After Residualization"),
        "auroc",
        s2,
    )
    edge_panel(
        Layout(fig, "B", (260, 8, 502, 152), "Precision After Residualization"),
        "ap",
        s2,
    )
    c = Layout(fig, "C", (8, 162, 254, 310), "Recognition in Crossed Tetrads")
    data = table("tier1_repertoire_tetrads").set_index(["cohort", "score"])
    rows = [
        ("mhc_matched_classI_only", "-PAE", "MHC-matched I"),
        ("IMMREP23", "pDockQ2", "IMMREP23"),
        ("CRESTA", "-PAE", "CRESTA II"),
        ("IEDB_I", "-PAE", "IEDB I"),
        ("IEDB_II", "-PAE", "IEDB II"),
    ]
    records = [data.loc[(k, m)] for k, m, _ in rows]
    c.note(
        0,
        20,
        f"{int(sum(r.n_tetrads for r in records)):,} distinct tetrads",
        weight="bold",
    )
    c.legend(32, [("−PAE / pDockQ2", BLUE, "s", False), ("ipTM", TEAL, "D", True)])
    ax = forest(
        c,
        [f"{label} ({int(r.n_tetrads):,})" for (_, _, label), r in zip(rows, records)],
        (0.5, 1.02),
        [0.5, 0.65, 0.8, 0.95],
        "Symmetrized tetrad AUROC",
        left=91,
        top=43,
        ref=0.5,
    )
    for i, ((cohort, _, _), r) in enumerate(zip(rows, records)):
        interval(ax, r.sym_auroc_lo, r.sym_auroc_hi, i, BLUE)
        point(ax, r.sym_auroc, i, BLUE, "s")
        if cohort in ("IMMREP23", "CRESTA"):
            alt = data.loc[(cohort, "ipTM")]
            interval(ax, alt.sym_auroc_lo, alt.sym_auroc_hi, i + 0.25, TEAL, 0.6)
            point(ax, alt.sym_auroc, i + 0.25, TEAL, "D", True, ms=3.4)
    d = Layout(fig, "D", (266, 162, 502, 310), "IMMREP23 Allele Support")
    alleles = table("tier1_immrep23_by_allele").set_index(["hla", "metric"])
    codes = ["A*02:01", "A*01:01", "B*08:01", "B*35:01"]
    d.legend(20, [("pDockQ2", TEAL, "o", False), ("ipTM", BLUE, "s", True)])
    d.note(0, 32, "95% CI    Thick, exact binomial    Thin, two-way")
    one = alleles.loc[("HLA-B*07:02", "pDockQ2")]
    d.note(
        0,
        44,
        f"B*07:02 ({int(one.n_tetrads)}): {int(one.n_correct)}/{int(one.n_tetrads)}",
        color=INK,
    )
    ax = forest(
        d,
        [
            f"{k} ({int(alleles.loc[('HLA-' + k, 'pDockQ2'), 'n_tetrads']):,})"
            for k in codes
        ],
        (0.35, 1),
        [0.35, 0.5, 0.75, 1],
        "Orientation accuracy (%)",
        left=80,
        top=53,
        right=d.w - 9,
        ticklabels=["35", "50", "75", "100"],
        ref=0.5,
    )
    ax.tick_params(axis="y", pad=6)
    for i, k in enumerate(codes):
        for metric, dy, color, marker in [
            ("pDockQ2", -0.15, TEAL, "o"),
            ("ipTM", 0.15, BLUE, "s"),
        ]:
            r = alleles.loc[("HLA-" + k, metric)]
            interval(ax, r.two_way_lo, r.two_way_hi, i + dy, color, 0.65)
            interval(ax, r.cp_lo, r.cp_hi, i + dy, color, 2.1)
            point(ax, r.sign_accuracy, i + dy, color, marker, metric == "ipTM", ms=3.6)
    e = Layout(fig, "E", (8, 320, 232, 468), "Corner-Preserving Permutation Null")
    audit = read_json(RESULTS / "tier1_immrep23_corner_perm_audit.json")
    null = np.sort([a["oof_bits"] for a in audit["assignments"]])
    obs = audit["observed_bits"]
    e.note(0, 21, f"{len(null)} exact assignments · {audit['n_folds']} refitted folds")
    # Magnify the last two score groups at their actual coordinates. Use the
    # same vertical spacing on both sides and draw each assignment only once.
    groups = np.unique(np.round(null, 6))
    tail = groups[-2:]
    split = (groups[-3] + groups[-2]) / 2
    for left, right, limits, ticks, scores in [
        (5, 147, (-0.35, split), [-0.3, -0.1, 0, 0.2, 0.4], null[null < split]),
        (161, 219, (tail[0] - 0.002, tail[1] + 0.002), tail, null[null >= split]),
    ]:
        ax = forest(
            e,
            [""],
            limits,
            ticks,
            "",
            left=left,
            right=right,
            top=59,
            ylim=(-0.5, 8),
            ref=0 if left == 5 else None,
        )
        occupied = []
        gap = 4.1 * (limits[1] - limits[0]) / (right - left)
        for x in scores:
            used = {y for prev, y in occupied if abs(x - prev) < gap}
            lane = next(y for y in range(len(scores)) if y not in used)
            occupied.append((x, lane))
            point(ax, x, lane, BLUE if np.isclose(x, obs) else GRAY, ms=3.1)
        edge = 1 if left == 5 else 0
        ax.plot(
            [edge],
            [0],
            transform=ax.transAxes,
            marker=[(-1, -2), (1, 2)],
            ms=5,
            color=SLATE,
            mew=0.7,
            clip_on=False,
        )
    ax.set_xticks(tail, [f"{x:.3f}" for x in tail])
    ax.axvline(obs, color=BLUE, lw=1)
    e.text(
        e.w / 2,
        e.h - 6,
        "OOF log-score gain over chance (bits/tetrad)",
        7.3,
        ha="center",
    )
    e.note(
        e.w - 1, 52, f"Observed {obs:+.3f} bits", color=BLUE, ha="right", weight="bold"
    )
    other = read_json(FIGURES / "fig12_data.json")["immrep23_tetrad_oof"]["p_hla_exact"]
    e.note(
        0,
        34,
        f"Exact refit P = {audit['foldwise']['p_exact']:.4f}    ·    HLA sign P = {other:.5f}",
    )
    f = Layout(
        fig, "F", (244, 320, 502, 468), "Cross-Reactivity and Specificity Switches"
    )
    cycles = read_json(RESULTS / "tier1_iedb_cognate_cycles.json")
    pool = cycles["pooled"]
    corner_key(f, 3, 19, False, TEAL, f"All-cognate ({pool['same_hla_c4']:,})")
    corner_key(f, 124, 19, True, BLUE, f"Switches ({pool['same_hla_discordant_n']:,})")
    f.note(0, 37, f"Same-HLA IEDB tetrads · cognate cycle rank {pool['cycle_rank']}")
    iqrs = iedb_intervals(cycles)
    maximum = (
        3 * int(np.ceil(max(hi for pair in iqrs.values() for _, hi in pair) / 3))
        if iqrs
        else 12
    )
    ax = forest(
        f,
        ["Pooled", "Class I", "Class II"],
        (0, maximum),
        list(range(0, maximum + 1, 3)),
        "Median |ΔΔPAE| (Å)" + (" and IQR" if iqrs else ""),
        left=39,
        top=50,
        right=f.w - 9,
    )
    for i, k in enumerate(["pooled", "IEDB_I", "IEDB_II"]):
        a, b = (
            cycles[k][name]
            for name in ["same_hla_cognate_median_abs", "discordant_median_abs"]
        )
        ax.plot([a, b], [i - 0.12, i + 0.12], color=LIGHT, lw=0.8)
        for j, (val, color, marker) in enumerate([(a, TEAL, "o"), (b, BLUE, "s")]):
            y = i + (j - 0.5) * 0.24
            if iqrs:
                interval(ax, *iqrs[k][j], y, color)
            point(ax, val, y, color, marker)
            if i == 0:
                ax.annotate(
                    f"{val:.2f}",
                    (val, y),
                    xytext=(0, 5),
                    ha="center",
                    textcoords="offset points",
                    color=color,
                    fontsize=7,
                )
    return fig


PAE = "negative_mean_pae"
IPTM = "af3_iptm"
CC = "n_sc_nonpolar_respairs_cc45"
HB = "n_hbond_respairs_da35_strict"
HYDRO = "seq_hydro_prod"
RAW_MODELS = [
    (PAE, TEAL, "o", "top"),
    (IPTM, TEAL, "s", "top"),
    (CC, ORANGE, "D", "medoid"),
    (HYDRO, SLATE, "^", "top"),
]
OOF_COHORTS = [
    ("wang_cd69", "all", "medoid", "Wang CD69"),
    ("yang_cd69_binary", "all", "top", "Yang CD69"),
    ("yeast_v2_non_c5_153_refit", "all", "top", "Yeast, non-19.2C5"),
    ("yeast_v2", "all_448", "top", "Yeast, all"),
]


def raw_tetrads(frame, subset):
    return frame[(frame.design == "tetrad") & (frame.subset == subset)].set_index(
        ["selection", "feature"]
    )


def trap_estimates(raw, summary):
    """Prefer the same signed, symmetrized AUROC used by the other cohorts.

    Early deposits may contain corner results only. A crossed sign-accuracy
    estimate is usable as a distinctly labelled fallback, never as an AUROC.
    """
    combined = pd.concat([raw, summary], ignore_index=True)
    if "n" not in combined:
        return "AUROC", {}, None
    # Older summaries lack a status, and legacy sign-accuracy estimates are
    # marked cluster_sensitivity by the current producer.
    status = combined.get("status", pd.Series(index=combined.index, dtype=object))
    positive = combined[
        (combined.n > 0)
        & (status.isna() | status.isin(["observed", "cluster_sensitivity"]))
    ]
    positive = positive[positive.subset == "all"].set_index(["selection", "feature"])
    shown = [(sel, feature) for feature, _, _, sel in RAW_MODELS]
    positive = positive[positive.index.isin(shown)]
    accuracy_ci = ["estimate", "cluster_ci_lo", "cluster_ci_hi"]
    for design, name, columns in [
        (
            "tetrad",
            "AUROC",
            ["sym_auroc", "sym_auroc_two_way_lo", "sym_auroc_two_way_hi"],
        ),
        ("crossed", "sign accuracy", accuracy_ci),
        ("receptor", "receptor accuracy", accuracy_ci),
    ]:
        rows = positive[positive.design == design].dropna(subset=[columns[0]])
        if design != "tetrad":
            rows = rows[rows.estimand == "sign_accuracy"]
        if not rows.empty:
            rows = rows[~rows.index.duplicated()]
            estimates = {
                feature: tuple(row[columns]) for (_, feature), row in rows.iterrows()
            }
            return name, estimates, int(rows.n.iloc[0])
    return "AUROC", {}, None


def primary_trap_estimates():
    stems = [
        "tier2_trap_a0201_primary60_" + suffix for suffix in ("raw_summary", "summary")
    ]
    available = [stem for stem in stems if (RESULTS / (stem + ".csv")).is_file()]
    if available:
        primary = pd.concat([table(stem) for stem in available], ignore_index=True)
        return trap_estimates(primary, pd.DataFrame())
    return trap_estimates(
        table("tier2_trap_a0201_raw_summary"), table("tier2_trap_a0201_summary")
    )


def raw_panels(fig):
    wang = table("tier2_wang_cd69_raw_summary")
    yeast = table("tier2_yeast_v2_raw_summary")
    yang = table("tier2_yang_cd69_raw_summary")
    a = Layout(fig, "A", (8, 8, 250, 156), "Wang CD69 Four-Corner Contrasts")
    a.legend(
        20,
        [
            ("Top", BLUE, "o", False),
            ("Medoid", TEAL, "D", True),
            ("Mean of 5", ORANGE, "+", False),
        ],
    )
    tref = wang.query("design=='corner' & feature==@PAE & selection=='top'").iloc[0]
    a.note(
        0,
        32,
        f"40 tetrads · single-corner −PAE {tref.auroc:.3f} ({int(tref.n)} corners, dotted)",
    )
    features = [
        ("interface_iptm", "Interface ipTM"),
        (PAE, "−PAE"),
        (IPTM, "ipTM"),
        (CC, "Nonpolar C–C <4.5 Å"),
        (HB, "Strict H-bonds <3.5 Å"),
        (HYDRO, "Hydrophobicity"),
        ("seq_mw_prod", "Residue mass"),
        ("seq_charge_prod", "Charge"),
    ]
    ax = forest(
        a,
        [label for _, label in features],
        (0.35, 1.02),
        [0.35, 0.5, 0.75, 1],
        "Symmetrized AUROC",
        left=86,
        top=41,
        ref=0.5,
    )
    ax.axvline(tref.auroc, color=SLATE, ls=":", lw=0.85)
    wt = raw_tetrads(wang, "all")
    for i, (k, _) in enumerate(features):
        top = wt.loc[("top", k), "sym_auroc"]
        if i < 5:
            med = wt.loc[("medoid", k), "sym_auroc"]
            ax.plot([top, med], [i - 0.12, i + 0.12], lw=0.8, color=LIGHT)
            point(ax, med, i + 0.12, TEAL, "D", True, ms=3.6)
        point(ax, top, i - 0.12 if i < 5 else i, BLUE)
        if k == CC:
            point(ax, wt.loc[("mean5", k), "sym_auroc"], i, ORANGE, "+", ms=4.5)
    b = Layout(fig, "B", (262, 8, 502, 156), "Four-Corner Contrasts Across Cohorts")
    b.legend(
        19,
        [
            ("−PAE", TEAL, "o", False),
            ("ipTM", TEAL, "s", True),
            ("C–C (medoid)", ORANGE, "D", False),
            ("Hydro.", SLATE, "^", False),
        ],
    )
    orient = read_json(RESULTS / "tier2_yeast_v2_regime_mechanism.json")[
        "orientation_counts"
    ]
    pos, neg = sorted(orient, key=lambda r: r["has_c5"])
    b.note(
        0,
        32,
        f"Hydro. sign · 19.2C5 {neg['hydro_negative']}/{neg['hydro_negative'] + neg['hydro_positive']} −   ·   other {pos['hydro_positive']}/{pos['hydro_negative'] + pos['hydro_positive']} +",
    )
    label, trap, trap_n = primary_trap_estimates()
    cohorts = [
        (wang, "all", "Wang CD69"),
        (yeast, "non_c5_153", "Non-19.2C5 yeast"),
        (yeast, "all_448", "All yeast"),
        (yang, "all4", "Yang CD69"),
    ]
    data = [raw_tetrads(frame, subset) for frame, subset, _ in cohorts]
    labels = [
        f"{s} ({int(d.loc[('top', PAE), 'n'])})" for (_, _, s), d in zip(cohorts, data)
    ]
    if trap:
        count = f"{trap_n} TCRs" if label == "receptor accuracy" else str(trap_n)
        labels.append(f"A*02:01 VDJdb ({count})")
    ax = forest(
        b,
        labels,
        (0, 1),
        [0, 0.25, 0.5, 0.75, 1],
        "Symmetrized AUROC"
        if label == "AUROC" or not trap
        else f"AUROC · VDJdb {label}",
        left=91,
        top=43,
        ref=0.5,
    )
    for i, (feat, color, m, sel) in enumerate(RAW_MODELS):
        for y, d in enumerate(data):
            point(
                ax,
                d.loc[(sel, feat), "sym_auroc"],
                y + (-0.15, 0.15, -0.15, 0.15)[i],
                color,
                m,
                m == "s",
                ms=3.9,
            )
        if feat in trap:
            val, lo, hi = trap[feat]
            y = len(data) + (i - 1.5) * 0.18
            interval(ax, lo, hi, y, color, 0.7)
            point(ax, val, y, color, m, m == "s")


def supervised_panels(fig):
    c = Layout(fig, "C", (8, 166, 250, 320), "Out-of-Fold Recognition")
    c.legend(
        19,
        [
            ("seq3", SLATE, "o", True),
            ("+global3", TEAL, "o", False),
            ("+F", ORANGE, "s", False),
            ("+local3", BLUE, "^", True),
            ("Wang top +global3", TEAL, "x", False),
        ],
    )
    data = [
        table("tier2_" + k + "_summary")
        .set_index(["subset", "selection", "scheme", "model"])
        .sort_index()
        for k, _, _, _ in OOF_COHORTS
    ]
    yang_n = data[1].loc[("all", "top"), "n"]
    c.note(
        0,
        31,
        f"Wang medoid · others top · Yang ({yang_n['both', 'seq3']} two-way, "
        f"{yang_n['motif', 'seq3']} motif)",
    )
    for j, (scheme, title) in enumerate([("both", "Two-way"), ("motif", "Motif")]):
        start, end = [(80, 150), (166, 236)][j]
        c.note((start + end) / 2, 44, title, ha="center", weight="bold")
        labels = ["Wang (40)", "Yang CD69", "Non-19.2C5 (153)", "All yeast (448)"]
        ax = forest(
            c,
            labels if j == 0 else [""] * 4,
            (0.2, 0.92),
            [0.2, 0.5, 0.9],
            "OOF AUROC",
            left=start,
            right=end,
            top=52,
            ref=0.5,
        )
        for i, ((_, subset, sel, _), d) in enumerate(zip(OOF_COHORTS, data)):
            s = d.loc[(subset, sel, scheme), "sym_auroc"]
            shown = s.loc[["seq3", "seq+global3", "seq+F"]]
            stem(ax, shown.min(), shown.max(), i)
            point(ax, s["seq3"], i, SLATE, hollow=True)
            point(ax, s["seq+global3"], i - 0.12, TEAL)
            point(ax, s["seq+F"], i + 0.12, ORANGE, "s", ms=3.7)
            if i == 3 and scheme == "both":
                point(ax, s["seq+local3"], i, BLUE, "^", True)
            if i == 0 and scheme == "both":
                point(
                    ax,
                    d.loc[(subset, "top", scheme, "seq+global3"), "sym_auroc"],
                    i,
                    TEAL,
                    "x",
                )
    d = Layout(fig, "D", (262, 166, 502, 320), "Paired Log-Score Gain Over seq3")
    colors = [
        ("seq+global3", TEAL, "o"),
        ("seq+local3", BLUE, "^"),
        ("seq+F", ORANGE, "s"),
    ]
    d.legend(20, [(k, c, m, False) for k, c, m in colors])
    specs = [
        (0, "both", "medoid", "Wang · medoid"),
        (0, "both", "top", "Wang · top"),
        (1, "both", "top", "Yang · top"),
        (2, "both", "top", "Non-19.2C5"),
        (2, "motif", "top", "Non-19.2C5 · motif"),
        (3, "both", "top", "All yeast"),
        (3, "motif", "top", "All yeast · motif"),
    ]
    d.note(0, 33, "Two-way holdout unless marked motif · cluster 95% CI")
    ax = forest(
        d,
        [s[-1] for s in specs],
        (-2.2, 4.2),
        [-2, -1, 0, 1, 2, 3, 4],
        "Δbits per tetrad",
        left=82,
        top=42,
        ref=0,
    )
    ax.tick_params(axis="y", pad=6)
    contrasts = [
        table("tier2_" + k + "_model_contrasts")
        .query("baseline=='seq3'")
        .set_index(["subset", "scheme", "selection", "full"])
        for k, _, _, _ in OOF_COHORTS
    ]
    for i, (idx, scheme, sel, _) in enumerate(specs):
        for j, (model, col, m) in enumerate(colors):
            r = contrasts[idx].loc[(OOF_COHORTS[idx][1], scheme, sel, model)]
            y = i + (j - 1) * 0.24
            interval(ax, r.two_way_lo, r.two_way_hi, y, col, 0.7)
            point(ax, r.delta_bits, y, col, m, ms=3.1)


def continuous_rmse(frame):
    obs = frame.loc[
        frame.record == "oof", ["scheme", "selection", "model", "observed", "predicted"]
    ].copy()
    if not np.isfinite(obs[["observed", "predicted"]]).all().all():
        raise ValueError("Nonfinite Yang OOF observation or prediction")
    obs["squared_error"] = (obs.observed - obs.predicted) ** 2
    grouped = obs.groupby(["scheme", "selection", "model"]).squared_error
    return pd.DataFrame({"rmse": np.sqrt(grouped.mean()), "n": grouped.size()})


def pooling_panel(p):
    data = (
        table("tier2_k10_sample_pooling")
        .query("record=='model' & scheme=='motif'")
        .set_index(["selection", "model"])
    )
    subsets = table("tier2_k10_364_subsets").query("scheme=='motif'")
    cols = ["top", "medoid", "mean5", "probability625"]
    q = (
        subsets.groupby("selection")
        .bits.quantile([0.25, 0.5, 0.75])
        .unstack()
        .loc[cols]
    )
    p.legend(
        19,
        [
            ("seq3", SLATE, "o", True),
            ("global3", TEAL, "o", False),
            ("local3", BLUE, "s", False),
        ],
    )
    p.note(
        0,
        31,
        f"{len(subsets[subsets.selection == 'top'])} 3-feature contact subsets · median bar & IQR box",
    )
    ax = p.inset(32, 43, p.w - 4, 124)
    ax.set(xlim=(-0.35, 3.45), ylim=(-1.60, 1.15), yticks=[-1.5, -1, -0.5, 0, 0.5, 1])
    ax.set_xticks(range(4), ["Top", "Medoid", "5-sample mean", "625-comb. pool"])
    ax.tick_params(labelsize=7, pad=2)
    ax.grid(axis="y", color=GUIDE, lw=0.4)
    ax.set_axisbelow(True)
    ax.axhline(0, color=SLATE, lw=0.65, ls="--")
    for i, sel in enumerate(cols):
        lo, median, hi = q.loc[sel]
        ax.add_patch(
            Rectangle((i - 0.22, lo), 0.44, hi - lo, fc="#DFE6EC", ec=LIGHT, lw=0.6)
        )
        ax.plot([i - 0.22, i + 0.22], [median, median], color=INK, lw=1)
    for k, color, m, offset in [
        ("seq3", SLATE, "o", -0.13),
        ("global3", TEAL, "o", 0),
        ("local3", BLUE, "s", 0.13),
    ]:
        xs = np.arange(len(cols)) + offset
        vals = np.array([data.loc[(sel, k), "bits"] for sel in cols])
        below = vals < ax.get_ylim()[0]
        ax.plot(
            xs,
            np.where(below, np.nan, vals),
            color=color,
            lw=0.75,
            marker=m,
            ms=3.8,
            mfc=WHITE if k == "seq3" else color,
        )
        for x, loss in zip(xs[below], vals[below]):
            point(ax, x, -1.56, color, "v", ms=4)
            ax.annotate(
                f"{loss:.2f}".replace("-", "−"),
                (x, -1.56),
                xytext=(5, 4),
                textcoords="offset points",
                color=color,
                fontsize=7,
            )
    p.text(4, 83, "OOF bits/tetrad", 7, rotation=90, ha="center")


def figure_three():
    fig = canvas(484)
    raw_panels(fig)
    supervised_panels(fig)
    e = Layout(fig, "E", (8, 330, 232, 476), "Quantitative Yang CD69 Activation")
    frame = continuous_rmse(table("tier2_yang_cd69_all4_continuous_oof"))
    zero = frame.loc[("motif", "top", "zero")]
    e.note(0, 20, f"{int(zero.n):,} tetrads · zero prediction {zero.rmse:.1f} pp")
    models = ["seq3", "seq+global3", "seq+local3", "seq+F"]
    for j, (scheme, title, limits, ticks) in enumerate(
        [
            ("both", "Two-way", (0, 140), [0, 45, 90, 135]),
            ("motif", "Motif", (16, 20), [16, 18, 20]),
        ]
    ):
        start, end = [(53, 116), (144, 216)][j]
        e.note((start + end) / 2, 35, title, ha="center", weight="bold")
        ax = forest(
            e,
            models if j == 0 else [""] * 4,
            limits,
            ticks,
            "RMSE (pp)",
            left=start,
            right=end,
            top=47,
            ref=zero.rmse,
        )
        for i, (m, col) in enumerate(zip(models, [SLATE, TEAL, BLUE, ORANGE])):
            rmse = frame.loc[(scheme, "top", m), "rmse"]
            stem(ax, zero.rmse, rmse, i)
            point(ax, rmse, i, col, "s" if m == "seq+F" else "o", m == "seq3")
            if scheme == "both" and m == "seq+F":
                ax.annotate(
                    f"{rmse:.1f}",
                    (rmse, i),
                    xytext=(-3, 5),
                    ha="right",
                    textcoords="offset points",
                    color=col,
                    fontsize=7,
                )
    pooling_panel(
        Layout(fig, "F", (244, 330, 502, 476), "Diffusion Sample Pooling (48 Tetrads)")
    )
    return fig


def cycle_geometry(p, counts):
    p.note(0, 20, f"Shared wild-type corner · {sum(counts)}/46 complete cycles")
    # A second cycle (faint) joins the primary square at the same WT.
    for xx, yy in [
        ([22, 8, 5, 19, 22], [44, 49, 64, 59, 44]),
        ([22, 79, 79, 22, 22], [44, 44, 80, 80, 44]),
    ]:
        p.art.plot(xx, yy, color=GRAY, lw=1, marker="o", ms=3, mfc=WHITE)
    for x, y, lab, dy in [
        (22, 44, "WT", -9),
        (79, 44, "Single 1", -9),
        (22, 80, "Single 2", 10),
        (79, 80, "Double", 10),
    ]:
        point(p.art, x, y, BLUE if lab == "WT" else TEAL, hollow=lab != "WT", ms=6.2)
        p.note(x, y + dy, lab, ha="center", color=INK)
    p.text(106, 51, "ΔΔΔG = C(ΔG)", 8, weight="bold")
    p.note(106, 65, "Double − single 1")
    p.note(106, 77, "− single 2 + WT")
    for i, (name, observed, total) in enumerate(
        zip(["ATLAS · TCR–peptide", "SKEMPI · TCR–MHC"], counts, [27, 19])
    ):
        y = 110 + 16 * i
        p.note(0, y, name)
        p.art.add_patch(Rectangle((88, y - 2.5), 76, 5, fc=GUIDE, ec="none"))
        p.art.add_patch(
            Rectangle(
                (88, y - 2.5), 76 * observed / total, 5, fc=[BLUE, ORANGE][i], ec="none"
            )
        )
        p.note(173, y, f"{observed}/{total}", weight="bold")


def shared_wt_panels(fig):
    data = [table("tier3_" + k + "_shared_wt_v2") for k in ["atlas27", "skempi19"]]
    counts = [d.loc[d.record == "coupling", "cycle"].nunique() for d in data]
    cycle_geometry(
        Layout(fig, "A", (8, 8, 224, 152), "Double-Mutant Cycle Coverage"), counts
    )
    b = Layout(fig, "B", (236, 8, 502, 152), "Shared-WT Permutation Associations")
    rows = [
        ("c_af3_iptm", "ipTM"),
        ("c_af3_ptm", "pTM"),
        ("c_af3_ranking_score", "Ranking score"),
        ("c_" + HB, "H-bonds <3.5 Å"),
        ("c_" + CC, "Nonpolar C–C <4.5 Å"),
        ("c_tcr_mhc_n_res_pairs_45", "TCR–MHC pairs <4.5 Å"),
        ("c_tcr_mhc_mean_pae", "TCR–MHC PAE"),
    ]
    data = [
        d.query(
            "record=='association' & selection=='top' & statistic=='signed'"
        ).set_index("feature")
        for d in data
    ]
    b.legend(
        32,
        [
            (f"ATLAS ({counts[0]})", BLUE, "o", False),
            (f"SKEMPI ({counts[1]})", ORANGE, "s", False),
        ],
    )
    atlas_n, skempi_n = [int(d.assignments.iloc[0]) for d in data]
    b.note(
        0, 20, f"Top-ranked · {atlas_n:,} ATLAS & {skempi_n} SKEMPI exact assignments"
    )
    ax = forest(
        b,
        [s for _, s in rows],
        (-1, 1),
        [-1, 0, 1],
        "Signed Spearman ρ",
        left=88,
        right=173,
        top=49,
        ref=0,
    )
    b.note(221, 32, "Max-|ρ| P", ha="center", weight="bold")
    for j, (d, col, m, short, x) in enumerate(
        zip(data, [BLUE, ORANGE], ["o", "s"], ["ATLAS", "SKEMPI"], [202, 244])
    ):
        b.note(x, 43, short, ha="center", color=col)
        for i, (key, _) in enumerate(rows):
            y = 49 + (i + 0.6) * (b.h - 26 - 49) / (len(rows) + 0.2)
            if key not in d.index:
                b.note(x, y, "—", ha="center", color=GRAY)
                continue
            r = d.loc[key]
            dy = i + (j - 0.5) * 0.30
            interval(ax, r.measurement_lo, r.measurement_hi, dy, col, 0.9)
            point(ax, r.rho, dy, col, m, ms=3.5)
            b.note(x, y, f"{r.p_max_abs_r:.2f}", ha="center", color=col)


def energy_panels(fig, bio):
    c = Layout(fig, "C", (8, 162, 248, 310), "Out-of-Family Coupling Error")
    rows = table("tier3_combined46_oof_v2").query(
        "scheme=='family' & selection=='top' & record=='oof'"
    )
    systems = (
        table("tier3_combined46_oof_summary_v2")
        .query("scheme=='system' & selection=='top'")
        .set_index("model")
        .rmse
    )
    c.note(0, 19, f"{rows.holdout.nunique()} families (A6/A6-c134/B7-Tax grouped) ·")
    c.note(
        0,
        30,
        f"system holdout: {systems['training_mean']:.2f} mean vs {systems['seq+local']:.2f} seq+local",
    )
    c.legend(
        42,
        [
            ("Cycle |error|", GRAY, ".", False),
            ("Family RMSE", SLATE, "s", True),
            ("Pooled RMSE", BLUE, "D", False),
        ],
    )
    ax = forest(
        c,
        ["Zero", "Training mean", "seq3", "seq+local"],
        (0.0, 4.0),
        [0, 1, 2, 3, 4],
        "Held-out error (kcal/mol)",
        ticklabels=["0.0", "1.0", "2.0", "3.0", "4.0"],
        left=58,
        top=55,
    )
    for i, m in enumerate(["zero", "training_mean", "seq3", "seq+local"]):
        block = rows[rows.model == m]
        err = (block.measured - block.prediction).abs()
        jitter = np.random.default_rng(31).uniform(-0.21, 0.21, len(err))
        ax.scatter(err, i + jitter, s=6, fc=GRAY, ec="none", alpha=0.65, clip_on=False)
        point(
            ax,
            block.groupby("holdout").rmse_holdout.first(),
            i + 0.23,
            SLATE,
            "s",
            True,
            ms=3,
        )
        point(ax, np.sqrt(np.mean(err**2)), i, BLUE, "D", ms=5)
    d = Layout(fig, "D", (260, 162, 502, 310), "Burial and Cross-Interface Epistasis")
    summ = bio["skempi_summary"]
    d.note(
        0,
        21,
        f"{summ['single_obs_n']} single mutants · core/surface {summ['cor_median_abs_ddg'] / summ['sur_median_abs_ddg']:.1f}×",
    )
    d.note(0, 33, "Core vs. surface: PDB-cluster P = 2.21×10⁻⁶")
    d.note(60, 47, "Single mutants · median & IQR", ha="center", weight="bold")
    d.note(183, 47, "Double mutants", ha="center", weight="bold")
    ax = forest(
        d,
        ["Core", "Support", "Rim", "Interior", "Surface"],
        (0, 1.75),
        [0, 0.8, 1.6],
        "|ΔΔG| (kcal/mol)",
        left=33,
        right=106,
        top=55,
    )
    for i, k in enumerate(["COR", "SUP", "RIM", "INT", "SUR"]):
        r = bio["skempi_locations"][k]
        interval(ax, r["q25"], r["q75"], i, TEAL)
        point(ax, r["median"], i, TEAL)
    ax = forest(
        d,
        ["Pooled", "Matched"],
        (0, 0.8),
        [0, 0.4, 0.8],
        "|ΔΔΔG| (kcal/mol)",
        left=157,
        right=237,
        top=70,
    )
    d.legend(61, [("Cross", BLUE, "o", False), ("Within", SLATE, "s", True)], x=129)
    for i, (a, b) in enumerate(
        [
            (summ["cross_2mut_median_abs_dddg"], summ["within_2mut_median_abs_dddg"]),
            (summ["matched"]["cross_median"], summ["matched"]["within_median"]),
        ]
    ):
        stem(ax, a, b, i)
        point(ax, a, i, BLUE)
        point(ax, b, i, SLATE, "s", True)


def figure_four():
    fig = canvas(476)
    bio = read_json(FIGURES / "fig345_data.json")["fig4_biophysics"]
    shared_wt_panels(fig)
    energy_panels(fig, bio)
    e = Layout(fig, "E", (8, 320, 244, 468), "Crystal Contacts and MD Occupancy")
    dyn = pd.read_csv(
        ROOT / "results" / "adjudication" / "dynatph_crystal_vs_md.csv"
    ).dropna(subset=["cryst_res_pairs_45_b", "md_contact_sum"])
    ds = bio["dynatph_crystal_summary"]
    e.note(0, 21, f"DynaTPH · {len(dyn)} complexes · final 10 ns")
    ax = e.inset(32, 33, 228, 122)
    ax.scatter(
        dyn.cryst_res_pairs_45_b,
        dyn.md_contact_sum,
        s=9,
        color=BLUE,
        edgecolor="none",
        alpha=0.55,
    )
    ax.set(
        xlabel="Crystal CDR3β residue pairs",
        ylabel="MD occupancy sum",
        ylim=(-1.0, 25.5),
    )
    ax.text(
        0.03,
        0.92,
        f"ρ = {ds['spearman_cryst_res45_b_vs_md_sum']:+.3f}",
        transform=ax.transAxes,
        color=BLUE,
        fontsize=7.5,
        weight="bold",
    )
    ax.grid(axis="y", color=GUIDE, lw=0.4)
    ax.set_axisbelow(True)
    f = Layout(fig, "F", (256, 320, 502, 468), "Affinity in Uncrossed Complexes")
    woods = table("tier3_woods_kd_audit").set_index("subset")
    ys = [0, 1, 2, 3, 5.2, 6.2]
    labels = [
        "MD occupancy",
        "Crystal heavy atoms",
        "Crystal CDR3β",
        "Crystal CDR3α+β",
        f"All cognates ({woods.loc['overall', 'n']})",
        f"Kd ≥ 1 μM ({woods.loc['Kd_ge_1uM', 'n']})",
    ]
    ax = forest(
        f,
        labels,
        (-0.75, 0.2),
        [-0.75, -0.5, -0.25, 0, 0.2],
        "Spearman ρ with log₁₀ Kd",
        left=78,
        top=31,
        ref=0,
        ys=ys,
    )
    f.note(0, 20, f"DynaTPH ({ds['n_matched_with_kd']})", weight="bold")
    group_y = 31 + (4.3 + 0.6) * (f.h - 26 - 31) / (6.2 + 1.2)
    f.note(0, group_y, "Woods · 31−PAE", weight="bold")
    for i, k in enumerate(["md_sum", "cryst_atom45", "cryst_res45_b", "cryst_res45"]):
        point(ax, ds["spearman_" + k + "_vs_log10kd"], i, BLUE)
    for y, k, col in [(ys[-2], "overall", SLATE), (ys[-1], "Kd_ge_1uM", TEAL)]:
        r = woods.loc[k]
        interval(ax, r.lo, r.hi, y, col, 1.25)
        point(ax, r.rho, y, col, "D")
    return fig


def sham_design(p, pairs):
    counts = pairs.groupby(["post_cutoff_only", "pair_class"]).size()
    p.note(
        0,
        21,
        f"{len(pairs)} pairs · {pairs.component.nunique()} connected PDB components",
    )
    p.note(
        0,
        33,
        f"30 Sep 2021: {sum(~pairs.post_cutoff_only)} pre · {counts[True, 'peptide_mutant']} peptide / {counts[True, 'tcr_mutant']} TCR post",
    )
    _tile(p.art, 54, 46, 90, 18, COOL_ZONE)
    p.text(99, 55, "Same MSA", 7.5, weight="bold", ha="center")
    for x, label, col, face, enabled in [
        (48, "Templates ON", BLUE, COOL_ZONE, True),
        (149, "Templates OFF", ORANGE, WARM_ZONE, False),
    ]:
        _arrow(p.art, (99, 65), (x, 75), color=GRAY)
        _tile(p.art, x - 44, 76, 88, 23, face)
        _template_array(p.art, x - 34, 87, enabled)
        p.text(x + 10, 88, label, 7.1, ha="center", color=col, weight="bold")
        _arrow(p.art, (x, 100), (99, 110), color=GRAY)
    _tile(p.art, 8, 111, 182, 35, "#F1F5F7")
    p.text(99, 119, "Mode-matched 1:1 WT sham", 7.6, ha="center", weight="bold")
    p.note(99, 130, "Median of 3 pairwise WT–WT", ha="center")
    p.note(99, 140, "inter-seed distances per mode", ha="center")


def sham_panels(fig):
    pairs = table("tier4_crystal_sham_per_pair").query(
        "mode=='off' & expanded_24 & metric=='cdr3_ca_rmsd'"
    )
    sham_design(Layout(fig, "A", (8, 8, 206, 154), "Paired Three-Seed WT Sham"), pairs)
    b = Layout(fig, "B", (218, 8, 502, 154), "Pair-Matched CDR3 Movements")
    b.legend(
        20,
        [
            ("Crystal WT→mutant", INK, "D", False),
            ("AF3 OFF WT→mutant", BLUE, "o", False),
        ],
    )
    ax = b.inset(42, 33, b.w - 9, b.h - 25)
    ax.set(xscale="log", yscale="log", xlim=(0.125, 16), ylim=(0.125, 16))
    ticks = [0.125, 0.5, 2, 8, 16]
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_ticks(ticks)
        axis.set_ticklabels(["0.125", "0.5", "2", "8", "16"])
        axis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=7, pad=4)
    ax.set_xlabel("Pair-specific WT sham CDR3 RMSD (Å)", fontsize=7.3, labelpad=2)
    ax.set_ylabel("WT→mutant shift (Å)", fontsize=7.3, labelpad=1)
    ax.plot([0.125, 16], [0.125, 16], color=SLATE, ls=(0, (3, 2)), lw=0.75)
    ax.vlines(pairs.d_sham, pairs.d_cryst, pairs.d_af3, color=LIGHT, lw=0.7)
    point(ax, pairs.d_sham, pairs.d_cryst, INK, "D", ms=3.5)
    point(ax, pairs.d_sham, pairs.d_af3, BLUE, ms=3.9)
    for pdb, location in [("8YIV", (0.15, 2.2)), ("9PBG", (3.9, 11.5))]:
        r = pairs[pairs.pdb_wt == pdb].iloc[0]
        ax.annotate(
            f"{pdb}→{r.pdb_mut}",
            (r.d_sham, r.d_af3),
            xytext=location,
            textcoords="data",
            fontsize=7,
            color=BLUE,
            ha="left",
            arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6, shrinkB=2),
        )
    c = Layout(fig, "C", (8, 164, 232, 318), "Within-Pair Change From WT Sham")
    summ = (
        table("tier4_crystal_sham_summary")
        .query("subset=='all'")
        .set_index(["cohort", "mode", "metric", "contrast"])
        .sort_index()
    )
    c.legend(20, [("ON", SLATE, "o", True), ("OFF", SLATE, "o", False)], x=149)
    primary = summ.loc[("expanded_24", "off", "cdr3_ca_rmsd")]
    cr, af = primary.loc["cryst_minus_sham"], primary.loc["af3_minus_sham"]
    c.note(0, 20, f"OFF CDR3 (n={int(cr.n_pairs)}):", weight="bold")
    p_cr = f"{cr.component_exact_p:.1e}".replace("e-04", "×10⁻⁴")
    c.note(
        0,
        32,
        (
            f"crystal {cr.median_difference:+.3f} Å (P = {p_cr}) · "
            f"AF3 {af.median_difference:+.3f} Å (P = {af.component_exact_p:.3f})"
        ).replace("-", "−"),
    )
    for j, (metrics, labels, units, limits, ticks, top, bottom) in enumerate(
        [
            (
                ["cdr3_ca_rmsd", "pep_ca_rmsd"],
                ["CDR3 · crystal", "CDR3 · AF3", "Peptide · crystal", "Peptide · AF3"],
                "Å",
                (-2.5, 1.1),
                [-2, -1, 0, 1],
                42,
                89,
            ),
            (
                ["contact_jaccard_turnover"],
                ["Contacts · crystal", "Contacts · AF3"],
                "pp",
                (-50, 20),
                [-50, -25, 0, 20],
                108,
                134,
            ),
        ]
    ):
        ax = forest(
            c,
            labels,
            limits,
            ticks,
            "",
            left=76,
            top=top,
            bottom=bottom,
            right=199,
            ref=0,
        )
        c.note(214, bottom + 8, units, ha="center", weight="bold")
        for i, metric in enumerate(metrics):
            for n, (kind, col) in enumerate(
                [("cryst_minus_sham", INK), ("af3_minus_sham", BLUE)]
            ):
                for k, mode in enumerate(["on", "off"]):
                    r = summ.loc[("expanded_24", mode, metric, kind)]
                    mul = 100 if j else 1
                    y = i * 2 + n + (k - 0.5) * 0.32
                    interval(
                        ax,
                        r.component_ci_lo * mul,
                        r.component_ci_hi * mul,
                        y,
                        col,
                        0.8,
                    )
                    point(
                        ax, r.median_difference * mul, y, col, "o", mode == "on", ms=3.5
                    )


def coordinate_panels(fig):
    d = Layout(fig, "D", (244, 164, 502, 318), "CDR Coordinates Under Two Alignments")
    data = table("tier4_af3_regional_cdr123_summary").set_index(
        ["alignment", "period", "metric"]
    )
    pre, post = [data.loc[("mhc_groove", period, "mhc")] for period in ["pre", "post"]]
    d.legend(
        19,
        [
            (f"Pre ({int(pre.n)})", SLATE, "o", True),
            (f"Post ({int(post.n)})", TEAL, "o", False),
            ("TCRα", INK, "o", False),
            ("TCRβ", INK, "s", False),
        ],
    )
    excess = [
        data.loc[("tcr_v_framework", "post", f"{chain}_cdr3_minus_cdr{k}"), "value"]
        for chain in ("alpha", "beta")
        for k in (1, 2)
    ]
    d.note(
        0,
        32,
        f"Post-cutoff · CDR3 excess {min(excess):+.2f} to {max(excess):+.2f} Å · groove {post.value:.2f} Å",
    )
    parts = ["framework", "cdr1", "cdr2", "cdr3"]
    for j, (al, title, limits, ticks) in enumerate(
        [
            ("tcr_v_framework", "TCR V-framework", (0, 2.05), [0, 1, 2]),
            ("mhc_groove", "MHC groove", (0, 7), [0, 2, 4, 6]),
        ]
    ):
        left, right = [(54, 143), (163, 251)][j]
        d.note((left + right) / 2, 46, title, ha="center", weight="bold")
        ax = forest(
            d,
            ["V-framework", "CDR1", "CDR2", "CDR3"] if j == 0 else [""] * 4,
            limits,
            ticks,
            "RMSD (Å)",
            left=left,
            right=right,
            top=54,
            ref=1,
        )
        for i, region in enumerate(parts):
            for k, (chain, m) in enumerate([("alpha", "o"), ("beta", "s")]):
                for n, period in enumerate(["pre", "post"]):
                    r = data.loc[(al, period, chain + "_" + region)]
                    col = SLATE if n == 0 else (ORANGE if region == "cdr3" else TEAL)
                    y = i + (k - 0.5) * 0.48 + (n - 0.5) * 0.18
                    interval(ax, r.lo, r.hi, y, col, 0.68)
                    point(ax, r.value, y, col, m, period == "pre", ms=3.1)
    e = Layout(
        fig, "E", (8, 328, 316, 476), "Six Predictors on Common Class I Structures"
    )
    six = (
        table("tier4_six_predictors_summary")
        .query("cohort=='common_complete' & selection=='five_model_median'")
        .set_index(["predictor", "period", "metric"])
    )
    pre, post = [six.loc[("af3", p, "mean_cdr3")] for p in ["pre", "post"]]
    post_mhc = six.loc[("af3", "post", "rmsd_MHC_B2M")]
    e.legend(
        19,
        [
            (f"Pre ({int(pre.n)})", SLATE, "o", True),
            (f"Post CDR3 ({int(post.n)})", ORANGE, "o", False),
            (f"Post MHC ({int(post_mhc.n)})", TEAL, "o", False),
        ],
    )
    e.note(0, 31, "1 Jun 2023 · five-model median · <10 Å interface heavy-atom fit")
    algs = ["af3", "boltz2", "chai1", "tcrmodel2", "af23", "tfold"]
    for j, (metric, label, col, limits, ticks) in enumerate(
        [
            ("mean_cdr3", "Mean CDR3", ORANGE, (0, 11), [0, 3, 6, 9]),
            ("rmsd_MHC_B2M", "MHC–β2m", TEAL, (0, 4), [0, 1, 2, 3, 4]),
        ]
    ):
        left, right = [(49, 164), (184, 301)][j]
        e.note((left + right) / 2, 44, label, ha="center", weight="bold")
        ax = forest(
            e,
            ["AF3", "Boltz-2", "Chai-1", "TCRmodel2", "AF2.3", "tFold"]
            if j == 0
            else [""] * 6,
            limits,
            ticks,
            "RMSD (Å)",
            left=left,
            right=right,
            top=54,
        )
        for i, k in enumerate(algs):
            pre, post = (six.loc[(k, p, metric)] for p in ["pre", "post"])
            ax.plot([pre.value, post.value], [i - 0.13, i + 0.13], color=LIGHT, lw=0.85)
            for y, r, color, hollow in [
                (i - 0.13, pre, SLATE, True),
                (i + 0.13, post, col, False),
            ]:
                interval(ax, r.lo, r.hi, y, color, 0.78)
                point(ax, r.value, y, color, hollow=hollow, ms=3.9)
    f = Layout(fig, "F", (328, 328, 502, 476), "Backbone Dihedral Error")
    dih = (
        table("tier4_woods_boltz_and_dihedrals")
        .query("model=='af3' & unit=='degrees' & period=='post' & mhc_class=='I'")
        .set_index("metric", verify_integrity=True)
    )
    f.note(
        0,
        20,
        f"Woods · {int(dih.loc['tcr_1_cdr1_dihed_mean', 'n_pdb'])} post-cutoff structures",
    )
    f.legend(33, [("TCRα", INK, "o", False), ("TCRβ", INK, "s", True)])
    ax = forest(
        f,
        ["CDR1", "CDR2", "CDR3"],
        (0, 65),
        [0, 20, 40, 60],
        "Median unsigned error (°)",
        left=26,
        top=47,
    )
    for i in range(3):
        col = ORANGE if i == 2 else TEAL
        a, b = (
            dih.loc[f"tcr_{chain}_cdr{i + 1}_dihed_mean", "median"] for chain in (1, 2)
        )
        stem(ax, 0, max(a, b), i)
        point(ax, a, i - 0.14, col)
        point(ax, b, i + 0.14, col, "s", True)
        if i == 2:
            for val, offset in [(a, -9), (b, 5)]:
                ax.annotate(
                    f"{val:.1f}°",
                    (val, i),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=ORANGE,
                )


def figure_five():
    fig = canvas(484)
    sham_panels(fig)
    coordinate_panels(fig)
    return fig


def graphical_abstract():
    fig = canvas(260)
    p = Layout(fig, "", (0, 0, 510, 260))
    p.text(10, 16, "What Can a Crossed TCR–Peptide Assay Resolve?", 13, weight="bold")
    p.note(
        11,
        34,
        "Crossed assays measure recognition. Energy and coordinate controls test structural resolution.",
    )
    bounds = [(8, 125), (135, 250), (258, 377), (385, 502)]
    for i, ((left, right), color, head, sub) in enumerate(
        zip(
            bounds,
            [BLUE, TEAL, ORANGE, INK],
            [
                "Crossed Assay",
                "Recognition",
                "Fixed Scaffold",
                "Resolution Limit",
            ],
            [
                "One HLA, four corners",
                "Repertoire and CD69",
                "448 isogenic B27 yeast tetrads",
                "Energetics and coordinates",
            ],
        )
    ):
        _tile(
            p.art,
            left,
            49,
            right - left,
            200,
            ["#F2F7FC", "#F1F7F6", "#FFF8F2", "#F3F5F8"][i],
        )
        p.art.plot([left + 5, right - 5], [52, 52], color=color, lw=1.7)
        p.text(left + 5, 66, head, 8.5, weight="bold", color=color)
        p.note(left + 5, 81, sub)
        if i:
            _arrow(p.art, (bounds[i - 1][1], 151), (left - 1, 151), color=GRAY)
    crossed(p, 35, 97, 112, 153, 24, labeled=True)
    p.note(35, 174, "TCR", ha="center")
    p.note(97, 174, "pHLA", ha="center")
    for x, color, style, label in [
        (14, BLUE, "-", "+ cognate"),
        (68, ORANGE, "--", "− swapped"),
    ]:
        p.art.plot([x, x + 9], [191, 191], color=color, ls=style, lw=1)
        p.note(x + 11, 191, label, color=color)
    p.text(66, 209, "s₁₁ + s₂₂ − s₁₂ − s₂₁", 8, ha="center", weight="bold", color=BLUE)
    p.note(66, 226, "Receptor and pHLA", ha="center")
    p.note(66, 237, "baselines cancel", ha="center")

    tet = table("tier1_repertoire_tetrads").set_index(["cohort", "score"])
    wang = raw_tetrads(table("tier2_wang_cd69_raw_summary"), "all")
    yeast = raw_tetrads(table("tier2_yeast_v2_raw_summary"), "all_448")
    for x, title, rows in [
        (
            145,
            "Tetrad AUROC",
            [
                ("IMMREP23", tet.loc[("IMMREP23", "pDockQ2"), "sym_auroc"], TEAL, "o"),
                ("Wang CD69", wang.loc[("top", PAE), "sym_auroc"], TEAL, "o"),
            ],
        ),
        (
            270,
            "Yeast tetrad AUROC",
            [
                ("Hydrophobicity", yeast.loc[("top", HYDRO), "sym_auroc"], SLATE, "o"),
                (
                    "Nonpolar contacts (medoid)",
                    yeast.loc[("medoid", CC), "sym_auroc"],
                    ORANGE,
                    "D",
                ),
            ],
        ),
    ]:
        width = 95
        p.note(x - 3, 100, title, weight="bold")
        for y, (label, val, color, marker) in zip((115, 154), rows):
            p.note(x - 3, y, label)
            track = y + 21
            mid = x + width / 2
            at = x + width * val
            p.art.plot([x, x + width], [track, track], color=LIGHT, lw=1.7)
            p.art.plot([mid, mid], [track - 3, track + 3], color=SLATE, lw=0.75)
            point(p.art, at, track, color, marker, ms=4.3)
            p.note(at, y + 11, f"{val:.3f}", color=color, ha="center", weight="bold")
        for tick in (0.0, 0.5, 1.0):
            p.note(x + width * tick, 189, f"{tick:.1f}", ha="center")
    p.text(192, 212, "Cognate pairings", 7.7, ha="center", weight="bold")
    p.note(192, 227, "rank above swaps", ha="center")

    p.text(317, 212, "1D sign flips with polarity", 7.3, ha="center", weight="bold")
    p.note(317, 227, "3D packing stays above 0.50", ha="center")

    p.note(392, 100, "Soluble ΔΔΔG", weight="bold")
    data = (
        table("tier3_combined46_oof_summary_v2")
        .query("scheme=='family' & selection=='top'")
        .set_index("model")
    )

    for y, m, label in [
        (117, "training_mean", "Training mean"),
        (132, "seq+local", "seq+local"),
    ]:
        p.note(393, y, label)
        p.note(
            496, y, f"{data.loc[m, 'rmse']:.2f}", ha="right", color=INK, weight="bold"
        )
    p.note(393, 147, "Out-of-family RMSE (kcal/mol)")
    p.art.plot([392, 496], [160, 160], color=LIGHT, lw=0.7)
    p.note(392, 173, "Post-cutoff CDR3 RMSD", weight="bold")
    six = table("tier4_six_predictors_summary").query(
        "metric=='mean_cdr3' & selection=='five_model_median' & cohort=='common_complete' & period=='post'"
    )
    placed = []
    for val in sorted(six.value):
        x = 393 + 100 * val / 8
        close = {lane for previous, lane in placed if x - previous < 4.6}
        lane = next(k for k in range(len(six)) if k not in close)
        placed.append((x, lane))
        point(p.art, x, 192 - 4.5 * lane, ORANGE, ms=3.6)
    p.art.plot([393, 493], [197, 197], color=GRAY, lw=0.65)
    p.note(393, 207, "0", ha="center")
    p.note(493, 207, "8 Å", ha="center")
    p.text(444, 225, "Six predictors", 7.7, ha="center", weight="bold")
    p.note(444, 238, "Å-scale loop errors", ha="center")
    return fig


def workflow_design(p):
    _tile(p.art, 0.5, 20, 117, 195, WHITE, GUIDE)
    _tile(p.art, 122, 20, 119.5, 195, WHITE, GUIDE)
    p.text(8, 33, "Docked complex", 8, weight="bold")
    p.text(130, 33, "Crossed 2×2", 8, weight="bold")

    # The receptor ends at y=121 and the pHLA begins at y=126.
    upright_icon(p, "tcr", "blue", 30, 90, 62)
    upright_icon(p, "phla", "blue", 31, 152, 52)
    p.text(30, 50, "TCR α/β", 7.5, ha="center")
    p.text(31, 190, "pHLA", 7.5, ha="center")

    p.art.plot([49, 56, 62], [116, 99, 99], color=SLATE, lw=0.7, zorder=4)
    point(p.art, 49, 116, SLATE, ms=1.8)
    p.note(59, 67, "CDR1/2 ↔ HLA", color=INK)
    p.note(59, 80, "Scaffold offset")
    p.text(59, 91, "aᵣ + φ", 7.5)
    p.art.plot([37, 54, 61, 66], [123, 123, 135, 135], color=TEAL, lw=0.7, zorder=4)
    point(p.art, 37, 123, TEAL, ms=1.8)
    p.note(58, 146, "CDR3 ↔ peptide", color=INK)
    p.note(58, 159, "Specificity τᵣₚ", color=TEAL)

    center = 182
    p.note(center, 52, "Shared HLA h₀", ha="center")
    crossed(p, 156, 208, 78, 130, 21)
    for x, label, color, style in (
        (130, "Cognate", BLUE, "-"),
        (184, "Swapped", ORANGE, (0, (3, 2))),
    ):
        p.art.plot([x, x + 8], [153, 153], color=color, lw=1, ls=style)
        p.note(x + 11, 153, label)
    _tile(p.art, 123.5, 171, 116.5, 37, COOL_ZONE, radius=7)
    p.text(center, 182, "C(s) = s₁₁ + s₂₂ − s₁₂ − s₂₁", 7.5, ha="center", weight="bold")
    p.note(center, 197, "Partner & HLA baselines cancel", ha="center", color=BLUE)


def workflow_folding(p):
    center = p.w / 2
    _tile(p.art, 0.5, 20, p.w - 1, 55, mpl.colors.to_rgba(GUIDE, 0.4), GUIDE)
    p.text(center, 33, "Controlled 5-chain inputs", 8.5, weight="bold", ha="center")
    p.text(center, 51, "Cached single-chain MSAs · Templates ON / OFF", ha="center")
    p.text(center, 64, "5 samples + 3 WT seeds", ha="center")
    _arrow(p.art, (center, 77), (center, 90), SLATE)

    _tile(p.art, 0.5, 93, p.w - 1, 43, COOL_ZONE, LIGHT)
    p.text(
        center,
        106,
        "Ternary structure prediction",
        8.5,
        weight="bold",
        ha="center",
        color=BLUE,
    )
    p.text(center, 123, "AlphaFold 3 (v3.0.3) + 5 comparator models", ha="center")

    readouts = [
        ("Global", "−PAE, ipTM", "pDockQ2", TEAL),
        ("Local 3D", "H-bonds <3.5 Å", "C–C <4.5 Å", ORANGE),
        ("Coordinates", "CDR3 RMSD", "vs 3-seed WT", BLUE),
    ]
    card_width, gap = 76, 6.5
    p.art.plot([center, center], [136, 147], color=SLATE, lw=0.7)
    stem(p.art, center - card_width - gap, center + card_width + gap, 147, SLATE, 0.7)
    for i, (title, first, second, color) in enumerate(readouts):
        x = 0.5 + i * (card_width + gap)
        cx = x + card_width / 2
        _arrow(p.art, (cx, 147), (cx, 157), SLATE)
        _tile(p.art, x, 160, card_width, 55, WHITE, GUIDE)
        p.art.plot([x + 4, x + card_width - 4], [161.5, 161.5], color=color, lw=2)
        p.text(cx, 175, title, 8.3, weight="bold", ha="center")
        p.text(cx, 192, first, ha="center")
        p.text(cx, 205, second, ha="center")


def workflow_tiers(p):
    tiers = [
        (
            BLUE,
            "Repertoire networks",
            "153,711 same-HLA tetrads · 4,955 cross-reactive",
        ),
        (
            TEAL,
            "Fixed-HLA cellular & yeast",
            "CD69 (40, 74) · B27 yeast (448) · A*02 swaps (900)",
        ),
        (ORANGE, "Soluble thermodynamics", "46 ΔΔΔG cycles (ATLAS/SKEMPI) · 197 MD"),
        (
            SLATE,
            "Crystallographic controls",
            "24 WT–mutant pairs × 3-seed sham · 269 PDBs",
        ),
    ]
    for tier, (color, title, summary) in enumerate(tiers, start=1):
        y = 20 + (tier - 1) * 46
        _tile(p.art, 0.5, y, p.w - 1, 39, WHITE, GUIDE)
        _tile(p.art, 8, y + 9, 20, 21, color, radius=8)
        p.text(18, y + 19.5, str(tier), 9, ha="center", color=WHITE, weight="bold")
        p.text(36, y + 12, title, 8.3, weight="bold")
        p.text(36, y + 27, summary, 7.4)


def workflow_regimes(p):
    regimes = [
        (
            "Partner & cross-reactivity triage",
            "Strong",
            TEAL,
            COOL_ZONE,
            "Crossed −PAE/ipTM AUROC 0.76–0.96",
            "Cross-reactive |ΔΔPAE|: 2.7 vs 7.3 Å",
        ),
        (
            "Polarity-variant peptide screens",
            "Conditional",
            BLUE,
            COOL_ZONE,
            "3D C–C <4.5 Å resists 1D flip (0.72–0.78)",
            "Compact features beat large models",
        ),
        (
            "Mutational ΔΔΔG & loop shifts",
            "Limit",
            ORANGE,
            WARM_ZONE,
            "Static ΔΔΔG near mean (1.06 vs 1.07)",
            "CDR3 error 2.7–7.0 Å; WT jitter +0.76 Å",
        ),
    ]
    for i, (title, status, color, tint, first, second) in enumerate(regimes):
        y = 20 + i * 61
        _tile(p.art, 0.5, y, p.w - 1, 55, WHITE, GUIDE)
        p.text(9, y + 13, title, 8.3, weight="bold")
        _tile(p.art, p.w - 63, y + 5, 55, 16, tint, color, radius=8)
        p.text(p.w - 35.5, y + 13, status, 7.2, ha="center", color=color, weight="bold")
        p.text(9, y + 31, first)
        p.text(9, y + 44, second)


def figure_workflow():
    fig = canvas(440)
    workflow_design(
        Layout(fig, "A", (8, 8, 250, 224), "Scaffold Baseline and Crossed Design")
    )
    workflow_folding(
        Layout(fig, "B", (260, 8, 502, 224), "AlphaFold 3 Folding and Readouts")
    )
    workflow_tiers(Layout(fig, "C", (8, 234, 250, 432), "Four-Tier Resolution Ladder"))
    workflow_regimes(
        Layout(fig, "D", (260, 234, 502, 432), "Diagnostic Regimes for TCR Engineering")
    )
    return fig


BUILDERS = {
    "fig1_identifiability_concept": figure_one,
    "fig2_repertoire_cycles": figure_two,
    "fig3_wang_b27_gain": figure_three,
    "fig4_biophysical_cycles": figure_four,
    "fig5_template_ablation": figure_five,
    "graphical_abstract": graphical_abstract,
    "fig_crossed_workflow": figure_workflow,
}


def check_pdf(content, width, height, floor):
    """Inspect the actual vector page before replacing a manuscript asset."""
    with fitz.open(stream=content, filetype="pdf") as doc:
        page = doc[0]
        if (
            len(doc) != 1
            or tuple(page.rect) != (0, 0, width, height)
            or not page.get_drawings()
        ):
            raise ValueError("Unexpected page geometry or missing vector artwork")
        fonts = page.get_fonts()
        if not fonts or any(
            font[1:3] != ("ttf", "Type0") or not doc.extract_font(font[0])[3]
            for font in fonts
        ):
            raise ValueError("Expected embedded CID TrueType fonts")
        blocks = page.get_text(
            "dict", flags=fitz.TEXTFLAGS_TEXT, clip=fitz.INFINITE_RECT()
        )["blocks"]
        boxes = []
        for block in blocks:
            for line in block["lines"]:
                for span in line["spans"]:
                    label = span["text"]
                    if not label.strip():
                        continue
                    rect = fitz.Rect(span["bbox"])
                    if span["size"] < floor or rect not in page.rect or "->" in label:
                        raise ValueError(f"PDF label fails print checks: {label}")
                    for earlier, other in boxes:
                        if (rect & other).get_area() > 0:
                            raise ValueError(
                                f"PDF text overlaps: {earlier!r}, {label!r}"
                            )
                    boxes.append((label, rect))
        if not boxes:
            raise ValueError("Expected searchable text")


def main():
    # Use the locked figure release timestamp for reproducible PDF and SVG metadata.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1796516596")
    set_style()
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": None,
            "svg.hashsalt": "nsmb-v2",
        }
    )
    for name, build in BUILDERS.items():
        figure = build()
        try:
            artifacts = {}
            for ext in ("pdf", "svg", "png"):
                stream = BytesIO()
                figure.savefig(
                    stream, format=ext, dpi=DPI, bbox_inches=None, pad_inches=0
                )
                artifacts[ext] = stream.getvalue()
                if ext == "pdf":
                    check_pdf(
                        artifacts[ext],
                        WIDTH,
                        round(72 * figure.get_figheight()),
                        7.0,
                    )
            FIGURES.mkdir(parents=True, exist_ok=True)
            for ext, content in artifacts.items():
                (FIGURES / f"{name}.{ext}").write_bytes(content)
        finally:
            plt.close(figure)
        print(name, flush=True)


if __name__ == "__main__":
    main()
