"""Render all five manuscript figures plus the graphical abstract in PDF, SVG, and 300-DPI PNG with PyMuPDF verification."""

from __future__ import annotations

import json
import os
import tempfile
import xml.etree.ElementTree as ET
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from statistics import NormalDist

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / f"mpl-tcr3d-{os.getuid()}"))
import fitz
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D
import numpy as np
from PIL import Image

from src.config import TCR3dPaths

# Palette and shared typography constants
BLUE, BLUE_TINT = "#1D4E89", "#EBF4FF"
ORANGE, ORANGE_TINT = "#C85A17", "#FFF4E6"
TEAL, TEAL_TINT = "#0F766E", "#E6FFFA"
SLATE, LIGHT, RAW = "#475569", "#CBD5E1", "#64748B"
INK, AMBER, WHITE = "#223347", "#D97706", "#FFFFFF"
WARM_ZONE, COOL_ZONE = "#FFF8F2", "#F2F7FC"
WARM, COOL, MIST = "#FFF8F2", "#F2F7FC", "#F7F9FB"
LIGHT_BLUE, LIGHT_ORANGE = "#C1D5E9", "#F2D4BC"
MUTED, GUIDE = "#657689", "#DCE4EA"
DASH = (0, (3, 2))
DPI = 300

METRIC = {
    "norm_ipae": "norm-ipAE",
    "norm_ipde": "norm-ipDE",
    "iptm_tcrpmhc": "ipTM",
    "pdockq2": "pDockQ2",
    "pdockq_AB": "pDockQ-AB",
    "proba_HQ": r"$P$(HQ)",
    "plddt_cdr3a": "CDR3α pLDDT",
    "plddt_cdr3b": "CDR3β pLDDT",
}
DECOMP = tuple(METRIC)
CONTRAST = ("pdockq2", "pdockq_AB", "norm_ipde", "iptm_tcrpmhc")
STRATA = ("pre_only", "peptide_mutant_both_post", "tcr_mutant_both_post")
COHORT = (SLATE, TEAL, ORANGE)


def set_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "axes.edgecolor": SLATE,
        "axes.labelsize": 7.5,
        "axes.labelpad": 3,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "lines.solid_capstyle": "round",
        "axes.unicode_minus": True,
    })


class Panel:
    """Bounded figure panel with print-point drawing overlay."""

    def __init__(self, fig, letter: str, bounds: tuple[float, float, float, float], width_pt: float, height_pt: float):
        self.fig, self.letter, self.bounds = fig, letter, bounds
        self.width_pt, self.height_pt = width_pt, height_pt
        left, top, right, bottom = bounds
        self.art = fig.add_axes(self._rect(bounds), zorder=3)
        self.art.set(xlim=(left, right), ylim=(bottom, top))
        self.art.set_axis_off()
        self.axes = [self.art]

    def _rect(self, bounds):
        l, t, r, b = bounds
        return (l / self.width_pt, 1 - b / self.height_pt, (r - l) / self.width_pt, (b - t) / self.height_pt)

    def plot_axes(self, left: float, top: float, right: float, bottom: float):
        ax = self.fig.add_axes(self._rect((left, top, right, bottom)))
        self.axes.append(ax)
        return ax

    def text(self, x: float, y: float, label: str, size: float = 7.5, **kwargs):
        return self.art.text(x, y, label, fontsize=size, va="center", **kwargs)

    def tag(self) -> None:
        left, top, *_ = self.bounds
        self.text(left + 1.5, top + 8.3, self.letter + ".", 12, weight="bold")

    def key(self, x: float, y: float, label: str, color: str, marker=None, hollow: bool = False, size: float = 7.3):
        if marker:
            self.art.plot(x + 3, y, marker=marker, ms=4.6, mew=1, mec=color, mfc=WHITE if hollow else color)
        else:
            self.art.add_patch(Rectangle((x, y - 2.7), 7, 5.4, fc=color, ec="none"))
        self.text(x + 10, y, label, size)

    def group(self, start: float, end: float, y: float, label: str) -> None:
        self.art.plot([start, start, end, end], [y - 2, y, y, y - 2], color=LIGHT, lw=0.6)
        self.text((start + end) / 2, y + 7, label, 7.3, ha="center", weight="medium", color=SLATE)


def _rule(ax, x1, y1, x2, y2, color=GUIDE, lw=0.55, ls="-", **kwargs):
    return ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, **kwargs)[0]


def _dot(ax, x, y, color, marker="o", ms=4.4, hollow=False, **kwargs):
    ax.plot(x, y, marker=marker, markersize=ms, ls="none", mec=color, mfc=WHITE if hollow else color, mew=0.9, **kwargs)


def _arrow(ax, start, end, color=RAW):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=5, color=color, lw=0.7, shrinkA=0, shrinkB=0))


def _block(ax, x, y, w, h, face, z=0):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor="none", zorder=z))


def _major_grid(ax, direction: str):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, which="major", color="#E4E9EF", lw=0.45)


def _curve(ax, start, segments, transform, *, fill="none", edge=SLATE, lw=0.8, close=False):
    vertices, codes = [start], [MplPath.MOVETO]
    for segment in segments:
        vertices.extend(segment)
        codes.extend([MplPath.CURVE4] * 3)
    if close:
        vertices.append(start)
        codes.append(MplPath.CLOSEPOLY)
    ax.add_patch(PathPatch(MplPath(vertices, codes), transform=transform, fc=fill, ec=edge, lw=lw, joinstyle="round", capstyle="round"))


def _receptor(ax, x, y, variant):
    loops = (ORANGE, BLUE, TEAL)
    for side, fill in ((-1, "#9DD9CF"), (1, "#C6ECE6")):
        tr = Affine2D().scale(side, 1).translate(x, y) + ax.transData
        _curve(ax, (1.5, 10), [[(1.5, 8.5), (1.6, 6), (2.4, 5)]], tr, edge=TEAL, lw=1.6)
        _curve(ax, (0.5, 5.6), [[(-0.2, 4.4), (0.1, 1.2), (1.5, -0.6)],
               [(2.5, -2), (4.5, -1.8), (5, -0.4)], [(5.5, 1), (4.5, 5.4), (3.1, 6.2)],
               [(2.3, 6.9), (1.1, 6.7), (0.5, 5.6)]], tr, fill=fill, edge=TEAL, close=True)
        _curve(ax, (2.4, -1.3), [[(1.8, -2.6), (2.7, -4.6), (4.4, -6.8)],
               [(5.5, -8.1), (7.5, -8.3), (8.5, -7.0)], [(9.6, -5.6), (7.7, -2.1), (5.8, -0.5)],
               [(4.5, 0.6), (3.1, 0.1), (2.4, -1.3)]], tr, fill=fill, edge=TEAL, close=True)
        _curve(ax, (4.2, -6.6), [[(5, -9.4), (7.6, -10.1 + variant * 0.45), (8.5, -7.4)]],
               tr, edge=loops[(variant + (side > 0)) % len(loops)], lw=1.35)


def _pmhc(ax, x, y, peptide):
    tr = Affine2D().translate(x, y) + ax.transData
    _curve(ax, (-9, -1), [[(-10, -4), (-8, -7), (-4.8, -6.5)],
           [(-1.5, -5.7), (0.8, -7.7), (5.6, -6.8)], [(8.4, -6.5), (10.6, -4), (9, -1)],
           [(5.4, -3.5), (-4.2, -3), (-9, -1)]], tr, fill="#DCE5ED", close=True)
    _curve(ax, (-8.6, -0.4), [[(-5.5, -4), (-1.6, 1.3), (1.1, -0.7)],
           [(4.2, -3.2), (5.7, -2.9), (8.7, -0.7)]], tr, edge=peptide, lw=1.1)
    for dx, dy in ((-6, -1.8), (-2, -0.8), (2.3, -1.6), (6.4, -2.0)):
        ax.add_patch(Circle((dx, dy), 1.15, transform=tr, fc=peptide, ec="none"))
    _curve(ax, (-10, 1.8), [[(-8, 0.3), (-5.8, 0.4), (-3.8, 1.5)],
           [(-0.7, 3.4), (0.4, 3.1), (4.1, 1.4)], [(7.2, 0.1), (9.3, 0.3), (10, 1.8)],
           [(10.4, 4.3), (7.1, 6.1), (4.4, 5.8)], [(1.8, 5.8), (-0.3, 7.0), (-4.2, 5.8)],
           [(-7.6, 6.1), (-11.1, 3.8), (-10, 1.8)]], tr, fill="#AABCCA", close=True)


def _molecular_icon(ax, kind: str, x: float, y: float, scale: float, color: str, *, alternate: bool = False):
    first = len(ax.patches)
    if kind == "tcr":
        _receptor(ax, 0, 0, 0)
        alpha, beta = ax.patches[first + 3], ax.patches[first + 7]
        alpha.set_edgecolor(TEAL)
        beta.set_edgecolor(color)
        beta.set_linewidth(2.05)
        if color == TEAL and not alternate:
            beta.get_path().vertices[2, 1] -= 1.4
        if alternate:
            tr = Affine2D() + ax.transData
            _curve(ax, (4.2, -6.6), [[(5.8, -10.2), (8.1, -11.8), (8.5, -7.4)]], tr, edge=TEAL, lw=1.0)
        pose = Affine2D().scale(scale, -scale).translate(x, y)
    else:
        _pmhc(ax, 0, 0, color)
        ax.patches[first].set_zorder(0.8)
        pose = Affine2D().scale(scale).translate(x, y)
    for patch in list(ax.patches)[first:]:
        local = patch.get_data_transform() - ax.transData
        patch.set_transform(local + pose + ax.transData)
        patch.set_linewidth(patch.get_linewidth() * scale ** 0.45)


def _complex_icon(ax, x, y, scale, loop, peptide, alternate=False):
    _molecular_icon(ax, "tcr", x, y - 8.1 * scale, scale, loop, alternate=alternate)
    _molecular_icon(ax, "pmhc", x, y + 5.7 * scale, scale, peptide)


def _contact_icon(ax, x, y):
    pts = np.array([[-8, -4], [-3, -7], [2, -4], [7, -6], [-5, 5], [0, 3], [6, 5]]) + [x, y]
    for i, j in [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6)]:
        _rule(ax, *pts[i], *pts[j], color=RAW, lw=0.9)
    for i, j in [(0, 4), (2, 5), (3, 6)]:
        _rule(ax, *pts[i], *pts[j], color=SLATE, lw=0.65, ls=(0, (1, 1.4)))
    for i, (px, py) in enumerate(pts):
        ax.add_patch(Circle((px, py), 1.8, ec=WHITE, fc=ORANGE if i < 4 else TEAL, lw=0.4, zorder=3))


def _tile(ax, x, y, w, h, face, edge="none", radius=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", fc=face, ec=edge, lw=0.6, zorder=1))


def _template_array(ax, x, y, enabled):
    color = BLUE if enabled else ORANGE
    for dx, dy in ((3.4, -3), (1.7, -1.5), (0, 0)):
        ax.add_patch(Rectangle((x - 8 + dx, y - 6 + dy), 14, 11, ec=color, fc=WHITE, lw=0.65, ls="-" if enabled else (0, (2, 1.3))))
    if enabled:
        ax.plot(x + np.array([-6, -3.5, -1, 0, 3, 4]), y + np.array([2, -0.5, 1, -2.8, -2, -3.5]), lw=0.85, color=BLUE)
    else:
        _rule(ax, x - 3.4, y - 0.5, x + 2.3, y - 0.5, color=ORANGE, lw=0.95)


def _wilson(accuracy: float, n: int) -> tuple[int, float, float]:
    k = round(accuracy * n)
    prop, z = k / n, NormalDist().inv_cdf(0.975)
    denom = 1 + z ** 2 / n
    center = (prop + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(prop * (1 - prop) / n + z ** 2 / (4 * n ** 2)) / denom
    return k, center - half, center + half


def _number(value: float, digits: int = 3, plus: bool = False) -> str:
    fmt = f"{'+' if plus else ''}.{digits}f"
    return format(value, fmt).replace("-", "−")


_SUP_MAP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _p_value(value: float, digits: int) -> str:
    if value < 0.0001:
        mantissa, exponent = f"{value:.2e}".split("e")
        exp_sup = str(int(exponent)).translate(_SUP_MAP)
        return f"P = {mantissa} × 10{exp_sup}"
    return f"P = {value:.{digits}f}"


def _swarm_offsets(values: np.ndarray, x_step: float, y_gap: float) -> np.ndarray:
    placed = []
    for i, v in enumerate(values):
        near = [x for y, x in placed if v - y < y_gap]
        for lane in range(i + 1):
            offsets = (0,) if lane == 0 else (lane * x_step, -lane * x_step)
            choice = next((x for x in offsets if all(abs(x - t) >= x_step - 1e-8 for t in near)), None)
            if choice is not None:
                placed.append((v, choice))
                break
    return np.array([x for _, x in placed])


# ---- Figure 1 ----
def build_figure_one(data: dict):
    size = (7.1, 5.2)
    w, h, pad = size[0] * 72, size[1] * 72, 7.2
    fig = plt.figure(figsize=size, dpi=DPI)
    a = Panel(fig, "A", (pad, pad, w - pad, 181), w, h)
    b = Panel(fig, "B", (pad, 189, 222, h - pad), w, h)
    c = Panel(fig, "C", (228, 189, w - pad, h - pad), w, h)

    # Panel A schematic
    ax = a.art
    left, top, right, bottom = a.bounds
    divide = 158
    for x0, x1, color in ((left, divide, WARM_ZONE), (divide, right, COOL_ZONE)):
        ax.add_patch(Rectangle((x0, top), x1 - x0, bottom - top, fc=color, ec="none", zorder=0))
    for y0, y1 in ((top, 62), (102, bottom)):
        ax.plot([divide, divide], [y0, y1], color=LIGHT, lw=0.7, zorder=0.5)
    a.tag()
    for x, title, rank, color in ((33, "Star assay", 0, ORANGE), (204, "Crossed 2×2 tetrad", 1, BLUE)):
        a.text(x, 18, title, 9, weight="bold")
        a.text(x, 31, f"Cycle rank = {rank}", 7.6, color=color)
    for x, name in ((43, "TCR α/β"), (110, "pHLA")):
        a.text(x, 46.5, name, ha="center", color=SLATE)
    for i, y in enumerate((66, 94, 122)):
        ax.plot([54, 100], [y, 94], color=ORANGE, lw=1.2)
        _receptor(ax, 43, y, i)
    _pmhc(ax, 110, 94, ORANGE)
    a.text(265, 46.5, "Shared HLA h₀", 7.3, ha="center", color=SLATE)
    ax.add_patch(FancyArrowPatch((133, 93), (187, 93), arrowstyle="-|>", mutation_scale=8, color=SLATE, lw=1.15, zorder=2))
    a.text(161, 74.0, "Crossed 2×2", ha="center", color=SLATE)
    a.text(161, 84.0, "intervention", ha="center", color=SLATE)
    ax.plot([229, 298], [69, 112], color=BLUE, lw=1.55)
    for color, width in ((COOL_ZONE, 3.9), (BLUE, 1.55)):
        ax.plot([229, 298], [112, 69], color=color, lw=width)
    for i, y in enumerate((66, 115)):
        ax.plot([229, 298], [y, y], color=ORANGE, lw=1.15, ls=(0, (3.2, 2.3)))
        _receptor(ax, 217, y, i)
        _pmhc(ax, 311, y, (BLUE, ORANGE)[i])
        a.text(201, y, ("r₁", "r₂")[i], 8.3, ha="right")
        a.text(326, y, ("p₂", "p₁")[i], 8.3)
    for x, label, col, ls in ((187, "+ Cognate", BLUE, "-"), (254, "− Non-cognate", ORANGE, (0, (2.5, 1.6)))):
        ax.plot([x, x + 10], [136, 136], lw=1.2, color=col, ls=ls)
        a.text(x + 13, 136, label, 7.5, color=SLATE)
    _tile(ax, 13, 140, 138, 16, ORANGE_TINT)
    a.text(82, 148, "No closed cycle contrast", ha="center", size=7.5)
    a.text(82, 161.5, "Fitness aᵣ · Presentation bₚ", ha="center", color=SLATE, size=7.5)
    a.text(82, 172.5, "Confounded with binding", ha="center", color=ORANGE, size=7.5)
    a.text(253, 152, "C(s) = s₁₁ + s₂₂ − s₁₂ − s₂₁", 8.2, ha="center")
    a.text(253, 168, "⇒ aᵣ, bₚ, V × HLA(h₀) cancel", 7.5, ha="center", color=BLUE)

    regimes = (
        ("Repertoire", "Woods–Altin · IMMREP23"),
        ("Fixed-scaffold", "HLA-B*27:05 yeast display"),
        ("Soluble biophysical", f"{data['tier_counts']['a6']} A6 SPR · SKEMPI · DynaTPH"),
        ("Crystallographic", f"{data['tier_counts']['tcr3d']} TCR3d Pre21/Post21"),
    )
    for i, (name, detail) in enumerate(regimes, 1):
        y = 14 + (i - 1) * 40
        _tile(ax, 347, y, 150, 34, WHITE, "#D6E1EB")
        if i == 1:
            for dy in (-4.5, 4.5):
                for end in (-4.5, 4.5):
                    ax.plot([360, 370], [y + 18 + dy, y + 18 + end], color=BLUE, lw=0.8, ls="-" if dy == end else (0, (1.6, 1.2)))
            for dy in (-4.5, 4.5):
                ax.add_patch(Circle((360, y + 18 + dy), 2.1, ec=TEAL, fc=TEAL_TINT, zorder=3, lw=0.8))
                ax.add_patch(Rectangle((368, y + 16 + dy), 4, 4, ec=BLUE, fc=BLUE_TINT, zorder=3, lw=0.8))
        elif i == 2:
            for dx, dy, rw, rh in ((-2.8, 1.2, 9, 12), (-5.8, -4.5, 5.2, 6)):
                ax.add_patch(Ellipse((365 + dx, y + 18 + dy), rw, rh, angle=-22, fc=ORANGE_TINT, ec=ORANGE, lw=0.8))
            ax.add_patch(Circle((370, y + 16.5), 4.1, ec=TEAL, fc=TEAL_TINT, lw=0.9))
            ax.add_patch(Circle((370.6, y + 16.3), 2, ec="none", fc="#99CCC5"))
        elif i == 3:
            tr = Affine2D().translate(365, y + 18) + ax.transData
            ax.plot([358, 358, 373], [y + 12, y + 24, y + 24], color=SLATE, lw=0.65)
            _curve(ax, (-6, 3.7), [[(-5, 3.7), (-4, 3.7), (-3.2, 3.7)],
                   [(-2.3, -3.5), (0.5, -4.8), (2.2, -4.8)], [(3, -2.3), (5, 0.1), (7.3, 0.8)]], tr, edge=BLUE, lw=1.2)
        else:
            _contact_icon(ax, 365, y + 17)
        a.text(379, y + 11, f"{i}. {name}", 7.6, weight="semibold")
        a.text(379, y + 24, detail, 7.0, color=SLATE)

    # Panel B cycle ranks
    b.tag()
    b.key(35, 198, "Tested", BLUE)
    b.key(85, 198, "Cognate", ORANGE)
    graphs = data["repertoire_graphs"]
    pairs = [(f"woods_{k}_all_graph", f"woods_{k}_cognate_graph") for k in ("cresta", "supp3", "supp2")]
    pairs.append(("immrep23_tested_graph", "immrep23_cognate_graph"))
    ax_b = b.plot_axes(36, 210, 219, 313)
    ax_b.set_yscale("symlog", linthresh=1, linscale=0.85)
    ax_b.set(ylim=(0, 1000000), xlim=(-0.5, 3.5), ylabel="Cycle rank (m − v + c)")
    ax_b.set_yticks([0, 1, 10, 100, 1000, 10000, 100000], ["0", "1", "10", "10²", "10³", "10⁴", "10⁵"])
    ax_b.minorticks_off()
    _major_grid(ax_b, "y")
    for i, pair in enumerate(pairs):
        for key, offset, color in zip(pair, (-0.18, 0.18), (BLUE, ORANGE)):
            value = graphs[key]["cycle_rank"]
            x = i + offset
            ax_b.bar(x, value, bottom=0, width=0.28, color=color, zorder=2)
            if value == 0:
                ax_b.plot(x, 0, marker="_", ms=8.8, mew=1.4, color=color, clip_on=False, zorder=3)
            ax_b.annotate(f"{value:,}", (x, value), xytext=(0, 2.4), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, color=color)
    ax_b.set_xticks(range(4), ["CRESTA", "MHC-\nmatched", "IEDB", "IMMREP23"])
    ax_b.tick_params(axis="x", length=0, pad=4)
    b.group(38, 171, 337, "Woods–Altin")
    fraction = graphs[pairs[2][1]]["cycle_rank"] / graphs[pairs[2][1]]["m"]
    n_imm = graphs["immrep23_same_hla_tetrads"]
    b.text(8, 361, f"IEDB · {fraction:.1%} of cognate", 7.2, color=SLATE)
    b.text(220, 361, f"IMMREP23 · {n_imm:,} tetrads", 7.2, ha="right", color=SLATE)

    # Panel C variance decomposition
    c.tag()
    c.key(258, 196, "Receptor", ORANGE)
    c.key(329, 196, "Additional pHLA", AMBER)
    c.key(258, 208, "V-prefix + HLA", TEAL, "D")
    c.key(354, 208, "LOO edge R²", BLUE)
    ax_c = c.plot_axes(303, 219, 499, 326)
    rows = data["immrep23_decompositions"]
    keys = sorted(DECOMP, key=lambda k: rows[k]["r2_add_leave_one_edge_out"], reverse=True)
    y = np.arange(len(keys))
    for i, key in enumerate(keys):
        row = rows[key]
        receptor = row["r2_tcr_only"]
        upper, lower = i - .29, i + .26
        ax_c.barh(upper, receptor, height=.29, color=ORANGE)
        ax_c.barh(upper, row["r2_additive"] - receptor, left=receptor, height=.29, color=AMBER)
        _dot(ax_c, row["r2_vhla_scaffold"], upper, TEAL, "D", 3.6, zorder=4)
        loo = row["r2_add_leave_one_edge_out"]
        color = BLUE if loo > 0 else "#B91C1C"
        ax_c.barh(lower, loo, height=.23, color=color)
        if loo < 0:
            _dot(ax_c, loo, lower, color, "<", 3.6)
        if i in (0, 1, len(keys) - 2, len(keys) - 1):
            anchor = loo if loo < 0 else loo + .025
            label_y = i - .20 if loo < 0 else lower
            ax_c.text(anchor, label_y, _number(loo, 2, True), fontsize=6.8, color=color,
                      ha="center" if loo < 0 else "left", va="center")
    ax_c.set(ylim=(len(y) - 0.5, -0.5), xlim=(-.36, .8), xlabel="Score variance explained (R²)")
    ax_c.set_xticks([-.2, 0, .2, .4, .6, .8], ["−0.2", "0", "0.2", "0.4", "0.6", "0.8"])
    ax_c.set_yticks(y, [METRIC[k] for k in keys])
    ax_c.tick_params(axis="y", length=0)
    ax_c.spines["left"].set_visible(False)
    ax_c.axvline(0, color=INK, lw=.8)
    _major_grid(ax_c, "x")
    c.text(400, 361, f"n = {graphs['immrep23_tested_graph']['m']:,} ({data['immrep23_non_bridge_edges']:,} non-bridge)",
           7.2, ha="center", color=SLATE)
    return fig, [a, b, c], size, pad


# ---- Figure 2 ----
def build_figure_two(data: dict):
    size = (7.1, 5.2)
    w, h, pad = size[0] * 72, size[1] * 72, 7.2
    fig = plt.figure(figsize=size, dpi=DPI)
    a = Panel(fig, "A", (pad, pad, 249, 181), w, h)
    b = Panel(fig, "B", (255, pad, w - pad, 181), w, h)
    c = Panel(fig, "C", (pad, 191, 249, h - pad), w, h)
    d = Panel(fig, "D", (255, 191, w - pad, h - pad), w, h)

    a.tag()
    for x, label, color in ((33, "Additive only", ORANGE), (104, "Raw score", RAW), (166, "Cycle residual", BLUE)):
        a.key(x, 16, label, color, marker="o")
    woods = data["woods2026"]
    triples = [
        (woods[k]["auroc_add_only_pae"], woods[k]["auroc_raw_neg_pae"], woods[k]["auroc_cycle_resid_pae"])
        for k in ("cresta", "suppTable3", "suppTable2")
    ]
    for k in ("pdockq2", "iptm_tcrpmhc"):
        row = data["immrep23_decompositions"][k]
        triples.append((row["auroc_add_only"], row["auroc_raw"], row["auroc_cycle_resid"]))
    ax_a = a.plot_axes(42, 27, 242, 77)
    ax_a.set(ylim=(0.45, 0.85), xlim=(-0.48, 4.48), ylabel="AUROC")
    _major_grid(ax_a, "y")
    ax_a.axhline(0.5, color=RAW, lw=0.8, ls=(0, (3, 2.5)))
    for i, values in enumerate(triples):
        positions = i + np.array([-0.24, 0, 0.24])
        ax_a.plot(positions, values, lw=0.95, color="#A5B3C1", zorder=2)
        ax_a.scatter(positions, values, s=27, c=(ORANGE, RAW, BLUE), ec=WHITE, lw=0.55, zorder=3)
    ax_a.set_yticks([0.50, 0.60, 0.70, 0.80], ["0.50", "0.60", "0.70", "0.80"])
    ax_a.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_ap = a.plot_axes(42, 89, 242, 134)
    ax_ap.sharex(ax_a)
    ax_ap.set(ylim=(0, .56), ylabel="Average precision", yticks=[0, .25, .5])
    avp = [(woods[k]["auprc_raw_neg_pae"], woods[k]["auprc_cycle_resid_pae"])
           for k in ("cresta", "suppTable3", "suppTable2")]
    avp.extend((data["immrep23_decompositions"][k]["auprc_raw"],
                data["immrep23_decompositions"][k]["auprc_cycle_resid"]) for k in ("pdockq2", "iptm_tcrpmhc"))
    graphs = data["repertoire_graphs"]
    prevalence = [graphs[f"woods_{k}_cognate_graph"]["m"] / graphs[f"woods_{k}_all_graph"]["m"]
                  for k in ("cresta", "supp3", "supp2")]
    prevalence += [graphs["immrep23_cognate_graph"]["m"] / graphs["immrep23_tested_graph"]["m"]] * 2
    for i, ((raw, residual), prev) in enumerate(zip(avp, prevalence)):
        _rule(ax_ap, i - .31, prev, i + .31, prev, color=RAW, lw=.8)
        _rule(ax_ap, i - .21, raw, i + .21, residual, color=TEAL if residual > raw else ORANGE, lw=1.2)
        _dot(ax_ap, i - .21, raw, RAW, hollow=True, ms=3.8)
        _dot(ax_ap, i + .21, residual, BLUE, ms=3.8)
        if residual > raw:
            ax_ap.annotate(_number(residual - raw, 2, True), (i + .21, residual), (0, 4),
                           textcoords="offset points", ha="center", fontsize=6.9, color=TEAL)
    _major_grid(ax_ap, "y")
    ax_ap.set_xticks(range(5), ["CRESTA", "MHC-\nmatched", "IEDB", "pDockQ2", "ipTM"])
    ax_ap.tick_params(axis="x", length=0, pad=3)
    a.group(44, 160, 159, "Woods–Altin")
    a.group(165, 240, 159, "IMMREP23")
    _rule(a.art, 94, 180, 104, 180, color=RAW, lw=.8)
    a.text(108, 180, "Cognate prevalence", 6.9, color=SLATE)

    b.tag()
    b.key(279, 16, "Orientation accuracy", BLUE, "o")
    b.key(384, 16, "Symmetrized AUROC", TEAL, "s", hollow=True)
    n_tet = data["repertoire_graphs"]["immrep23_same_hla_tetrads"]
    b.text(282, 32, f"n = {n_tet:,}", 7.2, color=SLATE)
    rows_u = data["immrep23_tetrad_univariate"]
    keys = sorted(DECOMP, key=lambda k: rows_u[k]["accuracy"], reverse=True)
    ax_b = b.plot_axes(330, 39, 492, 151)
    ax_b.set(xlim=(0.50, 1.0), xlabel="Accuracy / Symmetrized AUROC", ylim=(len(keys) - 0.5, -0.5))
    ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.]
    ax_b.set_xticks(ticks, [f"{x:.2f}" for x in ticks])
    ax_b.set_yticks(range(len(keys)), [METRIC[k] for k in keys])
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)
    ax_b.axvline(0.50, color=RAW, lw=0.8, ls=(0, (3, 2.5)))
    _major_grid(ax_b, "x")
    for i, k in enumerate(keys):
        r = rows_u[k]
        acc, roc = r["accuracy"], r["auroc_pooled_sym"]
        ax_b.plot([acc, roc], [i, i], color=LIGHT, lw=1.4)
        ax_b.plot(acc, i, "o", ms=4.4, color=BLUE)
        ax_b.plot(roc, i, "s", ms=4.4, mfc=WHITE, mec=TEAL, mew=1.15)
        if k in ("iptm_tcrpmhc", "pdockq2", "pdockq_AB"):
            ax_b.annotate(f"{roc:.3f}", (roc, i), xytext=(4, 0), textcoords="offset points",
                          va="center", fontsize=6.9, color=TEAL)
        ax_b.annotate(f"{acc:.1%}", (acc, i), xytext=(-5.2, 0), textcoords="offset points", ha="right", va="center", fontsize=7.2, color=BLUE)

    c.tag()
    c.text(34, 200, "Fraction > 0", 7.5, color=SLATE)
    ax_c = c.plot_axes(46, 228, 241, 340)
    samples = [np.array(data["signed_tetrad_contrasts"][k]) for k in CONTRAST]
    positions = np.arange(len(samples))
    ax_c.set(xlim=(-0.5, 3.5), ylim=(-0.9, 1.5), ylabel=r"Signed contrast $(2Z-1)\,C(s)$")
    ax_c.set_yticks([-0.5, 0, 0.5, 1, 1.5], ["−0.5", "0", "0.5", "1.0", "1.5"])
    _major_grid(ax_c, "y")
    violins = ax_c.violinplot(samples, positions=positions, widths=0.75, points=180, showextrema=False, showmedians=False)
    for i, body in enumerate(violins["bodies"]):
        body.set_facecolor(TEAL_TINT if i == 0 else BLUE_TINT)
        body.set_edgecolor(TEAL if i == 0 else BLUE)
        body.set_linewidth(0.85)
        body.set_alpha(1)
    ax_c.axhline(0, color=SLATE, lw=0.75, ls=(0, (3.2, 2.5)), zorder=2)
    for i, (k, values) in enumerate(zip(CONTRAST, samples)):
        col = TEAL if i == 0 else BLUE
        ax_c.boxplot(
            values, positions=[i], widths=0.16, manage_ticks=False, patch_artist=True,
            showfliers=False, showcaps=False, zorder=3,
            boxprops={"facecolor": col, "edgecolor": col},
            whiskerprops={"color": col, "linewidth": 0.8},
            medianprops={"color": WHITE, "linewidth": 1.1, "solid_capstyle": "butt"},
        )
        fraction = np.mean(values > 0)
        x = 46 + (i + 0.5) * (241 - 46) / len(samples)
        c.text(x, 216, f"{fraction:.1%}", 8, weight="semibold", color=col, ha="center")
    ax_c.set_xticks(positions, [METRIC[k] for k in CONTRAST])
    ax_c.tick_params(axis="x", length=0, pad=5)

    d.tag()
    d.key(280, 200, "pDockQ2", TEAL, "o")
    d.key(338, 200, "ipTM", BLUE, "s", hollow=True)
    d.text(495, 200, "Wilson 95% CI", 7.2, ha="right", color=SLATE)
    hla_rows = data["immrep23_by_hla"]
    alleles = sorted((k for k in hla_rows if hla_rows[k]["n_tetrads"] >= 15), key=lambda k: hla_rows[k]["n_tetrads"], reverse=True)
    ax_d = d.plot_axes(285, 218, 501, 300)
    ax_d.set(xlim=(-0.5, len(alleles) - 0.5), ylim=(0.35, 1.02), ylabel="Tetrad accuracy (%)")
    ax_d.set_yticks([0.4, 0.6, 0.8, 1], ["40", "60", "80", "100"])
    _major_grid(ax_d, "y")
    ax_d.axhline(.5, color=RAW, ls=DASH, lw=.8)
    for metric, offset, color, marker in (("pdockq2", -0.11, TEAL, "o"), ("iptm_tcrpmhc", 0.11, BLUE, "s")):
        for i, key in enumerate(alleles):
            n = hla_rows[key]["n_tetrads"]
            k, lo, hi = _wilson(hla_rows[key][metric]["acc"], n)
            y = k / n
            ax_d.errorbar(
                i + offset, y, yerr=[[y - lo], [hi - y]], fmt=marker, ms=3.5,
                color=color, mfc=color if marker == "o" else WHITE, mec=color, mew=0.95, elinewidth=1.05, capsize=2.3,
            )
    ax_d.set_xticks(range(len(alleles)), [f"HLA-{k}\nn = {hla_rows[k]['n_tetrads']:,}" for k in alleles])
    ax_d.tick_params(axis="x", length=0, labelsize=7.2, pad=4)
    small = hla_rows["B*07:02"]
    k1, k2 = [_wilson(small[k]["acc"], small["n_tetrads"])[0] for k in ("pdockq2", "iptm_tcrpmhc")]
    n_small = small["n_tetrads"]
    note = f"HLA-B*07:02 · {k1}/{n_small} for both scores" if k1 == k2 else f"HLA-B*07:02 · pDockQ2 {k1}/{n_small}, ipTM {k2}/{n_small}"
    d.text(285, 332, note, 7.2, color=SLATE)
    oof = data["immrep23_tetrad_oof"]
    _tile(d.art, 261, 343, 239, 24, BLUE_TINT, radius=7)
    stats = (
        f"OOF ({oof['n_folds']} folds): Sym. AUROC {oof['auroc_oof_symmetrized']:.3f}\n"
        f"{oof['bits_above_chance']:+.3f} bits/tetrad"
        rf"  ·  HLA $P$ = {oof['p_hla_exact']:.5f}"
    )
    d.text(380.5, 354.5, stats, 7.2, ha="center", color=BLUE)
    return fig, [a, b, c, d], size, pad


def _canvas_50() -> tuple:
    size = (7.1, 5.0)
    w, h, pad = size[0] * 72, size[1] * 72, 0.08 * 72
    fig = plt.figure(figsize=size, dpi=DPI)
    bounds = ((pad, pad, 250, 176.5), (259, pad, w - pad, 176.5), (pad, 184, 250, h - pad), (259, 184, w - pad, h - pad))
    return fig, [Panel(fig, k, b, w, h) for k, b in zip("ABCD", bounds)], size, pad


# ---- Figure 3 ----
def _panel_grid(height, nrows):
    size = (7.1, height)
    width, height_pt = np.multiply(size, 72)
    fig = plt.figure(figsize=size, dpi=DPI)
    panels = []
    for index in range(2 * nrows):
        row, col = divmod(index, 2)
        left, top = col * width / 2 + 6, row * height_pt / nrows + 5
        bounds = (left, top, (col + 1) * width / 2 - 6, (row + 1) * height_pt / nrows - 4)
        panel = Panel(fig, chr(65 + index), bounds, width, height_pt)
        panel.tag()
        panels.append(panel)
    return fig, panels, size, 6


def _row_axis(ax, labels, limits, xlabel, ticks):
    ax.set(xlim=limits, ylim=(len(labels) - .5, -.5), xlabel=xlabel)
    ax.set_xticks(ticks)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _major_grid(ax, "x")


def build_figure_three(fig345):
    data = fig345["fig3_wang"]
    sens = data["summary"]["sample_sensitivity"]
    raster = data["contact_sign_raster"]
    n = len(raster["tetrad_ids"])
    fig, panels, size, pad = _panel_grid(5.2, 2)
    a, b, c, d = panels
    a.key(28, 14, "IMMREP23", TEAL, "D", hollow=True, size=7)
    a.key(91, 14, "Top ranked", BLUE, "o", size=7)
    a.key(159, 14, "5-sample mean", ORANGE, "s", hollow=True, size=7)
    ax = a.plot_axes(99, 34, 243, 150)
    labels = ["Chain-pair ipTM", "Global ipTM", "CDR3β contacts (<4.5 Å)", "Nonpolar C–C (<4.5 Å)", "P4–P8 bulge dist."]
    features = ["interface_iptm", "af3_iptm", "n_contacts_45_b", "n_hydrophobic_cc_45", "p4_p8_mean_min_dist"]
    _row_axis(ax, labels, (0, 1.04), "Symmetrized AUROC", [0, .25, .5, .75, 1])
    ax.axvline(.5, color=RAW, ls=DASH, lw=.8)
    ax.axhline(1.5, color=LIGHT, ls=DASH, lw=.7)
    lookup = {(r["feature"], r["selection"]): r for r in sens["univariate"]}
    for i, feature in enumerate(features):
        top, mean = (lookup[feature, sel] for sel in ("top", "mean5"))
        x1, x2 = top["sym_auc"], mean["sym_auc"]
        # A small vertical separation keeps near-identical global scores visible.
        _rule(ax, x1, i - .08, x2, i + .08, color=RAW, lw=.85)
        _dot(ax, x1, i - .08, BLUE, ms=4.2)
        _dot(ax, x2, i + .08, ORANGE, "s", 4.2, hollow=True)
        if feature == "p4_p8_mean_min_dist":
            for x, r, side, color in ((x1, top, -1, BLUE), (x2, mean, 1, ORANGE)):
                ax.annotate(f"{r['correct']}/{n}", (x, i), (side * 4, 5), textcoords="offset points",
                            ha="right" if side < 0 else "left", fontsize=7, color=color)
    ref = data["immrep23_iptm_sym_auc"]
    _dot(ax, ref, 0, TEAL, "D", 4.4, hollow=True)
    ax.annotate(f"{ref:.3f}", (ref, 0), (-5, 0), textcoords="offset points",
                ha="right", va="center", color=TEAL, fontsize=7)

    b.key(284, 14, "Correct (> 0)", BLUE, size=7)
    b.key(359, 14, "Tie (0)", "#D8DEE6", size=7)
    b.key(408, 14, "Wrong (< 0)", ORANGE, size=7)
    b.text(502, 31, f"Correct (/{n})", 6.9, ha="right", color=SLATE)
    blocks = np.array(raster["block_ids"])
    indices = np.r_[0, np.flatnonzero(np.diff(blocks)) + 1, n]
    cell_width, gap, left = 2.84, 1.7, 320
    colors = {1: BLUE, 0: "#D8DEE6", -1: ORANGE}
    for i, (key, signs, correct) in enumerate(zip(raster["rows"], raster["signs"], raster["positive_counts"])):
        y = 45 + i * 15 + (4 if i >= 5 else 0)
        name = key.replace("sample_", "Sample ").replace("top_ranked", "Top ranked").replace("mean5", "5-sample mean")
        b.text(left - 4, y, name, 7, ha="right", weight="semibold" if i >= 5 else "normal")
        for j, sign in enumerate(signs):
            block_no = np.searchsorted(indices[1:], j, side="right")
            x = left + cell_width * j + gap * block_no
            b.art.add_patch(Rectangle((x, y - 5), cell_width, 10, fc=colors[sign], ec=WHITE, lw=.13))
        b.text(502, y, str(correct) if i < 5 else f"{correct} ({correct / n:.0%})",
               7, weight="semibold" if i >= 5 else "normal", ha="right")
    end = left + n * cell_width + (len(indices) - 2) * gap
    b.group(left, end, 153, f"{n} crossed B27 tetrads ({len(indices)-1} motif-pair blocks)")

    c.key(29, 201, "Top ranked", BLUE, "o")
    c.key(106, 201, "5-sample mean", ORANGE, "s", hollow=True)
    ax = c.plot_axes(65, 226, 243, 331)
    _row_axis(ax, ["Sequence", "Baseline B", "Full (B + F)"], (-.72, 1.18),
              "Bits above chance per tetrad", [-.5, 0, .5, 1])
    ax.axvline(0, color=RAW, ls=DASH, lw=.8)
    ax.axvline(1, color=RAW, ls=":", lw=.8)
    for x, label in ((0, "Chance"), (1, "Perfect")):
        ax.text(x, 1.04, label, transform=ax.get_xaxis_transform(), fontsize=6.9, color=SLATE, ha="center")
    models = {(r["model"], r["selection"]): r for r in sens["models"]}
    for i, model in enumerate(("seq", "B", "B+F")):
        top, mean = (models[model, sel] for sel in ("top", "mean5"))
        if i == 0:
            assert top["bits"] == mean["bits"] and top["correct"] == mean["correct"]
            _dot(ax, top["bits"], i, TEAL, "D", 4.7)
        else:
            _rule(ax, top["bits"], i, mean["bits"], i, color=RAW, lw=.9)
            _dot(ax, top["bits"], i, BLUE)
            _dot(ax, mean["bits"], i, ORANGE, "s", hollow=True)
        for row, col, dy in ([(top, TEAL, 5)] if i == 0 else [(top, BLUE, 5), (mean, ORANGE, -10)]):
            right = row["bits"] > .5
            ax.annotate(f"{_number(row['bits'], 3, True)} · {row['correct']}/{n}", (row["bits"], i),
                        (0, dy), textcoords="offset points", ha="right" if right else "left", fontsize=6.9, color=col)

    ax = d.plot_axes(322, 221, 494, 306)
    _row_axis(ax, ["Top ranked", "5-sample mean"], (-1.55, .35),
              "Paired gain: Full (B + F) − Sequence (bits/tetrad)", [-1.5, -1, -.5, 0, .25])
    ax.set_ylim(1.81, -.69)
    d.key(288, 202, "Motif-pair block (size = n)", RAW, "o", size=7)
    ax.axvline(0, color=RAW, ls=DASH, lw=.8)
    d.text(494, 202, "No gain at 0", 7, ha="right", color=SLATE)
    gains = {(r["baseline"], r["selection"]): r for r in sens["gains"]}
    for i, (sel, color, marker) in enumerate((("top", BLUE, "o"), ("mean5", ORANGE, "s"))):
        r = gains["seq", sel]
        v, lo, hi = r["delta"], r["ci_low"], r["ci_high"]
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt=marker, ms=4.6, mfc=color if i == 0 else WHITE,
                    color=color, capsize=2.8, lw=1.25, zorder=4)
        blocks = data["block_gains_vs_seq"][sel]
        # Separate coincident estimates around the CI, preserving their x coordinates.
        lane_ends = []
        clearance = 6 * (ax.get_xlim()[1] - ax.get_xlim()[0]) / (494 - 322)
        for block in sorted(blocks, key=lambda z: z["delta"]):
            x = block["delta"]
            lane = next((j for j, end in enumerate(lane_ends) if x - end >= clearance), len(lane_ends))
            if lane == len(lane_ends):
                lane_ends.append(x)
            else:
                lane_ends[lane] = x
            dy = (.15 + .16 * (lane // 2)) * (1 if lane % 2 == 0 else -1)
            ax.scatter(x, i + dy, s=8 + block["n"] * .85,
                       color=color, alpha=.55, linewidth=.35, edgecolor=WHITE, zorder=3)
        ax.text(-1.51, i - .34, rf"{_number(v, 3, True)} [{_number(lo,3,True)}, {_number(hi,3,True)}] · $P$ = {r['p_block']:.3f}",
                color=color, fontsize=7, va="center")
    _tile(d.art, 264, 344, 239, 22, BLUE_TINT, radius=5)
    top, mean = (gains["B", sel] for sel in ("top", "mean5"))
    baseline = (rf"vs. Baseline B: {_number(top['delta'],3,True)} bits ($P$ = {top['p_block']:.3f}) top"
                "\n" + rf"{_number(mean['delta'],3,True)} ($P$ = {mean['p_block']:.3f}) mean")
    d.text(383, 355, baseline, 7, ha="center", color=BLUE)
    return fig, panels, size, pad


def _observation_strip(ax, position, values, median, color, rng):
    values = np.asarray(values)
    jitter = rng.uniform(-.23, .23, len(values))
    ax.scatter(position + jitter, values, s=6, color=color, alpha=.29, lw=0, clip_on=False)
    q1, q3 = np.percentile(values, [25, 75])
    ax.plot([position, position], [q1, q3], color=color, lw=3, zorder=4)
    ax.scatter(position, median, s=19, color=color, edgecolor=WHITE, linewidth=.55, zorder=5)


def build_figure_four(fig345):
    data = fig345["fig4_biophysics"]
    at, pts = data["atlas_eval"], data["atlas_points"]
    fig, panels, size, pad = _panel_grid(6.1, 3)
    a, b, c, d, e, f = panels
    rng = np.random.default_rng(18)
    a.key(32, 14, "CDRα mut.", BLUE, "o")
    a.key(108, 14, "CDRβ mut.", ORANGE, "D")
    corr = at["univariate_correlations"]["plddt_cdr3a_mean"]
    a.text(130, 30, rf"n = {len(pts)} · $\rho$ = {_number(corr['spearman_signed_dddg'])} "
           rf"($P$ = {corr['p_signed']:.3f}, $q$ = {data['atlas_cdr3a_q_signed']:.3f})",
           7.1, ha="center", color=SLATE)
    ax = a.plot_axes(43, 40, 244, 113)
    ax.set(xlim=(-.67, .71), ylim=(-2.05, 1.04), xlabel="CDR3α pLDDT contrast",
           ylabel="SPR coupling ΔΔΔG (kcal/mol)", xticks=[-.5, 0, .5], yticks=[-2, -1, 0, 1])
    ax.axhline(0, color=RAW, ls=DASH, lw=.7)
    ax.axvline(0, color=RAW, ls=DASH, lw=.7)
    for r in pts:
        alpha = r["tcr_mut"].startswith("A:")
        x, y = r["c_plddt_cdr3a_mean"], r["obs_dddg"]
        _dot(ax, x, y, BLUE if alpha else ORANGE, "o" if alpha else "D", 4.1)
        if r["tcr_mut"] in ("A:S100A", "B:E30A"):
            tx, ty = (-.18, .78) if alpha else (.12, -1.64)
            name = r["tcr_mut"].replace("A:", "α:").replace("B:", "β:")
            ax.annotate(f"{r['pep_mut']} × {name}", xy=(x, y), xytext=(tx, ty), ha="center", va="center",
                        color=SLATE, fontsize=6.8, arrowprops=dict(arrowstyle="-", lw=.55, color=RAW))

    b.key(284, 14, "Held-out cycle", RAW, "o", size=7)
    b.key(369, 14, "RMSE", INK, "D", size=7)
    b.text(503, 14, "Lower is better", 7, color=SLATE, ha="right")
    ax = b.plot_axes(319, 36, 496, 113)
    _row_axis(ax, ["Train mean", "Baseline B", "Full (B + F)"], (0, 2.15),
              "Absolute LOOCV error (kcal/mol)", [0, .5, 1, 1.5, 2])
    ax.set_ylim(2.48, -.65)
    ax.axvline(at["loocv_signed_rmse_mean_only"], ls=DASH, lw=.75, color=RAW)
    for i, (key, color) in enumerate(zip(("mean_only", "base", "full"), (RAW, BLUE, ORANGE))):
        vals = data["atlas_loocv_abs_errors"][key]
        ax.scatter(vals, i + rng.uniform(-.15, .18, len(vals)), s=13, color=color, alpha=.36, lw=0)
        rmse = at["loocv_signed_rmse_" + key]
        _dot(ax, rmse, i, color, "D", 5.5)
        ax.annotate(f"{rmse:.3f}", (rmse, i), (5, 5), textcoords="offset points", color=color,
                    fontsize=7, weight="semibold")

    sk = data["skempi_summary"]
    loc = data["skempi_locations"]
    colors = (BLUE, "#476989", SLATE, RAW, ORANGE)
    ax = c.plot_axes(42, 175, 243, 266)
    ax.set(xlim=(-.55, 4.55), ylim=(0, 8), ylabel="|ΔΔG| (kcal/mol)", yticks=[0, 2, 4, 6, 8])
    _major_grid(ax, "y")
    names = ["Core", "Support", "Rim", "Interior", "Surface"]
    keys = ["COR", "SUP", "RIM", "INT", "SUR"]
    for i, (key, color) in enumerate(zip(keys, colors)):
        med = sk[key.lower() + "_median_abs_ddg"]
        _observation_strip(ax, i, loc[key]["vals"], med, color, rng)
        if key in ("COR", "SUR"):
            ax.annotate(f"{med:.3f}", (i, med), (6 if i == 0 else -6, 9), textcoords="offset points",
                        fontsize=7.0, color=color, ha="left" if i == 0 else "right", weight="semibold")
    ax.set_xticks(range(5), [f"{name}\nn = {loc[k]['n']}" for name,k in zip(names, keys)])
    ax.tick_params(axis="x", length=0, pad=3, labelsize=7)
    ratio = sk["cor_median_abs_ddg"] / sk["sur_median_abs_ddg"]
    c.text(143, 157, f"{ratio:.1f}×   " + _p_value(sk["cor_vs_sur_mannwhitney_p"], 3).replace("P", "$P$"),
           7.3, weight="semibold", ha="center")
    c.art.plot([64, 64, 221, 221], [171, 167, 167, 171], color=RAW, lw=.65)

    ax = d.plot_axes(302, 178, 500, 255)
    ax.set(xlim=(-.55, 3.95), ylim=(0, 4.15), ylabel="|ΔΔΔG| (kcal/mol)", yticks=[0, 1, 2, 3, 4])
    _major_grid(ax, "y")
    positions, ticklabels = [], []
    for j, (dataset, prob) in enumerate(((data["skempi_2mut_points"], sk["cross_vs_within_mannwhitney_p"]),
                                         (data["skempi_matched_points"], sk["matched"]["p"]))):
        start = 2.4 * j
        left = 302 + (start + .55) / 4.5 * 198
        right = left + 198 / 4.5
        d.art.plot([left, left, right, right], [175, 171, 171, 175], color=RAW, lw=.65)
        d.text((left + right) / 2, 161, rf"$P$ = {prob:.4f}", 7.1, ha="center")
        d.group(left - 13, right + 13, 276, ("Pooled", "Assay-matched")[j])
        for i, (side, color) in enumerate((("cross", BLUE), ("within", ORANGE))):
            vals = dataset[side + "_values" if j else side]
            x = start + i
            med = sk["matched"][side + "_median"] if j else sk[side + "_2mut_median_abs_dddg"]
            _observation_strip(ax, x, vals, med, color, rng)
            # White backing keeps the numeric summary legible over dense observations.
            ax.annotate(f"{med:.3f}", (x, med), (0, 11), textcoords="offset points", ha="center",
                        color=color, fontsize=7, weight="semibold", bbox=dict(fc=WHITE, ec="none", pad=.5))
            positions.append(x)
            ticklabels.append(f"{side.capitalize()}\nn = {len(vals)}")
    ax.set_xticks(positions, ticklabels)
    ax.tick_params(axis="x", length=0, pad=3, labelsize=7)

    dyn, dc = data["dynatph_points"], data["dynatph_crystal_summary"]
    rho, prob = dc["spearman_cryst_res45_b_vs_md_sum"], dc["p_cryst_res45_b_vs_md_sum"]
    e.text(40, 307, rf"n = {len(dyn)} · $\rho$ = {_number(rho,3,True)}    " +
           _p_value(prob, 3).replace("P", "$P$"), 7.2, color=SLATE)
    ax = e.plot_axes(50, 324, 243, 404)
    ax.scatter([r["cryst_res45_b"] for r in dyn], [r["md_sum"] for r in dyn],
               s=13, alpha=.50, c=BLUE, edgecolors=WHITE, linewidths=.32)
    ax.set(xlabel="Crystal CDR3β residue pairs", ylabel="MD occupancy sum\n(final 10 ns)")
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5, integer=True))
    _major_grid(ax, "y")

    f.text(286, 307, f"n = {dc['n_matched_with_kd']} (full affinity graph: cycle rank = 1)", 7.1, color=SLATE)
    ax = f.plot_axes(350, 327, 499, 402)
    labels = ["MD occupancy sum", "Crystal heavy atoms", "Crystal CDR3β pairs", "Crystal CDR3α+β pairs"]
    _row_axis(ax, labels, (-.35, .04), r"Spearman $\rho$ with $\log_{10} K_{\mathrm{d}}$", [-.3, -.2, -.1, 0])
    ax.xaxis.label.set_size(10)
    ax.axvline(0, color=INK, lw=.7)
    for i, (key, color) in enumerate(zip(("md_sum", "cryst_atom45", "cryst_res45_b", "cryst_res45"),
                                         (ORANGE, SLATE, SLATE, BLUE))):
        rho, prob = (dc[p + key + "_vs_log10kd"] for p in ("spearman_", "p_"))
        _rule(ax, rho, i, 0, i, color=color, lw=1.1)
        _dot(ax, rho, i, color, ms=4.3)
        ptxt = f"{prob:.3f}" if prob > .001 else f"{prob * 1e4:.1f} × 10⁻⁴"
        ax.annotate(rf"{_number(rho)} · $P$ = {ptxt}", (rho, i), (12 if i == 3 else 3, 4), textcoords="offset points",
                    ha="right" if i == 0 else "center", color=color, fontsize=7, weight="bold" if i == 3 else "normal")
    return fig, panels, size, pad


# ---- Figure 5 ----
def build_figure_five(fig345: dict):
    data = fig345["fig5_templates"]
    rows_all = data["paired_rows"]
    groups = (
        [r for r in rows_all if not r["any_post"]],
        [r for r in rows_all if r["pair_class"] == "peptide_mutant" and r["both_post"]],
        [r for r in rows_all if r["pair_class"] == "tcr_mutant" and r["both_post"]],
    )
    fig, panels, size, pad = _canvas_50()
    p_a, p_b, p_c, p_d = panels

    # A: experimental design
    ax = p_a.art
    summary = data["paired_summary"]
    sham = summary["wt_sham_seed_dispersion"]
    p_a.tag()
    p_a.text(28, 14, "Paired predictions", 7.6, weight="semibold")
    p_a.text(173, 14, "WT seed sham", 7.6, weight="semibold")
    _rule(ax, 166, 24, 166, 109)
    for i, gaps in enumerate(((), (3,), (1, 7), (5,))):
        for j in range(9):
            if j not in gaps:
                fc = (ORANGE if i > 1 else TEAL) if j == 4 else ("#7CA6C7" if (i + j) % 3 else "#AEC8DA")
                ax.add_patch(Rectangle((13 + 3.7 * j, 51 + 4.2 * i), 3, 2.8, ec="none", fc=fc))
    p_a.text(30, 80, "Same MSA", 7.2, ha="center", weight="semibold")
    p_a.text(30, 91, "WT → mutant", 7.2, ha="center", color=SLATE)
    _rule(ax, 48, 58.5, 61, 58.5, color=RAW, lw=0.8)
    _rule(ax, 61, 40, 61, 81, color=RAW, lw=0.8)
    for y, color, enabled in ((40, BLUE, True), (81, ORANGE, False)):
        _arrow(ax, (61, y), (76, y), color)
        _template_array(ax, 88, y, enabled)
        p_a.text(102, y - 3, "Templates " + ("ON" if enabled else "OFF"), 7.5, weight="semibold", color=color)
        p_a.text(100, y + 8, "Whole complex" if enabled else "All chains cleared", 7.2, color=SLATE)
    pooled = sham["jaccard_shift_median"]
    x0, span = 197, 27
    _rule(ax, x0 + span * pooled, 28, x0 + span * pooled, 70, color=TEAL, ls=DASH, lw=.85)
    for i, pdb in enumerate(("8GVB", "7OW5", "8EN8")):
        vals = [r["jaccard_shift"] for r in data["wt_sham_rows"] if r["pdb"] == pdb]
        y = 33 + 16 * i
        p_a.text(173, y, pdb, 6.8, color=SLATE)
        for val, dy in zip(vals, (-2.6, 0, 2.6)):
            _dot(ax, x0 + span * val, y + dy, BLUE, ms=2.6)
        p_a.text(248, y, f"{np.median(vals):.1%}", 6.8, ha="right")
    p_a.text(210, 79, f"Pooled median {pooled:.1%}", 6.8, color=TEAL, ha="center")
    sham_rows = data["wt_sham_rows"]
    n_pdbs = len({r["pdb"] for r in sham_rows})
    n_seeds = len({r[k] for r in sham_rows for k in ("seed_a", "seed_b")})
    p_a.text(210, 97, f"{sham['n_pairs']} WT seed pairs\n({n_pdbs} PDBs × {n_seeds} seeds)", 7, ha="center")
    _rule(ax, 9, 113, 246, 113)
    p_a.text(11, 125, f"{summary['n_paired_on_off_evaluated']} crystal pairs", 7.6, weight="semibold")
    p_a.text(245, 125, "Cutoff · 30 Sep 2021", 7.2, ha="right", color=SLATE)
    p_a.text(11, 141, "Pre-cutoff", 7.2, color=SLATE)
    p_a.text(76, 141, "Post-cutoff", 7.2, color=SLATE)
    _rule(ax, 116, 141, 241, 141, color=LIGHT, lw=0.45)
    for x, step, k, color in zip((15, 79, 207), (7.6, 7.1, 7.1), STRATA, COHORT):
        for j in range(summary["strata"][k]["n_pairs"]):
            _dot(ax, x + j * step, 153, color, "D", 3.4)
    for x, k, desc, color in zip((11, 76, 191), STRATA, ("pairs", "peptide mutants", "TCR mutants"), COHORT):
        p_a.text(x, 166, f"{summary['strata'][k]['n_pairs']} {desc}", 7.2, color=color)

    # B: group medians
    dispersion = summary["diffusion_sample_dispersion"]
    p_b.tag()
    p_b.key(282, 14, "Templates ON", BLUE, "o", size=7.2)
    p_b.key(362, 14, "Templates OFF", ORANGE, "s", hollow=True, size=7.2)
    p_b.text(501, 14, "Group medians", 7.2, ha="right", color=SLATE)
    _rule(p_b.art, 265, 29, 276, 29, color=INK, lw=0.95, ls=DASH)
    p_b.text(280, 29, "Crystal", 7.2)
    _rule(p_b.art, 319, 29, 332, 29, color=TEAL, lw=0.85, ls=(0, (1.2, 1.6)))
    p_b.text(336, 29, f"WT sham ({sham['cdr3b_shift_median']:.3f} Å · {sham['jaccard_shift_median']:.1%})", 7.0)
    p_b.art.add_patch(Rectangle((283, 37.4), 11, 5.2, ec="#ACBAC6", fc="#E3E8EC", lw=0.4))
    p_b.text(298, 40, f"Intra-seed ({dispersion['on']['n']}/arm)", 7.2)
    specs = (
        (289, 375, "cdr3b_shift", "exp_c3b", "cdr3b_shift_median", (.10, 16), (.2, 1, 5, 10), "CDR3β loop shift (Å)"),
        (413, 500, "jaccard", "exp_jac", "jaccard_shift_median", (0, 100), (0, 25, 50, 75, 100), "Contact turnover (%)"),
    )
    for left, right, key, expkey, refkey, ylim, yticks, label in specs:
        ax_b = p_b.plot_axes(left, 51, right, 124)
        is_shift = key == "cdr3b_shift"
        scale = 1 if is_shift else 100
        if is_shift:
            ax_b.set_yscale("log")
            ax_b.minorticks_off()
        ax_b.set(xlim=(-0.47, 2.47), ylim=ylim, ylabel=label)
        ax_b.yaxis.label.set_size(7.2)
        ax_b.yaxis.labelpad = 2
        ax_b.set_yticks(yticks, [f"{v:g}" for v in yticks])
        ax_b.tick_params(axis="y", labelsize=7.2, pad=2)
        ax_b.set_xticks(range(3), [f"{name}\n(n={len(group)})" for name, group in zip(("Pre", "Pep.", "TCR"), groups)])
        ax_b.tick_params(axis="x", labelsize=7.2, length=0, pad=4)
        low, high = sorted(dispersion[arm][refkey] for arm in ("on", "off"))
        ax_b.axhspan(low * scale, high * scale, ec="#BAC6D0", lw=0.35, fc="#E3E8EC", zorder=0)
        ax_b.axhline(sham[refkey] * scale, ls=(0, (1.2, 1.6)), color=TEAL, lw=0.9, zorder=1)
        for i, (k, group) in enumerate(zip(STRATA, groups)):
            field = "c3b" if is_shift else "jac"
            for jitter, row in zip(np.linspace(-.12, .12, len(group)), group):
                xs = [i - .17 + jitter, i + .17 + jitter]
                ys = [row[f"{arm}_{field}"] * scale for arm in ("on", "off")]
                ax_b.plot(xs, ys, color=RAW, lw=.55, alpha=.35, solid_capstyle="butt", zorder=1.5)
                ax_b.scatter(xs, ys, c=[BLUE, ORANGE], s=5, alpha=.45, linewidths=0, clip_on=False)
            on, off = (summary["strata"][k][f"{arm}_{key}_med"] * scale for arm in ("on", "off"))
            crystal = np.median([r[expkey] for r in group]) * scale
            _rule(ax_b, i - 0.33, crystal, i + 0.33, crystal, color=INK, lw=0.92, ls=DASH, zorder=2)
            _rule(ax_b, i - 0.17, on, i + 0.17, off, color=RAW, lw=0.85, zorder=3)
            _dot(ax_b, i - 0.17, on, BLUE, ms=4.5, zorder=4, clip_on=False)
            _dot(ax_b, i + 0.17, off, ORANGE, "s", 4.3, hollow=True, zorder=4, clip_on=False)
    _rule(p_b.art, 264, 149, 501, 149)
    p_b.text(265, 158, f"Peptide shift: Crystal {summary['strata']['all']['exp_pep_shift_med']:.3f} Å"
             f" · WT sham {sham['pep_ca_shift_median']:.3f} Å", 7.2)
    post_pep = summary["strata"]["peptide_mutant_both_post"]
    p_b.text(265, 171, rf"Paired $P$ (post-peptide): CDR3β {post_pep['wilcoxon_p_cdr3b_on_vs_off']:.4f}"
             f" · Turnover {post_pep['wilcoxon_p_turnover_on_vs_off']:.4f}", 7.2, color=SLATE)

    # C: directional cosine
    s_str = summary["strata"]
    ref = data["precomp_183_summary"]
    nref = ref["_audit_counts"]["exp_docked_asu_rows"]
    p_c.tag()
    _rule(p_c.art, 29, 193, 40, 193, color=RAW, lw=0.55)
    p_c.text(43, 193, "Pair", 7.2)
    _rule(p_c.art, 68, 193, 79, 193, color=INK, lw=2.0)
    p_c.text(83, 193, "Median", 7.2)
    p_c.key(124, 193, f"AF3-ON ref. ({nref} pairs)", INK, "D", hollow=True, size=7.2)
    ax_c = p_c.plot_axes(42, 207, 242, 291)
    positions = ((0, 0.8), (1.65, 2.45), (3.3, 4.1))
    lo, hi = -0.43, 4.36
    ax_c.set(xlim=(lo, hi), ylim=(-0.87, 0.87), ylabel="Peptide directional cosine")
    ax_c.set_yticks([-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75], ["−0.75", "−0.50", "−0.25", "0", "0.25", "0.50", "0.75"])
    ax_c.yaxis.label.set_size(7.3)
    ax_c.tick_params(axis="y", pad=2, labelsize=7.2)
    ax_c.set_xticks(np.ravel(positions), ["ON", "OFF"] * 3)
    ax_c.tick_params(axis="x", length=0, pad=4, labelsize=7.2)
    ax_c.axhline(0, color=RAW, lw=0.75, ls=DASH, zorder=0)
    precomp_keys = ("peptide_mutant__pre_only", "peptide_mutant__both_post", "tcr_mutant__both_post")
    for k, group, xs, color, refkey, name in zip(STRATA, groups, positions, COHORT, precomp_keys, ("Pre-cutoff", "Post peptide", "Post TCR")):
        for row in group:
            ax_c.plot(xs, [row["on_cos"], row["off_cos"]], color=color, lw=0.65, alpha=0.44, marker="o", ms=2.1, mew=0)
        meds = [s_str[k][f"{arm}_pep_cos_med"] for arm in ("on", "off")]
        ax_c.plot(xs, meds, color=WHITE, lw=3.3, zorder=3)
        ax_c.plot(xs, meds, color=color, lw=1.85, marker="o", ms=3.7, zorder=4)
        _dot(ax_c, xs[0] - 0.23, ref[refkey]["pep_cos_median"], INK, "D", 4, hollow=True, zorder=5)
        for x, v in zip(xs, meds):
            p_c.text(42 + (x - lo) * 200 / (hi - lo), 312, f"{v:+.3f}".replace("-", "−"), 7.2, ha="center", color=color)
        p_c.group(42 + (xs[0] - lo) * 200 / (hi - lo) - 11, 42 + (xs[1] - lo) * 200 / (hi - lo) + 11, 321, name)
        ref_val = f"{ref[refkey]['pep_cos_median']:+.3f}".replace("-", "−")
        prefix = "Pep. ref." if k == "pre_only" else "Ref."
        p_c.text(42 + (sum(xs) / 2 - lo) * 200 / (hi - lo), 345, f"{prefix} {ref_val}", 7.2, ha="center", color=SLATE)
    p_c.text(11, 312, "Med.", 7.2, color=SLATE)

    # D: exemplars
    p_d.tag()
    p_d.key(283, 193, "Crystal", INK, "D", size=7.2)
    p_d.key(330, 193, "Templates ON", BLUE, "o", size=7.2)
    p_d.key(410, 193, "Templates OFF", ORANGE, "s", hollow=True, size=7.2)
    by_id = {r["pair"]: r for r in rows_all}
    rows_ex = [by_id[k] for k in ("1AO7->1QRN", "8YIV->8YJ2", "8RLT->8RLU", "9PBG->9PBH")]
    yrows = (218, 256, 287, 315)
    for row, y0 in zip(rows_ex, (205, 243, 282, 304)):
        x = 263
        p_d.text(x, y0, row["pair"].replace("->", " → "), 7.2, weight="semibold")
        if row is rows_ex[0]:
            lines = [f"Pep. ON {row['on_pep']:.3f} Å", f"cryst. {row['exp_pep']:.3f} Å",
                     f"ON turnover {row['on_jac']:.0%}"]
        else:
            lines = [f"β {row['on_c3b']:.2f} → {row['off_c3b']:.2f} Å"]
            if row is rows_ex[1]:
                lines += [f"cryst. β {row['exp_c3b']:.3f} Å", f"Pep. {row['on_pep']:.2f} → {row['off_pep']:.2f} Å"]
            if row is rows_ex[3]:
                lines.append(f"cryst. β {row['exp_c3b']:.3f} Å")
        for i, label in enumerate(lines, 1):
            p_d.text(x, y0 + 8.6 * i, label, 6.8, color=SLATE)
    cols = (
        (346, 388, "pep", (.072, 15), (.1, 1, 10), "Peptide shift\n(Å, log)"),
        (399, 443, "c3b", (.072, 15), (.1, 1, 10), "CDR3β shift\n(Å, log)"),
        (455, 502, "wterr", (.22, .98), (.3, .6, .9), "WT peptide\nRMSD (Å)"),
    )
    for left, right, k, xlim, ticks, label in cols:
        ax_d = p_d.plot_axes(left, 204, right, 324)
        ax_d.set(xlim=xlim, ylim=(324, 204), xlabel=label)
        ax_d.xaxis.label.set_size(7.2)
        if k != "wterr":
            ax_d.set_xscale("log")
            ax_d.minorticks_off()
        ax_d.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax_d.tick_params(axis="x", labelsize=7.2, pad=2)
        ax_d.set_yticks([])
        ax_d.spines["left"].set_visible(False)
        _major_grid(ax_d, "x")
        for row, y in zip(rows_ex, yrows):
            on, off = (row[f"{arm}_{k}"] for arm in ("on", "off"))
            _rule(ax_d, on, y - 3, off, y + 3, color=RAW, lw=0.83, zorder=2)
            _dot(ax_d, on, y - 3, BLUE, ms=4, zorder=3)
            _dot(ax_d, off, y + 3, ORANGE, "s", 3.8, hollow=True, zorder=3)
            if k != "wterr":
                _dot(ax_d, row["exp_" + k], y, INK, "D", 3.2, zorder=4)
    for y in (237, 276, 298):
        _rule(p_d.art, 263, y, 502, y, color=GUIDE, lw=.4)
    return fig, panels, size, pad


# ---- Graphical Abstract ----
def build_graphical_abstract(fig345: dict, repertoire: dict):
    size = (5.5, 5.5)
    w, h, pad = size[0] * 72, size[1] * 72, 0.08 * 72
    fig = plt.figure(figsize=size, dpi=DPI)
    bounds = ((pad, pad, w - pad, 122), (pad, 126, w - pad, 278), (pad, 282, w - pad, h - pad))
    panels = [Panel(fig, str(i), b, w, h) for i, b in enumerate(bounds, 1)]
    p1, p2, p3 = panels

    def band_head(p, fill, name, source=None):
        x, y, r, bt = p.bounds
        _block(p.art, x, y, r - x, bt - y, fill, -5)
        p.text(x + 9, y + 12, f"{p.letter}.  {name}", 10.65, weight="bold")
        if source:
            p.text(r - 9, y + 12.5, source, 6.95, color=SLATE, ha="right")

    # Band 1
    band_head(p1, WARM, "Bipartite cycle identifiability")
    p1.text(17, 36, "Star assay", 8.4, weight="semibold")
    p1.text(140, 36, "Rank 0", 7.15, ha="right", color=ORANGE)
    p1.text(246, 36, "Four-corner cycle", 8.4, weight="semibold")
    p1.text(378, 36, "Rank 1", 7.15, ha="right", color=BLUE)
    p1.text(16, 54, "TCR", 6.6, color=SLATE)
    p1.text(16, 83, "pMHC", 6.6, color=SLATE)
    for x, c in ((51, ORANGE), (91, BLUE), (131, TEAL)):
        _rule(p1.art, x, 61, x, 78, color=SLATE, lw=1.35, zorder=0.1)
        _molecular_icon(p1.art, "tcr", x, 54, 0.90, c)
        _molecular_icon(p1.art, "pmhc", x, 83, 0.92, c)
    p1.text(82, 101, "42–71%", 10.7, ha="center", weight="bold", color=ORANGE)
    p1.text(82, 113, "Marginal and germline variance", 7.15, ha="center")
    for x in (266, 353):
        _rule(p1.art, x, 59, x, 81, color=ORANGE, lw=1.05, ls=DASH, zorder=0.05)
    _rule(p1.art, 270, 61, 349, 80, color=BLUE, lw=1.4, zorder=0.15)
    _rule(p1.art, 349, 61, 270, 80, color=WARM, lw=3.6, zorder=0.28)
    _rule(p1.art, 349, 61, 270, 80, color=BLUE, lw=1.4, zorder=0.3)
    for x, beta, pep in ((266, ORANGE, BLUE), (353, BLUE, ORANGE)):
        _molecular_icon(p1.art, "tcr", x, 54, 0.95, beta)
        _molecular_icon(p1.art, "pmhc", x, 83, 0.96, pep)
    _arrow(p1.art, (148, 72), (232, 72), SLATE)
    p1.text(189, 59.5, "Crossed 2 × 2 swap", 7.8, ha="center", weight="semibold")
    for y, label, col, st in ((87.5, "Cognate", BLUE, "-"), (98.5, "Swapped", ORANGE, DASH)):
        _rule(p1.art, 166, y, 179, y, color=col, lw=1.05, ls=st)
        p1.text(184, y, label, 6.8, color=SLATE)
    p1.text(309.5, 99.5, r"$c_{\mathrm{rank}} = m - v + c$", 9.4, ha="center")
    _block(p1.art, 245, 106.5, 129, 12.5, "#E4EBF0")
    p1.text(309.5, 112.7, "aᵣ, bₚ, V × HLA cancel", 7.7, ha="center", color=BLUE)

    # Band 2
    rep, wang, bio = fig345["pillar1_summary"], fig345["fig3_wang"], fig345["fig4_biophysics"]
    band_head(p2, COOL, "Crossed recognition regimes")
    _rule(p2.art, 177, 150, 177, 248, lw=0.65)
    p2.text(17, 156, "Repertoire", 8.8, weight="bold")
    p2.text(188, 156, "Isogenic & soluble", 8.8, weight="bold")
    p2.text(17, 168, f"IMMREP23 · {rep['immrep_same_hla_tetrads']:,} tetrads", 7.05, color=SLATE)
    p2.text(188, 168, "Wang–Garcia B27 · top ranked", 7.05, color=SLATE)
    for x, ligand, beta in ((42, ORANGE, ORANGE), (87, BLUE, TEAL), (132, TEAL, BLUE)):
        _complex_icon(p2.art, x, 196, 1.02, beta, ligand)
    _complex_icon(p2.art, 213, 198, 1.24, ORANGE, BLUE, alternate=True)
    for start, end in (((224, 193), (244, 180)), ((226, 200), (243, 204))):
        _rule(p2.art, *start, *end, color=RAW, lw=0.65)
    p2.art.add_patch(Circle((222, 196), 4.7, ec=ORANGE, fc="none", lw=1.05, zorder=4))
    p2.art.add_patch(Circle((255, 192), 14.3, ec=RAW, fc=WHITE, lw=0.85))
    _contact_icon(p2.art, 255, 192)
    p2.text(277, 185, "CDR3β swap", 7.9, color=ORANGE, weight="semibold")
    p2.text(277, 196, "Contacts <4.5 Å", 7.25)
    p2.text(277, 207, "Fixed HLA-B*27:05", 6.85, color=SLATE)

    acc = rep["immrep_pdockq2_acc"]
    oof = repertoire["immrep23_tetrad_oof"]["auroc_oof"]
    iptm = next(r["sym_auc"] for r in wang["summary"]["sample_sensitivity"]["univariate"]
                if r["selection"] == "top" and r["feature"] == "interface_iptm")
    full = wang["summary"]["auc_full"]
    gain = next(r["delta"] for r in wang["summary"]["sample_sensitivity"]["gains"] if r["baseline"] == "seq" and r["selection"] == "top")

    def score_track(x, y, width, frac, col):
        _block(p2.art, x, y - 2.2, width, 4.4, "#D7E1E9")
        _block(p2.art, x, y - 2.2, width * frac, 4.4, col, 1)
        _rule(p2.art, x + width * 0.5, y - 3.15, x + width * 0.5, y + 3.15, color=SLATE, lw=0.55, zorder=2)

    for y, name, value, num in ((226, "pDockQ2 accuracy", acc, f"{acc:.1%}"), (240, "OOF AUROC", oof, f"{oof:.3f}")):
        p2.text(17, y, name, 6.85)
        score_track(89, y, 47, value, BLUE)
        p2.text(166, y, num, 7.55, ha="right", weight="semibold", color=BLUE)
    for y, name, value, col in ((226, "Interface ipTM", iptm, RAW), (240, "Model + contacts", full, ORANGE)):
        p2.text(188, y, name, 6.85)
        score_track(252, y, 46, value, col)
        p2.text(325.5, y, f"{value:.3f}", 7.35, color=col, weight="semibold", ha="right")
    p2.text(314, 216, "AUROC", 6.8, ha="center", color=SLATE)
    _rule(p2.art, 331, 219, 331, 244, lw=0.55)
    p2.text(357, 216, "vs. sequence", 6.8, ha="center", color=SLATE)
    p2.text(357, 228, f"+{gain:.3f}", 8.35, ha="center", weight="bold", color=ORANGE)
    p2.text(357, 240, "bits/tetrad", 6.55, ha="center", color=SLATE)
    _rule(p2.art, 17, 249.5, 379, 249.5, lw=0.55)

    _rule(p2.art, 19, 257.7, 19, 271.7, color=RAW, lw=0.6)
    _rule(p2.art, 19, 271.7, 41, 271.7, color=RAW, lw=0.6)
    t_s = np.linspace(-9, 11, 55)
    for amp, col in ((7, LIGHT_BLUE), (10, BLUE)):
        resp = amp * (1 - np.exp(-np.maximum(t_s + 6, 0) / 3.1))
        post = t_s > 2
        resp[post] = amp * (1 - np.exp(-8 / 3.1)) * np.exp(-(t_s[post] - 2) / 12)
        p2.art.plot(29 + t_s, 269.7 - resp, color=col, lw=0.9)
    p2.text(48, 258.5, "ATLAS A6 · SPR coupling", 7.1, weight="bold")
    rho_spr = bio["atlas_eval"]["univariate_correlations"]["plddt_cdr3a_mean"]["spearman_signed_dddg"]
    p2.text(48, 270, rf"CDR3α pLDDT    $\rho = {_number(rho_spr)}$", 7.05)
    _contact_icon(p2.art, 202, 264)
    p2.text(219, 258.5, "SKEMPI-TCR · Mutational energy", 7.1, weight="bold")
    loc = bio["skempi_locations"]
    p2.text(219, 270, f"Core/surface    {loc['COR']['median'] / loc['SUR']['median']:.1f}×", 7.05)

    # Band 3
    t_d = fig345["fig5_templates"]
    sd_p = t_d["paired_summary"]
    sham, all_pairs = sd_p["wt_sham_seed_dispersion"], sd_p["strata"]["all"]
    pep = sd_p["strata"]["peptide_mutant_both_post"]
    band_head(p3, MIST, "Seed noise and template sensitivity", f"TCR3d · {sd_p['n_paired_on_off_evaluated']} crystal pairs")
    _rule(p3.art, 192, 305, 192, 380, lw=0.6)
    p3.text(17, 313, "Seed noise vs. mutation", 7.7, weight="semibold")
    p3.text(202, 313, f"Post-cutoff peptide mutants (n = {pep['n_pairs']})", 7.7, weight="semibold")
    p3.text(95, 330, f"WT seed pairs ({sham['n_pairs']})", 6.85, ha="center", color=TEAL)
    p3.text(159, 330, f"Crystal pairs ({all_pairs['n_pairs']})", 6.85, ha="center", color=SLATE)
    p3.text(17, 347, "Contact turnover", 6.9)
    p3.text(17, 371, "Peptide shift", 6.9)
    crystal_turn = np.median([r["exp_jac"] for r in t_d["paired_rows"]])
    for x, turnover, shift, col in ((95, sham["jaccard_shift_median"], sham["pep_ca_shift_median"], TEAL), (159, crystal_turn, all_pairs["exp_pep_shift_med"], SLATE)):
        for y, value, frac in ((347, f"{turnover:.1%}", turnover), (371, f"{shift:.3f} Å", shift / 0.5)):
            p3.text(x, y, value, 7.65, color=col, ha="center", weight="semibold")
            _block(p3.art, x - 19, y + 6.2, 38, 2.9, "#D9E2E8")
            _block(p3.art, x - 19, y + 6.2, 38 * frac, 2.9, col, 1)
    p3.text(376, 326, "CDR3β shift (Å)", 7, ha="right", color=SLATE)
    ref_c3b = np.median([r["exp_c3b"] for r in t_d["paired_rows"] if r["pair_class"] == "peptide_mutant" and r["both_post"]])
    for y, label, value, col in ((342, "Templates ON", pep["on_cdr3b_shift_med"], BLUE), (359, "Templates OFF", pep["off_cdr3b_shift_med"], ORANGE), (376, "Crystal", ref_c3b, SLATE)):
        if label == "Crystal":
            outline = np.array([[-6, 2], [-3, -4], [2, -6], [6, -2], [5, 4], [0, 6]]) * 0.94
            p3.art.fill(210 + outline[:, 0], y + outline[:, 1], fc="#DBE8EF", ec=SLATE, lw=0.7)
            for dx, dy in outline[[0, 1, 2, 3, 5]]:
                _rule(p3.art, 210 + dx, y + dy, 210 + 0.6 * 0.94, y + 0.7 * 0.94, color=RAW, lw=0.53)
        else:
            _template_array(p3.art, 209.3, y + 0.4, label.endswith("ON"))
        p3.text(226, y, label, 6.8)
        _rule(p3.art, 284, y, 344, y, color="#DEE5EA", lw=0.95)
        _rule(p3.art, 284, y, 284 + 60 * value / 1.8, y, color=col, lw=1.8)
        _dot(p3.art, 284 + 60 * value / 1.8, y, col, ms=3.6)
        p3.text(377, y, f"{value:.3f}", 7.65, color=col, ha="right", weight="semibold")
    return fig, panels, size, pad


def _visible_labels(ax):
    yield from ax.texts
    yield ax.title
    legend = ax.get_legend()
    if legend is not None and legend.get_visible():
        yield legend.get_title()
        yield from legend.get_texts()
    if ax.axison:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_visible():
                yield axis.label
                yield axis.get_offset_text()
                lo, hi = sorted(axis.get_view_interval())
                for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                    if lo - 1e-10 <= tick.get_loc() <= hi + 1e-10:
                        yield tick.label1
                        yield tick.label2
    for child in ax.child_axes:
        yield from _visible_labels(child)


def _audit_figure(base: Path, fig, panels: list[Panel], size: tuple[float, float], pad_pt: float) -> str:
    w_pt, h_pt = np.multiply(size, 72)
    min_size = 6.5 if base.name == "graphical_abstract" else 6.8
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels, sizes = [], []
    artists = [(p.letter, t) for p in panels for ax in p.axes for t in _visible_labels(ax)]
    artists.extend(("figure", t) for t in fig.texts)
    for legend in fig.legends:
        artists.extend(("legend", t) for t in [legend.get_title(), *legend.get_texts()])
    for owner, artist in artists:
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        # Measure the label itself; Annotation.get_window_extent also includes its leader.
        x0, y0, x1, y1 = mpl.text.Text.get_window_extent(artist, renderer).extents * 72 / fig.dpi
        box = fitz.Rect(x0, h_pt - y1, x1, h_pt - y0)
        if not fitz.Rect(0, 0, w_pt, h_pt).contains(box):
            raise ValueError(f"{base.name}: {artist.get_text()!r} outside the page at {box}")
        labels.append((f"{owner} {artist.get_text()}", box))
        sizes.append(artist.get_fontsize())
    for (label_a, ba), (label_b, bb) in combinations(labels, 2):
        # Require a quarter point of clearance between every pair of label boxes.
        ov = (ba + (-0.25, -0.25, 0.25, 0.25)) & bb
        if not ov.is_empty:
            raise ValueError(f"{base.name}: label overlap {label_a!r}, {label_b!r} at {ov}")

    with fitz.open(base.with_suffix(".pdf")) as pdf:
        page = pdf[0]
        # Compare the physical PDF coordinates as decimals before MuPDF casts to float32.
        expected_box = [Decimal(0), Decimal(0), *(Decimal(str(v)) * 72 for v in size)]
        box_type, box = pdf.xref_get_key(page.xref, "MediaBox")
        if (len(pdf) != 1 or box_type != "array" or [Decimal(v) for v in box.strip("[]").split()] != expected_box
                or page.rotation or page.cropbox != page.mediabox):
            raise ValueError(f"{base.name}: unexpected PDF page geometry {box}")
        fonts = page.get_fonts()
        if not fonts or any(ext != "ttf" or kind != "Type0" or not pdf.extract_font(xref)[3]
                            for xref, ext, kind, *_ in fonts):
            raise ValueError(f"{base.name}: expected embedded Type0 TrueType fonts")
        # Verify the rendered glyph sizes too, including scripted mathtext.
        spans = [span for span in page.get_texttrace() if span["chars"]]
        if not spans:
            raise ValueError(f"{base.name}: PDF contains no text")
        sizes.extend(s["size"] for s in spans)
    if min(sizes) < min_size - 1e-5:
        raise ValueError(f"{base.name}: minimum font {min(sizes):.3f} pt below {min_size} pt")

    svg = ET.parse(base.with_suffix(".svg")).getroot()
    tags = {node.tag.split("}")[-1] for node in svg.iter()}
    external_use = any(
        node.tag.endswith("}use") and not node.attrib.get("{http://www.w3.org/1999/xlink}href",
                                                          node.attrib.get("href", "")).startswith("#")
        for node in svg.iter()
    )
    if "path" not in tags or tags & {"image", "feImage", "foreignObject"} or external_use:
        raise ValueError(f"{base.name}: SVG must be pure vector")
    with Image.open(base.with_suffix(".png")) as png:
        dpi = png.info.get("dpi", ())
        # PNG pHYs represents resolution in whole pixels per metre.
        if png.size != tuple(round(v * DPI) for v in size) or dpi != (round(DPI / .0254) * .0254,) * 2:
            raise ValueError(f"{base.name}: PNG size/resolution mismatch {png.size}, {dpi}")
    return (f"{len(labels)} labels, 0 overlaps, min font {min(sizes):.2f} pt; "
            f"{size[0]} × {size[1]} in, {len(fonts)} embedded Type0 TrueType fonts, vector SVG, 300-DPI PNG")


def render_all_figures(paths: TCR3dPaths, stems=None) -> list[Path]:
    """Render Figures 1-5 and Graphical Abstract from exported figure JSON payloads."""
    set_style()
    paths.ensure_dirs()
    fig12 = json.loads((paths.figures_dir / "fig12_data.json").read_text())
    fig345 = json.loads((paths.figures_dir / "fig345_data.json").read_text())

    jobs = (
        ("fig1_identifiability_concept", build_figure_one, (fig12,), "fig12"),
        ("fig2_repertoire_cycles", build_figure_two, (fig12,), "fig12"),
        ("fig3_wang_b27_gain", build_figure_three, (fig345,), "tcr3d-fig35"),
        ("fig4_biophysical_cycles", build_figure_four, (fig345,), "tcr3d-fig4-ga"),
        ("fig5_template_ablation", build_figure_five, (fig345,), "tcr3d-fig35"),
        ("graphical_abstract", build_graphical_abstract, (fig345, fig12), "tcr3d-fig4-ga"),
    )

    written: list[Path] = []
    for stem, builder, args, salt in jobs:
        if stems is not None and stem not in stems:
            continue
        mpl.rcParams.update({"svg.hashsalt": salt})
        fig, panels, size, pad = builder(*args)
        try:
            base = paths.figures_dir / stem
            for ext in ("pdf", "svg", "png"):
                out_p = base.with_suffix(f".{ext}")
                fig.savefig(out_p, dpi=DPI, bbox_inches=None)
                written.append(out_p)
            msg = _audit_figure(base, fig, panels, size, pad)
            print(f"[Figure] {stem}: {msg} (PDF/SVG/PNG)")
        finally:
            plt.close(fig)
    return written
