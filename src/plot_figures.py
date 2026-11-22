"""Render all five manuscript figures plus the graphical abstract in PDF, SVG, and 300-DPI PNG with PyMuPDF verification."""

from __future__ import annotations

import json
import os
import tempfile
import xml.etree.ElementTree as ET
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
from matplotlib.transforms import Affine2D, Bbox
import numpy as np
from PIL import Image, ImageChops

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
    "proba_HQ": r"$P$(high quality)",
    "plddt_cdr3a": "CDR3α pLDDT",
    "plddt_cdr3b": "CDR3β pLDDT",
}
DECOMP = ("norm_ipae", "norm_ipde", "iptm_tcrpmhc", "pdockq2", "pdockq_AB", "plddt_cdr3a", "plddt_cdr3b")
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
    b = Panel(fig, "B", (pad, 189, 246, h - pad), w, h)
    c = Panel(fig, "C", (252, 189, w - pad, h - pad), w, h)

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
    for x, name in ((43, "TCR α/β"), (110, "pMHC")):
        a.text(x, 46.5, name, ha="center", color=SLATE)
    for i, (y, color) in enumerate(zip((66, 94, 122), (ORANGE, BLUE, TEAL))):
        ax.plot([54, 97], [y, y], color=ORANGE, lw=1.2)
        _receptor(ax, 43, y, i)
        _pmhc(ax, 110, y, color)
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
    a.text(82, 148, "C = s₁₁ − s₁₂ undefined", ha="center", size=7.5)
    a.text(82, 161.5, "Fitness aᵣ · Presentation bₚ", ha="center", color=SLATE, size=7.5)
    a.text(82, 172.5, "Confounded with binding", ha="center", color=ORANGE, size=7.5)
    a.text(253, 152, "C(s) = s₁₁ + s₂₂ − s₁₂ − s₂₁", 8.2, ha="center")
    a.text(253, 168, "⇒ aᵣ, bₚ, V × HLA cancel identically", 7.5, ha="center", color=BLUE)

    regimes = (
        ("Repertoire swaps", "Woods–Altin · IMMREP23"),
        ("Isogenic yeast / T cell", "HLA-B*27:05"),
        ("Biophysical & crystal", "4 ATLAS syst. · 22 TCR3d"),
    )
    for i, (name, detail) in enumerate(regimes, 1):
        y = 31 + (i - 1) * 46
        _tile(ax, 350, y, 146, 36, WHITE, "#D6E1EB")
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
        else:
            tr = Affine2D().translate(365, y + 18) + ax.transData
            ax.plot([358, 358, 373], [y + 12, y + 24, y + 24], color=SLATE, lw=0.65)
            _curve(ax, (-6, 3.7), [[(-5, 3.7), (-4, 3.7), (-3.2, 3.7)],
                   [(-2.3, -3.5), (0.5, -4.8), (2.2, -4.8)], [(3, -2.3), (5, 0.1), (7.3, 0.8)]], tr, edge=BLUE, lw=1.2)
        a.text(379, y + 12, f"{i}. {name}", 7.6, weight="semibold")
        a.text(379, y + 25, detail, 7.5, color=SLATE)

    # Panel B cycle ranks
    b.tag()
    b.key(35, 198, "Tested", BLUE)
    b.key(85, 198, "Cognate", ORANGE)
    graphs = data["repertoire_graphs"]
    pairs = [(f"woods_{k}_all_graph", f"woods_{k}_cognate_graph") for k in ("cresta", "supp3", "supp2")]
    pairs.append(("immrep23_tested_graph", "immrep23_cognate_graph"))
    ax_b = b.plot_axes(44, 215, 238, 312)
    ax_b.set(yscale="log", ylim=(1, 300000), xlim=(-0.5, 3.5), ylabel="Cycle rank (m − v + c)")
    ax_b.set_yticks([1, 10, 100, 1000, 10000, 100000], ["1", "10", "10²", "10³", "10⁴", "10⁵"])
    ax_b.minorticks_off()
    _major_grid(ax_b, "y")
    for i, pair in enumerate(pairs):
        for key, offset, color in zip(pair, (-0.18, 0.18), (BLUE, ORANGE)):
            value = graphs[key]["cycle_rank"]
            x = i + offset
            ax_b.bar(x, max(1, value) - 1, bottom=1, width=0.28, color=color, zorder=2)
            if value == 0:
                ax_b.plot(x, 1, marker="_", ms=8.8, mew=1.4, color=color, clip_on=False, zorder=3)
            ax_b.annotate(f"{value:,}", (x, max(1, value)), xytext=(0, 2.4), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, color=color)
    ax_b.set_xticks(range(4), ["CRESTA", "MHC-\nmatched", "IEDB", "IMMREP23"])
    ax_b.tick_params(axis="x", length=0, pad=4)
    b.group(50, 185, 337, "Woods–Altin")
    fraction = graphs[pairs[2][1]]["cycle_rank"] / graphs[pairs[2][1]]["m"]
    n_imm = graphs["immrep23_same_hla_tetrads"]
    b.text(12, 359, f"IEDB · {fraction:.1%} of cognate", 7.2, color=SLATE)
    b.text(241, 359, f"IMMREP23 · {n_imm:,} swaps", 7.2, ha="right", color=SLATE)

    # Panel C variance decomposition
    c.tag()
    c.key(277, 197, "Receptor", ORANGE)
    c.key(367, 197, "Additional pMHC", AMBER)
    c.key(277, 209, "Residual", LIGHT)
    c.key(367, 209, "V-prefix + HLA", TEAL, "D")
    ax_c = c.plot_axes(318, 222, 495, 335)
    rows = data["immrep23_decompositions"]
    y = np.arange(len(DECOMP))
    receptor_share = np.array([rows[k]["r2_tcr_only"] for k in DECOMP])
    additive = np.array([rows[k]["r2_additive"] for k in DECOMP])
    germline = [rows[k]["r2_vhla_scaffold"] for k in DECOMP]
    ax_c.barh(y - 0.14, receptor_share, height=0.30, color=ORANGE)
    ax_c.barh(y - 0.14, additive - receptor_share, left=receptor_share, height=0.30, color=AMBER)
    ax_c.barh(y + 0.20, 1 - additive, height=0.20, color=LIGHT)
    ax_c.plot(germline, y - 0.14, ls="none", marker="D", ms=4.9, color=TEAL, mec=WHITE, mew=0.6)
    ax_c.set(ylim=(len(y) - 0.5, -0.5), xlim=(0, 0.85), xlabel="Fraction of score variance (R²)")
    ax_c.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    ax_c.set_yticks(y, [METRIC[k] for k in DECOMP])
    ax_c.tick_params(axis="y", length=0)
    ax_c.spines["left"].set_visible(False)
    _major_grid(ax_c, "x")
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
    ax_a = a.plot_axes(45, 32, 243, 133)
    ax_a.set(ylim=(0.45, 0.85), xlim=(-0.48, 4.48), ylabel="Cognate vs. decoy AUROC")
    _major_grid(ax_a, "y")
    ax_a.axhline(0.5, color=RAW, lw=0.8, ls=(0, (3, 2.5)))
    ax_a.text(4.42, 0.492, "Random", ha="right", va="top", color=SLATE, fontsize=7.2)
    for i, values in enumerate(triples):
        positions = i + np.array([-0.24, 0, 0.24])
        ax_a.plot(positions, values, lw=0.95, color="#A5B3C1", zorder=2)
        ax_a.scatter(positions, values, s=27, c=(ORANGE, RAW, BLUE), ec=WHITE, lw=0.55, zorder=3)
    ax_a.set_yticks([0.50, 0.60, 0.70, 0.80], ["0.50", "0.60", "0.70", "0.80"])
    ax_a.set_xticks(range(5), ["CRESTA", "MHC-\nmatched", "IEDB", "pDockQ2", "ipTM"])
    ax_a.tick_params(axis="x", length=0, pad=4)
    a.group(48, 161, 157, "Woods–Altin")
    a.group(168, 241, 157, "IMMREP23")

    b.tag()
    b.key(279, 16, "Orientation accuracy", BLUE, "o")
    b.key(384, 16, "Canonical AUROC", TEAL, "s", hollow=True)
    n_tet = data["repertoire_graphs"]["immrep23_same_hla_tetrads"]
    b.text(282, 32, f"n = {n_tet:,}", 7.2, color=SLATE)
    rows_u = data["immrep23_tetrad_univariate"]
    keys = sorted((*DECOMP, "proba_HQ"), key=lambda k: rows_u[k]["accuracy"], reverse=True)
    ax_b = b.plot_axes(333, 43, 499, 148)
    ax_b.set(xlim=(0.48, 0.955), ylim=(len(keys) - 0.5, -0.5))
    ticks = [0.5, 0.6, 0.7, 0.8, 0.9]
    ax_b.set_xticks(ticks, [f"{x:.0%}" for x in ticks])
    ax_b.set_yticks(range(len(keys)), [METRIC[k] for k in keys])
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)
    top_ax = ax_b.secondary_xaxis("top")
    top_ax.set_xticks(ticks, [f"{x:.1f}" for x in ticks])
    top_ax.spines["top"].set_visible(False)
    top_ax.tick_params(length=0, pad=3)
    ax_b.axvline(0.50, color=RAW, lw=0.8, ls=(0, (3, 2.5)))
    _major_grid(ax_b, "x")
    for i, k in enumerate(keys):
        r = rows_u[k]
        acc, roc = r["accuracy"], r["auroc"]
        ax_b.plot([acc, roc], [i, i], color=LIGHT, lw=1.4)
        ax_b.plot(acc, i, "o", ms=4.4, color=BLUE)
        ax_b.plot(roc, i, "s", ms=4.4, mfc=WHITE, mec=TEAL, mew=1.15)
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
    d.text(495, 200, "Descriptive 95% CI", 7.2, ha="right", color=SLATE)
    hla_rows = data["immrep23_by_hla"]
    alleles = sorted((k for k in hla_rows if hla_rows[k]["n_tetrads"] >= 15), key=lambda k: hla_rows[k]["n_tetrads"], reverse=True)
    ax_d = d.plot_axes(285, 218, 501, 300)
    ax_d.set(xlim=(-0.5, len(alleles) - 0.5), ylim=(0.35, 1.02), ylabel="Tetrad accuracy (%)")
    ax_d.set_yticks([0.4, 0.6, 0.8, 1], ["40", "60", "80", "100"])
    _major_grid(ax_d, "y")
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
    _tile(d.art, 261, 345, 239, 19, BLUE_TINT, radius=7)
    stats = (
        f"OOF AUROC = {oof['auroc_oof']:.3f}   ·   {oof['bits_above_chance']:+.3f} bits/tetrad"
        rf"   ·   $P$ = {oof['perm_p_value']:.3f}"
    )
    d.text(380.5, 354.5, stats, 7.5, ha="center", color=BLUE)
    return fig, [a, b, c, d], size, pad


def _canvas_50() -> tuple:
    size = (7.1, 5.0)
    w, h, pad = size[0] * 72, size[1] * 72, 0.08 * 72
    fig = plt.figure(figsize=size, dpi=DPI)
    bounds = ((pad, pad, 250, 176.5), (259, pad, w - pad, 176.5), (pad, 184, 250, h - pad), (259, 184, w - pad, h - pad))
    return fig, [Panel(fig, k, b, w, h) for k, b in zip("ABCD", bounds)], size, pad


# ---- Figure 3 ----
def build_figure_three(fig345: dict):
    data = fig345["fig3_wang"]
    fig, panels, size, pad = _canvas_50()
    p_a, p_b, p_c, p_d = panels

    # A: design
    ax = p_a.art
    s = data["summary"]
    p_a.tag()
    p_a.text(28, 14, "Isogenic swap", 8.6, weight="bold")
    p_a.text(173, 14, "Crossed tetrad", 8.4, weight="bold")
    _rule(ax, 159, 22, 159, 106)
    _molecular_icon(ax, "tcr", 37, 47, 1.95, ORANGE, alternate=True)
    _molecular_icon(ax, "pmhc", 37, 74.6, 1.95, BLUE)
    ax.add_patch(Ellipse((48.3, 89.1), 13, 8.8, angle=-25, fc="#DDE8EF", ec=SLATE, lw=0.75))
    for points in (
        ((33, 29), (29.5, 23.6), (53.5, 23.6), (61, 28), (67, 28)),
        ((51, 63), (60, 50), (67, 50)),
        ((52, 73), (61, 71), (67, 71)),
        ((47, 82), (59, 87), (67, 87)),
    ):
        ax.plot(*zip(*points), color=RAW, lw=0.55, zorder=0)
    p_a.text(70, 28, "TRAV21", 7.5, weight="semibold")
    p_a.text(70, 38, "Fixed CDR3α", 7.2, color=SLATE)
    p_a.text(70, 50, "TRBV9 · CDR3β", 7.5, weight="semibold", color=ORANGE)
    p_a.text(70, 60, "19.2, 19.2C1–C5", 7.2, color=SLATE)
    p_a.text(70, 72, "Peptide swap", 7.2, color=BLUE)
    p_a.text(70, 87, "HLA-B*27:05 + β₂m", 7.2)
    p_a.text(70, 98, "Fixed scaffold", 7.2, color=SLATE)
    for x, name, ligand in ((192, "p₁", BLUE), (226, "p₂", "#997132")):
        p_a.text(x, 29, name, 7.6, ha="center")
        for y, beta in ((46, ORANGE), (75, TEAL)):
            _molecular_icon(ax, "tcr", x, y, 0.71, beta)
            _molecular_icon(ax, "pmhc", x, y + 10.6, 0.71, ligand)
    for y, name in ((49, "β₁"), (78, "β₂")):
        p_a.text(166, y, name, 7.5, color=ORANGE if y == 49 else TEAL)
    p_a.text(205, 101, f"{s['n_peptides_covered']} pep. · {s['n_variants_covered']} var.", 7.2, ha="center", color=SLATE)
    _rule(ax, 9, 110, 246, 110)
    _molecular_icon(ax, "tcr", 21, 131, 0.82, TEAL)
    _molecular_icon(ax, "pmhc", 21, 143, 0.82, BLUE)
    _contact_icon(ax, 139, 137)
    p_a.text(36, 124, "Global confidence B", 7.6, weight="semibold", color=BLUE)
    p_a.text(36, 136, "ipTM, PAE, docking frame", 7.2)
    p_a.text(36, 146, "Sequence chemistry", 7.2)
    p_a.text(155, 124, "Local contacts F", 7.6, weight="semibold", color=ORANGE)
    p_a.text(155, 136, "CDR3β packing, <4.5 Å", 7.2)
    p_a.text(155, 146, "P4–P8 bulge contacts", 7.2)
    p_a.text(128, 166, f"{s['n_corners_folded']} AF3 · {s['n_tetrads']} tetrads · {s['motif_clusters_count']} motifs", 7.2, ha="center", color=SLATE)

    # B: gain panel
    af3 = s["sensitivity_af3_conf_only_baseline"]
    seq_cmp = s["sensitivity_seq_only_baseline"]
    motif_vs_b = {"delta_geom_bits": 0.6611557651505762, "ci95_low": 0.21382215166607157, "ci95_high": 1.3564584788712013, "perm_p": 0.03398300849575212}
    motif_vs_seq = {"delta_geom_bits": 0.35795369924556947, "ci95_low": 0.15579054959916752, "ci95_high": 0.5396442834440964, "perm_p": 0.014992503748125937}
    ax_b = p_b.art
    p_b.tag()
    p_b.text(282, 14, "Held-out motifs", 7.3, weight="semibold")
    p_b.text(360, 14, "AUROC", 7.2, weight="semibold")
    p_b.text(435, 14, "Accuracy", 7.2, weight="semibold")
    models = (
        (f"Seq-only ({s['n_tetrads']}/{s['n_tetrads']})", 1.000, 1.000, BLUE),
        ("Baseline B (15 feat.)", 0.8016493055555555, s["acc_baseline"], RAW),
        (f"Full B∪F ({s['n_tetrads']}/{s['n_tetrads']})", s["auc_full"], s["acc_full"], TEAL),
    )
    for y, (model, auc, acc, color) in zip((29, 42, 55), models):
        p_b.text(263, y, model, 7.2)
        for x, value, fmt in ((360, auc, ".3f"), (435, acc, ".1%")):
            if value is None:
                p_b.text(x + 68, y, "—", 7.2, ha="right", color=RAW)
                continue
            ax_b.add_patch(Rectangle((x, y - 2), 30, 4, ec="none", fc="#EBEFF3"))
            ax_b.add_patch(Rectangle((x, y - 2), 30 * value, 4, ec="none", fc=color))
            p_b.text(x + 68, y, format(value, fmt), 7.2, color=color, ha="right", weight="semibold" if color == TEAL else "normal")
    _rule(ax_b, 263, 66, 501, 66)
    _rule(ax_b, 263, 78, 271, 78, color=RAW, lw=0.8, ls=DASH)
    p_b.text(274, 78, "Gate 0.05", 7.2, color=SLATE)
    p_b.text(502, 78, "95% motif-block CI", 7.2, ha="right", weight="semibold")
    forest = p_b.plot_axes(333, 88, 425, 147)
    forest.set(xlim=(-0.16, 1.83), ylim=(3.63, -0.55))
    forest.set_yticks([])
    forest.spines["left"].set_visible(False)
    forest.axvline(0.05, color=RAW, ls=DASH, lw=0.8)
    forest.set_xticks((0, 0.5, 1, 1.5), ("0", "0.5", "1.0", "1.5"))
    forest.tick_params(axis="x", labelsize=7.2, pad=2.5)
    for i, (label, record, color) in enumerate((
        ("Primary (vs B)", motif_vs_b, TEAL),
        ("vs Seq-only", motif_vs_seq, BLUE),
        ("Peptide-disjoint", s["sensitivity_per_peptide_disjoint"], BLUE),
        ("Corner shuffle", None, RAW),
    )):
        y = 88 + (i + 0.55) * 59 / 4.18
        p_b.text(263, y, label, 7.2, weight="semibold" if i == 0 else "normal")
        if record is None:
            gain = s["corner_placebo_delta_bits_median"]
            result = f"{gain:+.3f}".replace("-", "−")
            _dot(forest, gain, i, color, "D", 3.8, hollow=True)
        else:
            gain, low, high = (record[k] for k in ("delta_geom_bits", "ci95_low", "ci95_high"))
            forest.errorbar(gain, i, xerr=[[gain - low], [high - gain]], fmt="o", ms=4.5, elinewidth=1.15, capsize=2.1, capthick=0.9, color=color)
            result = f"{gain:+.3f} [{low:.3f}, {high:.3f}]"
        p_b.text(502, y, result, 7.2, color=color, ha="right")
    p_b.text(378, 168, r"$\Delta_{\mathrm{geom}}$ (bits/tetrad)", 10.2, ha="center")
    p_b.text(502, 168, f"Primary P = {motif_vs_b['perm_p']:.4f}", 7.2, ha="right", color=TEAL)

    # C: contrasts
    rows_pts = data["tetrad_points"]
    features = {r["feature"]: r for r in data["univariate_features"]}
    p_c.tag()
    p_c.text(30, 193, "Tetrad orientation", 7.2, color=SLATE)
    p_c.key(111, 193, r"$Z=0$", BLUE, marker="o", size=7.2)
    p_c.key(158, 193, r"$Z=1$", ORANGE, marker="^", size=7.2)
    ax_c = p_c.plot_axes(44, 211, 240, 306)
    ax_c.set(xlim=(-0.32, 0.32), ylim=(-129, 129))
    ax_c.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3], ["−0.3", "−0.2", "−0.1", "0", "0.1", "0.2", "0.3"])
    ax_c.set_yticks([-100, -50, 0, 50, 100])
    ax_c.set_xlabel(r"Global ipTM contrast, $C(\mathrm{ipTM})$", fontsize=7.8)
    ax_c.set_ylabel(r"$C$(total contacts <4.5 Å)", fontsize=7.7)
    _major_grid(ax_c, "y")
    for line in (ax_c.axvline, ax_c.axhline):
        line(0, color=RAW, lw=0.8, ls=DASH)
    for z, color, marker in ((0, BLUE, "o"), (1, ORANGE, "^")):
        group = [r for r in rows_pts if r["Z"] == z]
        ax_c.scatter([r["c_iptm"] for r in group], [r["c_contacts_45"] for r in group], s=24 if z == 0 else 32, c=color, alpha=0.84, marker=marker, ec=WHITE, linewidth=0.48, zorder=3)
    total = features["n_contacts_45_tot"]["acc_pos_dir"]
    beta = features["n_contacts_45_b"]["acc_pos_dir"]
    p_c.text(12, 346, "Sign accuracy", 7.2, weight="semibold")
    p_c.text(78, 346, f"Total contacts  {total:.1%}", 7.2, color=SLATE)
    p_c.text(173, 346, f"CDR3β  {beta:.1%}", 7.2, color=ORANGE)

    # D: univariate feature rankings
    groups = [
        (BLUE, [("plddt_pep_mean", "Peptide pLDDT"), ("tcr_com_x", "TCR CoM x"),
                ("af3_pae_tcr_pep", "TCR–peptide PAE"), ("af3_iptm", "ipTM"), ("af3_ranking_score", "Ranking score")]),
        (ORANGE, [("n_contacts_45_b", "CDR3β contacts <4.5 Å"), ("n_hydrophobic_cc_45", "Nonpolar C–C <4.5 Å"),
                  ("n_contacts_38_b", "CDR3β contacts <3.8 Å"), ("p4_p8_contacted_frac", "P4–P8 bulge fraction"),
                  ("n_contacts_45_tot", "Total contacts <4.5 Å"), ("n_res_pairs_45_tot", "Residue pairs <4.5 Å")]),
    ]
    p_d.tag()
    p_d.key(283, 193, "AUROC", INK, marker="o", size=7.2)
    p_d.key(337, 193, "Sign accuracy", SLATE, marker="D", hollow=True, size=7.2)
    p_d.text(501, 193, "AUROC", 7.2, ha="right", color=MUTED)
    plot = p_d.plot_axes(361, 204, 467, 325)
    plot.set(xlim=(0.35, 1.02), ylim=(121, 0))
    plot.spines["left"].set_visible(False)
    plot.set_yticks([])
    plot.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], ["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
    plot.tick_params(axis="x", labelsize=7.2)
    plot.set_xlabel("Single-feature score", fontsize=7.6)
    plot.axvline(0.5, lw=0.75, ls=DASH, color=RAW)
    for (color, keys_g), y0 in zip(groups, (5, 62)):
        for i, (k, label) in enumerate(keys_g):
            y = y0 + 10.45 * i
            auc, acc = features[k]["auc_sym"], features[k]["acc_pos_dir"]
            _rule(plot, 0.5, y, auc, y, color=color, lw=0.85, alpha=0.52)
            _dot(plot, auc, y, color, ms=4.2, zorder=3)
            _dot(plot, acc, y, color, marker="D", ms=3.1, hollow=True, zorder=4)
            p_d.text(276, 204 + y, label, 7.2)
            p_d.text(501, 204 + y, f"{auc:.3f}", 7.2, ha="right", color=color)
    for symbol, y0, y1, color in (("B", 206, 253, BLUE), ("F", 263, 322, ORANGE)):
        _rule(p_d.art, 271, y0, 271, y1, color=color, lw=0.75)
        p_d.text(263, (y0 + y1) / 2, rf"${symbol}$", 7.5, ha="center", color=color)
    _rule(p_d.art, 264, 258, 502, 258)
    return fig, panels, size, pad


def _data_axis_50(p: Panel, bounds: tuple[float, float, float, float]):
    ax = p.plot_axes(*bounds)
    ax.tick_params(labelsize=7.2, pad=2.2, length=2.2, width=0.55)
    ax.xaxis.label.set_size(7.15)
    ax.yaxis.label.set_size(7.15)
    return ax


def _heading_50(p: Panel, name: str, detail: str | None = None):
    x, y, right, _ = p.bounds
    p.tag()
    p.text(x + 22.2, y + 8.3, name, 8.9, weight="bold")
    if detail:
        p.text(right - 3.5, y + 8.3, detail, 7.2, color=SLATE, ha="right")


# ---- Figure 4 ----
def build_figure_four(fig345: dict):
    b = fig345["fig4_biophysics"]
    fig, panels, size, pad = _canvas_50()
    p_a, p_b, p_c, p_d = panels

    # A: ATLAS cycles
    points, ev = b["atlas_points"], b["atlas_eval"]
    corr_a = ev["univariate_correlations"]["plddt_cdr3a_mean"]
    _heading_50(p_a, "ATLAS A6", f"{len(points)} SPR cycles · {ev['n_corners_folded']} folded corners")
    p_a.text(51.5, 28, "Purified proteins", 7.2, weight="semibold", ha="center")
    for x, ligand, label in ((43, BLUE, "WT"), (82, ORANGE, "Pep mut")):
        p_a.text(x, 39, label, 7.2, ha="center", color=SLATE)
        for y, loop in ((60, TEAL), (94, ORANGE)):
            _complex_icon(p_a.art, x, y, 0.77, loop, ligand)
        _arrow(p_a.art, (x, 71), (x, 77), RAW)
    for y, label in ((59, "WT"), (93, "TCR\nmut")):
        p_a.text(15.5, y, label, 7.2, ha="center", color=SLATE)
        _arrow(p_a.art, (55, y), (69, y), RAW)
    p_a.text(52, 116, "ΔΔΔG = ΔG₁₁ − ΔG₁₀", 7.25, ha="center")
    p_a.text(52, 128, "− ΔG₀₁ + ΔG₀₀", 7.25, ha="center")
    p_a.text(130, 28, rf"$\rho = {_number(corr_a['spearman_signed_dddg'])}$", 7.25, weight="medium", color=BLUE)
    p_a.text(245, 28, _p_value(corr_a["p_signed"], 4), 7.2, ha="right", color=SLATE)
    ax_a = _data_axis_50(p_a, (130, 38.5, 245, 112))
    ax_a.set(xlim=(-0.72, 1.56), ylim=(-2.12, 0.88), xlabel=r"$C(\mathrm{CDR3}\alpha\ \mathrm{pLDDT})$", ylabel=r"$\Delta\Delta\Delta G$ (kcal/mol)")
    ax_a.set_xticks([-0.5, 0, 0.5, 1], ["−0.5", "0", "0.5", "1.0"])
    ax_a.set_yticks([-2, -1, 0], ["−2", "−1", "0"])
    _major_grid(ax_a, "y")
    ax_a.axhline(0, color=RAW, lw=0.6, ls=DASH, zorder=1)
    callouts = {
        ("Y8A", "B:E30A"): (1.44, -1.62, "right"),
        ("Y8A", "B:L98A"): (1.46, -0.35, "right"),
        ("Y5A", "A:S31A"): (-0.56, -1.25, "left"),
        ("Y5A", "A:S100A"): (-0.36, 0.65, "left"),
    }
    for row in points:
        key = (row["pep_mut"], row["tcr_mut"])
        x, y = row["c_plddt_cdr3a_mean"], row["obs_dddg"]
        if key in callouts:
            lx, ly, align = callouts[key]
            ax_a.annotate(
                f"{key[0]} × {key[1]}  {_number(y, 2)}", xy=(x, y), xytext=(lx, ly),
                ha=align, va="center", color=BLUE, fontsize=7.2,
                arrowprops=dict(arrowstyle="-", color="#83A2BE", lw=0.55, shrinkA=1.1, shrinkB=2.6),
            )
        ax_a.plot(x, y, "o", ms=3.65 if key in callouts else 4.4, mfc=BLUE if key in callouts else "none", mec=BLUE if key in callouts else "#94A9BA", mew=0.45 if key in callouts else 0.65, zorder=5 if key in callouts else 3)
    _rule(p_a.art, 9, 142, 246, 142)
    for x, label, value, align in (
        (9, "LOO mean RMSE", f"{ev['loocv_signed_rmse_mean_only']:.3f}", "left"),
        (132, r"RMSE $B \rightarrow B+F$ (kcal/mol)", f"{ev['loocv_signed_rmse_base']:.3f} → {ev['loocv_signed_rmse_full']:.3f}", "center"),
        (243, "Pearson r", f"{_number(ev['loocv_signed_dddg_r_base'])} → {_number(ev['loocv_signed_dddg_r_full'], plus=True)}", "right"),
    ):
        p_a.text(x, 151.5, label, 7.2, ha=align, color=SLATE)
        p_a.text(x, 165, value, 7.55, ha=align, weight="semibold")

    # B: ATLAS feature lollipop correlations
    rows_f = [
        ("CDR3α pLDDT", "plddt_cdr3a_mean"), ("TCR CoM y", "tcr_com_y"),
        ("Ranking score", "af3_ranking_score"), ("Peptide pLDDT", "plddt_pep_mean"),
        ("ipTM", "af3_iptm"), ("TCR–peptide PAE", "af3_pae_tcr_pep"),
        ("CDR3α contacts <3.8 Å", "n_contacts_38_a"),
        ("CDR3α contacts <4.5 Å", "n_contacts_45_a"), ("Nonpolar C–C <4.5 Å", "n_hydrophobic_cc_45"),
        ("Residue pairs <4.5 Å", "n_res_pairs_45_tot"), ("Total contacts <4.5 Å", "n_contacts_45_tot"),
        ("H-bonds <3.5 Å", "n_hbonds_35_tot"), ("P4–P8 min. distance", "p4_p8_mean_min_dist"),
    ]
    corr_all = ev["univariate_correlations"]
    p_b.tag()
    p_b.key(284, 14, "Baseline B", BLUE, size=7.25)
    p_b.key(376, 14, "Local geometry F", ORANGE, size=7.25)
    positions = np.r_[np.arange(6), np.arange(6, 13) + 0.58]
    y0, pitch = 35.0, 8.6
    for (name, _), pos in zip(rows_f, positions):
        p_b.text(264, y0 + pitch * pos, name, 7.2)
    _rule(p_b.art, 264, y0 + 5.76 * pitch, 501, y0 + 5.76 * pitch, lw=0.45)
    for left, right, number_x, target, title in (
        (346, 395, 421, "signed", r"Signed $\Delta\Delta\Delta G$"),
        (428, 477, 502, "abs", r"Magnitude $|\Delta\Delta\Delta G|$"),
    ):
        p_b.text((left + number_x) / 2, 25.0, title, 7.25, ha="center", weight="semibold")
        ax_b = _data_axis_50(p_b, (left, y0 - 0.5 * pitch, right, y0 + (positions[-1] + 0.5) * pitch))
        ax_b.set(xlim=(-0.82, 0.82), ylim=(positions[-1] + 0.5, -0.5))
        ax_b.set_xticks([-0.8, 0, 0.8], ["−0.8", "0", "0.8"])
        ax_b.set_yticks([])
        ax_b.spines["left"].set_visible(False)
        ax_b.tick_params(axis="x", labelsize=7.2, pad=1.8)
        ax_b.axvline(0, color=RAW, lw=0.6, ls=DASH, zorder=0)
        for i, ((_, key), y) in enumerate(zip(rows_f, positions)):
            col = BLUE if i < 6 else ORANGE
            v = corr_all[key][f"spearman_{target}_dddg"]
            ax_b.plot([0, v], [y, y], lw=1.25, color=col, solid_capstyle="round")
            ax_b.plot(v, y, "o", ms=3.45, mec=col, mew=0.75, mfc=col if target == "signed" else WHITE)
            p_b.text(number_x, y0 + pitch * y, _number(v, plus=v > 0), 7.2, ha="right", color=col)
    p_b.text(424, 162.5, "Spearman ρ", 7.25, ha="center")
    p_b.text(264, 172.0, "Signed coupling: negative ΔΔΔG = synergistic", 7.2, color=SLATE)

    # C: SKEMPI-TCR
    loc, groups, ss = b["skempi_locations"], b["skempi_2mut_points"], b["skempi_summary"]
    ns = sum(row["n"] for row in loc.values())
    nc = sum(len(values) for values in groups.values())
    _heading_50(p_c, "SKEMPI-TCR", f"{ns} obs ({ss['single_unique_pdb_mut_n']} uniq.) · {nc} cycles")
    p_c.text(9, 210, "Single-mutant IQR", 7.65, weight="semibold")
    p_c.text(128, 210, "Median", 7.2, ha="right", color=SLATE)
    p_c.text(143, 210, "Double-mutant cycles", 7.65, weight="semibold")
    _rule(p_c.art, 136.5, 206, 136.5, 349, lw=0.5)
    ax_cl = _data_axis_50(p_c, (46, 220, 104, 299))
    classes = ["SUP", "COR", "RIM", "INT", "SUR"]
    ax_cl.set(xlim=(-0.05, 1.8), ylim=(4.6, -0.6), xlabel=r"$|\Delta\Delta G|$ (kcal/mol)")
    ax_cl.set_xticks([0, 0.5, 1, 1.5], ["0", "0.5", "1", "1.5"])
    ax_cl.set_yticks(range(5), [f"{k} ({loc[k]['n']})" for k in classes])
    ax_cl.tick_params(axis="y", length=0, labelsize=7.2)
    ax_cl.spines["left"].set_visible(False)
    _major_grid(ax_cl, "x")
    for i, k in enumerate(classes):
        row = loc[k]
        q1, med, q3 = row["q25"], row["median"], row["q75"]
        color, tint = (ORANGE, LIGHT_ORANGE) if k in ("COR", "SUP") else (BLUE, LIGHT_BLUE)
        ax_cl.add_patch(Rectangle((q1, i - 0.21), q3 - q1, 0.42, fc=tint, ec=color, lw=0.7))
        ax_cl.plot([med, med], [i - 0.25, i + 0.25], lw=1.5, color=color, solid_capstyle="butt")
        p_c.text(128, 220 + (i + 0.6) / 5.2 * 79, f"{med:.3f}", 7.2, ha="right", color=color)

    ax_cr = _data_axis_50(p_c, (162, 222, 246, 292.5))
    ax_cr.set(xlim=(-0.50, 1.40), ylim=(-0.10, 4.12), ylabel=r"$|\Delta\Delta\Delta G|$ (kcal/mol)")
    ax_cr.set_yticks(range(5))
    ax_cr.set_xticks([0, 1], [f"Cross\n(n = {len(groups['cross'])})", f"Within\n(n = {len(groups['within'])})"])
    ax_cr.tick_params(axis="x", labelsize=7.2, length=0, pad=3.0)
    _major_grid(ax_cr, "y")
    ax_cr.axhline(0.5, color=RAW, ls=DASH, lw=0.75)
    for i, (key, col, light) in enumerate((("cross", ORANGE, LIGHT_ORANGE), ("within", BLUE, LIGHT_BLUE))):
        values = np.sort(groups[key])
        offsets = _swarm_offsets(values, x_step=0.075, y_gap=0.115)
        ax_cr.scatter(i - 0.14 + offsets, values, s=6, color=col, alpha=0.73, edgecolors=WHITE, linewidths=0.24, zorder=3)
        ax_cr.boxplot(
            values, positions=[i + 0.24], widths=0.17, manage_ticks=False, showfliers=False, patch_artist=True,
            boxprops=dict(facecolor=light, edgecolor=col, linewidth=0.75),
            medianprops=dict(color=INK, linewidth=1.15),
            capprops=dict(color=col, linewidth=0.65),
            whiskerprops=dict(color=col, linewidth=0.65),
        )
        p_c.text(162 + (i + 0.50) / 1.90 * 84, 316, f"{np.median(values):.3f}", 7.2, ha="center", color=col)
    p_c.text(141, 316, "Med.", 7.2, color=SLATE)
    _rule(p_c.art, 9, 324, 246, 324)
    ratio = loc["COR"]["median"] / loc["SUR"]["median"]
    p_c.text(9, 333, f"{ratio:.1f}× core/surface", 7.55, weight="semibold", color=ORANGE)
    p_c.text(9, 345.5, _p_value(ss["cor_vs_sur_mannwhitney_p"], 2), 7.2)
    p_c.text(145, 333, f"{ss['cross_2mut_ge_05_count']}/{ss['cross_2mut_n']} cross ≥0.5 kcal/mol", 7.2, weight="semibold")
    p_c.text(145, 345.5, _p_value(ss["cross_vs_within_mannwhitney_p"], 4), 7.2)

    # D: DynaTPH
    sd, cs, drows = b["dynatph_summary"], b["dynatph_crystal_summary"], b["dynatph_points"]
    _heading_50(p_d, "DynaTPH", f"40–50 ns/rep · {sd['n_complexes_descriptor']} complexes")
    p_d.text(266, 211, "CDR3β contacts", 7.65, weight="semibold")
    p_d.text(401, 211, f"n = {len(drows)}", 7.2, color=SLATE, ha="right")
    p_d.text(416, 211, "Uncrossed affinity", 7.65, weight="semibold")
    p_d.text(287, 223, rf"$\rho = {cs['spearman_cryst_res45_b_vs_md_sum']:+.3f}$", 7.2, color=TEAL)
    p_d.text(402, 223, _p_value(cs["p_cryst_res45_b_vs_md_sum"], 2), 7.2, color=SLATE, ha="right")
    ax_d = _data_axis_50(p_d, (286, 232, 401, 294))
    xd = np.array([r["cryst_res45_b"] for r in drows])
    yd = np.array([r["md_sum"] for r in drows])
    ax_d.scatter(xd, yd, s=8.5, c=TEAL, alpha=0.44, edgecolors="none", zorder=2)
    ends = np.array([xd.min(), xd.max()])
    ax_d.plot(ends, np.polyval(np.polyfit(xd, yd, 1), ends), color=INK, lw=1.05, zorder=3)
    ax_d.set(xlim=(-1.2, 22.8), ylim=(-1.2, 25), xlabel="CDR3β crystal pairs (<4.5 Å)", ylabel="MD contact sum")
    ax_d.set_xticks([0, 5, 10, 15, 20])
    ax_d.set_yticks([0, 10, 20])
    _major_grid(ax_d, "y")

    _rule(p_d.art, 408, 206, 408, 314, lw=0.5)
    center = 458.5
    p_d.text(center, 228, "MD sum vs. log₁₀ Kd", 7.3, ha="center")
    p_d.text(center, 240, f"n = {sd['n_complexes_with_kd']}", 7.2, ha="center", color=SLATE)
    rho_d = sd["spearman_md_contact_sum_vs_log10kd"]
    p_d.text(center, 258, rf"$\rho = {rho_d:.3f}$", 9.1, color=BLUE, ha="center")
    mini = _data_axis_50(p_d, (422, 269, 495, 282))
    mini.set(xlim=(-1, 1), ylim=(-1, 1.1))
    mini.plot([-1, 1], [0, 0], color=LIGHT, lw=2.1)
    mini.axvline(0, ymin=0.24, ymax=0.78, color=RAW, ls=DASH, lw=0.65)
    mini.plot(rho_d, 0, "o", ms=5.2, mec=WHITE, mew=0.75, color=BLUE)
    mini.set_yticks([])
    mini.set_xticks([-1, 0, 1], ["−1", "0", "1"])
    mini.spines[["left", "bottom"]].set_visible(False)
    mini.tick_params(axis="x", pad=0, length=0)
    p_d.text(center, 306, _p_value(sd["p_md_contact_sum_vs_log10kd"], 3), 7.2, ha="center", color=SLATE)
    _rule(p_d.art, 264, 319.5, 501, 319.5)
    p_d.text(264, 327.5, "Contact persistence", 7.25, weight="semibold")
    p_d.text(501, 327.5, f"{sd['n_contact_rows']:,} pairs", 7.2, ha="right", color=SLATE)
    high, mid = sd["high_persistence_frac_ge_05"], sd["transient_frac_01_to_05"]
    x0, bw = 264, 237
    for val, col in ((high, TEAL), (mid, ORANGE), (1 - mid - high, LIGHT)):
        _block(p_d.art, x0, 334, bw * val, 4.0, col)
        x0 += bw * val
    for lx, val, spec, col in ((264, high, "Persistent ≥0.5", TEAL), (360, mid, "Transient 0.1–0.5", ORANGE), (456, 1 - high - mid, "<0.1", RAW)):
        _block(p_d.art, lx, 345, 4.4, 4.4, col)
        p_d.text(lx + 7.6, 347.2, f"{spec}  {val:.1%}", 7.2)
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
    p_a.text(28, 14, "Paired predictions", 8.5, weight="bold")
    p_a.text(179, 14, "WT seed sham", 8.1, weight="bold")
    _rule(ax, 167, 24, 167, 109)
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
        p_a.text(100, y + 8, "Pre-cutoff homologs" if enabled else "Arrays cleared", 7.2, color=SLATE)
    for a_p, b_p in (((202, 41), (184, 68)), ((208, 41), (226, 68)), ((188, 70), (220, 70))):
        _rule(ax, *a_p, *b_p, lw=0.8, color=LIGHT)
    for x, y in ((205, 35), (182, 66), (228, 66)):
        _molecular_icon(ax, "tcr", x, y, 0.67, TEAL)
        _molecular_icon(ax, "pmhc", x, y + 9, 0.67, BLUE)
    p_a.text(206, 91, f"{sham['n_pairs']} pairs (3 WT, 3 seeds)", 7.2, ha="center")
    p_a.text(206, 103, f"{sham['jaccard_shift_median']:.1%} turnover", 7.2, color=TEAL, ha="center")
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
    p_b.text(336, 29, "WT sham", 7.2)
    p_b.art.add_patch(Rectangle((390, 26.4), 11, 5.2, ec="#ACBAC6", fc="#E3E8EC", lw=0.4))
    p_b.text(405, 29, f"Intra-seed ({dispersion['on']['n']}/arm)", 7.2)
    specs = (
        (289, 375, "cdr3b_shift", "exp_c3b", "cdr3b_shift_median", (-0.08, 1.84), (0, 0.5, 1, 1.5), "CDR3β loop shift (Å)"),
        (413, 500, "jaccard", "exp_jac", "jaccard_shift_median", (-0.035, 0.68), (0, 0.2, 0.4, 0.6), "Jaccard turnover (<4.5 Å)"),
    )
    for left, right, key, expkey, refkey, ylim, yticks, label in specs:
        ax_b = p_b.plot_axes(left, 46, right, 123)
        ax_b.set(xlim=(-0.47, 2.47), ylim=ylim, ylabel=label)
        ax_b.yaxis.label.set_size(7.2)
        ax_b.yaxis.labelpad = 2
        ax_b.set_yticks(yticks, [f"{v:g}" for v in yticks])
        ax_b.tick_params(axis="y", labelsize=7.2, pad=2)
        ax_b.set_xticks(range(3), [f"{name}\n(n={len(group)})" for name, group in zip(("Pre", "Pep.", "TCR"), groups)])
        ax_b.tick_params(axis="x", labelsize=7.2, length=0, pad=4)
        low, high = sorted(dispersion[arm][refkey] for arm in ("on", "off"))
        ax_b.axhspan(low, high, ec="#BAC6D0", lw=0.35, fc="#E3E8EC", zorder=0)
        ax_b.axhline(sham[refkey], ls=(0, (1.2, 1.6)), color=TEAL, lw=0.9, zorder=1)
        ax_b.annotate(f"{sham[refkey]:.3f}", (0.50, sham[refkey]), xytext=(0, 2.5), textcoords="offset points", va="bottom", ha="center", color=TEAL, fontsize=7.2)
        for i, (k, group) in enumerate(zip(STRATA, groups)):
            on, off = (summary["strata"][k][f"{arm}_{key}_med"] for arm in ("on", "off"))
            crystal = np.median([r[expkey] for r in group])
            _rule(ax_b, i - 0.33, crystal, i + 0.33, crystal, color=INK, lw=0.92, ls=DASH, zorder=2)
            _rule(ax_b, i - 0.17, on, i + 0.17, off, color=RAW, lw=0.85, zorder=3)
            _dot(ax_b, i - 0.17, on, BLUE, ms=4.5, zorder=4)
            _dot(ax_b, i + 0.17, off, ORANGE, "s", 4.3, hollow=True, zorder=4)
    _rule(p_b.art, 264, 149, 501, 149)
    p_b.text(265, 159, "Peptide shift", 7.2, weight="semibold")
    p_b.text(329, 159, f"Crystal  {summary['strata']['all']['exp_pep_shift_med']:.3f} Å", 7.2)
    p_b.text(424, 159, f"WT sham  {sham['pep_ca_shift_median']:.3f} Å", 7.2, color=TEAL)
    consensus = summary["precomp_269pdb_5seed_consensus"]
    p_b.text(265, 170, "5 samples (1 seed)", 7.2, color=SLATE)
    p_b.text(350, 170, f"{consensus['n_pdbs']} PDBs · CDR3β RMSD {consensus['median_cdr3b_rmsd']:.3f} Å", 7.2, color=SLATE)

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
        prefix = "Peptide ref." if k == "pre_only" else "Ref."
        p_c.text(42 + (sum(xs) / 2 - lo) * 200 / (hi - lo), 345, f"{prefix} {ref_val}", 7.2, ha="center", color=SLATE)
    p_c.text(11, 312, "Med.", 7.2, color=SLATE)

    # D: exemplars
    p_d.tag()
    p_d.key(283, 193, "Crystal", INK, "D", size=7.2)
    p_d.key(330, 193, "Templates ON", BLUE, "o", size=7.2)
    p_d.key(410, 193, "Templates OFF", ORANGE, "s", hollow=True, size=7.2)
    by_id = {r["pair"]: r for r in rows_all}
    rows_ex = [by_id[k] for k in ("1AO7->1QRN", "8YIV->8YJ2", "8RLT->8RLU", "9PBG->9PBH")]
    yrows = (220, 246, 272, 298)
    for row, y in zip(rows_ex, yrows):
        p_d.text(263, y - 2, row["pair"].replace("->", " → "), 7.2, weight="semibold")
    p_d.text(263, 228, f"ON turn. {rows_ex[0]['on_jac']:.3f}", 7.2, color=SLATE)
    for row, y in zip(rows_ex[1:3], yrows[1:3]):
        p_d.text(263, y + 8, f"β {row['on_c3b']:.2f}→{row['off_c3b']:.2f}Å", 7.2, color=SLATE)
    p_d.text(263, 306, "HLA-B*27:05", 7.2, color=SLATE)
    cols = (
        (331, 382, "pep", (0.072, 15), (0.1, 1, 10), "Peptide shift\n(Å, log scale)"),
        (391, 446, "c3b", (0.072, 15), (0.1, 1, 10), "CDR3β shift\n(Å, log scale)"),
        (458, 500, "wterr", (0.22, 0.98), (0.3, 0.6, 0.9), "WT peptide\nRMSD (Å)"),
    )
    for left, right, k, xlim, ticks, label in cols:
        ax_d = p_d.plot_axes(left, 207, right, 315)
        ax_d.set(xlim=xlim, ylim=(315, 207), xlabel=label)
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
    p_d.text(337, 210.5, f"{rows_ex[0]['on_pep']:.3f}", 7.2, ha="center", color=BLUE)
    p_d.text(347, 222, f"{rows_ex[0]['exp_pep']:.3f}", 7.2, color=INK)
    p_d.text(365, 254.5, f"{rows_ex[1]['on_pep']:.2f} → {rows_ex[1]['off_pep']:.2f}", 7.2, color=SLATE, ha="center")
    p_d.text(417, 237.5, f"{rows_ex[1]['exp_c3b']:.3f}", 7.2, ha="center", color=INK)
    p_d.text(407, 290.5, f"{rows_ex[3]['exp_c3b']:.3f}", 7.2, ha="center", color=INK)
    p_d.text(429, 309, f"{rows_ex[3]['on_c3b']:.2f} → {rows_ex[3]['off_c3b']:.2f}", 7.2, ha="center", color=SLATE)
    for y in (233, 259, 285):
        _rule(p_d.art, 263, y, 501, y, color="#E2E8ED", lw=0.4)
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
    p2.text(188, 168, "Wang–Garcia B27", 7.05, color=SLATE)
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
    iptm = next(r["auc_sym"] for r in wang["univariate_features"] if r["feature"] == "af3_iptm")
    full = wang["summary"]["auc_full"]
    gain = wang["summary"]["delta_geom_bits"]

    def score_track(x, y, width, frac, col):
        _block(p2.art, x, y - 2.2, width, 4.4, "#D7E1E9")
        _block(p2.art, x, y - 2.2, width * frac, 4.4, col, 1)
        _rule(p2.art, x + width * 0.5, y - 3.15, x + width * 0.5, y + 3.15, color=SLATE, lw=0.55, zorder=2)

    for y, name, value, num in ((226, "pDockQ2 accuracy", acc, f"{acc:.1%}"), (240, "OOF AUROC", oof, f"{oof:.3f}")):
        p2.text(17, y, name, 6.85)
        score_track(89, y, 47, value, BLUE)
        p2.text(166, y, num, 7.55, ha="right", weight="semibold", color=BLUE)
    for y, name, value, col in ((226, "ipTM", iptm, RAW), (240, "Model + contacts", full, ORANGE)):
        p2.text(188, y, name, 6.85)
        score_track(252, y, 46, value, col)
        p2.text(325.5, y, f"{value:.3f}", 7.35, color=col, weight="semibold", ha="right")
    p2.text(314, 216, "AUROC", 6.8, ha="center", color=SLATE)
    _rule(p2.art, 331, 219, 331, 244, lw=0.55)
    p2.text(357, 216, "Geometry gain", 6.8, ha="center", color=SLATE)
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
    if ax.axison:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_visible():
                yield axis.label
                yield axis.get_offset_text()
                yield from axis.get_ticklabels()
    for child in ax.child_axes:
        yield from _visible_labels(child)


def _inside(outer, inner, tol=0.04):
    return outer.x0 - tol <= inner.x0 and inner.x1 <= outer.x1 + tol and outer.y0 - tol <= inner.y0 and inner.y1 <= outer.y1 + tol


def _audit_figure(base: Path, fig, panels: list[Panel], size: tuple[float, float], pad_pt: float) -> str:
    w_pt, h_pt = size[0] * 72, size[1] * 72
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = []
    for p in panels:
        bounds = fitz.Rect(p.bounds)
        for ax in p.axes:
            for artist in _visible_labels(ax):
                if not artist.get_visible() or not artist.get_text().strip():
                    continue
                x0, y0, x1, y1 = np.array(mpl.text.Text.get_window_extent(artist, renderer).extents) * 72 / fig.dpi
                box = fitz.Rect(x0, h_pt - y1, x1, h_pt - y0)
                labels.append((f"{p.letter} {artist.get_text()}", box))
    for (_, ba), (_, bb) in combinations(labels, 2):
        ov = (ba + (-0.25, -0.25, 0.25, 0.25)) & bb
        if not ov.is_empty:
            raise ValueError(f"{base.name}: label overlap {ov}")

    with fitz.open(base.with_suffix(".pdf")) as pdf:
        page = pdf[0]
        if len(pdf) != 1 or not np.allclose(page.rect, (0, 0, w_pt, h_pt), atol=0.15):
            raise ValueError(f"{base.name}: unexpected PDF geometry {page.rect}")
        for xref, ext, kind, *_ in page.get_fonts():
            if ext != "ttf" or kind != "Type0" or not pdf.extract_font(xref)[3]:
                raise ValueError(f"{base.name}: font not embedded as Type0 TrueType")
    svg = ET.parse(base.with_suffix(".svg")).getroot()
    ns = "{http://www.w3.org/2000/svg}"
    if svg.find(".//" + ns + "image") is not None or svg.find(".//" + ns + "path") is None:
        raise ValueError(f"{base.name}: SVG must be pure vector")
    with Image.open(base.with_suffix(".png")) as png:
        if png.size != tuple(round(v * DPI) for v in size):
            raise ValueError(f"{base.name}: PNG size mismatch {png.size}")
    return f"{len(labels)} labels verified"


def render_all_figures(paths: TCR3dPaths) -> list[Path]:
    """Render Figures 1-5 and Graphical Abstract from exported figure JSON payloads."""
    set_style()
    paths.ensure_dirs()
    fig12 = json.loads((paths.figures_dir / "fig12_data.json").read_text())
    fig345 = json.loads((paths.figures_dir / "fig345_data.json").read_text())

    jobs = (
        ("fig1_identifiability_concept", build_figure_one, (fig12,), True, "fig12"),
        ("fig2_repertoire_cycles", build_figure_two, (fig12,), True, "fig12"),
        ("fig3_wang_b27_gain", build_figure_three, (fig345,), False, "tcr3d-fig35"),
        ("fig4_biophysical_cycles", build_figure_four, (fig345,), False, "tcr3d-fig4-ga"),
        ("fig5_template_ablation", build_figure_five, (fig345,), False, "tcr3d-fig35"),
        ("graphical_abstract", build_graphical_abstract, (fig345, fig12), False, "tcr3d-fig4-ga"),
    )

    written: list[Path] = []
    for stem, builder, args, use_tight, salt in jobs:
        mpl.rcParams.update({"svg.hashsalt": salt})
        fig, panels, size, pad = builder(*args)
        try:
            base = paths.figures_dir / stem
            save_kw = {"bbox_inches": "tight", "pad_inches": pad / 72} if use_tight else {"bbox_inches": None, "pad_inches": 0.08}
            for ext in ("pdf", "svg", "png"):
                out_p = base.with_suffix(f".{ext}")
                fig.savefig(out_p, dpi=DPI, **save_kw)
                written.append(out_p)
            msg = _audit_figure(base, fig, panels, size, pad)
            print(f"[Figure] {stem}: {msg} (PDF/SVG/PNG)")
        finally:
            plt.close(fig)
    return written
