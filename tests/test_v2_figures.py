"""Verify the manuscript assets at their actual publication size."""

from io import BytesIO
from itertools import combinations
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import fitz
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pandas as pd
import pytest

DEPOSIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPOSIT))
from src.plot_figures_v2 import continuous_rmse, trap_estimates  # noqa: E402
from src import plot_figures_v2 as figures  # noqa: E402

FIGURES = DEPOSIT.parent / "paper" / "figures"
PAGES = [
    ("fig_crossed_workflow", 440, 4),
    ("fig1_identifiability_concept", 448, 5),
    ("fig2_repertoire_cycles", 476, 6),
    ("fig3_wang_b27_gain", 484, 6),
    ("fig4_biophysical_cycles", 476, 6),
    ("fig5_template_ablation", 484, 6),
    ("graphical_abstract", 260, 0),
]


@pytest.mark.parametrize("name,height,panel_count", PAGES)
def test_publication_pdf(name, height, panel_count):
    with fitz.open(FIGURES / f"{name}.pdf") as doc:
        assert len(doc) == 1
        page = doc[0]
        assert tuple(page.rect) == (0, 0, 510, height)
        assert page.get_drawings()
        fonts = page.get_fonts()
        assert fonts
        for xref, ext, kind, *_ in fonts:
            assert (ext, kind) == ("ttf", "Type0")
            descendant = doc.xref_get_key(xref, "DescendantFonts")[1]
            child = int(re.search(r"(\d+)\s+0\s+R", descendant)[1])
            assert doc.xref_get_key(child, "Subtype")[1] == "/CIDFontType2"
            assert doc.extract_font(xref)[3][:4] == b"\x00\x01\x00\x00"

        blocks = page.get_text(
            "dict", flags=fitz.TEXTFLAGS_TEXT, clip=fitz.INFINITE_RECT()
        )["blocks"]
        spans = [
            s
            for b in blocks
            for line in b["lines"]
            for s in line["spans"]
            if s["text"].strip()
        ]
        assert spans
        assert min(s["size"] for s in spans) >= 7.0
        tags = [s for s in spans if re.fullmatch(r"[A-F]\.", s["text"])]
        assert sorted(s["text"] for s in tags) == [
            chr(65 + i) + "." for i in range(panel_count)
        ]
        assert all(10 <= s["size"] <= 11 and "Bold" in s["font"] for s in tags)
        for s in spans:
            assert fitz.Rect(s["bbox"]) in page.rect, s["text"]
            assert "->" not in s["text"]
        for s, t in combinations(spans, 2):
            intersection = fitz.Rect(s["bbox"]) & fitz.Rect(t["bbox"])
            assert intersection.get_area() == 0, (s["text"], t["text"], intersection)
        if name == "fig4_biophysical_cycles":
            text = page.get_text()
            assert "BH" not in text
            assert not re.search(r"\bq\s*=", text)
            assert "Out-of-Family Coupling Error" in text
            assert "system holdout: 1.06 mean vs 1.00 seq+local" in text
        if name == "fig5_template_ablation":
            assert "<10 Å interface heavy-atom fit" in page.get_text()
        if name == "graphical_abstract":
            text = " ".join(page.get_text().split())
            assert "Training mean 1.07 seq+local 1.06 Out-of-family RMSE (kcal/mol)" in text
        if name in (
            "fig_crossed_workflow",
            "fig1_identifiability_concept",
            "graphical_abstract",
        ):
            assert page.get_images()


@pytest.mark.parametrize("name,height,_count", PAGES)
def test_svg_and_print_raster(name, height, _count):
    svg = ET.parse(FIGURES / f"{name}.svg").getroot()
    assert svg.attrib["width"] == "510pt"
    assert svg.attrib["height"] == f"{height}pt"
    assert list(map(float, svg.attrib["viewBox"].split())) == [0, 0, 510, height]
    ns = {"svg": "http://www.w3.org/2000/svg"}
    assert svg.findall(".//svg:path", ns)
    assert svg.findall(".//svg:text", ns)
    with Image.open(FIGURES / f"{name}.png") as img:
        assert img.format == "PNG"
        assert img.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        for pixels, points in zip(img.size, (510, height)):
            assert abs(pixels - points * 300 / 72) < 1
        img.verify()


def test_portable_source_paths():
    hardcoded = re.compile(r"/(?:home/amir|data[1-4])")
    for source in [DEPOSIT / "src" / "plot_figures_v2.py", Path(__file__)]:
        assert not hardcoded.search(source.read_text())


def test_figure_two_includes_quartiles_without_the_raw_workbook(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    audit = figures.read_json(figures.RESULTS / "tier1_iedb_cognate_cycles.json")
    intervals = figures.iedb_intervals(audit)
    assert intervals.keys() == {"pooled", "IEDB_I", "IEDB_II"}
    for cohort, (cognate, discordant) in intervals.items():
        assert cognate[0] < audit[cohort]["same_hla_cognate_median_abs"] < cognate[1]
        assert discordant[0] < audit[cohort]["discordant_median_abs"] < discordant[1]


def test_yang_rmse_uses_only_predictions():
    rows = pd.DataFrame(
        [
            ("oof", "motif", "top", "seq3", 0, 3),
            ("oof", "motif", "top", "seq3", 4, 0),
            ("summary", "motif", "top", "seq3", 900, 0),
            ("oof", "both", "top", "seq3", 1, 1),
            ("oof", "motif", "medoid", "seq+F", 2, 4),
        ],
        columns=["record", "scheme", "selection", "model", "observed", "predicted"],
    )
    stats = continuous_rmse(rows)
    assert stats.loc[("motif", "top", "seq3"), "rmse"] == pytest.approx((25 / 2) ** 0.5)
    assert stats.loc[("motif", "top", "seq3"), "n"] == 2
    assert stats.loc[("both", "top", "seq3"), "rmse"] == 0
    assert stats.loc[("motif", "medoid", "seq+F"), "rmse"] == 2


def test_trap_slot_fills_from_either_live_summary():
    template = pd.read_csv(
        DEPOSIT / "results" / "v2" / "tier2_trap_a0201_raw_summary.csv", nrows=0
    )
    waiting = template.reindex([0]).assign(status="awaiting_complete_corners")
    assert trap_estimates(waiting, waiting) == ("AUROC", {}, None)
    row = dict(
        status="observed",
        design="tetrad",
        subset="all",
        selection="top",
        feature="negative_mean_pae",
        n=36,
        sym_auroc=0.78,
        sym_auroc_two_way_lo=0.62,
        sym_auroc_two_way_hi=0.89,
    )
    ready = pd.DataFrame([row]).reindex(columns=template.columns)
    for raw, summary in [(waiting, ready), (ready, waiting), (ready, ready)]:
        assert trap_estimates(raw, summary) == (
            "AUROC",
            {"negative_mean_pae": (0.78, 0.62, 0.89)},
            36,
        )
    crossed = ready.assign(
        status="cluster_sensitivity",
        design="crossed",
        estimand="sign_accuracy",
        estimate=0.73,
        cluster_ci_lo=0.55,
        cluster_ci_hi=0.84,
    )
    assert trap_estimates(waiting, crossed) == (
        "sign accuracy",
        {"negative_mean_pae": (0.73, 0.55, 0.84)},
        36,
    )

    receptor = crossed.assign(design="receptor")
    assert trap_estimates(waiting, receptor) == (
        "receptor accuracy",
        {"negative_mean_pae": (0.73, 0.55, 0.84)},
        36,
    )


@pytest.mark.parametrize(
    "observed", [False, True], ids=["awaiting-corners", "observed"]
)
def test_fig3b_renders_only_completed_cohorts(monkeypatch, observed):
    read_table = figures.table
    schema = read_table("tier2_trap_a0201_raw_summary").iloc[:0]
    waiting = schema.reindex([0]).assign(status="awaiting_complete_corners")
    live = pd.DataFrame(
        [
            dict(
                status="observed",
                design="tetrad",
                subset="all",
                selection=selection,
                feature=feature,
                n=900,
                sym_auroc=auc,
                sym_auroc_two_way_lo=auc - 0.1,
                sym_auroc_two_way_hi=auc + 0.1,
            )
            for (feature, _, _, selection), auc in zip(
                figures.RAW_MODELS, [0.6, 0.7, 0.8, 0.5]
            )
        ],
        columns=schema.columns,
    )

    def table_with_trap(stem):
        if stem == "tier2_trap_a0201_raw_summary":
            return live if observed else waiting
        if stem == "tier2_trap_a0201_summary":
            return waiting
        return read_table(stem)

    monkeypatch.setattr(figures, "table", table_with_trap)
    with plt.rc_context():
        figures.set_style()
        fig = figures.canvas(484)
        try:
            figures.raw_panels(fig)
            ax = next(
                ax
                for ax in fig.axes
                if any(
                    t.get_text().startswith("Wang CD69") for t in ax.get_yticklabels()
                )
            )
            labels = [
                "Wang CD69 (40)",
                "Non-19.2C5 yeast (153)",
                "All yeast (448)",
                "Yang CD69 (74)",
            ]
            if observed:
                labels.append("A*02:01 VDJdb (900)")
            assert [t.get_text() for t in ax.get_yticklabels()] == labels
            live_markers = [
                (line.get_marker(), line.get_xdata()[0])
                for line in ax.lines
                if line.get_marker() in ("o", "s", "D", "^")
                and line.get_ydata()[0] > 3.5
            ]
            expected = (
                [("o", 0.6), ("s", 0.7), ("D", 0.8), ("^", 0.5)] if observed else []
            )
            assert live_markers == expected
            assert all("folding" not in label.get_text() for label in ax.texts)
            pdf = BytesIO()
            fig.savefig(pdf, format="pdf")
            figures.check_pdf(pdf.getvalue(), 510, 484, 7.0)
        finally:
            plt.close(fig)


def test_fig3f_uses_one_linear_scale_for_all_iqrs():
    fig = figures.canvas(484)
    try:
        panel = figures.Layout(fig, "F", (244, 330, 502, 476))
        figures.pooling_panel(panel)
        _, ax = panel.axes
        assert ax.get_yscale() == "linear"
        assert ax.get_ylim() == (-1.60, 1.15)
        np.testing.assert_equal(ax.get_yticks(), [-1.5, -1, -0.5, 0, 0.5, 1])
        selections = ["top", "medoid", "mean5", "probability625"]
        subsets = figures.table("tier2_k10_364_subsets").query("scheme=='motif'")
        bounds = (
            subsets.groupby("selection")
            .bits.quantile([0.25, 0.75])
            .unstack()
            .loc[selections]
        )
        boxes = [
            (rect.get_y(), rect.get_y() + rect.get_height()) for rect in ax.patches
        ]
        np.testing.assert_allclose(boxes, bounds)
        assert bounds.min().min() > ax.get_ylim()[0]
        assert bounds.max().max() < ax.get_ylim()[1]
        global3 = next(
            line
            for line in ax.lines
            if line.get_marker() == "o" and line.get_color() == figures.TEAL
        )
        assert global3.get_ydata()[1] == pytest.approx(-1.098, abs=0.0005)
        (arrow,) = [line for line in ax.lines if line.get_marker() == "v"]
        assert arrow.get_xdata()[0] == pytest.approx(2.13)
        assert arrow.get_ydata()[0] == -1.56
        assert [label.get_text() for label in ax.texts] == ["−3.99"]
    finally:
        plt.close(fig)
