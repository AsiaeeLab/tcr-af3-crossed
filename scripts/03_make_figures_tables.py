#!/usr/bin/env python3
"""Render the v2 publication figures and summarize the estimates used in the paper."""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import plot_figures_v2, verify_v2_manuscript
from src.config import get_paths
from src.export_figures import export_figure_data


def write_master_summary(results_dir, metrics):
    reader = verify_v2_manuscript.Results(results_dir / "v2")
    rows = reader.csv("tier2_trap_a0201_summary").query(
        "feature == 'negative_mean_pae' and selection == 'top' and subset == 'all'"
    )
    counts = rows.groupby("design").n.first().to_dict()
    trap = (f"{int(counts.get('corner', 0))} corners, {int(counts.get('receptor', 0))} paired"
            f" receptors and {int(counts.get('tetrad', 0))} crossed tetrads.")
    if "tetrad" in counts:
        row = rows[rows.design == "tetrad"].iloc[0]
        trap += (f" Top-ranked −PAE symmetrized AUROC {row.sym_auroc:.3f}"
                 f" (95% CI {row.sym_auroc_two_way_lo:.3f}–{row.sym_auroc_two_way_hi:.3f}).")
    lines = [
        "# Crossed comparisons reveal the strengths and limits of AlphaFold 3 for T-cell receptor specificity",
        "",
        "| Analysis | Result |",
        "|---|---|",
        "| Repertoire | {discordant:,} same-HLA discordant tetrads. IMMREP23 corner-preserving refit P = {refit_p:.4f}. |",
        "| Functional CD69 | Two-way seq+global3 gain over seq3, {wang_bits:+.3f} bits in Wang and {yang_bits:+.3f} in Yang. |",
        "| Yeast | {yeast_n:,} tetrads. Motif-holdout AUROC, {yeast_motif_seq:.3f} for seq3 and {yeast_motif_F:.3f} for seq+F. |",
        f"| HLA-A*02:01 T-RAP | {trap} |",
        "| Solution energetics | {cycle_n} cycles. System-holdout RMSE, {rmse_system_top_training_mean:.3f} for the training mean and {rmse_system_top_seq_local:.3f} kcal/mol for seq+local. |",
        "| Paired coordinates | {paired_n} pairs. Templates-OFF crystal and AF3 shifts minus their own wild-type shams, {paired_cryst:+.3f} and {paired_af3:+.3f} Å. |",
        "| Coordinate audits | {imgt_n} PDBs with IMGT alignments and {six_n} common PDBs across {predictors} predictors. |",
        "",
    ]
    (results_dir / "MASTER_RESULTS_SUMMARY.md").write_text(
        "\n".join(line.format(**metrics) for line in lines), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data-dir", "processed-dir", "results-dir", "figures-dir"):
        parser.add_argument("--" + option)
    parser.add_argument("--skip-manuscript-check", action="store_true",
                        help="Publish figures and numerical summary while the manuscript is being revised.")
    args = parser.parse_args()
    paths = get_paths(data_dir=args.data_dir, processed_dir=args.processed_dir,
                      results_dir=args.results_dir, figures_dir=args.figures_dir)
    # An external raw-data cache can accompany the curated tables in the deposit.
    if not args.processed_dir and not os.environ.get("PROCESSED_DIR"):
        if not (paths.stage0_dir / "stage0_summary.json").is_file():
            paths = replace(paths, processed_dir=ROOT / "data" / "processed")
    paper = ROOT.parent / "paper"
    results = paths.results_dir / "v2"
    reader = verify_v2_manuscript.Results(results)
    metrics = {}
    for section in (verify_v2_manuscript.repertoire, verify_v2_manuscript.panels,
                    verify_v2_manuscript.cycles, verify_v2_manuscript.structures):
        metrics.update(section(reader))
    if (paper / "main.tex").is_file() and not args.skip_manuscript_check:
        checked = verify_v2_manuscript.verify(results, paper)
        print(f"Verified {checked} manuscript estimates.")

    # The published renderer looks up icons and the historical MD scatter under
    # one root. Supply both inputs there, including a caller-selected results tree.
    with TemporaryDirectory() as folder:
        stage = Path(folder)
        (stage / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
        (stage / "results").symlink_to(paths.results_dir, target_is_directory=True)
        output = stage / "figures"
        export_figure_data(replace(paths, figures_dir=output))
        plot_figures_v2.ROOT = stage
        plot_figures_v2.RESULTS = results
        plot_figures_v2.FIGURES = output
        plot_figures_v2.main()

        destinations = {paths.figures_dir}
        if (paper / "figures").is_dir():
            destinations.add((paper / "figures").resolve())
        for directory in destinations:
            directory.mkdir(parents=True, exist_ok=True)
            for artifact in output.iterdir():
                shutil.copyfile(artifact, directory / artifact.name)
    write_master_summary(paths.results_dir, metrics)


if __name__ == "__main__":
    main()
