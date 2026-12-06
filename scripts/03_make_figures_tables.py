#!/usr/bin/env python3
"""Export sanitized figure JSONs, render Figures 1-5 + Graphical Abstract, and compile MASTER_RESULTS_SUMMARY.md."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TCR3dPaths, get_paths
from src.export_figures import export_figure_data
from src.plot_figures import render_all_figures


def write_master_summary(paths: TCR3dPaths) -> Path:
    p0 = json.loads((paths.stage0_dir / "stage0_summary.json").read_text())
    p1 = json.loads((paths.stage1_dir / "stage1_repertoire_summary.json").read_text())
    p3 = json.loads((paths.stage3_dir / "stage3_adjudication_summary.json").read_text())
    b1 = p3["pillar2_arm_b1_wang_yeast"]
    p2c = p3["pillar2_arm_c_atlas_skempi_dynatph"]
    at = p2c["atlas_4corner_af3"]
    sk = p2c["skempi_energetic_controls"]
    dy = p2c["dynatph_summary"]
    dc = p2c["dynatph_crystal_comparison"]
    onoff = p3["pillar3_templates_on_off"]

    post_pep = onoff["strata"]["peptide_mutant_both_post"]
    repertoire = p1["immrep23"]["same_hla_tetrad_oof_af3_confidence_vs_chance"]
    sensitivity = b1["sample_sensitivity"]
    seq_gain = {r["selection"]: r for r in sensitivity["gains"] if r["baseline"] == "seq"}
    lines = [
        "# Master Quantitative Summary",
        "",
        "| Module | Primary Scope | Verified Output |",
        "|---|---|---|",
        f"| **Repertoire Cycle Ranks** | IMMREP23 (`m={p0['repertoire_graphs']['immrep23_tested_graph']['m']}`) vs Woods-Altin | Tested cycle rank = `{p0['repertoire_graphs']['immrep23_tested_graph']['cycle_rank']}`, Same-HLA tetrads = `{p0['repertoire_graphs']['immrep23_same_hla_tetrads']}` |",
        f"| **Repertoire discrimination** | IMMREP23 {repertoire['n_tetrads']} same-HLA tetrads | Canonical/symmetrized AUROC {repertoire['auroc_oof_canonical']:.5f}/{repertoire['auroc_oof_symmetrized']:.5f}, {repertoire['bits_above_chance']:+.5f} bits, five-HLA exact P = {repertoire['p_hla_exact']:.5f} |",
        f"| **Wang–Garcia B27** | {b1['n_tetrads']} tetrads, six motif-pair blocks | Full minus sequence, top {seq_gain['top']['delta']:+.5f} bits (exact P = {seq_gain['top']['p_block']:.5f}), five-sample mean {seq_gain['mean5']['delta']:+.5f} bits (exact P = {seq_gain['mean5']['p_block']:.4f}) |",
        f"| **ATLAS A6 SPR** | {at['n_cycles_evaluated']} native cycles | LOOCV RMSE {at['loocv_signed_rmse_full']:.3f} full, {at['loocv_signed_rmse_mean_only']:.3f} training mean (kcal/mol) |",
        f"| **SKEMPI-TCR** | `{sk['single_obs_n']}` single (`{sk['single_unique_pdb_mut_n']}` uniq.) + `{sk['cross_2mut_n']}` cross cycles | Core/Surface = `{sk['cor_median_abs_ddg']/sk['sur_median_abs_ddg']:.1f}x`, matched cross vs within $P = {sk['matched']['p']:.4f}$ |",
        f"| **DynaTPH MD** | `{dc['n_matched_crystals']}` crystals vs MD sum (`{dy['n_contact_rows']}` contacts) | CDR3b crystal vs MD $\\rho = {dc['spearman_cryst_res45_b_vs_md_sum']:+.3f}$, Uncrossed MD vs $\\log K_d$ $\\rho = {dy['spearman_md_contact_sum_vs_log10kd']:.3f}$ |",
        f"| **Templates ON vs OFF** | {onoff['n_paired_on_off_evaluated']} pairs, including {post_pep['n_pairs']} post-cutoff peptide pairs | CDR3β median {post_pep['on_cdr3b_shift_med']:.3f}/{post_pep['off_cdr3b_shift_med']:.3f} Å ON/OFF. Paired P = {post_pep['wilcoxon_p_cdr3b_on_vs_off']:.4f} for CDR3β and {post_pep['wilcoxon_p_turnover_on_vs_off']:.4f} for turnover |",
        "",
    ]
    out_md = paths.results_dir / "MASTER_RESULTS_SUMMARY.md"
    out_md.write_text("\n".join(lines))
    return out_md


def main() -> None:
    ap = argparse.ArgumentParser(description="Export sanitized figure payloads and render Figures 1-5 + Graphical Abstract.")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--figures-dir", default=None)
    args = ap.parse_args()

    paths = get_paths(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
    )
    export_figure_data(paths)
    written = render_all_figures(paths)
    summary_md = write_master_summary(paths)
    print(f"Rendered {len(written)} figure artifacts into {paths.figures_dir} and wrote {summary_md}")


if __name__ == "__main__":
    main()
