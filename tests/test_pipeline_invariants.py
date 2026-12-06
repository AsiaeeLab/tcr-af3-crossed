"""Programmatic invariant checks verifying headline denominators and effect sizes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import get_paths


def test_headline_invariants_when_results_present() -> None:
    paths = get_paths()
    s0 = paths.stage0_dir / "stage0_summary.json"
    s1 = paths.stage1_dir / "stage1_repertoire_summary.json"
    s3 = paths.stage3_dir / "stage3_adjudication_summary.json"
    if not (s0.exists() and s1.exists() and s3.exists()):
        pytest.skip("Pipeline stage outputs not generated yet")

    p0 = json.loads(s0.read_text())
    p1 = json.loads(s1.read_text())
    p3 = json.loads(s3.read_text())

    # Pillar 1: repertoire graph denominators & OOF confidence discrimination
    rg = p0["repertoire_graphs"]
    assert rg["immrep23_tested_graph"]["m"] == 3484
    assert rg["immrep23_tested_graph"]["cycle_rank"] == 2736
    assert rg["immrep23_cognate_graph"]["cycle_rank"] == 0
    assert rg["immrep23_same_hla_tetrads"] == 1635
    assert rg["woods_cresta_all_graph"]["cycle_rank"] == 1221
    assert rg["woods_cresta_cognate_graph"]["cycle_rank"] == 0
    assert rg["woods_supp3_cognate_graph"]["cycle_rank"] == 0
    assert rg["woods_supp2_all_graph"]["cycle_rank"] == 189823
    assert rg["woods_supp2_cognate_graph"]["cycle_rank"] == 430

    imm = p1["immrep23"]
    assert imm["n_vhla_groups"] == 1455
    assert imm["n_vhla_singletons"] == 759
    assert imm["same_hla_tetrad_univariate"]["pdockq2"]["accuracy"] == pytest.approx(0.8569, abs=0.002)
    assert imm["same_hla_tetrad_oof_af3_confidence_vs_chance"]["auroc_oof"] == pytest.approx(0.903, abs=0.003)

    oof = imm["same_hla_tetrad_oof_af3_confidence_vs_chance"]
    assert oof["auroc_oof_symmetrized"] == pytest.approx(0.91335, abs=1e-5)
    assert oof["p_hla_exact"] == 1/32

    # Pillar 2 Arm B1: Wang-Garcia isogenic HLA-B*27:05 tetrads
    b1 = p3["pillar2_arm_b1_wang_yeast"]
    assert b1["n_tetrads"] == 48
    assert b1["n_distinct_tetrad_corners"] == 43
    assert b1["delta_geom_bits"] == pytest.approx(1.53135, abs=1e-4)
    assert b1["univariate_tetrad_auc"]["af3_iptm"]["auc_sym"] == pytest.approx(0.490, abs=0.005)
    assert b1["univariate_tetrad_auc"]["n_contacts_45_b"]["auc_sym"] == pytest.approx(0.998, abs=0.003)
    assert b1["auc_full"] >= 0.995
    sensitivity = b1["sample_sensitivity"]
    assert sensitivity["contact_by_sample"] == [18,41,7,35,45]
    gains = {(r["selection"],r["baseline"]):r for r in sensitivity["gains"]}
    assert gains["top","seq"]["p_block"] == 22/64
    assert gains["mean5","seq"]["delta"] == pytest.approx(-0.35263, abs=1e-5)
    assert b1["corner_placebo_delta_bits_median"] == pytest.approx(.14377,abs=1e-4)

    # Pillar 2 Arm C: ATLAS + SKEMPI + DynaTPH
    p2c = p3["pillar2_arm_c_atlas_skempi_dynatph"]
    at = p2c["atlas_4corner_af3"]
    assert at["n_cycles_evaluated"] == 11
    assert at["n_corners_folded"] == 29
    assert at["loocv_signed_dddg_r_base"] == pytest.approx(-0.42346, abs=0.01)
    assert at["loocv_signed_dddg_r_full"] == pytest.approx(-0.46679, abs=0.01)
    assert at["loocv_signed_rmse_base"] == pytest.approx(1.01558, abs=0.01)
    assert at["loocv_signed_rmse_full"] == pytest.approx(0.81844, abs=0.01)
    assert at["univariate_correlations"]["plddt_cdr3a_mean"]["spearman_signed_dddg"] == pytest.approx(-0.57273, abs=0.01)
    assert at["univariate_correlations"]["n_contacts_38_a"]["spearman_abs_dddg"] == pytest.approx(0.46104, abs=0.01)

    sk = p2c["skempi_energetic_controls"]
    assert sk["single_unique_pdb_mut_n"] == 458
    assert sk["cor_median_abs_ddg"] / sk["sur_median_abs_ddg"] == pytest.approx(10.3, abs=0.2)
    assert sk["cross_vs_within_mannwhitney_p"] < 0.02

    assert sk["matched"]["p"] == pytest.approx(.0835245, abs=1e-6)
    dc = p2c["dynatph_crystal_comparison"]
    dy = p2c["dynatph_summary"]
    assert dc["spearman_cryst_res45_b_vs_md_sum"] == pytest.approx(0.902, abs=0.005)
    assert dy["spearman_md_contact_sum_vs_log10kd"] == pytest.approx(-0.069, abs=0.005)

    # Pillar 3: Templates ON vs OFF
    t3 = p3["pillar3_templates_on_off"]
    assert t3["n_paired_on_off_evaluated"] == 22
    assert t3["wt_sham_seed_dispersion"]["jaccard_shift_median"] == pytest.approx(0.583, abs=0.01)
    assert t3["strata"]["peptide_mutant_both_post"]["on_cdr3b_shift_med"] > 1.5
    assert t3["strata"]["peptide_mutant_both_post"]["off_cdr3b_shift_med"] < 1.2
