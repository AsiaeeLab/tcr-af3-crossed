"""Export strictly sequence-sanitized numeric payloads for Figures 1-5 and Graphical Abstract."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TCR3dPaths


def _assert_no_aa_strings(obj, path: str = "root") -> None:
    """Verify no raw amino-acid sequence strings appear in exported figure payloads."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_aa_strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_aa_strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        if re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{7,}", obj):
            raise AssertionError(f"Potential raw peptide sequence detected at {path}: {obj}")


def export_figure_data(paths: TCR3dPaths) -> tuple[Path, Path]:
    """Build fig12_data.json and fig345_data.json from curated & adjudicated outputs."""
    paths.ensure_dirs()
    p0 = json.loads((paths.stage0_dir / "stage0_summary.json").read_text())
    p1 = json.loads((paths.stage1_dir / "stage1_repertoire_summary.json").read_text())
    p3 = json.loads((paths.stage3_dir / "stage3_adjudication_summary.json").read_text())
    precomp_p = paths.stage3_dir / "tcr3d_precomp_af3_on_summary.json"
    if not precomp_p.exists():
        precomp_p = paths.precomputed_af3_dir / "tcr3d_precomp_af3_on_summary.json"
    precomp = json.loads(precomp_p.read_text())

    # Figure 1-2 repertoire payload
    tdf = pd.read_csv(paths.stage1_dir / "immrep23_same_hla_tetrads.csv")
    hla_metrics = ("pdockq2", "pdockq_AB", "iptm_tcrpmhc", "norm_ipde", "norm_ipae", "plddt_cdr3b")
    by_hla: dict = {}
    for mhc, gm in tdf.groupby("mhc"):
        entry: dict = {"n_tetrads": int(len(gm))}
        z = gm["Z"].to_numpy()
        for k in hla_metrics:
            signed = (2 * z - 1) * gm[f"c_{k}"].to_numpy()
            entry[k] = {
                "acc": float(np.mean(signed > 0)),
                "median": float(np.median(signed)),
                "q25": float(np.percentile(signed, 25)),
                "q75": float(np.percentile(signed, 75)),
                "mean": float(np.mean(signed)),
            }
        by_hla[str(mhc)] = entry

    z_all = tdf["Z"].to_numpy()
    signed_contrasts = {
        k: [float(x) for x in ((2 * z_all - 1) * tdf[f"c_{k}"].to_numpy())]
        for k in hla_metrics
    }

    fig12_payload = {
        "repertoire_graphs": p0["repertoire_graphs"],
        "woods2026": p1["woods2026"],
        "immrep23_decompositions": p1["immrep23"]["score_decompositions"],
        "immrep23_tetrad_univariate": p1["immrep23"]["same_hla_tetrad_univariate"],
        "immrep23_tetrad_oof": p1["immrep23"]["same_hla_tetrad_oof_af3_confidence_vs_chance"],
        "immrep23_by_hla": by_hla,
        "signed_tetrad_contrasts": signed_contrasts,
    }
    _assert_no_aa_strings(fig12_payload)
    out12 = paths.figures_dir / "fig12_data.json"
    out12.write_text(json.dumps(fig12_payload, indent=2))

    # Figure 3-5 & Graphical Abstract payload
    b1 = p3.get("pillar2_arm_b1_wang_yeast", {})
    b1_feats = []
    if b1.get("univariate_tetrad_auc"):
        base_set = {
            "af3_iptm", "af3_ranking_score", "af3_pae_tcr_pep", "af3_ipde_tcr_pep",
            "plddt_pep_mean", "plddt_cdr3a_mean", "plddt_cdr3b_mean",
            "tcr_com_x", "tcr_com_y", "tcr_com_z", "theta_cross_deg", "theta_inc_deg",
            "seq_charge_prod", "seq_hydro_prod", "seq_mw_prod",
        }
        for k, v in b1["univariate_tetrad_auc"].items():
            b1_feats.append({
                "feature": k,
                "block": "baseline" if k in base_set else "local_3d",
                **v,
            })
        b1_feats.sort(key=lambda x: x["auc_sym"], reverse=True)

    b1_tetrad_pts = []
    tet_p = paths.stage3_dir / "arm_b1_wang_tetrads.csv"
    if tet_p.exists():
        tdf_w = pd.read_csv(tet_p)
        for idx, r in tdf_w.iterrows():
            b1_tetrad_pts.append({
                "id": int(idx),
                "Z": int(r["Z"]),
                "c_iptm": float(r["c_af3_iptm"]),
                "c_pae": float(r["c_af3_pae_tcr_pep"]),
                "c_contacts_45": float(r["c_n_contacts_45_tot"]),
                "c_hbonds_35": float(r["c_n_hbonds_35_tot"]),
                "c_p4_p8_dist": float(r["c_p4_p8_mean_min_dist"]),
            })

    sk_valid = pd.read_csv(paths.stage0_dir / "skempi2_tcr_valid.csv")
    sk_single = sk_valid[~sk_valid["Mutation(s)_cleaned"].astype(str).str.contains(",", na=False)].copy()
    sk_single["abs_ddg"] = sk_single["ddG_kcal"].abs()
    sk_locs = {}
    for loc in ["COR", "SUP", "RIM", "INT", "SUR"]:
        vals = sk_single[sk_single["iMutation_Location(s)"] == loc]["abs_ddg"].dropna().to_numpy()
        sk_locs[loc] = {
            "n": int(len(vals)),
            "median": float(np.median(vals)),
            "q25": float(np.percentile(vals, 25)),
            "q75": float(np.percentile(vals, 75)),
            "vals": [round(float(x), 4) for x in vals],
        }
    sk_2m = pd.read_csv(paths.stage0_dir / "skempi2_2mut_cycles.csv")
    sk_2m_pts = {
        "cross": [round(float(x), 4) for x in sk_2m[sk_2m["cross_group"] == True]["abs_dddG"].dropna()],
        "within": [round(float(x), 4) for x in sk_2m[sk_2m["cross_group"] == False]["abs_dddG"].dropna()],
    }

    dyna_p = paths.stage3_dir / "dynatph_crystal_vs_md.csv"
    dyna_df = pd.read_csv(dyna_p) if dyna_p.exists() else pd.DataFrame()
    dyna_pts = []
    for _, r in dyna_df.iterrows():
        dyna_pts.append({
            "pdb": str(r["PDB"]),
            "cryst_res45": int(r["cryst_res_pairs_45"]),
            "cryst_res45_b": int(r["cryst_res_pairs_45_b"]) if "cryst_res_pairs_45_b" in dyna_df.columns else None,
            "cryst_atom45": int(r["cryst_contacts_45"]),
            "md_sum": round(float(r["md_contact_sum"]), 4),
            "md_n05": int(r["md_persistent_n05"]),
            "log10_kd": None if pd.isna(r.get("log10_kd")) else round(float(r["log10_kd"]), 4),
        })

    atlas_pts = []
    loocv_p = paths.stage3_dir / "arm_c_atlas_4corner_loocv_preds.csv"
    if loocv_p.exists():
        al = pd.read_csv(loocv_p)
        for idx, r in al.iterrows():
            atlas_pts.append({
                "cycle_idx": int(idx + 1),
                "system": str(r["TCRname"]),
                "pep_mut": str(r["PEP_mut"]),
                "tcr_mut": str(r["TCR_mut"]),
                "obs_dddg": round(float(r["dddG_kcal"]), 4),
                "abs_obs_dddg": round(float(r["abs_dddG_kcal"]), 4),
                "c_n_contacts_45_a": float(r["c_n_contacts_45_a"]),
                "c_n_hydrophobic_cc_45": float(r["c_n_hydrophobic_cc_45"]),
                "c_plddt_cdr3a_mean": round(float(r["c_plddt_cdr3a_mean"]), 4),
                "pred_base_signed": round(float(r["pred_base_signed"]), 4),
                "pred_full_signed": round(float(r["pred_full_signed"]), 4),
                "pred_base_abs": round(float(r["pred_base_abs"]), 4),
                "pred_full_abs": round(float(r["pred_full_abs"]), 4),
            })

    p3_rows = []
    p3_csv = paths.stage3_dir / "pillar3_paired_on_off.csv"
    if p3_csv.exists():
        df3 = pd.read_csv(p3_csv)
        for _, r in df3.iterrows():
            p3_rows.append({
                "pair": f"{r['pdb_wt']}->{r['pdb_mut']}",
                "pair_class": str(r["pair_class"]),
                "both_post": bool(r["both_post"]),
                "any_post": bool(r["any_post"]),
                "exp_pep": round(float(r["exp_pep_ca_shift"]), 4),
                "on_pep": round(float(r["on_pep_ca_shift"]), 4),
                "off_pep": round(float(r["off_pep_ca_shift"]), 4),
                "exp_c3a": round(float(r["exp_cdr3a_shift"]), 4) if pd.notna(r["exp_cdr3a_shift"]) else None,
                "on_c3a": round(float(r["on_cdr3a_shift"]), 4) if pd.notna(r["on_cdr3a_shift"]) else None,
                "off_c3a": round(float(r["off_cdr3a_shift"]), 4) if pd.notna(r["off_cdr3a_shift"]) else None,
                "exp_c3b": round(float(r["exp_cdr3b_shift"]), 4) if pd.notna(r["exp_cdr3b_shift"]) else None,
                "on_c3b": round(float(r["on_cdr3b_shift"]), 4) if pd.notna(r["on_cdr3b_shift"]) else None,
                "off_c3b": round(float(r["off_cdr3b_shift"]), 4) if pd.notna(r["off_cdr3b_shift"]) else None,
                "exp_jac": round(float(r["exp_jaccard_shift"]), 4),
                "on_jac": round(float(r["on_jaccard_shift"]), 4),
                "off_jac": round(float(r["off_jaccard_shift"]), 4),
                "on_cos": round(float(r["on_pep_cos"]), 4),
                "off_cos": round(float(r["off_pep_cos"]), 4),
                "on_wterr": round(float(r["on_wt_pep_rmsd"]), 4),
                "off_wterr": round(float(r["off_wt_pep_rmsd"]), 4),
                "on_muterr": round(float(r["on_mut_pep_rmsd"]), 4),
                "off_muterr": round(float(r["off_mut_pep_rmsd"]), 4),
            })

    fig345_payload = {
        "pillar1_summary": {
            "immrep_same_hla_tetrads": p0["repertoire_graphs"]["immrep23_same_hla_tetrads"],
            "immrep_pdockq2_acc": p1["immrep23"]["same_hla_tetrad_univariate"]["pdockq2"]["accuracy"],
            "immrep_oof_auroc": p1["immrep23"]["same_hla_tetrad_oof_af3_confidence_vs_chance"]["auroc_oof"],
            "immrep_oof_bits": p1["immrep23"]["same_hla_tetrad_oof_af3_confidence_vs_chance"]["bits_above_chance"],
        },
        "fig3_wang": {
            "summary": {k: v for k, v in b1.items() if k != "univariate_tetrad_auc"},
            "univariate_features": b1_feats,
            "tetrad_points": b1_tetrad_pts,
            "arm_b2_activation": p3.get("pillar2_arm_b2_activation", {}),
        },
        "fig4_biophysics": {
            "atlas_eval": p3.get("pillar2_arm_c_atlas_skempi_dynatph", {}).get("atlas_4corner_af3", {}),
            "atlas_points": atlas_pts,
            "skempi_summary": p3.get("pillar2_arm_c_atlas_skempi_dynatph", {}).get("skempi_energetic_controls", {}),
            "skempi_locations": sk_locs,
            "skempi_2mut_points": sk_2m_pts,
            "dynatph_summary": p3.get("pillar2_arm_c_atlas_skempi_dynatph", {}).get("dynatph_summary", {}),
            "dynatph_crystal_summary": p3.get("pillar2_arm_c_atlas_skempi_dynatph", {}).get("dynatph_crystal_comparison", {}),
            "dynatph_points": dyna_pts,
        },
        "fig5_templates": {
            "paired_summary": p3.get("pillar3_templates_on_off", {}),
            "paired_rows": p3_rows,
            "precomp_183_summary": precomp,
        },
    }
    _assert_no_aa_strings(fig345_payload)
    out345 = paths.figures_dir / "fig345_data.json"
    out345.write_text(json.dumps(fig345_payload, indent=2))
    return out12, out345
