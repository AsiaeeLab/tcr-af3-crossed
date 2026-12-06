"""Export strictly sequence-sanitized numeric payloads for Figures 1-5 and Graphical Abstract."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from src.b27_sensitivity import contrasts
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


def _read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def _b27_panels(paths, tetrads, sensitivity):
    samples = _read_csv(paths.precomputed_af3_dir / "b27_diffusion_features.csv")
    samples = samples.set_index("job_name")
    contacts = ["n_contacts_45_b"]
    per_job = samples.groupby(level=0)
    assert per_job["sample"].apply(lambda s: sorted(s) == list(range(5))).all()
    assert (per_job["top_ranked"].sum() == 1).all()

    probs = _read_csv(paths.stage3_dir / "b27_probabilities.csv")
    ids = probs[["tetrad", "block", "z"]].drop_duplicates().set_index("tetrad").sort_index()
    np.testing.assert_array_equal(ids.index, tetrads.index)
    np.testing.assert_array_equal(ids.z, tetrads.Z)
    order = ids.sort_values("block", kind="stable").index
    orientation = 2 * tetrads.Z - 1
    rows = {f"sample_{i}": frame[contacts] for i, frame in samples.groupby("sample")}
    rows["top_ranked"] = samples.loc[samples.top_ranked, contacts]
    # Contrast the five integer sums before division to preserve exact ties.
    rows["mean5"] = per_job[contacts].sum()
    signed = {k: (contrasts(v, tetrads).iloc[:, 0] * orientation).loc[order]
              for k, v in rows.items()}
    signed["mean5"] = signed["mean5"] / 5
    matrix = np.stack(list(signed.values()))
    positive = (matrix > 0).sum(axis=1).tolist()
    assert matrix.shape == (7, 48) and positive == [18, 41, 7, 35, 45, 46, 36]
    assert positive[:5] == sensitivity["contact_by_sample"]
    for table in ("models", "gains", "univariate"):
        assert _read_csv(paths.stage3_dir / f"b27_{table}.csv").to_dict("records") == sensitivity[table]
    assert positive[5:] == [r["correct"] for r in sensitivity["univariate"] if r["feature"] == "n_contacts_45_b"]
    np.testing.assert_array_equal(signed["top_ranked"], (tetrads.c_n_contacts_45_b * orientation).loc[order])
    raster = dict(rows=list(rows), tetrad_ids=order.tolist(), block_ids=ids.block.loc[order].tolist(),
                  signed_contrasts=matrix.tolist(), signs=np.sign(matrix).astype(int).tolist(),
                  positive_counts=positive)

    probs["bits"] = 1 + np.log2(np.where(probs.z, probs.p, 1 - probs.p))
    pred = probs.pivot(index=["selection", "block", "tetrad"], columns="model", values="bits")
    gains = {}
    for selection, expected in (("top", 0.01243), ("mean5", -0.35263)):
        arm = pred.loc[selection]
        assert len(arm) == len(tetrads) and arm[["B+F", "seq"]].notna().all().all()
        delta = arm["B+F"] - arm["seq"]
        blocks = delta.groupby(level="block").agg(["size", "mean"])
        assert blocks["size"].tolist() == [13, 13, 4, 4, 7, 7]
        weighted = np.average(blocks["mean"], weights=blocks["size"])
        ref = next(r for r in sensitivity["gains"] if r["selection"] == selection and r["baseline"] == "seq")
        assert round(weighted, 5) == expected
        assert weighted == ref["delta"] == delta.sort_index(level="tetrad").mean()
        gains[selection] = [dict(block=int(i), n=int(r["size"]), delta=float(r["mean"]))
                            for i, r in blocks.iterrows()]
    return raster, gains


def _verify_biophysics(data, paths):
    sk = data["skempi_summary"]
    # Reproduce the original SKEMPI aggregation with its original CSV parser.
    # Individual strip observations retain the source CSV's round-trip floats.
    single = pd.read_csv(paths.stage0_dir / "skempi2_tcr_valid.csv")
    single = single.loc[~single["Mutation(s)_cleaned"].str.contains(",", na=False)]
    pooled_rows = pd.read_csv(paths.stage0_dir / "skempi2_2mut_cycles.csv")
    for key, expected, count in zip(("COR", "SUP", "RIM", "INT", "SUR"),
                                    (0.944, 1.110, 0.422, 0.393, 0.091), (232, 78, 116, 41, 64)):
        row = data["skempi_locations"][key]
        assert row["n"] == count and round(np.median(row["vals"]), 3) == expected
        median = single.loc[single["iMutation_Location(s)"] == key, "ddG_kcal"].abs().median()
        assert median == sk[key.lower() + "_median_abs_ddg"]
    for side, count, matched_n, pooled, matched in (("cross", 39, 39, .588, .649), ("within", 19, 11, .272, .290)):
        vals = data["skempi_2mut_points"][side]
        matched_vals = data["skempi_matched_points"][side + "_values"]
        assert (len(vals), len(matched_vals)) == (count, matched_n)
        assert (round(np.median(vals), 3), round(np.median(matched_vals), 3)) == (pooled, matched)
        median = pooled_rows.loc[pooled_rows.cross_group == (side == "cross"), "abs_dddG"].median()
        assert median == sk[side + "_2mut_median_abs_dddg"]
        assert np.median(matched_vals) == sk["matched"][side + "_median"]
    atlas = pd.DataFrame(data["atlas_points"])
    rho, prob = spearmanr(atlas.c_plddt_cdr3a_mean, atlas.obs_dddg)
    corr = data["atlas_eval"]["univariate_correlations"]["plddt_cdr3a_mean"]
    assert rho == corr["spearman_signed_dddg"] and prob == corr["p_signed"]
    assert (round(rho, 3), round(prob, 3), round(data["atlas_cdr3a_q_signed"], 3)) == (-.573, .066, .587)
    for key, expected in zip(("mean_only", "base", "full"), (.733, 1.016, .818)):
        errors = data["atlas_loocv_abs_errors"][key]
        rmse = np.sqrt(np.mean(np.square(errors)))
        assert len(errors) == 11 and round(rmse, 3) == expected
        assert rmse == data["atlas_eval"]["loocv_signed_rmse_" + key]
    dyn = pd.DataFrame(data["dynatph_points"])
    ref = data["dynatph_crystal_summary"]
    # The deposited DynaTPH audit restores affinity/occupancy ties at 12 decimals
    # for rank inference. The exported observations keep every CSV digit.
    kd = dyn.dropna(subset=["log10_kd"]).round({"log10_kd": 12, "md_sum": 12})
    assert (len(dyn), len(kd)) == (197, 179)
    for frame, x, y, label, expected in (
        (dyn, "cryst_res45_b", "md_sum", "cryst_res45_b_vs_md_sum", .902),
        *((kd, key, "log10_kd", key + "_vs_log10kd", rho) for key, rho in
          zip(("md_sum", "cryst_atom45", "cryst_res45_b", "cryst_res45"), (-.099, -.148, -.156, -.257)))
    ):
        rho, p = spearmanr(frame[x], frame[y])
        assert rho == ref["spearman_" + label] and round(rho, 3) == expected
        assert p == ref["p_" + label]


def _verify_templates(data, paths):
    rows = pd.DataFrame(data["paired_rows"])
    ref = data["paired_summary"]
    groups = {"all": rows, "pre_only": rows.loc[~rows.any_post]}
    for kind in ("peptide_mutant", "tcr_mutant"):
        groups[kind + "_both_post"] = rows.loc[rows.both_post & (rows.pair_class == kind)]
    assert [len(g) for g in groups.values()] == [22, 3, 15, 4]
    for key, group in groups.items():
        summary = ref["strata"][key]
        assert group.exp_pep.median() == summary["exp_pep_shift_med"]
        for arm in ("on", "off"):
            for col, stat in (("c3b", "cdr3b_shift"), ("jac", "jaccard"), ("cos", "pep_cos")):
                assert group[f"{arm}_{col}"].median() == summary[f"{arm}_{stat}_med"]
    post_peptide = groups["peptide_mutant_both_post"]
    post_ref = ref["strata"]["peptide_mutant_both_post"]
    for col, key in (("c3b", "cdr3b"), ("jac", "turnover")):
        assert wilcoxon(post_peptide["on_" + col] - post_peptide["off_" + col]).pvalue == post_ref[f"wilcoxon_p_{key}_on_vs_off"]
    comp = _read_csv(paths.stage3_dir / "tcr3d_precomp_af3_on_comparisons.csv")
    docked = comp.loc[comp.exp_empty_interface == 0]
    refs = data["precomp_183_summary"]
    assert len(docked) == refs["_audit_counts"]["exp_docked_asu_rows"] == 183
    for kind, period in (("peptide_mutant", "pre_only"), ("peptide_mutant", "both_post"), ("tcr_mutant", "both_post")):
        group = docked.loc[(docked.pair_class == kind) & (~docked.any_post if period == "pre_only" else docked.both_post)]
        assert group.af_on_precomp_pep_cos.median() == refs[kind + "__" + period]["pep_cos_median"]
    sham = pd.DataFrame(data["wt_sham_rows"])
    assert sham.groupby("pdb").size().to_dict() == {"8GVB": 3, "7OW5": 3, "8EN8": 3}
    for metric in ("jaccard_shift", "cdr3b_shift", "pep_ca_shift"):
        assert sham[metric].median() == ref["wt_sham_seed_dispersion"][metric + "_median"]
    assert (100 * sham.groupby("pdb").jaccard_shift.median()).round(1).to_dict() == {
        "8GVB": 18.2, "7OW5": 60.0, "8EN8": 92.3}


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
    tdf = _read_csv(paths.stage1_dir / "immrep23_same_hla_tetrads.csv")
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
    audit_dir = paths.results_dir / "audit_r1"
    audit = json.loads((audit_dir / "audit_r1_summary.json").read_text())
    metric_audit = _read_csv(audit_dir / "immrep23_metrics_r2_auroc_ap.csv").set_index("metric")
    added = ["r2_add_leave_one_edge_out", "delta_r2_pmhc_given_tcr", "r2_vhla_adj", "r2_vhla_oof_nonsing"]
    for key, row in fig12_payload["immrep23_decompositions"].items():
        row.update(metric_audit.loc[key, added].to_dict())
        for field, source in (("r2_additive", "r2_add"), ("r2_tcr_only", "r2_tcr_only"),
                              ("r2_vhla_scaffold", "r2_vhla_insample"), ("auprc_raw", "ap_raw"),
                              ("auprc_cycle_resid", "ap_cycle_resid")):
            assert row[field] == metric_audit.loc[key, source]
    fig12_payload["immrep23_non_bridge_edges"] = p1["immrep23"]["leave_one_edge_out"]["n_edges"]
    fig12_payload["immrep23_tetrad_oof"]["n_folds"] = audit["sec5_immrep23"]["tetrad_fold_audit"]["n_unique_folds"]
    fig12_payload["tier_counts"] = {
        "a6": p3["pillar2_arm_c_atlas_skempi_dynatph"]["atlas_4corner_af3"]["n_cycles_evaluated"],
        "tcr3d": p3["pillar3_templates_on_off"]["n_paired_on_off_evaluated"],
    }
    graphs = fig12_payload["repertoire_graphs"]
    graph_pairs = [(f"woods_{k}_all_graph", f"woods_{k}_cognate_graph") for k in ("cresta", "supp3", "supp2")]
    graph_pairs.append(("immrep23_tested_graph", "immrep23_cognate_graph"))
    assert [[graphs[k]["cycle_rank"] for k in pair] for pair in graph_pairs] == [[1221, 0], [1381, 0], [189823, 430], [2736, 0]]
    assert graphs["immrep23_same_hla_tetrads"] == len(tdf) == 1635
    assert graphs["immrep23_tested_graph"]["m"] == 3484
    uni = fig12_payload["immrep23_tetrad_univariate"]
    assert uni["iptm_tcrpmhc"]["auroc_pooled_sym"] == 0.907044861543641
    for k, result in uni.items():
        vals = tdf[f"c_{k}"].to_numpy()
        assert np.mean((2 * z_all - 1) * vals > 0) == result["accuracy"]
        assert roc_auc_score(np.r_[z_all, 1 - z_all], np.r_[vals, -vals]) == result["auroc_pooled_sym"]
    oof = fig12_payload["immrep23_tetrad_oof"]
    assert (round(oof["auroc_oof_symmetrized"], 3), round(oof["bits_above_chance"], 3), oof["p_hla_exact"]) == (.913, .441, .03125)
    ap = [(r["auprc_raw_neg_pae"], r["auprc_cycle_resid_pae"]) for r in
          (p1["woods2026"][k] for k in ("cresta", "suppTable3", "suppTable2"))]
    ap += [(r["auprc_raw"], r["auprc_cycle_resid"]) for r in
           (fig12_payload["immrep23_decompositions"][k] for k in ("pdockq2", "iptm_tcrpmhc"))]
    assert np.round(ap, 3).tolist() == [[.491,.463], [.324,.414], [.138,.068], [.436,.373], [.447,.304]]
    assert fig12_payload["immrep23_non_bridge_edges"] == 3368
    assert fig12_payload["immrep23_tetrad_oof"]["n_folds"] == 279
    _assert_no_aa_strings(fig12_payload)
    out12 = paths.figures_dir / "fig12_data.json"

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
    tdf_w = _read_csv(tet_p)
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

    sk_valid = _read_csv(paths.stage0_dir / "skempi2_tcr_valid.csv")
    sk_single = sk_valid[~sk_valid["Mutation(s)_cleaned"].astype(str).str.contains(",", na=False)].copy()
    sk_single["abs_ddg"] = sk_single["ddG_kcal"].abs()
    sk_summary = p3["pillar2_arm_c_atlas_skempi_dynatph"]["skempi_energetic_controls"]
    sk_locs = {}
    for loc in ["COR", "SUP", "RIM", "INT", "SUR"]:
        vals = sk_single[sk_single["iMutation_Location(s)"] == loc]["abs_ddg"].dropna().to_numpy()
        sk_locs[loc] = {
            "n": int(len(vals)),
            "median": sk_summary[loc.lower() + "_median_abs_ddg"],
            "q25": float(np.percentile(vals, 25)),
            "q75": float(np.percentile(vals, 75)),
            "vals": [float(x) for x in vals],
        }
    sk_2m = _read_csv(paths.stage0_dir / "skempi2_2mut_cycles.csv")
    sk_2m_pts = {
        "cross": [float(x) for x in sk_2m[sk_2m["cross_group"] == True]["abs_dddG"].dropna()],
        "within": [float(x) for x in sk_2m[sk_2m["cross_group"] == False]["abs_dddG"].dropna()],
    }

    dyna_p = paths.stage3_dir / "dynatph_crystal_vs_md.csv"
    dyna_df = _read_csv(dyna_p)
    dyna_pts = []
    for _, r in dyna_df.iterrows():
        dyna_pts.append({
            "pdb": str(r["PDB"]),
            "cryst_res45": int(r["cryst_res_pairs_45"]),
            "cryst_res45_b": int(r["cryst_res_pairs_45_b"]) if "cryst_res_pairs_45_b" in dyna_df.columns else None,
            "cryst_atom45": int(r["cryst_contacts_45"]),
            "md_sum": float(r["md_contact_sum"]),
            "md_n05": int(r["md_persistent_n05"]),
            "log10_kd": None if pd.isna(r.get("log10_kd")) else float(r["log10_kd"]),
        })

    atlas_pts = []
    loocv_p = paths.stage3_dir / "arm_c_atlas_4corner_loocv_preds.csv"
    al = _read_csv(loocv_p)
    for idx, r in al.iterrows():
        atlas_pts.append({
            "cycle_idx": int(idx + 1),
            "system": str(r["TCRname"]),
            "pep_mut": str(r["PEP_mut"]),
            "tcr_mut": str(r["TCR_mut"]),
            "obs_dddg": float(r["dddG_kcal"]),
            "abs_obs_dddg": float(r["abs_dddG_kcal"]),
            "c_n_contacts_45_a": float(r["c_n_contacts_45_a"]),
            "c_n_hydrophobic_cc_45": float(r["c_n_hydrophobic_cc_45"]),
            "c_plddt_cdr3a_mean": float(r["c_plddt_cdr3a_mean"]),
            "pred_base_signed": float(r["pred_base_signed"]),
            "pred_full_signed": float(r["pred_full_signed"]),
            "pred_base_abs": float(r["pred_base_abs"]),
            "pred_full_abs": float(r["pred_full_abs"]),
        })

    p3_rows = []
    p3_csv = paths.stage3_dir / "pillar3_paired_on_off.csv"
    df3 = _read_csv(p3_csv)
    for _, r in df3.iterrows():
        p3_rows.append({
            "pair": f"{r['pdb_wt']}->{r['pdb_mut']}",
            "pair_class": str(r["pair_class"]),
            "both_post": bool(r["both_post"]),
            "any_post": bool(r["any_post"]),
            "exp_pep": float(r["exp_pep_ca_shift"]),
            "on_pep": float(r["on_pep_ca_shift"]),
            "off_pep": float(r["off_pep_ca_shift"]),
            "exp_c3a": float(r["exp_cdr3a_shift"]) if pd.notna(r["exp_cdr3a_shift"]) else None,
            "on_c3a": float(r["on_cdr3a_shift"]) if pd.notna(r["on_cdr3a_shift"]) else None,
            "off_c3a": float(r["off_cdr3a_shift"]) if pd.notna(r["off_cdr3a_shift"]) else None,
            "exp_c3b": float(r["exp_cdr3b_shift"]) if pd.notna(r["exp_cdr3b_shift"]) else None,
            "on_c3b": float(r["on_cdr3b_shift"]) if pd.notna(r["on_cdr3b_shift"]) else None,
            "off_c3b": float(r["off_cdr3b_shift"]) if pd.notna(r["off_cdr3b_shift"]) else None,
            "exp_jac": float(r["exp_jaccard_shift"]),
            "on_jac": float(r["on_jaccard_shift"]),
            "off_jac": float(r["off_jaccard_shift"]),
            "on_cos": float(r["on_pep_cos"]),
            "off_cos": float(r["off_pep_cos"]),
            "on_wterr": float(r["on_wt_pep_rmsd"]),
            "off_wterr": float(r["off_wt_pep_rmsd"]),
            "on_muterr": float(r["on_mut_pep_rmsd"]),
            "off_muterr": float(r["off_mut_pep_rmsd"]),
        })

    raster, block_gains = _b27_panels(paths, tdf_w, b1["sample_sensitivity"])
    obs = al["dddG_kcal"].to_numpy()
    train_means = [np.delete(obs, i).mean() for i in range(len(obs))]
    errors = {key: np.abs(pred - obs).tolist() for key, pred in
              (("mean_only", train_means), ("base", al.pred_base_signed), ("full", al.pred_full_signed))}
    matched = p3["pillar2_arm_c_atlas_skempi_dynatph"]["skempi_energetic_controls"]["matched"]
    qvalues = _read_csv(audit_dir / "a6_25features_bh_qvalues.csv").set_index("feature")
    fig345_payload = {
        "pillar1_summary": {
            "immrep_same_hla_tetrads": p0["repertoire_graphs"]["immrep23_same_hla_tetrads"],
            "immrep_pdockq2_acc": p1["immrep23"]["same_hla_tetrad_univariate"]["pdockq2"]["accuracy"],
            "immrep_oof_auroc": p1["immrep23"]["same_hla_tetrad_oof_af3_confidence_vs_chance"]["auroc_oof"],
            "immrep_oof_bits": p1["immrep23"]["same_hla_tetrad_oof_af3_confidence_vs_chance"]["bits_above_chance"],
        },
        "fig3_wang": {
            "contact_sign_raster": raster,
            "block_gains_vs_seq": block_gains,
            "immrep23_iptm_sym_auc": fig12_payload["immrep23_tetrad_univariate"]["iptm_tcrpmhc"]["auroc_pooled_sym"],
            "summary": {k: v for k, v in b1.items() if k != "univariate_tetrad_auc"},
            "univariate_features": b1_feats,
            "tetrad_points": b1_tetrad_pts,
            "arm_b2_activation": p3.get("pillar2_arm_b2_activation", {}),
        },
        "fig4_biophysics": {
            "atlas_eval": p3.get("pillar2_arm_c_atlas_skempi_dynatph", {}).get("atlas_4corner_af3", {}),
            "atlas_points": atlas_pts,
            "atlas_loocv_abs_errors": errors,
            "atlas_cdr3a_q_signed": qvalues.loc["plddt_cdr3a_mean", "q_bh_signed"],
            "skempi_matched_points": {k: matched[k] for k in ("cross_values", "within_values")},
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
            "wt_sham_rows": _read_csv(paths.stage3_dir / "pillar3_wt_sham_seeds.csv").to_dict("records"),
            "precomp_183_summary": precomp,
        },
    }
    _verify_biophysics(fig345_payload["fig4_biophysics"], paths)
    _verify_templates(fig345_payload["fig5_templates"], paths)
    _assert_no_aa_strings(fig345_payload)
    out345 = paths.figures_dir / "fig345_data.json"
    out12.write_text(json.dumps(fig12_payload, indent=2))
    out345.write_text(json.dumps(fig345_payload, indent=2))
    return out12, out345
