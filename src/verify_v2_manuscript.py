"""Compare the manuscript's headline estimates with the deposited numerical results.

Run from the deposit with ``python3 -m src.verify_v2_manuscript``. The claim
inventory binds each printed value to its passage, estimand and printed precision.
"""

import argparse
import ast
from decimal import Decimal, ROUND_HALF_UP, localcontext
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))  # Also support invocation from the R walkthrough.

from src.crystal_sham_v2 import paired_inference  # noqa: E402


class Results:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.tables = {}

    def csv(self, name):
        if name not in self.tables:
            self.tables[name] = pd.read_csv(
                self.directory / (name + ".csv"), float_precision="round_trip"
            )
        return self.tables[name]

    def json(self, name):
        return json.loads((self.directory / (name + ".json")).read_text())

    def row(self, name, **keys):
        rows = self.csv(name)
        for column, key in keys.items():
            rows = rows.loc[rows[column] == key]
        if len(rows) != 1:
            raise ValueError(f"{name} {keys} matched {len(rows)} rows")
        return rows.iloc[0]


def repertoire(r):
    s2 = r.csv("tier1_table_s2_complete")
    m = {}
    for stat in ("fit", "adj"):
        values = 100 * s2["add_" + stat]
        m[stat + "_min"], m[stat + "_max"] = values.min(), values.max()
    edges = s2.set_index(["cohort", "score"], verify_integrity=True)
    for label, cohort in [
        ("mhc", "mhc_matched_classI_only"),
        ("updated", "mhc_matched_updated"),
        ("imm", "IMMREP23"),
        ("iedb1", "IEDB_I"),
        ("iedb2", "IEDB_II"),
        ("cresta", "CRESTA"),
        ("iedb", "IEDB_pooled"),
    ]:
        row = edges.loc[(cohort, "pDockQ2" if label == "imm" else "-PAE"), :]
        for stat in (
            "edges",
            "cognates",
            "raw_auroc",
            "residual_auroc",
            "raw_ap",
            "residual_ap",
        ):
            m[f"{label}_{stat}"] = row[stat]
    m["imm_nonbridge"] = edges.loc[("IMMREP23", "pDockQ2"), "nonbridge"]
    for label, score in [
        ("cdr3a", "CDR3a_pLDDT"),
        ("cdr3b", "CDR3b_pLDDT"),
        ("hq", "P(HQ)"),
    ]:
        m[label + "_loo"] = 100 * edges.loc[("IMMREP23", score), "add_loo"]
    subtype = r.row(
        "tier1_woods_cross_reactivity_controls",
        cohort="cross_reactivity",
        score="mean_p_tcr_interface_pae",
    )
    m.update(
        subtype_tcrs=subtype.receptors,
        subtype_ligands=subtype.pmhcs,
        subtype_pairs=subtype.rows,
    )
    cresta = r.csv("tier1_cresta_multifeature")
    m["cresta_fit_min"] = 100 * cresta.add_fit.min()
    m["cresta_adj_min"] = 100 * cresta.add_adj.min()
    m["cresta_scores"] = cresta.score.nunique()
    contact = r.row(
        "tier1_cresta_multifeature", score="mean_p_tcr_interface_contact_prob"
    )
    for stat in ("fit", "adj", "loo"):
        m["contact_" + stat] = 100 * contact["add_" + stat]
    m["contact_edges"] = contact.edges
    m["contact_loo_fraction"] = contact.add_loo
    m["cdr3_loo_min_fraction"] = min(m["cdr3a_loo"], m["cdr3b_loo"]) / 100
    for scale in ("raw", "logit", "probit"):
        m["dock_" + scale] = (
            100
            * r.row(
                "tier1_scale_sensitivity",
                cohort="IMMREP23",
                score="pdockq2_mean",
                scale=scale,
            ).add_loo
        )
    counts = []
    for prefix, cohort in [
        ("mhc", "mhc_matched_classI_only"),
        ("imm", "IMMREP23"),
        ("cresta", "CRESTA"),
        ("iedb1", "IEDB_I"),
        ("iedb2", "IEDB_II"),
    ]:
        row = r.row(
            "tier1_repertoire_tetrads",
            cohort=cohort,
            score="pDockQ2" if cohort == "IMMREP23" else "-PAE",
        )
        m[prefix + "_n"] = row.n_tetrads
        m[prefix + "_auc"] = row.sym_auroc
        m[prefix + "_acc"] = 100 * row.sign_accuracy
        for limit in ("lo", "hi"):
            m[f"{prefix}_auc_{limit}"] = row["sym_auroc_" + limit]
        counts.append(row.n_tetrads)
    m["discordant"] = sum(counts)
    m["screen_cohorts"] = len(counts)
    m["imm_iptm_auc"] = r.row(
        "tier1_repertoire_tetrads", cohort="IMMREP23", score="ipTM"
    ).sym_auroc
    m["iedb_n"] = m["iedb1_n"] + m["iedb2_n"]
    by_hla = r.csv("tier1_immrep23_by_allele")
    m["imm_alleles"] = by_hla.hla.nunique()
    sampled = by_hla.query("metric == 'pDockQ2' and n_tetrads >= 15")
    m["allele_acc_min"] = 100 * sampled.sign_accuracy.min()
    m["allele_acc_max"] = 100 * sampled.sign_accuracy.max()
    for label, key in [("ipsae_acc", "ipSAE"), ("pae_acc", "-PAE")]:
        alleles = by_hla.loc[by_hla.metric == key]
        if alleles.n_tetrads.sum() != m["imm_n"]:
            raise ValueError(f"Incomplete {key} allele coverage")
        m[label] = 100 * alleles.n_correct.sum() / alleles.n_tetrads.sum()
    allele = dict(hla="HLA-B*07:02", status="observed")
    dock = r.row("tier1_immrep23_by_allele", metric="pDockQ2", **allele)
    iptm = r.row("tier1_immrep23_by_allele", metric="ipTM", **allele)
    m.update(
        b0702_n=dock.n_tetrads,
        b0702_correct=dock.n_correct,
        b0702_pairs=dock.n_unique_corners,
        b0702_strict=100 * dock.sign_accuracy,
        b0702_half=100 * (dock.n_correct + 0.5 * dock.n_ties) / dock.n_tetrads,
        b0702_iptm=100 * iptm.sign_accuracy,
    )
    for limit in ("two_way_lo", "two_way_hi", "cp_lo", "cp_hi"):
        m["b0702_" + limit] = 100 * dock[limit]
    perm = r.json("tier1_immrep23_corner_perm_audit")
    assignments = perm["assignments"]
    m["refit_bits"] = perm["observed_bits"]
    m["perms"] = len(assignments)
    m["imm_corners"], m["imm_folds"] = perm["n_corners"], perm["n_folds"]
    m["refit_extreme"] = sum(
        row["oof_bits"] >= perm["observed_bits"] - 1e-12 for row in assignments
    )
    m["refit_p"] = m["refit_extreme"] / m["perms"]
    if (
        m["perms"] != perm["foldwise"]["n_distinct_assignments"]
        or m["refit_p"] != perm["foldwise"]["p_exact"]
    ):
        raise ValueError(
            "Refit permutation summary disagrees with the assignment scores"
        )
    fixed = r.json("../audit_r1/audit_r1_summary")["sec5_immrep23"]["held_out_scores"]
    m["sign_p"], m["hla_n"] = fixed["p_hla_exact"], fixed["n_hla_components"]
    m["sign_extreme"] = m["sign_p"] * m["perms"]
    cycles = r.json("tier1_iedb_cognate_cycles")
    iedb = cycles["pooled"]
    m["iedb1_discordant_median"] = cycles["IEDB_I"]["discordant_median_abs"]
    m["loops_per_cognate"] = iedb["cycle_rank"] / m["iedb_cognates"]
    m["cognate_pairs_per_loop"] = 1 / m["loops_per_cognate"]
    m["iedb_median_ratio"] = (
        iedb["same_hla_cognate_median_abs"] / iedb["discordant_median_abs"]
    )
    for key in (
        "c4",
        "cycle_rank",
        "cyclic_blocks",
        "same_hla_c4",
        "same_hla_cognate_median_abs",
        "discordant_median_abs",
    ):
        m[key] = iedb[key]
    return m


RAW_FEATURES = {
    "negative_mean_pae": "pae",
    "seq_hydro_prod": "hydro",
    "n_sc_nonpolar_respairs_cc45": "cc",
    "interface_iptm": "chain",
    "af3_iptm": "iptm",
    "af3_ranking_score": "ranking",
    "seq_mw_prod": "mass",
    "seq_charge_prod": "charge",
    "p4_p8_contact_frac": "bulge",
    "n_hbond_respairs_da35_strict": "hb",
}


def panels(r):
    m = {}
    for panel, subset, label in [
        ("wang_cd69", "all", "wang"),
        ("yang_cd69", "all4", "yang"),
        ("yeast_v2", "all_448", "yeast"),
        ("yeast_v2", "non_c5_153", "nonc5"),
    ]:
        raw = "tier2_" + panel + "_raw_summary"
        rows = r.csv(raw)
        scores = rows.loc[(rows.subset == subset) & (rows.design == "tetrad")]
        if (
            scores.empty
            or scores.n.nunique() != 1
            or not scores.fitted_weights.eq(0).all()
            or not scores.status.eq("observed").all()
            or scores.duplicated(["selection", "feature"]).any()
        ):
            raise ValueError(
                f"Incomplete observed zero-parameter scores in {raw} {subset}"
            )
        m[label + "_n"] = scores.n.iloc[0]
        for row in scores.itertuples():
            if row.feature in RAW_FEATURES:
                prefix = f"{label}_{RAW_FEATURES[row.feature]}_{row.selection}"
                m[prefix] = row.sym_auroc
                m[prefix + "_lo"] = row.sym_auroc_two_way_lo
                m[prefix + "_hi"] = row.sym_auroc_two_way_hi
                m[prefix + "_half"] = 100 * row.sign_accuracy
                m[prefix + "_strict"] = 100 * row.strict_sign_accuracy
        if label == "wang":
            for selection in ("top", "medoid"):
                row = r.row(
                    raw,
                    subset=subset,
                    selection=selection,
                    design="corner",
                    feature="negative_mean_pae",
                    status="observed",
                )
                m["wang_corners"] = row.n
                m["wang_single_" + selection] = row.auroc
                m["wang_single_" + selection + "_lo"] = row.auroc_two_way_lo
                m["wang_single_" + selection + "_hi"] = row.auroc_two_way_hi
    for label, panel, selection, subset in [
        ("wang", "wang_cd69", "medoid", "all"),
        ("yang", "yang_cd69_binary", "top", "all"),
        ("yeast", "yeast_v2", "top", "all_448"),
        ("nonc5", "yeast_v2_non_c5_153_refit", "top", "all"),
    ]:
        for scheme in ("both", "motif"):
            where = dict(selection=selection, scheme=scheme, subset=subset)
            if label == "yang":
                where["cohort"] = "all4"
            name = "tier2_" + panel
            for model, short in [
                ("seq3", "seq"),
                ("seq+global3", "global"),
                ("seq+F", "F"),
            ]:
                row = r.row(name + "_summary", model=model, **where)
                m[f"{label}_{scheme}_n"] = row.n
                m[f"{label}_{scheme}_{short}"] = row.sym_auroc
                m[f"{label}_{scheme}_{short}_acc"] = 100 * row.sign_accuracy
            for model, short in [("seq+global3", "global"), ("seq+F", "F")]:
                gain = r.row(
                    name + "_model_contrasts", baseline="seq3", full=model, **where
                )
                prefix = f"{label}_{scheme}_{short}_bits"
                m[prefix] = gain.delta_bits
                m[prefix + "_lo"] = gain.two_way_lo
                m[prefix + "_hi"] = gain.two_way_hi
    m["wang_bits"] = m["wang_both_global_bits"]
    m["yang_bits"] = m["yang_both_global_bits"]
    m["c5_holdout"] = r.row(
        "tier2_yeast_v2_summary",
        selection="top",
        scheme="both",
        model="seq3",
        subset="holdout_19.2C5",
    ).sym_auroc
    for row in r.json("tier2_yeast_v2_regime_mechanism")["orientation_counts"]:
        label, sign = ("c5", "negative") if row["has_c5"] else ("nonc5", "positive")
        total = sum(row["hydro_" + k] for k in ("negative", "positive", "tie"))
        m[label + "_n"] = total
        m[label + "_sign"] = row["hydro_" + sign]
        m[label + "_pct"] = 100 * row["hydro_" + sign] / total
    sweep = r.csv("tier2_k10_364_subsets").query("scheme == 'motif'")
    selections = sweep.pivot(index="features", columns="selection", values="bits")
    if selections.isna().any().any():
        raise ValueError("Incomplete paired F3 sweep")
    m["f3_n"] = len(selections)
    for selection in ("top", "medoid", "mean5", "probability625"):
        m["f3_" + selection] = selections[selection].median()
    local = r.row(
        "tier2_k10_sample_pooling",
        record="model",
        selection="mean5",
        scheme="motif",
        model="local3",
    )
    m["k10_local_mean5"], m["k10_n"] = local.bits, local.n
    yeast = r.csv("tier2_yeast213_corners_5samples")
    m.update(
        yeast_peptides=yeast.peptide.nunique(),
        yeast_receptors=yeast.receptor.nunique(),
        yeast_corners=yeast.job_name.nunique(),
        diffusion_samples=yeast["sample"].nunique(),
    )
    for label, batch in [
        ("historical", "arm_b_wang_k10"),
        ("new", "b5_tier2_wang_yeast160_768"),
    ]:
        subset = yeast.loc[yeast.batch == batch]
        m["yeast_" + label + "_peptides"] = subset.peptide.nunique()
        m["yeast_" + label + "_corners"] = subset.job_name.nunique()
    m["k10_peptides"] = r.json("../audit_r1/audit_r1_summary")["sec6_wang"][
        "n_peptides"
    ]
    m["library_peptides"] = r.json("../adjudication/stage3_adjudication_summary")[
        "pillar2_arm_b1_wang_yeast"
    ]["library_scope"]["discordant"]
    folds = r.csv("tier2_yeast_v2_fold_diagnostics").query(
        "scheme == 'motif' and stage == 'outer'"
    )
    m["yeast_motifs"] = len(
        {motif for fold in folds.fold.unique() for motif in ast.literal_eval(fold)}
    )
    yang = r.csv("tier2_yang_cd69_corners_5samples")
    m.update(
        yang_receptors=yang.receptor.nunique(),
        yang_peptides=yang.peptide.nunique(),
        yang_corners=yang.job_name.nunique(),
        yang_crystal_corners=yang.loc[yang.receptor != "AS4.4", "job_name"].nunique(),
    )
    return m


def viral_swaps(r):
    """Join the primary sixty-receptor estimates to the observed assay units."""
    stem = "tier2_trap_a0201_"
    corners = r.csv(stem + "corners_5samples")
    paired = r.csv(stem + "receptor_contrasts").query("selection == 'top'")
    tetrads = r.csv(stem + "tetrads").query("selection == 'top'")
    if (
        paired.receptor_id.duplicated().any()
        or tetrads.duplicated(["r1", "r2", "p1", "p2"]).any()
        or corners.duplicated(["receptor", "peptide", "sample"]).any()
    ):
        raise ValueError("Repeated T-RAP observation")
    m = dict(
        trap_corners=len(corners.drop_duplicates(["receptor", "peptide"])),
        trap_structures=len(corners),
        trap_paired=len(paired),
        trap_n=len(tetrads),
        trap_peptides=paired.cognate.nunique(),
        trap_ylq=(paired.cognate == "YLQPRTFLL").sum(),
        trap_glc=(paired.cognate == "GLCTLVAML").sum(),
    )
    for unit, key in [
        ("corners", "trap_corners"),
        ("paired_receptors", "trap_paired"),
        ("crossed", "trap_n"),
    ]:
        coverage = r.row("post_gpu_all_coverage", unit="tier2_trap_" + unit)
        if coverage.status != "complete" or coverage.observed != m[key]:
            raise ValueError(f"Incomplete {key} coverage")
    metrics = r.csv(stem + "primary60_metrics").set_index(
        ["selection", "feature"], verify_integrity=True
    )
    for count, key in [
        ("n_corners", "trap_corners"),
        ("n_paired", "trap_paired"),
        ("n_tetrads", "trap_n"),
    ]:
        if not metrics[count].eq(m[key]).all():
            raise ValueError(f"Inconsistent {key} in primary T-RAP estimates")
    for (selection, feature), row in metrics.iterrows():
        if feature not in RAW_FEATURES:
            continue
        raw = r.row(
            stem + "raw_summary",
            subset="all",
            design="tetrad",
            selection=selection,
            feature=feature,
            status="observed",
            fitted_weights=0,
        )
        prefix = f"trap_{RAW_FEATURES[feature]}_{selection}"
        for key, column, raw_column, scale in [
            ("auc", "tetrad_sym_auroc", "sym_auroc", 1),
            ("lo", "tetrad_sym_auroc_ci_lo", "sym_auroc_two_way_lo", 1),
            ("hi", "tetrad_sym_auroc_ci_hi", "sym_auroc_two_way_hi", 1),
            ("half", "tetrad_half_tie", "sign_accuracy", 100),
            ("strict", "tetrad_strict", "strict_sign_accuracy", 100),
        ]:
            if not np.isclose(row[column], raw[raw_column], atol=1e-12, rtol=0):
                raise ValueError(f"Conflicting {prefix}_{key} estimates")
            m[f"{prefix}_{key}"] = scale * row[column]
    row = metrics.loc[("top", "negative_mean_pae")]
    single = r.row(
        stem + "raw_summary",
        subset="all",
        design="corner",
        selection="top",
        feature="negative_mean_pae",
        status="observed",
        fitted_weights=0,
    )
    for key, raw_column in [
        ("corner_auroc", "auroc"),
        ("corner_auroc_ci_lo", "auroc_two_way_lo"),
        ("corner_auroc_ci_hi", "auroc_two_way_hi"),
    ]:
        if not np.isclose(row[key], single[raw_column], atol=1e-12, rtol=0):
            raise ValueError(f"Conflicting trap_{key} estimates")
        m["trap_" + key] = row[key]
    for tie, estimand in [
        ("half_tie", "sign_accuracy"),
        ("strict", "strict_sign_accuracy"),
    ]:
        paired_score = r.row(
            stem + "summary",
            subset="all",
            design="receptor",
            selection="top",
            feature="negative_mean_pae",
            estimand=estimand,
        )
        for suffix, raw_column in [
            ("", "estimate"),
            ("_ci_lo", "cluster_ci_lo"),
            ("_ci_hi", "cluster_ci_hi"),
        ]:
            key = "paired_" + tie + suffix
            if not np.isclose(row[key], paired_score[raw_column], atol=1e-12, rtol=0):
                raise ValueError(f"Conflicting trap_{key} estimates")
            m["trap_" + key] = 100 * row[key]
    return m


def yang_continuous(r):
    """Recompute Table S13 errors from one held-out prediction per tetrad."""
    m = {}
    for panel in ("all4", "construct3"):
        raw = r.row(
            "tier2_yang_cd69_raw_summary",
            design="quantitative",
            subset=panel,
            selection="top",
            feature="negative_mean_pae",
            status="observed",
        )
        prefix = "yang_" + panel
        m[prefix + "_n"] = raw.n
        for key in (
            "spearman_rho",
            "spearman_rho_two_way_lo",
            "spearman_rho_two_way_hi",
        ):
            m[f"{prefix}_{key}"] = raw[key]
        frame = r.csv(f"tier2_yang_cd69_{panel}_continuous_oof")
        keys = ["scheme", "selection", "model"]
        summary = frame.query("record == 'model'").set_index(
            keys, verify_integrity=True
        )
        for group, rows in frame.query("record == 'oof'").groupby(keys):
            reported = summary.loc[group]
            if reported.status != "estimable":
                continue
            err = rows.predicted - rows.observed
            if (
                len(rows) != raw.n
                or reported.n != raw.n
                or not rows.tetrad.is_unique
                or not np.isfinite(err).all()
            ):
                raise ValueError(f"Incomplete Yang predictions for {panel} {group}")
            name = "_".join(group).replace("+", "_")
            for stat, value in [
                ("rmse", np.sqrt((err**2).mean())),
                ("mae", err.abs().mean()),
            ]:
                if not np.isclose(value, reported[stat], atol=1e-10, rtol=0):
                    raise ValueError(f"Stale {prefix}_{name}_{stat} summary")
                m[f"{prefix}_{name}_{stat}"] = value
    motif_global_rmse = [
        m[f"yang_construct3_motif_{selection}_seq_global3_rmse"]
        for selection in ("top", "medoid", "mean5")
    ]
    m["yang_construct3_global_min"] = min(motif_global_rmse)
    m["yang_construct3_global_max"] = max(motif_global_rmse)
    return m


def cycles(r):
    m = {}
    coverage = "post_gpu_tier3_coverage"
    vertices = {}
    for label, source in [("atlas", "atlas27"), ("skempi", "skempi19")]:
        frame = r.csv(f"tier3_{source}_shared_wt_v2")
        assoc = frame.query("record == 'association'")
        top = frame.query("record == 'coupling' and selection == 'top'")
        m[label + "_n"] = top.cycle.nunique()
        vertices[label] = {
            vertex for corners in top.corners for vertex in ast.literal_eval(corners)
        }
        orders = assoc.assignments.unique()
        if len(orders) != 1 or not assoc.exhaustive.eq(True).all():
            raise ValueError(f"Incomplete exact {label} enumeration")
        m[label + "_assignments"] = orders[0]
        m[label + "_p"] = assoc.p_max_abs_r.min()
        m[label + "_p_top"] = assoc.loc[assoc.selection == "top", "p_max_abs_r"].min()
        if label == "atlas":
            for system, count in top.groupby("system").cycle.nunique().items():
                m["atlas_n_" + system] = count
        else:
            hb = r.row(
                f"tier3_{source}_shared_wt_v2",
                record="association",
                selection="top",
                feature="c_tcr_mhc_n_hbond_respairs_da35_strict",
                statistic="signed",
            )
            m["skempi_hb_rho"], m["skempi_hb_p"] = hb.rho, hb.p_max_abs_r
    m["skempi_min_p"] = 1 / m["skempi_assignments"]
    m["cycle_n"] = m["atlas_n"] + m["skempi_n"]
    atlas, skempi = vertices["atlas"], vertices["skempi"]
    m.update(
        atlas_corners=len(atlas),
        skempi_total_corners=len(skempi),
        skempi_incremental_corners=len(skempi - atlas),
        corners=len(atlas | skempi),
    )
    for key in ("atlas_corners", "skempi_incremental_corners", "corners"):
        if r.row(coverage, unit="tier3_" + key).observed != m[key]:
            raise ValueError(f"Tier 3 cycle vertices disagree with coverage for {key}")
    oof = r.csv("tier3_combined46_oof_v2")
    m["cycle_systems"] = oof.system.nunique()
    m["cycle_families"] = oof.loc[oof.scheme == "family", "holdout"].nunique()
    for (scheme, selection, model), group in oof.groupby(
        ["scheme", "selection", "model"]
    ):
        residual = group.prediction - group.measured
        if (
            len(group) != m["cycle_n"]
            or not group.cycle.is_unique
            or not np.isfinite(residual).all()
        ):
            raise ValueError(
                f"Incomplete {scheme} OOF predictions for {selection} {model}"
            )
        rmse = np.sqrt((residual**2).mean())
        row = r.row(
            "tier3_combined46_oof_summary_v2",
            scheme=scheme,
            selection=selection,
            model=model,
        )
        if not np.isclose(rmse, row.rmse, atol=1e-12, rtol=0):
            raise ValueError(f"Stale {scheme} RMSE summary for {selection} {model}")
        m[f"rmse_{scheme}_{selection}_{model.replace('+', '_')}"] = rmse
    bio = r.json("../adjudication/stage3_adjudication_summary")[
        "pillar2_arm_c_atlas_skempi_dynatph"
    ]
    sk = bio["skempi_energetic_controls"]
    m.update(
        single_n=sk["single_obs_n"],
        core=sk["cor_median_abs_ddg"],
        surface=sk["sur_median_abs_ddg"],
    )
    m["burial_ratio"] = m["core"] / m["surface"]
    m.update(
        pooled_2mut_n=sk["cross_2mut_n"] + sk["within_2mut_n"],
        matched_2mut_n=sk["matched"]["cross_n"] + sk["matched"]["within_n"],
    )
    for side in ("cross", "within"):
        m["pooled_2mut_" + side] = sk[side + "_2mut_median_abs_dddg"]
        m["matched_2mut_" + side] = sk["matched"][side + "_median"]
    m["min_cross_within_ratio"] = min(
        m[f"{group}_2mut_cross"] / m[f"{group}_2mut_within"]
        for group in ("pooled", "matched")
    )
    m["burial_p"] = r.json("../audit_r1/audit_r1_summary")["sec7_8_biophysical"][
        "skempi"
    ]["pdb_cluster_mannwhitney_p"]
    md = r.json("../adjudication/dynatph_crystal_vs_md_summary")
    m.update(
        md_total=bio["dynatph_summary"]["n_complexes_descriptor"],
        md_kd_n=md["n_matched_with_kd"],
        md_sum_kd_rho=md["spearman_md_sum_vs_log10kd"],
        md_cryst_kd_rho=md["spearman_cryst_res45_vs_log10kd"],
    )
    m["md_n"], m["md_rho"] = (
        md["n_matched_crystals"],
        md["spearman_cryst_res45_b_vs_md_sum"],
    )
    for subset, label in [("overall", "woods"), ("Kd_ge_1uM", "phys")]:
        row = r.row("tier3_woods_kd_audit", subset=subset, score="31_minus_PAE")
        for key in ("n", "rho", "lo", "hi"):
            m[label + "_" + key] = row[key]
    m["woods_submicromolar"] = m["woods_n"] - m["phys_n"]
    return m


def structures(r):
    m = {}
    for cohort, label in [
        ("expanded_24", "paired"),
        ("expanded_23_no_9pbg", "excluded"),
        ("historical_22", "historical"),
        ("historical_21_no_9pbg", "hist_excluded"),
    ]:
        for origin in ("af3", "cryst"):
            where = dict(
                cohort=cohort, subset="all", mode="off", contrast=origin + "_minus_sham"
            )
            row = r.row("tier4_crystal_sham_summary", metric="cdr3_ca_rmsd", **where)
            m[label + "_n"] = row.n_pairs
            m[label + "_components"] = row.n_components
            m[label + "_" + origin] = row.median_difference
            if label == "paired":
                m[origin + "_ci_lo"], m[origin + "_ci_hi"] = (
                    row.component_ci_lo,
                    row.component_ci_hi,
                )
                m["component_assignments"] = row.component_assignments
                m[origin + "_block_p"] = row.component_exact_p
                m[origin + "_wilcoxon_p"] = row.wilcoxon_exact_p
                m[origin + "_turnover"] = (
                    100
                    * r.row(
                        "tier4_crystal_sham_summary",
                        metric="contact_jaccard_turnover",
                        **where,
                    ).median_difference
                )
    # The two crystal pairs that also appear in Tier 2 define this sensitivity.
    off = r.csv("tier4_crystal_sham_per_pair").query(
        "metric == 'cdr3_ca_rmsd' and mode == 'off'"
    )
    m["pair_pre"] = (~off.post_cutoff_only).sum()
    for kind in ("peptide", "tcr"):
        m["pair_post_" + kind] = (
            off.post_cutoff_only & (off.pair_class == kind + "_mutant")
        ).sum()
    outlier = (
        r.csv("tier4_crystal_sham_per_pair")
        .query("pdb_wt == '8YIV' and pdb_mut == '8YJ2' and metric == 'cdr3_ca_rmsd'")
        .set_index("mode", verify_integrity=True)
    )
    m.update(
        outlier_on=outlier.loc["on", "d_af3"],
        outlier_off=outlier.loc["off", "d_af3"],
        outlier_cryst=outlier.loc["off", "d_cryst"],
    )
    on = r.row(
        "tier4_crystal_sham_summary",
        cohort="expanded_24",
        subset="all",
        mode="on",
        contrast="cryst_minus_sham",
        metric="cdr3_ca_rmsd",
    )
    m["on_cryst"], m["on_cryst_p"] = on.median_difference, on.component_exact_p
    shared = {("9PBG", "9PBH"), ("7N2N", "7N2O")}
    independent = off.loc[~off.set_index(["pdb_wt", "pdb_mut"]).index.isin(shared)]
    for origin in ("cryst", "af3"):
        stats = paired_inference(
            independent[origin + "_minus_sham"], independent.component
        )
        for key, value in stats.items():
            m[f"no_overlap_{origin}_{key}"] = value
    regional = r.csv("tier4_af3_regional_cdr123_summary")
    region = regional.pivot(
        index="metric", columns=["alignment", "period"], values="value"
    )
    v = region["tcr_v_framework", "post"]
    cdr12 = v.loc[["alpha_cdr1", "alpha_cdr2", "beta_cdr1", "beta_cdr2"]]
    m["germline_min"], m["germline_max"] = cdr12.min(), cdr12.max()
    m["framework_germline_max"] = max(cdr12.max(), v.alpha_framework, v.beta_framework)
    m["v_cdr3_min"] = min(v.alpha_cdr3, v.beta_cdr3)
    groove = region["mhc_groove", "post"]
    m["groove_framework_min"] = min(groove.alpha_framework, groove.beta_framework)
    m["groove_cdr3_min"] = min(groove.alpha_cdr3, groove.beta_cdr3)
    m["imgt_n"] = r.csv("tier4_af3_regional_cdr123_per_pdb").pdb_id.nunique()
    m["groove_mhc"] = region["mhc_groove", "post"]["mhc"]
    for period in ("pre", "post"):
        m["imgt_" + period] = r.row(
            "tier4_af3_regional_cdr123_summary",
            alignment="mhc_groove",
            period=period,
            metric="mhc",
        ).n
    for chain in ("alpha", "beta"):
        m["v_cdr3_" + chain] = v[chain + "_cdr3"]
        m["groove_cdr3_" + chain] = region["mhc_groove", "post"][chain + "_cdr3"]
        for period in ("pre", "post"):
            m[f"groove_{period}_{chain}"] = region["mhc_groove", period][
                chain + "_framework"
            ]
    frame = r.csv("tier4_six_predictors_summary").query(
        "selection == 'five_model_median' and cohort == 'common_complete' and cutoff == '2023-06-01'"
    )
    pred = frame.query("period == 'post'").pivot(
        index="predictor", columns="metric", values="value"
    )
    mhc = pred.rmsd_MHC_B2M.drop("tfold")
    cdr3 = frame.query("metric == 'mean_cdr3'").set_index(
        ["predictor", "period"], verify_integrity=True
    )
    for period in ("pre", "post"):
        m["six_" + period] = cdr3.loc[("af3", period), "n"]
        for model in ("af3", "boltz2", "chai1"):
            m[f"{model}_cdr3_{period}"] = cdr3.loc[(model, period), "value"]
    m.update(
        predictors=len(pred),
        comparators=len(pred.drop("af3")),
        mhc_good=len(mhc),
        mhc_min=mhc.min(),
        mhc_max=mhc.max(),
        tfold_mhc=pred.loc["tfold", "rmsd_MHC_B2M"],
        cdr3_min=pred.mean_cdr3.min(),
        cdr3_max=pred.mean_cdr3.max(),
    )
    per_pdb = r.csv("tier4_six_predictors_per_pdb")
    m["six_n"] = per_pdb.query("common_complete").pdb_id.nunique()
    ensembles = per_pdb.query("selection == 'five_model_median'")
    model_counts = ensembles.samples_model_number.map(ast.literal_eval).map(len)
    if model_counts[ensembles.common_complete].nunique() != 1:
        raise ValueError("Inconsistent ensemble size in the common predictor cohort")
    m["models_per_pdb"] = model_counts[ensembles.common_complete].iloc[0]
    m["af3_model_records"] = model_counts[ensembles.predictor == "af3"].sum()
    dihed = (
        r.csv("tier4_woods_boltz_and_dihedrals")
        .query("unit == 'degrees' and period == 'post' and mhc_class == 'I'")
        .set_index("metric", verify_integrity=True)
    )
    for chain in (1, 2):
        for loop in (1, 2, 3):
            m[f"angle_{chain}_{loop}"] = dihed.loc[
                f"tcr_{chain}_cdr{loop}_dihed_mean", "median"
            ]
    n = dihed.n_finite.unique()
    if len(n) != 1:
        raise ValueError("Inconsistent post-cutoff dihedral coverage")
    m["dihedral_n"] = n[0]
    woods_pairs = r.csv("tier4_woods_boltz_and_dihedrals").query(
        "model == 'af3_minus_boltz' and metric == 'cdr_rmsd' and cutoff_model == 'af3' "
        "and selection == 'deposited_rank_zero'"
    )
    m["woods_paired_finite"], m["woods_shared_pdbs"] = (
        woods_pairs.n_finite.sum(),
        woods_pairs.n_pdb.sum(),
    )
    return m


NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?"
NUMBER_WORDS = {
    "two": 2,
    "four": 4,
    "seven": 7,
    "eight": 8,
    "ten": 10,
    "twenty": 20,
    "half": 0.5,
    "two-fifths": 0.4,
}
NUMBER_OR_WORD = "|".join([NUMBER, *sorted(NUMBER_WORDS, key=len, reverse=True)])
SLOT = re.compile(r"<(-?\w+):(\d+e?|lt|gt)>")


def plain_tex(text):
    """Normalize typographic variants while retaining signs and units."""
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)
    text = text.replace(r"\%", "%").replace(r"{,}", ",").replace("$", "")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"\{?\\times\}?\s*10\^\{(-?\d+)\}", r"e\1", text)
    text = re.sub(r"(?<=\d)\s+e(-?\d+)", r"e\1", text)
    text = re.sub(r"\\(?:mathrm|textbf|text|mathcal|unboldmath)\b", "", text)
    text = text.replace("\\\\", " ").replace("---", "—").replace("--", "–")
    text = text.replace(r"\to", "→").replace(r"\ge", "≥").replace(r"\AA", "Å")
    text = text.replace(r"\,", " ").replace(r"\ ", " ").replace("~", " ")
    text = re.sub(r"\\(?:caption|sim)(?![A-Za-z])", "", text)
    text = text.replace("{", "").replace("}", "")
    for word, number in [("forty-six", 46), ("five", 5), ("six", 6)]:
        text = re.sub(rf"\b{word}\b", str(number), text, flags=re.I)
    return " ".join(text.split())


def check_passage(blocks, template, metrics):
    """Check rounded estimates or strict prose bounds (result lt/gt printed limit)."""
    fragments, slots = [], []
    end = 0
    for slot in SLOT.finditer(template):
        fragments.append(re.escape(template[end : slot.start()]))
        number = NUMBER_OR_WORD if slot[2] in ("0", "lt", "gt") else NUMBER
        fragments.append(f"({number})")
        slots.append(slot.groups())
        end = slot.end()
    fragments.append(re.escape(template[end:]))
    if not slots:
        raise ValueError(f"No numeric claims in {template}")
    pattern = "".join(fragments).replace(re.escape(" … "), r".*?")
    pattern = r"(?<![\w.])" + pattern + r"(?!\w|\.\d)"
    matches = [match for block in blocks for match in re.finditer(pattern, block)]
    if len(matches) != 1:
        return [f"expected one passage, found {len(matches)}: {template}"]
    errors = []
    for (name, precision), printed in zip(slots, matches[0].groups()):
        if name.lstrip("-") not in metrics:
            errors.append(f"Missing result for {name} in {template}")
            continue
        value = metrics[name.lstrip("-")]
        if name.startswith("-"):
            value = -value  # prose can state a positive distance "below" the sham
        observed = float(NUMBER_WORDS.get(printed, printed))
        if precision in ("lt", "gt"):
            valid = value < observed if precision == "lt" else value > observed
            if not valid:
                errors.append(
                    f"{name}: manuscript bound {printed}, computed {value:.12g} in {template}"
                )
            continue
        scientific = precision.endswith("e")
        places = int(precision.rstrip("e"))
        # The tables round decimal half ties away from zero (e.g. 56.25% to 56.3%).
        with localcontext() as context:
            context.rounding = ROUND_HALF_UP
            expected = format(
                Decimal(str(value)), f".{places}{'e' if scientific else 'f'}"
            )
        if precision == "0" and not float(value).is_integer():
            raise ValueError(f"Nonintegral count {name} = {value}")
        if observed != float(expected):
            errors.append(
                f"{name}: manuscript {printed}, computed {expected} ({value:.12g}) in {template}"
            )
    return errors


def verify(results_dir=ROOT / "results/v2", paper_dir=ROOT.parent / "paper"):
    r = Results(results_dir)
    metrics = {
        **repertoire(r),
        **panels(r),
        **viral_swaps(r),
        **yang_continuous(r),
        **cycles(r),
        **structures(r),
    }
    paper = Path(paper_dir)
    paths = [
        paper / "main.tex",
        paper / "supplement.tex",
        *sorted((paper / "tables").glob("*.tex")),
    ]
    documents = {
        str(path.relative_to(paper)): [
            plain_tex(part)
            for part in re.split(r"\n\s*\n|\\\\(?=\s*\n)", path.read_text())
        ]
        for path in paths
    }
    inventory = Path(__file__).with_name("v2_manuscript_claims.tsv")
    errors = []
    count = 0
    for line in inventory.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, template = line.split("\t")
        if name not in documents:
            raise FileNotFoundError(paper / name)
        errors.extend(
            f"{name}: {error}"
            for error in check_passage(documents[name], template, metrics)
        )
        count += len(SLOT.findall(template))
    if errors:
        raise ValueError("\n".join(errors))
    if not count:
        raise ValueError("Empty manuscript claim inventory")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/v2")
    parser.add_argument("--paper-dir", type=Path, default=ROOT.parent / "paper")
    args = parser.parse_args()
    try:
        count = verify(args.results_dir, args.paper_dir)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"{exc}\n")
    print(
        f"Verified {count} reported values across four tiers (0 disagreements, 0 unmatched passages)."
    )


if __name__ == "__main__":
    main()
