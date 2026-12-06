"""Pre-registered crossed statistical & structural adjudication across fixed-HLA, biophysical, and template-ablation strata."""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.matched_cycles import skempi_experiments, matched_skempi_summary, read_matched_atlas_cycles

from src.b27_sensitivity import sample_summary

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut

from src.config import TCR3dPaths
from src.extract_3d_features import (
    compare_complex_pair,
    extract_single_complex_features,
    mutant_shift_direction_cosine,
)
from src.identifiability import tetrad_contrast
from src.tetrad_stats import two_way_disjoint_oof

BASELINE_AF3_COLS = [
    "af3_iptm",
    "af3_ranking_score",
    "af3_pae_tcr_pep",
    "af3_ipde_tcr_pep",
    "plddt_pep_mean",
    "plddt_cdr3a_mean",
    "plddt_cdr3b_mean",
    "tcr_com_x",
    "tcr_com_y",
    "tcr_com_z",
    "theta_cross_deg",
    "theta_inc_deg",
]

BASELINE_SEQ_CROSS_COLS = [
    "seq_charge_prod",
    "seq_hydro_prod",
    "seq_mw_prod",
]

BASELINE_COLS = BASELINE_AF3_COLS + BASELINE_SEQ_CROSS_COLS

LOCAL_GEOM_COLS = [
    "n_contacts_45_a",
    "n_contacts_45_b",
    "n_contacts_45_tot",
    "n_res_pairs_45_tot",
    "n_contacts_38_a",
    "n_contacts_38_b",
    "n_contacts_38_tot",
    "n_hbonds_35_tot",
    "n_salt_bridges_40",
    "n_hydrophobic_cc_45",
    "p4_p8_contacted_frac",
    "p4_p8_res_contact_count",
    "p4_p8_mean_min_dist",
    "empty_interface",
]

_KD_HYDRO = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2,
    "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}
_CHG_74 = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
_MW_RES = {
    "G": 75.0, "A": 89.0, "S": 105.0, "P": 115.0, "V": 117.0, "T": 119.0, "C": 121.0,
    "I": 131.0, "L": 131.0, "N": 132.0, "D": 133.0, "Q": 146.0, "K": 146.0, "E": 147.0,
    "M": 149.0, "H": 155.0, "F": 165.0, "R": 174.0, "Y": 181.0, "W": 204.0,
}


def _add_seq_cross_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute CDR3b x peptide physicochemical cross-terms."""
    out = df.copy()

    def _mean_prop(seq: str, tbl: dict[str, float]) -> float:
        s = str(seq or "")
        return float(np.mean([tbl.get(ch, 0.0) for ch in s])) if s else 0.0

    def _sum_prop(seq: str, tbl: dict[str, float]) -> float:
        return float(sum(tbl.get(ch, 0.0) for ch in str(seq or "")))

    out["seq_charge_prod"] = [
        _sum_prop(b, _CHG_74) * _sum_prop(p, _CHG_74)
        for b, p in zip(out.get("cdr3b_seq", ""), out.get("pep_seq", ""))
    ]
    out["seq_hydro_prod"] = [
        _mean_prop(b, _KD_HYDRO) * _mean_prop(p, _KD_HYDRO)
        for b, p in zip(out.get("cdr3b_seq", ""), out.get("pep_seq", ""))
    ]
    out["seq_mw_prod"] = [
        _mean_prop(b, _MW_RES) * _mean_prop(p, _MW_RES)
        for b, p in zip(out.get("cdr3b_seq", ""), out.get("pep_seq", ""))
    ]
    return out


def _peptide_motif_clusters(peps: list[str]) -> dict[str, int]:
    """Group peptides sharing identical P4-P8 core or Hamming <= 1 to prevent motif leakage."""
    adj = {
        p: {
            q for q in peps
            if q != p and (
                (len(p) == len(q) and sum(a != b for a, b in zip(p, q)) <= 1)
                or (len(p) >= 8 and len(q) >= 8 and p[3:8] == q[3:8])
            )
        }
        for p in peps
    }
    seen: set[str] = set()
    cmap: dict[str, int] = {}
    cid = 0
    for p in sorted(peps):
        if p in seen:
            continue
        stack = [p]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            cmap[u] = cid
            stack.extend(adj[u] - seen)
        cid += 1
    return cmap


def _find_model_cif(run_dirs: list[Path], job_name: str) -> Path | None:
    for d in run_dirs:
        p = d / job_name / f"{job_name}_model.cif"
        if p.exists():
            return p
    return None


def _extract_folder_features(out_dir: Path) -> pd.DataFrame:
    rows = []
    if not out_dir.exists():
        return pd.DataFrame()
    for sub in sorted(out_dir.iterdir()):
        if not sub.is_dir():
            continue
        cif = sub / f"{sub.name}_model.cif"
        if not cif.exists():
            continue
        f, _ = extract_single_complex_features(cif)
        f["job_name"] = sub.name
        rows.append(f)
    return pd.DataFrame(rows)


def _process_precomp_pair(args: tuple[dict, Path, Path]) -> dict | None:
    row, cif_dir, precomp_dir = args
    p1 = str(row["pdb_wt"])
    p2 = str(row["pdb_mut"])
    ew = cif_dir / f"{p1}.cif"
    em = cif_dir / f"{p2}.cif"
    aw = precomp_dir / f"{p1.lower()}/{p1.lower()}_model.cif"
    am = precomp_dir / f"{p2.lower()}/{p2.lower()}_model.cif"
    if not (ew.exists() and em.exists() and aw.exists() and am.exists()):
        return None
    try:
        c_exp = compare_complex_pair(ew, em)
        c_af = compare_complex_pair(aw, am)
        d_stat = mutant_shift_direction_cosine(ew, em, aw, am)
        f_ew, _ = extract_single_complex_features(ew)
        f_em, _ = extract_single_complex_features(em)
        f_aw, _ = extract_single_complex_features(aw)
        f_am, _ = extract_single_complex_features(am)
        ratio = c_af["pep_ca_shift_rmsd"] / c_exp["pep_ca_shift_rmsd"] if c_exp["pep_ca_shift_rmsd"] > 1e-6 else np.nan
        return {
            **row,
            "exp_mhc_rmsd": c_exp["mhc_a1a2_rmsd"],
            "exp_pep_ca_shift": c_exp["pep_ca_shift_rmsd"],
            "exp_pep_heavy_shift": c_exp["pep_heavy_shift_rmsd"],
            "exp_cdr3a_shift": c_exp["cdr3a_ca_shift_rmsd"],
            "exp_cdr3b_shift": c_exp["cdr3b_ca_shift_rmsd"],
            "exp_contact_jaccard_shift": c_exp["contact_jaccard_shift"],
            "af_on_precomp_mhc_rmsd": c_af["mhc_a1a2_rmsd"],
            "af_on_precomp_pep_ca_shift": c_af["pep_ca_shift_rmsd"],
            "af_on_precomp_pep_heavy_shift": c_af["pep_heavy_shift_rmsd"],
            "af_on_precomp_cdr3a_shift": c_af["cdr3a_ca_shift_rmsd"],
            "af_on_precomp_cdr3b_shift": c_af["cdr3b_ca_shift_rmsd"],
            "af_on_precomp_contact_jaccard_shift": c_af["contact_jaccard_shift"],
            "af_on_precomp_shift_ratio": ratio,
            "af_on_precomp_pep_cos": d_stat["pep_shift_cosine"],
            "wt_pep_rmsd_vs_exp": d_stat["wt_pep_rmsd_vs_exp"],
            "mut_pep_rmsd_vs_exp": d_stat["mut_pep_rmsd_vs_exp"],
            "exp_delta_n45": f_em["n_contacts_45_tot"] - f_ew["n_contacts_45_tot"],
            "af_on_delta_n45": f_am["n_contacts_45_tot"] - f_aw["n_contacts_45_tot"],
            "exp_empty_interface": int(f_ew["empty_interface"] or f_em["empty_interface"]),
            "af_empty_interface": int(f_aw["empty_interface"] or f_am["empty_interface"]),
        }
    except Exception as exc:
        return {**row, "error": str(exc)}


def adjudicate_precomp_af3_on(paths: TCR3dPaths) -> dict:
    """Compute or load 183-docked reference AF3 Templates-ON crystal-pair comparisons."""
    out_csv = paths.stage3_dir / "tcr3d_precomp_af3_on_comparisons.csv"
    out_json = paths.stage3_dir / "tcr3d_precomp_af3_on_summary.json"
    pre_dir = paths.precomp_af3_pdb_dir
    cif_dir = paths.rcsb_dir
    if pre_dir and cif_dir.exists():
        pep_df = pd.read_csv(paths.stage0_dir / "tcr3d_peptide_mutant_pairs.csv")
        tcr_df = pd.read_csv(paths.stage0_dir / "tcr3d_tcr_mutant_pairs.csv")
        pep_df = pep_df[pep_df["clean_canonical_pep"] == True].copy()
        pep_df["pair_class"] = "peptide_mutant"
        tcr_df["pair_class"] = "tcr_mutant"
        tasks = [(r, cif_dir, pre_dir) for r in (pep_df.to_dict("records") + tcr_df.to_dict("records"))]
        with ProcessPoolExecutor(max_workers=2) as ex:
            res = [r for r in ex.map(_process_precomp_pair, tasks) if r is not None]
        out_df = pd.DataFrame(res)
    else:
        src_csv = paths.precomputed_af3_dir / "tcr3d_precomp_af3_on_comparisons.csv"
        if not src_csv.exists():
            return {}
        out_df = pd.read_csv(src_csv)
    out_df.to_csv(out_csv, index=False)

    valid = out_df[out_df["error"].isna()] if "error" in out_df.columns else out_df
    docked = valid[valid["exp_empty_interface"] == 0].copy()
    summary: dict = {}
    for pc, g in docked.groupby("pair_class"):
        for post_flag, gs in [
            ("all", g),
            ("both_post", g[g["both_post"] == True]),
            ("pre_only", g[g["any_post"] == False]),
        ]:
            if len(gs) == 0:
                continue
            summary[f"{pc}__{post_flag}"] = {
                "n_pairs": int(len(gs)),
                "exp_pep_ca_shift_median": float(gs["exp_pep_ca_shift"].median()),
                "af_pep_ca_shift_median": float(gs["af_on_precomp_pep_ca_shift"].median()),
                "exp_cdr3a_shift_median": float(gs["exp_cdr3a_shift"].median()),
                "af_cdr3a_shift_median": float(gs["af_on_precomp_cdr3a_shift"].median()),
                "exp_cdr3b_shift_median": float(gs["exp_cdr3b_shift"].median()),
                "af_cdr3b_shift_median": float(gs["af_on_precomp_cdr3b_shift"].median()),
                "shift_ratio_median": float(gs["af_on_precomp_shift_ratio"].median()),
                "pep_cos_median": float(gs["af_on_precomp_pep_cos"].median()),
                "exp_jaccard_shift_median": float(gs["exp_contact_jaccard_shift"].median()),
                "af_jaccard_shift_median": float(gs["af_on_precomp_contact_jaccard_shift"].median()),
                "wt_pep_rmsd_median": float(gs["wt_pep_rmsd_vs_exp"].median()),
                "mut_pep_rmsd_median": float(gs["mut_pep_rmsd_vs_exp"].median()),
            }
    summary["_audit_counts"] = {
        "total_rows": int(len(out_df)),
        "valid_rows": int(len(valid)),
        "exp_docked_asu_rows": int(len(docked)),
        "exp_undocked_asu_excluded": int(len(valid) - len(docked)),
    }
    out_json.write_text(json.dumps(summary, indent=2))
    return summary


def adjudicate_pillar3_templates(paths: TCR3dPaths) -> dict:
    """Compare experimental mutant crystal shifts against paired AF3 Templates ON and OFF runs."""
    run_dirs = (
        sorted(paths.af3_runs_dir.glob("*/out"))
        if paths.af3_runs_dir and paths.af3_runs_dir.exists()
        else []
    )
    cif_dir = paths.rcsb_dir

    df_p3 = pd.DataFrame()
    df_sham = pd.DataFrame()
    df_disp = pd.DataFrame()

    if run_dirs and cif_dir.exists():
        pep_df = pd.read_csv(paths.stage0_dir / "tcr3d_peptide_mutant_pairs.csv")
        pep_df = pep_df[pep_df["clean_canonical_pep"] == True].copy()
        pep_df["pair_class"] = "peptide_mutant"
        tcr_df = pd.read_csv(paths.stage0_dir / "tcr3d_tcr_mutant_pairs.csv").copy()
        tcr_df["pair_class"] = "tcr_mutant"

        extra_2026 = [
            {"pair_class": "peptide_mutant", "pdb_wt": "9PBG", "pdb_mut": "9PBH", "both_post": True, "any_post": True},
            {"pair_class": "peptide_mutant", "pdb_wt": "9WC2", "pdb_mut": "9WC3", "both_post": True, "any_post": True},
        ]
        seen_pairs = set(zip(pep_df["pdb_wt"], pep_df["pdb_mut"])) | set(zip(tcr_df["pdb_wt"], tcr_df["pdb_mut"]))
        rows = pep_df.to_dict("records") + tcr_df.to_dict("records")
        for ex in extra_2026:
            if (ex["pdb_wt"], ex["pdb_mut"]) not in seen_pairs and (ex["pdb_mut"], ex["pdb_wt"]) not in seen_pairs:
                rows.append(ex)

        records = []
        for r in rows:
            p1, p2 = str(r["pdb_wt"]), str(r["pdb_mut"])
            ew, em = cif_dir / f"{p1}.cif", cif_dir / f"{p2}.cif"
            on_w = _find_model_cif(run_dirs, f"{p1.lower()}_on")
            on_m = _find_model_cif(run_dirs, f"{p2.lower()}_on")
            off_w = _find_model_cif(run_dirs, f"{p1.lower()}_off")
            off_m = _find_model_cif(run_dirs, f"{p2.lower()}_off")
            if not (ew.exists() and em.exists() and on_w and on_m and off_w and off_m):
                continue
            try:
                c_exp = compare_complex_pair(ew, em)
                f_ew, _ = extract_single_complex_features(ew)
                f_em, _ = extract_single_complex_features(em)
                if f_ew["empty_interface"] or f_em["empty_interface"]:
                    continue
                c_on = compare_complex_pair(on_w, on_m)
                c_off = compare_complex_pair(off_w, off_m)
                d_on = mutant_shift_direction_cosine(ew, em, on_w, on_m)
                d_off = mutant_shift_direction_cosine(ew, em, off_w, off_m)
                on_off_w = compare_complex_pair(on_w, off_w)
                on_off_m = compare_complex_pair(on_m, off_m)
                exp_s = c_exp["pep_ca_shift_rmsd"]
                records.append({
                    "pair_class": r["pair_class"],
                    "pdb_wt": p1,
                    "pdb_mut": p2,
                    "both_post": bool(r["both_post"]),
                    "any_post": bool(r["any_post"]),
                    "exp_pep_ca_shift": exp_s,
                    "exp_pep_heavy_shift": c_exp["pep_heavy_shift_rmsd"],
                    "exp_cdr3a_shift": c_exp["cdr3a_ca_shift_rmsd"],
                    "exp_cdr3b_shift": c_exp["cdr3b_ca_shift_rmsd"],
                    "exp_jaccard_shift": c_exp["contact_jaccard_shift"],
                    "on_pep_ca_shift": c_on["pep_ca_shift_rmsd"],
                    "on_cdr3a_shift": c_on["cdr3a_ca_shift_rmsd"],
                    "on_cdr3b_shift": c_on["cdr3b_ca_shift_rmsd"],
                    "on_jaccard_shift": c_on["contact_jaccard_shift"],
                    "on_shift_ratio": c_on["pep_ca_shift_rmsd"] / exp_s if exp_s > 1e-6 else np.nan,
                    "on_pep_cos": d_on["pep_shift_cosine"],
                    "on_wt_pep_rmsd": d_on["wt_pep_rmsd_vs_exp"],
                    "on_mut_pep_rmsd": d_on["mut_pep_rmsd_vs_exp"],
                    "off_pep_ca_shift": c_off["pep_ca_shift_rmsd"],
                    "off_cdr3a_shift": c_off["cdr3a_ca_shift_rmsd"],
                    "off_cdr3b_shift": c_off["cdr3b_ca_shift_rmsd"],
                    "off_jaccard_shift": c_off["contact_jaccard_shift"],
                    "off_shift_ratio": c_off["pep_ca_shift_rmsd"] / exp_s if exp_s > 1e-6 else np.nan,
                    "off_pep_cos": d_off["pep_shift_cosine"],
                    "off_wt_pep_rmsd": d_off["wt_pep_rmsd_vs_exp"],
                    "off_mut_pep_rmsd": d_off["mut_pep_rmsd_vs_exp"],
                    "delta_on_minus_off_wt_pep": on_off_w["pep_ca_shift_rmsd"],
                    "delta_on_minus_off_mut_pep": on_off_m["pep_ca_shift_rmsd"],
                    "delta_on_minus_off_wt_cdr3b": on_off_w["cdr3b_ca_shift_rmsd"],
                    "delta_on_minus_off_mut_cdr3b": on_off_m["cdr3b_ca_shift_rmsd"],
                })
            except Exception as exc:
                print(f"[Pillar3] skip {p1}-{p2}: {exc}")
        if records:
            df_p3 = pd.DataFrame(records)

        sham_records = []
        for pdb in ["8en8", "7ow5", "8gvb"]:
            cifs = {
                1: _find_model_cif(run_dirs, f"{pdb}_off"),
                2: _find_model_cif(run_dirs, f"{pdb}_off_s2"),
                3: _find_model_cif(run_dirs, f"{pdb}_off_s3"),
            }
            avail = [(s, p) for s, p in cifs.items() if p is not None]
            for i in range(len(avail)):
                for j in range(i + 1, len(avail)):
                    s1, p1 = avail[i]
                    s2, p2 = avail[j]
                    cmp = compare_complex_pair(p1, p2)
                    sham_records.append({
                        "pdb": pdb.upper(),
                        "seed_a": s1,
                        "seed_b": s2,
                        "pep_ca_shift": cmp["pep_ca_shift_rmsd"],
                        "cdr3a_shift": cmp["cdr3a_ca_shift_rmsd"],
                        "cdr3b_shift": cmp["cdr3b_ca_shift_rmsd"],
                        "jaccard_shift": cmp["contact_jaccard_shift"],
                    })
        if sham_records:
            df_sham = pd.DataFrame(sham_records)

        sample_disp = []
        for rdir in run_dirs:
            for sub in sorted(rdir.iterdir()):
                if not sub.is_dir():
                    continue
                m = re.match(r"^([a-z0-9]{4})_(on|off)$", sub.name)
                if not m:
                    continue
                pdb, mode = m.group(1), m.group(2)
                s0 = sub / f"seed-1_sample-0/{sub.name}_seed-1_sample-0_model.cif"
                s1 = sub / f"seed-1_sample-1/{sub.name}_seed-1_sample-1_model.cif"
                if s0.exists() and s1.exists():
                    cmp = compare_complex_pair(s0, s1)
                    sample_disp.append({
                        "pdb": pdb.upper(),
                        "mode": mode,
                        "pep_ca_shift": cmp["pep_ca_shift_rmsd"],
                        "cdr3a_shift": cmp["cdr3a_ca_shift_rmsd"],
                        "cdr3b_shift": cmp["cdr3b_ca_shift_rmsd"],
                        "jaccard_shift": cmp["contact_jaccard_shift"],
                    })
        if sample_disp:
            df_disp = pd.DataFrame(sample_disp)

    if len(df_p3) == 0:
        df_p3 = pd.read_csv(paths.precomputed_af3_dir / "pillar3_paired_on_off.csv")
    if len(df_sham) == 0:
        df_sham = pd.read_csv(paths.precomputed_af3_dir / "pillar3_wt_sham_seeds.csv")
    if len(df_disp) == 0:
        df_disp = pd.read_csv(paths.precomputed_af3_dir / "pillar3_diffusion_sample_dispersion.csv")

    df_p3.to_csv(paths.stage3_dir / "pillar3_paired_on_off.csv", index=False)
    df_sham.to_csv(paths.stage3_dir / "pillar3_wt_sham_seeds.csv", index=False)
    df_disp.to_csv(paths.stage3_dir / "pillar3_diffusion_sample_dispersion.csv", index=False)

    pw_summary = {}
    if paths.af3_pdb_pairwise_csv and paths.af3_pdb_pairwise_csv.exists():
        pw = pd.read_csv(paths.af3_pdb_pairwise_csv)
        pw_summary = {
            "n_pairwise_rows": int(len(pw)),
            "n_pdbs": int(pw["pdb_id"].nunique()),
            "median_pep_rmsd": float(pw["rmsd_Peptide"].median()),
            "median_cdr3a_rmsd": float(pw["rmsd_CDR_TCRA"].median()),
            "median_cdr3b_rmsd": float(pw["rmsd_CDR_TCRB"].median()),
        }

    strata = {}
    if len(df_p3):
        subsets = [
            ("all", df_p3),
            ("both_post", df_p3[df_p3["both_post"]]),
            ("pre_only", df_p3[~df_p3["any_post"]]),
            ("peptide_mutant_both_post", df_p3[df_p3["both_post"] & (df_p3["pair_class"] == "peptide_mutant")]),
            ("tcr_mutant_both_post", df_p3[df_p3["both_post"] & (df_p3["pair_class"] == "tcr_mutant")]),
        ]
        for label, g in subsets:
            if len(g) == 0:
                continue
            w_cos = wilcoxon(g["on_pep_cos"], g["off_pep_cos"]).pvalue if len(g) >= 5 else np.nan
            w_shift = wilcoxon(g["on_pep_ca_shift"], g["off_pep_ca_shift"]).pvalue if len(g) >= 5 else np.nan
            strata[label] = {
                "n_pairs": int(len(g)),
                "exp_pep_shift_med": float(g["exp_pep_ca_shift"].median()),
                "on_pep_shift_med": float(g["on_pep_ca_shift"].median()),
                "off_pep_shift_med": float(g["off_pep_ca_shift"].median()),
                "on_cdr3b_shift_med": float(g["on_cdr3b_shift"].median()),
                "off_cdr3b_shift_med": float(g["off_cdr3b_shift"].median()),
                "on_jaccard_med": float(g["on_jaccard_shift"].median()),
                "off_jaccard_med": float(g["off_jaccard_shift"].median()),
                "on_pep_cos_med": float(g["on_pep_cos"].median()),
                "off_pep_cos_med": float(g["off_pep_cos"].median()),
                "on_wt_rmsd_med": float(g["on_wt_pep_rmsd"].median()),
                "off_wt_rmsd_med": float(g["off_wt_pep_rmsd"].median()),
                "on_mut_rmsd_med": float(g["on_mut_pep_rmsd"].median()),
                "off_mut_rmsd_med": float(g["off_mut_pep_rmsd"].median()),
                "delta_on_off_wt_med": float(g["delta_on_minus_off_wt_pep"].median()),
                "wilcoxon_p_cdr3b_on_vs_off": float(wilcoxon(g["on_cdr3b_shift"] - g["off_cdr3b_shift"]).pvalue) if len(g) >= 5 else None,
                "wilcoxon_p_turnover_on_vs_off": float(wilcoxon(g["on_jaccard_shift"] - g["off_jaccard_shift"]).pvalue) if len(g) >= 5 else None,
                "wilcoxon_p_cos_on_vs_off": float(w_cos) if not np.isnan(w_cos) else None,
                "wilcoxon_p_shift_on_vs_off": float(w_shift) if not np.isnan(w_shift) else None,
            }

    return {
        "n_paired_on_off_evaluated": int(len(df_p3)),
        "strata": strata,
        "wt_sham_seed_dispersion": {
            "n_pairs": int(len(df_sham)),
            "pep_ca_shift_median": float(df_sham["pep_ca_shift"].median()) if len(df_sham) else None,
            "cdr3b_shift_median": float(df_sham["cdr3b_shift"].median()) if len(df_sham) else None,
            "jaccard_shift_median": float(df_sham["jaccard_shift"].median()) if len(df_sham) else None,
        },
        "diffusion_sample_dispersion": {
            mode: {
                "n": int(len(gm)),
                "pep_ca_shift_median": float(gm["pep_ca_shift"].median()),
                "cdr3b_shift_median": float(gm["cdr3b_shift"].median()),
                "jaccard_shift_median": float(gm["jaccard_shift"].median()),
            }
            for mode, gm in df_disp.groupby("mode")
        } if len(df_disp) else {},
        "precomp_269pdb_5seed_consensus": pw_summary,
    }


def adjudicate_arm_b_wang(paths: TCR3dPaths) -> dict:
    """Evaluate Delta_geom (bits/tetrad) on folded Wang-Garcia isogenic HLA-B*27:05 tetrads."""
    feat_df = pd.DataFrame()
    if paths.af3_runs_dir and paths.af3_runs_dir.exists():
        wang_dirs = sorted(
            paths.af3_runs_dir.glob("arm_b_wang_k*/out"),
            key=lambda p: len(list(p.glob("*/*_model.cif"))),
            reverse=True,
        )
        if wang_dirs and len(list(wang_dirs[0].glob("*/*_model.cif"))) > 0:
            feat_df = _extract_folder_features(wang_dirs[0])
            feat_df = _add_seq_cross_features(feat_df)
    if len(feat_df) == 0:
        pre_csv = paths.precomputed_af3_dir / "arm_b1_wang_corner_features.csv"
        if not pre_csv.exists():
            return {"status": "not_folded"}
        feat_df = pd.read_csv(pre_csv)
        if "cif_path" in feat_df:
            feat_df = feat_df.drop(columns="cif_file", errors="ignore")

    feat_df.to_csv(paths.stage3_dir / "arm_b1_wang_corner_features.csv", index=False)

    inv_var = {
        "19_2": "19.2",
        "19_2c1": "19.2C1",
        "19_2c2": "19.2C2",
        "19_2c3": "19.2C3",
        "19_2c4": "19.2C4",
        "19_2c5": "19.2C5",
    }
    feat_df["variant"] = feat_df["job_name"].str.extract(r"^w_(19_2(?:c[1-5])?)_")[0].map(inv_var)
    feat_df["epitope"] = feat_df["job_name"].str.extract(r"^w_19_2(?:c[1-5])?_([a-z]+)$")[0].str.upper()

    disc = pd.read_csv(paths.stage0_dir / "wang2026_19_2_discordant_peptides.csv", index_col=0)
    corner_map = feat_df.set_index(["variant", "epitope"]).to_dict("index")
    vars_avail = sorted(feat_df["variant"].dropna().unique())
    peps_avail = sorted(feat_df["epitope"].dropna().unique())

    tet_rows = []
    for i in range(len(peps_avail)):
        for j in range(i + 1, len(peps_avail)):
            p1, p2 = peps_avail[i], peps_avail[j]
            if p1 not in disc.index or p2 not in disc.index:
                continue
            for a in range(len(vars_avail)):
                for b in range(a + 1, len(vars_avail)):
                    r1, r2 = vars_avail[a], vars_avail[b]
                    if any((r, p) not in corner_map for r in (r1, r2) for p in (p1, p2)):
                        continue
                    y11, y12 = disc.loc[p1, r1], disc.loc[p2, r1]
                    y21, y22 = disc.loc[p1, r2], disc.loc[p2, r2]
                    if any(pd.isna(v) for v in (y11, y12, y21, y22)):
                        continue
                    if y11 == 1 and y22 == 1 and y12 == 0 and y21 == 0:
                        z = 1
                    elif y11 == 0 and y22 == 0 and y12 == 1 and y21 == 1:
                        z = 0
                    else:
                        continue
                    d11, d22 = corner_map[(r1, p1)], corner_map[(r2, p2)]
                    d12, d21 = corner_map[(r1, p2)], corner_map[(r2, p1)]
                    row = {"r1": r1, "r2": r2, "p1": p1, "p2": p2, "Z": z}
                    for c in BASELINE_COLS + LOCAL_GEOM_COLS:
                        row[f"c_{c}"] = tetrad_contrast(d11[c], d22[c], d12[c], d21[c])
                    tet_rows.append(row)

    tdf = pd.DataFrame(tet_rows)
    tdf.to_csv(paths.stage3_dir / "arm_b1_wang_tetrads.csv", index=False)
    if len(tdf) < 10:
        return {"status": "too_few_tetrads", "n_tetrads": int(len(tdf))}

    Xb = tdf[[f"c_{c}" for c in BASELINE_COLS]].fillna(0.0).to_numpy()
    Xf = tdf[[f"c_{c}" for c in (BASELINE_COLS + LOCAL_GEOM_COLS)]].fillna(0.0).to_numpy()
    Z = tdf["Z"].to_numpy()
    rp_list = list(zip(tdf["r1"], tdf["r2"]))
    pp_list = list(zip(tdf["p1"], tdf["p2"]))
    r_cmap = {v: i for i, v in enumerate(sorted(set(tdf["r1"]) | set(tdf["r2"])))}
    all_p = sorted(set(tdf["p1"]) | set(tdf["p2"]))
    p_cmap_motif = _peptide_motif_clusters(all_p)
    p_cmap_exact = {p: i for i, p in enumerate(all_p)}

    res = two_way_disjoint_oof(
        Xb, Xf, Z, rp_list, pp_list, r_cmap, p_cmap_motif,
        n_perm=10000, n_boot=2000, seed=2026, disjoint_mode="peptide",
    )
    res_exact_pep = two_way_disjoint_oof(
        Xb, Xf, Z, rp_list, pp_list, r_cmap, p_cmap_exact,
        n_perm=5000, n_boot=1000, seed=2026, disjoint_mode="peptide",
    )
    Xb_struct = tdf[[f"c_{c}" for c in BASELINE_AF3_COLS]].fillna(0.0).to_numpy()
    Xf_struct = tdf[[f"c_{c}" for c in (BASELINE_AF3_COLS + LOCAL_GEOM_COLS)]].fillna(0.0).to_numpy()
    res_struct = two_way_disjoint_oof(
        Xb_struct, Xf_struct, Z, rp_list, pp_list, r_cmap, p_cmap_motif,
        n_perm=5000, n_boot=1000, seed=2026, disjoint_mode="peptide",
    )
    seq_cols = ["seq_charge_prod", "seq_hydro_prod", "seq_mw_prod"]
    X_seq = tdf[[f"c_{c}" for c in seq_cols]].fillna(0.0).to_numpy()
    res_seq = two_way_disjoint_oof(
        X_seq, Xf, Z, rp_list, pp_list, r_cmap, p_cmap_motif,
        n_perm=5000, n_boot=1000, seed=2026, disjoint_mode="peptide",
    )

    used_corners = sorted(
        {(r["r1"], r["p1"]) for _, r in tdf.iterrows()}
        | {(r["r2"], r["p2"]) for _, r in tdf.iterrows()}
        | {(r["r1"], r["p2"]) for _, r in tdf.iterrows()}
        | {(r["r2"], r["p1"]) for _, r in tdf.iterrows()}
    )
    rng_pl = np.random.default_rng(2026)
    corner_plac_deltas = []
    for s in range(25):
        perm = rng_pl.permutation(len(used_corners))
        shuf_f = {used_corners[i]: corner_map[used_corners[perm[i]]] for i in range(len(used_corners))}
        Xf_sh = []
        for _, r in tdf.iterrows():
            vals = [r[f"c_{c}"] for c in BASELINE_COLS]
            d11 = shuf_f[(r["r1"], r["p1"])]
            d22 = shuf_f[(r["r2"], r["p2"])]
            d12 = shuf_f[(r["r1"], r["p2"])]
            d21 = shuf_f[(r["r2"], r["p1"])]
            for c in LOCAL_GEOM_COLS:
                vals.append(tetrad_contrast(d11[c], d22[c], d12[c], d21[c]))
            Xf_sh.append(vals)
        r_sh = two_way_disjoint_oof(
            Xb, np.asarray(Xf_sh, dtype=float), Z, rp_list, pp_list, r_cmap, p_cmap_motif,
            n_perm=1, n_boot=1, seed=2026 + s, disjoint_mode="peptide",
        )
        corner_plac_deltas.append(r_sh.delta_geom_bits)

    uni = {}
    for c in BASELINE_COLS + LOCAL_GEOM_COLS:
        vals = tdf[f"c_{c}"].fillna(0.0).to_numpy()
        signed = (2 * Z - 1) * vals
        auc = float(roc_auc_score(np.concatenate([Z, 1 - Z]), np.concatenate([vals, -vals])))
        uni[c] = {
            "auc_sym": auc,
            "acc_pos_dir": float(np.mean(signed > 0)),
            "signed_mean": float(np.mean(signed)),
        }

    sensitivity = sample_summary(paths.precomputed_af3_dir / "b27_diffusion_features.csv", paths.stage3_dir, tdf, p_cmap_motif,
                                 BASELINE_COLS, BASELINE_SEQ_CROSS_COLS, LOCAL_GEOM_COLS)
    primary = next(g for g in sensitivity["gains"] if g["selection"] == "top" and g["baseline"] == "B")
    if primary["delta"] >= 0.05 and primary["ci_low"] > 0 and primary["p_block"] < 0.01:
        verdict = "POSITIVE_GAIN"
    elif primary["ci_high"] < 0.05:
        verdict = "CLEAN_BOUNDED_NULL"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "status": "completed",
        "n_corners_folded": int(len(feat_df)),
        "n_distinct_tetrad_corners": int(len(used_corners)),
        "sample_sensitivity": sensitivity,
        "n_peptides_covered": int(len(peps_avail)),
        "n_variants_covered": int(len(vars_avail)),
        "n_tetrads": res.n_tetrads,
        "delta_geom_bits": res.delta_geom_bits,
        "ci95_low": res.ci95_low,
        "ci95_high": res.ci95_high,
        "perm_p_value": res.perm_p_value,
        "placebo_delta_bits": res.placebo_delta_bits,
        "corner_placebo_delta_bits_mean": float(np.mean(corner_plac_deltas)),
        "corner_placebo_delta_bits_median": float(np.median(corner_plac_deltas)),
        "bits_baseline": res.bits_baseline,
        "bits_full": res.bits_full,
        "acc_baseline": res.acc_baseline,
        "acc_full": res.acc_full,
        "auc_baseline": res.auc_baseline,
        "auc_full": res.auc_full,
        "decision_gate": verdict,
        "motif_clusters_count": len(set(p_cmap_motif.values())),
        "sensitivity_per_peptide_disjoint": {
            "delta_geom_bits": res_exact_pep.delta_geom_bits,
            "ci95_low": res_exact_pep.ci95_low,
            "ci95_high": res_exact_pep.ci95_high,
            "perm_p_value": res_exact_pep.perm_p_value,
            "auc_baseline": res_exact_pep.auc_baseline,
            "auc_full": res_exact_pep.auc_full,
        },
        "sensitivity_af3_conf_only_baseline": {
            "delta_geom_bits": res_struct.delta_geom_bits,
            "ci95_low": res_struct.ci95_low,
            "ci95_high": res_struct.ci95_high,
            "perm_p_value": res_struct.perm_p_value,
            "auc_baseline": res_struct.auc_baseline,
            "auc_full": res_struct.auc_full,
        },
        "sensitivity_seq_only_baseline": {
            "delta_geom_bits": res_seq.delta_geom_bits,
            "ci95_low": res_seq.ci95_low,
            "ci95_high": res_seq.ci95_high,
            "perm_p_value": res_seq.perm_p_value,
            "auc_baseline": res_seq.auc_baseline,
            "acc_baseline": res_seq.acc_baseline,
            "auc_full": res_seq.auc_full,
        },
        "univariate_tetrad_auc": uni,
    }


def adjudicate_arm_b2_activation(paths: TCR3dPaths) -> dict:
    """Evaluate functional T-cell activation tetrads if arm_b2_act predictions exist."""
    if not paths.af3_runs_dir:
        return {"status": "not_folded"}
    act_dir = paths.af3_runs_dir / "arm_b2_act/out"
    if not act_dir.exists() or len(list(act_dir.glob("*/*_model.cif"))) == 0:
        return {"status": "not_folded"}
    feat_df = _extract_folder_features(act_dir)
    feat_df = _add_seq_cross_features(feat_df)
    feat_df.to_csv(paths.stage3_dir / "arm_b2_activation_corner_features.csv", index=False)
    act = pd.read_csv(paths.wang_file("activation_binary.csv"), index_col=0)
    inv_var = {
        "19_2": "19.2", "19_2c1": "19.2C1", "19_2c2": "19.2C2", "19_2c3": "19.2C3",
        "19_2c4": "19.2C4", "19_2c5": "19.2C5", "as42": "4.2", "as43": "4.3", "as84": "8.4",
    }
    feat_df["variant"] = feat_df["job_name"].str.split("_").str[:-1].str.join("_").map(inv_var)
    feat_df["epitope"] = feat_df["job_name"].str.split("_").str[-1].str.upper()
    cmap = feat_df.set_index(["variant", "epitope"]).to_dict("index")
    vars_av = sorted(feat_df["variant"].dropna().unique())
    peps_av = sorted(feat_df["epitope"].dropna().unique())
    trows = []
    for i in range(len(peps_av)):
        for j in range(i + 1, len(peps_av)):
            p1, p2 = peps_av[i], peps_av[j]
            if p1 not in act.index or p2 not in act.index:
                continue
            for a in range(len(vars_av)):
                for b in range(a + 1, len(vars_av)):
                    r1, r2 = vars_av[a], vars_av[b]
                    if any((r, p) not in cmap for r in (r1, r2) for p in (p1, p2)):
                        continue
                    y11, y12, y21, y22 = act.loc[p1, r1], act.loc[p2, r1], act.loc[p1, r2], act.loc[p2, r2]
                    if y11 == 1 and y22 == 1 and y12 == 0 and y21 == 0:
                        z = 1
                    elif y11 == 0 and y22 == 0 and y12 == 1 and y21 == 1:
                        z = 0
                    else:
                        continue
                    d11, d22, d12, d21 = cmap[(r1, p1)], cmap[(r2, p2)], cmap[(r1, p2)], cmap[(r2, p1)]
                    row = {"r1": r1, "r2": r2, "p1": p1, "p2": p2, "Z": z}
                    for c in BASELINE_COLS + LOCAL_GEOM_COLS:
                        row[f"c_{c}"] = tetrad_contrast(d11[c], d22[c], d12[c], d21[c])
                    trows.append(row)
    tdf = pd.DataFrame(trows)
    tdf.to_csv(paths.stage3_dir / "arm_b2_activation_tetrads.csv", index=False)
    if len(tdf) < 6:
        return {"status": "too_few_tetrads", "n_corners": int(len(feat_df)), "n_tetrads": int(len(tdf))}
    Xb = tdf[[f"c_{c}" for c in BASELINE_COLS]].fillna(0.0).to_numpy()
    Xf = tdf[[f"c_{c}" for c in (BASELINE_COLS + LOCAL_GEOM_COLS)]].fillna(0.0).to_numpy()
    Z = tdf["Z"].to_numpy()
    rp_list = list(zip(tdf["r1"], tdf["r2"]))
    pp_list = list(zip(tdf["p1"], tdf["p2"]))
    r_cmap = {v: i for i, v in enumerate(sorted(set(tdf["r1"]) | set(tdf["r2"])))}
    p_cmap = {p: i for i, p in enumerate(sorted(set(tdf["p1"]) | set(tdf["p2"])))}
    res = two_way_disjoint_oof(
        Xb, Xf, Z, rp_list, pp_list, r_cmap, p_cmap,
        n_perm=5000, n_boot=1000, seed=2026, disjoint_mode="peptide",
    )
    return {
        "status": "completed",
        "n_corners_folded": int(len(feat_df)),
        "n_tetrads": res.n_tetrads,
        "delta_geom_bits": res.delta_geom_bits,
        "ci95_low": res.ci95_low,
        "ci95_high": res.ci95_high,
        "perm_p_value": res.perm_p_value,
        "acc_baseline": res.acc_baseline,
        "acc_full": res.acc_full,
        "auc_baseline": res.auc_baseline,
        "auc_full": res.auc_full,
    }


def _parse_kd(val) -> float:
    s = str(val).strip()
    if not s or s.lower() in {"nan", "na", "n.d."}:
        return np.nan
    m = re.match(r"([0-9]+(?:\.[0-9]+)?(?:e[-+]?\d+)?)", s, re.I)
    return float(m.group(1)) if m else np.nan


def compute_dynatph_crystal_comparison(
    paths: TCR3dPaths,
    by_pdb: pd.DataFrame,
    kd_by_pdb: pd.DataFrame,
    dyna_desc: pd.DataFrame,
) -> dict:
    """Compare crystal <4.5 A CDR3-peptide contacts against DynaTPH MD frequencies."""
    cif_dir = paths.rcsb_dir
    df_c = pd.DataFrame()
    if cif_dir.exists() and any(cif_dir.glob("*.cif")):
        rows = []
        for _, r in by_pdb.iterrows():
            pdb = str(r["PDB"]).upper()
            cif = cif_dir / f"{pdb}.cif"
            if not cif.exists():
                continue
            try:
                f, pairs = extract_single_complex_features(cif, include_confidences=False)
                if f.get("empty_interface", 1):
                    continue
                rows.append({
                    "PDB": pdb,
                    "md_contact_sum": float(r["md_contact_sum"]),
                    "md_persistent_n05": int(r["md_persistent_n05"]),
                    "md_transient_n01_05": int(r["md_transient_n01_05"]),
                    "cryst_contacts_45": int(f["n_contacts_45_tot"]),
                    "cryst_contacts_45_b": int(f["n_contacts_45_b"]),
                    "cryst_res_pairs_45": int(f["n_res_pairs_45_tot"]),
                    "cryst_res_pairs_45_a": int(sum(1 for chain_tag, _, _ in pairs if chain_tag == "A")),
                    "cryst_res_pairs_45_b": int(sum(1 for chain_tag, _, _ in pairs if chain_tag == "B")),
                    "cryst_hbonds_35": int(f["n_hbonds_35_tot"]),
                    "cryst_cc_45": int(f["n_hydrophobic_cc_45"]),
                })
            except Exception:
                continue
        if rows:
            df_c = pd.DataFrame(rows).merge(kd_by_pdb, on="PDB", how="left").merge(
                dyna_desc[["PDBID", "md_tcr_contact_mean", "md_tcr_hbond_mean", "md_sasa_pep"]],
                left_on="PDB", right_on="PDBID", how="left",
            )

    if len(df_c) == 0:
        pre_csv = paths.precomputed_af3_dir / "dynatph_crystal_vs_md.csv"
        if not pre_csv.exists():
            return {}
        df_c = pd.read_csv(pre_csv)

    df_c.to_csv(paths.stage3_dir / "dynatph_crystal_vs_md.csv", index=False)
    r_res_md, p_res_md = spearmanr(df_c["cryst_res_pairs_45"], df_c["md_contact_sum"])
    r_resb_md, p_resb_md = spearmanr(df_c["cryst_res_pairs_45_b"], df_c["md_contact_sum"])
    r_atom_md, p_atom_md = spearmanr(df_c["cryst_contacts_45"], df_c["md_contact_sum"])
    r_res_n05, p_res_n05 = spearmanr(df_c["cryst_res_pairs_45"], df_c["md_persistent_n05"])

    # Restore ties between identical reported affinities after log conversion and CSV I/O.
    kd_sub = df_c.dropna(subset=["log10_kd"]).round({"log10_kd": 12, "md_contact_sum": 12})
    r_cryst_kd, p_cryst_kd = spearmanr(kd_sub["cryst_contacts_45"], kd_sub["log10_kd"])
    r_md_kd, p_md_kd = spearmanr(kd_sub["md_contact_sum"], kd_sub["log10_kd"])
    r_tot_kd, p_tot_kd = spearmanr(kd_sub["md_tcr_contact_mean"], kd_sub["log10_kd"])

    summary = {
        "n_matched_crystals": int(len(df_c)),
        "n_matched_with_kd": int(len(kd_sub)),
        "spearman_cryst_res45_vs_md_sum": float(r_res_md),
        "p_cryst_res45_vs_md_sum": float(p_res_md),
        "spearman_cryst_res45_b_vs_md_sum": float(r_resb_md),
        "p_cryst_res45_b_vs_md_sum": float(p_resb_md),
        "spearman_cryst_atom45_vs_md_sum": float(r_atom_md),
        "p_cryst_atom45_vs_md_sum": float(p_atom_md),
        "spearman_cryst_res45_vs_md_persistent_n05": float(r_res_n05),
        "p_cryst_res45_vs_md_persistent_n05": float(p_res_n05),
        "spearman_cryst_atom45_vs_log10kd": float(r_cryst_kd),
        "p_cryst_atom45_vs_log10kd": float(p_cryst_kd),
        "spearman_md_sum_vs_log10kd": float(r_md_kd),
        "p_md_sum_vs_log10kd": float(p_md_kd),
        "spearman_md_tcr_total_vs_log10kd": float(r_tot_kd),
        "p_md_tcr_total_vs_log10kd": float(p_tot_kd),
    }
    for measure, column in [("res45_b", "cryst_res_pairs_45_b"), ("res45", "cryst_res_pairs_45")]:
        rho, pval = spearmanr(kd_sub[column], kd_sub["log10_kd"])
        summary[f"spearman_cryst_{measure}_vs_log10kd"] = float(rho)
        summary[f"p_cryst_{measure}_vs_log10kd"] = float(pval)

    (paths.stage3_dir / "dynatph_crystal_vs_md_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def adjudicate_arm_c_atlas_skempi_dynatph(paths: TCR3dPaths) -> dict:
    """Evaluate purified SPR 4-corner dddG cycles (ATLAS) + SKEMPI 2.0 + DynaTPH MD."""
    all_f = pd.DataFrame()
    if paths.af3_runs_dir and paths.af3_runs_dir.exists():
        dfs = []
        for tname in ["a6", "tk3", "b7", "ilaa1b1"]:
            d = paths.af3_runs_dir / f"arm_c_{tname}/out"
            if d.exists():
                f = _extract_folder_features(d)
                if len(f):
                    f["system"] = tname.upper()
                    dfs.append(f)
        if dfs:
            all_f = pd.concat(dfs, ignore_index=True)
            all_f = _add_seq_cross_features(all_f)
    if len(all_f) == 0:
        pre_c = paths.precomputed_af3_dir / "arm_c_atlas_corner_features.csv"
        if pre_c.exists():
            all_f = pd.read_csv(pre_c)
            if "cif_path" in all_f:
                all_f = all_f.drop(columns="cif_file", errors="ignore")

    cyc = read_matched_atlas_cycles(paths.stage0_dir, paths.atlas_dir)
    atlas_eval: dict = {"status": "not_folded"}
    if len(all_f):
        all_f.to_csv(paths.stage3_dir / "arm_c_atlas_corner_features.csv", index=False)
        fmap = all_f.set_index("job_name").to_dict("index")
        cyc_rows = []
        for _, r in cyc.iterrows():
            tn = r["TCRname"].lower()
            tkey = r["TCR_mut_key"]
            tag = re.sub(r"[^A-Za-z0-9]", "", tkey).lower()
            if tn == "tk3":
                k00 = f"tk3_wt_{r['PEP_wt'].lower()}"
                k10 = f"tk3_wt_{r['PEP_mut_seq'].lower()}"
                k01 = f"tk3_{tag}_{r['PEP_wt'].lower()}"
                k11 = f"tk3_{tag}_{r['PEP_mut_seq'].lower()}"
            else:
                tag16 = tag[:16]
                k00 = f"{tn}_wt_{r['PEP_wt'].lower()}"
                k10 = f"{tn}_wt_{r['PEP_mut_seq'].lower()}"
                k01 = f"{tn}_{tag16}_{r['PEP_wt'].lower()}"
                k11 = f"{tn}_{tag16}_{r['PEP_mut_seq'].lower()}"
            if any(k not in fmap for k in (k00, k10, k01, k11)):
                continue
            d00, d10, d01, d11 = fmap[k00], fmap[k10], fmap[k01], fmap[k11]
            row = {
                "TCRname": r["TCRname"],
                "PEP_wt": r["PEP_wt"],
                "PEP_mut": r["PEP_mut_label"],
                "TCR_mut": r["TCR_mut_key"],
                "dddG_kcal": float(r["dddG_kcal"]),
                "abs_dddG_kcal": float(r["abs_dddG_kcal"]),
                "epistatic_ge_05": int(r["abs_dddG_kcal"] >= 0.5),
            }
            for c in BASELINE_COLS + LOCAL_GEOM_COLS:
                row[f"c_{c}"] = tetrad_contrast(d00[c], d11[c], d10[c], d01[c])
            cyc_rows.append(row)

        cdf = pd.DataFrame(cyc_rows)
        cdf.to_csv(paths.stage3_dir / "arm_c_atlas_4corner_contrasts.csv", index=False)
        if len(cdf) >= 6:
            Xb = cdf[[f"c_{c}" for c in BASELINE_COLS]].fillna(0.0).to_numpy()
            Xf = cdf[[f"c_{c}" for c in (BASELINE_COLS + LOCAL_GEOM_COLS)]].fillna(0.0).to_numpy()
            y_dddg = cdf["dddG_kcal"].to_numpy()
            y_abs = cdf["abs_dddG_kcal"].to_numpy()

            loo = LeaveOneOut()
            pred_b_s, pred_f_s, pred_m_s = np.zeros(len(cdf)), np.zeros(len(cdf)), np.zeros(len(cdf))
            pred_b_a, pred_f_a = np.zeros(len(cdf)), np.zeros(len(cdf))
            for tr, te in loo.split(Xb):
                sc_b = np.maximum(Xb[tr].std(axis=0), 1e-8)
                sc_f = np.maximum(Xf[tr].std(axis=0), 1e-8)
                mb = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(Xb[tr] / sc_b, y_dddg[tr])
                mf = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(Xf[tr] / sc_f, y_dddg[tr])
                pred_b_s[te] = mb.predict(Xb[te] / sc_b)
                pred_f_s[te] = mf.predict(Xf[te] / sc_f)
                pred_m_s[te] = np.mean(y_dddg[tr])
                mba = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(np.abs(Xb[tr]) / sc_b, y_abs[tr])
                mfa = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(np.abs(Xf[tr]) / sc_f, y_abs[tr])
                pred_b_a[te] = mba.predict(np.abs(Xb[te]) / sc_b)
                pred_f_a[te] = mfa.predict(np.abs(Xf[te]) / sc_f)

            uni_corrs = {}
            for c in BASELINE_COLS + LOCAL_GEOM_COLS:
                vals = cdf[f"c_{c}"].fillna(0.0).to_numpy()
                if np.std(vals) < 1e-9:
                    continue
                rho_s, p_s = spearmanr(vals, y_dddg)
                rho_a, p_a = spearmanr(np.abs(vals), y_abs)
                uni_corrs[c] = {
                    "spearman_signed_dddg": float(rho_s),
                    "p_signed": float(p_s),
                    "spearman_abs_dddg": float(rho_a),
                    "p_abs": float(p_a),
                }

            cdf_out = cdf.copy()
            cdf_out["pred_base_signed"] = pred_b_s
            cdf_out["pred_full_signed"] = pred_f_s
            cdf_out["pred_base_abs"] = pred_b_a
            cdf_out["pred_full_abs"] = pred_f_a
            cdf_out.to_csv(paths.stage3_dir / "arm_c_atlas_4corner_loocv_preds.csv", index=False)

            atlas_eval = {
                "status": "completed",
                "n_corners_folded": int(len(all_f)),
                "n_cycles_evaluated": int(len(cdf)),
                "systems": cdf["TCRname"].value_counts().to_dict(),
                "loocv_signed_dddg_r_base": float(pearsonr(y_dddg, pred_b_s)[0]),
                "loocv_signed_dddg_r_full": float(pearsonr(y_dddg, pred_f_s)[0]),
                "loocv_signed_dddg_rho_base": float(spearmanr(y_dddg, pred_b_s)[0]),
                "loocv_signed_dddg_rho_full": float(spearmanr(y_dddg, pred_f_s)[0]),
                "loocv_signed_rmse_base": float(np.sqrt(np.mean((y_dddg - pred_b_s) ** 2))),
                "loocv_signed_rmse_full": float(np.sqrt(np.mean((y_dddg - pred_f_s) ** 2))),
                "loocv_signed_rmse_mean_only": float(np.sqrt(np.mean((y_dddg - pred_m_s) ** 2))),
                "loocv_abs_dddg_rho_base": float(spearmanr(y_abs, pred_b_a)[0]),
                "loocv_abs_dddg_rho_full": float(spearmanr(y_abs, pred_f_a)[0]),
                "loocv_abs_rmse_base": float(np.sqrt(np.mean((y_abs - pred_b_a) ** 2))),
                "loocv_abs_rmse_full": float(np.sqrt(np.mean((y_abs - pred_f_a) ** 2))),
                "univariate_correlations": uni_corrs,
            }

    sk_valid = pd.read_csv(paths.stage0_dir / "skempi2_tcr_valid.csv")
    sk_single = sk_valid[~sk_valid["Mutation(s)_cleaned"].astype(str).str.contains(",", na=False)].copy()
    sk_single["abs_ddg"] = sk_single["ddG_kcal"].abs()
    sur = sk_single[sk_single["iMutation_Location(s)"] == "SUR"]["abs_ddg"].dropna()
    cor = sk_single[sk_single["iMutation_Location(s)"] == "COR"]["abs_ddg"].dropna()
    rim = sk_single[sk_single["iMutation_Location(s)"] == "RIM"]["abs_ddg"].dropna()
    int_s = sk_single[sk_single["iMutation_Location(s)"] == "INT"]["abs_ddg"].dropna()
    sup = sk_single[sk_single["iMutation_Location(s)"] == "SUP"]["abs_ddg"].dropna()
    mw_p = float(mannwhitneyu(cor, sur, alternative="greater").pvalue) if (len(cor) and len(sur)) else None

    sk_2mut = pd.read_csv(paths.stage0_dir / "skempi2_2mut_cycles.csv")
    sk_cross_df = sk_2mut[sk_2mut["cross_group"] == True].copy()
    sk_cross = sk_cross_df["abs_dddG"].dropna()
    sk_within = sk_2mut[sk_2mut["cross_group"] == False]["abs_dddG"].dropna()
    n_tcr_pep_cross = int(
        sk_cross_df.apply(
            lambda r: (len(str(r["m1"])) > 1 and str(r["m1"])[1] == "C") or (len(str(r["m2"])) > 1 and str(r["m2"])[1] == "C"),
            axis=1,
        ).sum()
    )
    n_unique_pdb_mut = int(sk_single[["pdb4", "Mutation(s)_cleaned"]].drop_duplicates().shape[0])
    mw_2mut_p = float(mannwhitneyu(sk_cross, sk_within, alternative="greater").pvalue) if (len(sk_cross) and len(sk_within)) else None

    dyna_df = pd.read_csv(paths.dynatph_dir / "CDR3_pep_contact_freq.csv")
    dyna_meta = pd.read_csv(paths.dynatph_dir / "TCR_pHLA_affinity.csv", skiprows=1)
    dyna_desc = pd.read_csv(paths.dynatph_dir / "descriptor.csv")
    dyna_df["freq_mean"] = dyna_df["Contact_freq_avg_pm_stdev"].astype(str).str.split("±").str[0].astype(float)
    dyna_df["freq_sd"] = dyna_df["Contact_freq_avg_pm_stdev"].astype(str).str.split("±").str[1].astype(float)
    by_pdb = (
        dyna_df.groupby("cdr3_pep_contact_freq")
        .agg(
            md_contact_sum=("freq_mean", "sum"),
            md_persistent_n05=("freq_mean", lambda s: int((s >= 0.5).sum())),
            md_transient_n01_05=("freq_mean", lambda s: int(((s >= 0.1) & (s < 0.5)).sum())),
            md_mean_sd=("freq_sd", "mean"),
        )
        .reset_index()
        .rename(columns={"cdr3_pep_contact_freq": "PDB"})
    )

    dyna_meta["kd_uM"] = dyna_meta["Kd_microM"].apply(_parse_kd)
    kd_by_pdb = dyna_meta.dropna(subset=["kd_uM"]).groupby("PDB", as_index=False)["kd_uM"].median()
    kd_by_pdb["log10_kd"] = np.log10(np.maximum(kd_by_pdb["kd_uM"], 1e-6))

    dyna_desc["md_tcr_contact_mean"] = dyna_desc["Contact_TCR_pHLA"].astype(str).str.split("±").str[0].astype(float)
    dyna_desc["md_tcr_hbond_mean"] = dyna_desc["Hbond_TCR_pHLA"].astype(str).str.split("±").str[0].astype(float)
    dyna_desc["md_sasa_pep"] = dyna_desc["SASA_pep(nm2)"].astype(str).str.split("±").str[0].astype(float)

    merged_d = by_pdb.merge(kd_by_pdb, on="PDB", how="inner").merge(
        dyna_desc[["PDBID", "HLA Class", "md_tcr_contact_mean", "md_tcr_hbond_mean", "md_sasa_pep"]],
        left_on="PDB", right_on="PDBID", how="left",
    )
    rho_md_sum, p_md_sum = spearmanr(merged_d["md_contact_sum"], merged_d["log10_kd"])
    rho_md_n05, p_md_n05 = spearmanr(merged_d["md_persistent_n05"], merged_d["log10_kd"])
    rho_md_tcr, p_md_tcr = spearmanr(merged_d["md_tcr_contact_mean"], merged_d["log10_kd"])
    rho_md_hb, p_md_hb = spearmanr(merged_d["md_tcr_hbond_mean"], merged_d["log10_kd"])
    rho_md_sasa, p_md_sasa = spearmanr(merged_d["md_sasa_pep"], merged_d["log10_kd"])

    dyna_summary = {
        "n_contact_rows": int(len(dyna_df)),
        "n_complexes_descriptor": int(len(dyna_desc)),
        "n_complexes_with_kd": int(len(merged_d)),
        "n_incompatible_all_reps_ge_05": int(((dyna_df["freq_mean"] >= .5) &
            (dyna_df["freq_sd"] - .0005 > np.sqrt(3) * (dyna_df["freq_mean"] + .0005 - .5))).sum()),
        "high_persistence_frac_ge_05": float((dyna_df["freq_mean"] >= 0.5).mean()),
        "transient_frac_01_to_05": float(((dyna_df["freq_mean"] >= 0.1) & (dyna_df["freq_mean"] < 0.5)).mean()),
        "spearman_md_contact_sum_vs_log10kd": float(rho_md_sum),
        "p_md_contact_sum_vs_log10kd": float(p_md_sum),
        "spearman_md_persistent_n05_vs_log10kd": float(rho_md_n05),
        "p_md_persistent_n05_vs_log10kd": float(p_md_n05),
        "spearman_md_tcr_contact_vs_log10kd": float(rho_md_tcr),
        "p_md_tcr_contact_vs_log10kd": float(p_md_tcr),
        "spearman_md_hbond_vs_log10kd": float(rho_md_hb),
        "p_md_hbond_vs_log10kd": float(p_md_hb),
        "spearman_md_sasa_vs_log10kd": float(rho_md_sasa),
        "p_md_sasa_vs_log10kd": float(p_md_sasa),
    }

    dynatph_cryst = compute_dynatph_crystal_comparison(paths, by_pdb, kd_by_pdb, dyna_desc)

    return {
        "atlas_4corner_af3": atlas_eval,
        "skempi_energetic_controls": {
            "matched": matched_skempi_summary(skempi_experiments(sk_valid)),
            "single_obs_n": int(len(sk_single)),
            "single_unique_pdb_mut_n": n_unique_pdb_mut,
            "sur_n": int(len(sur)),
            "sur_median_abs_ddg": float(sur.median()),
            "sur_iqr_abs_ddg": [float(sur.quantile(0.25)), float(sur.quantile(0.75))],
            "cor_n": int(len(cor)),
            "cor_median_abs_ddg": float(cor.median()),
            "cor_iqr_abs_ddg": [float(cor.quantile(0.25)), float(cor.quantile(0.75))],
            "rim_n": int(len(rim)),
            "rim_median_abs_ddg": float(rim.median()),
            "int_n": int(len(int_s)),
            "int_median_abs_ddg": float(int_s.median()),
            "sup_n": int(len(sup)),
            "sup_median_abs_ddg": float(sup.median()),
            "cor_vs_sur_mannwhitney_p": mw_p,
            "cross_2mut_n": int(len(sk_cross)),
            "cross_2mut_tcr_pep_n": n_tcr_pep_cross,
            "cross_2mut_tcr_mhc_n": int(len(sk_cross) - n_tcr_pep_cross),
            "cross_2mut_median_abs_dddg": float(sk_cross.median()),
            "cross_2mut_ge_05_count": int((sk_cross >= 0.5).sum()),
            "within_2mut_n": int(len(sk_within)),
            "within_2mut_median_abs_dddg": float(sk_within.median()),
            "cross_vs_within_mannwhitney_p": mw_2mut_p,
        },
        "dynatph_summary": dyna_summary,
        "dynatph_crystal_comparison": dynatph_cryst,
    }


def run_adjudication(paths: TCR3dPaths) -> dict:
    """Execute full statistical and structural adjudication and write stage3_adjudication_summary.json."""
    paths.ensure_dirs()
    adjudicate_precomp_af3_on(paths)
    p3 = adjudicate_pillar3_templates(paths)
    p2_b1 = adjudicate_arm_b_wang(paths)
    p2_b2 = adjudicate_arm_b2_activation(paths)
    p2_c = adjudicate_arm_c_atlas_skempi_dynatph(paths)
    out = {
        "pillar2_arm_b1_wang_yeast": p2_b1,
        "pillar2_arm_b2_activation": p2_b2,
        "pillar2_arm_c_atlas_skempi_dynatph": p2_c,
        "pillar3_templates_on_off": p3,
    }
    (paths.stage3_dir / "stage3_adjudication_summary.json").write_text(json.dumps(out, indent=2))
    return out
