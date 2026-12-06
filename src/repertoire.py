"""Repertoire main-effect variance decomposition and crossed baseline tetrad evaluation."""

from __future__ import annotations

import json

from src.repertoire_sensitivity import edge_deletion_r2, repertoire_check

import numpy as np
import openpyxl
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import TCR3dPaths
from src.identifiability import tetrad_contrast
from src.tetrad_stats import two_way_disjoint_oof


def _grouped_r2(y: np.ndarray, keys: pd.Series) -> float:
    tss = float(np.sum((y - y.mean()) ** 2))
    if tss <= 0:
        return 0.0
    means = pd.Series(y).groupby(keys.reset_index(drop=True)).transform("mean").to_numpy()
    return float(np.sum((means - means.mean()) ** 2) / tss)


def sparse_additive_decomposition(
    edges: list[tuple[str, str]],
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve min_{a,b} ||s - (a_r + b_p)||_2^2 via sparse LSQR on a bipartite graph."""
    receptors = sorted({r for r, _ in edges})
    ligands = sorted({p for _, p in edges})
    r_idx = {r: i for i, r in enumerate(receptors)}
    p_idx = {p: j for j, p in enumerate(ligands)}
    n_r, n_p = len(receptors), len(ligands)
    m = len(edges)
    rows = np.repeat(np.arange(m), 2)
    cols = np.empty(2 * m, dtype=np.int64)
    cols[0::2] = [r_idx[r] for r, _ in edges]
    cols[1::2] = [n_r + p_idx[p] for _, p in edges]
    data = np.ones(2 * m, dtype=float)
    mat = csr_matrix((data, (rows, cols)), shape=(m, n_r + n_p))
    y = np.asarray(scores, dtype=float)
    sol = lsqr(mat, y, atol=1e-10, btol=1e-10)[0]
    s_add = mat @ sol
    s_cyc = y - s_add
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = float(np.sum((s_add - s_add.mean()) ** 2) / tss) if tss > 0 else 0.0
    return s_add, s_cyc, r2


def eval_woods_decomposition(paths: TCR3dPaths) -> dict:
    """Decompose Woods-Altin CRESTA, SuppTable3, and SuppTable2 into additive + cycle residuals."""
    w_base = paths.woods_data_dir
    out = {}

    for name, fname, is_xlsx in [
        ("cresta", "cresta_triad.conf_af3.csv", False),
        ("suppTable3", "supplementaryTable3.xlsx", True),
    ]:
        df = pd.read_excel(w_base / fname) if is_xlsx else pd.read_csv(w_base / fname)
        df = df.dropna(subset=["mean_p_tcr_interface_pae", "cognate"]).copy()
        df["tcr"] = df["tcr_1_seq"].astype(str) + "|" + df["tcr_2_seq"].astype(str)
        df["pmhc"] = df["mhc_1_name"].astype(str) + "|" + df["mhc_2_name"].astype(str) + ":" + df["peptide"].astype(str)
        df = df.groupby(["tcr", "pmhc"], as_index=False).agg(
            cognate=("cognate", "first"),
            pae=("mean_p_tcr_interface_pae", "min"),
            iptm=("iptm", "mean") if "iptm" in df.columns else ("mean_p_tcr_interface_pae", "min"),
        )
        edges = list(zip(df["tcr"], df["pmhc"]))
        y_cog = df["cognate"].astype(bool).astype(int).to_numpy()
        score_raw = -df["pae"].to_numpy()
        s_add, s_cyc, r2_pae = sparse_additive_decomposition(edges, score_raw)
        entry = {
            "n_edges": int(len(df)),
            "n_cognate": int(y_cog.sum()),
            "r2_add_neg_pae": r2_pae,
            "r2_tcr_only_neg_pae": _grouped_r2(score_raw, df["tcr"]),
            "r2_pmhc_only_neg_pae": _grouped_r2(score_raw, df["pmhc"]),
            "auroc_raw_neg_pae": float(roc_auc_score(y_cog, score_raw)),
            "auroc_add_only_pae": float(roc_auc_score(y_cog, s_add)),
            "auroc_cycle_resid_pae": float(roc_auc_score(y_cog, s_cyc)),
            "auprc_raw_neg_pae": float(average_precision_score(y_cog, score_raw)),
            "auprc_cycle_resid_pae": float(average_precision_score(y_cog, s_cyc)),
        }
        if "iptm" in df.columns and name == "cresta":
            si = df["iptm"].to_numpy()
            _sa_i, sc_i, r2_i = sparse_additive_decomposition(edges, si)
            entry["r2_add_iptm"] = r2_i
            entry["auroc_raw_iptm"] = float(roc_auc_score(y_cog, si))
            entry["auroc_cycle_resid_iptm"] = float(roc_auc_score(y_cog, sc_i))
        out[name] = entry

    wb = openpyxl.load_workbook(w_base / "supplementaryTable2.xlsx", read_only=True)
    ws = wb.active
    it = ws.iter_rows(values_only=True)
    hdr = next(it)
    ci = {h: k for k, h in enumerate(hdr)}
    pair_best: dict[tuple[str, str], tuple[int, float]] = {}
    for row in it:
        pae = row[ci["mean_p_tcr_interface_pae"]]
        if pae is None:
            continue
        tcr = f"{row[ci['tcr_1_seq']]}|{row[ci['tcr_2_seq']]}"
        pmhc = f"{row[ci['mhc_1_name']]}|{row[ci['mhc_2_name']]}:{row[ci['peptide']]}"
        cog = 1 if (row[ci["cognate"]] is True or str(row[ci["cognate"]]).upper() == "TRUE" or row[ci["cognate"]] == 1) else 0
        key = (tcr, pmhc)
        val = float(pae)
        if key not in pair_best or val < pair_best[key][1]:
            pair_best[key] = (cog, val)
    wb.close()
    edges2 = list(pair_best.keys())
    y2 = np.array([pair_best[k][0] for k in edges2])
    s2_raw = -np.array([pair_best[k][1] for k in edges2])
    sa2, sc2, r2_2 = sparse_additive_decomposition(edges2, s2_raw)
    out["suppTable2"] = {
        "n_unique_edges": len(edges2),
        "n_cognate": int(y2.sum()),
        "r2_add_neg_pae": r2_2,
        "r2_tcr_only_neg_pae": _grouped_r2(s2_raw, pd.Series([k[0] for k in edges2])),
        "r2_pmhc_only_neg_pae": _grouped_r2(s2_raw, pd.Series([k[1] for k in edges2])),
        "auroc_raw_neg_pae": float(roc_auc_score(y2, s2_raw)),
        "auroc_add_only_pae": float(roc_auc_score(y2, sa2)),
        "auroc_cycle_resid_pae": float(roc_auc_score(y2, sc2)),
        "auprc_raw_neg_pae": float(average_precision_score(y2, s2_raw)),
        "auprc_cycle_resid_pae": float(average_precision_score(y2, sc2)),
    }
    return out


def eval_immrep23_repertoire(paths: TCR3dPaths) -> dict:
    """Decompose IMMREP23 AF3 scores and evaluate all 1,635 same-HLA 2x2 crossed tetrads."""
    df = pd.read_csv(paths.stage0_dir / "immrep23_pair_summary.csv")
    edges = list(zip(df["tcr_id_seq"], df["pmhc_id"]))
    y = df["Label"].to_numpy()

    metrics = {
        "norm_ipae": df["ipae_mean"].to_numpy(),
        "norm_ipde": df["ipde_mean"].to_numpy(),
        "iptm_tcrpmhc": df["iptm_mean"].to_numpy(),
        "iptm_max": df["iptm_max"].to_numpy(),
        "pdockq2": df["pdockq2_mean"].to_numpy(),
        "pdockq_AB": df["pdockq_AB_mean"].to_numpy(),
        "proba_HQ": df["proba_HQ_mean"].to_numpy(),
        "plddt_cdr3a": df["plddt_cdr3a"].to_numpy(),
        "plddt_cdr3b": df["plddt_cdr3b"].to_numpy(),
    }
    decomp = {}
    v_sig = df["TCRA"].str[:75] + "|" + df["TCRB"].str[:75] + "|" + df["MHC_allele"]
    for mname, vec in metrics.items():
        sa, sc, r2 = sparse_additive_decomposition(edges, vec)
        decomp[mname] = {
            "r2_additive": r2,
            "r2_tcr_only": _grouped_r2(vec, df["tcr_id_seq"]),
            "r2_pmhc_only": _grouped_r2(vec, df["pmhc_id"]),
            "r2_vhla_scaffold": _grouped_r2(vec, v_sig),
            "auroc_raw": float(roc_auc_score(y, vec)),
            "auroc_add_only": float(roc_auc_score(y, sa)),
            "auroc_cycle_resid": float(roc_auc_score(y, sc)),
            "auprc_raw": float(average_precision_score(y, vec)),
            "auprc_cycle_resid": float(average_precision_score(y, sc)),
        }

    univariate_cols = [
        "norm_ipae", "norm_ipde", "iptm_tcrpmhc", "iptm_max",
        "pdockq2", "pdockq_AB", "proba_HQ", "plddt_cdr3a", "plddt_cdr3b",
    ]
    feat_cols = [
        "ipae_mean", "ipae_min", "ipde_mean", "iptm_mean", "iptm_max",
        "pdockq2_mean", "pdockq_AB_mean", "proba_HQ_mean", "plddt_cdr3a", "plddt_cdr3b",
    ]
    df["norm_ipae"] = df["ipae_mean"]
    df["norm_ipde"] = df["ipde_mean"]
    df["iptm_tcrpmhc"] = df["iptm_mean"]
    df["pdockq2"] = df["pdockq2_mean"]
    df["pdockq_AB"] = df["pdockq_AB_mean"]
    df["proba_HQ"] = df["proba_HQ_mean"]
    lookup = df.set_index(["tcr_id_seq", "pmhc_id"]).to_dict("index")

    tet_rows = []
    for mhc, gm in df.groupby("MHC_allele"):
        piv = gm.pivot_table(index="tcr_id_seq", columns="pmhc_id", values="Label", aggfunc="first")
        pmhcs = sorted(piv.columns)
        for i in range(len(pmhcs)):
            for j in range(i + 1, len(pmhcs)):
                p1, p2 = pmhcs[i], pmhcs[j]
                sub = piv[[p1, p2]].dropna()
                t10 = sorted(sub.index[(sub[p1] == 1) & (sub[p2] == 0)])
                t01 = sorted(sub.index[(sub[p1] == 0) & (sub[p2] == 1)])
                for r_a in t10:
                    for r_b in t01:
                        if r_a < r_b:
                            r1, r2, z = r_a, r_b, 1
                        else:
                            r1, r2, z = r_b, r_a, 0
                        d11 = lookup[(r1, p1)]
                        d22 = lookup[(r2, p2)]
                        d12 = lookup[(r1, p2)]
                        d21 = lookup[(r2, p1)]
                        row_dict = {"mhc": mhc, "r1": r1, "r2": r2, "p1": p1, "p2": p2, "Z": z}
                        for c in feat_cols + univariate_cols:
                            row_dict[f"c_{c}"] = tetrad_contrast(d11[c], d22[c], d12[c], d21[c])
                        tet_rows.append(row_dict)

    tdf = pd.DataFrame(tet_rows)
    tdf.to_csv(paths.stage1_dir / "immrep23_same_hla_tetrads.csv", index=False)

    vc = v_sig.value_counts()
    n_vhla_groups = int(len(vc))
    n_vhla_singletons = int((vc == 1).sum())

    uni_res = {}
    z_arr = tdf["Z"].to_numpy()
    for c in univariate_cols:
        vals = tdf[f"c_{c}"].to_numpy()
        signed = (2 * z_arr - 1) * vals
        uni_res[c] = {
            "n_tetrads": int(len(tdf)),
            "signed_contrast_mean": float(np.mean(signed)),
            "signed_contrast_median": float(np.median(signed)),
            "accuracy": float(np.mean(signed > 0)),
            "auroc": float(roc_auc_score(z_arr, vals)) if len(np.unique(z_arr)) == 2 else None,
            "auroc_pooled_sym": float(
                roc_auc_score(np.concatenate([z_arr, 1 - z_arr]), np.concatenate([vals, -vals]))
            ),
        }

    distinct_corners = len(
        {(r["r1"], r["p1"]) for _, r in tdf.iterrows()}
        | {(r["r2"], r["p2"]) for _, r in tdf.iterrows()}
        | {(r["r1"], r["p2"]) for _, r in tdf.iterrows()}
        | {(r["r2"], r["p1"]) for _, r in tdf.iterrows()}
    )

    X_all = tdf[[f"c_{c}" for c in feat_cols]].to_numpy()
    rp_list = list(zip(tdf["r1"], tdf["r2"]))
    pp_list = list(zip(tdf["p1"], tdf["p2"]))
    all_r = sorted(set(tdf["r1"]) | set(tdf["r2"]))
    all_p = sorted(set(tdf["p1"]) | set(tdf["p2"]))
    r_cmap = {r: (k % 6) for k, r in enumerate(all_r)}
    p_cmap = {p: k for k, p in enumerate(all_p)}
    X_zero = np.zeros((len(tdf), 1))
    oof_eval = two_way_disjoint_oof(
        X_zero, X_all, z_arr, rp_list, pp_list, r_cmap, p_cmap, n_perm=1000, n_boot=500, seed=2026
    )

    return {
        "n_vhla_groups": n_vhla_groups,
        "n_vhla_singletons": n_vhla_singletons,
        "n_distinct_tetrad_corners": int(distinct_corners),
        "score_decompositions": decomp,
        "leave_one_edge_out": edge_deletion_r2(edges, metrics),
        "same_hla_tetrad_univariate": uni_res,
        "same_hla_tetrad_oof_af3_confidence_vs_chance": {
            **repertoire_check(tdf, oof_eval.full_predictions),
            "n_tetrads": oof_eval.n_tetrads,
            "bits_above_chance": oof_eval.delta_geom_bits,
            "ci95_low": oof_eval.ci95_low,
            "ci95_high": oof_eval.ci95_high,
            "perm_p_value": oof_eval.perm_p_value,
            "accuracy_oof": oof_eval.acc_full,
            "auroc_oof": float(roc_auc_score(z_arr, oof_eval.full_predictions)),
        },
    }


def run_repertoire_decomposition(paths: TCR3dPaths) -> dict:
    """Execute bipartite score decomposition and write stage1_repertoire_summary.json."""
    paths.ensure_dirs()
    print("[Repertoire 1/2] Decomposing Woods-Altin (CRESTA, SuppTable3, SuppTable2)...")
    woods = eval_woods_decomposition(paths)
    print("[Repertoire 2/2] Decomposing & evaluating IMMREP23 1,635 same-HLA tetrads...")
    imm = eval_immrep23_repertoire(paths)
    res = {"woods2026": woods, "immrep23": imm}
    (paths.stage1_dir / "stage1_repertoire_summary.json").write_text(json.dumps(res, indent=2))
    return res
