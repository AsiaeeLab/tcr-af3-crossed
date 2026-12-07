"""Repertoire score projections, crossed tetrads and vertex-resampled uncertainty."""

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
import json

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse, linalg
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, LinearOperator
from scipy.special import logit, ndtri
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import get_paths

PAE = "mean_p_tcr_interface_pae"
CRESTA = [
    PAE,
    "mean_pmhc_tcr_interface_pae",
    "mean_p_tcr_interface_contact_prob",
    "mean_tcr_pmhc_interface_contact_prob",
    "iptm",
    "ptm",
    "ranking_score",
]
WOODS_KEYS = [
    "tcr_1_seq",
    "tcr_2_seq",
    "mhc_1_name",
    "mhc_2_name",
    "peptide",
    "cognate",
    "mhc_class",
    PAE,
]
IMM = dict(
    zip(
        (
            "pDockQ2",
            "pDockQ-AB",
            "P(HQ)",
            "ipTM",
            "ipTM-max",
            "norm_ipDE",
            "norm_ipAE",
            "CDR3a_pLDDT",
            "CDR3b_pLDDT",
        ),
        (
            "pdockq2_mean",
            "pdockq_AB_mean",
            "proba_HQ_mean",
            "iptm_mean",
            "iptm_max",
            "ipde_mean",
            "ipae_mean",
            "plddt_cdr3a",
            "plddt_cdr3b",
        ),
    )
)


def codes(series):
    return pd.factorize(series)[0]


def sparse_projection(left, right, scores):
    """Partial out receptors, ground one ligand per component, invert ligand Schur block.

    h(r,p) = 1/degree(r) + (e_p - q_r)' S^- (e_p - q_r), with q_r the
    receptor's empirical distribution over ligands. No dense edge-by-vertex array.
    """
    r, p = codes(left), codes(right)
    nr, np_ = r.max() + 1, p.max() + 1
    cross = sparse.csr_matrix((np.ones(len(p)), (r, p)), shape=(nr, np_))
    graph = sparse.bmat([[None, cross], [cross.T, None]], format="csr")
    c, component = connected_components(graph, directed=False)
    anchors = np.unique(component[nr:], return_index=True)[1]
    free = np.ones(np_, dtype=bool)
    free[anchors] = False
    dr, dp = np.bincount(r), np.bincount(p)
    q = sparse.diags(1 / dr) @ cross
    schur = sparse.diags(dp) - cross.T @ q
    inv = np.zeros((np_, np_))
    if free.any():
        chol = linalg.cho_factor(schur[free][:, free].toarray())
        inv[np.ix_(free, free)] = linalg.cho_solve(chol, np.eye(free.sum()))
    # Bound the largest dense temporary by processing receptors in blocks.
    h = 1 / dr[r] + inv.diagonal()[p]
    order = np.argsort(r, kind="stable")
    ends = np.r_[0, np.cumsum(dr)]
    for start in range(0, nr, 128):
        stop = min(start + 128, nr)
        qb = q[start:stop]
        qinv = qb @ inv
        quadratic = np.asarray(qb.multiply(qinv).sum(axis=1)).ravel()
        ix = order[ends[start] : ends[stop]]
        h[ix] += quadratic[r[ix] - start] - 2 * qinv[r[ix] - start, p[ix]]
    s = np.asarray(scores, dtype=float)
    mu = np.bincount(r, weights=s) / dr
    ligand = inv @ np.bincount(p, weights=s - mu[r])
    residual = s - (mu - q @ ligand)[r] - ligand[p]
    # A bridge has exactly zero cycle residual. Floating cancellation on these
    # tied observations can otherwise change AP despite an identical fit.
    residual[h >= 1 - 1e-8] = 0.0
    return residual, h, nr + np_ - c


def scale_score(score, mode):
    s = np.asarray(score, dtype=float)
    if mode == "raw":
        return s
    if np.any((s < 0) | (s > 1)):
        raise ValueError("Probability outside [0,1]")
    # Replace only exact endpoints, preserving every observed interior rank.
    if np.any((s == 0) | (s == 1)):
        interior = s[(s > 0) & (s < 1)]
        eps = (
            min(1e-6, interior.min() / 2, (1 - interior.max()) / 2)
            if interior.size
            else 1e-6
        )
        s = np.clip(s, eps, 1 - eps)
    return {"logit": logit, "probit": ndtri}[mode](s)


def group_residual(s, group):
    counts = np.bincount(group)
    return s - (np.bincount(group, weights=s) / counts)[group], counts


def r2(s, e):
    total = np.sum((s - s.mean()) ** 2) if len(s) else 0
    return 1 - e @ e / total if total else np.nan


def decomposition(df, score, return_bridge_mask=False):
    s = np.asarray(score)
    e, h, k = sparse_projection(df.r, df.p, s)
    use = h < 1 - 1e-8
    re, nr = group_residual(s, codes(df.r))
    pe, np_ = group_residual(s, codes(df.p))
    g = codes(df.prefix)
    ge, ng = group_residual(s, g)
    valid = ng[g] > 1
    m = len(s)
    add, prefix = r2(s, e), r2(s, ge)
    summary = dict(
        edges=m,
        cognates=int(df.y.sum()),
        receptors=len(nr),
        pmhcs=len(np_),
        components=len(nr) + len(np_) - k,
        additive_rank=k,
        cycle_rank=m - k,
        nonbridge=int(use.sum()),
        prefix_groups=len(ng),
        prefix_singletons=int(sum(ng == 1)),
        prefix_oof_n=int(valid.sum()),
        add_fit=add,
        add_adj=1 - (1 - add) * (m - 1) / (m - k),
        add_loo=r2(s[use], e[use] / (1 - h[use])),
        tcr_fit=r2(s, re),
        pmhc_fit=r2(s, pe),
        prefix_fit=prefix,
        prefix_adj=1 - (1 - prefix) * (m - 1) / (m - len(ng)),
        prefix_oof=r2(s[valid], ge[valid] * ng[g[valid]] / (ng[g[valid]] - 1)),
    )
    return (summary, e, ~use) if return_bridge_mask else (summary, e)


def weighted_projection(r, p, s, w):
    """Weighted Frisch-Waugh projection via matrix-free, diagonally scaled Schur CG."""
    dr, dp = np.bincount(r, weights=w), np.bincount(p, weights=w)
    q = sparse.csr_matrix((w, (r, p)), shape=(len(dr), len(dp)))
    inv_root = 1 / np.sqrt(dp)
    mu = np.bincount(r, weights=w * s) / dr
    rhs = inv_root * np.bincount(p, weights=w * (s - mu[r]))

    def multiply(x):
        return x - inv_root * (q.T @ ((q @ (x * inv_root)) / dr))

    b, flag = cg(
        LinearOperator((len(dp), len(dp)), matvec=multiply), rhs, rtol=1e-10, atol=1e-12
    )
    if flag:
        raise ArithmeticError(f"Weighted projection did not converge ({flag})")
    b *= inv_root
    return s - (mu - (q @ b) / dr)[r] - b[p]


def discrimination(y, s, e, w=None):
    return {
        tag + "_" + metric: fn(y, v, sample_weight=w)
        for tag, v in (("raw", s), ("residual", e))
        for metric, fn in (("auroc", roc_auc_score), ("ap", average_precision_score))
    }


def evaluate(df, s, n_boot=0):
    row, e, bridges = decomposition(df, s, return_bridge_mask=True)
    y, r, p, h = df.y.to_numpy(dtype=int), codes(df.r), codes(df.p), codes(df.hla)
    row.update(discrimination(y, s, e))
    for name, g in (("equal_hla", h), ("equal_pmhc", p)):
        row.update(
            {
                name + "_" + k: v
                for k, v in discrimination(y, s, e, 1 / np.bincount(g)[g]).items()
            }
        )
    rng = np.random.default_rng(2026)
    replicates = []
    for _ in range(n_boot):
        # One multiplier per vertex across its incident edges, with fixed HLA/class mass.
        w = rng.exponential(size=r.max() + 1)[r] * rng.exponential(size=p.max() + 1)[p]
        w *= (np.bincount(h) / np.bincount(h, weights=w))[h]
        eb = weighted_projection(r, p, s, w)
        eb[bridges] = 0.0
        replicates.append(discrimination(y, s, eb, w))
    if replicates:
        boot = pd.DataFrame(replicates)
        for k in boot:
            row[k + "_lo"], row[k + "_hi"] = boot[k].quantile([0.025, 0.975])
    row["bootstrap_replicates"] = n_boot
    return row


def woods_frame(raw):
    df = raw.copy()
    df["r"] = df.tcr_1_seq + "|" + df.tcr_2_seq
    df["hla"] = df.mhc_1_name.fillna("") + "|" + df.mhc_2_name.fillna("")
    df["p"] = df.hla + ":" + df.peptide
    df["prefix"] = df.tcr_1_seq.str[:75] + "|" + df.tcr_2_seq.str[:75] + "|" + df.hla
    df["y"] = df.cognate.map({True: 1, False: 0, "TRUE": 1, "FALSE": 0})
    return df


def collapse(df):
    df = df.dropna(subset=["y", PAE])
    if df.groupby(["r", "p"]).y.nunique().max() > 1:
        raise ValueError("Conflicting duplicate edge labels")
    return (
        df.sort_values(PAE, kind="stable")
        .drop_duplicates(["r", "p"])
        .reset_index(drop=True)
    )


def table3_audit(a, b):
    key = ["r", "p"]
    aa, bb = [set(zip(x.r, x.p)) for x in (a, b)]
    i, j = [x.set_index("job_name").sort_index() for x in (a, b)]
    delta = (i[PAE] - j[PAE]).dropna().abs()
    cl1 = i[i.mhc_class == "I"]
    return dict(
        legacy_rows=len(i),
        updated_rows=len(j),
        classI_unchanged_rows=int(
            (cl1.fillna("").eq(j.loc[cl1.index].fillna(""))).all(axis=1).sum()
        ),
        shared_jobs=len(delta),
        changed_pae_shared_jobs=int((delta > 0).sum()),
        max_abs_pae_change_angstrom=delta.max(),
        shared_edges=len(aa & bb),
        legacy_only_edges=len(aa - bb),
        updated_only_edges=len(bb - aa),
        classII_edges_replaced=len(
            set(map(tuple, a.loc[a.mhc_class == "II", key].values))
            - set(map(tuple, b.loc[b.mhc_class == "II", key].values))
        ),
    )


def tetrad_indices(df, cognate=False):
    """Index four-corner contrasts in cognate-diagonal order, once per rectangle."""
    by_pair = defaultdict(list)
    r, p = codes(df.r), codes(df.p)
    groups = defaultdict(list)
    for i, (a, b, y, h) in enumerate(zip(r, p, df.y, df.hla)):
        groups[a, None if cognate else h].append((b, i, y))
    for entries in groups.values():
        yes = [(b, i) for b, i, y in entries if y]
        if cognate:
            for (p1, i), (p2, j) in combinations(sorted(yes), 2):
                by_pair[p1, p2].append((i, j))
        else:
            for p1, i in yes:
                for p2, j, y in entries:
                    if not y:
                        by_pair[p1, p2].append((i, j))
    rows = []
    for (p1, p2), forward in by_pair.items():
        if p1 >= p2:
            continue
        pairs = (
            combinations(forward, 2)
            if cognate
            else product(forward, by_pair.get((p2, p1), ()))
        )
        for (i, j), (k, last) in pairs:
            rows.append((i, last, j, k) if cognate else (i, k, j, last))
    return np.asarray(rows, dtype=int).reshape(-1, 4)


def weighted_median_ordered(x, w):
    return x[np.searchsorted(np.cumsum(w), w.sum() / 2)]


def tetrad_summary(df, s, ix, n_boot):
    i, j, k, last = ix.T
    d = (s[i] - s[k]) + (s[j] - s[last])
    # Decimal input scores can give roundoff at exact ties.
    d = np.round(d, 12)
    order = np.argsort(d)
    d = d[order]
    r, p = codes(df.r), codes(df.p)
    ri, rj, pi, pj = r[i][order], r[j][order], p[i][order], p[j][order]
    receptor = df.r.to_numpy()
    ligand = df.p.to_numpy()
    diag = ((receptor[i] < receptor[j]) == (ligand[i] < ligand[j]))[order]
    canonical_score = np.where(diag, d, -d)
    canonical_order = np.argsort(canonical_score)
    sorted_z = diag[canonical_order]
    starts = np.r_[0, np.flatnonzero(np.diff(canonical_score[canonical_order])) + 1]
    correct = (d > 0) + 0.5 * (d == 0)
    left_rank, right_rank = (np.searchsorted(d, -d, side) for side in ("left", "right"))

    def metrics(w):
        # Symmetrized AUROC = Pr(D1 > -D2), with half credit for ties.
        cw = np.r_[0, np.cumsum(w)]
        rank = (cw[left_rank] + cw[right_rank]) / 2
        sorted_w = w[canonical_order]
        pos = np.add.reduceat(sorted_w * sorted_z, starts)
        neg = np.add.reduceat(sorted_w * ~sorted_z, starts)
        auc = (
            pos @ (np.cumsum(neg) - neg / 2) / (pos.sum() * neg.sum())
            if pos.sum() * neg.sum() > 0
            else np.nan
        )
        return [
            np.average(correct, weights=w),
            1 - np.average(rank, weights=w) / w.sum(),
            weighted_median_ordered(d, w),
            auc,
        ]

    rng = np.random.default_rng(2026)
    boots = []
    for _ in range(n_boot):
        wr, wp = rng.exponential(size=r.max() + 1), rng.exponential(size=p.max() + 1)
        boots.append(metrics(wr[ri] * wr[rj] * wp[pi] * wp[pj]))
    keys = ["sign_accuracy", "sym_auroc", "median_signed_contrast", "canonical_auroc"]
    row = dict(zip(keys, metrics(np.ones(len(d)))))
    row["median_signed_contrast"] = np.median(d)
    if boots:
        for name, interval in zip(keys, np.quantile(boots, [0.025, 0.975], axis=0).T):
            row[name + "_lo"], row[name + "_hi"] = interval
    return dict(
        n_tetrads=len(d),
        ties=int(sum(d == 0)),
        strictly_positive=int(sum(d > 0)),
        median_abs_contrast=np.median(abs(d)),
        bootstrap_replicates=n_boot,
        **row,
    ), abs(d)


def count_simple_cycles(block):
    """Count undirected cycles exactly using twin-neighborhood multiplicities.

    Anchor each cycle at its first vertex in a fixed order on one bipartition.
    Once that anchor is consumed it cannot recur on an open path. Multiplying
    by the number of available twins counts labeled simple paths in the block.
    """
    twins = defaultdict(list)
    for node in block:
        twins[frozenset(block[node])].append(node)
    groups = list(twins.values())
    which = {node: i for i, group in enumerate(groups) for node in group}
    adj = [tuple(sorted({which[v] for v in block[group[0]]})) for group in groups]
    remaining = [len(group) for group in groups]
    side = min(
        ("r", "p"), key=lambda tag: sum(len(g) for g in groups if g[0][0] == tag)
    )
    total = 0
    for anchor, group in enumerate(groups):
        if group[0][0] != side:
            continue
        for _ in group:
            remaining[anchor] -= 1

            @lru_cache(None)
            def paths(last, counts):
                used = sum(remaining) - sum(counts)
                result = int(used >= 3 and anchor in adj[last])
                for nxt in adj[last]:
                    if counts[nxt]:
                        reduced = counts[:nxt] + (counts[nxt] - 1,) + counts[nxt + 1 :]
                        result += counts[nxt] * paths(nxt, reduced)
                return result

            total += paths(anchor, tuple(remaining))
            paths.cache_clear()
    return total // 2


def cycle_summary(df, s, discordant):
    g = nx.Graph()
    for r, p in zip(df.r[df.y == 1], df.p[df.y == 1]):
        g.add_edge(("r", r), ("p", p))
    blocks = [edges for edges in nx.biconnected_component_edges(g) if len(edges) > 1]
    details = []
    for edges in blocks:
        block = g.edge_subgraph(edges)
        details.append(
            dict(
                vertices=len(block),
                edges=len(edges),
                cycle_rank=len(edges) - len(block) + 1,
                simple_cycles=count_simple_cycles(block),
            )
        )
    ix = tetrad_indices(df, True)
    h = df.hla.to_numpy()
    same = ix[h[ix[:, 0]] == h[ix[:, 1]]]
    d = np.abs(s[same[:, 0]] + s[same[:, 1]] - s[same[:, 2]] - s[same[:, 3]])
    return dict(
        cycle_rank=g.number_of_edges() - len(g) + nx.number_connected_components(g),
        cyclic_blocks=len(blocks),
        edges_in_cyclic_blocks=sum(map(len, blocks)),
        c4=len(ix),
        simple_cycles_length_ge6=sum(d["simple_cycles"] for d in details) - len(ix),
        blocks=details,
        same_hla_c4=len(d),
        same_hla_cognate_median_abs=np.median(d),
        same_hla_cognate_iqr_abs=np.quantile(d, [0.25, 0.75]).tolist(),
        same_hla_discordant_n=len(discordant),
        discordant_median_abs=np.median(discordant),
        discordant_iqr_abs=np.quantile(discordant, [0.25, 0.75]).tolist(),
    ), d


def main(n_boot=399):
    paths = get_paths()
    w, out = paths.woods_data_dir, paths.v2_dir
    a, b = [
        woods_frame(pd.read_excel(f))
        for f in (
            w / "supplementaryTable3.xlsx",
            paths.woods_figures_dir / "supplementaryTable3_updated.xlsx",
        )
    ]
    audit = table3_audit(a, b)
    a, b = collapse(a), collapse(b)
    class_i = b[b.mhc_class == "I"]
    class_i[["job_name", "r", "p", "hla", "y", PAE]].to_csv(
        out / "tier1_mhc_matched_classI_only.csv", index=False
    )
    cresta = collapse(woods_frame(pd.read_csv(w / "cresta_triad.conf_af3.csv")))
    c2 = b[b.mhc_class == "II"]
    audit["classII_edges_shared_with_cresta"] = len(
        set(zip(c2.r, c2.p)) & set(zip(cresta.r, cresta.p))
    )
    for name, x in (("legacy", a), ("updated", b)):
        audit[name + "_tetrads"] = len(tetrad_indices(x))
    (out / "tier1_woods_table3_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    iedb = collapse(
        woods_frame(pd.read_excel(w / "supplementaryTable2.xlsx", usecols=WOODS_KEYS))
    )
    imm = pd.read_csv(paths.curated_file("immrep23_pair_summary.csv")).rename(
        columns={"tcr_id_seq": "r", "pmhc_id": "p", "Label": "y", "MHC_allele": "hla"}
    )
    imm["prefix"] = imm.TCRA.str[:75] + "|" + imm.TCRB.str[:75] + "|" + imm.hla
    cohorts = [
        ("CRESTA", cresta, {"-PAE": PAE, "ipTM": "iptm"}),
        ("mhc_matched_updated", b, {"-PAE": PAE}),
        ("mhc_matched_classI_only", b[b.mhc_class == "I"], {"-PAE": PAE}),
        ("mhc_matched_v1_legacy", a, {"-PAE": PAE}),
        ("IMMREP23", imm, IMM),
        ("IEDB_I", iedb[iedb.mhc_class == "I"], {"-PAE": PAE}),
        ("IEDB_II", iedb[iedb.mhc_class == "II"], {"-PAE": PAE}),
        ("IEDB_pooled", iedb, {"-PAE": PAE}),
    ]
    s2, mult, scales, tet = [], [], [], []
    cycles, cognate_values, discordant_values = {}, [], []
    for name, df, metrics in cohorts:
        print(name, len(df), flush=True)
        ix = (
            None
            if name in ("mhc_matched_updated", "mhc_matched_v1_legacy", "IEDB_pooled")
            else tetrad_indices(df)
        )
        for label, col in metrics.items():
            s = df[col].to_numpy() * (-1 if col == PAE else 1)
            s2.append(dict(cohort=name, score=label, **evaluate(df, s, n_boot)))
            if ix is not None:
                row, d = tetrad_summary(df, s, ix, n_boot)
                tet.append(dict(cohort=name, score=label, **row))
                if name.startswith("IEDB"):
                    cycles[name], vals = cycle_summary(df, s, d)
                    cognate_values.extend(vals)
                    discordant_values.extend(d)
        if name in ("IMMREP23", "CRESTA"):
            columns = (
                ["iptm", "mean_p_tcr_interface_contact_prob"]
                if name == "CRESTA"
                else [IMM["ipTM"], IMM["pDockQ2"]]
            )
            for col in columns:
                valid = df[df[col].between(0, 1)]
                for mode in ("raw", "logit", "probit"):
                    scales.append(
                        dict(
                            cohort=name,
                            score=col,
                            scale=mode,
                            invalid_probabilities_excluded=len(df) - len(valid),
                            endpoints_adjusted=int(valid[col].isin([0, 1]).sum())
                            if mode != "raw"
                            else 0,
                            **evaluate(valid, scale_score(valid[col], mode)),
                        )
                    )
    for col in CRESTA:
        valid = cresta[cresta[col].between(0, 1)] if "contact_prob" in col else cresta
        mult.append(
            dict(
                score=col,
                sign=-1 if "pae" in col else 1,
                invalid_excluded=len(cresta) - len(valid),
                **evaluate(valid, valid[col].to_numpy() * (-1 if "pae" in col else 1)),
            )
        )
    cycles["pooled"] = {
        k: sum(x[k] for x in cycles.values())
        for k in (
            "cycle_rank",
            "cyclic_blocks",
            "edges_in_cyclic_blocks",
            "c4",
            "same_hla_c4",
            "same_hla_discordant_n",
            "simple_cycles_length_ge6",
        )
    }
    cycles["pooled"].update(
        same_hla_cognate_median_abs=np.median(cognate_values),
        same_hla_cognate_iqr_abs=np.quantile(cognate_values, [0.25, 0.75]).tolist(),
        discordant_median_abs=np.median(discordant_values),
        discordant_iqr_abs=np.quantile(discordant_values, [0.25, 0.75]).tolist(),
    )
    (out / "tier1_iedb_cognate_cycles.json").write_text(
        json.dumps(cycles, indent=2) + "\n"
    )
    for file, rows in [
        ("table_s2_complete", s2),
        ("cresta_multifeature", mult),
        ("scale_sensitivity", scales),
        ("repertoire_tetrads", tet),
    ]:
        pd.DataFrame(rows).to_csv(out / f"tier1_{file}.csv", index=False)
    cross_reactivity_summary(paths)


def cross_reactivity_summary(paths):
    w = paths.woods_data_dir
    control = []
    for name, df in [
        ("cross_reactivity", pd.read_csv(w / "cross_reactivity_triad.conf_af3.csv")),
        (
            "controls",
            pd.read_parquet(
                w / "cross_reactivity_controls_triad.conf_af3.parquet",
                columns=WOODS_KEYS + [c for c in CRESTA if c != PAE],
            ),
        ),
    ]:
        df = woods_frame(df)
        graph = nx.Graph()
        graph.add_edges_from((("r", r), ("p", p)) for r, p in zip(df.r, df.p))
        cycle_rank = (
            graph.number_of_edges() - len(graph) + nx.number_connected_components(graph)
        )
        for col in CRESTA:
            s = df[col].to_numpy()
            e = weighted_projection(codes(df.r), codes(df.p), s, np.ones(len(s)))
            control.append(
                dict(
                    cohort=name,
                    score=col,
                    rows=len(df),
                    receptors=df.r.nunique(),
                    pmhcs=df.p.nunique(),
                    labeled=df.y.count(),
                    cognates=int(df.y.sum()) if df.y.count() else np.nan,
                    class_I_rows=int((df.mhc_class == "I").sum()),
                    class_II_rows=int((df.mhc_class == "II").sum()),
                    cycle_rank=cycle_rank,
                    invalid_probability_values=int((~df[col].between(0, 1)).sum())
                    if "contact_prob" in col
                    else 0,
                    mean=np.mean(s),
                    median=np.median(s),
                    tcr_fit=r2(s, group_residual(s, codes(df.r))[0]),
                    pmhc_fit=r2(s, group_residual(s, codes(df.p))[0]),
                    interaction_fraction=1 - r2(s, e) if cycle_rank else np.nan,
                )
            )
    pd.DataFrame(control).to_csv(
        paths.v2_dir / "tier1_woods_cross_reactivity_controls.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=399)
    main(parser.parse_args().bootstrap)
