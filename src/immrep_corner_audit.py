"""Allele specificity and conditional randomization on the fixed IMMREP23 tetrad graph."""

from itertools import product
import json

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .config import get_paths
from .tetrad_stats import _get_fold_indices, fit_outer_training, predict_odd_cond_logit
from .tier2_v2_engine import vertex_weights

FEATURES = [
    "ipae_mean",
    "ipae_min",
    "ipde_mean",
    "iptm_mean",
    "iptm_max",
    "pdockq2_mean",
    "pdockq_AB_mean",
    "proba_HQ_mean",
    "plddt_cdr3a",
    "plddt_cdr3b",
]


def corner_graph(t, pairs):
    """One global index per corner. Shared corners force equal orientation flips."""
    keys = sorted(
        {(r, p) for v in t.itertuples() for r in (v.r1, v.r2) for p in (v.p1, v.p2)}
    )
    lookup = {key: i for i, key in enumerate(keys)}
    ids = np.array(
        [
            [
                lookup[r, p]
                for r, p in ((v.r1, v.p1), (v.r2, v.p2), (v.r1, v.p2), (v.r2, v.p1))
            ]
            for v in t.itertuples()
        ]
    )
    corners = (
        pairs.set_index(["tcr_id_seq", "pmhc_id"], verify_integrity=True)
        .loc[keys]
        .reset_index()
    )
    z = t.Z.to_numpy()
    np.testing.assert_array_equal(
        corners.Label.to_numpy()[ids], np.stack([z, z, 1 - z, 1 - z], axis=1)
    )
    graph = nx.Graph()
    graph.add_edges_from((a, b) for a, *rest in ids for b in rest)
    component = np.empty(len(keys), int)
    for i, nodes in enumerate(sorted(nx.connected_components(graph), key=min)):
        component[list(nodes)] = i
    return corners, ids, component


def allele_table(pairs, t, corners, ids):
    rows = []
    metrics = {
        "pDockQ2": "pdockq2_mean",
        "ipTM": "iptm_mean",
        "ipSAE": "reconstructed_ipsae_mean"
        if "reconstructed_ipsae_mean" in corners
        else "ipsae_mean",
        "norm_ipAE": "ipae_mean",
        "-PAE": "negative_mean_pae" if "negative_mean_pae" in corners else None,
    }
    for allele in sorted(set(pairs.MHC_allele)):
        take = (t.mhc == allele).to_numpy()
        sub, ix = t[take], ids[take]
        n = len(ix)
        if n:
            w, _ = vertex_weights(sub, {p: p for p in set(sub.p1) | set(sub.p2)})
        for name, col in metrics.items():
            row = dict(
                hla="HLA-" + allele,
                metric=name,
                source_column=col,
                n_tetrads=n,
                n_unique_corners=len(np.unique(ix)),
                tie_rule="strictly positive",
                n_correct=None,
                n_ties=None,
                sign_accuracy=None,
                cp_lo=None,
                cp_hi=None,
                two_way_lo=None,
                two_way_hi=None,
                bootstrap_draws=0,
            )
            if not col:
                row["status"] = "raw_angstrom_PAE_unavailable"
            elif not n:
                row["status"] = "no_discordant_tetrads"
            elif not np.isfinite(corners[col].to_numpy()[ix]).all():
                row["status"] = "missing_corner_scores"
            else:
                a, b, c, d = corners[col].to_numpy()[ix].T
                signed = (a + b - c - d) * (2 * sub.Z.to_numpy() - 1)
                hit = signed > 0
                k = int(sum(hit))
                ci = binomtest(k, n).proportion_ci(method="exact")
                lo, hi = np.quantile(w @ hit / w.sum(axis=1), [0.025, 0.975])
                row.update(
                    status="observed",
                    n_correct=k,
                    n_ties=int(sum(signed == 0)),
                    sign_accuracy=k / n,
                    cp_lo=ci.low,
                    cp_hi=ci.high,
                    two_way_lo=lo,
                    two_way_hi=hi,
                    bootstrap_draws=len(w),
                )
            rows.append(row)
    return pd.DataFrame(rows)


def v1_folds(t):
    rp = list(zip(t.r1, t.r2))
    pp = list(zip(t.p1, t.p2))
    rc = {r: i % 6 for i, r in enumerate(sorted(set(t.r1) | set(t.r2)))}
    pc = {p: i for i, p in enumerate(sorted(set(t.p1) | set(t.p2)))}
    keys = [
        (tuple(sorted(rc[r] for r in rs)), tuple(sorted(pc[p] for p in ps)))
        for rs, ps in zip(rp, pp)
    ]
    folds = [
        _get_fold_indices(r, p, keys, rp, pp, rc, pc, "both")
        for r, p in sorted(set(keys))
    ]
    return rp, folds


def fit_pattern(args):
    flags, labels, component, ids, x, folds, rp = args
    null_labels = labels ^ np.asarray(flags, int)[component]
    z = null_labels[ids[:, 0]]
    np.testing.assert_array_equal(
        null_labels[ids], np.column_stack([z, z, 1 - z, 1 - z])
    )
    pred = np.full(len(z), np.nan)
    for tr, te in folds:
        model, scale = fit_outer_training(x, z, tr, rp, "both")
        pred[te] = predict_odd_cond_logit(model, scale, x[te])
    bits = 1 + np.log2(np.where(z, pred, 1 - pred)).mean()
    return float(bits)


def randomization(t, corners, ids, component, v1):
    from concurrent.futures import ProcessPoolExecutor

    labels = corners.Label.to_numpy(int)
    xcorn = corners[FEATURES].to_numpy()
    a, b, c, d = ids.T
    x = xcorn[a] + xcorn[b] - xcorn[c] - xcorn[d]
    np.testing.assert_allclose(x, t[["c_" + f for f in FEATURES]], atol=1e-11)
    rp, folds = v1_folds(t)
    for _, te in folds:
        # Each held-out fold has one pHLA pair. Within each receptor swapping
        # its two peptide assignments permutes the unique binary edge labels.
        if t.iloc[te].mhc.nunique() != 1:
            raise ValueError("A held-out block crosses alleles")
        block = corners.iloc[np.unique(ids[te])]
        if (
            not (block.groupby("tcr_id_seq").Label.agg(["sum", "count"]) == [1, 2])
            .all()
            .all()
        ):
            raise ValueError("Within-fold receptor label swap is not a bijection")
    ncomp = int(component.max() + 1)
    profiles = []
    for k in range(ncomp):
        sub = corners[component == k]
        if sub.MHC_allele.nunique() != 1:
            raise ValueError("Shared-corner component crosses alleles")
        profiles.append(
            dict(
                hla=sub.MHC_allele.iloc[0],
                n_corners=len(sub),
                positive_corners=int(sum(sub.Label)),
                n_tetrads=int(sum(component[a] == k)),
            )
        )
    patterns = list(product([0, 1], repeat=ncomp))
    # An exhaustive cache evaluates repeated Monte Carlo assignments exactly.
    args = [(p, labels, component, ids, x, folds, rp) for p in patterns]
    with ProcessPoolExecutor(max_workers=2) as pool:
        bits = np.array(list(pool.map(fit_pattern, args)))
    obs = bits[0]
    if abs(obs - v1["bits_above_chance"]) > 1e-6:
        raise ValueError(f"OOF log score changed from v1: {obs}")

    def tail(pattern_ids):
        draws = np.random.default_rng(2026).choice(pattern_ids, size=2000)
        count = int(sum(bits[draws] >= obs - 1e-10))
        return dict(
            n_distinct_assignments=len(pattern_ids),
            draws=2000,
            seed=2026,
            n_drawn_distinct=len(set(draws)),
            exceedances=count,
            p_mc=(1 + count) / 2001,
            p_exact=float(np.mean(bits[pattern_ids] >= obs - 1e-10)),
        )

    balanced = []
    for i, pat in enumerate(patterns):
        permuted = labels ^ np.array(pat)[component]
        if all(
            permuted[idx].sum() == labels[idx].sum()
            for idx in corners.groupby("MHC_allele").indices.values()
        ):
            balanced.append(i)
    return dict(
        n_tetrads=len(t),
        n_corners=len(corners),
        n_folds=len(folds),
        v1=dict(
            draws=1000,
            seed=2026,
            p_value=v1["perm_p_value"],
            method="Independent sign flips on fitted per-tetrad OOF logit increments, without refitting or blocking.",
            source="repertoire.eval_immrep23_repertoire -> tetrad_stats.two_way_disjoint_oof",
        ),
        conditional_null="Within each HLA x held-out fold, swap the two peptide edge labels per receptor or leave them fixed. Both receptors of a rectangle must swap together to preserve discordance. Rectangles sharing any corner must make the same choice. Independent fair flips of the resulting components enumerate every allowed orientation.",
        statistic="Mean OOF bits above chance. All 279 nested ridge fits, including C selection, recomputed for each distinct assignment using the v1 folds and original ten corner features.",
        invariants="Fixed 4-corner incidence matrix, multiplicity of every edge, receptor and peptide IDs, folds, and counts of both labels within each held-out fold.",
        assumption="Conditional exchangeability of component orientations. Unique positive-edge totals pooled across overlapping folds can vary under foldwise swaps.",
        components=profiles,
        observed_bits=obs,
        foldwise=tail(np.arange(len(bits))),
        also_condition_on_unique_positive_edges_per_allele=tail(np.array(balanced)),
        assignments=[dict(flips=list(p), oof_bits=v) for p, v in zip(patterns, bits)],
    )


def run(paths):
    t = pd.read_csv(
        paths.stage1_dir / "immrep23_same_hla_tetrads.csv", float_precision="round_trip"
    )
    pairs = pd.read_csv(
        paths.curated_file("immrep23_pair_summary.csv"), float_precision="round_trip"
    )
    corners, ids, component = corner_graph(t, pairs)
    from .immrep_raw_pae import CACHE, corner_key

    cache = paths.repo_root / "data" / "precomputed_af3" / CACHE
    if cache.is_file():
        keys = [corner_key(r, p) for r, p in zip(corners.tcr_id_seq, corners.pmhc_id)]
        raw = (
            pd.read_csv(cache)
            .set_index("corner_sha256", verify_integrity=True)
            .loc[keys]
        )
        for column, metric, direction in [
            ("negative_mean_pae", "PAE", -1),
            ("reconstructed_ipsae_mean", "ipSAE", 1),
        ]:
            values = raw[[f"sample_{i}_{metric}" for i in range(5)]].to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete five-sample {metric} cache")
            np.testing.assert_allclose(raw[column], direction * values.mean(axis=1))
            corners[column] = raw[column].to_numpy()
    summary = json.loads(
        (paths.stage1_dir / "stage1_repertoire_summary.json").read_text()
    )
    v1 = summary["immrep23"]["same_hla_tetrad_oof_af3_confidence_vs_chance"]
    allele_table(pairs, t, corners, ids).to_csv(
        paths.v2_dir / "tier1_immrep23_by_allele.csv", index=False
    )
    audit = randomization(t, corners, ids, component, v1)
    from .immrep_raw_pae import ARCHIVE_SHA256

    audit["allele_pae_source"] = dict(
        raw_metric="Negative mean bidirectional raw TCR-peptide PAE in angstroms, averaged equally over five AF3 samples.",
        ipsae_metric="Recomputed from the raw matrices using the source toolkit's 10-angstrom PAE threshold and mean of maxima for A/D, A/E, C/D, C/E. The distributed iPSAE column is empty.",
        normalized_metric="ipae_mean is averaged normalized interface confidence and is scored with positive sign.",
        archive="20231212_immrep23.tar.gz",
        sha256=ARCHIVE_SHA256,
        verified_raw_corners=int(corners.negative_mean_pae.notna().sum())
        if "negative_mean_pae" in corners
        else 0,
    )
    (paths.v2_dir / "tier1_immrep23_corner_perm_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(get_paths())
