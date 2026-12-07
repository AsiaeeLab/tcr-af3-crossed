"""Fixed Tier 2 benchmark designs and evaluation of their observed four-corner assays."""

import gzip
from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pandas as pd

from .adjudicate import _peptide_motif_clusters
from .post_gpu_io import Job, sample_table
from . import tier2_v2_engine as engine
from . import tier2_raw as raw


def positive_diagonal(table):
    """Put peptides in lexical order, carrying the measured orientation with them."""
    t = table.rename(columns={"pep1": "p1", "pep2": "p2"}).copy()
    forward = t.p1 < t.p2
    t[["p1", "p2"]] = np.sort(t[["p1", "p2"]].to_numpy(), axis=1)
    t["Z"] = forward.astype(int)
    return t


def designs(paths):
    def read(name):
        return pd.read_csv(paths.curated_file(name))

    yeast = positive_diagonal(read("wang2026_yeast_v2_tetrads.csv"))
    motifs = (
        read("wang2026_yeast_v2_peptides.csv").set_index("peptide").cluster_id.to_dict()
    )
    wang = positive_diagonal(read("wang2026_activation_tetrads.csv"))
    calls = read("yang2022_cd69_panel.csv").dropna(subset=["table3_call"])
    mat = calls.pivot(
        index="peptide", columns="receptor", values=["cd69_percent", "table3_call"]
    )
    rows = []
    for (a, b), (p, q) in product(
        combinations(sorted(calls.receptor.unique()), 2), combinations(mat.index, 2)
    ):
        v = mat.cd69_percent
        z = mat.table3_call
        diagonal = [z[a][p], z[b][q], z[a][q], z[b][p]]
        label = int(diagonal[0]) if diagonal in ([1, 1, 0, 0], [0, 0, 1, 1]) else np.nan
        rows.append(
            dict(
                r1=a,
                r2=b,
                p1=p,
                p2=q,
                Z=label,
                delta_cd69=v[a][p] + v[b][q] - v[a][q] - v[b][p],
            )
        )
    yang = pd.DataFrame(rows)
    return yeast, motifs, wang, yang


def trap_tetrads(manifest):
    groups = manifest.groupby("cognate_epitope").receptor_id
    (p, a), (q, b) = list(groups)
    return pd.DataFrame([dict(r1=r, r2=s, p1=p, p2=q, Z=1) for r, s in product(a, b)])


def extract_panels(paths, staged):
    yeast = pd.read_csv(
        paths.curated_file("wang2026_19_2_discordant_peptides.csv"), index_col=0
    )
    peps = pd.read_csv(paths.curated_file("wang2026_yeast_v2_peptides.csv"))
    trap_loops = pd.read_csv(
        paths.curated_file("trap_a0201_v2_manifest.csv"),
        usecols=["receptor_id", "cdr3_alpha", "cdr3_beta"],
    ).set_index("receptor_id", verify_integrity=True)
    jobs = {k: [] for k in ("yeast213", "wang_cd69", "yang_cd69", "trap_a0201")}
    for p in peps.loc[peps.is_k10, "peptide"]:
        for r in yeast.loc[p].dropna().index:
            name = f"w_{r.lower().replace('.', '_')}_{p.lower()}"
            jobs["yeast213"].append(
                (
                    Job(paths.af3_runs_dir / "arm_b_wang_k10/out" / name),
                    dict(receptor=r, peptide=p),
                )
            )
    panel = {
        "b3a": "wang_cd69",
        "b3b": "wang_cd69",
        "b4": "yang_cd69",
        "b5": "yeast213",
        "b7a": "trap_a0201",
        "b7b": "trap_a0201",
    }
    for batch, job, origin in staged:
        if batch not in panel:
            continue
        if batch in ("b7a", "b7b"):
            r = origin.split("/")[0]
            p = job.name.rsplit("_", 1)[1].upper()
            loops = trap_loops.loc[r]
            job = replace(
                job,
                hint_cdr3a=loops.cdr3_alpha if pd.notna(loops.cdr3_alpha) else None,
                hint_cdr3b=loops.cdr3_beta if pd.notna(loops.cdr3_beta) else None,
            )
        else:
            r, p = origin.split()
        jobs[panel[batch]].append((job, dict(receptor=r, peptide=p)))
    return {
        key: sample_table(paths.v2_dir / f"tier2_{key}_corners_5samples.csv", grouped)
        for key, grouped in jobs.items()
    }


def complete_tetrads(t, samples):
    corners = set(zip(samples.get("receptor", []), samples.get("peptide", [])))
    return t.loc[
        [
            all(c in corners for c in product([r.r1, r.r2], [r.p1, r.p2]))
            for r in t.itertuples()
        ]
    ].reset_index(drop=True)


def audited_folds(t, motifs, scheme="both"):
    """Audit the actual train/validation vertex sets at both nesting levels."""
    from functools import lru_cache, reduce
    from operator import or_

    vertices = [
        {v: 1 << i for i, v in enumerate(sorted(values))}
        for values in (
            set(t.r1) | set(t.r2),
            set(t.p1) | set(t.p2),
            set(motifs.values()),
            {
                (r, p)
                for v in t.itertuples()
                for r, p in product([v.r1, v.r2], [v.p1, v.p2])
            },
        )
    ]
    masks = []
    for v in t.itertuples():
        r, p = (v.r1, v.r2), (v.p1, v.p2)
        masks.append(
            [
                reduce(or_, (key[a] for a in group), 0)
                for key, group in zip(
                    vertices, (r, p, [motifs[x] for x in p], product(r, p))
                )
            ]
        )

    @lru_cache(maxsize=8192)
    def union(indices):
        return [reduce(or_, (masks[i][j] for i in indices), 0) for j in range(4)]

    folds = list(engine.make_folds(t, scheme, motifs, allow_empty=True))
    ledger = []
    for fold, tr, te, inner in folds:
        for label, a, b in [("outer", tr, te), *inner]:
            counts = [
                (v & w).bit_count() for v, w in zip(union(tuple(a)), union(tuple(b)))
            ]
            if any(
                counts[i]
                for i in {"both": (0, 1, 2, 3), "receptor": (0, 3), "motif": (1, 2, 3)}[
                    scheme
                ]
            ):
                raise ValueError(
                    f"Overlapping endpoints in {scheme} fold {fold} / {label}"
                )
            ledger.append(
                dict(
                    fold=fold,
                    stage=label,
                    scheme=scheme,
                    n_train=len(a),
                    n_valid=len(b),
                    test_indices="|".join(map(str, b)),
                    inner_blocks=len(inner),
                    status="estimable" if len(a) else "no_disjoint_training_tetrads",
                    **dict(
                        zip(
                            [
                                "shared_receptors",
                                "shared_peptides",
                                "shared_motifs",
                                "shared_corners",
                            ],
                            counts,
                        )
                    ),
                )
            )
    return folds, ledger


def compact_splits(folds, ledger, scheme):
    """One membership record per split. Fit rows join on scheme/fold/validation_block."""
    audit = {(row["fold"], row["stage"]): row for row in ledger}
    for fold, train, test, inner in folds:
        for block, a, b in [("outer", train, test), *inner]:
            counts = audit[fold, block]
            yield dict(
                scheme=scheme,
                fold=fold,
                validation_block=block,
                stage="outer" if block == "outer" else "inner",
                **engine.fold_membership(a, b),
                **{k: v for k, v in counts.items() if k.startswith("shared_")},
            )


def metrics(z, p):
    from sklearn.metrics import roc_auc_score

    z, p = np.asarray(z), np.asarray(p)
    b = 1 + np.log2(np.where(z, p, 1 - p))
    return dict(
        n=len(z),
        bits=b.mean(),
        brier=np.mean((p - z) ** 2),
        sign_accuracy=np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == z)),
        sym_auroc=roc_auc_score(np.r_[z, 1 - z], np.r_[p, 1 - p]),
        mean_prediction=p.mean(),
        observed_fraction=z.mean(),
    )


class DiagnosticWriter:
    """Stream nested-fit diagnostics without retaining every inner fit in memory."""

    def __init__(self, file):
        self.file = file
        self.writer = None
        self.outer = []

    def append(self, row):
        import csv

        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=row)
            self.writer.writeheader()
        self.writer.writerow(row)
        if row["stage"] == "outer":
            self.outer.append(
                {
                    key: row[key]
                    for key in (
                        "scheme",
                        "selection",
                        "model",
                        "fold",
                        "is_separable",
                        "quasi_separable",
                    )
                }
            )


def add_separation_counts(summary, outer, oof, t):
    """Count distinct contributing outer fits per row, including test strata."""
    if summary.empty or "model" not in summary:
        return summary
    primary = oof[(oof.selection == "top") & (oof.model == "seq3")].set_index("tetrad")
    contributing = {}
    for (scheme, subset), _ in summary.groupby(["scheme", "subset"]):
        eligible = primary[primary.scheme == scheme]
        sub = t.iloc[eligible.index]
        if subset.startswith("holdout_"):
            target = subset.removeprefix("holdout_")
            mask = (sub.r1 == target) | (sub.r2 == target)
        elif subset == "supported_442":
            mask = eligible.inner_supported
        elif subset == "new_only_400":
            mask = ~sub.is_k10
        elif subset == "non_c5_153":
            mask = ~sub.has_c5
        elif subset == "hydro_ambiguous_171":
            mask = sub.hydro_outcome != "favor"
        else:
            mask = np.ones(len(eligible), bool)
        contributing[scheme, subset] = set(eligible.loc[np.asarray(mask), "fold"])
    records = []
    for (scheme, subset), folds in contributing.items():
        relevant = outer[(outer.scheme == scheme) & outer.fold.isin(folds)]
        counts = (
            relevant.groupby(["selection", "model"])
            .agg(
                n_outer_folds=("fold", "nunique"),
                n_lp_complete=("is_separable", "sum"),
                n_lp_quasi=("quasi_separable", "sum"),
            )
            .reset_index()
        )
        records.append(counts.assign(scheme=scheme, subset=subset))
    return summary.merge(
        pd.concat(records),
        on=["selection", "model", "scheme", "subset"],
        validate="one_to_one",
    )


def binary_cv(samples, t, motifs, out, panel, yeast=False):
    """Keep test-stratum denominators on common paired OOF predictions."""
    from itertools import groupby

    names = ("seq3", "seq+F", "seq+local3", "seq+global3", "B", "B+F")
    cols = list(dict.fromkeys(c for name in names for c in engine.MODELS[name]))
    by_dim = sorted(names, key=lambda name: len(engine.MODELS[name]))
    schemes = ["both", "receptor", "motif"]
    predictions, summary, paired, audit, paired_oof, calibration = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    splits = []
    with gzip.open(out / f"tier2_{panel}_fold_fits.csv.gz", "wt", newline="") as handle:
        diag = DiagnosticWriter(handle)
        for scheme in schemes:
            folds, ledger = audited_folds(t, motifs, scheme)
            audit.extend(ledger)
            splits.extend(compact_splits(folds, ledger, scheme))
            folds = [f for f in folds if len(f[1])]
            if not folds:
                continue
            ix, bank, _, contrasts = engine.panel_arrays(samples, t, cols)
            z = t.Z.to_numpy(int)
            inner_ok = np.zeros(len(t), dtype=bool)
            fold_ids = np.full(len(t), "", dtype=object)
            for key, _, te, inner in folds:
                inner_ok[te] = bool(inner)
                fold_ids[te] = key
            if yeast and scheme == "both" and len(t) == 448:
                np.testing.assert_array_equal(inner_ok, t.strict_inner_supported)
            subsets = {"all": np.ones(len(t), dtype=bool)}
            if yeast:
                subsets = {
                    "all_448": subsets["all"],
                    "new_only_400": ~t.is_k10.to_numpy(),
                    "non_c5_153": ~t.has_c5.to_numpy(),
                    "hydro_ambiguous_171": t.hydro_outcome.ne("favor").to_numpy(),
                }
            if yeast and scheme == "both":
                subsets["supported_442"] = inner_ok
            if yeast and scheme == "receptor":
                subsets["all"] = subsets["all_448"]
            if yeast and scheme in ("both", "receptor"):
                subsets.update(
                    {
                        "holdout_" + r: ((t.r1 == r) | (t.r2 == r)).to_numpy()
                        for r in sorted(set(t.r1) | set(t.r2))
                    }
                )
            for selection, x in contrasts.items():
                pred = {}
                for _, group in groupby(
                    by_dim, key=lambda name: len(engine.MODELS[name])
                ):
                    models = list(group)
                    col_indices = np.array(
                        [[cols.index(c) for c in engine.MODELS[k]] for k in models]
                    )
                    raw, pooled = engine.fit_batch(
                        x,
                        z,
                        col_indices,
                        folds,
                        models,
                        diag,
                        dict(scheme=scheme, selection=selection),
                        bank if selection == "mean5" else None,
                        ix,
                        cols,
                        allow_missing=True,
                    )
                    pred.update({(selection, k): p for k, p in zip(models, raw)})
                    if selection == "mean5":
                        pred.update(
                            {("probability625", k): p for k, p in zip(models, pooled)}
                        )
                for conv, model in pred:
                    p = pred[conv, model]
                    for i in np.flatnonzero(np.isfinite(p)):
                        predictions.append(
                            dict(
                                scheme=scheme,
                                selection=conv,
                                model=model,
                                tetrad=i,
                                fold=fold_ids[i],
                                inner_supported=inner_ok[i],
                                Z=z[i],
                                p=p[i],
                                **t.iloc[i][["r1", "r2", "p1", "p2"]].to_dict(),
                            )
                        )
                for subset, mask in subsets.items():
                    for conv in sorted({key[0] for key in pred}):
                        take = np.flatnonzero(mask & np.isfinite(pred[conv, "seq3"]))
                        if not len(take):
                            continue
                        label = dict(scheme=scheme, selection=conv, subset=subset)
                        for model in names:
                            pr = pred[conv, model][take]
                            summary.append(
                                dict(**label, model=model, **metrics(z[take], pr))
                            )
                            bins = np.minimum((10 * pr).astype(int), 9)
                            for decile in np.unique(bins):
                                inds = bins == decile
                                calibration.append(
                                    dict(
                                        **label,
                                        model=model,
                                        bin_lower=decile / 10,
                                        n=int(inds.sum()),
                                        mean_prediction=pr[inds].mean(),
                                        observed_fraction=z[take][inds].mean(),
                                    )
                                )
                        w, _ = engine.vertex_weights(t.iloc[take], motifs)
                        for model, base in [
                            ("seq+F", "seq3"),
                            ("B+F", "seq3"),
                            ("seq+local3", "seq3"),
                            ("seq+global3", "seq3"),
                            ("B+F", "B"),
                        ]:
                            a, b = pred[conv, model][take], pred[conv, base][take]
                            delta = np.log2(
                                np.where(z[take], a, 1 - a)
                                / np.where(z[take], b, 1 - b)
                            )
                            ci = np.quantile(w @ delta / w.sum(axis=1), [0.025, 0.975])
                            paired.append(
                                dict(
                                    **label,
                                    full=model,
                                    baseline=base,
                                    n=len(take),
                                    delta_bits=delta.mean(),
                                    two_way_lo=ci[0],
                                    two_way_hi=ci[1],
                                )
                            )
                            paired_oof.extend(
                                dict(
                                    **label,
                                    full=model,
                                    baseline=base,
                                    tetrad=i,
                                    fold=fold_ids[i],
                                    delta_bits=value,
                                )
                                for i, value in zip(take, delta)
                            )
        if diag.writer is None:
            handle.write("scheme,fold,stage,model,n_train,n_valid,C\n")
    if summary:
        summary_frame = add_separation_counts(
            pd.DataFrame(summary),
            pd.DataFrame(diag.outer),
            pd.DataFrame(predictions),
            t,
        )
        summary = summary_frame.to_dict("records")
    for name, records in [
        ("fold_diagnostics", splits),
        ("fold_overlap", audit),
        ("oof", predictions),
        ("summary", summary),
        ("model_contrasts", paired),
        ("paired_oof_bits", paired_oof),
        ("calibration", calibration),
    ]:
        pd.DataFrame(records or [dict(status="no_estimable_folds")]).to_csv(
            out / f"tier2_{panel}_{name}.csv", index=False
        )


def corner_labels(design):
    labels = {}
    for v in design.itertuples():
        for r, p, z in [
            (v.r1, v.p1, v.Z),
            (v.r2, v.p2, v.Z),
            (v.r1, v.p2, 1 - v.Z),
            (v.r2, v.p1, 1 - v.Z),
        ]:
            if labels.setdefault((r, p), z) != z:
                raise ValueError("Inconsistent observed activation label")
    return pd.DataFrame(
        [(r, p, z) for (r, p), z in labels.items()],
        columns=["receptor", "peptide", "activation"],
    )


def transfer(yeast_samples, train, target_samples, target, motifs, quantitative=False):
    """Frozen yeast C=1 odd-logistic transfer; never use held-out activation labels to fit."""
    from scipy.special import expit
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge
    from .tetrad_stats import _odd_scale_fit

    if train.empty or target.empty:
        return pd.DataFrame([dict(status="awaiting_observed_corners")])
    models = ("seq3", "seq+local3", "seq+F", "B+F")
    cols = list(dict.fromkeys(c for k in models for c in engine.MODELS[k]))
    _, _, _, source = engine.panel_arrays(yeast_samples, train, cols)
    _, _, _, test = engine.panel_arrays(target_samples, target, cols)

    def eligible(rec, pep):
        return np.flatnonzero(
            ~(
                train.r1.isin(rec)
                | train.r2.isin(rec)
                | train.p1.map(motifs).isin(pep)
                | train.p2.map(motifs).isin(pep)
            )
        )

    vertices = [
        (frozenset([v.r1, v.r2]), frozenset([motifs[v.p1], motifs[v.p2]]))
        for v in target.itertuples()
    ]
    splits = [
        ("full_yeast", np.arange(len(train)), np.arange(len(target))),
        (
            "strict_entire_panel",
            eligible(
                set.union(*(set(r) for r, _ in vertices)),
                set.union(*(set(p) for _, p in vertices)),
            ),
            np.arange(len(target)),
        ),
    ]
    for key in sorted(set(vertices), key=lambda v: (sorted(v[0]), sorted(v[1]))):
        splits.append(
            (
                "strict_per_block",
                eligible(*key),
                np.array([i for i, k in enumerate(vertices) if k == key]),
            )
        )
    rows = []
    for sel in source:
        x, y = source[sel], test[sel]
        cache = {}
        for scheme, tr, te in splits:
            if not len(tr):
                rows.append(
                    dict(
                        record="coverage",
                        scheme=scheme,
                        selection=sel,
                        n_train=0,
                        n_test=len(te),
                        status="no_disjoint_yeast_tetrads",
                        test_indices="|".join(map(str, te)),
                    )
                )
                continue
            for model in models:
                idx = [cols.index(c) for c in engine.MODELS[model]]
                key = (tuple(tr), model)
                if key not in cache:
                    xx = x[tr][:, idx]
                    z = train.Z.to_numpy(int)[tr]
                    fits = engine.ridge_path(xx[None, :, :], z, penalties=(1.0,))
                    coef_pp = None
                    if quantitative:
                        # Sensitivity only: map a binary corner 0/1 to 0/100. A
                        # discordant four-corner contrast is then -200 or +200.
                        # This is an endpoint convention, not an assay calibration.
                        scale = _odd_scale_fit(xx)
                        model_pp = Ridge(alpha=1, fit_intercept=False).fit(
                            xx / scale, 200 * (2 * z - 1)
                        )
                        coef_pp = model_pp.coef_ / scale
                    cache[key] = fits[0, 0], coef_pp
                coef, coef_pp = cache[key]
                score = y[te][:, idx] @ coef
                pp = (
                    y[te][:, idx] @ coef_pp
                    if quantitative
                    else np.full(len(te), np.nan)
                )
                prob = np.clip(expit(score), engine.CLIP, 1 - engine.CLIP)
                observed = (
                    target.delta_cd69.to_numpy()
                    if quantitative
                    else target.Z.to_numpy()
                )
                rows.extend(
                    dict(
                        record="prediction",
                        scheme=scheme,
                        selection=sel,
                        model=model,
                        tetrad=i,
                        observed=observed[i],
                        yeast_logit=s,
                        p=p,
                        n_train=len(tr),
                        binary_endpoint_projection_pp=projection,
                        **target.iloc[i][["r1", "r2", "p1", "p2"]].to_dict(),
                    )
                    for i, s, p, projection in zip(te, score, prob, pp)
                )
    pred = pd.DataFrame(rows)
    if "model" in pred:
        for (sch, sel, m), g in pred.dropna(subset=["model"]).groupby(
            ["scheme", "selection", "model"]
        ):
            if quantitative:
                score = g.yeast_logit
                result = dict(
                    n=len(g),
                    spearman_rho=spearmanr(score, g.observed).statistic
                    if score.nunique() > 1
                    else np.nan,
                    sign_accuracy=np.mean(np.sign(score) == np.sign(g.observed)),
                    binary_endpoint_rmse_pp=np.sqrt(
                        np.mean((g.binary_endpoint_projection_pp - g.observed) ** 2)
                    ),
                    binary_endpoint_mae_pp=np.abs(
                        g.binary_endpoint_projection_pp - g.observed
                    ).mean(),
                    zero_rmse_pp=np.sqrt(np.mean(g.observed**2)),
                    response_units="yeast log odds vs CD69 percentage points",
                )
            else:
                result = metrics(g.observed, g.p)
            rows.append(
                dict(record="summary", scheme=sch, selection=sel, model=m, **result)
            )
    return pd.DataFrame(rows).assign(
        yeast_tetrads_available=len(train), yeast_tetrads_planned=448
    )


def trap_clusters(manifest):
    """Neighborhoods share both V genes and differ by <=1 residue over paired CDR3s.
    Shared study references form connected components, including multi-study receptors.
    """
    import networkx as nx

    graphs = [nx.Graph(), nx.Graph()]
    items = list(manifest.itertuples())
    for g in graphs:
        g.add_nodes_from(manifest.receptor_id)
    for a, b in combinations(items, 2):
        regions = [(a.cdr3_alpha, b.cdr3_alpha), (a.cdr3_beta, b.cdr3_beta)]
        if (
            (a.TRAV, a.TRBV) == (b.TRAV, b.TRBV)
            and all(len(x) == len(y) for x, y in regions)
            and sum(i != j for x, y in regions for i, j in zip(x, y)) <= 1
        ):
            graphs[0].add_edge(a.receptor_id, b.receptor_id)
        if set(a.study_ids.split("|")) & set(b.study_ids.split("|")):
            graphs[1].add_edge(a.receptor_id, b.receptor_id)
    return [
        {v: min(comp) for comp in nx.connected_components(g) for v in comp}
        for g in graphs
    ]


def evaluate_trap(
    paths, samples, manifest, prefix="tier2_trap_a0201", seq3_weights=None
):
    out = paths.v2_dir
    # Legacy atom counts and the stricter residue-pair scores measure different quantities.
    raw_features = raw.RAW + ["n_hydrophobic_cc_45", "n_hbonds_35_tot"]
    paired = set()
    if not samples.empty:
        paired = set(
            samples.groupby("receptor").peptide.nunique().loc[lambda s: s == 2].index
        )
    meta = manifest[manifest.receptor_id.isin(paired)].copy()
    groups = trap_clusters(manifest)
    meta["neighborhood"], meta["study_cluster"] = [
        meta.receptor_id.map(g) for g in groups
    ]
    recs, tetrads, summary = [], [], []
    if not meta.empty:
        scores = raw.scored(samples)
        scores = scores[scores.receptor.isin(paired)]
        features = raw_features + (["seq3"] if "seq3" in scores else [])
        cols = ["receptor", "peptide"]
        sets = {
            "top": scores[scores["rank"] == 0].set_index(cols)[features],
            "medoid": scores[scores.is_medoid == 1].set_index(cols)[features],
            "mean5": scores.groupby(cols)[features].mean(),
        }
        epis = set(manifest.cognate_epitope)
        # Pigeonhole bootstrap over two crossed grouping factors; common draws
        # are reused at every occurrence of a receptor, including both endpoints.
        rng = np.random.default_rng(2026)
        weights = np.ones((1999, len(meta)))
        for labels in (meta.neighborhood, meta.study_cluster):
            unique, inv = np.unique(labels, return_inverse=True)
            counts = rng.multinomial(
                len(unique), np.ones(len(unique)) / len(unique), size=len(weights)
            )
            weights *= counts[:, inv]

        def summarize(values, w, label):
            total = w.sum(axis=1)
            ok = total > 0
            for metric, stat in [
                ("mean_delta", values),
                ("sign_accuracy", (values > 0) + 0.5 * (values == 0)),
                ("strict_sign_accuracy", values > 0),
            ]:
                boot = w[ok] @ stat / total[ok] if ok.any() else []
                lo, hi = (
                    np.quantile(boot, [0.025, 0.975]) if len(boot) else (np.nan, np.nan)
                )
                summary.append(
                    dict(
                        **label,
                        seq3_yeast_training_tetrads=int(
                            scores.seq3_yeast_training_tetrads.iloc[0]
                        )
                        if label["feature"] == "seq3"
                        else None,
                        estimand=metric,
                        n=len(values),
                        estimate=stat.mean(),
                        cluster_ci_lo=lo,
                        cluster_ci_hi=hi,
                        valid_draws=int(ok.sum()),
                        n_neighborhoods=label_clusters[0],
                        n_study_clusters=label_clusters[1],
                    )
                )

        strata = {
            "all": np.ones(len(meta), dtype=bool),
            "vdjdb_ge2": (meta.vdjdb_score >= 2).to_numpy(),
            "vdjdb_eq1": (meta.vdjdb_score == 1).to_numpy(),
            **{
                f"b2m_{length}": (meta.original_b2m_length == length).to_numpy()
                for length in (99, 119)
            },
        }
        p, q = sorted(epis)
        pairs = list(
            product(
                np.flatnonzero(meta.cognate_epitope == p),
                np.flatnonzero(meta.cognate_epitope == q),
            )
        )
        crossed_by_selection = {}
        if pairs:
            design = pd.DataFrame(
                [
                    dict(
                        r1=meta.receptor_id.iloc[i],
                        r2=meta.receptor_id.iloc[j],
                        p1=p,
                        p2=q,
                    )
                    for i, j in pairs
                ]
            )
            _, _, _, crossed_by_selection = engine.panel_arrays(
                scores, design, features
            )
        for sel, s in sets.items():
            diff = []
            for v in meta.itertuples():
                (alt,) = epis - {v.cognate_epitope}
                diff.append(
                    (
                        s.loc[v.receptor_id, v.cognate_epitope]
                        - s.loc[v.receptor_id, alt]
                    ).to_numpy()
                )
                recs.append(
                    dict(
                        receptor_id=v.receptor_id,
                        cognate=v.cognate_epitope,
                        unverified_swap=alt,
                        selection=sel,
                        vdjdb_score=v.vdjdb_score,
                        original_b2m_length=v.original_b2m_length,
                        neighborhood=v.neighborhood,
                        study_cluster=v.study_cluster,
                        study_ids=v.study_ids,
                        **dict(zip(features, diff[-1])),
                    )
                )
            d = np.asarray(diff)
            for subset, mask in strata.items():
                if not mask.any():
                    continue
                label_clusters = (
                    meta.neighborhood[mask].nunique(),
                    meta.study_cluster[mask].nunique(),
                )
                for k, feature in enumerate(features):
                    summarize(
                        d[mask, k],
                        weights[:, mask],
                        dict(
                            selection=sel,
                            feature=feature,
                            design="receptor",
                            subset=subset,
                        ),
                    )
            if pairs:
                a, b = np.asarray(pairs).T
                crossed = crossed_by_selection[sel]
                if seq3_weights is not None:
                    crossed[:, features.index("seq3")] = (
                        crossed[:, [features.index(f) for f in engine.SEQ]]
                        @ seq3_weights
                    )
                w = weights[:, a] * weights[:, b]
                label_clusters = (
                    meta.neighborhood.nunique(),
                    meta.study_cluster.nunique(),
                )
                for (i, j), v in zip(pairs, crossed):
                    tetrads.append(
                        dict(
                            selection=sel,
                            r1=meta.receptor_id.iloc[i],
                            r2=meta.receptor_id.iloc[j],
                            p1=p,
                            p2=q,
                            **dict(zip(features, v)),
                        )
                    )
                for k, feature in enumerate(features):
                    summarize(
                        crossed[:, k],
                        w,
                        dict(
                            selection=sel,
                            feature=feature,
                            design="crossed",
                            subset="all",
                        ),
                    )
    planned = trap_tetrads(manifest)
    available = complete_tetrads(planned, samples)
    labels = corner_labels(planned)
    motifs = _peptide_motif_clusters(sorted(set(manifest.cognate_epitope)))
    fixed = raw.evaluate(
        samples,
        available,
        labels,
        motifs,
        {"all": raw.all_rows},
        {"all": raw.all_rows},
        out,
        prefix,
        features=raw_features,
    )
    for name, data in [("receptor_contrasts", recs), ("tetrads", tetrads)]:
        pd.DataFrame(data or [dict(status="awaiting_paired_receptors")]).to_csv(
            out / f"{prefix}_{name}.csv", index=False
        )
    legacy = pd.DataFrame(summary).assign(status="cluster_sensitivity")
    pd.concat([fixed, legacy]).reindex(columns=raw.COLUMNS).to_csv(
        out / f"{prefix}_summary.csv", index=False
    )
    return len(meta)


def yang_binary_construct3(samples, all4, motifs, out):
    """Keep both binary refits in the same tables, with explicit cohort keys."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    name = "yang_cd69_binary"
    q = all4[(all4.r1 != "AS4.4") & (all4.r2 != "AS4.4")].reset_index(drop=True)
    with TemporaryDirectory(dir=out) as directory:
        temp = Path(directory)
        binary_cv(samples, q, motifs, temp, name)
        for path in sorted(temp.glob(f"tier2_{name}_*.csv*")):
            # Preserve opaque hashes, fold labels, and serialized coefficient vectors.
            all_rows = pd.read_csv(out / path.name, dtype=str, keep_default_na=False)
            three_rows = pd.read_csv(path, dtype=str, keep_default_na=False)
            if "subset" in three_rows:
                three_rows["subset"] = "construct3"
            pd.concat(
                [
                    all_rows.assign(cohort="all4"),
                    three_rows.assign(cohort="construct3"),
                ],
                ignore_index=True,
            ).to_csv(out / path.name, index=False)


def run_panels(paths, staged):
    out = paths.v2_dir
    samples = extract_panels(paths, staged)
    yeast, motifs, wang, yang = designs(paths)
    ys, ws, qs, ts = [
        samples[k] for k in ("yeast213", "wang_cd69", "yang_cd69", "trap_a0201")
    ]
    train = complete_tetrads(yeast, ys)
    binary_cv(ys, train, motifs, out, "yeast_v2", yeast=True)
    # Complement performance strata on the common OOF fits with sensitivities
    # that exclude out-of-cohort tetrads from both training and validation.
    for subset, eligible in [
        ("new_only_400", ~train.is_k10),
        ("non_c5_153", ~train.has_c5),
        ("hydro_ambiguous_171", train.hydro_outcome.ne("favor")),
    ]:
        binary_cv(
            ys,
            train[eligible].reset_index(drop=True),
            motifs,
            out,
            f"yeast_v2_{subset}_refit",
        )
    matrix = pd.read_csv(
        paths.curated_file("wang2026_19_2_discordant_peptides.csv"), index_col=0
    )
    labels = (
        matrix.rename_axis("peptide")
        .rename_axis("receptor", axis=1)
        .stack()
        .rename("activation")
        .reset_index()
    )
    raw.evaluate(
        ys,
        train,
        labels,
        motifs,
        {"all_213": raw.all_rows, "non_c5": lambda d: d.receptor != "19.2C5"},
        {
            "all_448": raw.all_rows,
            "k10_48": lambda d: d.is_k10,
            "new_only_400": lambda d: ~d.is_k10,
            "non_c5_153": lambda d: ~d.has_c5,
            "hydro_ambiguous_171": lambda d: d.hydro_outcome != "favor",
        },
        out,
        "tier2_yeast_v2",
    )
    from .yeast_regime_audit import write_audit

    write_audit(paths, ys, train, matrix)
    wt = complete_tetrads(wang, ws)
    qt = complete_tetrads(yang, qs)
    known = pd.read_csv(
        paths.curated_file("wang2026_19_2_discordant_peptides.csv")
    ).Epitope
    joint = _peptide_motif_clusters(
        sorted(set(known) | set(wang.p1) | set(wang.p2) | set(yang.p1) | set(yang.p2))
    )
    for name, s, t, design in [
        ("wang_cd69", ws, wt, wang),
        ("yang_cd69_binary", qs, qt.dropna(subset=["Z"]).reset_index(drop=True), yang),
    ]:
        panel_motifs = _peptide_motif_clusters(sorted(set(design.p1) | set(design.p2)))
        binary_cv(s, t, panel_motifs, out, name)
        if name == "yang_cd69_binary":
            yang_binary_construct3(s, t, panel_motifs, out)
        if name == "wang_cd69":
            raw.evaluate(
                s,
                t,
                corner_labels(design),
                panel_motifs,
                {"all": raw.all_rows},
                {"all": raw.all_rows},
                out,
                "tier2_wang_cd69",
            )
            transfer(ys, train, ws, t, joint).to_csv(
                out / "tier2_wang_cd69_transfer.csv", index=False
            )
    panel_motifs = _peptide_motif_clusters(sorted(set(yang.p1) | set(yang.p2)))
    calls = (
        pd.read_csv(paths.curated_file("yang2022_cd69_panel.csv"))
        .dropna(subset=["table3_call"])
        .rename(columns={"table3_call": "activation"})
    )
    raw.evaluate(
        qs,
        qt,
        calls,
        panel_motifs,
        {"all4": raw.all_rows, "construct3": lambda d: d.receptor != "AS4.4"},
        {
            "all4": raw.all_rows,
            "construct3": lambda d: (d.r1 != "AS4.4") & (d.r2 != "AS4.4"),
        },
        out,
        "tier2_yang_cd69",
    )
    for label, q in [
        ("all4", qt),
        (
            "construct3",
            qt[(qt.r1 != "AS4.4") & (qt.r2 != "AS4.4")].reset_index(drop=True),
        ),
    ]:
        name = "yang_cd69_" + label
        checked, audit = {}, []
        for scheme in ("both", "receptor", "motif"):
            checked[scheme], ledger = audited_folds(q, panel_motifs, scheme)
            audit.extend(ledger)
        pd.DataFrame(audit or [dict(status="awaiting_complete_tetrads")]).to_csv(
            out / f"tier2_{name}_fold_overlap.csv", index=False
        )
        if len(q):
            engine.continuous_panel(
                qs,
                q,
                out,
                name,
                "delta_cd69",
                panel_motifs,
                list(checked),
                checked_folds=checked,
                models=["seq3", "seq+local3", "seq+global3", "seq+F", "B", "B+F"],
            )
        else:
            pd.DataFrame([dict(status="awaiting_complete_tetrads")]).to_csv(
                out / f"tier2_{name}_continuous_oof.csv", index=False
            )
        transfer(ys, train, qs, q, joint, quantitative=True).to_csv(
            out / f"tier2_{name}_transfer.csv", index=False
        )
    manifest = pd.read_csv(paths.curated_file("trap_a0201_v2_manifest.csv")).merge(
        pd.read_csv(paths.curated_file("trap_a0201_study_provenance.csv")),
        on="receptor_id",
        validate="one_to_one",
        how="left",
    )
    if manifest.study_ids.isna().any():
        raise ValueError("Missing cognate source studies")
    primary = manifest[manifest.panel_tier == "primary60"]
    has_extension = not ts.empty and ts.batch.str.startswith("b7b_").any()
    active = manifest if has_extension else primary
    coef = None
    if not ts.empty and len(train):
        _, _, _, contrasts = engine.panel_arrays(ys, train, engine.SEQ)
        x = contrasts["top"]
        coef = engine.ridge_path(
            x[None, :, :], train.Z.to_numpy(int), penalties=(1.0,)
        )[0, 0]
        ts = ts.assign(
            seq3=ts[engine.SEQ].to_numpy() @ coef,
            seq3_yeast_training_tetrads=len(train),
        )
    n_trap = evaluate_trap(paths, ts, active, seq3_weights=coef)
    if has_extension:
        evaluate_trap(
            paths,
            ts[ts.receptor.isin(primary.receptor_id)],
            primary,
            prefix="tier2_trap_a0201_primary60",
            seq3_weights=coef,
        )
    planned = trap_tetrads(active)
    epitope_motifs = _peptide_motif_clusters(sorted(set(planned.p1) | set(planned.p2)))
    _, trap_audit = audited_folds(planned, epitope_motifs)
    pd.DataFrame(trap_audit).assign(fixed_epitope_pair=True).to_csv(
        out / "tier2_trap_a0201_fold_overlap.csv", index=False
    )
    paired_ids = (
        set(ts.groupby("receptor").peptide.nunique().loc[lambda n: n == 2].index)
        if len(ts)
        else set()
    )
    n_cross = (planned.r1.isin(paired_ids) & planned.r2.isin(paired_ids)).sum()
    return {
        "tier2_yeast_corners": (len(ys) // 5, 213),
        "tier2_yeast_tetrads": (len(train), 448),
        "tier2_wang_corners": (len(ws) // 5, 46),
        "tier2_wang_tetrads": (len(wt), 40),
        "tier2_yang_corners": (len(qs) // 5, 76),
        "tier2_yang_binary": (qt.Z.notna().sum(), 74),
        "tier2_yang_quantitative": (len(qt), 1026),
        "tier2_trap_corners": (len(ts) // 5, len(active) * 2),
        "tier2_trap_paired_receptors": (n_trap, len(active)),
        "tier2_trap_crossed": (n_cross, len(planned)),
    }
