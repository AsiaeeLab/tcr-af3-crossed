"""Crossed-panel geometry and held-out orientation analysis.

Mean-feature ridge fits use train-only RMS. For probability pooling the inner
validation loss and outer predictions both average orientation probabilities
over all 625 combinations of the four held-out corners' samples. A shared
sample bank identifies the same biological corner throughout the panel.
"""

import argparse
import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from .adjudicate import (
    BASELINE_COLS,
    BASELINE_SEQ_CROSS_COLS,
    LOCAL_GEOM_COLS,
    _peptide_motif_clusters,
)
from .four_corner import contrasts_at
from .config import get_paths
from .post_gpu_io import Job, extract_job
from .tetrad_stats import B27_GRID, _odd_scale_fit


def extract_k10(paths):
    directory = paths.af3_runs_dir / "arm_b_wang_k10" / "out"
    jobs = pd.read_csv(paths.stage3_dir / "arm_b1_wang_corner_features.csv")
    frames = []
    for name in jobs.job_name:
        job = Job(directory / name)
        samples = job.samples()
        if not samples:
            raise ValueError(f"Incomplete AF3 output for {name}")
        frames.append(extract_job(job, samples))
    samples = pd.concat(frames, ignore_index=True)
    historical = pd.read_csv(paths.precomputed_af3_dir / "b27_diffusion_features.csv")
    cols = BASELINE_COLS + LOCAL_GEOM_COLS
    keys = ["job_name", "sample"]
    np.testing.assert_allclose(
        samples.set_index(keys).sort_index()[cols],
        historical.set_index(keys).sort_index()[cols],
        atol=1e-9,
    )
    samples.to_csv(paths.v2_dir / "tier2_k10_corners_5samples_v2.csv", index=False)


def separation(x, z):
    """Complete and quasi separation of an odd (no-intercept) logistic model."""
    import warnings
    from scipy.optimize import OptimizeWarning

    x = np.asarray(x, dtype=float)
    u = x / _odd_scale_fit(x) * (2 * np.asarray(z)[:, None] - 1)
    d = u.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        opts = {"threads": 1}
        lp = linprog(
            np.zeros(d),
            A_ub=-u,
            b_ub=-np.ones(len(u)),
            bounds=(None, None),
            method="highs",
            options=opts,
        )
        if lp.status not in (0, 2):
            # Degenerate structural columns can make the unbounded feasibility
            # formulation numerically inconclusive. A bounded maximum margin is
            # positive exactly when a strict separator exists.
            margin = linprog(
                np.r_[np.zeros(d), -1.0],
                A_ub=np.column_stack([-u, np.ones(len(u))]),
                b_ub=np.zeros(len(u)),
                bounds=[(-1, 1)] * d + [(0, None)],
                method="highs-ipm",
                options=opts,
            )
            if not margin.success:
                raise ArithmeticError(margin.message)
            complete = margin.x[-1] > 1e-9
        else:
            complete = lp.success
        quasi = False
        if not complete:
            lp2 = linprog(
                -u.sum(axis=0),
                A_ub=-u,
                b_ub=np.zeros(len(u)),
                bounds=(-1, 1),
                method="highs",
                options=opts,
            )
            if not lp2.success:
                lp2 = linprog(
                    -u.sum(axis=0),
                    A_ub=-u,
                    b_ub=np.zeros(len(u)),
                    bounds=(-1, 1),
                    method="highs-ipm",
                    options=opts,
                )
            if not lp2.success:
                raise ArithmeticError(lp2.message)
            quasi = -lp2.fun > 1e-7
    return dict(
        is_separable=complete,
        quasi_separable=quasi,
        feature_rank=np.linalg.matrix_rank(u),
        zero_variance_columns=int((np.ptp(x, axis=0) < 1e-12).sum()),
    )


def ridge_path(x, z, penalties=B27_GRID):
    """Batched exact odd-logistic ridge paths, one training-only RMS per column.

    x is model x tetrad x feature. Warm-start Newton on successively weaker
    penalties, using the same summed loss and single-class augmentation as v1.
    """
    scale = np.sqrt(np.mean(x * x, axis=1))
    scale[scale <= 1e-12] = 1
    a = x / scale[:, None, :] * (2 * z[None, :, None] - 1)
    b = np.zeros_like(scale)
    eye = np.eye(x.shape[-1])
    grid = []
    for c in penalties:
        penalty = 1 / (c * (2 if np.unique(z).size == 1 else 1))
        for _ in range(60):
            eta = (a @ b[:, :, None])[:, :, 0]
            wrong = expit(-eta)
            grad = penalty * b - (a.transpose(0, 2, 1) @ wrong[:, :, None])[:, :, 0]
            hes = (
                a.transpose(0, 2, 1) @ (a * (wrong * (1 - wrong))[:, :, None])
                + penalty * eye
            )
            step = np.linalg.solve(hes, grad[:, :, None])[:, :, 0]
            if np.max(np.abs(grad)) < 2e-9:
                break
            # Backtrack only the affected models, including highly collinear draws.
            old = np.logaddexp(0, -eta).sum(axis=1) + penalty * (b * b).sum(axis=1) / 2
            for _ in range(32):
                nxt = b - step
                dev = (
                    np.logaddexp(0, -(a @ nxt[:, :, None])[:, :, 0]).sum(axis=1)
                    + penalty * (nxt * nxt).sum(axis=1) / 2
                )
                bad = dev > old + 1e-13
                if not bad.any():
                    break
                step[bad] *= 0.5
            b -= step
        else:
            raise ArithmeticError("Ridge Newton path failed to converge")
        grid.append(b.copy() / scale)
    return np.stack(grid, axis=1)


SEQ = BASELINE_SEQ_CROSS_COLS
LOCAL3 = [
    "n_hbond_respairs_da35_strict",
    "n_sc_nonpolar_respairs_cc45",
    "p4_p8_contact_frac",
]
LEGACY3 = ["n_hbonds_35_tot", "n_hydrophobic_cc_45", "p4_p8_contacted_frac"]
GLOBAL3 = ["af3_iptm", "af3_ptm", "af3_ranking_score"]
MODELS = {
    "seq3": SEQ,
    "local3": LOCAL3,
    "local3_legacy": LEGACY3,
    "global3": GLOBAL3,
    "seq+local3": SEQ + LOCAL3,
    "seq+global3": SEQ + GLOBAL3,
    "seq+F": SEQ + LOCAL_GEOM_COLS,
    "B": BASELINE_COLS,
    "B+F": BASELINE_COLS + LOCAL_GEOM_COLS,
}
CLIP = 1e-6


def corner_array(samples, t, cols):
    """Use explicit corner IDs or a receptor/peptide lookup for other panels."""
    if all(c in t for c in ["job11", "job22", "job12", "job21"]):
        jobs = t[["job11", "job22", "job12", "job21"]].to_numpy()
    else:
        lookup = None
        if {"receptor", "peptide"}.issubset(samples):
            table = samples[["receptor", "peptide", "job_name"]].drop_duplicates()
            lookup = table.set_index(
                ["receptor", "peptide"], verify_integrity=True
            ).job_name

        def key(r, p):
            return (
                lookup[r, p]
                if lookup is not None
                else "w_" + r.lower().replace(".", "_") + "_" + p.lower()
            )

        jobs = np.array(
            [
                [key(r.r1, r.p1), key(r.r2, r.p2), key(r.r1, r.p2), key(r.r2, r.p1)]
                for r in t.itertuples()
            ]
        )
    index = pd.Index(sorted(samples.job_name.unique()))
    idx = index.get_indexer(jobs.ravel()).reshape(jobs.shape)
    if (idx < 0).any():
        raise ValueError("Tetrad refers to an unknown corner")
    indexed = samples.set_index(["job_name", "sample"], verify_integrity=True)
    vals = (
        indexed.loc[pd.MultiIndex.from_product([index, range(5)]), cols]
        .to_numpy()
        .reshape(len(index), 5, -1)
    )
    if not np.isfinite(vals).all():
        raise ValueError("Missing or nonfinite structural features")

    def selector(col, flag):
        sub = samples[samples[col] == flag].set_index("job_name", verify_integrity=True)
        return sub.loc[index, "sample"].to_numpy()

    top = selector("rank", 0)
    medoid = selector("is_medoid", 1)
    mean = vals.mean(axis=1)
    # Do not perturb sample-invariant covariates by floating-point averaging.
    fixed = np.ptp(vals, axis=1) == 0
    mean[fixed] = vals[:, 0, :][fixed]
    return (
        idx,
        vals,
        {
            "top": vals[np.arange(len(index)), top],
            "mean5": mean,
            "medoid": vals[np.arange(len(index)), medoid],
        },
    )


def panel_arrays(samples, t, cols):
    idx, bank, selections = corner_array(samples, t, cols)
    sequences = None
    if {"cdr3b_seq", "pep_seq"}.issubset(samples):
        sequences = (
            samples[["job_name", "cdr3b_seq", "pep_seq"]]
            .drop_duplicates()
            .set_index("job_name", verify_integrity=True)
            .sort_index()
            .to_numpy()
        )
    contrasts = {
        name: contrasts_at(corners, idx, cols, 5 if name == "mean5" else 1, sequences)
        for name, corners in selections.items()
    }
    return idx, bank, selections, contrasts


def make_folds(t, scheme, motifs, anchor=None, allow_empty=False, nested_motif=True):
    receptors = [frozenset(v) for v in zip(t.r1, t.r2)]
    peptides = [frozenset((motifs[a], motifs[b])) for a, b in zip(t.p1, t.p2)]
    partners = [tuple(sorted(r)) for r in receptors]
    if scheme == "motif":
        keys = [tuple(sorted(g)) for g in peptides]
    elif scheme == "partner":
        if anchor is None or any(anchor not in r for r in receptors):
            raise ValueError("Partner transfer requires a shared receptor")
        keys = [tuple(sorted(r - {anchor})) for r in receptors]
    elif scheme == "both":
        keys = list(zip(partners, [tuple(sorted(g)) for g in peptides]))
    elif scheme == "receptor":
        keys = partners
    else:
        raise ValueError(scheme)
    # Keep every validation tetrad in one block. Group motif IDs deterministically
    # to limit the inner path count. Training excludes BOTH validation buckets.
    if scheme == "motif" and nested_motif:
        bucket = {m: i % 4 for i, m in enumerate(sorted(set(motifs.values())))}
        inner_keys = [tuple(sorted({bucket[m] for m in pair})) for pair in peptides]
    else:
        inner_keys = keys if scheme == "both" else partners
    for key in sorted(set(keys)):
        te = np.array([i for i, k in enumerate(keys) if k == key])
        test_r = receptors[te[0]]
        test_p = peptides[te[0]]

        def eligible(i, r, p):
            if scheme == "partner":
                return receptors[i].isdisjoint(r - {anchor})
            if scheme == "motif":
                return peptides[i].isdisjoint(p)
            if scheme == "receptor":
                return receptors[i].isdisjoint(r)
            return receptors[i].isdisjoint(r) and peptides[i].isdisjoint(p)

        tr = np.array(
            [i for i in range(len(t)) if eligible(i, test_r, test_p)], dtype=int
        )
        if not len(tr) and not allow_empty:
            raise ValueError(f"Empty outer training fold {key}")
        inner = []
        groups = inner_keys
        for label in sorted({groups[i] for i in tr}):
            va = np.array([i for i in tr if groups[i] == label])
            if scheme == "motif" and nested_motif:
                held = set(label)
                train = np.array(
                    [i for i in tr if held.isdisjoint(groups[i])], dtype=int
                )
                if not len(train):
                    # Sparse panels may still support an exact motif-pair holdout
                    # inside a bucket with no complement. Recover those cases.
                    for pair in sorted({keys[i] for i in va}):
                        it = np.array(
                            [i for i in tr if peptides[i].isdisjoint(pair)], dtype=int
                        )
                        if len(it):
                            iv = np.array([i for i in va if keys[i] == pair])
                            inner.append((f"motifs {pair}", it, iv))
            elif scheme in {"both", "receptor"}:
                train = np.array(
                    [i for i in tr if eligible(i, receptors[va[0]], peptides[va[0]])],
                    dtype=int,
                )
            else:
                train = np.array([i for i in tr if groups[i] != label], dtype=int)
            if len(train):
                inner.append((str(label), train, va))
        yield str(key), tr, te, inner


def pool_probability(samples, corner_ids, columns, weights):
    """Marginalize a single set of coefficients for each model."""
    return pool_path(samples, corner_ids, columns, weights[:, None, :])[:, :, 0]


def pool_path(samples, ids, features, path, offset=None):
    """Evaluate the ridge grid together, bounding memory by one tetrad."""
    scores = np.einsum("jsmd,mkd->mjsk", samples[:, :, features], path)
    values = []
    for i, (a, b, c, d) in enumerate(ids):
        plus = (scores[:, a, :, None] + scores[:, b, None, :]).reshape(
            len(path), 25, -1
        )
        minus = (scores[:, c, :, None] + scores[:, d, None, :]).reshape(
            len(path), 25, -1
        )
        logits = plus[:, :, None] - minus[:, None, :]
        if offset is not None:
            logits += offset[:, i, None, None, :]
        values.append(expit(logits).mean(axis=(1, 2)))
    return np.stack(values, axis=1)


def fit_batch(
    x,
    z,
    features,
    folds,
    model_names,
    diagnostics,
    tag,
    sample_bank,
    ids,
    cols,
    allow_missing=False,
):
    """Tune and score a batch of equal-dimensional models; retain all eligible folds."""
    data = x[:, features].transpose(1, 0, 2)
    if sample_bank is not None:
        # Compute within-job deviations before averaging, so fixed columns are exact zero.
        deviations = sample_bank - sample_bank[:, :1]
        sample_bank = deviations - deviations.mean(axis=1, keepdims=True)
        varies = np.any(deviations != 0, axis=(0, 1))[features].any(axis=1)

    def probabilities(indices, path, pool=False):
        # Repeating a constant probability 625 times must preserve its exact rank.
        logits = data[:, indices] @ path.transpose(0, 2, 1)
        result = expit(logits)
        if pool and varies.any():
            result[varies] = pool_path(
                sample_bank,
                ids[indices],
                features[varies],
                path[varies],
                logits[varies],
            )
        return result

    pred = np.full((len(features), len(z)), np.nan)
    pooled = np.full_like(pred, np.nan)
    cache = {}

    def fit(tr):
        k = tuple(tr)
        if k not in cache:
            a = data[:, tr, :]
            cache[k] = (ridge_path(a, z[tr]), [separation(v, z[tr]) for v in a])
        return cache[k]

    for fold, tr, te, inner in folds:
        loss = np.zeros((len(features), len(B27_GRID)))
        pooled_loss = np.zeros_like(loss)
        validation = []
        for label, it, iv in inner:
            path, diag = fit(it)
            vp = probabilities(iv, path)
            clipped = np.clip(vp, CLIP, 1 - CLIP)
            loss -= np.log(np.where(z[iv, None], clipped, 1 - clipped)).sum(axis=1)
            pp = None
            if sample_bank is not None:
                pp = probabilities(iv, path, pool=True)
                pc = np.clip(pp, CLIP, 1 - CLIP)
                pooled_loss -= np.log(np.where(z[iv, None], pc, 1 - pc)).sum(axis=1)
            validation.append((label, it, iv, diag, vp, pp))
        # Prespecified common C=1 fallback for unsupported strict inner designs.
        choice = (
            loss.argmin(axis=1)
            if inner
            else np.full(len(features), B27_GRID.index(1.0))
        )
        path, diag = fit(tr)
        k = np.arange(len(features))
        coef = path[k, choice]
        raw = probabilities(te, coef[:, None, :])[:, :, 0]
        pred[:, te] = np.clip(raw, CLIP, 1 - CLIP)
        conventions = [(tag["selection"], choice, raw)]
        if sample_bank is not None:
            pool_choice = pooled_loss.argmin(axis=1) if inner else choice
            raw_pool = probabilities(te, path[k, pool_choice, None, :], pool=True)[
                :, :, 0
            ]
            pooled[:, te] = np.clip(raw_pool, CLIP, 1 - CLIP)
            conventions.append(("probability625", pool_choice, raw_pool))
        validation.append(("outer", tr, te, diag, None, None))
        for label, it, iv, ds, vp, pp in validation:
            for convention, selected, outer_prob in conventions:
                prob_grid = pp if convention == "probability625" else vp
                pv = outer_prob if vp is None else prob_grid[k, :, selected]
                for j, name in enumerate(model_names):
                    diagnostics.append(
                        dict(
                            scheme=tag["scheme"],
                            selection=convention,
                            fold=fold,
                            stage="outer" if vp is None else "inner",
                            validation_block=label,
                            model=name,
                            n_train=len(it),
                            n_valid=len(iv),
                            inner_coverage=sum(len(v) for _, _, v in inner) / len(tr),
                            features="|".join(cols[i] for i in features[j]),
                            C=B27_GRID[selected[j]],
                            beta_raw=json.dumps(path[j, selected[j]].tolist())
                            if vp is None and name == "seq3"
                            else "",
                            probability_clip_count=int(
                                np.count_nonzero((pv[j] < CLIP) | (pv[j] > 1 - CLIP))
                            ),
                            **ds[j],
                        )
                    )
    if not allow_missing and not np.isfinite(pred).all():
        raise ValueError("Incomplete OOF predictions")
    return pred, pooled


def vertex_weights(t, motifs, n=1999):
    rng = np.random.default_rng(2026)

    def factors(left, right):
        cols = np.column_stack([left, right])
        unique, ix = np.unique(cols, return_inverse=True)
        i, j = ix.reshape(-1, 2).T
        draws = rng.exponential(size=(n, len(unique)))
        # A shared anchor cancels in normalized weights. A motif that occurs at
        # both ends of a tetrad is one resampled vertex.
        return draws[:, i] * np.where(i == j, 1.0, draws[:, j])

    wr = factors(t.r1, t.r2)
    wp = factors(t.p1.map(motifs), t.p2.map(motifs))
    return wr * wp, wp


def fold_membership(train, test):
    """Hash the UTF-8 JSON array of sorted, zero-based cohort row IDs (no spaces)."""
    row = {}
    for label, indices in (("train", train), ("test", test)):
        encoded = json.dumps(sorted(map(int, indices)), separators=(",", ":")).encode()
        row[f"n_{label}_tetrads"] = len(indices)
        row[f"{label}_tetrads_sha12"] = hashlib.sha256(encoded).hexdigest()[:12]
    return row


def analyze_panel(
    samples,
    t,
    out,
    panel="k10",
    anchor="19.2C5",
    motifs=None,
    schemes=("motif", "partner"),
):
    if motifs is None:
        motifs = _peptide_motif_clusters(sorted(set(t.p1) | set(t.p2)))
    cols = list(dict.fromkeys(sum(MODELS.values(), [])))
    ix, bank, _, contrasts = panel_arrays(samples, t, cols)
    if not t.Z.isin([0, 1]).all():
        raise ValueError("Binary orientation analysis requires Z=0/1")
    z = t.Z.to_numpy(dtype=int)
    subsets = {
        "F3_" + "_".join(map(str, c)): [LOCAL_GEOM_COLS[i] for i in c]
        for c in combinations(range(len(LOCAL_GEOM_COLS)), 3)
    }
    by_dim = {}
    for name, features in {**MODELS, **subsets}.items():
        by_dim.setdefault(len(features), []).append(
            (name, [cols.index(c) for c in features])
        )
    diag, contrast, sweep, pooling = [], [], [], []
    weights = vertex_weights(t, motifs)
    for job, g in samples.groupby("job_name"):
        pairs = [set(tuple(v) for v in json.loads(s)) for s in g.contact_pairs]
        union = set.union(*pairs)
        top = g[g["rank"] == 0].iloc[0]
        med = g[g.is_medoid == 1].iloc[0]
        ta, ma = [
            set(tuple(v) for v in json.loads(row.contact_pairs)) for row in (top, med)
        ]
        pooling.append(
            dict(
                record="corner",
                job_name=job,
                occupancy_mean=np.mean([sum(p in q for q in pairs) / 5 for p in union])
                if union
                else 0,
                contact_occupancy=json.dumps(
                    [list(p) + [sum(p in q for q in pairs) / 5] for p in sorted(union)]
                ),
                unique_contact_pairs=len(union),
                persistent_contact_pairs=len(set.intersection(*pairs)),
                top_sample=top["sample"],
                medoid_sample=med["sample"],
                different_sample=top["sample"] != med["sample"],
                top_medoid_jaccard_disagreement=1 - len(ta & ma) / len(ta | ma)
                if ta | ma
                else 0,
            )
        )
    for scheme in schemes:
        folds = list(make_folds(t, scheme, motifs, anchor, nested_motif=panel != "k10"))

        def fold_vertices(ix):
            sub = t.iloc[ix]
            return [
                set(sub.r1) | set(sub.r2),
                set(sub.p1) | set(sub.p2),
                set(sub.p1.map(motifs)) | set(sub.p2.map(motifs)),
                {
                    (r, p)
                    for a in sub.itertuples()
                    for r in (a.r1, a.r2)
                    for p in (a.p1, a.p2)
                },
            ]

        for fold, tr, te, inner in folds:
            for label, train, valid in [("outer", tr, te), *inner]:
                overlaps = [
                    len(a & b)
                    for a, b in zip(fold_vertices(train), fold_vertices(valid))
                ]
                pooling.append(
                    dict(
                        record="fold",
                        scheme=scheme,
                        fold=fold,
                        validation_block=label,
                        **fold_membership(train, valid),
                        receptor_overlap=overlaps[0],
                        peptide_overlap=overlaps[1],
                        motif_overlap=overlaps[2],
                        corner_overlap=overlaps[3],
                    )
                )
        top_predictions = {}
        for selection, x in contrasts.items():
            bits = {}
            for entries in by_dim.values():
                for start in range(0, len(entries), 32):
                    batch = entries[start : start + 32]
                    names = [k for k, _ in batch]
                    features = np.array([f for _, f in batch])
                    pred, pool = fit_batch(
                        x,
                        z,
                        features,
                        folds,
                        names,
                        diag,
                        dict(scheme=scheme, selection=selection),
                        bank if selection == "mean5" else None,
                        ix,
                        cols,
                    )
                    conventions = [(selection, pred)]
                    if selection == "mean5":
                        conventions.append(("probability625", pool))
                    for convention, probs in conventions:
                        for name, p, columns in zip(names, probs, features):
                            b = 1 + np.log2(np.where(z, p, 1 - p))
                            row = dict(
                                selection=convention,
                                scheme=scheme,
                                model=name,
                                bits=b.mean(),
                                n=len(t),
                                accuracy=np.mean((p >= 0.5) == z),
                                brier=np.mean((p - z) ** 2),
                                sym_auroc=roc_auc_score(
                                    np.r_[z, 1 - z], np.r_[p, 1 - p]
                                ),
                            )
                            if name in subsets:
                                sweep.append(
                                    dict(
                                        **row,
                                        features="|".join(cols[k] for k in columns),
                                    )
                                )
                            else:
                                bits[convention, name] = b
                                if convention == "top":
                                    top_predictions[name] = p.copy()
                                if convention == "medoid":
                                    row["top_medoid_orientation_disagreements"] = sum(
                                        (top_predictions[name] >= 0.5) != (p >= 0.5)
                                    )
                                pooling.append(dict(record="model", **row))
                                for i, pr in enumerate(p):
                                    pooling.append(
                                        dict(
                                            record="oof",
                                            selection=convention,
                                            scheme=scheme,
                                            model=name,
                                            tetrad=i,
                                            p=pr,
                                            Z=z[i],
                                            r1=t.r1[i],
                                            r2=t.r2[i],
                                            p1=t.p1[i],
                                            p2=t.p2[i],
                                        )
                                    )
            for conv in sorted({k[0] for k in bits}):
                for full, base in [
                    ("seq+F", "seq3"),
                    ("B+F", "seq3"),
                    ("seq+local3", "seq3"),
                    ("seq+global3", "seq3"),
                    ("B+F", "B"),
                ]:
                    delta = bits[conv, full] - bits[conv, base]
                    row = dict(
                        scheme=scheme,
                        selection=conv,
                        full=full,
                        baseline=base,
                        n=len(delta),
                        contrast=(
                            "global-score regularization recovery"
                            if base == "B"
                            else "increment over sequence"
                        ),
                        delta_bits=delta.mean(),
                        equal_receptor_pair_bits=pd.Series(delta)
                        .groupby([t.r1, t.r2])
                        .mean()
                        .mean(),
                    )
                    for key, w in zip(["two_way", "motif_conditional"], weights):
                        row[key + "_lo"], row[key + "_hi"] = np.quantile(
                            w @ delta / w.sum(axis=1), [0.025, 0.975]
                        )
                    for label, left, right in (
                        ("receptor", t.r1, t.r2),
                        ("motif", t.p1.map(motifs), t.p2.map(motifs)),
                    ):
                        influence = {}
                        for vertex in sorted(set(left) | set(right)):
                            use = (left != vertex) & (right != vertex)
                            influence[str(vertex)] = (
                                float(delta[use].mean()) if use.any() else None
                            )
                        row["leave_one_" + label + "_out"] = json.dumps(
                            influence, sort_keys=True
                        )
                    contrast.append(row)
            print(scheme, selection, "complete", flush=True)
    splits = [
        dict(row, stage="outer" if row["validation_block"] == "outer" else "inner")
        for row in pooling
        if row["record"] == "fold"
    ]
    pd.DataFrame(diag).to_csv(
        out / f"tier2_{panel}_fold_fits.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    for suffix, records in [
        ("fold_diagnostics", splits),
        ("model_contrasts", contrast),
        ("364_subsets", sweep),
        ("sample_pooling", pooling),
    ]:
        frame = pd.DataFrame(records)
        for column in ("n_train_tetrads", "n_test_tetrads"):
            if column in frame:
                frame[column] = frame[column].astype("Int64")
        frame.to_csv(out / f"tier2_{panel}_{suffix}.csv", index=False)


def continuous_panel(
    samples,
    t,
    out,
    panel,
    response,
    motifs,
    schemes,
    anchor=None,
    checked_folds=None,
    models=None,
):
    """Predict signed four-corner assay contrasts (percentage points for CD69).

    Odd linear ridge uses training-only RMS and nested squared error. The exact
    625-sample mean prediction equals prediction on the mean for a linear head.
    """
    cols = list(dict.fromkeys(sum(MODELS.values(), [])))
    _, _, _, contrasts = panel_arrays(samples, t, cols)
    y = t[response].to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Missing quantitative assay contrast")
    if motifs is None:
        motifs = _peptide_motif_clusters(sorted(set(t.p1) | set(t.p2)))
    rows = []
    for scheme in schemes:
        folds = (
            checked_folds[scheme]
            if checked_folds is not None
            else list(make_folds(t, scheme, motifs, anchor))
        )
        for selection, contrast in contrasts.items():
            predictions = {"zero": np.zeros(len(y))}
            for name in models or MODELS:
                feature_names = MODELS[name]
                x = contrast[:, [cols.index(key) for key in feature_names]]
                pred = np.full(len(y), np.nan)

                from functools import lru_cache

                @lru_cache(maxsize=2048)
                def path(indices):
                    tr = np.asarray(indices)
                    scale = _odd_scale_fit(x[tr])
                    a = x[tr] / scale
                    values, axes = np.linalg.eigh(a.T @ a)
                    rhs = axes.T @ (a.T @ y[tr])
                    denominators = np.maximum(values[:, None], 0) + 1 / np.array(
                        B27_GRID
                    )
                    return (axes @ (rhs[:, None] / denominators)) / scale[:, None]

                for _, tr, te, inner in folds:
                    if not len(tr):
                        continue
                    loss = np.zeros(len(B27_GRID))
                    for _, it, iv in inner:
                        error = x[iv] @ path(tuple(it)) - y[iv, None]
                        loss += np.sum(error**2, axis=0)
                    choice = loss.argmin() if inner else B27_GRID.index(1.0)
                    pred[te] = x[te] @ path(tuple(tr))[:, choice]
                path.cache_clear()
                predictions[name] = pred
            weights = vertex_weights(t, motifs)
            for name, pred in predictions.items():
                ok = np.isfinite(pred)
                squared = (pred[ok] - y[ok]) ** 2
                improvement = (predictions["seq3"] - y) ** 2 - (pred - y) ** 2
                paired = np.isfinite(improvement)
                row = dict(
                    panel=panel,
                    scheme=scheme,
                    selection=selection,
                    model=name,
                    n=int(ok.sum()),
                    n_planned=len(t),
                    status="estimable"
                    if ok.all()
                    else "partial"
                    if ok.any()
                    else "no_disjoint_training_tetrads",
                    rmse=np.sqrt(squared.mean()) if ok.any() else np.nan,
                    mae=np.abs(pred[ok] - y[ok]).mean() if ok.any() else np.nan,
                    mse_reduction_vs_seq=improvement[paired].mean()
                    if paired.any()
                    else np.nan,
                )
                for key, w in zip(("two_way", "motif_conditional"), weights):
                    if paired.any():
                        w = w[:, paired]
                        row[key + "_lo"], row[key + "_hi"] = np.quantile(
                            w @ improvement[paired] / w.sum(axis=1), [0.025, 0.975]
                        )
                rows.append(dict(record="model", **row))
                rows.extend(
                    dict(
                        record="oof",
                        panel=panel,
                        scheme=scheme,
                        selection=selection,
                        model=name,
                        tetrad=i,
                        observed=y[i],
                        predicted=pr,
                        r1=t.r1.iloc[i],
                        r2=t.r2.iloc[i],
                        p1=t.p1.iloc[i],
                        p2=t.p2.iloc[i],
                    )
                    for i, pr in enumerate(pred)
                )
    pd.DataFrame(rows).to_csv(out / f"tier2_{panel}_continuous_oof.csv", index=False)


if __name__ == "__main__":
    from pathlib import Path

    paths = get_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-k10", action="store_true")
    parser.add_argument(
        "--samples",
        type=Path,
        default=paths.v2_dir / "tier2_k10_corners_5samples_v2.csv",
    )
    parser.add_argument(
        "--tetrads", type=Path, default=paths.stage3_dir / "arm_b1_wang_tetrads.csv"
    )
    parser.add_argument("--panel", default="k10")
    parser.add_argument("--anchor", default="19.2C5")
    parser.add_argument(
        "--schemes", nargs="+", choices=["motif", "partner", "both", "receptor"]
    )
    parser.add_argument(
        "--response",
        help="Column with a signed quantitative assay contrast in place of binary Z",
    )
    parser.add_argument(
        "--motifs", type=Path, help="Preassigned full-library peptide,motif CSV"
    )
    args = parser.parse_args()
    if args.extract_k10:
        extract_k10(paths)
    cmap = (
        pd.read_csv(args.motifs).set_index("peptide").motif.to_dict()
        if args.motifs
        else None
    )
    if args.panel == "yeast_v2" and cmap is None:
        parser.error("Use the full-library motif map for the yeast_v2 panel")
    schemes = args.schemes or {
        "k10": ["motif", "partner"],
        "trap_a0201": ["receptor"],
    }.get(args.panel, ["both"])
    samples = pd.read_csv(args.samples, float_precision="round_trip")
    tetrads = pd.read_csv(args.tetrads)
    if args.response:
        continuous_panel(
            samples,
            tetrads,
            paths.v2_dir,
            args.panel,
            args.response,
            cmap,
            schemes,
            args.anchor,
        )
    else:
        analyze_panel(
            samples, tetrads, paths.v2_dir, args.panel, args.anchor, cmap, schemes
        )
