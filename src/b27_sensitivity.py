"""B27 diffusion-sample and regularization sensitivity on a fixed set of outer tetrads."""

from itertools import combinations, product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

if __package__:
    from .tetrad_stats import B27_GRID, _fit_odd_cond_logit, predict_odd_cond_logit
else:
    from tetrad_stats import B27_GRID, _fit_odd_cond_logit, predict_odd_cond_logit


def contrasts(corners, t):
    def values(i, j):
        jobs = (
            "w_"
            + t["r" + i].str.lower().str.replace(".", "_", regex=False)
            + "_"
            + t["p" + j].str.lower()
        )
        return corners.loc[jobs].reset_index(drop=True)

    return values("1", "1") + values("2", "2") - values("1", "2") - values("2", "1")


def exact_gains(diff, block, keys):
    sums = np.bincount(block, weights=diff)
    counts = np.bincount(block)
    observed = sums.sum()
    rng = np.random.default_rng(2026)
    draws = rng.integers(len(keys), size=(2000, len(keys)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    signs = np.array(list(product([-1, 1], repeat=len(keys))))
    motifs = np.array(list(product([-1, 1], repeat=1 + max(max(k) for k in keys))))
    coherent = np.unique(
        np.column_stack([motifs[:, a] * motifs[:, b] for a, b in keys]), axis=0
    )
    return dict(
        delta=diff.mean(),
        ci_low=np.quantile(boot, 0.025),
        ci_high=np.quantile(boot, 0.975),
        p_block=np.mean(signs @ sums >= observed - 1e-12),
        p_motif=np.mean(coherent @ sums >= observed - 1e-12),
        motif_patterns=len(coherent),
    )


def analyze_samples(samples, t, cmap, base, seq, local, fitter=None):
    """Fit all configurations on identical held-out predictions. fitter is for historical replay."""
    samples = samples.set_index("job_name")
    columns = base + local + ["interface_iptm"]
    if samples[columns].isna().any().any():
        raise ValueError("Missing sample feature")
    if (
        not samples.groupby(level=0)["sample"]
        .apply(lambda x: sorted(x) == list(range(5)))
        .all()
    ):
        raise ValueError("Incomplete five-sample corner")
    top = samples[samples.top_ranked][columns]
    mean = samples.groupby(level=0)[columns].mean()
    # Chemistry is identical across samples by construction.
    mean[seq] = top[seq]
    z = t.Z.to_numpy()
    fold = [tuple(sorted((cmap[a], cmap[b]))) for a, b in zip(t.p1, t.p2)]
    keys = sorted(set(fold))
    block = np.array([keys.index(k) for k in fold])
    partners = (t.r1 + "|" + t.r2).to_numpy()
    corner_sets = [
        {
            (r, p)
            for i in np.flatnonzero(block == j)
            for r in [t.r1[i], t.r2[i]]
            for p in [t.p1[i], t.p2[i]]
        }
        for j in range(len(keys))
    ]
    out = dict(
        shared_block_pairs=sum(bool(a & b) for a, b in combinations(corner_sets, 2)),
        contact_by_sample=[],
        models=[],
        univariate=[],
        gains=[],
        folds=[],
        probabilities=[],
    )
    for sample, g in samples.groupby("sample"):
        vals = contrasts(g[["n_contacts_45_b"]], t).iloc[:, 0]
        out["contact_by_sample"].append(int(((2 * z - 1) * vals > 0).sum()))
    model_cols = {
        "B": base,
        "seq": seq,
        "B+F": base + local,
        "hydro": ["seq_hydro_prod"],
        "AF3": [c for c in base if c not in seq],
    }
    for selection, corners in [("top", top), ("mean5", mean)]:
        x = contrasts(corners, t)
        for col in columns:
            vals = x[col].to_numpy()
            # Integer contact and residue-pair means live on a lattice of fifths.
            if col.startswith(("n_", "p4_p8_res_contact_count")):
                vals = np.round(5 * vals) / 5
            signed = (2 * z - 1) * vals
            direction = -1 if col == "p4_p8_mean_min_dist" else 1
            auc = roc_auc_score(np.r_[z, 1 - z], direction * np.r_[vals, -vals])
            out["univariate"].append(
                dict(
                    selection=selection,
                    feature=col,
                    sym_auc=auc,
                    correct=int((direction * signed > 0).sum()),
                    signed_mean=signed.mean(),
                    signed_median=np.median(signed),
                )
            )
        scores = {}
        for name, cols in model_cols.items():
            prob = np.empty(len(t))
            for j, key in enumerate(keys):
                train = np.array([set(key).isdisjoint(k) for k in fold])
                test = block == j
                train_x = x.loc[train, cols].to_numpy()
                if fitter is None:
                    clf, scale = _fit_odd_cond_logit(
                        train_x,
                        z[train],
                        B27_GRID,
                        partners[train],
                        tol=1e-10,
                        solver="newton-cholesky",
                    )
                else:
                    clf, scale = fitter(train_x, z[train])
                prob[test] = predict_odd_cond_logit(
                    clf, scale, x.loc[test, cols].to_numpy()
                )
                out["folds"].append(
                    dict(
                        selection=selection,
                        model=name,
                        block=j,
                        motifs=list(key),
                        n_train=int(train.sum()),
                        n_test=int(test.sum()),
                        C=clf.C,
                    )
                )
            scores[name] = 1 + np.log2(np.where(z, prob, 1 - prob))
            out["models"].append(
                dict(
                    selection=selection,
                    model=name,
                    bits=scores[name].mean(),
                    canonical_auc=roc_auc_score(z, prob),
                    sym_auc=roc_auc_score(np.r_[z, 1 - z], np.r_[prob, 1 - prob]),
                    correct=int(((prob >= 0.5) == z).sum()),
                )
            )
            out["probabilities"].extend(
                dict(
                    selection=selection,
                    model=name,
                    tetrad=i,
                    block=int(block[i]),
                    z=int(z[i]),
                    p=v,
                )
                for i, v in enumerate(prob)
            )
        for name in ["seq", "B"]:
            out["gains"].append(
                dict(
                    selection=selection,
                    baseline=name,
                    **exact_gains(scores["B+F"] - scores[name], block, keys),
                )
            )
    return out


def sample_summary(sample_path, out_dir, tetrads, clusters, base, seq, local):
    samples = pd.read_csv(sample_path, float_precision="round_trip")
    columns = base + local
    top = samples.loc[samples.top_ranked].set_index("job_name")[columns]
    np.testing.assert_allclose(
        contrasts(top, tetrads).to_numpy(),
        tetrads[["c_" + c for c in columns]].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
        err_msg="B27 sample cache disagrees with top-ranked features",
    )
    result = analyze_samples(samples, tetrads, clusters, base, seq, local)
    for key in ["folds", "probabilities", "univariate", "models", "gains"]:
        pd.DataFrame(result[key]).to_csv(out_dir / f"b27_{key}.csv", index=False)
    return {k: v for k, v in result.items() if k not in ["probabilities", "folds"]}
