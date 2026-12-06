"""Edge-deletion prediction and dependence sensitivities for the IMMREP23 graph."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def edge_deletion_r2(edges, metrics):
    left = pd.factorize([r for r, _ in edges])[0]
    right = pd.factorize([p for _, p in edges])[0] + left.max() + 1
    a = np.zeros((len(edges), right.max() + 1))
    a[np.arange(len(a)), left] = 1
    a[np.arange(len(a)), right] = 1
    gram_inv = np.linalg.pinv(a.T @ a, hermitian=True)
    leverage = gram_inv[left, left] + gram_inv[right, right] + 2 * gram_inv[left, right]
    keep = leverage < 1 - 1e-8  # Deleting a bridge makes its prediction unidentifiable.
    scores = np.column_stack(list(metrics.values()))
    resid = scores - a @ (gram_inv @ (a.T @ scores))
    press = resid[keep] / (1 - leverage[keep, None])
    r2 = 1 - (press**2).sum(axis=0) / (
        (scores[keep] - scores[keep].mean(axis=0)) ** 2
    ).sum(axis=0)
    return dict(n_edges=int(keep.sum()), r2=dict(zip(metrics, r2)))


def repertoire_check(tdf, prob):
    z = tdf.Z.to_numpy()
    correct = (2 * z - 1) * tdf.c_pdockq2 > 0
    per_hla = (
        pd.DataFrame({"correct": correct, "mhc": tdf.mhc})
        .groupby("mhc")
        .correct.agg(["sum", "size", "mean"])
    )
    keys, groups = np.unique(tdf.mhc, return_inverse=True)
    obs = np.log2(np.where(z, prob, 1 - prob)).mean()
    null = []
    for flips in product([False, True], repeat=len(keys)):
        p = np.where(np.array(flips)[groups], 1 - prob, prob)
        null.append(np.log2(np.where(z, p, 1 - p)).mean())
    return dict(
        auroc_oof_canonical=roc_auc_score(z, prob),
        auroc_oof_symmetrized=roc_auc_score(np.r_[z, 1 - z], np.r_[prob, 1 - prob]),
        n_correct=int(((prob >= 0.5) == z).sum()),
        n_hla_components=len(keys),
        p_hla_exact=float(np.mean(np.array(null) >= obs - 1e-12)),
        pdockq2_by_hla=per_hla.to_dict("index"),
        equal_peptide_pair_accuracy=correct.groupby([tdf.p1, tdf.p2]).mean().mean(),
    )
