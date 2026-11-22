"""Statistical estimators for crossed 2x2 tetrad models: zero-leakage two-way cross-fitting,
bits-per-tetrad information gain (Delta_geom), cluster bootstrap CIs, and sign-flip permutations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class TetradContrastEval:
    n_tetrads: int
    delta_geom_bits: float
    ci95_low: float
    ci95_high: float
    perm_p_value: float
    bits_baseline: float
    bits_full: float
    acc_baseline: float
    acc_full: float
    auc_baseline: float
    auc_full: float
    placebo_delta_bits: float


def _odd_scale_fit(X: np.ndarray) -> np.ndarray:
    """Scale features by RMS without centering so C(-x) = -C(x) odd symmetry holds."""
    rms = np.sqrt(np.mean(X ** 2, axis=0))
    return np.where(rms > 1e-12, rms, 1.0)


def _fit_odd_cond_logit(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    c_grid: Sequence[float] = (0.01, 0.05, 0.25, 1.0),
) -> tuple[LogisticRegression, np.ndarray]:
    """Fit L2-regularized conditional logistic regression without intercept via internal CV."""
    rms = _odd_scale_fit(X_tr)
    Xs = X_tr / rms
    if len(np.unique(y_tr)) < 2:
        Xs = np.vstack([Xs, -Xs])
        y_fit = np.concatenate([y_tr, 1 - y_tr])
    else:
        y_fit = y_tr

    best_c = c_grid[1]
    best_ll = -np.inf
    n = len(y_fit)
    if n >= 12:
        idx = np.arange(n)
        for c_val in c_grid:
            ll_sum = 0.0
            cnt = 0
            for fold in range(3):
                val_mask = ((idx * 3) // n) == fold
                tr_mask = ~val_mask
                if len(np.unique(y_fit[tr_mask])) < 2:
                    continue
                clf = LogisticRegression(fit_intercept=False, C=c_val, max_iter=1000)
                clf.fit(Xs[tr_mask], y_fit[tr_mask])
                p = np.clip(clf.predict_proba(Xs[val_mask])[:, 1], 1e-6, 1.0 - 1e-6)
                ll_sum += float(np.sum(y_fit[val_mask] * np.log(p) + (1 - y_fit[val_mask]) * np.log(1 - p)))
                cnt += int(val_mask.sum())
            if cnt > 0 and ll_sum / cnt > best_ll:
                best_ll = ll_sum / cnt
                best_c = c_val

    clf_final = LogisticRegression(fit_intercept=False, C=best_c, max_iter=1000)
    clf_final.fit(Xs, y_fit)
    return clf_final, rms


def predict_odd_cond_logit(clf: LogisticRegression, rms: np.ndarray, X: np.ndarray) -> np.ndarray:
    p = clf.predict_proba(X / rms)[:, 1]
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def _get_fold_indices(
    rc_test: tuple[int, ...],
    pc_test: tuple[int, ...],
    fold_keys: list[tuple[tuple[int, ...], tuple[int, ...]]],
    r_pair_ids: Sequence[tuple[str, str]],
    p_pair_ids: Sequence[tuple[str, str]],
    r_cluster_map: dict[str, int],
    p_cluster_map: dict[str, int],
    disjoint_mode: str,
) -> tuple[list[int], list[int]]:
    rc_set = set(rc_test)
    pc_set = set(pc_test)
    test_idx = [i for i, fk in enumerate(fold_keys) if fk == (rc_test, pc_test)]
    if disjoint_mode == "peptide":
        train_idx = [
            i for i, (_, (p1, p2)) in enumerate(zip(r_pair_ids, p_pair_ids))
            if p_cluster_map[p1] not in pc_set and p_cluster_map[p2] not in pc_set
        ]
    elif disjoint_mode == "both":
        train_idx = [
            i for i, ((r1, r2), (p1, p2)) in enumerate(zip(r_pair_ids, p_pair_ids))
            if r_cluster_map[r1] not in rc_set
            and r_cluster_map[r2] not in rc_set
            and p_cluster_map[p1] not in pc_set
            and p_cluster_map[p2] not in pc_set
        ]
        if len(train_idx) < 4:
            test_r_verts = {r for i in test_idx for r in r_pair_ids[i]}
            test_p_verts = {p for i in test_idx for p in p_pair_ids[i]}
            train_idx = [
                i for i, ((r1, r2), (p1, p2)) in enumerate(zip(r_pair_ids, p_pair_ids))
                if r1 not in test_r_verts and r2 not in test_r_verts
                and p1 not in test_p_verts and p2 not in test_p_verts
            ]
    else:
        raise ValueError(f"Unsupported disjoint_mode: {disjoint_mode}")

    assert len(train_idx) > 0, f"Empty training fold for ({rc_test}, {pc_test}) under mode={disjoint_mode}"
    tr_p_c = {p_cluster_map[p] for i in train_idx for p in p_pair_ids[i]}
    te_p_c = {p_cluster_map[p] for i in test_idx for p in p_pair_ids[i]}
    assert len(tr_p_c & te_p_c) == 0, "Peptide cluster leakage detected!"
    if disjoint_mode == "both":
        tr_r = {r for i in train_idx for r in r_pair_ids[i]}
        te_r = {r for i in test_idx for r in r_pair_ids[i]}
        assert len(tr_r & te_r) == 0, "Receptor vertex leakage detected!"
    return train_idx, test_idx


def two_way_disjoint_oof(
    X_base: np.ndarray,
    X_full: np.ndarray,
    Z: np.ndarray,
    r_pair_ids: Sequence[tuple[str, str]],
    p_pair_ids: Sequence[tuple[str, str]],
    r_cluster_map: dict[str, int],
    p_cluster_map: dict[str, int],
    n_perm: int = 2000,
    n_boot: int = 1000,
    seed: int = 2026,
    disjoint_mode: str = "both",
) -> TetradContrastEval:
    """Zero-leakage checkerboard cross-fitting for Delta_geom (bits/tetrad)."""
    n = len(Z)
    Z_arr = np.asarray(Z, dtype=int)
    p_oof_b = np.full(n, np.nan)
    p_oof_f = np.full(n, np.nan)

    fold_keys = []
    for (r1, r2), (p1, p2) in zip(r_pair_ids, p_pair_ids):
        rc = () if disjoint_mode == "peptide" else tuple(sorted((r_cluster_map[r1], r_cluster_map[r2])))
        pc = tuple(sorted((p_cluster_map[p1], p_cluster_map[p2])))
        fold_keys.append((rc, pc))

    unique_folds = sorted(set(fold_keys))
    for rc_test, pc_test in unique_folds:
        train_idx, test_idx = _get_fold_indices(
            rc_test, pc_test, fold_keys, r_pair_ids, p_pair_ids,
            r_cluster_map, p_cluster_map, disjoint_mode,
        )
        clf_b, rms_b = _fit_odd_cond_logit(X_base[train_idx], Z_arr[train_idx])
        clf_f, rms_f = _fit_odd_cond_logit(X_full[train_idx], Z_arr[train_idx])
        p_oof_b[test_idx] = predict_odd_cond_logit(clf_b, rms_b, X_base[test_idx])
        p_oof_f[test_idx] = predict_odd_cond_logit(clf_f, rms_f, X_full[test_idx])

    assert not np.isnan(p_oof_b).any(), "Unpredicted OOF baseline tetrads remain."
    assert not np.isnan(p_oof_f).any(), "Unpredicted OOF full tetrads remain."

    ll_b = np.where(Z_arr == 1, np.log2(p_oof_b), np.log2(1.0 - p_oof_b))
    ll_f = np.where(Z_arr == 1, np.log2(p_oof_f), np.log2(1.0 - p_oof_f))
    diff_bits = ll_f - ll_b
    delta_geom = float(np.mean(diff_bits))
    bits_b = float(np.mean(ll_b - np.log2(0.5)))
    bits_f = float(np.mean(ll_f - np.log2(0.5)))

    auc_b = float(roc_auc_score(np.concatenate([Z_arr, 1 - Z_arr]), np.concatenate([p_oof_b, 1.0 - p_oof_b])))
    auc_f = float(roc_auc_score(np.concatenate([Z_arr, 1 - Z_arr]), np.concatenate([p_oof_f, 1.0 - p_oof_f])))

    acc_b = float(np.mean((p_oof_b >= 0.5).astype(int) == Z_arr))
    acc_f = float(np.mean((p_oof_f >= 0.5).astype(int) == Z_arr))

    rng = np.random.default_rng(seed)
    r_clusts = sorted(set(r_cluster_map.values()))
    p_clusts = sorted(set(p_cluster_map.values()))
    r_c_arr = np.array([[r_cluster_map[r1], r_cluster_map[r2]] for r1, r2 in r_pair_ids])
    p_c_arr = np.array([[p_cluster_map[p1], p_cluster_map[p2]] for p1, p2 in p_pair_ids])

    rc_to_idx = {c: k for k, c in enumerate(r_clusts)}
    pc_to_idx = {c: k for k, c in enumerate(p_clusts)}
    r1_k = np.array([rc_to_idx[x] for x in r_c_arr[:, 0]])
    r2_k = np.array([rc_to_idx[x] for x in r_c_arr[:, 1]])
    p1_k = np.array([pc_to_idx[x] for x in p_c_arr[:, 0]])
    p2_k = np.array([pc_to_idx[x] for x in p_c_arr[:, 1]])

    boot_vals = []
    for _ in range(n_boot):
        wr = rng.exponential(1.0, size=len(r_clusts))
        wp = rng.exponential(1.0, size=len(p_clusts))
        w = (wr[r1_k] + wr[r2_k]) * (wp[p1_k] + wp[p2_k])
        boot_vals.append(float(np.sum(w * diff_bits) / np.sum(w)))
    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])

    logit_b = np.log(p_oof_b / (1.0 - p_oof_b))
    logit_f = np.log(p_oof_f / (1.0 - p_oof_f))
    delta_logit = logit_f - logit_b
    obs = delta_geom
    ge_cnt = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n)
        logit_perm = logit_b + signs * delta_logit
        p_perm = 1.0 / (1.0 + np.exp(-np.clip(logit_perm, -20.0, 20.0)))
        p_perm = np.clip(p_perm, 1e-6, 1.0 - 1e-6)
        ll_perm = np.where(Z_arr == 1, np.log2(p_perm), np.log2(1.0 - p_perm))
        d_perm = float(np.mean(ll_perm - ll_b))
        if d_perm >= obs:
            ge_cnt += 1
    perm_p = float((ge_cnt + 1) / (n_perm + 1))

    k_b = X_base.shape[1]
    if X_full.shape[1] > k_b:
        X_plac = X_full.copy()
        perm_idx = rng.permutation(n)
        X_plac[:, k_b:] = X_plac[perm_idx, k_b:]
        p_oof_plac = np.full(n, np.nan)
        for rc_test, pc_test in unique_folds:
            train_idx, test_idx = _get_fold_indices(
                rc_test, pc_test, fold_keys, r_pair_ids, p_pair_ids,
                r_cluster_map, p_cluster_map, disjoint_mode,
            )
            clf_pl, rms_pl = _fit_odd_cond_logit(X_plac[train_idx], Z_arr[train_idx])
            p_oof_plac[test_idx] = predict_odd_cond_logit(clf_pl, rms_pl, X_plac[test_idx])
        ll_pl = np.where(Z_arr == 1, np.log2(p_oof_plac), np.log2(1.0 - p_oof_plac))
        placebo_bits = float(np.mean(ll_pl - ll_b))
    else:
        placebo_bits = 0.0

    return TetradContrastEval(
        n_tetrads=n,
        delta_geom_bits=delta_geom,
        ci95_low=float(ci_lo),
        ci95_high=float(ci_hi),
        perm_p_value=perm_p,
        bits_baseline=bits_b,
        bits_full=bits_f,
        acc_baseline=acc_b,
        acc_full=acc_f,
        auc_baseline=auc_b,
        auc_full=auc_f,
        placebo_delta_bits=placebo_bits,
    )
