"""Unit tests for zero-vertex-leakage two-way cross-fitting and Delta_geom estimation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.identifiability import tetrad_contrast
from src.tetrad_stats import two_way_disjoint_oof


def _simulate_crossed_grid(n_r: int = 12, n_p: int = 16, geom_signal: float = 2.5, seed: int = 1):
    rng = np.random.default_rng(seed)
    a_r = rng.normal(0.0, 3.0, size=n_r)
    b_p = rng.normal(0.0, 3.0, size=n_p)
    u_r = rng.normal(0.0, 0.5, size=n_r)
    v_p = rng.normal(0.0, 0.5, size=n_p)
    g_r = rng.normal(0.0, 1.0, size=n_r)
    h_p = rng.normal(0.0, 1.0, size=n_p)

    b_mat = np.zeros((n_r, n_p, 2))
    f_mat = np.zeros((n_r, n_p, 2))
    eta = np.zeros((n_r, n_p))
    for i in range(n_r):
        for j in range(n_p):
            base_int = 0.5 * u_r[i] * v_p[j]
            geom_int = g_r[i] * h_p[j]
            b_mat[i, j] = [base_int, a_r[i] + b_p[j]]
            f_mat[i, j] = [geom_int, rng.normal(0.0, 0.5)]
            eta[i, j] = a_r[i] + b_p[j] + base_int + geom_signal * geom_int

    r_ids = [f"r{i}" for i in range(n_r)]
    p_ids = [f"p{j}" for j in range(n_p)]
    r_cmap = {f"r{i}": i // 2 for i in range(n_r)}
    p_cmap = {f"p{j}": j // 4 for j in range(n_p)}

    Xb, Xf, Z, rp_list, pp_list = [], [], [], [], []
    for i1 in range(n_r):
        for i2 in range(i1 + 1, n_r):
            for j1 in range(n_p):
                for j2 in range(j1 + 1, n_p):
                    c_eta = float(tetrad_contrast(eta[i1, j1], eta[i2, j2], eta[i1, j2], eta[i2, j1]))
                    p_diag = 1.0 / (1.0 + np.exp(-c_eta))
                    z_obs = int(rng.random() < p_diag)
                    c_b = tetrad_contrast(b_mat[i1, j1], b_mat[i2, j2], b_mat[i1, j2], b_mat[i2, j1])
                    c_f = tetrad_contrast(f_mat[i1, j1], f_mat[i2, j2], f_mat[i1, j2], f_mat[i2, j1])
                    Xb.append(c_b)
                    Xf.append(np.concatenate([c_b, c_f]))
                    Z.append(z_obs)
                    rp_list.append((r_ids[i1], r_ids[i2]))
                    pp_list.append((p_ids[j1], p_ids[j2]))
    return np.array(Xb), np.array(Xf), np.array(Z), rp_list, pp_list, r_cmap, p_cmap


def test_delta_geom_detects_true_signal_and_null_collapses() -> None:
    Xb, Xf, Z, rp, pp, rc, pc = _simulate_crossed_grid(geom_signal=2.5, seed=11)
    res_pos = two_way_disjoint_oof(Xb, Xf, Z, rp, pp, rc, pc, n_perm=400, n_boot=300, seed=11)
    assert res_pos.delta_geom_bits > 0.05
    assert res_pos.ci95_low > 0.0
    assert res_pos.perm_p_value < 0.01
    assert abs(res_pos.placebo_delta_bits) < 0.05

    Xb0, Xf0, Z0, rp0, pp0, rc0, pc0 = _simulate_crossed_grid(geom_signal=0.0, seed=22)
    res_null = two_way_disjoint_oof(Xb0, Xf0, Z0, rp0, pp0, rc0, pc0, n_perm=400, n_boot=300, seed=22)
    assert res_null.delta_geom_bits < 0.02
    assert res_null.ci95_high < 0.05


def test_peptide_disjoint_mode_handles_isogenic_anchor() -> None:
    Xb, Xf, Z, rp, pp, rc, _ = _simulate_crossed_grid(n_r=6, n_p=10, geom_signal=2.0, seed=33)
    pc = {f"p{j}": j // 2 for j in range(10)}
    res_pep = two_way_disjoint_oof(
        Xb, Xf, Z, rp, pp, rc, pc, n_perm=300, n_boot=200, seed=33, disjoint_mode="peptide"
    )
    assert res_pep.n_tetrads == len(Z)
    assert res_pep.delta_geom_bits > 0.05
    assert abs(res_pep.placebo_delta_bits) < 0.05
