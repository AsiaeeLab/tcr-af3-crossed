"""Symbolic (SymPy) and numerical verification tests for bipartite identifiability."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.identifiability import (
    analyze_bipartite_identifiability,
    build_bipartite_design_matrix,
    project_cycle_space,
    svd_cycle_projector,
    tetrad_contrast,
)


def test_symbolic_tetrad_cancellation_and_conditional_likelihood() -> None:
    """Prove exact cancellation of a_i, b_j, and phi_{V(i), h} in C(eta) and conditional odds."""
    a_r, a_s, b_p, b_q, phi_rh, phi_sh = sp.symbols("a_r a_s b_p b_q phi_rh phi_sh")
    t_rp, t_sq, t_rq, t_sp = sp.symbols("tau_rp tau_sq tau_rq tau_sp")

    eta_rp = a_r + b_p + phi_rh + t_rp
    eta_sq = a_s + b_q + phi_sh + t_sq
    eta_rq = a_r + b_q + phi_rh + t_rq
    eta_sp = a_s + b_p + phi_sh + t_sp

    contrast = sp.simplify(tetrad_contrast(eta_rp, eta_sq, eta_rq, eta_sp))
    expected = t_rp + t_sq - t_rq - t_sp
    assert sp.simplify(contrast - expected) == 0

    def p_edge(eta, y):
        return (sp.exp(eta) if y == 1 else sp.Integer(1)) / (1 + sp.exp(eta))

    joint_diag = p_edge(eta_rp, 1) * p_edge(eta_sq, 1) * p_edge(eta_rq, 0) * p_edge(eta_sp, 0)
    joint_off = p_edge(eta_rp, 0) * p_edge(eta_sq, 0) * p_edge(eta_rq, 1) * p_edge(eta_sp, 1)
    p_diag = sp.simplify(joint_diag / (joint_diag + joint_off))
    p_logit = 1 / (1 + sp.exp(-expected))
    assert sp.simplify(p_diag - p_logit) == 0

    h_r, h_s, h_p, h_q = sp.symbols("h_r h_s h_p h_q")
    assert sp.simplify(((a_r + h_r) + (b_p + h_p) + (t_rp - h_r - h_p)) - (a_r + b_p + t_rp)) == 0
    c_shifted = tetrad_contrast(t_rp - h_r - h_p, t_sq - h_s - h_q, t_rq - h_r - h_q, t_sp - h_s - h_p)
    assert sp.simplify(c_shifted - expected) == 0


def test_star_and_forest_graphs_have_zero_identifiable_contrasts() -> None:
    """One-epitope-per-TCR cognate stars have cycle rank = 0 and R^2_add = 1.0."""
    star_edges = [(f"tcr_{i}", f"ep_{i % 3}") for i in range(30)]
    res = analyze_bipartite_identifiability(star_edges)
    assert res.m == 30
    assert res.c == 3
    assert res.design_rank == res.v - res.c
    assert res.cycle_rank == 0

    rng = np.random.default_rng(7)
    y = rng.normal(size=res.m)
    _, s_cyc, r2 = project_cycle_space(star_edges, y)
    assert np.allclose(s_cyc, 0.0, atol=1e-11)
    assert np.isclose(r2, 1.0, atol=1e-11)


def test_random_bipartite_rank_nullity_and_cycle_projection_invariance() -> None:
    """Verify rank(A) = v - c, cycle_rank = m - v + c, and C(P_cyc s) = C(s)."""
    rng = np.random.default_rng(42)
    for _ in range(10):
        n_r = int(rng.integers(5, 16))
        n_p = int(rng.integers(4, 12))
        edges = [(f"r{i}", f"p{j}") for i in range(n_r) for j in range(n_p) if rng.random() < 0.45]
        if not edges:
            continue
        res = analyze_bipartite_identifiability(edges)
        assert res.design_rank == res.v - res.c
        assert res.cycle_rank == res.m - res.design_rank
        A, _, _, _ = build_bipartite_design_matrix(edges)
        _, s, _ = np.linalg.svd(A, full_matrices=True)
        tol = 1e-9 * max(A.shape) * (s[0] if len(s) else 1.0)
        num_zero = int(np.sum(s <= tol))
        left_null_dim = (A.shape[0] - len(s)) + num_zero
        assert left_null_dim == res.cycle_rank

    grid22 = [("r0", "p0"), ("r0", "p1"), ("r1", "p0"), ("r1", "p1")]
    res22 = analyze_bipartite_identifiability(grid22)
    assert res22.cycle_rank == 1
    raw = np.array([1.2, -0.4, 0.7, 2.5])
    _, s_cyc, _ = project_cycle_space(grid22, raw)
    assert np.isclose(
        tetrad_contrast(raw[0], raw[3], raw[1], raw[2]),
        tetrad_contrast(s_cyc[0], s_cyc[3], s_cyc[1], s_cyc[2]),
        atol=1e-11,
    )


def test_svd_cycle_projector_k22_k54_c6_and_lstsq_equivalence() -> None:
    """Bug #1 regression: SVD cycle projector must match v-c, m-v+c, alternating cycles, and lstsq."""
    k22 = [(f"r{i}", f"p{j}") for i in range(2) for j in range(2)]
    k54 = [(f"r{i}", f"p{j}") for i in range(5) for j in range(4)]
    c6 = [("r0", "p0"), ("r0", "p1"), ("r1", "p1"), ("r1", "p2"), ("r2", "p2"), ("r2", "p0")]

    specs = [
        (k22, 3, 1, np.array([1.0, -1.0, -1.0, 1.0])),
        (k54, 8, 12, None),
        (c6, 5, 1, np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0])),
    ]
    rng = np.random.default_rng(123)
    for edges, exp_r, exp_tr, c_vec in specs:
        summ = analyze_bipartite_identifiability(edges)
        assert summ.design_rank == exp_r
        assert summ.cycle_rank == exp_tr
        A, _, _, uniq = build_bipartite_design_matrix(edges)
        P_cyc, r_svd = svd_cycle_projector(A)
        assert r_svd == summ.v - summ.c
        assert np.isclose(np.trace(P_cyc), summ.m - summ.v + summ.c, atol=1e-10)
        if c_vec is not None:
            if len(uniq) == 4:
                assert np.linalg.norm(P_cyc @ c_vec - c_vec) < 1e-12
            else:
                edge_sign = {
                    ("r0", "p0"): 1.0, ("r0", "p1"): -1.0,
                    ("r1", "p1"): 1.0, ("r1", "p2"): -1.0,
                    ("r2", "p2"): 1.0, ("r2", "p0"): -1.0,
                }
                c_aligned = np.array([edge_sign[e] for e in uniq])
                assert np.linalg.norm(P_cyc @ c_aligned - c_aligned) < 1e-12
        y = rng.normal(size=len(uniq))
        _, s_cyc_prod, _ = project_cycle_space(uniq, y)
        assert np.max(np.abs(s_cyc_prod - P_cyc @ y)) < 1e-12


def test_loo_mean_predictor_exact_minus_one() -> None:
    """Bug #2 regression: LOO training-mean predictor y_hat_{-i} = (S - y_i)/(n-1) has r = -1.000."""
    y = np.array([0.4, -1.2, 0.8, -0.3, 1.1, -0.5, 0.2, 0.9, -1.5, 0.0, 0.6, -0.7, 0.3])
    n = len(y)
    y_loo = (np.sum(y) - y) / (n - 1)
    r = float(np.corrcoef(y, y_loo)[0, 1])
    assert np.isclose(r, -1.0, atol=1e-12)
