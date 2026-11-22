"""Graph-theoretic specificity identifiability and 2x2 tetrad cancellation operators."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class BipartiteIdentifiabilitySummary:
    m: int
    n_receptors: int
    n_ligands: int
    v: int
    c: int
    design_rank: int
    cycle_rank: int


def build_bipartite_design_matrix(
    edges: Sequence[tuple[str, str]],
) -> tuple[np.ndarray, list[str], list[str], list[tuple[str, str]]]:
    """Build the exact m x (|V_R| + |V_P|) additive main-effects design matrix A."""
    unique_edges = sorted(set(edges))
    receptors = sorted({r for r, _ in unique_edges})
    ligands = sorted({p for _, p in unique_edges})
    r_idx = {r: i for i, r in enumerate(receptors)}
    p_idx = {p: j for j, p in enumerate(ligands)}
    m = len(unique_edges)
    n_r, n_p = len(receptors), len(ligands)
    A = np.zeros((m, n_r + n_p), dtype=float)
    for row_i, (r, p) in enumerate(unique_edges):
        A[row_i, r_idx[r]] = 1.0
        A[row_i, n_r + p_idx[p]] = 1.0
    return A, receptors, ligands, unique_edges


def connected_components_bipartite(edges: Iterable[tuple[str, str]]) -> int:
    """Count connected components c in an undirected bipartite graph."""
    unique_edges = set(edges)
    if not unique_edges:
        return 0
    adj: dict[str, set[str]] = defaultdict(set)
    nodes: set[str] = set()
    for r, p in unique_edges:
        u, w = f"R::{r}", f"P::{p}"
        nodes.add(u)
        nodes.add(w)
        adj[u].add(w)
        adj[w].add(u)
    visited: set[str] = set()
    c = 0
    for node in nodes:
        if node in visited:
            continue
        c += 1
        stack = [node]
        visited.add(node)
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
    return c


def analyze_bipartite_identifiability(edges: Sequence[tuple[str, str]]) -> BipartiteIdentifiabilitySummary:
    """Verify design matrix rank = v - c and cycle rank = m - v + c."""
    A, receptors, ligands, unique_edges = build_bipartite_design_matrix(edges)
    m = len(unique_edges)
    n_r, n_p = len(receptors), len(ligands)
    v = n_r + n_p
    c = connected_components_bipartite(unique_edges)
    rank = int(np.linalg.matrix_rank(A)) if m > 0 else 0
    return BipartiteIdentifiabilitySummary(
        m=m,
        n_receptors=n_r,
        n_ligands=n_p,
        v=v,
        c=c,
        design_rank=rank,
        cycle_rank=m - v + c,
    )


def project_cycle_space(
    edges: Sequence[tuple[str, str]],
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Decompose raw edge scores s = s_additive + s_cycle via orthogonal projection onto ker(A^T)."""
    A, _, _, unique_edges = build_bipartite_design_matrix(edges)
    if len(scores) != len(unique_edges):
        raise ValueError("scores must align 1-to-1 with sorted unique edges.")
    y = np.asarray(scores, dtype=float)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    s_add = A @ coef
    s_cyc = y - s_add
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = float(np.sum((s_add - s_add.mean()) ** 2) / tss) if tss > 0 else 0.0
    return s_add, s_cyc, r2


def svd_cycle_projector(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, int]:
    """Rank-revealing SVD cycle-space projector P_cycle = I - U_r U_r^T."""
    U, s, _ = np.linalg.svd(A, full_matrices=True)
    r = int(np.sum(s > tol))
    P_cycle = np.eye(A.shape[0]) - U[:, :r] @ U[:, :r].T
    return P_cycle, r


def tetrad_contrast(
    s_rp: np.ndarray | float,
    s_sq: np.ndarray | float,
    s_rq: np.ndarray | float,
    s_sp: np.ndarray | float,
) -> np.ndarray | float:
    """Exact 2x2 crossed difference-in-differences operator C(s) = s_rp + s_sq - s_rq - s_sp."""
    return s_rp + s_sq - s_rq - s_sp
