"""Four-corner differences with the precision of the underlying measurements."""

import numpy as np

from .adjudicate import BASELINE_SEQ_CROSS_COLS, _CHG_74, _KD_HYDRO, _MW_RES


def properties(sequence):
    # Charge and hydropathy are tabulated in tenths. Sum before dividing.
    return np.array(
        [
            sum(round(_CHG_74.get(c, 0) * 10) for c in sequence) / 10,
            sum(round(_KD_HYDRO.get(c, 0) * 10) for c in sequence)
            / (10 * max(1, len(sequence))),
            sum(_MW_RES.get(c, 0) for c in sequence) / max(1, len(sequence)),
        ]
    )


def contrasts_at(corners, idx, columns=(), denominator=1, sequences=None):
    """Rows of idx are 11, 22, 12, 21. sequences follows the corner row order."""
    corners = np.asarray(corners, dtype=float)
    a, b, c, d = np.asarray(idx, dtype=int).reshape(-1, 4).T
    delta = corners[a] + corners[b] - corners[c] - corners[d]
    if not len(delta):
        return delta
    for j, name in enumerate(columns):
        if name.startswith(("n_", "tcr_mhc_n_")) or name in (
            "p4_p8_res_contact_count",
            "empty_interface",
        ):
            scaled = corners[:, j] * denominator
            counts = np.rint(scaled)
            if not np.allclose(scaled, counts, rtol=0, atol=1e-9):
                raise ValueError(f"Nonintegral contact count for {name}")
            counts = counts.astype(np.int64)
            delta[:, j] = (counts[a] + counts[b] - counts[c] - counts[d]) / denominator
        elif sequences is None and name.lstrip("-") in BASELINE_SEQ_CROSS_COLS:
            # Older tables may have products only. Differencing within receptor first
            # cancels identical fixed-peptide products even at residue-mass scale.
            delta[:, j] = (corners[a, j] - corners[c, j]) - (
                corners[d, j] - corners[b, j]
            )
        elif name in ("af3_iptm", "af3_ptm", "af3_ranking_score", "interface_iptm"):
            # Deposited confidence scores are decimal; preserve nonzero ties as well.
            delta[:, j] = np.round(delta[:, j], 12)
    if sequences is not None:
        names = [name.lstrip("-") for name in columns]
        if any(name in BASELINE_SEQ_CROSS_COLS for name in names):
            factors = {s: properties(s) for s in np.unique(sequences)}
            u, v = (np.stack([factors[s] for s in side]) for side in sequences.T)
            if not (
                np.array_equal(u[a], u[c])
                and np.array_equal(u[b], u[d])
                and np.array_equal(v[a], v[d])
                and np.array_equal(v[b], v[c])
            ):
                raise ValueError("Sequence factors disagree across a crossed endpoint")
            products = (u[a] - u[b]) * (v[a] - v[b])
            for j, name in enumerate(names):
                if name in BASELINE_SEQ_CROSS_COLS:
                    sign = -1 if columns[j].startswith("-") else 1
                    delta[:, j] = (
                        sign * products[:, BASELINE_SEQ_CROSS_COLS.index(name)]
                    )
    delta[np.abs(delta) <= 1e-12] = 0.0
    return delta
