"""Fixed-direction scores for observed Tier 2 corners and crossed assays."""

from functools import partial

import numpy as np
import pandas as pd

from . import tier2_v2_engine as engine

RAW = [
    "negative_mean_pae",
    *engine.GLOBAL3,
    "interface_iptm",
    *engine.LOCAL3,
    *engine.SEQ,
    "-seq_charge_prod",
]
DIRECTION = {
    "negative_mean_pae": "Lower mean TCR-peptide PAE",
    "seq_charge_prod": "Like-charge matching",
    "-seq_charge_prod": "Opposite-charge complementarity",
    "seq_hydro_prod": "Hydrophobic matching",
    "seq_mw_prod": "Residue-mass matching",
}
METRICS = [
    "auroc",
    "sign_accuracy",
    "strict_sign_accuracy",
    "sym_auroc",
    "spearman_rho",
    "mean_abs_contrast",
    "abs_spearman_rho",
    "abs_sym_auroc",
    "sym_auroc_exact_counts",
    "sign_accuracy_exact_counts",
]
LEGACY = [
    "estimand",
    "estimate",
    "cluster_ci_lo",
    "cluster_ci_hi",
    "valid_draws",
    "n_neighborhoods",
    "n_study_clusters",
    "seq3_yeast_training_tetrads",
]
COLUMNS = [
    "status",
    "design",
    "subset",
    "selection",
    "feature",
    "direction",
    "source_feature",
    "fixed_sign",
    "bootstrap_vertices",
    "n",
    "fitted_weights",
    "bootstrap_draws",
    *[k + s for k in METRICS for s in ("", "_two_way_lo", "_two_way_hi")],
    *LEGACY,
]


def scored(samples):
    return samples.assign(
        negative_mean_pae=-samples.mean_pae_tcr_pep,
        **{"-seq_charge_prod": -samples.seq_charge_prod},
    )


def midranks(values, weights):
    """Weighted empirical mid-CDF in original observation order, including ties."""
    order = np.argsort(values, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1]
    mass = np.add.reduceat(weights[:, order], starts, axis=1)
    ranks = np.cumsum(mass, axis=1) - mass * 0.5
    group = np.empty(len(order), int)
    group[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(order)]))
    return ranks[:, group]


def weighted_auc(z, score, weights):
    if np.unique(z).size < 2:
        return np.full(len(weights), np.nan)
    # Negative mass strictly below a positive score plus half its tied mass.
    ranks = midranks(score, weights * (1 - z))
    pos = weights * z
    return (pos * ranks).sum(axis=1) / (pos.sum(axis=1) * (weights @ (1 - z)))


def weighted_spearman(y, score, weights):
    if min(np.unique(y).size, np.unique(score).size) < 2:
        return np.full(len(weights), np.nan)
    a, b = [
        midranks(v, weights) - 0.5 * weights.sum(axis=1, keepdims=True)
        for v in (y, score)
    ]
    return (weights * a * b).sum(axis=1) / np.sqrt(
        (weights * a * a).sum(axis=1) * (weights * b * b).sum(axis=1)
    )


def raw_statistics(frame, motifs, design, subset, selection, n_boot=1999, features=RAW):
    """Use common exponential vertex multipliers for each feature and its reflection.

    On signed contrasts, sign_accuracy gives ties half credit and strict_sign_accuracy
    gives ties zero credit. Both intervals use the same vertex draws.
    """
    if frame.empty:
        return []
    if design == "corner":
        vertices = frame.assign(
            r1=frame.receptor, r2=frame.receptor, p1=frame.peptide, p2=frame.peptide
        )
    else:
        vertices = frame
    boot, _ = engine.vertex_weights(vertices, motifs, n=n_boot)
    weights = np.vstack([np.ones(len(frame)), boot])
    quant = "cd69_percent" if design == "corner" else "delta_cd69"
    rows = []
    for feature in features:
        x = frame[feature].to_numpy()
        row = dict(
            design=design,
            subset=subset,
            selection=selection,
            feature=feature,
            direction=DIRECTION.get(feature, "Higher " + feature),
            source_feature={
                "negative_mean_pae": "mean_pae_tcr_pep",
                "-seq_charge_prod": "seq_charge_prod",
            }.get(feature, feature),
            fixed_sign=-1
            if feature in ("negative_mean_pae", "-seq_charge_prod")
            else 1,
            bootstrap_vertices="receptor x peptide motif, independent Exp(1) per distinct vertex",
            fitted_weights=0,
            status="observed",
            n=len(x),
            bootstrap_draws=n_boot,
        )

        def save(metric, vals):
            row[metric] = vals[0]
            if np.isfinite(vals[0]):
                row[metric + "_two_way_lo"], row[metric + "_two_way_hi"] = np.quantile(
                    vals[1:], [0.025, 0.975]
                )

        if design in ("corner", "tetrad"):
            z = frame["activation" if design == "corner" else "Z"].to_numpy(int)
            if design == "corner":
                save("auroc", weighted_auc(z, x, weights))
            else:
                signed = (2 * z - 1) * x
                save(
                    "strict_sign_accuracy", weights @ (signed > 0) / weights.sum(axis=1)
                )
                save(
                    "sign_accuracy",
                    weights
                    @ ((signed > 0) + 0.5 * (signed == 0))
                    / weights.sum(axis=1),
                )
                save(
                    "sym_auroc",
                    weighted_auc(
                        np.r_[z, 1 - z], np.r_[x, -x], np.tile(weights, (1, 2))
                    ),
                )
        if design == "tetrad" and selection == "mean5" and feature in engine.LOCAL3[:2]:
            # Preserve the published sensitivity columns as aliases of the exact primary estimates.
            for metric in ("sym_auroc", "sign_accuracy"):
                for suffix in ("", "_two_way_lo", "_two_way_hi"):
                    row[metric + "_exact_counts" + suffix] = row[metric + suffix]
        if design == "tetrad" and feature in (*engine.SEQ, "-seq_charge_prod"):
            # Each orientation has exactly the same weighted multiset of |delta|.
            # The Mann-Whitney probability is identically one half on every draw.
            save("abs_sym_auroc", np.full(len(weights), 0.5))
        if design != "corner" and feature in (*engine.SEQ, "-seq_charge_prod"):
            # Magnitude is invariant to either endpoint swap and cannot select a diagonal.
            save("mean_abs_contrast", weights @ np.abs(x) / weights.sum(axis=1))
        if quant in frame and design != "tetrad":
            y = frame[quant].to_numpy()
            save("spearman_rho", weighted_spearman(y, x, weights))
            if design == "quantitative":
                save(
                    "abs_spearman_rho", weighted_spearman(np.abs(y), np.abs(x), weights)
                )
            if design == "large_effect":
                signed = np.sign(y) * x
                save(
                    "strict_sign_accuracy", weights @ (signed > 0) / weights.sum(axis=1)
                )
                save(
                    "sign_accuracy",
                    weights
                    @ ((signed > 0) + 0.5 * (signed == 0))
                    / weights.sum(axis=1),
                )
        rows.append(row)
    return rows


def selections(samples, t, features=RAW):
    """Reuse the supervised five-sample bank, rank and medoid selectors."""
    frame = scored(samples)
    # corner_array accepts an empty tetrad set when only corners are available.
    _, _, selected, contrasts = engine.panel_arrays(frame, t, features)
    ids = (
        frame[["job_name", "receptor", "peptide"]]
        .drop_duplicates()
        .set_index("job_name", verify_integrity=True)
        .sort_index()
    )
    for key, bank in selected.items():
        corners = ids.reset_index(drop=True).join(pd.DataFrame(bank, columns=features))
        yield (
            key,
            corners,
            t.reset_index(drop=True).join(pd.DataFrame(contrasts[key], columns=features)),
        )


def evaluate(samples, t, labels, motifs, corner_groups, tetrad_groups, out, prefix,
             features=RAW):
    rows, all_corners, all_tetrads = [], [], []
    statistics = partial(raw_statistics, features=features)
    if len(samples):
        for sel, corners, delta in selections(samples, t, features):
            c = corners.merge(
                labels, on=["receptor", "peptide"], how="left", validate="one_to_one"
            )
            if c.activation.isna().any():
                raise ValueError("Missing assay label for an observed corner")
            all_corners.append(c.assign(selection=sel))
            all_tetrads.append(delta.assign(selection=sel))
            for name, mask in corner_groups.items():
                rows.extend(statistics(c.loc[mask(c)], motifs, "corner", name, sel))
            for name, mask in tetrad_groups.items():
                sub = delta.loc[mask(delta)]
                rows.extend(
                    statistics(
                        sub.dropna(subset=["Z"]), motifs, "tetrad", name, sel
                    )
                )
                if "delta_cd69" in sub:
                    rows.extend(statistics(sub, motifs, "quantitative", name, sel))
                    rows.extend(
                        statistics(
                            sub[sub.delta_cd69.abs() >= 10],
                            motifs,
                            "large_effect",
                            name,
                            sel,
                        )
                    )
    summary = pd.DataFrame(
        rows or [dict(status="awaiting_complete_corners")], columns=COLUMNS
    )
    summary.to_csv(out / f"{prefix}_raw_summary.csv", index=False)
    if prefix == "tier2_wang_cd69":
        for name, frames in [
            ("raw_corners", all_corners),
            ("raw_contrasts", all_tetrads),
        ]:
            (pd.concat(frames) if frames else summary).to_csv(
                out / f"{prefix}_{name}.csv", index=False
            )
    return summary


def all_rows(frame):
    return np.ones(len(frame), dtype=bool)
