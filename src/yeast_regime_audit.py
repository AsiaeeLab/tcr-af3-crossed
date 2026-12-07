"""Validate measured yeast corners and replay the fitted odd-logistic sequence logits."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from . import tier2_v2_engine as engine
from .four_corner import properties


def write_audit(paths, samples, t, matrix):
    dest = paths.v2_dir
    output = dest / "tier2_yeast_v2_regime_mechanism.json"
    if t.empty:
        output.write_text(json.dumps({"status": "awaiting_complete_tetrads"}))
        return
    source = pd.read_csv(paths.curated_file("wang2026_yeast_v2_tetrads.csv"))
    # Historical AF3 job IDs independently map receptor names to CDR3 sequences.
    historical = pd.read_csv(
        paths.precomputed_af3_dir / "arm_b1_wang_corner_features.csv"
    )
    receptor_sequences = {}
    for receptor in matrix.columns:
        prefix = "w_" + receptor.lower().replace(".", "_") + "_"
        known = historical.loc[
            historical.job_name.str.startswith(prefix), "cdr3b_seq"
        ].unique()
        if len(known) != 1:
            raise ValueError(f"Ambiguous reference CDR3 for {receptor}")
        receptor_sequences[receptor] = known[0]
    if not (
        samples.pep_seq.eq(samples.peptide)
        & samples.cdr3b_seq.eq(samples.receptor.map(receptor_sequences))
    ).all():
        raise ValueError("Yeast receptor or peptide sequence disagrees with corner ID")
    factors = {r: properties(s) for r, s in receptor_sequences.items()}
    peptides = {p: properties(p) for p in samples.peptide.unique()}
    expected = np.stack(
        [factors[r] * peptides[p] for r, p in zip(samples.receptor, samples.peptide)]
    )
    np.testing.assert_allclose(samples[engine.SEQ], expected, atol=1e-10, rtol=1e-14)
    coords = ["r1", "r2", "p1", "p2"]
    src = source.assign(
        p1=source[["pep1", "pep2"]].min(axis=1), p2=source[["pep1", "pep2"]].max(axis=1)
    )
    aligned = t[coords + ["Z"]].merge(src, validate="one_to_one", how="left")
    if not aligned.Z.eq(aligned.pep1 == aligned.p1).all():
        raise ValueError("Yeast canonical orientation disagrees with curated diagonal")
    for v in aligned.itertuples():
        if [
            matrix.loc[p, r]
            for r, p in [(v.r1, v.pep1), (v.r2, v.pep2), (v.r1, v.pep2), (v.r2, v.pep1)]
        ] != [1, 1, 0, 0]:
            raise ValueError("Assay labels disagree with the curated positive diagonal")
    _, _, _, contrasts = engine.panel_arrays(samples, t, engine.SEQ)
    x = contrasts["top"]
    factorized = np.stack(
        [
            (factors[v.r1] - factors[v.r2]) * (peptides[v.p1] - peptides[v.p2])
            for v in t.itertuples()
        ]
    )
    for delta in contrasts.values():
        np.testing.assert_allclose(delta, factorized, rtol=1e-12, atol=2e-11)
    signed_h = factorized[:, 1] * (2 * t.Z.to_numpy() - 1)
    np.testing.assert_array_equal(
        np.select([signed_h < 0, signed_h > 0], ["favor", "fail"], "tie"),
        t.hydro_outcome,
    )
    report = dict(
        status="complete" if len(t) == len(source) else "partial",
        n_tetrads_planned=len(source),
        n_tetrads_verified=len(t),
        n_corner_samples_verified=len(samples),
        n_corners_verified=len(samples) // 5,
        receptor_corner_counts=samples.groupby("receptor").job_name.nunique().to_dict(),
        receptor_sequences_reference="arm_b1_wang_corner_features.csv",
        features=engine.SEQ,
        equation="logit = sum(beta_raw * canonical_delta)",
        label_rule="Z=1 if lexical p1 is the curated pep1; measured pep1/r1 and pep2/r2 are positive.",
        hydro_subset_rule="Curated favor means cognate-oriented hydro product < 0. The ambiguous subset conditions on the same product being >= 0.",
        coefficient_units="Raw contrast units. RMS-standardized weights equal beta_raw times train_rms (constant-zero columns use scale 1).",
        max_factorized_error=np.abs(factorized - x).max(axis=0).tolist(),
        n_nonzero_factorized_contrasts=(factorized != 0).sum(axis=0).tolist(),
        orientation_counts=[],
        cohorts={},
    )
    report["orientation_convention"] = (
        "For each product, orient receptors by descending property and carry the peptides with "
        "their measured positives. The sign then compares the two matched peptide properties. "
        "Exchanging either pair of IDs changes both Z and the canonical contrast sign. "
        "Absolute contrast is identical on the two mirrored orientations (symmetrized AUROC 0.5)."
    )
    for c5 in (False, True):
        h = signed_h[t.has_c5 == c5]
        report["orientation_counts"].append(
            dict(
                has_c5=c5,
                hydro_positive=int(sum(h > 0)),
                hydro_negative=int(sum(h < 0)),
                hydro_tie=int(sum(h == 0)),
            )
        )
    motifs = (
        pd.read_csv(paths.curated_file("wang2026_yeast_v2_peptides.csv"))
        .set_index("peptide")
        .cluster_id.to_dict()
    )
    for cohort, mask, suffix in [
        ("all_448", np.ones(len(t), bool), ""),
        ("new_only_400", ~t.is_k10, "_new_only_400_refit"),
        ("non_c5_153", ~t.has_c5, "_non_c5_153_refit"),
        (
            "hydro_ambiguous_171",
            t.hydro_outcome != "favor",
            "_hydro_ambiguous_171_refit",
        ),
    ]:
        prefix = "tier2_yeast_v2" + suffix
        sub, xx = t[mask].reset_index(drop=True), x[mask]
        diag = pd.read_csv(
            dest / f"{prefix}_fold_fits.csv.gz",
            chunksize=100000,
            dtype={"beta_raw": "string"},
        )
        outer = pd.concat([block.loc[block.stage.eq("outer")] for block in diag])
        preds = pd.read_csv(dest / f"{prefix}_oof.csv", float_precision="round_trip")
        records, lp, strata = [], [], []
        report["cohorts"][cohort] = dict(
            folds=records, lp_counts=lp, performance=strata
        )
        if sub.empty or "model" not in preds:
            continue
        for (scheme, sel, model), g in outer.groupby(["scheme", "selection", "model"]):
            lp.append(
                dict(
                    scheme=scheme,
                    selection=sel,
                    model=model,
                    n_outer=len(g),
                    n_complete=int(g.is_separable.sum()),
                    n_quasi=int(g.quasi_separable.sum()),
                )
            )
        seq = preds[preds.model == "seq3"]
        saved = {
            key: group.set_index("tetrad").p
            for key, group in seq.groupby(["scheme", "selection", "fold"])
        }
        top = seq[seq.selection == "top"]
        for scheme, sg in top.groupby("scheme"):
            folds = {
                key: (tr, te)
                for key, tr, te, _ in engine.make_folds(
                    sub, scheme, motifs, allow_empty=True
                )
            }
            fits = outer[(outer.scheme == scheme) & (outer.model == "seq3")]
            for row in fits.itertuples():
                tr, te = folds[row.fold]
                beta = np.array(json.loads(row.beta_raw))
                train_rms = np.sqrt(np.mean(xx[tr] ** 2, axis=0))
                train_rms[train_rms <= 1e-12] = 1
                signed = xx[te] * (2 * sub.Z.to_numpy()[te, None] - 1)
                pr = np.clip(expit(xx[te] @ beta), engine.CLIP, 1 - engine.CLIP)
                oof = saved[scheme, row.selection, row.fold].loc[te]
                np.testing.assert_allclose(pr, oof, rtol=0, atol=2e-10)
                records.append(
                    dict(
                        scheme=scheme,
                        selection=row.selection,
                        fold=row.fold,
                        n_train=len(tr),
                        n_test=len(te),
                        train_c5=int(sub.has_c5.iloc[tr].sum()),
                        test_c5=int(sub.has_c5.iloc[te].sum()),
                        C=row.C,
                        beta_raw=beta.tolist(),
                        train_rms=train_rms.tolist(),
                        mean_test_signed_logit_terms=(signed * beta)
                        .mean(axis=0)
                        .tolist(),
                    )
                )
            for grp, sel in [
                ("all", sg),
                ("test_contains_c5", sg[(sg.r1 == "19.2C5") | (sg.r2 == "19.2C5")]),
                ("test_excludes_c5", sg[(sg.r1 != "19.2C5") & (sg.r2 != "19.2C5")]),
            ]:
                if len(sel):
                    strata.append(
                        dict(
                            scheme=scheme,
                            selection="top",
                            subset=grp,
                            n=len(sel),
                            sym_auroc=roc_auc_score(
                                np.r_[sel.Z, 1 - sel.Z], np.r_[sel.p, 1 - sel.p]
                            ),
                        )
                    )
        regimes = []
        primary_records = [r for r in records if r["selection"] == "top"]
        for scheme in sorted({r["scheme"] for r in primary_records}):
            for retains in (False, True):
                group = [
                    r
                    for r in primary_records
                    if r["scheme"] == scheme and (r["train_c5"] > 0) == retains
                ]
                if not group:
                    continue
                betas = np.array([r["beta_raw"] for r in group])
                regimes.append(
                    dict(
                        scheme=scheme,
                        train_retains_c5=retains,
                        n_folds=len(group),
                        n_test=sum(r["n_test"] for r in group),
                        n_positive_hydro_coefficients=int(sum(betas[:, 1] > 0)),
                        n_negative_hydro_coefficients=int(sum(betas[:, 1] < 0)),
                        min_beta_hydro=float(betas[:, 1].min()),
                        max_beta_hydro=float(betas[:, 1].max()),
                    )
                )
        report["cohorts"][cohort]["top_training_regimes"] = regimes
    output.write_text(json.dumps(report, allow_nan=False, indent=1) + "\n")
