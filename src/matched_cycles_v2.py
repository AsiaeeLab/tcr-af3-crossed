"""Support-preserving structural relabeling and measurement-aware cycle inference."""

import argparse
import json
from itertools import permutations, product
from math import factorial, prod

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .config import get_paths
from .four_corner import contrasts_at


def support_group(cycles, limit=50000, seed=2026):
    """Permute within system/assay/side, only between identical support profiles.

    Input has one row per structural cycle within stratum. Returns a generator
    of simultaneous row maps, group order, and whether enumeration is exact.
    """
    g = cycles.reset_index(drop=True)
    keys = ["system", "stratum", "r", "p"]
    if g.duplicated(keys).any():
        raise ValueError("Aggregate matched experiments per structural cycle first")
    blocks = []
    for _, sub in g.groupby(keys[:2], sort=True):
        for side, other in (("r", "p"), ("p", "r")):
            classes = {}
            for key, s in sub.groupby(side):
                classes.setdefault(tuple(sorted(s[other])), []).append(key)
            blocks.extend(
                (side, sub.index, list(pool))
                for pool in classes.values()
                if len(pool) > 1
            )
    order = prod(factorial(len(pool)) for _, _, pool in blocks)
    keys_to_idx = {tuple(v): i for i, v in enumerate(g[keys].to_numpy())}
    original = g[keys].to_numpy(dtype=object)

    def maps():
        if order <= limit:
            draws = product(*(permutations(pool) for _, _, pool in blocks))
        else:
            rng = np.random.default_rng(seed)
            draws = (
                [rng.permutation(pool) for _, _, pool in blocks] for _ in range(limit)
            )
        for draw in draws:
            arr = original.copy()
            for (side, idx, pool), perm in zip(blocks, draw):
                col = keys.index(side)
                mapping = dict(zip(pool, perm))
                arr[idx, col] = [mapping.get(v, v) for v in arr[idx, col]]
            yield np.array([keys_to_idx[tuple(row)] for row in arr])

    return maps(), order, order <= limit


def normalized_ranks(x):
    a = rankdata(x, axis=0) - ((len(x) + 1) / 2)
    denom = np.linalg.norm(a, axis=0)
    return np.divide(a, denom, out=np.full_like(a, np.nan), where=denom > 0)


def permutation_statistics(cycles, features):
    # Same relabeling across signed and absolute associations and all features.
    x = cycles[features].to_numpy()
    y = cycles.dddG.to_numpy()
    active = np.ptp(x, axis=0) > 1e-9
    xrank = [normalized_ranks(x), normalized_ranks(abs(x))]
    yrank = [normalized_ranks(y), normalized_ranks(abs(y))]
    for m in xrank:
        m[:, ~active] = np.nan
    obs = np.array([v @ u for v, u in zip(yrank, xrank)])
    maps, order, exact = support_group(cycles)
    null = np.array([[v @ u[idx] for v, u in zip(yrank, xrank)] for idx in maps])
    maxima = np.nanmax(abs(null), axis=(1, 2))
    rows = []
    for mode, kind in enumerate(["signed", "absolute"]):
        for j, f in enumerate(features):
            val = obs[mode, j]

            def pvalue(null_stat):
                if not np.isfinite(val):
                    return np.nan
                count = np.sum(null_stat >= abs(val) - 1e-12)
                return (count + int(not exact)) / (len(null_stat) + int(not exact))

            rows.append(
                dict(
                    record="association",
                    feature=f,
                    statistic=kind,
                    rho=val,
                    p_exact=pvalue(abs(null[:, mode, j])),
                    p_max_abs_r=pvalue(maxima),
                    assignments=len(null),
                    group_order=order,
                    exhaustive=exact,
                    cycles=len(cycles),
                )
            )
    return rows


def corner_bootstrap(ledger, memberships, n=3999, seed=2026):
    """Resample replicate experiments once per block; reuse each measurement ID.

    ledger columns: measurement, block, replicate, energy. Within a block all
    corners must share the same measured replicate index. Separate blocks can
    describe independently measured corners. Membership rows supply signed
    coefficients mapping measurement means to cycle energies.
    """
    rng = np.random.default_rng(seed)
    draws = {}
    for _, sub in ledger.groupby("block", sort=True):
        mat = sub.pivot(index="replicate", columns="measurement", values="energy")
        if mat.isna().any().any():
            raise ValueError(
                "Unbalanced replicate block: specify matched experimental units"
            )
        if set(draws).intersection(mat.columns):
            raise ValueError("Measurement belongs to multiple blocks")
        take = rng.integers(len(mat), size=(n, len(mat)))
        for key in mat:
            draws[key] = mat[key].to_numpy()[take].mean(axis=1)
    contrasts = np.column_stack(
        [
            sum(row.coefficient * draws[row.measurement] for row in g.itertuples())
            for _, g in memberships.groupby("cycle", sort=True)
        ]
    )
    contrasts[np.abs(contrasts) <= 1e-12] = 0.0
    return contrasts


def standard_cycles(paths):
    """Measurement ledger for the 27 ATLAS peptide cycles and 19 extra MHC cycles.

    SKEMPI mutants are assigned by molecular side before averaging replicates.
    Measurement IDs conservatively group common study/background corners when
    individual run identifiers are unavailable. They are used to purge overlaps.
    """
    rows = []
    atlas = pd.read_csv(paths.curated_file("atlas_deduplicated_4corner_cycles.csv"))
    backgrounds = {"A6": "1AO7", "B7": "1BD2", "ILAa1b1": "4MNQ", "TK3": "3MV7"}
    for a in atlas.itertuples():
        rows.append(
            dict(
                system=a.TCRname,
                background=backgrounds[a.TCRname],
                r=a.TCR_mut_key,
                p=a.PEP_mut_label,
                stratum=f"ATLAS_peptide_{a.PMID}",
                dddG=a.dddG_kcal,
                wt_source=a.wt_source,
            )
        )
    skempi = pd.read_csv(paths.curated_file("skempi_matched_experiments.csv"))
    extras = []
    for s in skempi[skempi.cross_group].itertuples():
        pdb = s.pdb.split("_")[0]
        if pdb not in {"1AO7", "1BD2", "4FTV", "4L3E"}:
            continue
        muts = [s.mut1, s.mut2]
        mhc = [v for v in muts if v[1] == "A"]
        tcr = [v for v in muts if v[1] in ("D", "E")]
        if len(mhc) == len(tcr) == 1:
            a, b = tcr[0], mhc[0]
            receptor = {"D": "A", "E": "B"}[a[1]] + ":" + a[0] + a[2:]
            extras.append(
                dict(
                    system={"1AO7": "A6", "1BD2": "B7"}.get(pdb, pdb),
                    background=pdb,
                    r=receptor,
                    p="MHC:" + b[0] + b[2:],
                    stratum=f"SKEMPI_MHC_{s.study}_{s.method}_{s.temperature}",
                    dddG=s.dddG,
                    wt_source="experiment_matched",
                )
            )
    extra = pd.DataFrame(extras)
    extra = extra.groupby([c for c in extra if c != "dddG"], as_index=False).dddG.mean()
    d = pd.concat([pd.DataFrame(rows), extra], ignore_index=True)
    d["corners"] = [
        [
            json.dumps([a.background, r, p])
            for r, p in (("WT", "WT"), (a.r, "WT"), ("WT", a.p), (a.r, a.p))
        ]
        for a in d.itertuples()
    ]
    d["measurements"] = [
        [a.stratum + ":" + cid for cid in a.corners] for a in d.itertuples()
    ]
    return d


def attach_structural_contrasts(cycles, corners, denominator=5):
    """Join one template/sample convention by background, receptor and ligand variant.

    Supply one row per (background,r,p), writing WT for the unedited side.
    Numeric features are signed as double + WT − single − single. The default
    fifths grid accepts both single samples and five-sample means. Supply cdr3b_seq
    and pep_seq to compute the factorized sequence differences.
    """
    data = corners.set_index(["background", "r", "p"], verify_integrity=True)
    cols = data.select_dtypes(include=np.number).columns
    if not len(cols):
        raise ValueError("Corner table contains no numeric features")
    keys = [
        (a.background, r, p)
        for a in cycles.itertuples()
        for r, p in ((a.r, a.p), ("WT", "WT"), (a.r, "WT"), ("WT", a.p))
    ]
    idx = data.index.get_indexer(keys).reshape(-1, 4)
    numeric = data[cols].to_numpy(dtype=float)
    if (idx < 0).any() or not np.isfinite(numeric[idx]).all():
        raise ValueError("Missing structural corner or feature")
    sequences = (
        data[["cdr3b_seq", "pep_seq"]].to_numpy()
        if {"cdr3b_seq", "pep_seq"}.issubset(data)
        else None
    )
    values = contrasts_at(numeric, idx, cols, denominator, sequences)
    return cycles.join(
        pd.DataFrame(values, index=cycles.index, columns=["c_" + c for c in cols])
    )


def family_key(system):
    pdb = system.upper().split("_")[0]
    return (
        "A6_B7_Tax" if pdb in {"A6", "B7", "1AO7", "1BD2", "3D3V", "4FTV"} else system
    )


def family_oof(cycles, feature_sets):
    """Training-only scaled ridge regression; purge shared measurement/structure IDs.

    cycle input columns include system, dddG, corners and measurements (iterables
    or pipe-delimited strings). Separate system, family holdouts are returned.
    """
    df = cycles.reset_index(drop=True)
    families = df.system.map(family_key)

    def ids(value):
        return set(value.split("|") if isinstance(value, str) else value)

    identifiers = {k: [ids(v) for v in df[k]] for k in ("corners", "measurements")}

    def purge(train, test):
        for values in identifiers.values():
            held = set.union(*(values[i] for i in test))
            train = np.array([i for i in train if not values[i] & held], dtype=int)
        return train

    def fit_predict(cols, train, test, alpha):
        x = df.loc[train, cols]
        scaler = StandardScaler().fit(x)
        # Estimate slopes only on columns that vary on this training fold.
        constant = np.sqrt(scaler.var_) <= 1e-8
        if constant.any():
            cols = list(x.columns[~constant])
            if not cols:
                return np.full(len(test), df.dddG.iloc[train].mean())
            x = x[cols]
            scaler.fit(x)
        model = Ridge(alpha=alpha).fit(scaler.transform(x), df.dddG.iloc[train])
        return model.predict(scaler.transform(df.loc[test, cols]))

    rows = []
    for scheme, labels in (("system", df.system), ("family", families)):
        for hold in labels.unique():
            te = np.flatnonzero(labels == hold)
            tr = np.flatnonzero(labels != hold)
            tr = purge(tr, te)
            inner = []
            for family in families.iloc[tr].unique():
                valid = tr[families.iloc[tr] == family]
                train = purge(tr[families.iloc[tr] != family], valid)
                if len(train):
                    inner.append((train, valid))
            for model, cols in {
                "zero": [],
                "training_mean": [],
                **feature_sets,
            }.items():
                pred = np.full(len(te), np.nan)
                alpha = np.nan
                if model == "zero":
                    pred[:] = 0
                elif len(tr):
                    if model == "training_mean":
                        pred[:] = df.dddG.iloc[tr].mean()
                    else:
                        alpha = 1.0
                        if inner:

                            def loss(a):
                                return sum(
                                    np.sum(
                                        (fit_predict(cols, u, v, a) - df.dddG.iloc[v])
                                        ** 2
                                    )
                                    for u, v in inner
                                )

                            alpha = min(np.logspace(-1, 3, 9), key=loss)
                        pred = fit_predict(cols, tr, te, alpha)
                error = pred - df.dddG.iloc[te].to_numpy()
                rmse = np.sqrt(np.mean(error**2))
                for i, pr in zip(te, pred):
                    rows.append(
                        dict(
                            record="oof",
                            scheme=scheme,
                            holdout=hold,
                            model=model,
                            system=df.system.iloc[i],
                            cycle=i,
                            measured=df.dddG.iloc[i],
                            prediction=pr,
                            n_train=len(tr),
                            rmse_holdout=rmse,
                            alpha=alpha,
                            inner_family_folds=len(inner),
                            mae_holdout=np.abs(error).mean(),
                            status="estimable"
                            if np.isfinite(pr)
                            else "no_disjoint_training_family",
                        )
                    )
    return rows


def a6_geometry(paths, cycles):
    """Recount the chemically qualified features on each distinct native A6 corner."""
    import re
    from .extract_3d_features import extract_single_complex_features

    atlas = pd.read_csv(paths.curated_file("atlas_deduplicated_4corner_cycles.csv"))
    atlas = atlas[atlas.TCRname == "A6"].set_index(
        ["TCR_mut_key", "PEP_mut_label"], verify_integrity=True
    )
    original = pd.read_csv(
        paths.stage3_dir / "arm_c_atlas_corner_features.csv",
        float_precision="round_trip",
    ).set_index("job_name", verify_integrity=True)
    base = [name.removeprefix("c_") for name in cycles if name.startswith("c_")]
    cache = {}
    contrasts = []
    for row in cycles.itertuples():
        source = atlas.loc[row.r, row.p]
        tag = re.sub(r"[^A-Za-z0-9]", "", row.r).lower()
        values = []
        for receptor, peptide in (
            (tag, source.PEP_mut_seq),
            ("wt", source.PEP_wt),
            (tag, source.PEP_wt),
            ("wt", source.PEP_mut_seq),
        ):
            job = f"a6_{receptor}_{peptide.lower()}"
            if job not in cache:
                cif = paths.af3_runs_dir / "arm_c_a6" / "out" / job / f"{job}_model.cif"
                features, _ = extract_single_complex_features(cif)
                record = original.loc[job, [*base, "cdr3b_seq", "pep_seq"]].to_dict()
                record.update(
                    {
                        key: value
                        for key, value in features.items()
                        if key.startswith(
                            ("n_hbonds_da35", "n_hbond_respairs_da35", "n_sc_nonpolar")
                        )
                        or key in ("af3_ptm", "p4_p8_contact_frac")
                    }
                )
                cache[job] = record
            values.append(cache[job])
        mat = pd.DataFrame(values)
        numeric = mat.select_dtypes(include=np.number)
        delta = contrasts_at(
            numeric.to_numpy(),
            [[0, 1, 2, 3]],
            numeric.columns,
            sequences=mat[["cdr3b_seq", "pep_seq"]].to_numpy(),
        )
        contrasts.append(pd.Series(delta[0], index="c_" + numeric.columns))
    return pd.DataFrame(contrasts, index=cycles.index)


def matched_spr_runs(experiments, r, p):
    chain, mut = r.split(":")
    receptor = mut[0] + {"A": "D", "B": "E"}[chain] + mut[1:]
    peptide = p[0] + "C" + p[1:]
    a, b = experiments.mut1, experiments.mut2
    matched = experiments[
        ((a == receptor) & (b == peptide)) | ((b == receptor) & (a == peptide))
    ]
    if matched.empty or matched.source_row.duplicated().any():
        raise ValueError(f"Missing or duplicate paired SPR runs for {r}, {p}")
    return receptor, peptide, matched


def a6(paths):
    df = pd.read_csv(paths.stage3_dir / "arm_c_atlas_4corner_contrasts.csv").rename(
        columns={
            "TCRname": "system",
            "PEP_mut": "p",
            "TCR_mut": "r",
            "dddG_kcal": "dddG",
        }
    )
    df = df[df.system == "A6"].reset_index(drop=True)
    df["stratum"] = "native_SPR"
    ledger = []
    members = []
    n_runs = []
    source_rows = []
    structural = []
    measurements = []
    shared_ids = {}
    ex = pd.read_csv(paths.curated_file("a6_spr_experiments.csv"))
    for i, row in df.iterrows():
        receptor, peptide, exp = matched_spr_runs(ex, row.r, row.p)
        np.testing.assert_allclose(exp.dddG.mean(), row.dddG, atol=1e-10)
        n_runs.append(len(exp))
        source_rows.append(json.dumps(exp.source_row.tolist()))
        keys = [
            f"cycle{i}:{corner}" for corner in ("wt", "receptor", "peptide", "double")
        ]
        structural.append(
            [
                "A6:WT",
                "A6:" + receptor,
                "A6:" + peptide,
                "A6:" + receptor + ":" + peptide,
            ]
        )
        measurements.append(keys)
        shared_ids.update(zip(keys, structural[-1]))
        for key, coef in zip(keys, [1, -1, -1, 1]):
            members.append(dict(cycle=i, measurement=key, coefficient=coef))
        for e in exp.itertuples():
            er, ep = (e.e1, e.e2) if e.mut1 == receptor else (e.e2, e.e1)
            for key, energy in zip(keys, [e.e00, er, ep, e.e12]):
                ledger.append(
                    dict(
                        measurement=key, block=i, replicate=e.source_row, energy=energy
                    )
                )
    df["corners"], df["measurements"] = structural, measurements
    features = [c for c in df if c.startswith("c_")]
    ledger = pd.DataFrame(ledger)
    members = pd.DataFrame(members)
    matched = corner_bootstrap(ledger, members)
    # In the shared-corner sensitivity, draw the uncertainty in each of the
    # 25 construct means once. Center the empirical errors so the point
    # estimates remain the matched-run couplings. Rounded Kd values are never
    # used to infer common assay IDs. The matched-run sensitivity above keeps
    # within-run covariance; cross-run measurement covariance is unavailable.
    shared = ledger.assign(measurement=ledger.measurement.map(shared_ids))
    shared["block"] = shared.measurement
    shared["energy"] -= shared.groupby("measurement").energy.transform("mean")
    incidence = members.assign(measurement=members.measurement.map(shared_ids))
    boots = df.dddG.to_numpy() + corner_bootstrap(shared, incidence)
    exact = a6_geometry(paths, df)
    df = df.drop(columns=features).join(exact)
    historical = permutation_statistics(df, features)
    historical_max = {
        (r["feature"], r["statistic"]): r["p_max_abs_r"] for r in historical
    }
    features = [c for c in df if c.startswith("c_")]
    rows = permutation_statistics(df, features)
    for row in rows:
        row["p_max_abs_r_historical_family"] = historical_max.get(
            (row["feature"], row["statistic"]), np.nan
        )
        x = df[row["feature"]].to_numpy()
        if np.isfinite(row["rho"]):
            abs_stat = row["statistic"] == "absolute"
            for name, draw in (("shared_corner", boots), ("matched_run", matched)):
                rhos = normalized_ranks(abs(x) if abs_stat else x) @ normalized_ranks(
                    abs(draw.T) if abs_stat else draw.T
                )
                row[name + "_lo"], row[name + "_hi"] = np.nanquantile(
                    rhos, [0.025, 0.975]
                )
    for i, row in df.iterrows():
        lo, hi = np.quantile(boots[:, i], [0.025, 0.975])
        rows.append(
            dict(
                record="coupling",
                cycle=i,
                peptide_mutation=row.p,
                tcr_mutation=row.r,
                measured=row.dddG,
                n_matched_runs=n_runs[i],
                spr_source_rows=source_rows[i],
                structural_corner_ids=json.dumps(structural[i]),
                shared_corner_lo=lo,
                shared_corner_hi=hi,
                matched_run_lo=np.quantile(matched[:, i], 0.025),
                matched_run_hi=np.quantile(matched[:, i], 0.975),
                shared_structural_corners=shared.measurement.nunique(),
                status="single_matched_run"
                if n_runs[i] == 1
                else "replicated_matched_runs",
            )
        )
    seq = [c for c in features if c.startswith("c_seq_")]
    from .adjudicate import LOCAL_GEOM_COLS

    rows.extend(
        family_oof(
            df,
            {
                "sequence": seq,
                "sequence_local": seq + ["c_" + c for c in LOCAL_GEOM_COLS],
            },
        )
    )
    return pd.DataFrame(rows)


def affinity(paths):
    d = pd.read_csv(
        paths.woods_figures_dir / "Figure_3_affinity_correlation" / "fig3c_data.csv"
    ).dropna(subset=["Kd_M", "pti_pae_raw"])
    if not d.group.eq("cognate").all():
        raise ValueError("Unexpected affinity labels")
    rows = []
    rng = np.random.default_rng(2026)
    for subset, g in [
        ("overall", d),
        ("class_I", d[d.mhc_class == "I"]),
        ("class_II", d[d.mhc_class == "II"]),
        ("Kd_ge_1uM", d[d.Kd_M >= 1e-6]),
        ("Kd_lt_1uM", d[d.Kd_M < 1e-6]),
    ]:
        x = 31 - g.pti_pae_raw.to_numpy()
        y = g.Kd_M.to_numpy()
        n = len(g)
        draw = rng.integers(n, size=(3999, n))
        a, b = normalized_ranks(x[draw].T), normalized_ranks(y[draw].T)
        bs = (a * b).sum(axis=0)
        lo, hi = np.nanquantile(bs, [0.025, 0.975])
        rows.append(
            dict(
                subset=subset,
                n=n,
                score="31_minus_PAE",
                rho=spearmanr(x, y).statistic,
                lo=lo,
                hi=hi,
                valid_bootstrap=int(np.isfinite(bs).sum()),
                engineered_status="unavailable_in_deposit",
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--cycles",
        type=Path,
        help="Harmonized cycle CSV with system,stratum,r,p,dddG,corners,measurements,c_* features",
    )
    inputs.add_argument(
        "--standard-corners",
        type=Path,
        help="One convention of folded ATLAS/SKEMPI corners keyed by background,r,p (WT for an unedited side)",
    )
    args = parser.parse_args()
    paths = get_paths()
    if args.cycles or args.standard_corners:
        d = (
            pd.read_csv(args.cycles)
            if args.cycles
            else attach_structural_contrasts(
                standard_cycles(paths), pd.read_csv(args.standard_corners)
            )
        )
        features = [c for c in d if c.startswith("c_")]
        from .adjudicate import LOCAL_GEOM_COLS

        seq = [c for c in features if c.startswith("c_seq_")]
        local = [c for c in features if c.removeprefix("c_") in LOCAL_GEOM_COLS]
        records = permutation_statistics(d, features) + family_oof(
            d, {"sequence": seq, "sequence_local": seq + local}
        )
        pd.DataFrame(records).to_csv(
            paths.v2_dir / "tier3_expanded_cycles.csv", index=False
        )
    else:
        a6(paths).to_csv(paths.v2_dir / "tier3_a6_shared_wt_v2.csv", index=False)
        affinity(paths).to_csv(paths.v2_dir / "tier3_woods_kd_audit.csv", index=False)
