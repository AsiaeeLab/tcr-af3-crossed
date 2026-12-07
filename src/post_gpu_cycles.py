"""Map the measured ATLAS and SKEMPI four-corner cycles to exact staged constructs."""

from itertools import product
import json
import re

import numpy as np
import pandas as pd

from . import matched_cycles_v2 as cycles
from .post_gpu_io import Job, sample_table
from .tier2_v2_engine import GLOBAL3, LOCAL3, SEQ

SCAFFOLD = [
    "tcr_mhc_" + k
    for k in (
        "n_res_pairs_45",
        "n_hbond_respairs_da35_strict",
        "n_sc_nonpolar_respairs_cc45",
        "mean_pae",
    )
]


def mutation_keys(edits):
    receptor, ligand = "WT", "WT"
    for edit in edits:
        side = edit[1]
        variant = edit[0] + edit[2:]
        if side == "A":
            ligand = "MHC:" + variant
        else:
            receptor = {"D": "A:", "E": "B:"}[side] + variant
    return receptor, ligand


def cycle_jobs(paths, staged):
    atlas = pd.read_csv(paths.curated_file("atlas_deduplicated_4corner_cycles.csv"))
    sources = {}
    sk = []
    for batch, job, origin in staged:
        if batch in {"b2a", "b2b"}:
            pdb, rest = origin.split(" ", 1)
            r, peptide = rest.rsplit(" ", 1)
            sources[pdb, r, peptide] = job
        elif batch == "b6b":
            pdb, _, edits = origin.partition(" ")
            r, p = mutation_keys(edits.split(",") if edits else [])
            sk.append((job, dict(background=pdb, r=r, p=p)))
    out = {}
    for row in atlas.itertuples():
        pdb = {"A6": "1AO7", "B7": "1BD2", "ILAa1b1": "4MNQ", "TK3": "3MV7"}[
            row.TCRname
        ]
        for r, (p, seq) in product(
            ("WT", row.TCR_mut_key),
            [("WT", row.PEP_wt), (row.PEP_mut_label, row.PEP_mut_seq)],
        ):
            key = (pdb, r, p)
            if row.TCRname == "A6":
                tag = re.sub(r"[^a-z0-9]", "", r.lower())
                job = Job(
                    paths.af3_runs_dir / "arm_c_a6" / "out" / f"a6_{tag}_{seq.lower()}"
                )
            else:
                job = sources.get((pdb, r, seq))
                if job is None:
                    continue
            out[key] = job
    wt_4ftv = dict(background="4FTV", r="WT", p="WT")
    if not any(meta == wt_4ftv for _, meta in sk):
        sk.append((Job(paths.af3_runs_dir / "arm_a_batch1/out/4ftv_off"), wt_4ftv))
    for job, meta in sk:
        key = (meta["background"], meta["r"], meta["p"])
        if key in out and out[key] != job:
            raise ValueError(f"Ambiguous structural source for {key}")
        out[key] = job
    return [(job, dict(zip(("background", "r", "p"), key))) for key, job in out.items()]


def measurement_draws(paths, frame, return_information=False):
    """Center errors at the measured coupling. Draw each assay/construct only once.

    A6 uses the four energies from each matched SPR run. SKEMPI single/WT observations repeated
    by the cycle join are keyed to their assay group. ATLAS uses source-row replicates
    where available, conditioning on the published implied WT for B7.
    """
    atlas_path = paths.atlas_dir / "Mutants.tsv"
    at = pd.read_csv(atlas_path, sep="\t") if atlas_path.is_file() else pd.DataFrame()
    if not at.empty:
        at = at[at.MHC_mut.fillna("WT").str.strip() == "WT"].copy()
        at["r"] = np.where(
            at.TCR_mut.fillna("WT").str.strip() == "WT",
            "WT",
            at.TCR_mut_chain.str.strip() + ":" + at.TCR_mut.str.strip(),
        )
        at["p"] = at.PEP_mut.fillna("WT").str.strip()
        at["energy"] = pd.to_numeric(at.DeltaG_kcal_per_mol, errors="coerce")
    atlas = pd.read_csv(paths.curated_file("atlas_deduplicated_4corner_cycles.csv"))
    a6 = pd.read_csv(paths.curated_file("a6_spr_experiments.csv"))
    sk = pd.read_csv(paths.curated_file("skempi_matched_experiments.csv"))
    observations, members, blocks, cycle_keys = {}, [], {}, []
    for i, v in enumerate(frame.itertuples()):
        keys = v.measurements
        paired_spr = v.system == "A6" and v.stratum.startswith("ATLAS")
        if paired_spr:
            # A shared construct can be measured in several different paired runs.
            # Incidence for purging stays structural, bootstrap IDs are experiment-specific.
            block = f"A6_SPR_{i:03d}"
            keys = [f"{block}:{k}" for k in keys]
            blocks.update(dict.fromkeys(keys, block))
        cycle_keys.append(keys)
        for k, c in zip(keys, [1, -1, -1, 1]):
            members.append(dict(cycle=i, measurement=k, coefficient=c))
        if paired_spr:
            rt, _, matched = cycles.matched_spr_runs(a6, v.r, v.p)
            np.testing.assert_allclose(matched.dddG.mean(), v.dddG, atol=1e-10)
            for e in matched.itertuples():
                er, ep = (e.e1, e.e2) if e.mut1 == rt else (e.e2, e.e1)
                for k, val in zip(keys, [e.e00, er, ep, e.e12]):
                    observations[k, e.source_row] = val
        elif v.stratum.startswith("SKEMPI"):
            for e in sk.itertuples():
                if (
                    not e.pdb.startswith(v.background + "_")
                    or v.stratum != f"SKEMPI_MHC_{e.study}_{e.method}_{e.temperature}"
                    or {e.mut1[1], e.mut2[1]} not in ({"A", "D"}, {"A", "E"})
                    or mutation_keys([e.mut1, e.mut2]) != (v.r, v.p)
                ):
                    continue
                er, ep = (e.e2, e.e1) if e.mut1[1] == "A" else (e.e1, e.e2)
                for k, val in zip(keys, [e.e00, er, ep, e.e12]):
                    # WT and single estimates are shared within the published assay group.
                    rep = e.Index if k == keys[3] else (e.pdb, e.kd_wt)
                    observations[k, str(rep)] = val
        else:
            row = atlas[
                (atlas.TCRname == v.system)
                & (atlas.TCR_mut_key == v.r)
                & (atlas.PEP_mut_label == v.p)
            ].iloc[0]
            for k, r, p, seq, mean in zip(
                keys,
                ["WT", v.r, "WT", v.r],
                ["WT", "WT", v.p, v.p],
                [row.PEP_wt] * 2 + [row.PEP_mut_seq] * 2,
                [row.dG_00, row.dG_01, row.dG_10, row.dG_11],
            ):
                if at.empty:
                    raise FileNotFoundError(atlas_path)
                group = at[
                    (at.TCRname == v.system)
                    & (at.PMID == row.PMID)
                    & (at.r == r)
                    & (at.p == p)
                    & (at.PEPseq == seq)
                ].dropna(subset=["energy"])
                if group.empty and k == keys[0] and v.wt_source.startswith("implied"):
                    observations[k, "implied"] = mean
                else:
                    np.testing.assert_allclose(group.energy.mean(), mean, atol=1e-8)
                    for e in group.itertuples():
                        observations[k, e.Index] = e.energy
    ledger = pd.DataFrame(
        [(k, blocks.get(k, k), str(rep), v) for (k, rep), v in observations.items()],
        columns=["measurement", "block", "replicate", "energy"],
    )
    ledger.energy -= ledger.groupby("measurement").energy.transform("mean")
    draws = (
        cycles.corner_bootstrap(ledger, pd.DataFrame(members)) + frame.dddG.to_numpy()
    )
    if return_information:
        counts = ledger.groupby("measurement").size()
        return draws, [counts.loc[keys].tolist() for keys in cycle_keys]
    return draws


def run_cycles(paths, staged):
    out = paths.v2_dir
    samples = sample_table(
        out / "tier3_corners_5samples.csv", cycle_jobs(paths, staged), scaffold=True
    )
    all_cycles = cycles.standard_cycles(paths)
    available = set(
        zip(samples.get("background", []), samples.get("r", []), samples.get("p", []))
    )
    ready = all_cycles.corners.map(
        lambda ids: all(tuple(json.loads(k)) in available for k in ids)
    )
    frame = all_cycles[ready].reset_index(drop=True)
    features = SEQ + LOCAL3 + GLOBAL3 + SCAFFOLD
    strata = [("atlas27", "ATLAS"), ("skempi19", "SKEMPI")]
    outputs = {name: [] for name, _ in strata}
    oof = []
    if len(frame):
        draws, replicate_counts = measurement_draws(
            paths, frame, return_information=True
        )
        if samples.tcr_mhc_contact_mean_pae.notna().all():
            features = features + ["tcr_mhc_contact_mean_pae"]
        keys = ["background", "r", "p"]
        sequences = samples[keys + ["cdr3b_seq", "pep_seq"]].drop_duplicates()
        for selection, corners in [
            ("top", samples[samples["rank"] == 0]),
            ("mean5", samples.groupby(keys)[features].mean().reset_index()),
            ("medoid", samples[samples.is_medoid == 1]),
        ]:
            corner_features = corners[keys + features].merge(
                sequences, on=keys, validate="one_to_one"
            )
            scored = cycles.attach_structural_contrasts(
                frame, corner_features, denominator=5 if selection == "mean5" else 1
            )
            for name, prefix in strata:
                group = scored[scored.stratum.str.startswith(prefix)]
                if group.empty:
                    continue
                cols = [
                    "c_" + f
                    for f in features
                    if prefix == "SKEMPI" or not f.startswith("tcr_mhc_")
                ]
                records = cycles.permutation_statistics(group, cols)
                errors = draws[:, group.index]
                for r in records:
                    if np.isfinite(r["rho"]):
                        x = group[r["feature"]].to_numpy()
                        y = errors.T
                        if r["statistic"] == "absolute":
                            x, y = abs(x), abs(y)
                        bs = cycles.normalized_ranks(x) @ cycles.normalized_ranks(y)
                        r["measurement_lo"], r["measurement_hi"] = np.nanquantile(
                            bs, [0.025, 0.975]
                        )
                for index, row in group.iterrows():
                    lo, hi = np.quantile(draws[:, index], [0.025, 0.975])
                    counts = replicate_counts[index]
                    replicated = any(n > 1 for n in counts)
                    records.append(
                        dict(
                            record="coupling",
                            **row.to_dict(),
                            measurement_lo=lo,
                            measurement_hi=hi,
                            cycle=index,
                            corner_observation_counts=json.dumps(counts),
                            measurement_resampling="paired_spr_run"
                            if prefix == "ATLAS" and row.system == "A6"
                            else "shared_measurement",
                            measurement_status="conditional_on_observed_replicates"
                            if replicated
                            else "single_observation_per_corner",
                        )
                    )
                outputs[name].extend(dict(selection=selection, **r) for r in records)
            seq = ["c_" + f for f in SEQ]
            # Each interface uses the chemistry of the perturbed molecular partner.
            for pep, mhc in zip(LOCAL3[:2], SCAFFOLD[1:3]):
                scored["interface_" + pep] = scored["c_" + pep].where(
                    scored.stratum.str.startswith("ATLAS"), scored["c_" + mhc]
                )
            sets = {
                "seq3": seq,
                "seq+local": seq + ["interface_" + f for f in LOCAL3[:2]],
            }
            for r in cycles.family_oof(scored, sets):
                v = scored.iloc[r["cycle"]]
                oof.append(
                    dict(**r, selection=selection, r=v.r, p=v.p, stratum=v.stratum)
                )
    for name, _ in strata:
        records = outputs[name] or [
            dict(record="coverage", status="awaiting_complete_cycles", cycles=0)
        ]
        pd.DataFrame(records).to_csv(
            out / f"tier3_{name}_shared_wt_v2.csv", index=False
        )
    predictions = pd.DataFrame(
        oof or [dict(record="coverage", status="awaiting_complete_cycles")]
    )
    predictions.to_csv(out / "tier3_combined46_oof_v2.csv", index=False)
    summary = predictions
    if oof:
        errors = predictions.prediction - predictions.measured
        summary = (
            predictions.assign(squared=errors**2, absolute=errors.abs())
            .groupby(["selection", "scheme", "model"], as_index=False)
            .agg(
                n_cycles=("cycle", "size"),
                n_predicted=("prediction", "count"),
                mse=("squared", "mean"),
                mae=("absolute", "mean"),
            )
        )
        summary["rmse"] = np.sqrt(summary.pop("mse"))
    summary.to_csv(out / "tier3_combined46_oof_summary_v2.csv", index=False)
    atlas = all_cycles[all_cycles.stratum.str.startswith("ATLAS")]
    atlas_vertices = {tuple(json.loads(k)) for keys in atlas.corners for k in keys}
    n_atlas = frame.stratum.str.startswith("ATLAS").sum()
    return {
        "tier3_cycles": (len(frame), len(all_cycles)),
        "tier3_corners": (len(available), 113),
        "tier3_atlas_corners": (len(available & atlas_vertices), 61),
        "tier3_skempi_incremental_corners": (len(available - atlas_vertices), 52),
        "tier3_atlas_cycles": (n_atlas, 27),
        "tier3_skempi_cycles": (len(frame) - n_atlas, 19),
    }
