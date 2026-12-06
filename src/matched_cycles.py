"""Match deposited SKEMPI equilibrium measurements before forming thermodynamic cycles."""

import re

import numpy as np
import pandas as pd

R_KCAL = 1.98720425864083e-3


def skempi_experiments(raw):
    keys = ["#Pdb", "Reference", "Method", "Temperature", "Affinity_wt_parsed"]
    rows = []
    for key, exp in raw.groupby(keys, sort=False):
        pdb, study, method, temperature, wt = key
        temp = float(re.match(r"[0-9.]+", str(temperature))[0])
        # Match author numbering for ATLAS and retain cleaned numbering for SKEMPI.
        for _, double in exp[exp["Mutation(s)_PDB"].str.count(",") == 1].iterrows():
            mutations = double["Mutation(s)_PDB"].split(",")
            singles = [exp[exp["Mutation(s)_PDB"] == mut] for mut in mutations]
            if any(s.empty for s in singles):
                continue
            energies = [R_KCAL * temp * np.log(wt)]
            for s in singles:
                energies.append(R_KCAL * temp * np.log(s["Affinity_mut_parsed"]).mean())
            energies.append(R_KCAL * temp * np.log(double["Affinity_mut_parsed"]))
            e00, e1, e2, e12 = energies
            rows.append(
                dict(
                    pdb=pdb,
                    study=study,
                    method=method,
                    temperature=temp,
                    kd_wt=wt,
                    mut1=mutations[0],
                    mut2=mutations[1],
                    cleaned=double["Mutation(s)_cleaned"],
                    e00=e00,
                    e1=e1,
                    e2=e2,
                    e12=e12,
                    dddG=e12 + e00 - e1 - e2,
                    cross_group=(mutations[0][1] in pdb.split("_")[1])
                    != (mutations[1][1] in pdb.split("_")[1]),
                )
            )
    return pd.DataFrame(rows)


def native_a6_experiments(raw, temperature):
    """SKEMPI stores each fitted SPR cycle in a contiguous single/single/double triplet.

    WT Kd alone is not a run identifier: rounded values recur across different runs.
    Check the two single identities, WT affinity, method and temperature at each double.
    """
    raw = raw.reset_index(drop=True)
    a6 = raw[(raw["#Pdb"] == "1AO7_ABC_DE") & (raw.Reference.astype(str) == "23736024")]
    rows = []
    for i, d in a6.iterrows():
        muts = d["Mutation(s)_PDB"].split(",")
        if len(muts) != 2 or {m[1] for m in muts}.isdisjoint({"C"}):
            continue
        group = raw.iloc[i - 2 : i + 1]
        assert group["Mutation(s)_PDB"].tolist() == [*muts, ",".join(muts)]
        assert (
            group[
                ["#Pdb", "Reference", "Method", "Temperature", "Affinity_wt_parsed"]
            ].nunique()
            == 1
        ).all()
        kd = [d.Affinity_wt_parsed, *group.Affinity_mut_parsed]
        e00, e1, e2, e12 = R_KCAL * temperature * np.log(kd)
        rows.append(
            dict(
                mut1=muts[0],
                mut2=muts[1],
                e00=e00,
                e1=e1,
                e2=e2,
                e12=e12,
                kd00=kd[0],
                kd1=kd[1],
                kd2=kd[2],
                kd12=kd[3],
                temperature=temperature,
                source_row=i,
                dddG=e12 + e00 - e1 - e2,
            )
        )
    return pd.DataFrame(rows)


def match_native_a6(candidates, native):
    """Replace nominal A6 labels using native 1AO7 experiments (PMID 23736024)."""
    a6 = (candidates.TCRname == "A6") & (candidates.PMID == 23736024)
    corrected = []
    for _, row in candidates[a6].iterrows():
        pep = row.PEP_mut_label
        chain, tcr = row.TCR_mut_key.split(":")
        mut_p = pep[0] + "C" + pep[1:]
        mut_r = tcr[0] + {"A": "D", "B": "E"}[chain] + tcr[1:]
        matches = native[
            ((native.mut1 == mut_r) & (native.mut2 == mut_p))
            | ((native.mut1 == mut_p) & (native.mut2 == mut_r))
        ]
        if matches.empty:
            if (pep, row.TCR_mut_key) in {("Y8F", "B:E30A"), ("Y8A", "B:L98A")}:
                continue  # Corresponding SPR cycles used a difluorinated peptide background.
            raise ValueError(f"Missing native experiment for {pep}, {row.TCR_mut_key}")
        energies = []
        for m in matches.itertuples():
            e_p, e_r = (m.e1, m.e2) if m.mut1 == mut_p else (m.e2, m.e1)
            energies.append([m.e00, e_p, e_r, m.e12])
        row = row.copy()
        row[["dG_00", "dG_10", "dG_01", "dG_11"]] = np.mean(energies, axis=0)
        row["dddG_kcal"] = matches.dddG.mean()
        row["abs_dddG_kcal"] = abs(row["dddG_kcal"])
        row["wt_source"] = "experiment_matched_1AO7"
        row["n_matched_experiments"] = len(matches)
        corrected.append(row)
    return pd.concat([pd.DataFrame(corrected), candidates[~a6]], ignore_index=True)


def read_matched_atlas_cycles(curated_dir, atlas_dir):
    cycles = pd.read_csv(curated_dir / "atlas_deduplicated_4corner_cycles.csv")
    target = (cycles.TCRname == "A6") & (cycles.PMID == 23736024)
    if cycles.loc[target, "wt_source"].eq("experiment_matched_1AO7").all():
        return cycles
    # Earlier exports pooled measurements. Reconstruct their labels from the source records.
    experiments = pd.read_csv(curated_dir / "skempi2_tcr_valid.csv")
    atlas = pd.read_csv(atlas_dir / "Mutants.tsv", sep="\t")
    (temp,) = (
        atlas.loc[(atlas.TCRname == "A6") & (atlas.PMID == 23736024), "Temperature_K"]
        .dropna()
        .unique()
    )
    return match_native_a6(cycles, native_a6_experiments(experiments, float(temp)))


def matched_skempi_summary(experiments):
    from scipy.stats import mannwhitneyu

    # Average signed couplings across matched experiments on one structure/mutation pair.
    keys = ["pdb", "cleaned", "cross_group"]
    cycles = experiments.groupby(keys).dddG.mean().abs().reset_index()
    cross = cycles[cycles.cross_group].dddG
    within = cycles[~cycles.cross_group].dddG
    study = experiments[
        experiments.cross_group & (experiments.study.astype(str) == "23736024")
    ]
    return dict(
        cross_n=len(cross),
        within_n=len(within),
        cross_median=cross.median(),
        within_median=within.median(),
        cross_ge05=int((cross >= 0.5).sum()),
        p=mannwhitneyu(cross, within, alternative="greater").pvalue,
        cross_from_a6_study=len(study.drop_duplicates(keys)),
        cross_values=cross.tolist(),
        within_values=within.tolist(),
    )
