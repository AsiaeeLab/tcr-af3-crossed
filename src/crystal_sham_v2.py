"""Paired three-seed sham on a common resolved atom mask for each crystal pair and mode."""

from functools import lru_cache
from itertools import combinations
import hashlib
import json

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

from .extract_3d_features import (
    _ALIGNER,
    apply_transform,
    compute_kabsch_transform,
    load_complex_chains,
)
from .post_gpu_io import Job

METRICS = (
    "pep_ca_rmsd",
    "cdr3_ca_rmsd",
    "contact_jaccard_turnover",
    "cdr3a_ca_rmsd",
    "cdr3b_ca_rmsd",
)
HISTORICAL = ("phase0_bench24", "arm_a_batch1", "arm_a_new2026")
ADDITIONS = [("7NME", "7NMG", 4), ("7N2N", "7N2O", 6)]


def historical_job(paths, pdb, mode, seed=1):
    name = pdb.lower() + "_" + mode + (f"_s{seed}" if seed != 1 else "")
    for batch in HISTORICAL:
        folder = paths.af3_runs_dir / batch / "out" / name
        if folder.is_dir():
            return Job(folder, seed)
    return None


def _exact_input(paths, row, tcr):
    """Check previously unaudited pairs by masking only the intended change in the input."""
    inputs = []
    for n, pdb in enumerate([row.pdb_wt, row.pdb_mut], start=1):
        job = historical_job(paths, pdb, "off") if paths.af3_runs_dir else None
        if job is None:
            return pd.NA
        file = job.folder.parents[1] / "inputs" / (job.name + ".json")
        if not file.is_file():
            file = job.folder / (job.name + "_data.json")
        if not file.is_file():
            return pd.NA
        d = {
            s["protein"]["id"]: s["protein"]["sequence"]
            for s in json.loads(file.read_bytes())["sequences"]
        }
        if row.pair_class == "peptide_mutant":
            (peptide,) = [k for k in d if len(d[k]) <= 25]
            d[peptide] = "*"
        else:
            for chain in ("a", "b"):
                loop = tcr.loc[(row.pdb_wt, row.pdb_mut), f"cdr3{chain}_{n}"]
                if any(loop in seq for seq in d.values()):
                    (k,) = [k for k in d if loop in d[k]]
                    d[k] = d[k].replace(loop, "*")
                else:
                    return pd.NA
        inputs.append(d)
    return inputs[0] == inputs[1]


def pair_design(paths):
    def result(sub):
        src = paths.results_dir / sub
        return pd.read_csv(src if src.is_file() else paths.repo_root / "results" / sub)

    df = result("audit_r1/tcr3d_22pair_release_provenance.csv")[
        [
            "pdb_wt",
            "pdb_mut",
            "pair_class",
            "both_post_release_2021_09_30",
            "n_res_diff",
        ]
    ]
    df = df.rename(columns={"both_post_release_2021_09_30": "post_cutoff_only"})
    edits = result("remediation/crystal_input_edit_distances.csv").set_index(
        ["wt", "mut"]
    )
    tcr = pd.read_csv(paths.curated_file("tcr3d_tcr_mutant_pairs.csv")).set_index(
        ["pdb_wt", "pdb_mut"]
    )
    df["exact_non_target_input_match"] = [
        not edits.loc[(r.pdb_wt, r.pdb_mut), "other_chains_changed"]
        if (r.pdb_wt, r.pdb_mut) in edits.index
        else _exact_input(paths, r, tcr)
        for r in df.itertuples()
    ]
    df["historical_22"] = True
    for wt, mut, count in ADDITIONS:
        df.loc[len(df)] = [wt, mut, "peptide_mutant", True, count, True, False]
    include = ~((df.pdb_wt == "9PBG") & (df.pdb_mut == "9PBH"))
    df["historical_21_no_9pbg"] = df.historical_22 & include
    df["expanded_24"] = True
    df["expanded_23_no_9pbg"] = include
    df["single_substitution_only"] = df.n_res_diff == 1
    graph = nx.from_pandas_edgelist(df, "pdb_wt", "pdb_mut")
    labels = {p: min(comp) for comp in nx.connected_components(graph) for p in comp}
    df["component"] = df.pdb_wt.map(labels)
    return df


def paired_inference(differences, components, draws=3999, seed=2026):
    """Two-sided conditional signed-rank tests, including exact midranks for ties."""
    x = np.asarray(differences, dtype=float)
    groups, labels = np.unique(components, return_inverse=True)
    if not x.size or x.ndim != 1 or len(x) != len(labels) or not np.isfinite(x).all():
        raise ValueError(
            "Expected finite paired differences with a component for every pair"
        )
    nz = x != 0
    ranks = (2 * rankdata(abs(x[nz]))).astype(int)
    signed = np.sign(x[nz]).astype(int) * ranks
    observed = abs(signed.sum())
    # Subset-sum distribution of twice the positive-rank sum (integer even with ties).
    counts = np.array([1], dtype=np.int64)
    for rank in ranks:
        counts = np.pad(counts, (0, rank)) + np.pad(counts, (rank, 0))
    p = (
        counts[abs(2 * np.arange(len(counts)) - ranks.sum()) >= observed].sum()
        / counts.sum()
    )
    component_sums = np.bincount(labels[nz], weights=signed, minlength=len(groups))
    assignments = np.zeros(1)
    for value in component_sums:
        assignments = np.r_[assignments + value, assignments - value]
    rng = np.random.default_rng(seed)
    # Repeat all pairs of a sampled component, preserving unequal component sizes.
    order = np.argsort(x)
    multiplicities = rng.multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=draws
    )
    counts_by_value = np.cumsum(multiplicities[:, labels[order]], axis=1)
    n = counts_by_value[:, -1:]
    left = (counts_by_value <= (n - 1) // 2).sum(axis=1)
    right = (counts_by_value <= n // 2).sum(axis=1)
    medians = (x[order[left]] + x[order[right]]) / 2
    _, sizes = np.unique(ranks, return_counts=True)
    lo, hi = np.quantile(medians, [0.025, 0.975])
    return dict(
        n_pairs=len(x),
        n_components=len(groups),
        zeros=int((~nz).sum()),
        tied_rank_groups=int((sizes > 1).sum()),
        tied_observations=int(sizes[sizes > 1].sum()),
        wilcoxon_w=min(ranks[signed > 0].sum(), ranks[signed < 0].sum()) / 2,
        wilcoxon_exact_p=p,
        component_assignments=len(assignments),
        component_exact_p=np.mean(abs(assignments) >= observed),
        median_difference=np.median(x),
        component_ci_lo=lo,
        component_ci_hi=hi,
    )


def matched_geometry(structures):
    """Intersect alignment columns and named heavy atoms across *all* samples and crystals.

    The first entry is the experimental WT. Groove numbering is its resolved author
    numbering. Receptor/ligand roles, rather than a fixed author ID, identify the
    biological chains in deposits with a chain permutation or multiple docked copies.
    """
    ref = structures[0]
    masks, aligned = {}, {}
    for role in ("MHC", "PEP", "TCRA", "TCRB"):
        base = ref[role]
        mappings = []
        for chains in structures:
            chain = chains[role]
            if role == "PEP" and all(
                "label_seq_id" in r.xtra for r in base.residues + chain.residues
            ):
                index = {
                    r.xtra["label_seq_id"]: j for j, r in enumerate(chain.residues)
                }
                pairs = (
                    (i, index.get(r.xtra["label_seq_id"], -1))
                    for i, r in enumerate(base.residues)
                )
            elif role == "PEP" and len(chain.seq) == len(base.seq):
                pairs = enumerate(range(len(base.seq)))
            else:
                pairs = zip(*_ALIGNER.align(base.seq, chain.seq)[0].indices)
            valid = {}
            for i, j in pairs:
                if min(i, j) < 0:
                    continue
                if role == "MHC" and (
                    not 1 <= base.residues[i].id[1] <= 180
                    or base.seq[i] != chain.seq[j]
                ):
                    continue
                if role in ("TCRA", "TCRB"):
                    if (
                        chain.cdr3_range is None
                        or not chain.cdr3_range[0] <= j < chain.cdr3_range[1]
                    ):
                        continue
                valid[i] = chain.residues[j]
            mappings.append(valid)
        positions = sorted(set.intersection(*(set(m) for m in mappings)))
        if len(positions) < (3 if role == "MHC" else 1):
            raise ValueError(f"Insufficient shared {role} mask")
        mask = []
        for pos in positions:
            names = set.intersection(
                *(
                    {(a.name, a.element) for a in m[pos] if a.element not in ("D", "H")}
                    for m in mappings
                )
            )
            mask.extend(
                (pos, atom)
                for atom, _ in sorted(names)
                if role != "MHC" or atom == "CA"
            )
        masks[role] = mask
        aligned[role] = np.array(
            [[m[pos][a].coord for pos, a in mask] for m in mappings], dtype=float
        )
    cas = {
        r: aligned[r][:, [i for i, (_, a) in enumerate(m) if a == "CA"]]
        for r, m in masks.items()
    }
    contacts = []
    for j in range(len(structures)):
        pep_tree = cKDTree(aligned["PEP"][j])
        pairs = set()
        for role in ("TCRA", "TCRB"):
            d = cKDTree(aligned[role][j]).sparse_distance_matrix(
                pep_tree, 4.5, output_type="coo_matrix"
            )
            pairs.update(
                (role, masks[role][i][0], masks["PEP"][k][0])
                for i, k, v in zip(d.row, d.col, d.data)
                if v < 4.5
            )
        contacts.append(pairs)
    return cas, contacts, masks


def distances(cas, contacts, i, j):
    transform = compute_kabsch_transform(cas["MHC"][j], cas["MHC"][i])
    delta = {
        role: apply_transform(cas[role][j], *transform) - cas[role][i]
        for role in ("PEP", "TCRA", "TCRB")
    }

    def rms(x):
        return np.sqrt(np.mean(np.sum(x * x, axis=1)))

    a, b = contacts[i], contacts[j]
    return np.array(
        [
            rms(delta["PEP"]),
            rms(np.vstack((delta["TCRA"], delta["TCRB"]))),
            1 - len(a & b) / len(a | b) if a | b else 0,
            rms(delta["TCRA"]),
            rms(delta["TCRB"]),
        ]
    ), delta["PEP"]


def _load_crystal_chains(file):
    return load_complex_chains(file, preferred_mhc_chain="A")


def folded_input_signature(job):
    """Hash the realized construct including its ordered chains, MSAs and templates."""
    doc = json.loads((job.folder / (job.name + "_data.json")).read_bytes())
    if doc["modelSeeds"] != [job.seed]:
        raise ValueError(f"Folded input/ranking seed mismatch for {job.name}")
    fields = {
        k: doc[k]
        for k in ("sequences", "bondedAtomPairs", "userCCD", "userCCDPath")
        if k in doc
    }
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def measure_pair(files, loader=_load_crystal_chains):
    # crystal WT, crystal mutant, then four banks in rank order: WT1, WT2, WT3, mutant1.
    if len(files) != 22:
        raise ValueError("Expected two crystals and four five-sample AF3 jobs")
    chains = [loader(p) for p in files]
    ca, contacts, masks = matched_geometry(chains)
    starts = [2, 7, 12, 17]

    def dist(i, j):
        return distances(ca, contacts, i, j)[0]

    inter_seed = {
        (i, j): dist(starts[i], starts[j]) for i, j in combinations(range(3), 2)
    }
    sham = np.median(list(inter_seed.values()), axis=0)
    within = [
        np.median([dist(i, j) for i, j in combinations(range(k, k + 5), 2)], axis=0)
        for k in starts
    ]
    cryst, delta = distances(ca, contacts, 0, 1)
    af3, pred = distances(ca, contacts, starts[0], starts[-1])
    rotation, _, _ = compute_kabsch_transform(ca["MHC"][starts[0]], ca["MHC"][0])
    pred = pred @ rotation.T
    denom = np.linalg.norm(delta) * np.linalg.norm(pred)
    cosine = np.vdot(delta, pred) / denom if denom > 1e-12 else np.nan
    per_position = []
    for a, b in zip(delta, pred):
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        per_position.append(float(a @ b / norm) if norm > 1e-12 else None)
    ref_pep = chains[0]["PEP"].residues
    positions = [
        ref_pep[i].xtra.get("label_seq_id", ref_pep[i].id[1])
        for i, a in masks["PEP"]
        if a == "CA"
    ]
    audit = dict(
        mask_sha256=hashlib.sha256(repr(masks).encode()).hexdigest(),
        mhc_chain_cryst=chains[0]["MHC"].chain_id,
        mhc_chain_af3=chains[2]["MHC"].chain_id,
        mhc_chain_cryst_mut=chains[1]["MHC"].chain_id,
        mhc_chain_af3_mut=chains[17]["MHC"].chain_id,
        **{"n_" + r.lower() + "_ca": v.shape[1] for r, v in ca.items()},
        n_matched_heavy_atoms=sum(map(len, masks.values())),
    )
    return [
        dict(
            metric=metric,
            d_sham=sham[k],
            d_cryst=cryst[k],
            d_af3=af3[k],
            cryst_minus_sham=cryst[k] - sham[k],
            af3_minus_sham=af3[k] - sham[k],
            pep_displacement_cosine=cosine,
            **audit,
            peptide_position_cosines=json.dumps(per_position) if k == 0 else None,
            peptide_reference_positions=json.dumps(positions) if k == 0 else None,
            **{f"sham_s{i + 1}_s{j + 1}": v[k] for (i, j), v in inter_seed.items()},
            **{
                f"within_{name}_median": v[k]
                for name, v in zip(["wt_s1", "wt_s2", "wt_s3", "mut_s1"], within)
            },
        )
        for k, metric in enumerate(METRICS)
    ]


def run_crystal(paths, staged):
    df = pair_design(paths)
    lookup = {
        job.name: job for batch, job, _ in staged if batch in {"b1", "b1c", "b6a"}
    }
    loader = lru_cache(maxsize=22)(_load_crystal_chains)
    signature = lru_cache(maxsize=128)(folded_input_signature)
    rows, summary = [], []
    cohorts = [
        "historical_22",
        "historical_21_no_9pbg",
        "expanded_24",
        "expanded_23_no_9pbg",
    ]
    subsets = [
        "post_cutoff_only",
        "single_substitution_only",
        "exact_non_target_input_match",
    ]
    for v in df.itertuples(index=False):
        for mode in ("off", "on"):
            top_samples, wt_jobs = {}, []
            crystals = [paths.rcsb_dir / (p + ".cif") for p in (v.pdb_wt, v.pdb_mut)]
            files, missing = (
                list(crystals),
                [p.name for p in crystals if not p.is_file()],
            )
            for pdb, seed in [(v.pdb_wt, s) for s in (1, 2, 3)] + [(v.pdb_mut, 1)]:
                name = f"{pdb.lower()}_{mode}_s{seed}"
                job = lookup.get(name) or historical_job(paths, pdb, mode, seed)
                samples = job.samples() if job else []
                if samples and (job.folder / (job.name + "_data.json")).is_file():
                    files.extend(cif for _, cif, _, _ in samples)
                    top_samples[
                        ("wt" if pdb == v.pdb_wt else "mut") + f"_s{seed}_top_sample"
                    ] = samples[0][0]
                    if pdb == v.pdb_wt:
                        wt_jobs.append(job)
                else:
                    missing.append(name)
            if len(wt_jobs) == 3:
                signatures = {signature(job) for job in wt_jobs}
                if len(signatures) != 1:
                    raise ValueError(
                        f"WT seeds have different realized inputs for {v.pdb_wt} {mode}"
                    )
                top_samples["wt_input_sha256"] = signatures.pop()
            measures = (
                [dict(status="pending", missing="|".join(missing))]
                if missing
                else [dict(status="complete", **r) for r in measure_pair(files, loader)]
            )
            rows.extend(
                dict(**v._asdict(), mode=mode, **top_samples, **r) for r in measures
            )
    loader.cache_clear()
    data = pd.DataFrame(rows)
    data.to_csv(paths.v2_dir / "tier4_crystal_sham_per_pair.csv", index=False)
    done = data[data.status == "complete"]
    for cohort in cohorts:
        for subset in ["all", *subsets]:
            eligible = df[cohort] & (
                True if subset == "all" else df[subset].fillna(False)
            )
            for mode in ("off", "on"):
                sub = done[done[cohort] & (done["mode"] == mode)]
                if subset != "all":
                    sub = sub[sub[subset].fillna(False).astype(bool)]
                common = dict(
                    cohort=cohort,
                    subset=subset,
                    mode=mode,
                    expected_pairs=int(eligible.sum()),
                    expected_components=df.loc[eligible, "component"].nunique(),
                )
                if sub.empty:
                    summary.append(dict(**common, n_pairs=0, status="pending"))
                    continue
                for metric, group in sub.groupby("metric"):
                    rho = (
                        spearmanr(group.d_af3, group.d_cryst).statistic
                        if min(group.d_af3.nunique(), group.d_cryst.nunique()) > 1
                        else np.nan
                    )
                    for effect in ("af3_minus_sham", "cryst_minus_sham"):
                        summary.append(
                            dict(
                                **common,
                                metric=metric,
                                contrast=effect,
                                spearman_rho=rho,
                                median_pep_cosine=group.pep_displacement_cosine.median(),
                                status="complete"
                                if len(group) == eligible.sum()
                                else "partial",
                                **paired_inference(group[effect], group.component),
                            )
                        )
    pd.DataFrame(summary).to_csv(
        paths.v2_dir / "tier4_crystal_sham_summary.csv", index=False
    )
    return {
        "tier4_pair_modes": (
            len(done.drop_duplicates(["pdb_wt", "pdb_mut", "mode"])),
            2 * len(df),
        )
    }
