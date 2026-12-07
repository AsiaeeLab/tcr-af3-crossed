"""Deposited predictor errors, release-date splits, and coordinate-level IMGT loop errors.

Regional analysis needs ANARCI (IMGT scheme) and hmmscan on PATH. Crystal copy
IDs are restricted to the benchmark's selected reference complex. All distances
are in angstroms. Both fits use identical resolved residue correspondences.
"""

import argparse
import json
from functools import lru_cache
import re

import numpy as np
import pandas as pd
from Bio.PDB import FastMMCIFParser

from .config import get_paths
from .extract_3d_features import (
    AA3TO1,
    _ALIGNER,
    apply_transform,
    compute_kabsch_transform,
)

AF3_CUTOFF = "2021-09-30"
COMMON_CUTOFF = "2023-06-01"
PREDICTORS = {
    "af3": ("af3", AF3_CUTOFF),
    "boltz2": ("boltz", COMMON_CUTOFF),
    "chai1": ("chai", "2021-01-12"),
    "af23": ("af23", AF3_CUTOFF),
    "tcrmodel2": ("tcrmodel2", AF3_CUTOFF),
    "tfold": ("tfold", AF3_CUTOFF),
}
METRICS = ["rmsd_MHC_B2M", "rmsd_CDR_TCRA", "rmsd_CDR_TCRB"]
# Ascunce-París et al., Methods 4.2, doi:10.3389/fimmu.2026.1869810.
PUBLISHED_CUTOFFS = {"tcrmodel2": "2018-04-30", "tfold": "2022-01-01"}


def metadata(paths):
    m = pd.read_csv(paths.tcr3d_dir / "tcr_complexes_data.tsv", sep="\t")
    m = m.set_index(m.PDB_ID.str.lower()).rename_axis("pdb_id")
    # Paired CDR3 clonotype and exact peptide-MHC families; missing chain calls
    # fall back to the deposited receptor name. Family IDs are shared across periods.
    m["receptor"] = (m.CDR3_alpha + "|" + m.CDR3_beta).fillna(m.TCR_name)
    m["phla"] = m.Epitope + "|" + m.MHC_allele
    return m[["Release_date", "receptor", "phla"]]


def weighted_medians(values, weights):
    order = np.argsort(values)
    cw = np.cumsum(weights[:, order], axis=1)
    return values[order][np.argmax(cw >= cw[:, -1, None] / 2, axis=1)]


def period_summary(df, metrics, cutoff, n_boot=1999):
    g = df.reset_index(drop=True)
    if g[["receptor", "phla", "Release_date"]].isna().any().any():
        raise ValueError("Missing bootstrap family or release date")
    rng = np.random.default_rng(2026)
    w = np.ones((n_boot, len(g)))
    for col in ("receptor", "phla"):
        codes, keys = pd.factorize(g[col], sort=True)
        w *= rng.exponential(size=(n_boot, len(keys)))[:, codes]
    post = (g.Release_date > cutoff).to_numpy()
    rows = []
    for metric in metrics:
        s = g[metric].to_numpy()
        estimates, boots = {}, {}
        for name, mask in [("pre", ~post), ("post", post)]:
            use = mask & np.isfinite(s)
            if not use.any():
                break
            estimates[name] = np.median(s[use])
            boots[name] = weighted_medians(s[use], w[:, use])
            lo, hi = np.quantile(boots[name], [0.025, 0.975])
            rows.append(
                dict(
                    period=name,
                    metric=metric,
                    n=int(use.sum()),
                    value=estimates[name],
                    lo=lo,
                    hi=hi,
                )
            )
        if len(boots) == 2:
            lo, hi = np.quantile(boots["post"] - boots["pre"], [0.025, 0.975])
            rows.append(
                dict(
                    period="post_minus_pre",
                    metric=metric,
                    n=int(np.isfinite(s).sum()),
                    value=estimates["post"] - estimates["pre"],
                    lo=lo,
                    hi=hi,
                )
            )
    return rows


def predictor_tables(paths):
    meta = metadata(paths)
    frames = []
    for predictor, (stem, _) in PREDICTORS.items():
        d = pd.read_csv(paths.benchmark_dir / f"{stem}_model_crystal.csv")
        if (
            d.duplicated(["pdb_id", "model_number"]).any()
            or not d.groupby("pdb_id").size().eq(5).all()
        ):
            raise ValueError(f"Unexpected five-model records for {predictor}")
        med = d.groupby("pdb_id")[METRICS].median()
        samples = d.sort_values(["pdb_id", "model_number"]).groupby("pdb_id")
        distributions = pd.DataFrame(
            {
                f"samples_{col}": samples[col].apply(
                    lambda series: json.dumps(
                        [v if pd.notna(v) else None for v in series]
                    )
                )
                for col in ["model_number", *METRICS]
            }
        )
        med["selection"] = "five_model_median"
        med["model_number"] = np.nan
        rows = [med.reset_index()]
        if predictor == "af3":
            ranks = []
            for pdb in med.index:
                rank = pd.read_csv(
                    paths.precomp_af3_pdb_dir / pdb / f"{pdb}_ranking_scores.csv"
                )
                ranks.append((pdb, rank.loc[rank.ranking_score.idxmax(), "sample"]))
            top = d.merge(
                pd.DataFrame(ranks, columns=["pdb_id", "model_number"]),
                validate="one_to_one",
            )
            rows.append(top.assign(selection="top_ranked"))
        for x in rows:
            x = x[["pdb_id", "selection", "model_number", *METRICS]].copy()
            x = x.join(distributions, on="pdb_id")
            x["rank_source"] = (
                "AF3 ranking_scores.csv"
                if predictor == "af3"
                else "no verified ID-to-confidence-rank mapping"
            )
            x["predictor"] = predictor
            x["mean_cdr3"] = (x[METRICS[1]] + x[METRICS[2]]) / 2
            x["paired_gap"] = x.mean_cdr3 - x[METRICS[0]]
            frames.append(x)
    per = pd.concat(frames, ignore_index=True).join(
        meta, on="pdb_id", validate="many_to_one"
    )
    med = per[per.selection == "five_model_median"].dropna(subset=METRICS)
    common = set(med.groupby("pdb_id").predictor.nunique().loc[lambda n: n == 6].index)
    per["common_complete"] = per.pdb_id.isin(common)
    per["requested_cutoff"] = per.predictor.map(
        {k: v[1] for k, v in PREDICTORS.items()}
    )
    per["requested_post"] = per.Release_date > per.requested_cutoff
    per["published_cutoff"] = per.predictor.map(PUBLISHED_CUTOFFS).fillna(
        per.requested_cutoff
    )
    per["published_post"] = per.Release_date > per.published_cutoff
    per["common_post"] = per.Release_date > COMMON_CUTOFF
    summary = []
    for (method, selection), g in per.groupby(["predictor", "selection"]):
        splits = [
            ("common_complete", COMMON_CUTOFF, g[g.common_complete]),
            ("requested_all", PREDICTORS[method][1], g),
        ]
        if method in PUBLISHED_CUTOFFS:
            splits.append(("published_all", PUBLISHED_CUTOFFS[method], g))
        for cohort, cut, sub in splits:
            for row in period_summary(sub, METRICS + ["mean_cdr3", "paired_gap"], cut):
                summary.append(
                    dict(
                        predictor=method,
                        selection=selection,
                        cohort=cohort,
                        cutoff=cut,
                        **row,
                    )
                )
    per.to_csv(paths.v2_dir / "tier4_six_predictors_per_pdb.csv", index=False)
    pd.DataFrame(summary).to_csv(
        paths.v2_dir / "tier4_six_predictors_summary.csv", index=False
    )


def woods_rmsd_summary(frames):
    """Pair per-PDB estimates before computing either predictor's median."""
    group = ["pdb", "mhc_class", "pdb_date"]
    estimates = {}
    for model, raw in frames.items():
        slots = []
        # Columns are confidence-rank slots. Aggregate ranks within source row,
        # replicate rows within job, and finally jobs within each PDB.
        for region in ("docking", "cdr", "peptide", "mhc", "tcr"):
            fields = [f"{region}_rmsd_{model}_{i}" for i in range(5)]
            sample = raw[fields].astype(float)
            sample = sample.where(np.isfinite(sample))
            for selection, value in (
                ("five_rank_slot_median", sample.median(axis=1)),
                ("deposited_rank_zero", sample.iloc[:, 0]),
            ):
                jobs = (
                    raw.assign(value=value).groupby(group + ["job_name"]).value.median()
                )
                pdb = jobs.groupby(group).median().rename(model).reset_index()
                slots.append(pdb.assign(metric=region + "_rmsd", selection=selection))
        estimates[model] = pd.concat(slots)
    keys = group + ["metric", "selection"]
    paired = estimates["af3"].merge(estimates["boltz"], on=keys, validate="one_to_one")
    common = set(frames["af3"].pdb) & set(frames["boltz"].pdb)
    if set(paired.pdb) != common:
        raise ValueError(
            "Inconsistent release date or class for paired Woods structures"
        )
    paired["af3_minus_boltz"] = paired.af3 - paired.boltz
    rows = []
    for cutoff_model, cutoff in (("af3", AF3_CUTOFF), ("boltz", COMMON_CUTOFF)):
        period = np.where(
            paired.pdb_date.dt.strftime("%Y-%m-%d") > cutoff, "post", "pre"
        )
        for (metric, sel, cls, when), g in paired.groupby(
            ["metric", "selection", "mhc_class", period]
        ):
            finite = g.dropna(subset=["af3", "boltz"])
            for model in ("af3", "boltz", "af3_minus_boltz"):
                info = dict(source="paired_PDBs")
                if model in frames:
                    records = frames[model].loc[frames[model].pdb.isin(g.pdb)]
                    info.update(
                        source=f"pdb_triad.{model}_rmsd.parquet",
                        n_source_rows=len(records),
                        n_jobs=records.job_name.nunique(),
                    )
                rows.append(
                    dict(
                        model=model,
                        metric=metric,
                        selection=sel,
                        mhc_class=cls,
                        cutoff_model=cutoff_model,
                        cutoff=cutoff,
                        period=when,
                        n_pdb=len(g),
                        n_finite=len(finite),
                        median=finite[model].median(),
                        unit="angstrom",
                        **info,
                    )
                )
    return rows


def woods_tables(paths):
    base = paths.woods_data_dir
    frames = {
        m: pd.read_parquet(base / f"pdb_triad.{m}_rmsd.parquet")
        for m in ("af3", "boltz")
    }
    rows = woods_rmsd_summary(frames)
    d = pd.read_csv(base / "dihedral_validation_classI_v2.csv")
    dates = frames["af3"].drop_duplicates("pdb").set_index("pdb").pdb_date
    if not (d.pdb.map(dates).dt.strftime("%Y-%m-%d") > AF3_CUTOFF).all():
        raise ValueError("Dihedral release-date stratum changed")
    for col in d.filter(regex=r"tcr_[12]_cdr[123]_dihed_mean$"):
        # Upstream first takes abs((pred-exp+180)%360-180) for each torsion.
        # These are unsigned angular distances; their median is linear on [0,180].
        if not d[col].dropna().between(0, 180).all():
            raise ValueError("Unexpected angular distance")
        rows.append(
            dict(
                model="af3",
                metric=col,
                cutoff_model="af3",
                cutoff=AF3_CUTOFF,
                mhc_class="I",
                period="post",
                n_pdb=d.pdb.nunique(),
                n_finite=d[col].count(),
                median=d[col].median(),
                unit="degrees",
                source="dihedral_validation_classI_v2.csv",
            )
        )
    pd.DataFrame(rows).to_csv(
        paths.v2_dir / "tier4_woods_boltz_and_dihedrals.csv", index=False
    )


def imgt_region(n):
    if 27 <= n <= 38:
        return "cdr1"
    if 56 <= n <= 65:
        return "cdr2"
    if 105 <= n <= 117:
        return "cdr3"
    if 1 <= n <= 128:
        return "framework"
    return None


@lru_cache(maxsize=None)
def numbered_regions(seq, expected):
    from anarci import anarci

    # Shared TRAV/DV genes can score highest against the delta HMM in a
    # deposited alpha chain. Both profiles use the same IMGT position scheme.
    allowed = {"A", "D"} if expected == "A" else {"B"}
    numbers, details, _ = anarci(
        [("tcr", seq)], scheme="imgt", allow=allowed, ncpu=1, bit_score_threshold=50
    )
    if not numbers[0] or details[0][0]["chain_type"] not in allowed:
        raise ValueError(f"Unnumbered TCR {expected} domain")
    numbering, start, _ = numbers[0][0]
    return map_numbered_regions(seq, numbering, start), details[0][0]["chain_type"]


def map_numbered_regions(seq, numbering, start):
    """Map IMGT alignment states, including insertions, to ungapped sequence indices."""
    result = {}
    for (n, _), aa in numbering:
        if aa != "-":
            if seq[start] != aa:
                raise ValueError("ANARCI sequence index mismatch")
            result[start] = imgt_region(n)
            start += 1
    return result


def ca_chains(cif):
    model = FastMMCIFParser(QUIET=True).get_structure("complex", str(cif))[0]
    out = {}
    for chain in model:
        res = [r for r in chain if "CA" in r and r.resname in AA3TO1]
        if res:
            out[chain.id] = (
                "".join(AA3TO1[r.resname] for r in res),
                np.array([r["CA"].coord for r in res], dtype=float),
            )
    return out


def matched_indices(left, right):
    aln = _ALIGNER.align(left, right)[0]
    i, j = aln.indices
    valid = (i >= 0) & (j >= 0)
    i, j = i[valid], j[valid]
    exact = np.array([left[a] == right[b] for a, b in zip(i, j)], dtype=bool)
    return i[exact], j[exact]


def regional_pdb(paths, pdb, chain_annotations):
    model = ca_chains(paths.precomp_af3_pdb_dir / pdb / f"{pdb}_model.cif")
    cif = paths.rcsb_dir / f"{pdb.upper()}.cif"
    crystal = ca_chains(cif)
    ref = paths.benchmark_reference_pdb(pdb)
    lines = ref.read_text().splitlines()
    selected = {s[21] for s in lines if s.startswith("ATOM  ")}
    # The prepared PDB supplies author-chain copy IDs, never evaluation coordinates.
    choices = {c: crystal[c] for c in selected if c in crystal}
    if len(choices) != len(selected):
        # The PDB format truncates multi-character mmCIF chain IDs. Recover the
        # selected copy by overlap of deposited Cartesian coordinates.
        xyz = {
            tuple(float(s[i : i + 8]) for i in (30, 38, 46))
            for s in lines
            if s.startswith("ATOM  ") and s[12:16].strip() == "CA"
        }
        choices = {
            c: entry
            for c, entry in crystal.items()
            if sum(tuple(v) in xyz for v in entry[1].round(3)) >= 0.5 * len(entry[1])
        }
    masks = {}
    details = {}
    refseq, _ = groove_reference(paths.precomp_af3_pdb_dir)
    heavy = max(model, key=lambda k: _ALIGNER.score(refseq, model[k][0]))
    for role, tag in ((heavy, "mhc"), ("D", "alpha"), ("E", "beta")):
        seq, x = model[role]
        cid = max(sorted(choices), key=lambda c: _ALIGNER.score(seq, choices[c][0]))
        s, y = choices[cid]
        i, j = matched_indices(seq, s)
        if len(i) < 0.65 * len(seq):
            raise ValueError(f"Poor crystal chain match for {tag}")
        details[tag + "_chain"] = cid
        if tag == "mhc":
            # AF3 benchmark chains are coordinate-derived. Transfer the groove
            # boundary from the mature HLA-A2 heavy chain to account for truncations.
            refidx, target = matched_alignment(refseq, seq)
            groove = target[refidx < 180]
            use = np.isin(i, groove)
            masks["mhc"] = (x[i[use]], y[j[use]])
        else:
            expected = "A" if tag == "alpha" else "B"
            regions, hmm = numbered_regions(seq, expected)
            details[tag + "_imgt_profile"] = hmm
            for region in ("framework", "cdr1", "cdr2", "cdr3"):
                use = np.array([regions.get(k) == region for k in i])
                masks[tag + "_" + region] = (x[i[use]], y[j[use]])
            # TCR3d independently annotates loop sequences; record coverage of
            # its anchor-inclusive CDR3 even where a crystal residue is missing.
            ann = chain_annotations[
                (chain_annotations.pdb_id == pdb)
                & (chain_annotations.tcr_type.str.lower() == tag)
            ]
            details[tag + "_tcr3d_cdr3_match"] = any(
                str(v) in seq for v in ann.cdr3_sequences.dropna()
            )
    rows = []
    for alignment, keys in (
        ("mhc_groove", ["mhc"]),
        ("tcr_v_framework", ["alpha_framework", "beta_framework"]),
    ):
        x, y = (np.concatenate([masks[k][i] for k in keys]) for i in (0, 1))
        if len(x) < 12:
            raise ValueError("Insufficient alignment coordinates")
        transform = compute_kabsch_transform(x, y)
        row = dict(pdb_id=pdb, alignment=alignment, n_aligned=len(x), **details)
        for region, (x, y) in masks.items():
            row["n_" + region] = len(x)
            row[region] = (
                np.sqrt(
                    np.mean(np.sum((apply_transform(x, *transform) - y) ** 2, axis=1))
                )
                if len(x)
                else np.nan
            )
        rows.append(row)
    return rows


@lru_cache(maxsize=1)
def groove_reference(base):
    return ca_chains(base / "1ao7" / "1ao7_model.cif")["A"]


def matched_alignment(left, right):
    i, j = _ALIGNER.align(left, right)[0].indices
    keep = (i >= 0) & (j >= 0)
    return i[keep], j[keep]


def regional_tables(paths):
    ann = pd.read_csv(paths.tcr3d_dir / "tcr_chain_data.tsv", sep="\t")
    rows = []
    for d in sorted(paths.precomp_af3_pdb_dir.iterdir()):
        if d.is_dir():
            try:
                rows.extend(regional_pdb(paths, d.name, ann))
            except (KeyError, ValueError, FileNotFoundError) as err:
                rows.append(
                    dict(pdb_id=d.name, error=str(err), alignment="unavailable")
                )
    df = pd.DataFrame(rows).join(metadata(paths), on="pdb_id", validate="many_to_one")
    df["period"] = np.where(df.Release_date > AF3_CUTOFF, "post", "pre")
    metrics = ["mhc"]
    for chain in ("alpha", "beta"):
        metrics.extend(chain + "_" + r for r in ("cdr1", "cdr2", "cdr3", "framework"))
        for region in ("cdr1", "cdr2", "framework"):
            key = chain + "_cdr3_minus_" + region
            df[key] = df[chain + "_cdr3"] - df[chain + "_" + region]
            metrics.append(key)
    df.to_csv(paths.v2_dir / "tier4_af3_regional_cdr123_per_pdb.csv", index=False)
    summary = [
        dict(alignment=a, cutoff=AF3_CUTOFF, **row)
        for a, g in df[df.alignment != "unavailable"].groupby("alignment")
        for row in period_summary(g, metrics, AF3_CUTOFF)
    ]
    pd.DataFrame(summary).to_csv(
        paths.v2_dir / "tier4_af3_regional_cdr123_summary.csv", index=False
    )


def fetch_missing_crystals(paths):
    """Download only absent RCSB mmCIFs, validating the entire response before writing."""
    from urllib.request import urlopen
    from time import sleep

    paths.rcsb_dir.mkdir(parents=True, exist_ok=True)
    for folder in sorted(paths.precomp_af3_pdb_dir.iterdir()):
        if not folder.is_dir():
            continue
        pdb = folder.name.upper()
        if not re.fullmatch(r"[0-9][A-Z0-9]{3}", pdb):
            raise ValueError(f"Invalid PDB identifier: {pdb}")
        dest = paths.rcsb_dir / f"{pdb}.cif"
        if dest.exists():
            continue
        for attempt in range(3):
            try:
                with urlopen(
                    f"https://files.rcsb.org/download/{pdb}.cif", timeout=30
                ) as response:
                    content = response.read()
                if (
                    not content.startswith(f"data_{pdb}".encode())
                    or b"_atom_site.Cartn_x" not in content
                    or not content.rstrip().endswith(b"#")
                ):
                    raise ValueError(f"Incomplete mmCIF for {pdb}")
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                sleep(1)
        try:
            with dest.open("xb") as stream:
                stream.write(content)
        except FileExistsError:
            continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part", choices=["all", "benchmark", "regional"], default="all"
    )
    parser.add_argument(
        "--fetch-missing",
        action="store_true",
        help="Fetch absent experimental mmCIFs from RCSB",
    )
    args = parser.parse_args()
    paths = get_paths()
    if args.part in ("all", "benchmark"):
        predictor_tables(paths)
        woods_tables(paths)
    if args.part in ("all", "regional"):
        if args.fetch_missing:
            fetch_missing_crystals(paths)
        regional_tables(paths)
