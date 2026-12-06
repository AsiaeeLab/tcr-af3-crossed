"""Stage 1 curation: SHA-256 manifest, TCR3d construct checks, ATLAS/SKEMPI cycles, and B27 tetrads."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from src.matched_cycles import match_native_a6, native_a6_experiments, skempi_experiments

import numpy as np
import openpyxl
import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from src.config import TCR3dPaths

AF3_CUTOFF = pd.Timestamp("2021-09-30")
AF3_V3_CUTOFF = pd.Timestamp("2023-01-12")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_input_manifest(paths: TCR3dPaths) -> pd.DataFrame:
    """Record byte sizes and SHA-256 checksums for primary relative dataset inputs."""
    candidates = [
        paths.atlas_dir / "Mutants.tsv",
        paths.atlas_dir / "TCRs.tsv",
        paths.atlas_dir / "MHCs.tsv",
        paths.skempi_csv,
        paths.tcr3d_dir / "tcr_complexes_data.tsv",
        paths.tcr3d_dir / "tcr_chain_data.tsv",
        paths.dynatph_dir / "descriptor.csv",
        paths.dynatph_dir / "CDR3_pep_contact_freq.csv",
        paths.dynatph_dir / "TCR_pHLA_affinity.csv",
        paths.woods_data_dir / "cresta_triad.conf_af3.csv",
        paths.woods_data_dir / "supplementaryTable2.xlsx",
        paths.woods_data_dir / "supplementaryTable3.xlsx",
        paths.immrep_confidence_csv,
        paths.af3_pdb_pairwise_csv,
        paths.wang_file("activation_binary.csv"),
        paths.wang_file("tcr_cdr3b.csv"),
        paths.wang_file("netmhc_WBSB_9mers_clean.csv"),
        paths.wang_file("19.2_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C1_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C2_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C3_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C4_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C5_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.yang2022_xlsx,
    ]
    rows = []
    for p in candidates:
        if p is not None and p.exists():
            try:
                rel = str(p.relative_to(paths.data_dir))
            except ValueError:
                rel = p.name
            rows.append({
                "file": rel,
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })
    df = pd.DataFrame(rows)
    df.to_csv(paths.stage0_dir / "INPUT_MANIFEST.tsv", sep="\t", index=False)
    return df


def bipartite_stats(edges: list[tuple[str, str]]) -> dict:
    """Compute exact bipartite graph invariants m, v, c, and cycle_rank = m - v + c."""
    unique_edges = set(edges)
    left = {f"R::{r}" for r, _ in unique_edges}
    right = {f"P::{p}" for _, p in unique_edges}
    adj: dict[str, set[str]] = defaultdict(set)
    for r, p in unique_edges:
        u, w = f"R::{r}", f"P::{p}"
        adj[u].add(w)
        adj[w].add(u)
    visited: set[str] = set()
    c = 0
    for node in list(left | right):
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
    m = len(unique_edges)
    v = len(left) + len(right)
    return {
        "m": m,
        "n_receptors": len(left),
        "n_ligands": len(right),
        "v": v,
        "c": c,
        "cycle_rank": m - v + c,
    }


def parse_cif_sequences(cif_path: Path) -> dict | None:
    """Parse exact canonical sequences, chains, and release date from raw RCSB mmCIF."""
    try:
        d = MMCIF2Dict(str(cif_path))
    except Exception:
        return None
    rel_dates = d.get("_rcsb_accession_info.initial_release_date", [])
    rel_date = rel_dates[0] if isinstance(rel_dates, list) and rel_dates else None
    seqs_raw = d.get("_entity_poly.pdbx_seq_one_letter_code_can", [])
    strands_raw = d.get("_entity_poly.pdbx_strand_id", [])
    if isinstance(seqs_raw, str):
        seqs_raw = [seqs_raw]
    if isinstance(strands_raw, str):
        strands_raw = [strands_raw]
    chains = []
    for i, seq in enumerate(seqs_raw):
        clean_seq = "".join(seq.split())
        strand = strands_raw[i] if i < len(strands_raw) else ""
        chains.append({"idx": i, "strand": strand, "len": len(clean_seq), "seq": clean_seq})
    res_vals = d.get("_refine.ls_d_res_high", d.get("_em_3d_reconstruction.resolution", []))
    res = None
    if isinstance(res_vals, list) and res_vals and res_vals[0] not in (".", "?"):
        try:
            res = float(res_vals[0])
        except ValueError:
            res = None
    return {"rel_date": rel_date, "resolution": res, "chains": chains}


def hamming_or_edit(a: str, b: str) -> int:
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b))
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def trim_overlap_seq(a: str, b: str) -> tuple[bool, int]:
    """Check if shorter chain is an exact sub-sequence or <=4 aa edit (tag difference)."""
    if a == b:
        return True, 0
    if len(a) != len(b):
        short, long = (a, b) if len(a) < len(b) else (b, a)
        if short in long and (len(long) - len(short)) <= 20:
            return True, 0
        if abs(len(a) - len(b)) <= 20:
            best = 999
            for off in range(0, len(long) - len(short) + 1):
                d = sum(x != y for x, y in zip(short, long[off:off + len(short)]))
                if d < best:
                    best = d
            return best <= 4, best
        return False, 999
    d = sum(x != y for x, y in zip(a, b))
    return d <= 4, d


def audit_tcr3d(paths: TCR3dPaths) -> dict:
    """Audit TCR3d 2.0 Class I structures and verify mutant crystal pairs via RCSB mmCIFs."""
    t3 = pd.read_csv(paths.tcr3d_dir / "tcr_complexes_data.tsv", sep="\t")
    t3["PDB_upper"] = t3["PDB_ID"].astype(str).str.upper().str.strip()
    t3["rel_dt"] = pd.to_datetime(t3["Release_date"], errors="coerce")
    c1 = t3[t3["TCR_complex"] == "CLASSI"].copy()

    cif_dir = paths.rcsb_dir

    def get_chain_seqs(pdb: str) -> dict | None:
        p = cif_dir / f"{pdb}.cif"
        if not p.exists():
            return None
        parsed = parse_cif_sequences(p)
        if not parsed:
            return None
        mhc, b2m, pep, tcrs = [], [], [], []
        for ch in parsed["chains"]:
            length = ch["len"]
            s_up = ch["seq"].upper()
            if 7 <= length <= 16:
                pep.append(s_up)
            elif 90 <= length <= 125 and any(k in s_up[:35] for k in ["IQRTP", "MARSV"]):
                b2m.append(s_up)
            elif 90 <= length <= 110 and not b2m:
                b2m.append(s_up)
            elif 260 <= length <= 385 and any(
                k in s_up[:35] for k in ["GSHSM", "GPHSM", "GPHSL", "MGSHS", "GSHSL", "MAVMA", "MVPCT"]
            ):
                mhc.append(s_up)
            elif 175 <= length <= 315:
                tcrs.append(s_up)
            elif length >= 260 and not mhc:
                mhc.append(s_up)
        parsed["mhc_seqs"] = sorted(set(mhc))
        parsed["b2m_seqs"] = sorted(set(b2m))
        parsed["pep_seqs"] = sorted(set(pep))
        parsed["tcr_seqs"] = sorted(set(tcrs))
        return parsed

    c1["tcr_sig"] = (
        c1["CDR3_alpha"].fillna("") + "|" + c1["CDR3_beta"].fillna("") + "|"
        + c1["TRAV_gene"].fillna("") + "|" + c1["TRBV_gene"].fillna("")
    )
    c1["post_af3"] = c1["rel_dt"] > AF3_CUTOFF
    c1["post_af3_v3"] = c1["rel_dt"] > AF3_V3_CUTOFF

    cif_cache: dict[str, dict | None] = {}
    if cif_dir.exists():
        for pdb in c1["PDB_upper"].unique():
            if (cif_dir / f"{pdb}.cif").exists():
                cif_cache[pdb] = get_chain_seqs(pdb)

    precomp_pdb_dir = paths.precomp_af3_pdb_dir
    precomp_pdbs = (
        {d.name.upper() for d in precomp_pdb_dir.iterdir() if d.is_dir()}
        if precomp_pdb_dir and precomp_pdb_dir.exists()
        else set()
    )

    pep_pairs = []
    seen_pep_pair = set()
    for (ts, mhc), g in c1.groupby(["tcr_sig", "MHC_allele"]):
        if ts == "|||" or g["Epitope"].nunique() < 2:
            continue
        rows = g.sort_values(["rel_dt", "PDB_upper"]).to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                r1, r2 = rows[i], rows[j]
                if r1["Epitope"] == r2["Epitope"]:
                    continue
                p1, p2 = r1["PDB_upper"], r2["PDB_upper"]
                key = tuple(sorted([p1, p2]))
                if key in seen_pep_pair:
                    continue
                seen_pep_pair.add(key)
                c_1, c_2 = cif_cache.get(p1), cif_cache.get(p2)
                ep1, ep2 = str(r1["Epitope"]), str(r2["Epitope"])
                hd = hamming_or_edit(ep1, ep2)
                tcr_exact_match = False
                tcr_tag_match = False
                mhc_match = False
                if c_1 and c_2 and len(c_1["tcr_seqs"]) >= 2 and len(c_2["tcr_seqs"]) >= 2:
                    s1a, s1b = c_1["tcr_seqs"][0], c_1["tcr_seqs"][1]
                    s2a, s2b = c_2["tcr_seqs"][0], c_2["tcr_seqs"][1]
                    d_direct = trim_overlap_seq(s1a, s2a)[1] + trim_overlap_seq(s1b, s2b)[1]
                    d_cross = trim_overlap_seq(s1a, s2b)[1] + trim_overlap_seq(s1b, s2a)[1]
                    best_d = min(d_direct, d_cross)
                    tcr_exact_match = c_1["tcr_seqs"] == c_2["tcr_seqs"]
                    tcr_tag_match = best_d == 0
                    if c_1["mhc_seqs"] and c_2["mhc_seqs"]:
                        mhc_match = trim_overlap_seq(c_1["mhc_seqs"][0], c_2["mhc_seqs"][0])[0]
                pep_pairs.append({
                    "pair_type": "peptide_mutant",
                    "pdb_wt": p1,
                    "pdb_mut": p2,
                    "rel_1": str(r1["Release_date"]),
                    "rel_2": str(r2["Release_date"]),
                    "post_1": bool(r1["post_af3"]),
                    "post_2": bool(r2["post_af3"]),
                    "both_post": bool(r1["post_af3"] and r2["post_af3"]),
                    "any_post": bool(r1["post_af3"] or r2["post_af3"]),
                    "both_post_v3": bool(r1["post_af3_v3"] and r2["post_af3_v3"]),
                    "mhc": mhc,
                    "epitope_1": ep1,
                    "epitope_2": ep2,
                    "clean_canonical_pep": ("X" not in ep1 and "X" not in ep2),
                    "pep_edit_dist": hd,
                    "tcr_sig": ts,
                    "cif_downloaded": bool(c_1 and c_2),
                    "tcr_exact_match": tcr_exact_match,
                    "tcr_tag_trimmed_match": tcr_tag_match,
                    "mhc_match": mhc_match,
                    "in_precomp_af3": (p1 in precomp_pdbs and p2 in precomp_pdbs),
                })

    tcr_pairs = []
    seen_tcr_pair = set()
    for (ep, mhc, _trav, _trbv), g in c1.groupby(["Epitope", "MHC_allele", "TRAV_gene", "TRBV_gene"]):
        if g["tcr_sig"].nunique() < 2:
            continue
        rows = g.sort_values(["rel_dt", "PDB_upper"]).to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                r1, r2 = rows[i], rows[j]
                if r1["tcr_sig"] == r2["tcr_sig"]:
                    continue
                p1, p2 = r1["PDB_upper"], r2["PDB_upper"]
                key = tuple(sorted([p1, p2]))
                if key in seen_tcr_pair:
                    continue
                seen_tcr_pair.add(key)
                c3a_d = hamming_or_edit(str(r1["CDR3_alpha"]), str(r2["CDR3_alpha"]))
                c3b_d = hamming_or_edit(str(r1["CDR3_beta"]), str(r2["CDR3_beta"]))
                c_1, c_2 = cif_cache.get(p1), cif_cache.get(p2)
                chain_d = None
                if c_1 and c_2 and len(c_1["tcr_seqs"]) >= 2 and len(c_2["tcr_seqs"]) >= 2:
                    s1a, s1b = c_1["tcr_seqs"][0], c_1["tcr_seqs"][1]
                    s2a, s2b = c_2["tcr_seqs"][0], c_2["tcr_seqs"][1]
                    chain_d = min(
                        trim_overlap_seq(s1a, s2a)[1] + trim_overlap_seq(s1b, s2b)[1],
                        trim_overlap_seq(s1a, s2b)[1] + trim_overlap_seq(s1b, s2a)[1],
                    )
                tcr_pairs.append({
                    "pair_type": "tcr_mutant",
                    "pdb_wt": p1,
                    "pdb_mut": p2,
                    "rel_1": str(r1["Release_date"]),
                    "rel_2": str(r2["Release_date"]),
                    "post_1": bool(r1["post_af3"]),
                    "post_2": bool(r2["post_af3"]),
                    "both_post": bool(r1["post_af3"] and r2["post_af3"]),
                    "any_post": bool(r1["post_af3"] or r2["post_af3"]),
                    "mhc": mhc,
                    "epitope": ep,
                    "cdr3a_1": r1["CDR3_alpha"],
                    "cdr3a_2": r2["CDR3_alpha"],
                    "cdr3b_1": r1["CDR3_beta"],
                    "cdr3b_2": r2["CDR3_beta"],
                    "cdr3_edit_dist": c3a_d + c3b_d,
                    "full_chain_edit_dist": chain_d,
                    "cif_downloaded": bool(c_1 and c_2),
                    "in_precomp_af3": (p1 in precomp_pdbs and p2 in precomp_pdbs),
                })

    df_pep = pd.DataFrame(pep_pairs)
    df_tcr = pd.DataFrame(tcr_pairs)
    df_pep.to_csv(paths.stage0_dir / "tcr3d_peptide_mutant_pairs.csv", index=False)
    df_tcr.to_csv(paths.stage0_dir / "tcr3d_tcr_mutant_pairs.csv", index=False)
    return {
        "total_complexes": int(len(t3)),
        "classI_complexes": int(len(c1)),
        "classI_post_2021": int(c1["post_af3"].sum()),
        "classI_post_2023": int(c1["post_af3_v3"].sum()),
        "peptide_mutant_pairs_total": int(len(df_pep)),
        "peptide_mutant_pairs_hd1": int((df_pep["pep_edit_dist"] == 1).sum()),
        "peptide_mutant_pairs_any_post": int(df_pep["any_post"].sum()),
        "peptide_mutant_pairs_both_post": int(df_pep["both_post"].sum()),
        "peptide_mutant_pairs_both_post_verified_cif": int((df_pep["both_post"] & df_pep["tcr_tag_trimmed_match"]).sum()),
        "tcr_mutant_pairs_total": int(len(df_tcr)),
        "tcr_mutant_pairs_any_post": int(df_tcr["any_post"].sum()),
        "tcr_mutant_pairs_both_post": int(df_tcr["both_post"].sum()),
        "tcr_mutant_pairs_cdr3_dist_le4": int((df_tcr["cdr3_edit_dist"] <= 4).sum()),
    }


def audit_atlas_skempi_dynatph(paths: TCR3dPaths) -> dict:
    """Audit and deduplicate ATLAS 4-corner thermodynamic cycles, SKEMPI 2.0, and DynaTPH."""
    at = pd.read_csv(paths.atlas_dir / "Mutants.tsv", sep="\t")
    t3 = pd.read_csv(paths.tcr3d_dir / "tcr_complexes_data.tsv", sep="\t")
    t3["PDB_upper"] = t3["PDB_ID"].astype(str).str.upper().str.strip()
    t3["rel_dt"] = pd.to_datetime(t3["Release_date"], errors="coerce")
    pdb_dates = t3.set_index("PDB_upper")["rel_dt"].to_dict()

    at["dG"] = pd.to_numeric(at["DeltaG_kcal_per_mol"], errors="coerce")
    at["ddG"] = pd.to_numeric(at["Delta_DeltaG_kcal_per_mol"], errors="coerce")
    at["PEP_mut_clean"] = at["PEP_mut"].fillna("WT").astype(str).str.strip()
    at["TCR_mut_clean"] = at["TCR_mut"].fillna("WT").astype(str).str.strip()
    at["TCR_mut_chain_clean"] = at["TCR_mut_chain"].fillna("WT").astype(str).str.strip()
    at["MHC_mut_clean"] = at["MHC_mut"].fillna("WT").astype(str).str.strip()
    at["base_pdb"] = at["true_PDB"].fillna(at["template_PDB"]).astype(str).str[:4].str.upper()
    at["base_rel_dt"] = at["base_pdb"].map(pdb_dates)
    at["post_2021"] = at["base_rel_dt"] > AF3_CUTOFF

    # Restrict to WT MHC and remove ATLAS row 347 typo (A6 Y8F carrying LLFGFPVYV)
    at_wtmhc = at[at["MHC_mut_clean"] == "WT"].copy()
    at_wtmhc = at_wtmhc[~((at_wtmhc["TCRname"] == "A6") & (at_wtmhc["PEP_mut_clean"] == "Y8F") & (at_wtmhc["PEPseq"] == "LLFGFPVYV"))]
    at_wtmhc["tcr_mut_key"] = np.where(
        at_wtmhc["TCR_mut_clean"] == "WT",
        "WT",
        at_wtmhc["TCR_mut_chain_clean"] + ":" + at_wtmhc["TCR_mut_clean"],
    )

    agg = (
        at_wtmhc.dropna(subset=["dG"])
        .groupby(["TCRname", "MHCname", "PMID", "PEP_mut_clean", "tcr_mut_key", "PEPseq"], as_index=False)
        .agg(
            dG_mean=("dG", "mean"),
            dG_std=("dG", "std"),
            n_obs=("dG", "count"),
            pdbs=("base_pdb", lambda x: ",".join(sorted(set(x)))),
            any_post=("post_2021", "any"),
        )
    )

    cycles = []
    for (tcr, mhc, pmid), g in agg.groupby(["TCRname", "MHCname", "PMID"]):
        wt_rows_raw = at_wtmhc[
            (at_wtmhc["TCRname"] == tcr) & (at_wtmhc["MHCname"] == mhc) & (at_wtmhc["PMID"] == pmid) & (at_wtmhc["PEP_mut_clean"] == "WT")
        ].dropna(subset=["dG"])
        if len(wt_rows_raw) == 0:
            continue
        pep_wt = str(wt_rows_raw["PEPseq"].mode().iloc[0])
        g_wt_explicit = g[(g["PEP_mut_clean"] == "WT") & (g["tcr_mut_key"] == "WT") & (g["PEPseq"] == pep_wt)]
        if len(g_wt_explicit):
            dG00 = float(g_wt_explicit["dG_mean"].iloc[0])
            pdbs_00 = str(g_wt_explicit["pdbs"].iloc[0])
            post_00 = bool(g_wt_explicit["any_post"].iloc[0])
            wt_src = "explicit_within_pmid"
        else:
            sub_wtref = wt_rows_raw.dropna(subset=["ddG"])
            if len(sub_wtref) == 0:
                continue
            dG00 = float(round((sub_wtref["dG"] - sub_wtref["ddG"]).median(), 3))
            pdbs_00 = ",".join(sorted(set(wt_rows_raw["base_pdb"])))
            post_00 = bool(wt_rows_raw["post_2021"].any())
            wt_src = "implied_within_pmid_ddG"

        lu = {(r["PEP_mut_clean"], r["tcr_mut_key"]): r.to_dict() for _, r in g.iterrows()}
        pep_muts = sorted({k[0] for k in lu if k[0] != "WT"})
        tcr_muts = sorted({k[1] for k in lu if k[1] != "WT"})
        for pm in pep_muts:
            for tm in tcr_muts:
                if (pm, "WT") in lu and ("WT", tm) in lu and (pm, tm) in lu:
                    dG10 = float(lu[(pm, "WT")]["dG_mean"])
                    dG01 = float(lu[("WT", tm)]["dG_mean"])
                    dG11 = float(lu[(pm, tm)]["dG_mean"])
                    dddG = dG11 - dG10 - dG01 + dG00
                    cycles.append({
                        "TCRname": tcr,
                        "MHCname": mhc,
                        "PMID": int(pmid),
                        "wt_source": wt_src,
                        "PEP_wt": pep_wt,
                        "PEP_mut_label": pm,
                        "PEP_mut_seq": lu[(pm, "WT")]["PEPseq"],
                        "TCR_mut_key": tm,
                        "dG_00": dG00,
                        "dG_10": dG10,
                        "dG_01": dG01,
                        "dG_11": dG11,
                        "dddG_kcal": dddG,
                        "abs_dddG_kcal": abs(dddG),
                        "pdbs_00": pdbs_00,
                        "pdbs_10": lu[(pm, "WT")]["pdbs"],
                        "pdbs_01": lu[("WT", tm)]["pdbs"],
                        "pdbs_11": lu[(pm, tm)]["pdbs"],
                        "any_post": bool(
                            post_00
                            or lu[(pm, "WT")]["any_post"]
                            or lu[("WT", tm)]["any_post"]
                            or lu[(pm, tm)]["any_post"]
                        ),
                    })
    df_cyc = pd.DataFrame(cycles)


    atlas_post = at[at["post_2021"] & at["dG"].notna()].copy()
    atlas_post.to_csv(paths.stage0_dir / "atlas_post2021_rows.csv", index=False)

    # SKEMPI 2.0 TCR subset
    sk = pd.read_csv(paths.skempi_csv, sep=";")
    tcr_sk = sk[sk["Hold_out_type"].astype(str).str.contains("TCR", na=False)].copy()
    r_gas = 1.98720425864083e-3
    tcr_sk["T_num"] = pd.to_numeric(
        tcr_sk["Temperature"].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce"
    ).fillna(298.15)
    tcr_sk["Affinity_mut_parsed"] = pd.to_numeric(tcr_sk["Affinity_mut_parsed"], errors="coerce")
    tcr_sk["Affinity_wt_parsed"] = pd.to_numeric(tcr_sk["Affinity_wt_parsed"], errors="coerce")
    tcr_sk["ddG_kcal"] = r_gas * tcr_sk["T_num"] * np.log(
        tcr_sk["Affinity_mut_parsed"] / tcr_sk["Affinity_wt_parsed"]
    )
    tcr_sk_valid = tcr_sk[tcr_sk["ddG_kcal"].notna()].copy()
    tcr_sk_valid["pdb4"] = tcr_sk_valid["#Pdb"].str[:4]
    tcr_sk_valid.to_csv(paths.stage0_dir / "skempi2_tcr_valid.csv", index=False)
    experiments = skempi_experiments(tcr_sk_valid)
    experiments.to_csv(paths.stage0_dir / "skempi_matched_experiments.csv", index=False)
    nominal_count = len(df_cyc)
    source_temps = at.loc[(at.TCRname == "A6") & (at.PMID == 23736024), "Temperature_K"]
    temp, = pd.to_numeric(source_temps).dropna().unique()
    native = native_a6_experiments(tcr_sk_valid, temp)
    native.to_csv(paths.stage0_dir / "a6_spr_experiments.csv", index=False)
    df_cyc = match_native_a6(df_cyc, native)
    df_cyc.to_csv(paths.stage0_dir / "atlas_deduplicated_4corner_cycles.csv", index=False)

    # Export complete 2-mutation cycles in SKEMPI 2.0
    cycle_rows = []
    for pdb, g in tcr_sk_valid.groupby("#Pdb"):
        g_agg = g.groupby("Mutation(s)_cleaned", as_index=False).agg(
            ddG=("ddG_kcal", "mean"),
            loc=("iMutation_Location(s)", "first"),
            p1=("Protein 1", "first"),
            p2=("Protein 2", "first"),
        )
        lu_sk = g_agg.set_index("Mutation(s)_cleaned").to_dict("index")
        parts = pdb.split("_")
        g1 = set(parts[1]) if len(parts) > 1 else set()
        for m, d in lu_sk.items():
            ms_str = str(m)
            if "," not in ms_str:
                continue
            ms = [x.strip() for x in ms_str.split(",")]
            if len(ms) == 2 and ms[0] in lu_sk and ms[1] in lu_sk:
                m1, m2 = ms[0], ms[1]
                c1_in = m1[1] in g1 if len(m1) > 1 else None
                c2_in = m2[1] in g1 if len(m2) > 1 else None
                cross = c1_in is not None and c2_in is not None and (c1_in != c2_in)
                dddg = float(d["ddG"] - lu_sk[m1]["ddG"] - lu_sk[m2]["ddG"])
                cycle_rows.append({
                    "pdb": pdb,
                    "m1": m1,
                    "m2": m2,
                    "ddG1": float(lu_sk[m1]["ddG"]),
                    "ddG2": float(lu_sk[m2]["ddG"]),
                    "ddG12": float(d["ddG"]),
                    "dddG": dddg,
                    "abs_dddG": abs(dddg),
                    "cross_group": bool(cross),
                    "loc1": lu_sk[m1]["loc"],
                    "loc2": lu_sk[m2]["loc"],
                    "p1": d["p1"],
                    "p2": d["p2"],
                })
    df_sk2 = pd.DataFrame(cycle_rows)
    df_sk2.to_csv(paths.stage0_dir / "skempi2_2mut_cycles.csv", index=False)

    dyn = pd.read_csv(paths.dynatph_dir / "descriptor.csv")
    dyn_pdbs = set(dyn["PDBID"].astype(str).str.upper())

    sur = tcr_sk_valid[tcr_sk_valid["iMutation_Location(s)"] == "SUR"]["ddG_kcal"].abs()
    cor = tcr_sk_valid[tcr_sk_valid["iMutation_Location(s)"] == "COR"]["ddG_kcal"].abs()

    return {
        "atlas_total_rows": int(len(at)),
        "atlas_valid_dG_rows": int(at["dG"].notna().sum()),
        "atlas_post2021_dG_rows": int(len(atlas_post)),
        "atlas_post2021_unique_pdbs": int(atlas_post["base_pdb"].nunique()),
        "atlas_nominal_cycles_before_background_matching": nominal_count,
        "atlas_dedup_4corner_cycles_total": int(len(df_cyc)),
        "atlas_dedup_4corner_cycles_ge_05kcal": int((df_cyc["abs_dddG_kcal"] >= 0.5).sum()),
        "atlas_dedup_4corner_cycles_ge_10kcal": int((df_cyc["abs_dddG_kcal"] >= 1.0).sum()),
        "atlas_dedup_4corner_cycles_unique_systems": int(df_cyc.groupby(["TCRname", "MHCname"]).ngroups),
        "skempi_tcr_rows": int(len(tcr_sk)),
        "skempi_tcr_valid_ddG": int(len(tcr_sk_valid)),
        "skempi_tcr_unique_pdbs": int(tcr_sk_valid["pdb4"].nunique()),
        "skempi_2mut_cycles_total": int(len(df_sk2)),
        "skempi_2mut_cycles_cross_interface": int(df_sk2["cross_group"].sum()) if len(df_sk2) else 0,
        "skempi_SUR_n": int(len(sur)),
        "skempi_SUR_median_abs_ddG": float(sur.median()),
        "skempi_COR_n": int(len(cor)),
        "skempi_COR_median_abs_ddG": float(cor.median()),
        "dynatph_complexes": int(len(dyn)),
        "dynatph_atlas_overlap": int(len(dyn_pdbs & set(at["base_pdb"].unique()))),
        "dynatph_skempi_overlap": int(len(dyn_pdbs & set(tcr_sk_valid["pdb4"].unique()))),
    }


def audit_wang2026_yang2022(paths: TCR3dPaths) -> dict:
    """Audit Wang 2026 (19.2 + 19.2C1-C5) and Yang 2022 HLA-B*27:05 discordant 2x2 tetrads."""
    act = pd.read_csv(paths.wang_file("activation_binary.csv"))
    iso_tcrs = ["19.2", "19.2C1", "19.2C2", "19.2C3", "19.2C4", "19.2C5"]
    cryst_tcrs = ["19.2", "19.2C1", "19.2C2", "19.2C3", "19.2C4", "19.2C5", "4.2", "4.3", "8.4"]

    def count_matrix_tetrads(df_mat: pd.DataFrame, cols: list[str]) -> tuple[int, list[dict]]:
        tetrads = []
        peps = df_mat["Peptide"].tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r1, r2 = cols[i], cols[j]
                p_pos_r1 = [p for p, v1, v2 in zip(peps, df_mat[r1], df_mat[r2]) if v1 == 1 and v2 == 0]
                p_pos_r2 = [p for p, v1, v2 in zip(peps, df_mat[r1], df_mat[r2]) if v1 == 0 and v2 == 1]
                for p in p_pos_r1:
                    for q in p_pos_r2:
                        tetrads.append({"r1": r1, "r2": r2, "pep1": p, "pep2": q})
        return len(tetrads), tetrads

    n_iso_act, _ = count_matrix_tetrads(act, iso_tcrs)
    n_cryst_act, t_cryst_act = count_matrix_tetrads(act, cryst_tcrs)
    pd.DataFrame(t_cryst_act).to_csv(paths.stage0_dir / "wang2026_activation_tetrads.csv", index=False)

    per_var_series = {}
    total_yeast_rows = 0
    for t in iso_tcrs:
        d = pd.read_csv(paths.wang_file(f"{t}_neg=rnd234c0_pos=rnd4c5.csv"))
        total_yeast_rows += len(d)
        per_var_series[t] = d.drop_duplicates("Epitope").set_index("Epitope")["Score"]
    piv = pd.DataFrame(per_var_series)

    n_disc_pep_pairs = 0
    yeast_summary = []
    for i in range(len(iso_tcrs)):
        for j in range(i + 1, len(iso_tcrs)):
            sub = piv[[iso_tcrs[i], iso_tcrs[j]]].dropna()
            a = int(((sub[iso_tcrs[i]] == 1) & (sub[iso_tcrs[j]] == 0)).sum())
            b = int(((sub[iso_tcrs[i]] == 0) & (sub[iso_tcrs[j]] == 1)).sum())
            c11 = int(((sub[iso_tcrs[i]] == 1) & (sub[iso_tcrs[j]] == 1)).sum())
            yeast_summary.append({
                "r1": iso_tcrs[i],
                "r2": iso_tcrs[j],
                "n_shared": int(len(sub)),
                "n_10": a,
                "n_01": b,
                "n_11": c11,
                "n_2x2_tetrads": a * b,
            })
            n_disc_pep_pairs += a * b
    pd.DataFrame(yeast_summary).to_csv(paths.stage0_dir / "wang2026_19_2_yeast_pair_tetrads.csv", index=False)

    disc_mask = (piv[iso_tcrs].eq(1).any(axis=1)) & (piv[iso_tcrs].eq(0).any(axis=1))
    piv.loc[disc_mask].to_csv(paths.stage0_dir / "wang2026_19_2_discordant_peptides.csv")

    wb = openpyxl.load_workbook(paths.yang2022_xlsx, data_only=True)
    rows_9 = {}
    for sh, tcr in [
        ("Extended Data Fig.5a", "AS3.1"),
        ("Extended Data Fig.5c", "AS4.2"),
        ("Extended Data Fig.5d", "AS4.3"),
        ("Extended Data Fig. 5e", "AS4.4"),
    ]:
        ws = wb[sh]
        vals = list(ws.iter_rows(values_only=True))
        peps, cd69 = None, None
        for r in vals:
            if r and str(r[0]).strip() == "Peptide":
                peps = [str(x).strip() for x in r[1:] if x]
            if r and str(r[0]).strip().startswith("CD69"):
                cd69 = [float(x) for x in r[1:len(peps) + 1]]
        rows_9[tcr] = dict(zip(peps, cd69))
    df_y9 = pd.DataFrame(rows_9)
    df_y9.to_csv(paths.stage0_dir / "yang2022_cd69_9mers.csv")

    net = pd.read_csv(paths.wang_file("netmhc_WBSB_9mers_clean.csv"))
    net_map = dict(zip(net["Epitope"], net["Binding"]))

    return {
        "activation_binary_shape": [int(act.shape[0]), int(act.shape[1] - 1)],
        "activation_19_2_iso_tetrads": n_iso_act,
        "activation_9crystal_iso_tetrads": n_cryst_act,
        "yeast_19_2_allmutants_rows": int(total_yeast_rows),
        "yeast_unique_peptides": int(len(piv)),
        "yeast_discordant_peptides_19_2_variants": int(disc_mask.sum()),
        "yeast_19_2_variant_2x2_tetrads": int(n_disc_pep_pairs),
        "yeast_discordant_netmhc_counts": pd.Series(
            [net_map.get(p, "UNK") for p in piv.index[disc_mask]]
        ).value_counts().to_dict(),
        "yang2022_9mer_peptides": int(len(df_y9) - 2),
    }


def audit_repertoire_graphs(paths: TCR3dPaths) -> dict:
    """Audit Woods 2026 and IMMREP23 bipartite graphs, cycle ranks, and 2x2 swaps."""
    imm = pd.read_csv(paths.immrep_confidence_csv)
    g_imm = imm.groupby(["TCRA", "TCRB", "Epitope", "MHC_allele"], as_index=False).agg(
        Label=("Label", "first"),
        iptm_mean=("iptm_tcrpmhc", "mean"),
        iptm_max=("iptm_tcrpmhc", "max"),
        ipae_mean=("avgipae", "mean"),
        ipae_min=("avgipae", "min"),
        ipde_mean=("avgipde", "mean"),
        ipsae_mean=("iPSAE", "mean"),
        pdockq2_mean=("avgpdockq2", "mean"),
        pdockq_AB_mean=("pdockq_AB", "mean"),
        proba_HQ_mean=("proba_HQ", "mean"),
        ranking_max=("ranking_score", "max"),
        plddt_cdr3a=("plddt_cdr3a", "mean"),
        plddt_cdr3b=("plddt_cdr3b", "mean"),
    )
    g_imm["tcr_id_seq"] = g_imm["TCRA"] + "|" + g_imm["TCRB"]
    g_imm["pmhc_id"] = g_imm["MHC_allele"] + ":" + g_imm["Epitope"]
    g_imm.to_csv(paths.stage0_dir / "immrep23_pair_summary.csv", index=False)

    imm_tested_graph = bipartite_stats(list(zip(g_imm["tcr_id_seq"], g_imm["pmhc_id"])))
    imm_pos = g_imm[g_imm["Label"] == 1]
    imm_pos_graph = bipartite_stats(list(zip(imm_pos["tcr_id_seq"], imm_pos["pmhc_id"])))

    same_hla_tetrads = 0
    for _mhc, gm in g_imm.groupby("MHC_allele"):
        piv = gm.pivot_table(index="tcr_id_seq", columns="Epitope", values="Label", aggfunc="first")
        peps = list(piv.columns)
        for i in range(len(peps)):
            for j in range(i + 1, len(peps)):
                sub = piv[[peps[i], peps[j]]].dropna()
                a = int(((sub[peps[i]] == 1) & (sub[peps[j]] == 0)).sum())
                b = int(((sub[peps[i]] == 0) & (sub[peps[j]] == 1)).sum())
                same_hla_tetrads += a * b

    wdir = paths.woods_data_dir
    cresta = pd.read_csv(wdir / "cresta_triad.conf_af3.csv")
    cresta["tcr_sig"] = cresta["tcr_1_seq"] + "|" + cresta["tcr_2_seq"]
    cresta["pmhc_sig"] = cresta["mhc_1_name"] + "|" + cresta["mhc_2_name"] + ":" + cresta["peptide"]
    cresta_all_g = bipartite_stats(list(zip(cresta["tcr_sig"], cresta["pmhc_sig"])))
    c_pos = cresta[cresta["cognate"] == True]
    cresta_pos_g = bipartite_stats(list(zip(c_pos["tcr_sig"], c_pos["pmhc_sig"])))

    wb2 = openpyxl.load_workbook(wdir / "supplementaryTable2.xlsx", read_only=True)
    ws2 = wb2.active
    rows_iter = ws2.iter_rows(values_only=True)
    hdr = next(rows_iter)
    col_idx = {h: k for k, h in enumerate(hdr)}
    s2_edges_all, s2_edges_pos = [], []
    for row in rows_iter:
        tcr = f"{row[col_idx['tcr_1_seq']]}|{row[col_idx['tcr_2_seq']]}"
        pmhc = f"{row[col_idx['mhc_1_name']]}|{row[col_idx['mhc_2_name']]}:{row[col_idx['peptide']]}"
        s2_edges_all.append((tcr, pmhc))
        cog = row[col_idx["cognate"]]
        if cog is True or str(cog).upper() == "TRUE" or cog == 1:
            s2_edges_pos.append((tcr, pmhc))
    wb2.close()
    s2_all_g = bipartite_stats(s2_edges_all)
    s2_pos_g = bipartite_stats(s2_edges_pos)

    s3 = pd.read_excel(wdir / "supplementaryTable3.xlsx")
    s3["tcr_sig"] = s3["tcr_1_seq"].astype(str) + "|" + s3["tcr_2_seq"].astype(str)
    s3["pmhc_sig"] = s3["mhc_1_name"].astype(str) + "|" + s3["mhc_2_name"].astype(str) + ":" + s3["peptide"].astype(str)
    s3_all_g = bipartite_stats(list(zip(s3["tcr_sig"], s3["pmhc_sig"])))
    s3_pos = s3[s3["cognate"] == True]
    s3_pos_g = bipartite_stats(list(zip(s3_pos["tcr_sig"], s3_pos["pmhc_sig"])))

    piv_all = g_imm.pivot_table(index="tcr_id_seq", columns="pmhc_id", values="Label", aggfunc="first")
    all_pmhcs = list(piv_all.columns)
    all_imm_tetrads = 0
    for i in range(len(all_pmhcs)):
        for j in range(i + 1, len(all_pmhcs)):
            sub = piv_all[[all_pmhcs[i], all_pmhcs[j]]].dropna()
            a = int(((sub[all_pmhcs[i]] == 1) & (sub[all_pmhcs[j]] == 0)).sum())
            b = int(((sub[all_pmhcs[i]] == 0) & (sub[all_pmhcs[j]] == 1)).sum())
            all_imm_tetrads += a * b

    return {
        "immrep23_tested_graph": imm_tested_graph,
        "immrep23_cognate_graph": imm_pos_graph,
        "immrep23_same_hla_tetrads": same_hla_tetrads,
        "immrep23_all_tetrads": all_imm_tetrads,
        "woods_cresta_all_graph": cresta_all_g,
        "woods_cresta_cognate_graph": cresta_pos_g,
        "woods_supp3_all_graph": s3_all_g,
        "woods_supp3_cognate_graph": s3_pos_g,
        "woods_supp2_all_graph": s2_all_g,
        "woods_supp2_cognate_graph": s2_pos_g,
    }


def run_curation(paths: TCR3dPaths) -> dict:
    """Execute full Stage 1 curation and write stage0_summary.json."""
    paths.ensure_dirs()
    summary = {}
    print("[1/5] Building INPUT_MANIFEST.tsv...")
    man = build_input_manifest(paths)
    summary["manifest_files"] = int(len(man))
    print("[2/5] Auditing TCR3d 2.0 + RCSB mmCIFs...")
    summary["tcr3d"] = audit_tcr3d(paths)
    print("[3/5] Auditing ATLAS + SKEMPI 2.0 + DynaTPH...")
    summary["atlas_skempi_dynatph"] = audit_atlas_skempi_dynatph(paths)
    print("[4/5] Auditing Wang-Garcia B27 + Yang 2022...")
    summary["wang2026_yang2022"] = audit_wang2026_yang2022(paths)
    print("[5/5] Auditing IMMREP23 + Woods-Altin bipartite graphs...")
    summary["repertoire_graphs"] = audit_repertoire_graphs(paths)
    (paths.stage0_dir / "stage0_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
