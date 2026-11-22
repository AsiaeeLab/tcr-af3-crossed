#!/usr/bin/env python3
"""Optional helper to build AlphaFold 3 JSON inference inputs (Templates ON vs OFF with fixed MSAs)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.MMCIFParser import MMCIFParser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TCR3dPaths, get_paths

AA3TO1 = {k.upper(): v for k, v in protein_letters_3to1.items()}


def _sha24(seq: str) -> str:
    return hashlib.sha256(seq.encode("utf-8")).hexdigest()[:24]


def _make_peptide_entry(chain_id: str, pep_seq: str) -> dict:
    return {
        "protein": {
            "id": chain_id,
            "sequence": pep_seq,
            "unpairedMsa": f">query\n{pep_seq}\n",
            "pairedMsa": f">query\n{pep_seq}\n",
            "templates": [],
        }
    }


def _strip_templates(data_json: dict) -> dict:
    out = json.loads(json.dumps(data_json))
    for ent in out.get("sequences", []):
        if "protein" in ent:
            ent["protein"]["templates"] = []
    return out


def _cif_resmap(cif_dir: Path, pdb: str) -> dict[str, tuple[str, dict]]:
    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure(pdb, str(cif_dir / f"{pdb}.cif"))[0]
    mp = {}
    for ch in st:
        seq, auth_to_idx = [], {}
        for r in ch:
            if r.id[0] == " " and "CA" in r:
                idx = len(seq)
                seq.append(AA3TO1.get(r.resname.upper(), "X"))
                auth_to_idx[(r.id[1], r.id[2].strip())] = (idx, seq[-1])
        if seq:
            mp[ch.id] = ("".join(seq), auth_to_idx)
    return mp


def _apply_atlas_muts(base_seq: str, auth_map: dict, mut_list: list[str]) -> str:
    chars = list(base_seq)
    for m in mut_list:
        mm = re.match(r"^([A-Z])(\d+[A-Z]?)([A-Z])$", m.strip())
        if not mm:
            raise ValueError(f"Bad mutation spec: {m}")
        wt, pos_s, mut_aa = mm.group(1), mm.group(2), mm.group(3)
        pos_num = int(re.match(r"(\d+)", pos_s).group(1))
        icode = pos_s[len(str(pos_num)):]
        idx, obs_wt = auth_map[(pos_num, icode)]
        if obs_wt != wt:
            raise ValueError(f"WT mismatch for {m}: expected {wt}, got {obs_wt}")
        chars[idx] = mut_aa
    return "".join(chars)


def stage_arm_a_bench(paths: TCR3dPaths, af3_root: Path) -> int:
    """Stage paired ON/OFF inference inputs from precomputed pre-cutoff MSA templates when present."""
    pre_dir = paths.precomp_af3_pdb_dir
    if not pre_dir or not pre_dir.exists():
        print("INFO: precomp_af3_pdb_dir not populated; skipping cached-MSA Arm A JSON staging.")
        return 0
    in_dir = af3_root / "arm_a_batch1/inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    pdbs_on_off = [
        "8rlt", "8rlu", "8rlv", "8v4z", "8v50", "8v51", "8i5c", "9iky",
        "8wte", "8wul", "7pb2", "1ao7", "1qrn", "4ftv", "1oga", "2vlr",
    ]
    count = 0
    for pdb in pdbs_on_off:
        src = pre_dir / pdb / f"{pdb}_data.json"
        if not src.exists():
            continue
        base = json.loads(src.read_text())
        for mode, on_flag in (("on", True), ("off", False)):
            job = json.loads(json.dumps(base)) if on_flag else _strip_templates(base)
            job["name"] = f"{pdb}_{mode}"
            job["modelSeeds"] = [1]
            (in_dir / f"{pdb}_{mode}.json").write_text(json.dumps(job))
            count += 1
    for pdb in ("8en8", "7ow5", "8gvb"):
        src = pre_dir / pdb / f"{pdb}_data.json"
        if not src.exists():
            continue
        base = _strip_templates(json.loads(src.read_text()))
        for seed in (2, 3):
            job = json.loads(json.dumps(base))
            job["name"] = f"{pdb}_off_s{seed}"
            job["modelSeeds"] = [seed]
            (in_dir / f"{pdb}_off_s{seed}.json").write_text(json.dumps(job))
            count += 1
    return count


def stage_single_chain_msas(paths: TCR3dPaths, af3_root: Path) -> dict[str, int]:
    """Generate single-chain AF3 data-pipeline JSON inputs for Wang B27 and ATLAS A6 mutations."""
    msa_pend = af3_root / "msa_pending"
    for sub in ("p1_arm_b", "p2_arm_a", "p3_arm_c"):
        (msa_pend / sub).mkdir(parents=True, exist_ok=True)

    counts = {"p1_arm_b": 0, "p2_arm_a": 0, "p3_arm_c": 0}
    cif_dir = paths.rcsb_dir
    if not (cif_dir / "9PBG.cif").exists():
        return counts

    d9 = MMCIF2Dict(str(cif_dir / "9PBG.cif"))
    s9 = ["".join(s.split()) for s in d9["_entity_poly.pdbx_seq_one_letter_code_can"]]
    va_192 = s9[3][:s9[3].find("NIQNP")]
    vb_192 = s9[4][:s9[4].find("EDLKN")]
    tcr_cdr = pd.read_csv(paths.wang_file("tcr_cdr3b.csv"))
    cdr_lu = dict(zip(tcr_cdr["tcr_id"], tcr_cdr["CDR3_b"]))
    for label, seq in [("wang_19_2_va", va_192)] + [
        (f"wang_{v.replace('.', '_').lower()}_vb", vb_192.replace("CASSPATYSTDTQYF", cdr_lu[v]))
        for v in ("19.2", "19.2C1", "19.2C2", "19.2C3", "19.2C4", "19.2C5")
    ]:
        j = {"dialect": "alphafold3", "version": 4, "name": label, "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": seq}}]}
        (msa_pend / "p1_arm_b" / f"{label}.json").write_text(json.dumps(j))
        counts["p1_arm_b"] += 1

    cyc = pd.read_csv(paths.stage0_dir / "atlas_deduplicated_4corner_cycles.csv")
    for tname, base_pdb in (("A6", "1AO7"),):
        if not (cif_dir / f"{base_pdb}.cif").exists():
            continue
        mp = _cif_resmap(cif_dir, base_pdb)
        sub_c = cyc[cyc["TCRname"] == tname]
        for tkey in sorted(sub_c["TCR_mut_key"].unique()):
            ch_part, mut_part = tkey.split(":")
            by_ch: dict[str, list[str]] = {}
            for ch_ab, m in zip((c.strip() for c in ch_part.split("|")), (m.strip() for m in mut_part.split("|"))):
                by_ch.setdefault(ch_ab, []).append(m)
            for ch_ab, mlist in by_ch.items():
                pdb_cid = "D" if ch_ab == "A" else "E"
                mut_seq = _apply_atlas_muts(mp[pdb_cid][0], mp[pdb_cid][1], mlist)
                tag = re.sub(r"[^A-Za-z0-9]", "", "_".join(mlist)).lower()[:24]
                label = f"atlas_{tname.lower()}_{pdb_cid.lower()}_{tag}"
                j = {"dialect": "alphafold3", "version": 4, "name": label, "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": mut_seq}}]}
                (msa_pend / "p3_arm_c" / f"{label}.json").write_text(json.dumps(j))
                counts["p3_arm_c"] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage optional AlphaFold 3 JSON inference inputs.")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--af3-runs-dir", default="./af3_runs")
    args = ap.parse_args()

    paths = get_paths(data_dir=args.data_dir, processed_dir=args.processed_dir, af3_runs_dir=args.af3_runs_dir)
    af3_root = Path(args.af3_runs_dir).expanduser().resolve()
    af3_root.mkdir(parents=True, exist_ok=True)
    n_arm_a = stage_arm_a_bench(paths, af3_root)
    counts = stage_single_chain_msas(paths, af3_root)
    print(f"Staged Arm A JSONs={n_arm_a}, pending MSA chain JSONs={counts} -> {af3_root}")


if __name__ == "__main__":
    main()
