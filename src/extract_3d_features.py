"""Sequence-resolved 3D geometry and <4.5 A CDR3-peptide contact extractor for TCR-pHLA complexes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB.MMCIFParser import MMCIFParser

AA3TO1 = {k.upper(): v for k, v in protein_letters_3to1.items()}
AA3TO1.update({"MSE": "M", "SEC": "U", "PYL": "O", "SEP": "S", "TPO": "T", "PTR": "Y"})

POS_CHARGED = {("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"), ("LYS", "NZ")}
NEG_CHARGED = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}

_ALIGNER = PairwiseAligner()
_ALIGNER.mode = "global"
_ALIGNER.match_score = 2.0
_ALIGNER.mismatch_score = -1.0
_ALIGNER.open_gap_score = -5.0
_ALIGNER.extend_gap_score = -1.0


@dataclass(frozen=True)
class ChainRecord:
    chain_id: str
    role: str
    residues: list
    seq: str
    cdr3_range: tuple[int, int] | None = None
    cdr3_seq: str | None = None


def _res_to_1(res) -> str:
    return AA3TO1.get(res.get_resname().upper(), "X")


def find_cdr3_span(seq: str, hint_cdr3: str | None = None) -> tuple[int, int, str] | None:
    """Locate IMGT Cys104..[FW]118 CDR3 loop in a TCR alpha or beta sequence."""
    if hint_cdr3 and hint_cdr3 in seq:
        idx = seq.find(hint_cdr3)
        return idx, idx + len(hint_cdr3), hint_cdr3
    # The J tail follows the loop. Human TRAJ16 has ARGT after Phe118.
    j_tail = r"(?:G[A-Z][GTS]|ARGT)"
    best = None
    for m in re.finditer(rf"(?=(C[A-Z]{{5,25}}[FW]){j_tail})", seq):
        start = m.start()
        if 60 <= start <= 135:
            best = (start, m.end(1), m.group(1))
    if best is not None:
        return best
    m2 = re.search(rf"([A-Z]{{7,20}}[FW]){j_tail}", seq[75:130])
    if m2:
        return 75 + m2.start(1), 75 + m2.end(1), m2.group(1)
    return None


def classify_chain_role(seq: str, hint_cdr3a: str | None = None, hint_cdr3b: str | None = None) -> str:
    """Classify a polymer chain into PEP, B2M, MHC, TCRA, TCRB, or TCR_UNK."""
    L = len(seq)
    if 7 <= L <= 16:
        return "PEP"
    if 85 <= L <= 125 and any(k in seq[:40] for k in ("IQRTP", "MARSV", "KTPQI", "TPKIQ")):
        return "B2M"
    if L >= 170 and any(k in seq[:45] for k in ("GSHSM", "GPHSM", "GPHSL", "SHSMR", "SHSLK", "PHSMR", "MGSHS", "MAVMA", "MVPCT")):
        return "MHC"
    if hint_cdr3a and hint_cdr3a in seq:
        return "TCRA"
    if hint_cdr3b and hint_cdr3b in seq:
        return "TCRB"
    if any(k in seq for k in ("NIQNP", "DIQNP", "PDPAV", "PEDTF", "SIIPED", "NNSIIP")):
        return "TCRA"
    if any(k in seq for k in ("EDLKN", "DLKNV", "EAWGRAD", "VSAEAW", "PEVAVF", "DLNKV", "TRLTV", "TRLSV")):
        return "TCRB"
    if 95 <= L <= 145:
        if any(k in seq for k in ("FGKGT", "FGSGT", "FGTGT", "FGQGT", "FGAGT", "FGEGT", "SDSAS", "SQREQ")):
            return "TCRA"
        if any(k in seq for k in ("GPGTR", "GAGTR", "GEGSR", "GSGTR", "DTQYF", "NEQFF", "ETQYF")):
            return "TCRB"
        if find_cdr3_span(seq):
            return "TCR_UNK"
        return "B2M"
    if L >= 260:
        return "MHC"
    return "TCR_UNK"


def load_complex_chains(
    cif_path: str | Path,
    hint_cdr3a: str | None = None,
    hint_cdr3b: str | None = None,
    preferred_mhc_chain: str | None = None,
    canonical_af3: bool = False,
) -> dict[str, ChainRecord]:
    """Parse first model from mmCIF and assign docked MHC, B2M, PEP, TCRA, TCRB."""
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("complex", str(cif_path))
    model = structure[0]
    raw_chains = []
    for ch in model:
        res = [r for r in ch if "CA" in r and
               (r.id[0] == " " or (preferred_mhc_chain and r.resname in AA3TO1))]
        if not res:
            continue
        seq = "".join(_res_to_1(r) for r in res)
        role = classify_chain_role(seq, hint_cdr3a, hint_cdr3b)
        raw_chains.append((ch.id, role, res, seq))

    if canonical_af3:
        roles = dict(zip("ABCDE", ("MHC", "B2M", "PEP", "TCRA", "TCRB")))
        if {chain for chain, *_ in raw_chains} != set(roles):
            raise ValueError(f"Unexpected chains in staged AF3 complex {cif_path}")
        result = {}
        for chain, _, residues, seq in raw_chains:
            role = roles[chain]
            span = find_cdr3_span(seq, hint_cdr3a if chain == "D" else hint_cdr3b) if chain in "DE" else None
            result[role] = ChainRecord(chain, role, residues, seq, span[:2] if span else None,
                                       span[2] if span else None)
        return result

    def _com(res_list: list) -> np.ndarray:
        return np.mean([r["CA"].coord for r in res_list], axis=0)

    def _min_ca_dist(res_a: list, res_b: list) -> float:
        xa = np.array([r["CA"].coord for r in res_a])
        xb = np.array([r["CA"].coord for r in res_b])
        if len(xa) == 0 or len(xb) == 0:
            return 1e6
        return float(np.min(np.linalg.norm(xa[:, None, :] - xb[None, :, :], axis=2)))

    def _tcr_v_or_cdr3_min_dist(entry: tuple, pep_res: list, hint: str | None) -> float:
        _, _, res, seq = entry
        span = find_cdr3_span(seq, hint)
        sub = res[span[0]:span[1]] if span else res[:min(120, len(res))]
        return _min_ca_dist(sub, pep_res)

    mhcs = [x for x in raw_chains if x[1] == "MHC"]
    peps = [x for x in raw_chains if x[1] == "PEP"]
    if preferred_mhc_chain and any(m[0] == preferred_mhc_chain for m in mhcs):
        peps = [p for p in peps if min(mhcs, key=lambda m: _min_ca_dist(m[2][:180], p[2]))[0]
                == preferred_mhc_chain]
        mhcs = [m for m in mhcs if m[0] == preferred_mhc_chain]
    b2ms = [x for x in raw_chains if x[1] == "B2M"]
    tcr_a_all = [x for x in raw_chains if x[1] == "TCRA"]
    tcr_b_all = [x for x in raw_chains if x[1] == "TCRB"]
    tcr_u_all = [x for x in raw_chains if x[1] == "TCR_UNK"]

    def _assemble_for_pep(pep_entry: tuple | None) -> tuple[float, dict[str, ChainRecord]]:
        res_map: dict[str, ChainRecord] = {}
        if pep_entry is not None:
            res_map["PEP"] = ChainRecord(pep_entry[0], "PEP", pep_entry[2], pep_entry[3])
            p_res = pep_entry[2]
            p_com = _com(p_res)
            if mhcs:
                m_best = min(mhcs, key=lambda x: _min_ca_dist(x[2][:min(180, len(x[2]))], p_res))
                res_map["MHC"] = ChainRecord(m_best[0], "MHC", m_best[2], m_best[3])
                m_anchor = _com(m_best[2][:min(180, len(m_best[2]))])
            else:
                m_anchor = p_com
            if b2ms:
                b_best = min(b2ms, key=lambda x: float(np.linalg.norm(_com(x[2]) - m_anchor)))
                res_map["B2M"] = ChainRecord(b_best[0], "B2M", b_best[2], b_best[3])
            ta = list(tcr_a_all)
            tb = list(tcr_b_all)
            tu = list(tcr_u_all)
            if not ta and tu:
                ca = min(tu, key=lambda x: _tcr_v_or_cdr3_min_dist(x, p_res, hint_cdr3a))
                ta.append(ca)
                tu = [x for x in tu if x[0] != ca[0]]
            if not tb and tu:
                cb = min(tu, key=lambda x: _tcr_v_or_cdr3_min_dist(x, p_res, hint_cdr3b))
                tb.append(cb)
            d_a = 1e6
            if ta:
                ca = min(ta, key=lambda x: _tcr_v_or_cdr3_min_dist(x, p_res, hint_cdr3a))
                d_a = _tcr_v_or_cdr3_min_dist(ca, p_res, hint_cdr3a)
                span = find_cdr3_span(ca[3], hint_cdr3a)
                res_map["TCRA"] = ChainRecord(ca[0], "TCRA", ca[2], ca[3], (span[0], span[1]) if span else None, span[2] if span else None)
            d_b = 1e6
            if tb:
                cb = min(tb, key=lambda x: _tcr_v_or_cdr3_min_dist(x, p_res, hint_cdr3b))
                d_b = _tcr_v_or_cdr3_min_dist(cb, p_res, hint_cdr3b)
                span = find_cdr3_span(cb[3], hint_cdr3b)
                res_map["TCRB"] = ChainRecord(cb[0], "TCRB", cb[2], cb[3], (span[0], span[1]) if span else None, span[2] if span else None)
            d_m = _min_ca_dist(res_map["MHC"].residues[:min(180, len(res_map["MHC"].residues))], p_res) if "MHC" in res_map else 1e6
            return d_m + d_a + d_b, res_map
        if mhcs:
            m0 = mhcs[0]
            res_map["MHC"] = ChainRecord(m0[0], "MHC", m0[2], m0[3])
            m_anchor = _com(m0[2][:min(180, len(m0[2]))])
            if b2ms:
                b0 = min(b2ms, key=lambda x: float(np.linalg.norm(_com(x[2]) - m_anchor)))
                res_map["B2M"] = ChainRecord(b0[0], "B2M", b0[2], b0[3])
            for role, cands, hint in [("TCRA", tcr_a_all, hint_cdr3a), ("TCRB", tcr_b_all, hint_cdr3b)]:
                if cands:
                    c0 = min(cands, key=lambda x: float(np.linalg.norm(_com(x[2][:min(120, len(x[2]))]) - m_anchor)))
                    span = find_cdr3_span(c0[3], hint)
                    res_map[role] = ChainRecord(c0[0], role, c0[2], c0[3], (span[0], span[1]) if span else None, span[2] if span else None)
        return 1e6, res_map

    if not peps:
        _, by_role = _assemble_for_pep(None)
        return by_role

    best_score = 1e9
    by_role: dict[str, ChainRecord] = {}
    for pep_cand in peps:
        sc, candidate_map = _assemble_for_pep(pep_cand)
        if sc < best_score:
            best_score = sc
            by_role = candidate_map
    if preferred_mhc_chain and "PEP" in by_role:
        # Label sequence IDs index the full polymer even across unresolved residues.
        # Author numbering is retained for the MHC groove mask.
        fields = parser._mmcif_dict
        chain = by_role["PEP"]
        labels = {}
        for auth, num, insertion, label in zip(*(fields["_atom_site." + k] for k in
                ("auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code", "label_seq_id"))):
            if auth == chain.chain_id and label not in (".", "?"):
                labels[int(num), insertion if insertion not in ("?", ".") else " "] = int(label)
        for res in chain.residues:
            res.xtra["label_seq_id"] = labels[res.id[1:]]
    return by_role


def align_residue_pairs(res1: list, res2: list, max_pos1: int | None = None) -> tuple[list, list]:
    """Sequence-align two residue lists and return matched residue pairs."""
    s1 = "".join(_res_to_1(r) for r in res1)
    s2 = "".join(_res_to_1(r) for r in res2)
    aln = _ALIGNER.align(s1, s2)[0]
    b1, b2 = aln.aligned
    out1, out2 = [], []
    for (a1, z1), (a2, z2) in zip(b1, b2):
        for i1, i2 in zip(range(a1, z1), range(a2, z2)):
            if max_pos1 is not None and i1 >= max_pos1:
                continue
            if s1[i1] == s2[i2]:
                out1.append(res1[i1])
                out2.append(res2[i2])
    return out1, out2


def compute_kabsch_transform(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (R, cP, cQ) mapping row vectors P onto Q via x' = (x - cP) @ R.T + cQ."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    H = (P - cP).T @ (Q - cQ)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cP, cQ


def apply_transform(coords: np.ndarray, R: np.ndarray, cP: np.ndarray, cQ: np.ndarray) -> np.ndarray:
    return (coords - cP) @ R.T + cQ


def _heavy_atoms(residues: list) -> tuple[np.ndarray, list[tuple[int, str, str, str]]]:
    coords = []
    meta = []
    for pos_idx, res in enumerate(residues):
        rname = res.get_resname().upper()
        for atom in res:
            elem = (atom.element or "").strip().upper()
            aname = atom.get_name().strip().upper()
            if elem == "H" or aname.startswith("H"):
                continue
            coords.append(atom.coord)
            meta.append((pos_idx, rname, aname, elem or aname[0]))
    if not coords:
        return np.zeros((0, 3), dtype=float), []
    return np.asarray(coords, dtype=float), meta


# Atom name -> bonded heavy antecedents. Accept the best available orientation
# for a bifunctional site; count an atom pair once even when both directions pass.
# Both His tautomers are allowed. N/O sites only (no sulfur H bonds). Backbone
# amide N uses CA throughout, including an N terminus; Pro N is always excluded.
# Terminal OXT uses C. Missing antecedents qualify only for distance-only counts.
# Bio.PDB's selected (highest-occupancy) alternate conformer supplies coordinates.
_DONORS = {
    "ARG": {"NE": ("CD", "CZ"), "NH1": ("CZ",), "NH2": ("CZ",)},
    "ASN": {"ND2": ("CG",)}, "GLN": {"NE2": ("CD",)},
    "HIS": {"ND1": ("CG", "CE1"), "NE2": ("CD2", "CE1")},
    "LYS": {"NZ": ("CE",)}, "SER": {"OG": ("CB",)},
    "THR": {"OG1": ("CB",)}, "TRP": {"NE1": ("CD1", "CE2")},
    "TYR": {"OH": ("CZ",)},
}
_ACCEPTORS = {
    "ASP": {"OD1": ("CG",), "OD2": ("CG",)}, "ASN": {"OD1": ("CG",)},
    "GLU": {"OE1": ("CD",), "OE2": ("CD",)}, "GLN": {"OE1": ("CD",)},
    **{r: _DONORS[r] for r in ("HIS", "SER", "THR", "TYR")},
}
_SC_CARBONS = {
    "ALA":"CB", "ARG":"CB CG CD", "ASN":"CB", "ASP":"CB", "CYS":"CB",
    "GLN":"CB CG", "GLU":"CB CG", "HIS":"CB CG CD2 CE1", "ILE":"CB CG1 CG2 CD1",
    "LEU":"CB CG CD1 CD2", "LYS":"CB CG CD CE", "MET":"CB CG CE",
    "PHE":"CB CG CD1 CD2 CE1 CE2 CZ", "PRO":"CB CG CD", "SER":"CB",
    "THR":"CB CG2", "TRP":"CB CG CD1 CD2 CE2 CE3 CZ2 CZ3 CH2",
    "TYR":"CB CG CD1 CD2 CE1 CE2", "VAL":"CB CG1 CG2",
}
_SC_CARBONS = {r: set(names.split()) for r, names in _SC_CARBONS.items()}


def _antecedents(res, atom, donor):
    name = res.get_resname()
    if donor and atom == "N" and name != "PRO":
        return ("CA",)
    if not donor and atom in ("O", "OXT"):
        return ("C",)
    return (_DONORS if donor else _ACCEPTORS).get(name, {}).get(atom, ())


def _angle_at(res, atom, other, antecedents):
    origin = res[atom].coord
    arm = other - origin
    angles = []
    for name in antecedents:
        if name in res:
            bond = res[name].coord - origin
            norm = np.linalg.norm(arm) * np.linalg.norm(bond)
            if norm > 0:
                angles.append(np.degrees(np.arccos(np.clip(arm @ bond / norm, -1, 1))))
    return max(angles, default=-1)


def _chemical_contacts(cdr, pep, tag, count_contacts=False):
    from scipy.spatial import cKDTree

    x, cx = _heavy_atoms(cdr)
    y, py = _heavy_atoms(pep)
    neighbors = cKDTree(x).sparse_distance_matrix(cKDTree(y), 4.5, output_type="coo_matrix")
    hits = {}
    for i, j, distance in zip(neighbors.row, neighbors.col, neighbors.data):
        if distance >= 4.5:
            continue
        ci, cr, ca, _ = cx[i]
        pj, pr, pa, _ = py[j]
        pair = (tag, ci, pj)
        metrics = []
        if count_contacts:
            metrics.append(("n_contacts_45", "n_res_pairs_45"))
        if ca in _SC_CARBONS.get(cr, ()) and pa in _SC_CARBONS.get(pr, ()):
            metrics.append(("n_sc_nonpolar_cc45", "n_sc_nonpolar_respairs_cc45"))
        if distance < 3.5:
            opportunities = []
            for d, da, a, aa in ((cdr[ci], ca, pep[pj], pa), (pep[pj], pa, cdr[ci], ca)):
                prev, nxt = _antecedents(d, da, True), _antecedents(a, aa, False)
                if prev and nxt:
                    opportunities.append((_angle_at(d, da, a[aa].coord, prev),
                                          _angle_at(a, aa, d[da].coord, nxt)))
            for mode, dmin, amin in (("dist", -1, -1), ("strict", 120, 90), ("tight", 130, 100)):
                if any(u >= dmin and v >= amin for u, v in opportunities):
                    metrics.append(("n_hbonds_da35_" + mode, "n_hbond_respairs_da35_" + mode))
        for atoms, residues in metrics:
            for suffix in ("", "_cdr3" + tag.lower(),
                           "_backbone_pep" if pa in ("CA", "C", "O", "OXT", "N") else "_sidechain_pep"):
                hits.setdefault(atoms + suffix, []).append(pair)
                hits.setdefault(residues + suffix, set()).add(pair)
    result = {key: len(pairs) for key, pairs in hits.items()}
    if count_contacts:
        result["residue_pairs"] = hits.get("n_res_pairs_45", set())
    return result


def chemical_features(alpha, beta, peptide):
    a = _chemical_contacts(alpha, peptide, "A")
    b = _chemical_contacts(beta, peptide, "B")
    names = ["n_sc_nonpolar_cc45", "n_sc_nonpolar_respairs_cc45"]
    for mode in ("dist", "strict", "tight"):
        names.extend(["n_hbonds_da35_" + mode, "n_hbond_respairs_da35_" + mode])
    keys = [name + suffix for name in names for suffix in
            ("", "_cdr3a", "_cdr3b", "_backbone_pep", "_sidechain_pep")]
    return {k: a.get(k, 0) + b.get(k, 0) for k in keys}


def tcr_mhc_features(chains, return_pairs=False):
    """Count heavy-atom contacts and chemical contacts across the scaffold interface."""
    keys = ("n_contacts_45", "n_res_pairs_45", "n_hbond_respairs_da35_strict",
            "n_sc_nonpolar_respairs_cc45")
    if [chains[k].chain_id for k in ("TCRA", "TCRB", "MHC")] != ["D", "E", "A"]:
        raise ValueError("Expected scaffold interface D,E versus A")
    counts = [_chemical_contacts(chains[k].residues, chains["MHC"].residues, k, True)
              for k in ("TCRA", "TCRB")]
    result = {"tcr_mhc_" + k: sum(c.get(k, 0) for c in counts) for k in keys}
    if return_pairs:
        pairs = [(chains[role].chain_id, chains[role].residues[i].id[1], chains["MHC"].residues[j].id[1])
                 for side in counts for role,i,j in side["residue_pairs"]]
        return result, pairs
    return result


def mean_interface_pae(pae, chain_ids, left, right):
    """Raw mean PAE in angstroms, equally weighting both alignment directions."""
    a, b = np.isin(chain_ids, left), np.isin(chain_ids, right)
    if not (a.any() and b.any()) or pae.shape != (len(a), len(a)):
        raise ValueError("Invalid AF3 token chain IDs or PAE dimensions")
    return float((pae[np.ix_(a, b)].mean() + pae[np.ix_(b, a)].mean()) / 2)


def _cdr3_pep_contacts(cdr_res: list, pep_res: list, chain_tag: str) -> dict[str, Any]:
    c_xyz, c_meta = _heavy_atoms(cdr_res)
    p_xyz, p_meta = _heavy_atoms(pep_res)
    if len(c_xyz) == 0 or len(p_xyz) == 0:
        return {
            "n_45": 0, "n_38": 0, "n_hb_35": 0, "n_sb_40": 0, "n_cc_45": 0,
            "pep_min_dists": [25.0] * len(pep_res), "pairs_45": set(),
        }
    dmat = np.linalg.norm(c_xyz[:, None, :] - p_xyz[None, :, :], axis=2)
    mask45 = dmat < 4.5
    mask38 = dmat < 3.8
    i_idx, j_idx = np.where(mask45)

    n_hb = n_sb = n_cc = 0
    pairs_45 = set()
    for ii, jj in zip(i_idx, j_idx):
        ci, crn, can, c_elem = c_meta[ii]
        pj, prn, pan, p_elem = p_meta[jj]
        d = float(dmat[ii, jj])
        pairs_45.add((chain_tag, int(ci), int(pj) + 1))
        if d < 3.5 and c_elem in ("N", "O") and p_elem in ("N", "O"):
            n_hb += 1
        if d < 4.0 and (
            ((crn, can) in POS_CHARGED and (prn, pan) in NEG_CHARGED)
            or ((crn, can) in NEG_CHARGED and (prn, pan) in POS_CHARGED)
        ):
            n_sb += 1
        if c_elem == "C" and p_elem == "C":
            n_cc += 1

    pep_min = [
        float(dmat[:, cols].min()) if (cols := [k for k, m in enumerate(p_meta) if m[0] == pj_res]) else 25.0
        for pj_res in range(len(pep_res))
    ]
    return {
        "n_45": int(mask45.sum()),
        "n_38": int(mask38.sum()),
        "n_hb_35": int(n_hb),
        "n_sb_40": int(n_sb),
        "n_cc_45": int(n_cc),
        "pep_min_dists": pep_min,
        "pairs_45": pairs_45,
    }


def _pose_angles_and_com(chains: dict[str, ChainRecord]) -> dict[str, float]:
    pep = chains.get("PEP")
    tcra = chains.get("TCRA")
    tcrb = chains.get("TCRB")
    mhc = chains.get("MHC")
    if not (pep and tcra and tcrb and mhc and tcra.cdr3_range and tcrb.cdr3_range):
        return {"tcr_com_x": np.nan, "tcr_com_y": np.nan, "tcr_com_z": np.nan, "theta_cross_deg": np.nan, "theta_inc_deg": np.nan}

    pep_ca = np.array([r["CA"].coord for r in pep.residues])
    p_vec = pep_ca[-1] - pep_ca[0]
    p_hat = p_vec / (np.linalg.norm(p_vec) + 1e-12)

    mhc_ca = np.array([r["CA"].coord for r in mhc.residues[:180]])
    m_cent = mhc_ca.mean(axis=0)
    _, _, vt = np.linalg.svd(mhc_ca - m_cent)
    groove_norm = vt[-1]
    if np.dot(groove_norm, pep_ca.mean(axis=0) - m_cent) < 0:
        groove_norm = -groove_norm

    e3 = groove_norm / (np.linalg.norm(groove_norm) + 1e-12)
    e1 = p_hat - np.dot(p_hat, e3) * e3
    e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(e3, e1)

    va_ca = np.array([r["CA"].coord for r in tcra.residues[:min(115, len(tcra.residues))]])
    vb_ca = np.array([r["CA"].coord for r in tcrb.residues[:min(115, len(tcrb.residues))]])
    v_com = 0.5 * (va_ca.mean(axis=0) + vb_ca.mean(axis=0))
    rel = v_com - pep_ca.mean(axis=0)

    cys_a = tcra.residues[tcra.cdr3_range[0]]["CA"].coord
    cys_b = tcrb.residues[tcrb.cdr3_range[0]]["CA"].coord
    ab_vec = cys_b - cys_a
    ab_proj = ab_vec - np.dot(ab_vec, e3) * e3
    ab_hat = ab_proj / (np.linalg.norm(ab_proj) + 1e-12)
    theta_cross = float(np.degrees(np.arccos(np.clip(np.dot(e1, ab_hat), -1.0, 1.0))))

    cdr3_mid = 0.5 * (cys_a + cys_b)
    tcr_axis = v_com - cdr3_mid
    tcr_axis /= np.linalg.norm(tcr_axis) + 1e-12
    theta_inc = float(np.degrees(np.arccos(np.clip(np.dot(tcr_axis, e3), -1.0, 1.0))))

    return {
        "tcr_com_x": float(np.dot(rel, e1)),
        "tcr_com_y": float(np.dot(rel, e2)),
        "tcr_com_z": float(np.dot(rel, e3)),
        "theta_cross_deg": theta_cross,
        "theta_inc_deg": theta_inc,
    }


def _chain_mean_plddt(residues: list) -> float:
    vals = [atom.get_bfactor() for r in residues for atom in r if atom.get_name() == "CA"]
    return float(np.mean(vals)) if vals else np.nan


def _parse_af3_confidences(cif_path: Path) -> dict[str, float]:
    out = {
        "af3_ranking_score": np.nan,
        "af3_iptm": np.nan,
        "af3_ptm": np.nan,
        "af3_has_clash": np.nan,
        "af3_pae_tcr_pep": np.nan,
        "af3_ipde_tcr_pep": np.nan,
    }
    stem = cif_path.name
    prefix = stem[:-len("_model.cif")] if stem.endswith("_model.cif") else cif_path.stem
    sum_p = cif_path.parent / f"{prefix}_summary_confidences.json"
    if sum_p.exists():
        sc = json.loads(sum_p.read_text())
        out["af3_ranking_score"] = float(sc.get("ranking_score", np.nan))
        out["af3_iptm"] = float(sc.get("iptm", np.nan))
        out["af3_ptm"] = float(sc.get("ptm", np.nan))
        out["af3_has_clash"] = float(sc.get("has_clash", np.nan))
    return out


def _features_from_chains(
    chains: dict[str, ChainRecord],
    cif_path: str | Path,
    include_confidences: bool = True,
    scaffold_interface: bool = False,
) -> tuple[dict[str, Any], set[tuple[str, int, int]]]:
    p = Path(cif_path)
    pep = chains.get("PEP")
    tcra = chains.get("TCRA")
    tcrb = chains.get("TCRB")

    cdr3a_res = tcra.residues[tcra.cdr3_range[0]:tcra.cdr3_range[1]] if (tcra and tcra.cdr3_range) else []
    cdr3b_res = tcrb.residues[tcrb.cdr3_range[0]:tcrb.cdr3_range[1]] if (tcrb and tcrb.cdr3_range) else []
    pep_res = pep.residues if pep else []

    ca_stat = _cdr3_pep_contacts(cdr3a_res, pep_res, "A")
    cb_stat = _cdr3_pep_contacts(cdr3b_res, pep_res, "B")
    L_pep = len(pep_res)
    mid_lo = 3 if L_pep >= 8 else 1
    mid_hi = max(mid_lo + 1, L_pep - 1) if L_pep >= 5 else L_pep
    pep_min_both = [min(a, b) for a, b in zip(ca_stat["pep_min_dists"], cb_stat["pep_min_dists"])]
    bulge_dists = pep_min_both[mid_lo:mid_hi]
    bulge_contacted = [d < 4.5 for d in bulge_dists]
    p48_contacts = sum(1 for (_, _, pp) in (ca_stat["pairs_45"] | cb_stat["pairs_45"]) if (mid_lo + 1) <= pp <= mid_hi)

    pose = _pose_angles_and_com(chains) if include_confidences else {"tcr_com_x": np.nan, "tcr_com_y": np.nan, "tcr_com_z": np.nan, "theta_cross_deg": np.nan, "theta_inc_deg": np.nan}
    conf = _parse_af3_confidences(p) if include_confidences else {"af3_ranking_score": np.nan, "af3_iptm": np.nan, "af3_ptm": np.nan, "af3_has_clash": np.nan, "af3_pae_tcr_pep": np.nan, "af3_ipde_tcr_pep": np.nan}

    prefix = p.name[:-len("_model.cif")] if p.name.endswith("_model.cif") else p.stem
    conf_p = p.parent / f"{prefix}_confidences.json"
    if scaffold_interface:
        scaffold_features, scaffold_pairs = tcr_mhc_features(chains, return_pairs=True)
        conf.update(scaffold_features)
        conf["tcr_mhc_contact_mean_pae"] = np.nan
    if include_confidences and conf_p.exists() and pep and tcra and tcrb:
        cj = json.loads(conf_p.read_text())
        if "pae" in cj and "token_chain_ids" in cj:
            tchains = np.array(cj["token_chain_ids"])
            pae = np.asarray(cj["pae"], dtype=float)
            pep_m = tchains == pep.chain_id
            tcr_m = (tchains == tcra.chain_id) | (tchains == tcrb.chain_id)
            if pep_m.any() and tcr_m.any():
                sub_pae = np.concatenate([pae[np.ix_(pep_m, tcr_m)].ravel(), pae[np.ix_(tcr_m, pep_m)].ravel()])
                conf["af3_pae_tcr_pep"] = float(np.mean(1.0 / (1.0 + (sub_pae / 10.0) ** 2)))
                if "contact_probs" in cj:
                    pde = np.asarray(cj["contact_probs"], dtype=float)
                    conf["af3_ipde_tcr_pep"] = float(pde[np.ix_(pep_m, tcr_m)].mean())
                tcr_ids = [tcra.chain_id, tcrb.chain_id]
                conf["mean_pae_tcr_pep"] = mean_interface_pae(pae, tchains, tcr_ids, [pep.chain_id])
                if scaffold_interface:
                    conf["tcr_mhc_mean_pae"] = mean_interface_pae(pae, tchains, tcr_ids, [chains["MHC"].chain_id])
                    tokens = {(c,int(r)): i for i,(c,r) in enumerate(zip(tchains,cj["token_res_ids"]))}
                    if scaffold_pairs:
                        left,right = np.asarray([(tokens[c,r],tokens["A",s]) for c,r,s in scaffold_pairs]).T
                        conf["tcr_mhc_contact_mean_pae"] = float((pae[left,right]+pae[right,left]).mean()/2)

    feats = {
        "cif_file": p.name,
        "pep_seq": pep.seq if pep else "",
        "cdr3a_seq": tcra.cdr3_seq if tcra else "",
        "cdr3b_seq": tcrb.cdr3_seq if tcrb else "",
        **pose,
        "plddt_pep_mean": _chain_mean_plddt(pep_res),
        "plddt_cdr3a_mean": _chain_mean_plddt(cdr3a_res),
        "plddt_cdr3b_mean": _chain_mean_plddt(cdr3b_res),
        **conf,
        "iptm": conf["af3_iptm"],
        "ptm": conf["af3_ptm"],
        "ranking_score": conf["af3_ranking_score"],
        **chemical_features(cdr3a_res, cdr3b_res, pep_res),
        "p4_p8_contact_frac": float(np.mean([d < 4.5 for d in pep_min_both[3:8]])) if L_pep >= 4 else 0.0,
        "n_contacts_45_a": ca_stat["n_45"],
        "n_contacts_45_b": cb_stat["n_45"],
        "n_contacts_45_tot": ca_stat["n_45"] + cb_stat["n_45"],
        "n_res_pairs_45_tot": len(ca_stat["pairs_45"]) + len(cb_stat["pairs_45"]),
        "n_contacts_38_a": ca_stat["n_38"],
        "n_contacts_38_b": cb_stat["n_38"],
        "n_contacts_38_tot": ca_stat["n_38"] + cb_stat["n_38"],
        "n_hbonds_35_a": ca_stat["n_hb_35"],
        "n_hbonds_35_b": cb_stat["n_hb_35"],
        "n_hbonds_35_tot": ca_stat["n_hb_35"] + cb_stat["n_hb_35"],
        "n_salt_bridges_40": ca_stat["n_sb_40"] + cb_stat["n_sb_40"],
        "n_hydrophobic_cc_45": ca_stat["n_cc_45"] + cb_stat["n_cc_45"],
        "p4_p8_contacted_frac": float(np.mean(bulge_contacted)) if bulge_contacted else 0.0,
        "p4_p8_res_contact_count": int(p48_contacts),
        "p4_p8_mean_min_dist": float(np.mean(bulge_dists)) if bulge_dists else 25.0,
        "empty_interface": int((ca_stat["n_45"] + cb_stat["n_45"]) == 0),
    }
    return feats, (ca_stat["pairs_45"] | cb_stat["pairs_45"])


def extract_single_complex_features(
    cif_path: str | Path,
    hint_cdr3a: str | None = None,
    hint_cdr3b: str | None = None,
    include_confidences: bool = True,
    scaffold_interface: bool = False,
    canonical_af3: bool = False,
) -> tuple[dict[str, Any], set[tuple[str, int, int]]]:
    """Extract global pose/confidence and <4.5 A local geometry features from a CIF."""
    p = Path(cif_path)
    chains = load_complex_chains(p, hint_cdr3a=hint_cdr3a, hint_cdr3b=hint_cdr3b,
                                 canonical_af3=canonical_af3)
    return _features_from_chains(chains, p, include_confidences=include_confidences,
                                 scaffold_interface=scaffold_interface)


def assign_medoid_samples(df_corners_5samples, cif_paths, canonical_af3=False,
                          hint_cdr3a=None, hint_cdr3b=None):
    """Paths are keyed by (job_name, sample). Ties go to the lowest sample ID."""
    from itertools import combinations

    out = df_corners_5samples.copy()
    out["is_medoid"] = 0
    out["mean_sample_rmsd"] = np.nan
    for job, group in out.groupby("job_name"):
        group = group.sort_values("sample")
        if group["sample"].tolist() != list(range(5)):
            raise ValueError(f"Expected five unique samples for {job}")
        coords = []
        for sample in group["sample"]:
            chains = load_complex_chains(cif_paths[job, sample], hint_cdr3a, hint_cdr3b,
                                         canonical_af3=canonical_af3)
            mhc = chains["MHC"]
            if mhc.chain_id != "A":
                raise ValueError(f"Unexpected groove chain for {job}")
            residues = list(chains["PEP"].residues)
            for role in ("TCRA", "TCRB"):
                chain = chains[role]
                if chain.cdr3_range is None:
                    raise ValueError(f"Missing {role} loop for {job}")
                residues.extend(chain.residues[slice(*chain.cdr3_range)])
            mask = mhc.residues[:180] + residues
            ids = [(r.get_full_id()[2:], r.resname) for r in mask]
            if coords and ids != coords[0][2]:
                raise ValueError(f"Inconsistent coordinate mask in {job}")
            coords.append((np.array([r["CA"].coord for r in mhc.residues[:180]]),
                           np.array([r["CA"].coord for r in residues]), ids))
        distances = np.zeros((5, 5))
        for i, j in combinations(range(5), 2):
            transform = compute_kabsch_transform(coords[i][0], coords[j][0])
            diff = apply_transform(coords[i][1], *transform) - coords[j][1]
            distances[i, j] = distances[j, i] = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        means = distances.sum(axis=1) / 4
        out.loc[group.index, "mean_sample_rmsd"] = means
        out.loc[group.index[np.argmin(means)], "is_medoid"] = 1
    return out


def compare_complex_pair(
    cif_wt: str | Path,
    cif_mut: str | Path,
    hint_cdr3a: str | None = None,
    hint_cdr3b: str | None = None,
) -> dict[str, Any]:
    """Compare two complexes after sequence-aligned Kabsch superposition on MHC alpha1-alpha2."""
    c_wt = load_complex_chains(cif_wt, hint_cdr3a, hint_cdr3b)
    c_mu = load_complex_chains(cif_mut, hint_cdr3a, hint_cdr3b)
    m_wt, m_mu = align_residue_pairs(c_wt["MHC"].residues, c_mu["MHC"].residues, max_pos1=180)
    ca_m1 = np.array([r["CA"].coord for r in m_wt])
    ca_m2 = np.array([r["CA"].coord for r in m_mu])
    R, cP, cQ = compute_kabsch_transform(ca_m2, ca_m1)
    mhc_rmsd = float(np.sqrt(np.mean(np.sum((ca_m1 - apply_transform(ca_m2, R, cP, cQ)) ** 2, axis=1))))

    p1, p2 = c_wt["PEP"].residues, c_mu["PEP"].residues
    p_len = min(len(p1), len(p2))
    ca_p1 = np.array([r["CA"].coord for r in p1[:p_len]])
    ca_p2 = apply_transform(np.array([r["CA"].coord for r in p2[:p_len]]), R, cP, cQ)
    pep_diffs = ca_p2 - ca_p1
    pep_ca_rmsd = float(np.sqrt(np.mean(np.sum(pep_diffs ** 2, axis=1))))
    pep_ca_max = float(np.max(np.linalg.norm(pep_diffs, axis=1)))

    sh1, sh2 = [], []
    for ra, rb in zip(p1[:p_len], p2[:p_len]):
        mb = {a.get_name(): a.coord for a in rb if (a.element or "").strip().upper() != "H"}
        for a in ra:
            if (a.element or "").strip().upper() != "H" and a.get_name() in mb:
                sh1.append(a.coord)
                sh2.append(mb[a.get_name()])
    sh1_a = np.asarray(sh1, dtype=float)
    sh2_a = apply_transform(np.asarray(sh2, dtype=float), R, cP, cQ)
    pep_heavy_rmsd = float(np.sqrt(np.mean(np.sum((sh1_a - sh2_a) ** 2, axis=1))))

    def _cdr_shift(role: str) -> float:
        r1, r2 = c_wt.get(role), c_mu.get(role)
        if not (r1 and r2 and r1.cdr3_range and r2.cdr3_range):
            return np.nan
        a1, a2 = align_residue_pairs(r1.residues[r1.cdr3_range[0]:r1.cdr3_range[1]], r2.residues[r2.cdr3_range[0]:r2.cdr3_range[1]])
        if not a1:
            return np.nan
        x1 = np.array([r["CA"].coord for r in a1])
        x2 = apply_transform(np.array([r["CA"].coord for r in a2]), R, cP, cQ)
        return float(np.sqrt(np.mean(np.sum((x1 - x2) ** 2, axis=1))))

    cdr3a_rmsd = _cdr_shift("TCRA")
    cdr3b_rmsd = _cdr_shift("TCRB")
    _, pairs_wt = _features_from_chains(c_wt, cif_wt, include_confidences=False)
    _, pairs_mu = _features_from_chains(c_mu, cif_mut, include_confidences=False)
    union = len(pairs_wt | pairs_mu)
    jacc_shift = float(1.0 - len(pairs_wt & pairs_mu) / union) if union > 0 else 0.0

    return {
        "n_mhc_aligned": len(m_wt),
        "mhc_a1a2_rmsd": mhc_rmsd,
        "pep_ca_shift_rmsd": pep_ca_rmsd,
        "pep_ca_shift_max": pep_ca_max,
        "pep_heavy_shift_rmsd": pep_heavy_rmsd,
        "pep_ca_diff_flat": pep_diffs.ravel().tolist(),
        "cdr3a_ca_shift_rmsd": cdr3a_rmsd,
        "cdr3b_ca_shift_rmsd": cdr3b_rmsd,
        "contact_jaccard_shift": jacc_shift,
        "n_contacts_wt": len(pairs_wt),
        "n_contacts_mut": len(pairs_mu),
    }


def mutant_shift_direction_cosine(
    exp_wt_cif: str | Path,
    exp_mut_cif: str | Path,
    pred_wt_cif: str | Path,
    pred_mut_cif: str | Path,
) -> dict[str, float]:
    """Project all 4 structures onto exp_wt MHC alpha1-alpha2 frame and compute cosine(dX_pred, dX_exp)."""
    c_ew = load_complex_chains(exp_wt_cif)
    c_em = load_complex_chains(exp_mut_cif)
    c_pw = load_complex_chains(pred_wt_cif)
    c_pm = load_complex_chains(pred_mut_cif)

    def _pep_ca_in_ew_frame(c_src: dict[str, ChainRecord]) -> np.ndarray:
        m_ref, m_src = align_residue_pairs(c_ew["MHC"].residues, c_src["MHC"].residues, max_pos1=180)
        ca_ref = np.array([r["CA"].coord for r in m_ref])
        ca_src = np.array([r["CA"].coord for r in m_src])
        R, cP, cQ = compute_kabsch_transform(ca_src, ca_ref)
        return apply_transform(np.array([r["CA"].coord for r in c_src["PEP"].residues]), R, cP, cQ)

    p_ew = np.array([r["CA"].coord for r in c_ew["PEP"].residues])
    p_em = _pep_ca_in_ew_frame(c_em)
    p_pw = _pep_ca_in_ew_frame(c_pw)
    p_pm = _pep_ca_in_ew_frame(c_pm)

    n = min(len(p_ew), len(p_em), len(p_pw), len(p_pm))
    dx_exp = (p_em[:n] - p_ew[:n]).ravel()
    dx_pred = (p_pm[:n] - p_pw[:n]).ravel()
    n_exp = float(np.linalg.norm(dx_exp))
    n_pred = float(np.linalg.norm(dx_pred))
    cos = float(np.dot(dx_exp, dx_pred) / (n_exp * n_pred)) if (n_exp > 1e-8 and n_pred > 1e-8) else 0.0
    return {
        "exp_pep_norm": n_exp,
        "pred_pep_norm": n_pred,
        "pep_shift_cosine": cos,
        "wt_pep_rmsd_vs_exp": float(np.sqrt(np.mean(np.sum((p_pw[:n] - p_ew[:n]) ** 2, axis=1)))),
        "mut_pep_rmsd_vs_exp": float(np.sqrt(np.mean(np.sum((p_pm[:n] - p_em[:n]) ** 2, axis=1)))),
    }
