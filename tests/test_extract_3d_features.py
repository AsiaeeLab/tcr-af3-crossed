"""Unit tests for 3D geometry extraction, Kabsch alignment, and CDR3-peptide contacts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import get_paths
from src.extract_3d_features import (
    compare_complex_pair,
    extract_single_complex_features,
    find_cdr3_span,
    mutant_shift_direction_cosine,
)


def test_find_cdr3_span_human_and_mouse() -> None:
    va = "KQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLNASLDKSSGRSTLYIAASQPGDSATYLCGIALIGSGAGSYQLTFGKGTKLSV"
    vb = "DSGVTQTPKHLITATGQRVTLRCSPRSGDLSVYWYQQSLDQGLQFLIQYYNGEERAKGNILERFSAQQFPDLHSELNLSSLELGDSALYFCASSPATYSTDTQYFGPGTRLTVL"
    sa = find_cdr3_span(va)
    sb = find_cdr3_span(vb)
    assert sa is not None and sa[2] == "CGIALIGSGAGSYQLTF"
    assert sb is not None and sb[2] == "CASSPATYSTDTQYF"
    m_vb = "DSGVTQTPKHLITATGQRVTLRCSPRSGDLSVYWYQQSLDQGLQFLIQYYNGEERAKGNILERFSAQQFPDLHSELNLSSLELGDSAVYFCASGGGGTLYFGAGTRLSV"
    sm = find_cdr3_span(m_vb)
    assert sm is not None and sm[2] == "CASGGGGTLYF"


@pytest.mark.parametrize("flank,loop,j_tail", [
    ("TDSAIYF", "CAELGQKLLF", "ARGTMLKVDL"),
    ("TAVYY", "CLVGDGKSDGQKLLF", "ARGTMLKVDL"),
    ("TAVYY", "CAVTTDSWGKLQF", "GAGT"),
    ("TAVYY", "CASSLETQYW", "GQS"),
    ("TAVYY", "CASSLETQYW", "ARGT"),
])
def test_cdr3_span_ends_at_imgt_j_anchor(flank, loop, j_tail):
    prefix = "A" * 85 + flank
    seq = prefix + loop + j_tail
    assert find_cdr3_span(seq) == (len(prefix), len(prefix + loop), loop)


def test_7ow5_vs_7ow6_aligned_kabsch_and_self_identity() -> None:
    paths = get_paths()
    rcsb = paths.rcsb_dir
    exp_wt = rcsb / "7OW5.cif"
    exp_mu = rcsb / "7OW6.cif"
    if not exp_wt.exists() or not exp_mu.exists():
        pytest.skip("7OW5/7OW6 RCSB mmCIFs not present under DATA_DIR/rcsb_pdb")

    f_wt, _ = extract_single_complex_features(exp_wt)
    assert f_wt["pep_seq"] == "VVVGAGGVGK"
    assert f_wt["n_contacts_45_tot"] > 0
    assert 0.0 <= f_wt["p4_p8_contacted_frac"] <= 1.0

    self_cmp = compare_complex_pair(exp_wt, exp_wt)
    assert self_cmp["mhc_a1a2_rmsd"] < 1e-6
    assert self_cmp["pep_ca_shift_rmsd"] < 1e-6
    assert self_cmp["contact_jaccard_shift"] == 0.0

    wt_mu = compare_complex_pair(exp_wt, exp_mu)
    assert wt_mu["n_mhc_aligned"] == 180
    assert wt_mu["mhc_a1a2_rmsd"] < 0.5
    assert 0.1 < wt_mu["pep_ca_shift_rmsd"] < 2.0

    if paths.af3_runs_dir and paths.af3_runs_dir.exists():
        matches_wt = list(paths.af3_runs_dir.glob("*/out/7ow5_off/7ow5_off_model.cif"))
        matches_mu = list(paths.af3_runs_dir.glob("*/out/7ow6_off/7ow6_off_model.cif"))
        if matches_wt and matches_mu:
            dir_stat = mutant_shift_direction_cosine(exp_wt, exp_mu, matches_wt[0], matches_mu[0])
            assert -1.0 <= dir_stat["pep_shift_cosine"] <= 1.0
            assert dir_stat["exp_pep_norm"] > 0.0


def test_1ao7_vdomain_alpha_classification() -> None:
    rcsb = get_paths().rcsb_dir
    p = rcsb / "1AO7.cif"
    if not p.exists():
        pytest.skip("1AO7.cif not present under DATA_DIR/rcsb_pdb")
    f, _ = extract_single_complex_features(p)
    assert f["pep_seq"] == "LLFGYPVYV"
    assert f["cdr3a_seq"] == "CAVTTDSWGKLQF"
    assert f["cdr3b_seq"] == "CASRPGLAGGRPEQYF"
    assert f["n_contacts_45_tot"] > 30


def test_8enh_asu_multicopy_and_truncated_mhc_pdbs() -> None:
    rcsb = get_paths().rcsb_dir
    p_8en8 = rcsb / "8EN8.cif"
    p_8enh = rcsb / "8ENH.cif"
    p_5hhm = rcsb / "5HHM.cif"
    p_3tjh = rcsb / "3TJH.cif"
    if not (p_8en8.exists() and p_8enh.exists() and p_5hhm.exists() and p_3tjh.exists()):
        pytest.skip("8EN8/8ENH/5HHM/3TJH RCSB mmCIFs not present under DATA_DIR/rcsb_pdb")

    cmp_8enh = compare_complex_pair(p_8en8, p_8enh)
    assert cmp_8enh["mhc_a1a2_rmsd"] < 1.0
    assert cmp_8enh["cdr3b_ca_shift_rmsd"] < 3.0
    assert cmp_8enh["cdr3a_ca_shift_rmsd"] < 3.0

    f_5hhm, _ = extract_single_complex_features(p_5hhm)
    assert f_5hhm["pep_seq"] == "GILGLVFTL"
    assert f_5hhm["n_contacts_45_tot"] > 0

    f_3tjh, _ = extract_single_complex_features(p_3tjh)
    assert f_3tjh["pep_seq"] == "SPLDSLWWI"
    assert f_3tjh["n_contacts_45_tot"] > 0
