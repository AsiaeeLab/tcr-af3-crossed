"""Check the deposited estimates and exercise both directions of manuscript drift."""

from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.verify_v2_manuscript import Results, check_passage, verify  # noqa: E402


def test_deposited_headlines():
    assert verify() > 0


@pytest.mark.parametrize(
    "source,old,new,metric",
    [
        ("main.tex", "AUROC 0.763--0.958", "AUROC 0.763--0.959", "mhc_auc"),
        ("supplement.tex", "0.715 &", "0.731 &", "wang_single_top"),
        (
            "main.tex",
            "0.802 symmetrized AUROC",
            "0.803 symmetrized AUROC",
            "trap_pae_top_auc",
        ),
        (
            "main.tex",
            "56 constructs, 52 incremental; 46 cycles across 113 unique",
            "52 constructs, 52 incremental; 46 cycles across 113 unique",
            "skempi_total_corners",
        ),
        (
            "main.tex",
            "52 incremental; 46 cycles across 113 constructs total",
            "56 incremental; 46 cycles across 113 constructs total",
            "skempi_incremental_corners",
        ),
        ("tables/table1_cohorts.tex", "900 uniform-", "899 uniform-", "trap_n"),
        (
            "tables/table2_synthesis.tex",
            "0.634 (A*02:01)",
            "0.802 (A*02:01)",
            "trap_corner_auroc",
        ),
        (
            "supplement.tex",
            "Paired TCR CI $[48.4",
            "Paired TCR CI $[48.5",
            "trap_paired_half_tie_ci_lo",
        ),
        ("supplement.tex", "Top 0.807", "Top 0.818", "trap_chain_top_auc"),
        (
            "supplement.tex",
            "Unseen motif & Top & 18.06 & 17.22",
            "Unseen motif & Top & 18.06 & 17.23",
            "yang_all4_motif_top_seq3_rmse",
        ),
        (
            "main.tex",
            r"$\mathrm{seq3}$ 18.26\,pp",
            r"$\mathrm{seq3}$ 18.25\,pp",
            "yang_construct3_motif_top_seq3_rmse",
        ),
        (
            "supplement.tex",
            "Acc.\\ $[100.0, 100.0]",
            "Acc.\\ $[2.5, 100.0]",
            "b0702_two_way_lo",
        ),
        (
            "supplement.tex",
            "Binomial $[2.5, 100.0]",
            "Binomial $[100.0, 100.0]",
            "b0702_cp_lo",
        ),
        (
            "supplement.tex",
            "131.49 & 114.79",
            "114.79 & 131.49",
            "yang_all4_both_top_seq_F_rmse",
        ),
        (
            "supplement.tex",
            "19.85 & 20.36",
            "19.85 & 20.63",
            "yang_construct3_motif_medoid_seq_F_rmse",
        ),
        ("tables/table2_synthesis.tex", "0.997", "0.998", "rmse_system_top_seq_local"),
    ],
)
def test_changed_manuscript_is_detected(tmp_path, source, old, new, metric):
    paper = ROOT.parent / "paper"
    for path in [
        paper / "main.tex",
        paper / "supplement.tex",
        *(paper / "tables").glob("*.tex"),
    ]:
        dest = tmp_path / path.relative_to(paper)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    target = tmp_path / source
    content = target.read_text()
    assert content.count(old) == 1
    target.write_text(content.replace(old, new))
    with pytest.raises(ValueError, match=f"{metric}: manuscript"):
        verify(paper_dir=tmp_path)


@pytest.mark.parametrize(
    "table,selection,feature,column,error",
    [
        (
            "tier2_trap_a0201_primary60_metrics",
            "medoid",
            "n_sc_nonpolar_respairs_cc45",
            "tetrad_sym_auroc_ci_hi",
            "trap_cc_medoid_hi",
        ),
        (
            "tier2_trap_a0201_raw_summary",
            "top",
            "af3_iptm",
            "sym_auroc",
            "trap_iptm_top_auc",
        ),
    ],
)
def test_changed_trap_result_is_detected(
    monkeypatch, table, selection, feature, column, error
):
    read = Results.csv

    def shifted(self, name):
        frame = read(self, name)
        if name == table:
            frame = frame.copy()
            rows = (frame.selection == selection) & (frame.feature == feature)
            if "design" in frame:
                rows &= frame.design == "tetrad"
            assert rows.sum() == 1
            frame.loc[rows, column] += 0.01
        return frame

    monkeypatch.setattr(Results, "csv", shifted)
    with pytest.raises(ValueError, match=error):
        verify()


def test_changed_result_is_detected(monkeypatch):
    read = Results.csv

    def shifted(self, name):
        frame = read(self, name)
        if name == "tier3_woods_kd_audit":
            frame = frame.copy()
            frame.loc[frame.subset == "Kd_ge_1uM", "hi"] = -0.014
        return frame

    monkeypatch.setattr(Results, "csv", shifted)
    with pytest.raises(ValueError, match="phys_hi"):
        verify()


def test_rounding_sign_and_scientific_exponent():
    claim = "Effect <difference:3> Å (P=<p:1e>)"
    metrics = {"difference": -0.76085, "p": 2.302e-6}
    assert not check_passage(["Effect -.761 Å (P=2.3e-6)"], claim, metrics)
    assert check_passage(["Effect -.760 Å (P=2.3e-6)"], claim, metrics)
    assert check_passage(["Effect -.761 Å (P=2.3e-5)"], claim, metrics)
    assert check_passage(["Effect +.761 Å (P=2.3e-6)"], claim, metrics)


def test_prose_bounds_compare_unrounded_estimates():
    claim = "Fraction above <share:gt> and error below <error:lt> Å"
    passage = ["Fraction above half and error below 1.2 Å"]
    assert not check_passage(passage, claim, {"share": 0.5001, "error": 1.1999})
    errors = check_passage(passage, claim, {"share": 0.5, "error": 1.201})
    assert [error.split(":")[0] for error in errors] == ["share", "error"]


def test_decimal_half_ties_and_missing_or_duplicate_passage():
    claim = "Strict accuracy <pct:1>%"
    passage = "Strict accuracy 56.3%"
    assert not check_passage([passage], claim, {"pct": 56.25})
    for blocks in ([], [passage, passage]):
        assert check_passage(blocks, claim, {"pct": 56.25}) == [
            f"expected one passage, found {len(blocks)}: {claim}"
        ]
