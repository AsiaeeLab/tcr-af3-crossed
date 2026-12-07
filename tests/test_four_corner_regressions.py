"""Regression checks for the six post-GPU export and figure corrections."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

DEPOSIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPOSIT))

# ruff: noqa: E402
from src.config import get_paths
from src.four_corner import contrasts_at
from src.matched_cycles_v2 import family_oof, standard_cycles
from src.post_gpu_cycles import measurement_draws
from src.predictor_generalization import AF3_CUTOFF, COMMON_CUTOFF, woods_rmsd_summary
from src import plot_figures_v2 as figures


def test_fifths_bilinear_and_decimal_ties():
    # Equal fifths must match bit-for-bit at zero and away from zero.
    counts = np.array([1, 6, 2, 5, 2, 0, 0, 0, 1, 6, 2, 3])[:, None] / 5
    indices = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    values = contrasts_at(counts, indices, ["n_sc_nonpolar_respairs_cc45"], 5)
    np.testing.assert_array_equal(values.ravel(), [0, 2 / 5, 2 / 5])
    scores = np.array([0.85, 0.81, 0.83, 0.82, 0.94, 0.81, 0.83, 0.91])[:, None]
    scores = contrasts_at(scores, indices[:2], ["af3_iptm"])
    np.testing.assert_array_equal(scores.ravel(), [0.01, 0.01])

    # Mean masses of the two receptors and peptides have non-binary denominators.
    sequences = np.array(
        [["AGW", "AYI"], ["GGI", "ACI"], ["AGW", "ACI"], ["GGI", "AYI"]]
    )
    u1, u2 = (89 + 75 + 204) / 3, (75 + 75 + 131) / 3
    v1, v2 = (89 + 181 + 131) / 3, (89 + 121 + 131) / 3
    products = np.array([u1 * v1, u2 * v2, u1 * v2, u2 * v1])[:, None]
    delta = contrasts_at(
        products, [indices[0], [2, 3, 0, 1]], ["seq_mw_prod"], sequences=sequences
    )
    np.testing.assert_array_equal(
        delta.ravel(), [(u1 - u2) * (v1 - v2), -(u1 - u2) * (v1 - v2)]
    )


@pytest.mark.parametrize("scheme", ["family", "system"])
def test_training_noise_is_discarded_in_both_holdouts(scheme):
    ids = [[str(i)] for i in range(5)]
    panel = pd.DataFrame(
        dict(
            system=["A6", "X", "X", "Y", "Y"],
            measurements=ids,
            corners=ids,
            dddG=[9.0, 0, 2, 0, 2],
            feature=[7.0, 0, 2e-10, 0, 2e-10],
        )
    )
    rows = pd.DataFrame(family_oof(panel, {"ridge": ["feature"]}))
    held = rows.query("system=='A6' and scheme==@scheme").set_index("model")
    assert (
        held.loc["ridge", "prediction"]
        == held.loc["training_mean", "prediction"]
        == 1.0
    )


def test_a6_paired_means_have_only_empirically_possible_values():
    paths = get_paths()
    cycles = (
        standard_cycles(paths)
        .query("system=='A6' and stratum.str.startswith('ATLAS')")
        .reset_index(drop=True)
    )
    draws, counts = measurement_draws(paths, cycles, return_information=True)
    runs = pd.read_csv(paths.curated_file("a6_spr_experiments.csv"))
    assert len(cycles) == 11 and sum(n[0] for n in counts) == 16
    for i, cycle in enumerate(cycles.itertuples()):
        chain, mut = cycle.r.split(":")
        receptor = mut[0] + {"A": "D", "B": "E"}[chain] + mut[1:]
        peptide = cycle.p[0] + "C" + cycle.p[1:]
        matched = runs[
            runs.mut1.isin([receptor, peptide]) & runs.mut2.isin([receptor, peptide])
        ]
        assert counts[i] == [len(matched)] * 4
        possible = np.unique(
            np.mean(list(product(matched.dddG, repeat=len(matched))), axis=1).round(10)
        )
        np.testing.assert_array_equal(np.unique(draws[:, i].round(10)), possible)


def test_woods_uses_same_finite_pdbs_and_strict_cutoff_dates():
    dates = pd.to_datetime(
        [AF3_CUTOFF, COMMON_CUTOFF, "2023-06-02", "2023-06-03"], utc=True
    )
    frames = {}
    for model, values in [("af3", [8, 4, 6, 50]), ("boltz", [5, 7, 1, np.nan])]:
        data = pd.DataFrame(
            dict(pdb=list("abcd"), mhc_class="I", pdb_date=dates, job_name=list("abcd"))
        )
        for metric in ("docking", "cdr", "peptide", "mhc", "tcr"):
            for i in range(5):
                data[f"{metric}_rmsd_{model}_{i}"] = values
        frames[model] = data
    result = (
        pd.DataFrame(woods_rmsd_summary(frames))
        .query(
            "metric=='cdr_rmsd' & selection=='five_rank_slot_median' & period=='post'"
        )
        .set_index(["cutoff", "model"])
    )
    assert result.loc[
        (AF3_CUTOFF, "af3"), ["n_pdb", "n_finite", "median"]
    ].tolist() == [3, 2, 5]
    assert result.loc[
        (COMMON_CUTOFF, "af3"), ["n_pdb", "n_finite", "median"]
    ].tolist() == [2, 1, 6]
    assert result.loc[(COMMON_CUTOFF, "af3_minus_boltz"), "median"] == 5


def test_prefer_primary_trap_even_if_only_one_primary_file_exists(
    tmp_path, monkeypatch
):
    prefix = "tier2_trap_a0201"
    schema = figures.table(prefix + "_raw_summary").iloc[:0]
    row = dict(
        status="observed",
        n=2304,
        design="tetrad",
        subset="all",
        selection="top",
        feature="negative_mean_pae",
        sym_auroc=0.6,
        sym_auroc_two_way_lo=0.4,
        sym_auroc_two_way_hi=0.75,
    )
    frame = pd.DataFrame([row], columns=schema.columns)
    monkeypatch.setattr(figures, "RESULTS", tmp_path)
    for suffix in ("raw_summary", "summary"):
        frame.to_csv(tmp_path / f"{prefix}_{suffix}.csv", index=False)
    assert figures.primary_trap_estimates()[2] == 2304
    frame.assign(n=900, sym_auroc=0.7).to_csv(
        tmp_path / f"{prefix}_primary60_summary.csv", index=False
    )
    _, values, n = figures.primary_trap_estimates()
    assert n == 900 and values["negative_mean_pae"][0] == 0.7
    pd.DataFrame([dict(status="awaiting_complete_corners")]).to_csv(
        tmp_path / f"{prefix}_primary60_summary.csv", index=False
    )
    assert figures.primary_trap_estimates() == ("AUROC", {}, None)


def test_wang_and_energy_exports():
    out = DEPOSIT / "results/v2"
    wang = (
        pd.read_csv(out / "tier2_wang_cd69_raw_summary.csv")
        .query(
            "design=='tetrad' and selection=='mean5' and feature=='n_sc_nonpolar_respairs_cc45'"
        )
        .iloc[0]
    )
    assert wang.sym_auroc == wang.sym_auroc_exact_counts == pytest.approx(0.8440625)
    raw = pd.read_csv(out / "tier2_wang_cd69_raw_contrasts.csv").query(
        "selection=='mean5'"
    )
    signed = (2 * raw.Z - 1) * raw.n_sc_nonpolar_respairs_cc45
    assert wang.strict_sign_accuracy == (signed > 0).mean()
    assert wang.sign_accuracy == ((signed > 0) + 0.5 * (signed == 0)).mean()
    models = (
        pd.read_csv(out / "tier2_wang_cd69_model_contrasts.csv")
        .query(
            "selection=='medoid' & scheme=='both' & full=='seq+global3' & baseline=='seq3'"
        )
        .iloc[0]
    )
    np.testing.assert_allclose(
        models[["delta_bits", "two_way_lo", "two_way_hi"]].astype(float),
        [1.293, 0.325, 3.948],
        atol=0.0005,
    )
    for cohort, p in [("atlas27", 4044 / 4608), ("skempi19", 0.5)]:
        frame = pd.read_csv(out / f"tier3_{cohort}_shared_wt_v2.csv")
        assert frame.query("selection=='top'").p_max_abs_r.min() == pytest.approx(p)
        if cohort == "atlas27":
            assert frame.p_max_abs_r.min() == pytest.approx(2560 / 4608)
        else:
            assert (
                (frame.query("record=='coupling'").filter(regex=r"^c_seq_") == 0)
                .all()
                .all()
            )
    rmse = (
        pd.read_csv(out / "tier3_combined46_oof_summary_v2.csv")
        .query("selection=='top' & model=='seq+local'")
        .set_index("scheme")
        .rmse
    )
    np.testing.assert_allclose(
        rmse.loc[["family", "system"]], [1.055481, 0.996818], atol=5e-7
    )


def test_woods_export_denominators_and_medians():
    woods = pd.read_csv(DEPOSIT / "results/v2/tier4_woods_boltz_and_dihedrals.csv")
    five = woods.query("selection=='five_rank_slot_median' and metric=='mhc_rmsd'")
    for _, rows in five.groupby(["cutoff", "model"]):
        assert (rows.n_pdb.sum(), rows.n_finite.sum()) == (287, 284)
    boltz = woods.query(
        "selection=='five_rank_slot_median' and model=='boltz' and period=='post'"
    )
    for (cut, cls), n, medians in [
        ((AF3_CUTOFF, "I"), 51, [0.679, 0.745, 0.294]),
        ((AF3_CUTOFF, "II"), 13, [0.566, 1.540, 0.468]),
        ((COMMON_CUTOFF, "I"), 11, [0.701, 4.279, 1.513]),
        ((COMMON_CUTOFF, "II"), 7, [0.607, 2.651, 1.838]),
    ]:
        group = boltz.query("cutoff==@cut and mhc_class==@cls").set_index("metric")
        assert group.n_finite.eq(n).all()
        np.testing.assert_allclose(
            group.loc[["mhc_rmsd", "cdr_rmsd", "peptide_rmsd"], "median"],
            medians,
            atol=0.0005,
        )


def test_sequence_only_pooling_preserves_identical_oof_predictions():
    out = DEPOSIT / "results/v2"
    d = pd.read_csv(out / "tier2_yeast_v2_oof.csv", float_precision="round_trip")
    models = d.query("model=='seq3'").pivot(
        index=["scheme", "tetrad"], columns="selection", values="p"
    )
    np.testing.assert_array_equal(models["probability625"], models["mean5"])


def test_fig4c_uses_four_family_points_and_pooled_rmse():
    import matplotlib.pyplot as plt

    fig = figures.figure_four()
    try:
        ax = next(
            ax for ax in fig.axes if ax.get_xlabel() == "Held-out error (kcal/mol)"
        )
        family = [line for line in ax.lines if line.get_marker() == "s"]
        assert len(family) == 4 and all(len(line.get_xdata()) == 4 for line in family)
        pooled = [
            line.get_xdata().item() for line in ax.lines if line.get_marker() == "D"
        ]
        np.testing.assert_allclose(
            pooled, [1.192406, 1.069722, 1.070051, 1.055481], atol=5e-7
        )
    finally:
        plt.close(fig)
