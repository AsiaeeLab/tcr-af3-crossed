"""Small exact references for v2 statistics and geometry."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from Bio.PDB.Atom import Atom
from Bio.PDB.Residue import Residue
from scipy.special import expit, ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.repertoire_v2 import (
    decomposition,
    scale_score,
    sparse_projection,
    weighted_projection,
)
from src.extract_3d_features import chemical_features
from src.matched_cycles_v2 import (
    attach_structural_contrasts,
    corner_bootstrap,
    family_oof,
    standard_cycles,
    support_group,
)
from src.predictor_generalization import imgt_region, map_numbered_regions
from src.tier2_v2_engine import pool_probability, ridge_path, separation
from src.tetrad_stats import B27_GRID, _fit_at_c, _odd_scale_fit


def test_sparse_deleted_residuals_on_disconnected_graph_with_bridge():
    r = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3])
    p = np.array([0, 1, 0, 1, 2, 3, 4, 3, 4])
    s = np.random.default_rng(42).normal(size=len(r))
    x = np.c_[np.eye(4)[r], np.eye(5)[p]]
    e, h, k = sparse_projection(r, p, s)
    hat = x @ np.linalg.pinv(x)
    assert k == np.linalg.matrix_rank(x)
    np.testing.assert_allclose(h, np.diag(hat), atol=1e-12)
    np.testing.assert_allclose(e, s - hat @ s, atol=1e-12)
    loo = []
    for i in np.flatnonzero(h < 1 - 1e-8):
        train = np.arange(len(r)) != i
        err = s[i] - x[i] @ np.linalg.lstsq(x[train], s[train], rcond=None)[0]
        loo.append(err)
        assert err == pytest.approx(e[i] / (1 - h[i]))
    df = pd.DataFrame(dict(r=r, p=p, y=s > 0, prefix=p))
    v = s[h < 1 - 1e-8]
    assert decomposition(df, s)[0]["add_loo"] == pytest.approx(
        1 - np.sum(np.square(loo)) / sum((v - v.mean()) ** 2)
    )
    w = np.arange(1, len(r) + 1.0)
    coef = np.linalg.lstsq(x * np.sqrt(w[:, None]), s * np.sqrt(w), rcond=None)[0]
    np.testing.assert_allclose(
        weighted_projection(r, p, s, w), s - x @ coef, atol=1e-10
    )


def test_probability_scales_preserve_ranks_and_change_interactions():
    s = np.array([0.1, 0.2, 0.6, 0.9])
    log = scale_score(s, "logit")
    probit = scale_score(s, "probit")
    np.testing.assert_allclose(expit(log), s)
    np.testing.assert_allclose(ndtr(probit), s)
    assert np.all(np.diff(log) > 0) and np.all(np.diff(probit) > 0)
    r, p = zip(*product(range(2), repeat=2))
    assert not np.allclose(
        sparse_projection(r, p, log)[0], sparse_projection(r, p, s)[0]
    )
    with pytest.raises(ValueError):
        scale_score([0.2, 31], "probit")


def residue(name, atoms):
    res = Residue((" ", 1, " "), name, " ")
    for i, (key, coord) in enumerate(atoms.items()):
        res.add(
            Atom(key, np.array(coord, dtype=float), 0, 1, " ", key, i, element=key[0])
        )
    return res


def test_chemical_opportunities_require_compatible_sites_and_angles():
    donor = residue("LYS", {"NZ": (0, 0, 0), "CE": (-1, 0, 0)})
    acceptor = residue("ASP", {"OD1": (3, 0, 0), "CG": (3, 1, 0)})
    q = chemical_features([donor], [], [acceptor])
    assert q["n_hbonds_da35_strict"] == q["n_hbond_respairs_da35_strict_cdr3a"] == 1
    assert q["n_hbonds_da35_tight"] == 0
    assert q["n_sc_nonpolar_cc45"] == 0
    other = residue("LYS", {"NZ": (3, 0, 0), "CE": (4, 0, 0)})
    assert chemical_features([donor], [], [other])["n_hbonds_da35_dist"] == 0
    wrong = residue("LYS", {"NZ": (0, 0, 0), "CE": (0, 1, 0)})
    q = chemical_features([wrong], [], [acceptor])
    assert q["n_hbonds_da35_dist"] == 1 and q["n_hbonds_da35_strict"] == 0
    at_cutoff = residue("ASP", {"OD1": (3.5, 0, 0), "CG": (4, 0, 0)})
    assert chemical_features([donor], [], [at_cutoff])["n_hbonds_da35_dist"] == 0


def test_complete_and_quasi_separation_and_ridge_path():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    z = np.array([0, 0, 1, 1])
    assert separation(x, z)["is_separable"]
    assert not separation(x, [1, 0, 1, 0])["is_separable"]
    q = separation(np.array([[1, 0], [0, 1], [0, 1]]), [1, 0, 1])
    assert q["quasi_separable"] and not q["is_separable"]
    path = ridge_path(x[None], z)[0]
    for b, c in zip(path, B27_GRID):
        scale = _odd_scale_fit(x)
        fit = _fit_at_c(x / scale, z, c, 1e-10, "newton-cholesky")
        np.testing.assert_allclose(
            expit(x @ b), fit.predict_proba(x / scale)[:, 1], atol=1e-7
        )


def test_probability_pool_is_exact_nonlinear_marginal():
    bank = np.random.default_rng(42).normal(size=(4, 5, 2))
    w = np.array([1.5, -0.6])
    got = pool_probability(
        bank, np.array([[0, 1, 2, 3]]), np.array([[0, 1]]), w[None]
    ).item()
    exact = np.mean(
        [
            expit((bank[0, i] + bank[1, j] - bank[2, k] - bank[3, last]) @ w)
            for i, j, k, last in product(range(5), repeat=4)
        ]
    )
    assert got == pytest.approx(exact)


def test_shared_wt_group_preserves_incidence_and_corner_uncertainty():
    pairs = [("a", "x"), ("b", "x"), ("a", "y"), ("b", "y"), ("c", "z")]
    d = pd.DataFrame(pairs, columns=["r", "p"]).assign(system="A6", stratum="SPR")
    maps, n, exact = support_group(d)
    maps = list(maps)
    assert n == 4 and exact and len({tuple(k) for k in maps}) == 4
    for k in maps:
        assert k[4] == 4
        for col in ("r", "p"):
            a = d[col].to_numpy()
            assert np.array_equal(a[:, None] == a, a[k, None] == a[k])
    ledger = pd.DataFrame(
        dict(
            measurement=["wt", "wt", "other"],
            block=["one", "one", "two"],
            replicate=[0, 1, 0],
            energy=[1.0, 3.0, 5.0],
        )
    )
    members = pd.DataFrame(
        dict(cycle=[0, 1, 1], measurement=["wt", "wt", "other"], coefficient=[1, 1, -1])
    )
    b = corner_bootstrap(ledger, members, n=100)
    np.testing.assert_allclose(b[:, 0] - b[:, 1], 5)
    assert b[:, 0].std() > 0


def test_family_purge_and_imgt_boundaries():
    d = pd.DataFrame(
        dict(
            system=["A6", "B7", "4FTV", "3D3V", "other"],
            dddG=[1, 2, 3, 4, 5],
            corners=["shared", "c2", "c3", "c4", "shared"],
            measurements=["a", "b", "c", "d", "e"],
        )
    )
    out = pd.DataFrame(family_oof(d, {}))
    target = out.query(
        "scheme=='family' and holdout=='A6_B7_Tax' and model=='training_mean'"
    )
    assert (
        len(target) == 4
        and target.n_train.eq(0).all()
        and target.prediction.isna().all()
    )
    seq = [
        imgt_region(n)
        for n in (
            1,
            23,
            26,
            27,
            38,
            39,
            41,
            55,
            56,
            65,
            66,
            104,
            105,
            117,
            118,
            128,
            129,
        )
    ]
    assert seq == ["framework"] * 3 + ["cdr1"] * 2 + ["framework"] * 3 + [
        "cdr2"
    ] * 2 + ["framework"] * 2 + ["cdr3"] * 2 + ["framework"] * 2 + [None]
    states = [
        ((104, " "), "C"),
        ((105, " "), "A"),
        ((106, " "), "-"),
        ((111, "A"), "G"),
        ((117, " "), "V"),
        ((118, " "), "F"),
    ]
    assert map_numbered_regions("XXCAGVF", states, 2) == {
        2: "framework",
        3: "cdr3",
        4: "cdr3",
        5: "cdr3",
        6: "framework",
    }


def test_exact_twin_cycle_count_and_standard_cycle_loader():
    import networkx as nx
    from src.repertoire_v2 import count_simple_cycles
    from src.config import get_paths

    graph = nx.Graph()
    graph.add_edges_from((("r", r), ("p", p)) for r, p in product(range(3), repeat=2))
    assert count_simple_cycles(graph) == 15
    d = standard_cycles(get_paths())
    assert len(d) == 46 and d.p.str.startswith("MHC:").sum() == 19
    a = d[d.stratum.str.startswith("ATLAS")]
    assert support_group(a)[1] == 4608
    maps, n, _ = support_group(a[a.system == "A6"])
    assert len({tuple(mapping) for mapping in maps}) == n == 96
    # A constant corner phenotype must vanish in every contrast, including
    # cycles whose deposited multisubstitution name contains a vertical bar.
    import json

    keys = {tuple(json.loads(k)) for group in d.corners for k in group}
    corners = pd.DataFrame(sorted(keys), columns=["background", "r", "p"]).assign(
        feature=1.0
    )
    assert attach_structural_contrasts(d, corners).c_feature.eq(0).all()


def test_deposited_v2_denominators_and_paired_estimates():
    """Guard the v2 scientific estimands independently of the frozen v1 verifiers."""
    import json
    from src.config import get_paths

    out = get_paths().results_dir / "v2"
    if not (out / "tier1_table_s2_complete.csv").is_file():
        pytest.skip("V2 outputs have not been generated")
    table = pd.read_csv(out / "tier1_table_s2_complete.csv").set_index(
        ["cohort", "score"]
    )
    row = table.loc["IEDB_pooled", "-PAE"]
    assert (row.edges, row.cognates, row.cycle_rank, row.nonbridge) == (
        199960,
        9307,
        189823,
        199736,
    )
    assert row.add_loo == pytest.approx(0.35147, abs=0.00001)
    scales = pd.read_csv(out / "tier1_scale_sensitivity.csv")
    scales = scales[scales.score == "pdockq2_mean"].set_index("scale")
    np.testing.assert_allclose(
        scales.loc[["raw", "logit", "probit"], "add_loo"],
        [-0.10572, 0.03915, 0.01043],
        atol=0.00001,
    )
    cycles = json.loads((out / "tier1_iedb_cognate_cycles.json").read_text())["pooled"]
    assert (
        cycles["cycle_rank"],
        cycles["c4"],
        cycles["same_hla_c4"],
        cycles["same_hla_discordant_n"],
    ) == (430, 5151, 4955, 150468)
    assert cycles["simple_cycles_length_ge6"] == 295555787920
    samples = pd.read_csv(out / "tier2_k10_corners_5samples_v2.csv")
    assert (
        len(samples) == 265 and samples.groupby("job_name").is_medoid.sum().eq(1).all()
    )
    assert samples.groupby("job_name")["sample"].nunique().eq(5).all()
    subsets = pd.read_csv(out / "tier2_k10_364_subsets.csv")
    assert (
        len(subsets) == 2 * 4 * 364
        and subsets.groupby(["scheme", "selection"]).features.nunique().eq(364).all()
    )
    d = pd.read_csv(out / "tier2_k10_model_contrasts.csv")
    top = d.query("scheme=='motif' & selection=='top' & baseline=='seq3'").set_index(
        "full"
    )
    np.testing.assert_allclose(
        top.loc[["seq+F", "B+F"], "delta_bits"], [-0.01917, 0.01243], atol=0.00001
    )
    native = pd.read_csv(out / "tier3_a6_shared_wt_v2.csv")
    test = native[native.record == "association"].dropna(subset=["rho"])
    assert test.assignments.eq(96).all() and (test.p_max_abs_r >= test.p_exact).all()
    assert test.p_max_abs_r_historical_family.min() == pytest.approx(70 / 96)
    historical = test.dropna(subset=["p_max_abs_r_historical_family"])
    assert (historical.p_max_abs_r >= historical.p_max_abs_r_historical_family).all()
    regions = pd.read_csv(out / "tier4_af3_regional_cdr123_per_pdb.csv")
    assert regions.groupby("alignment").pdb_id.nunique().to_dict() == {
        "mhc_groove": 269,
        "tcr_v_framework": 269,
    }
    assert regions.query("alignment=='mhc_groove'").period.value_counts().to_dict() == {
        "pre": 181,
        "post": 88,
    }
    summaries = pd.read_csv(out / "tier4_six_predictors_summary.csv")
    pre = summaries.query(
        "cohort=='common_complete' & selection=='five_model_median' & metric=='paired_gap' & period=='pre'"
    )
    post = summaries.query(
        "cohort=='common_complete' & selection=='five_model_median' & metric=='paired_gap' & period=='post'"
    )
    assert len(pre) == len(post) == 6 and pre.n.eq(210).all() and post.n.eq(32).all()
