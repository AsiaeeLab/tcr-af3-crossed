"""Independent checks for exact paired inference, assay designs and partial AF3 outputs."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from Bio.PDB.Atom import Atom
from Bio.PDB.Residue import Residue
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import crystal_sham_v2 as crystal
from src import post_gpu_panels as panels
from src.adjudicate import _peptide_motif_clusters
from src.config import get_paths
from src.extract_3d_features import ChainRecord, mean_interface_pae, tcr_mhc_features
from src.post_gpu_cycles import cycle_jobs, measurement_draws
from src.matched_cycles_v2 import standard_cycles
from src.post_gpu_io import Job, staged_jobs
from src.run_v2_post_gpu import run


@pytest.mark.parametrize("n", [12, 13, 14, 15])
def test_exact_signed_rank_assignments_and_bootstrap(n):
    x = np.array([0, 1, 1, -2, -3, 2, 4, 3, -1, 5, 6, 1, -2, 7, 8, 7, 3, 2], float)
    group = np.arange(len(x)) % n
    result = crystal.paired_inference(x, group)
    nonzero = x != 0
    ranks = rankdata(abs(x[nonzero]))
    signed = ranks * np.sign(x[nonzero])
    threshold = abs(signed.sum())
    # Independent pairwise distribution by subsets; component null enumerated directly.
    possible = np.asarray(list(product([-1, 1], repeat=nonzero.sum())), dtype=np.int8)
    assert result["wilcoxon_exact_p"] == np.mean(abs(possible @ ranks) >= threshold)
    signs = np.asarray(list(product([-1, 1], repeat=n)))
    assert result["component_exact_p"] == np.mean(
        abs(signs[:, group[nonzero]] @ signed) >= threshold
    )
    assert result["component_assignments"] == 2**n
    assert result["zeros"] == 1 and result["tied_rank_groups"] == 4
    assert result["wilcoxon_w"] == min(ranks[signed > 0].sum(), ranks[signed < 0].sum())
    assert result["component_ci_lo"] <= np.median(x) <= result["component_ci_hi"]


def test_zero_and_unequal_component_sizes():
    x = crystal.paired_inference([0, 0], ["a", "b"])
    assert x["wilcoxon_exact_p"] == x["component_exact_p"] == 1
    assert x["wilcoxon_w"] == x["component_ci_lo"] == x["component_ci_hi"] == 0
    r = crystal.paired_inference([9, 9, 9, 9, -2], ["a"] * 4 + ["b"])
    assert (r["component_ci_lo"], r["component_ci_hi"]) == (-2, 9)


def residue(i, name, atoms):
    res = Residue((" ", i, " "), name, " ")
    for k, (a, xyz) in enumerate(atoms.items()):
        res.add(Atom(a, np.asarray(xyz, dtype=float), 0, 1, " ", a, k, element=a[0]))
    return res


def geometry(shift=0, missing=False, rotated=False):
    chains = {}

    def add(role, tag, aa, positions, loop=False):
        rs = []
        for i, xyz in enumerate(positions, 1):
            vec = np.array(xyz, dtype=float)
            atoms = {"CA": vec}
            if role == "PEP" and i == 1 and not missing:
                atoms["CB"] = np.array([9.0, 0, 0])
            if rotated:
                rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
                atoms = {k: v @ rotation + [10, 20, 30] for k, v in atoms.items()}
            res = residue(i, "ALA", atoms)
            if role == "PEP":
                res.xtra["label_seq_id"] = i
            rs.append(res)
        chains[role] = ChainRecord(tag, role, rs, aa, (0, len(rs)) if loop else None)

    add("MHC", "A", "AAAA", [(0, 0, 0), (0, 2, 0), (0, 0, 3), (3, 0, 0)])
    add("PEP", "C", "AS", [(0, 0, 5 + shift), (0, 2, 5 + shift)])
    add("TCRA", "D", "A", [(9, 0, 0)], True)
    add("TCRB", "E", "A", [(5, 0, 0)], True)
    return chains


def test_common_atom_mask_signed_cosine_and_three_seed_medians():
    # A contact present only via CB must be removed everywhere once any structure lacks CB.
    data = [geometry(), geometry(2, rotated=True)]
    for k in [0, 1, 3, 4]:
        data.extend(
            geometry(k + i / 10, missing=(k == 3 and i == 4), rotated=(k % 2 == 1))
            for i in range(5)
        )
    ca, contacts, masks = crystal.matched_geometry(data)
    assert ca["PEP"].shape == (22, 2, 3)
    assert all(a == "CA" for _, a in masks["PEP"])
    assert all(not s for s in contacts)
    by_metric = {r["metric"]: r for r in crystal.measure_pair(data, loader=lambda x: x)}
    pep = by_metric["pep_ca_rmsd"]
    assert pep["d_sham"] == pytest.approx(2)
    assert pep["d_af3"] == pytest.approx(4) and pep["d_cryst"] == pytest.approx(2)
    assert pep["pep_displacement_cosine"] == pytest.approx(1)
    assert pep["af3_minus_sham"] == pytest.approx(2)
    assert pep["within_wt_s1_median"] == pytest.approx(0.2)
    # Same-length resolved peptides can contain different internal gaps.
    g = geometry()
    g["PEP"].residues[1].xtra["label_seq_id"] = 3
    ca, _, _ = crystal.matched_geometry([geometry(), g])
    assert ca["PEP"].shape == (2, 1, 3)


def test_crystal_cohort_counts_and_mhc_chain_permutation():
    d = crystal.pair_design(get_paths())
    for name, expected in [
        ("historical_22", (22, 17, 13)),
        ("historical_21_no_9pbg", (21, 16, 12)),
        ("expanded_24", (24, 19, 15)),
        ("expanded_23_no_9pbg", (23, 18, 14)),
    ]:
        g = d[d[name]]
        assert (len(g), g.pdb_wt.nunique(), g.component.nunique()) == expected
    new = d[~d.historical_22]
    assert new.post_cutoff_only.all() and new.exact_non_target_input_match.all()
    assert not new.single_substitution_only.any()
    assert d[d.historical_22].post_cutoff_only.sum() == 19


def test_scaffold_hbonds_contacts_and_bidirectional_pae():
    a = residue(1, "ASP", {"OD1": (3, 0, 0), "CG": (3, 1, 0)})
    d = residue(1, "LYS", {"NZ": (0, 0, 0), "CE": (-1, 0, 0)})
    b = residue(1, "ALA", {"CB": (50, 0, 0)})

    def chain(tag, rs):
        return ChainRecord(tag, "", rs, "")

    cs = {
        "MHC": chain("A", [a]),
        "TCRA": chain("D", [d]),
        "TCRB": chain("E", [b]),
        "PEP": chain("C", [b]),
    }
    v = tcr_mhc_features(cs)
    assert v["tcr_mhc_n_res_pairs_45"] == v["tcr_mhc_n_hbond_respairs_da35_strict"] == 1
    cs["MHC"] = chain("A", [residue(1, "ALA", {"CB": (54.49, 0, 0)})])
    assert tcr_mhc_features(cs)["tcr_mhc_n_sc_nonpolar_respairs_cc45"] == 1
    cs["MHC"] = chain("A", [residue(1, "ALA", {"CB": (54.5, 0, 0)})])
    assert tcr_mhc_features(cs)["tcr_mhc_n_res_pairs_45"] == 0
    ids = np.array(list("ABCDDEA"))
    m = np.arange(len(ids) ** 2).reshape(len(ids), -1)
    expected = np.mean(
        [
            m[i, j]
            for i, a in enumerate(ids)
            for j, b in enumerate(ids)
            if (a == "A" and b in "DE") or (b == "A" and a in "DE")
        ]
    )
    assert mean_interface_pae(m, ids, ["D", "E"], ["A"]) == expected


def test_fixed_crossed_designs_and_all_inner_overlap_checks():
    y, m, w, q = panels.designs(get_paths())
    assert (len(y), len(w), q.Z.notna().sum(), len(q)) == (448, 40, 74, 1026)
    assert (
        (~y.has_c5).sum(),
        (~y.is_k10).sum(),
        y.hydro_outcome.ne("favor").sum(),
    ) == (153, 400, 171)
    for t, motifs, missing in [
        (y, m, 0),
        (w, None, 0),
        (q.dropna(), None, 9),
        (q, None, 0),
    ]:
        motifs = motifs or _peptide_motif_clusters(sorted(set(t.p1) | set(t.p2)))
        folds, ledger = panels.audited_folds(t, motifs)
        assert np.all(pd.DataFrame(ledger).filter(like="shared_").to_numpy() == 0)
        assert sum(len(te) for _, tr, te, _ in folds if not len(tr)) == missing
        if len(t) == 448:
            assert len(folds) == 318
            take = np.concatenate([te for _, _, te, inner in folds if inner])
            assert set(take) == set(np.flatnonzero(t.strict_inner_supported))
            assert len(take) == 442
    q3 = q[(q.r1 != "AS4.4") & (q.r2 != "AS4.4")]
    folds, _ = panels.audited_folds(
        q3, _peptide_motif_clusters(sorted(set(q.p1) | set(q.p2)))
    )
    assert len(q3) == 513 and all(not len(tr) for _, tr, _, _ in folds)
    path = get_paths()
    m = pd.read_csv(path.curated_file("trap_a0201_v2_manifest.csv"))
    for panel, n in [(m[m.panel_tier == "primary60"], 900), (m, 2304)]:
        t = panels.trap_tetrads(panel)
        assert len(t) == n
        assert set(t.p1).isdisjoint(set(t.p2))
        folds, ledger = panels.audited_folds(t, {p: p for p in set(t.p1) | set(t.p2)})
        assert all(not len(tr) for _, tr, _, _ in folds)
        assert all(row["status"] == "no_disjoint_training_tetrads" for row in ledger)


def sample_bank(t):
    pairs = sorted(
        {k for v in t.itertuples() for k in product([v.r1, v.r2], [v.p1, v.p2])}
    )
    rng = np.random.default_rng(44)
    fields = set(sum(panels.engine.MODELS.values(), [])) | {
        "mean_pae_tcr_pep",
        "interface_iptm",
    }
    return pd.DataFrame(
        [
            dict(
                receptor=r,
                peptide=p,
                job_name=f"corner{i}",
                sample=s,
                rank=s,
                is_medoid=int(s == 2),
                **{
                    f: (
                        rng.integers(9)
                        if f.startswith("n_")
                        or f in ("empty_interface", "p4_p8_res_contact_count")
                        else rng.normal()
                    )
                    for f in sorted(fields)
                },
            )
            for i, (r, p) in enumerate(pairs)
            for s in range(5)
        ]
    )


def test_future_binary_arms_pooling_and_zero_shot(tmp_path):
    # Each block has disjoint receptors and motifs, with both outcomes observed.
    t = pd.DataFrame(
        [
            dict(
                r1=f"r{i}",
                r2=f"s{i}",
                p1=f"p{i}",
                p2=f"q{i}",
                Z=i % 2,
                delta_cd69=(-1) ** i * 5.0,
            )
            for i in range(4)
        ]
    )
    m = {p: p for p in set(t.p1) | set(t.p2)}
    s = sample_bank(t)
    panels.binary_cv(s, t, m, tmp_path, "tiny")
    oof = pd.read_csv(tmp_path / "tier2_tiny_oof.csv")
    assert (
        set(oof.selection) == {"top", "mean5", "medoid", "probability625"}
        and oof.p.between(0, 1).all()
    )
    summary = pd.read_csv(tmp_path / "tier2_tiny_summary.csv")
    assert (summary.n_outer_folds == 4).all()
    assert (summary.n_lp_complete + summary.n_lp_quasi <= summary.n_outer_folds).all()
    contrasts = pd.read_csv(tmp_path / "tier2_tiny_model_contrasts.csv")
    assert set(contrasts.scheme) == {"motif", "both", "receptor"}
    assert contrasts.groupby("scheme").size().eq(4 * 5).all()
    diag = pd.read_csv(tmp_path / "tier2_tiny_fold_diagnostics.csv")
    assert set(diag.stage) == {"outer", "inner"}
    assert diag.train_tetrads_sha12.str.fullmatch("[0-9a-f]{12}").all()
    fits = pd.read_csv(tmp_path / "tier2_tiny_fold_fits.csv.gz").merge(
        diag,
        on=["scheme", "fold", "stage", "validation_block"],
        validate="many_to_one",
        how="left",
    )
    assert fits.n_train.eq(fits.n_train_tetrads).all()
    assert fits.n_valid.eq(fits.n_test_tetrads).all()
    assert {
        "is_separable",
        "quasi_separable",
        "C",
    } <= set(fits)
    for quant in [False, True]:
        result = panels.transfer(s, t, s, t, m, quantitative=quant)
        assert set(
            result[result.status.isna() & (result.record == "prediction")].n_train
        ) == {3, 4}
        assert (
            result.loc[result.scheme == "strict_entire_panel", "status"]
            .eq("no_disjoint_yeast_tetrads")
            .all()
        )
        if quant:
            assert (
                result[result.record == "summary"].binary_endpoint_rmse_pp.notna().all()
            )


def test_deposited_trap_primary60_cdr3_spans():
    paths = get_paths()
    manifest = pd.read_csv(paths.curated_file("trap_a0201_v2_manifest.csv"))
    primary = manifest.query("panel_tier == 'primary60'").set_index(
        "receptor_id", verify_integrity=True
    )
    assert len(primary) == 60
    samples = pd.read_csv(paths.v2_dir / "tier2_trap_a0201_corners_5samples.csv")
    samples = samples[samples.receptor.isin(primary.index)].set_index(
        ["receptor", "peptide", "sample"], verify_integrity=True
    )
    expected = pd.MultiIndex.from_product(
        [primary.index, sorted(primary.cognate_epitope.unique()), range(5)],
        names=samples.index.names,
    )
    pd.testing.assert_index_equal(samples.sort_index().index, expected.sort_values())
    receptor = samples.index.get_level_values("receptor")
    np.testing.assert_array_equal(samples.cdr3a_seq, primary.loc[receptor, "cdr3_alpha"])
    np.testing.assert_array_equal(samples.cdr3b_seq, primary.loc[receptor, "cdr3_beta"])


def test_trap_canonical_chain_uses_curated_start_at_outer_cysteine():
    from src.extract_3d_features import load_complex_chains

    paths = get_paths()
    if not paths.af3_runs_v2_dir:
        pytest.skip("Requires the staged primary60 AF3 structures")
    manifest = pd.read_csv(paths.curated_file("trap_a0201_v2_manifest.csv"))
    receptor = manifest.query("panel_tier == 'primary60' and cdr3_alpha == 'CALRCFGNEKLTF'").iloc[0]
    for batch, job, origin in staged_jobs(paths):
        if batch != "b7a" or origin.split("/")[0] != receptor.receptor_id:
            continue
        samples = job.samples()
        if samples:
            _, cif, _, _ = samples[0]
            chains = load_complex_chains(
                cif, receptor.cdr3_alpha, receptor.cdr3_beta, canonical_af3=True
            )
            assert chains["TCRA"].cdr3_seq == receptor.cdr3_alpha
            assert chains["TCRB"].cdr3_seq == receptor.cdr3_beta
            return
    pytest.skip("The internal-cysteine receptor has no completed local AF3 job")


def test_trap_unverified_swaps_strata_and_cluster_bootstrap(tmp_path):
    paths = get_paths(results_dir=tmp_path)
    m = pd.read_csv(paths.curated_file("trap_a0201_v2_manifest.csv")).merge(
        pd.read_csv(paths.curated_file("trap_a0201_study_provenance.csv")),
        on="receptor_id",
    )
    primary = m[m.panel_tier == "primary60"]
    t = panels.trap_tetrads(primary)
    s = sample_bank(t)
    assert panels.evaluate_trap(paths, s, primary) == 60
    rec = pd.read_csv(paths.v2_dir / "tier2_trap_a0201_receptor_contrasts.csv")
    cross = pd.read_csv(paths.v2_dir / "tier2_trap_a0201_tetrads.csv")
    sums = pd.read_csv(paths.v2_dir / "tier2_trap_a0201_summary.csv")
    assert len(cross) == 2700 and len(rec) == 180
    row = cross.iloc[0]
    lookup = rec[rec.selection == row.selection].set_index("receptor_id")
    assert row.af3_iptm == pytest.approx(
        lookup.af3_iptm[row.r1] + lookup.af3_iptm[row.r2]
    )
    assert set(sums.subset) == {"all", "vdjdb_ge2", "vdjdb_eq1", "b2m_99", "b2m_119"}
    assert (
        sums[sums.status == "cluster_sensitivity"].valid_draws.gt(0).all()
        and (
            sums.dropna(subset=["cluster_ci_lo"]).eval("cluster_ci_hi >= cluster_ci_lo")
        ).all()
    )


def test_incremental_empty_job_and_configured_roots(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    monkeypatch.setenv("AF3_RUNS_V2_DIR", str(new))
    p = get_paths(af3_runs_dir=old, results_dir=tmp_path / "out")
    assert p.af3_runs_v2_dir == new
    assert Job(new / "unpublished").samples() == []
    result = run(p, "tier4", available_only=True)
    assert result.observed.tolist() == [0] and result.expected.tolist() == [48]
    assert list(old.iterdir()) == list(new.iterdir()) == []
    with pytest.raises(RuntimeError, match="Incomplete AF3"):
        run(p, "tier4")
    p = get_paths(af3_runs_dir=old, results_dir=new / "forbidden")
    with pytest.raises(ValueError, match="overlaps"):
        run(p, "tier4", True)
    assert not (new / "forbidden").exists()


def test_live_cycle_manifest_and_shared_measurements_when_configured():
    paths = get_paths()
    if not paths.af3_runs_v2_dir or not (paths.atlas_dir / "Mutants.tsv").is_file():
        pytest.skip("Requires AF3 staging manifest and source ATLAS measurements")
    jobs = cycle_jobs(paths, staged_jobs(paths))
    d = standard_cycles(paths)
    import json

    vertices = {tuple(json.loads(c)) for corners in d.corners for c in corners}
    assert vertices == {(m["background"], m["r"], m["p"]) for _, m in jobs}
    assert len(jobs) == 113
    draws = measurement_draws(paths, d)
    assert draws.shape == (3999, 46) and np.isfinite(draws).all()
    assert np.any(np.std(draws, axis=0) > 0.01)


def test_five_sample_publication_cache_and_rank_ties(tmp_path, monkeypatch):
    from src import post_gpu_io as io

    folder = tmp_path / "batch" / "out" / "corner"
    folder.mkdir(parents=True)
    job = Job(folder)
    ranking = folder / "corner_ranking_scores.csv"
    rows = pd.DataFrame(
        {
            "seed": [1] * 5,
            "sample": [4, 3, 2, 1, 0],
            "ranking_score": [0.4, 0.7, 0.7, 0.2, 0.3],
        }
    )
    rows.iloc[:4].to_csv(ranking, index=False)
    assert not job.samples()
    rows.to_csv(ranking, index=False)
    for i in range(5):
        sub = folder / f"seed-1_sample-{i}"
        sub.mkdir()
        for suffix in ("_model.cif", "_confidences.json", "_summary_confidences.json"):
            (sub / f"corner_{sub.name}{suffix}").write_text("payload")
    assert [v[0] for v in job.samples()] == [2, 3, 4, 0, 1]
    calls = []

    def extract(job, files, scaffold):
        calls.append(job.name)
        return pd.DataFrame(
            [
                dict(job_name=job.name, rank=k, sample=v[0], is_medoid=(k == 1))
                for k, v in enumerate(files)
            ]
        )

    monkeypatch.setattr(io, "extract_job", extract)
    cache = tmp_path / "samples.csv"
    for _ in range(2):
        frame = io.sample_table(cache, [(job, {})])
        assert frame.shape[0] == 5
    assert calls == ["corner"]
    rows.loc[0, "ranking_score"] = 0.85
    rows.to_csv(ranking, index=False)
    assert io.sample_table(cache, [(job, {})]).iloc[0]["sample"] == 4
    assert calls == ["corner"] * 2
    annotated = Job(folder, hint_cdr3a="CAELGQKLLF")
    for _ in range(2):
        io.sample_table(cache, [(annotated, {})])
    assert calls == ["corner"] * 3


def test_yang_quantitative_units_and_three_receptor_support(tmp_path):
    _, _, _, t = panels.designs(get_paths())
    s = sample_bank(t)
    m = _peptide_motif_clusters(sorted(set(t.p1) | set(t.p2)))
    for label, q, n in [
        ("all", t, 1026),
        ("three", t[(t.r1 != "AS4.4") & (t.r2 != "AS4.4")].reset_index(drop=True), 513),
    ]:
        folds, _ = panels.audited_folds(q, m)
        panels.engine.continuous_panel(
            s,
            q,
            tmp_path,
            label,
            "delta_cd69",
            m,
            ["both"],
            checked_folds={"both": folds},
            models=["seq3", "seq+local3", "seq+F", "B+F"],
        )
        output = pd.read_csv(tmp_path / f"tier2_{label}_continuous_oof.csv")
        top = output[
            (output.selection == "top") & (output.record == "model")
        ].set_index("model")
        assert top.loc["zero", "rmse"] == pytest.approx(
            np.sqrt(np.mean(q.delta_cd69**2))
        )
        assert top.loc["seq3", "n"] == (n if label == "all" else 0)
        assert (
            output[(output.record == "oof") & (output.model == "zero")].predicted == 0
        ).all()


def test_real_mhc_pae_token_mask_and_permuted_crystal_chain_when_configured():
    import json
    from src.extract_3d_features import (
        extract_single_complex_features,
        load_complex_chains,
    )

    paths = get_paths()
    if not paths.af3_runs_dir or not (paths.rcsb_dir / "9WC2.cif").is_file():
        pytest.skip(
            "Requires completed historical AF3 job and experimental coordinates"
        )
    job = Job(paths.af3_runs_dir / "arm_a_batch1/out/4ftv_off")
    _, cif, confidence, _ = job.samples()[0]
    feat, _ = extract_single_complex_features(
        cif, scaffold_interface=True, canonical_af3=True
    )
    payload = json.loads(confidence.read_bytes())
    ids = np.asarray(payload["token_chain_ids"])
    p = np.asarray(payload["pae"])
    a = ids == "A"
    t = (ids == "D") | (ids == "E")
    assert feat["tcr_mhc_mean_pae"] == pytest.approx(
        (p[a][:, t].mean() + p[t][:, a].mean()) / 2
    )
    assert feat["tcr_mhc_n_res_pairs_45"] > 0
    assert 0 <= feat["tcr_mhc_contact_mean_pae"] <= p.max()
    chains = load_complex_chains(paths.rcsb_dir / "9WC2.cif", preferred_mhc_chain="A")
    assert (chains["MHC"].chain_id, chains["PEP"].chain_id) == ("C", "E")
    assert len({r.xtra["label_seq_id"] for r in chains["PEP"].residues}) == 9


def test_sham_identity_checks_seed_msa_and_template(tmp_path):
    import json

    def folded(name, seed, template):
        folder = tmp_path / name
        folder.mkdir()
        doc = dict(
            name=name,
            modelSeeds=[seed],
            sequences=[
                dict(
                    protein=dict(
                        id="A", sequence="AG", unpairedMsa="AG", templates=template
                    )
                )
            ],
        )
        (folder / (name + "_data.json")).write_text(json.dumps(doc))
        return Job(folder, seed)

    a = folded("first", 1, [])
    b = folded("second", 2, [])
    changed = folded("different", 3, [{"mmcif": "fixture"}])
    assert crystal.folded_input_signature(a) == crystal.folded_input_signature(b)
    assert crystal.folded_input_signature(b) != crystal.folded_input_signature(changed)
    with pytest.raises(ValueError, match="seed mismatch"):
        crystal.folded_input_signature(Job(b.folder, 1))


def test_complete_cycle_analysis_with_fixture_features(tmp_path, monkeypatch):
    import json
    from src import post_gpu_cycles as pipeline

    p = get_paths(results_dir=tmp_path)
    if not (p.atlas_dir / "Mutants.tsv").is_file():
        pytest.skip("Requires ATLAS corner replicate ledger")
    cycles = standard_cycles(p)
    vertices = sorted({tuple(json.loads(k)) for group in cycles.corners for k in group})
    rng = np.random.default_rng(13)
    cols = (
        pipeline.SEQ
        + pipeline.LOCAL3
        + pipeline.GLOBAL3
        + pipeline.SCAFFOLD
        + ["tcr_mhc_contact_mean_pae"]
    )
    rows = [
        dict(
            background=bg,
            r=r,
            p=pep,
            rank=i,
            is_medoid=(i == 1),
            cdr3b_seq="AC" if r == "WT" else "AG",
            pep_seq="IK" if pep == "WT" else "ID",
            **{
                col: rng.integers(9)
                if col.startswith(("n_", "tcr_mhc_n_"))
                else rng.normal()
                for col in cols
            },
        )
        for bg, r, pep in vertices
        for i in range(5)
    ]
    monkeypatch.setattr(pipeline, "cycle_jobs", lambda *args: [])
    monkeypatch.setattr(
        pipeline, "sample_table", lambda *args, **kwargs: pd.DataFrame(rows)
    )
    coverage = pipeline.run_cycles(p, [])
    assert all(a == b for a, b in coverage.values())
    o = pd.read_csv(p.v2_dir / "tier3_combined46_oof_v2.csv")
    assert set(o.status) == {"estimable"} and np.isfinite(o.prediction).all()
    for _, group in o.groupby(["scheme", "selection", "model"]):
        assert group.cycle.nunique() == len(group) == 46
    sk = pd.read_csv(p.v2_dir / "tier3_skempi19_shared_wt_v2.csv")
    assert set("c_" + s for s in pipeline.SCAFFOLD) <= set(sk.feature)
    ok = sk.dropna(subset=["p_exact"])
    assert (ok.p_max_abs_r + 1e-12 >= ok.p_exact).all()


def test_nested_motif_training_excludes_both_motifs_and_all_corners():
    t, motifs, _, _ = panels.designs(get_paths())
    folds, audit = panels.audited_folds(t, motifs, "motif")
    ledger = pd.DataFrame(audit)
    assert (
        (ledger[["shared_motifs", "shared_peptides", "shared_corners"]] == 0)
        .all()
        .all()
    )
    assert ledger.loc[ledger.stage == "outer", "shared_receptors"].gt(0).any()
    assert sorted(i for _, _, te, _ in folds for i in te) == list(range(len(t)))
    for _, tr, te, inner in folds:
        held = set(t.iloc[te].p1.map(motifs)) | set(t.iloc[te].p2.map(motifs))
        keep = ~(t.p1.map(motifs).isin(held) | t.p2.map(motifs).isin(held))
        np.testing.assert_array_equal(tr, np.flatnonzero(keep))
        assert inner
        assert all(set(a) | set(b) <= set(tr) for _, a, b in inner)
        assert sorted(i for _, _, b in inner for i in b) == sorted(tr)


def test_sparse_motif_tuning_uses_every_estimable_validation_case():
    _, _, t, _ = panels.designs(get_paths())
    motifs = _peptide_motif_clusters(sorted(set(t.p1) | set(t.p2)))
    pairs = [{motifs[a], motifs[b]} for a, b in zip(t.p1, t.p2)]
    folds, ledger = panels.audited_folds(t, motifs, "motif")
    assert not any(row["shared_motifs"] or row["shared_corners"] for row in ledger)
    for _, tr, _, inner in folds:
        supported = [i for i in tr if any(pairs[i].isdisjoint(pairs[j]) for j in tr)]
        assert sorted(i for _, _, iv in inner for i in iv) == sorted(supported)


def test_raw_contrast_orientation_charge_and_weighted_intervals():
    from src import tier2_raw as raw
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    t = pd.DataFrame([dict(r1="a", r2="b", p1="p", p2="q", Z=1)])
    s = sample_bank(t)
    # Opposite charges and high confidence on the observed positive diagonal.
    diag = (s.receptor == "a") == (s.peptide == "p")
    s["seq_charge_prod"] = np.where(diag, -1.0, 1.0)
    s["seq_hydro_prod"] = np.where(diag, 3.0, -2.0)
    s["mean_pae_tcr_pep"] = np.where(diag, 2.0, 12.0)
    m = {"p": 0, "q": 1}
    for _, _, d in raw.selections(s, t):
        assert d.negative_mean_pae.item() == 20
        assert d["-seq_charge_prod"].item() == 4
        assert d.seq_charge_prod.item() == -4
        assert d.seq_hydro_prod.item() == 10
        stats = pd.DataFrame(
            raw.raw_statistics(d, m, "tetrad", "toy", "top", 13)
        ).set_index("feature")
        for f in ("negative_mean_pae", "-seq_charge_prod", "seq_hydro_prod"):
            np.testing.assert_allclose(
                stats.loc[
                    f, ["sign_accuracy", "sym_auroc", "sym_auroc_two_way_lo"]
                ].astype(float),
                1.0,
            )
        assert stats.loc["seq_charge_prod", "sym_auroc"] == 0
        assert stats.loc["seq_hydro_prod", "abs_sym_auroc"] == 0.5
    rev = t.assign(p1=t.p2, p2=t.p1, Z=0)
    d = next(raw.selections(s, rev))[2]
    assert d["-seq_charge_prod"].item() == -4
    x = np.array([0, 1, 1, 3])
    z = np.array([1, 0, 1, 0])
    w = np.array([2, 3, 1, 2])
    assert raw.weighted_auc(z, x, w[None, :])[0] == pytest.approx(
        roc_auc_score(z, x, sample_weight=w)
    )
    assert raw.weighted_spearman(z, x, w[None, :])[0] == pytest.approx(
        spearmanr(np.repeat(z, w), np.repeat(x, w)).statistic
    )


def test_corner_permutation_propagates_across_shared_rectangles():
    from src.immrep_corner_audit import corner_graph

    t = pd.DataFrame(
        [
            dict(r1="r", r2="s", p1="p", p2="q", Z=1),
            dict(r1="r", r2="t", p1="p", p2="u", Z=1),
        ]
    )
    corners = panels.corner_labels(t).rename(
        columns={"receptor": "tcr_id_seq", "peptide": "pmhc_id", "activation": "Label"}
    )
    c, ids, components = corner_graph(t, corners)
    assert len(c) == 7 and ids[0, 0] == ids[1, 0] and len(set(components)) == 1
    np.testing.assert_array_equal((1 - c.Label.to_numpy())[ids], [[0, 0, 1, 1]] * 2)


def test_immrep_raw_angstrom_pae_uses_both_directions_and_all_samples(tmp_path):
    import io
    import json
    import tarfile
    from types import SimpleNamespace
    from src.immrep_raw_pae import extract

    t = pd.DataFrame([dict(r1="AAA|BBB", r2="XXX|YYY", p1="H:P", p2="H:Q")])
    t.to_csv(tmp_path / "immrep23_same_hla_tetrads.csv", index=False)
    meta = []
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as f:

        def add(path, body):
            content = json.dumps(body).encode()
            info = tarfile.TarInfo(path)
            info.size = len(content)
            f.addfile(info, io.BytesIO(content))

        for j, (r, p) in enumerate(product([t.r1[0], t.r2[0]], ["P", "Q"])):
            alpha, beta = r.split("|")
            root = f"archive/tcr_{j}"
            add(
                f"{root}/tcr_{j}_data.json",
                dict(
                    sequences=[
                        dict(protein=dict(id=id_, sequence=seq))
                        for id_, seq in zip("ACDE", ["HLASEQ", p, alpha, beta])
                    ]
                ),
            )
            for k in range(5):
                meta.append(
                    dict(
                        tcr_id=j,
                        seed=17,
                        model_number=k,
                        TCRA=alpha,
                        TCRB=beta,
                        MHC_allele="H",
                        MHC_seq="HLASEQ",
                        Epitope=p,
                    )
                )
                pae = (
                    np.array([[0, 2, 4, 0], [6, 0, 0, 7], [8, 0, 0, 1], [0, 1, 3, 0]])
                    + j
                    + k
                )
                filename = (
                    "confidences.json"
                    if j % 2
                    else f"tcr_{j}_seed-17_sample-{k}_confidences.json"
                )
                add(
                    f"{root}/seed-17_sample-{k}/{filename}",
                    dict(token_chain_ids=list("CDEA"), pae=pae.tolist()),
                )
    csv = tmp_path / "confidence.csv"
    pd.DataFrame(meta).to_csv(csv, index=False)
    archive.seek(0)
    raw = extract(
        archive, SimpleNamespace(stage1_dir=tmp_path, immrep_confidence_csv=csv)
    )
    np.testing.assert_allclose(raw.negative_mean_pae, -(7 + raw.tcr_id))
    # Source toolkit averages the maxima for A/D, A/E, C/D and C/E.
    assert raw.loc[raw.tcr_id == 0, "sample_0_ipSAE"].item() == pytest.approx(
        (0.5 + 0.5 + 0.2 + 0.058824) / 4
    )


def test_immrep_missing_source_metric_is_not_a_failed_prediction():
    from src.immrep_corner_audit import allele_table, corner_graph

    t = pd.DataFrame([dict(r1="r", r2="s", p1="p", p2="q", Z=1, mhc="A*01:01")])
    pairs = panels.corner_labels(t).rename(
        columns={"receptor": "tcr_id_seq", "peptide": "pmhc_id", "activation": "Label"}
    )
    pairs = pairs.assign(
        MHC_allele="A*01:01",
        pdockq2_mean=pairs.Label,
        iptm_mean=pairs.Label,
        ipsae_mean=np.nan,
        ipae_mean=pairs.Label,
    )
    corners, ids, _ = corner_graph(t, pairs)
    a = allele_table(pairs, t, corners, ids).set_index("metric")
    assert a.loc["ipSAE", "status"] == "missing_corner_scores"
    assert pd.isna(a.loc["ipSAE", "sign_accuracy"])
    assert a.loc["pDockQ2", "sign_accuracy"] == 1


def test_family_holdout_nearly_constant_peptide_contrast():
    from src.matched_cycles_v2 import family_oof

    # Holding out A6 and B7 leaves one roundoff residual on a fixed peptide.
    systems = ["A6", "B7", "ILA", "ILA", "TK3", "TK3"]
    ids = [[str(i)] for i in range(len(systems))]
    cycles = pd.DataFrame(
        dict(
            system=systems,
            corners=ids,
            measurements=ids,
            dddG=[1, -1, 0, 1, 0, -1],
            c_seq_mw_prod=[2, -2, 0, -3.638e-12, 0, 0],
        )
    )
    predictions = pd.DataFrame(family_oof(cycles, {"seq": ["c_seq_mw_prod"]}))
    held = predictions.query(
        "scheme == 'family' and holdout == 'A6_B7_Tax' and model == 'seq'"
    )
    np.testing.assert_allclose(held.prediction, [0, 0])
    family = predictions.query("scheme == 'family'")
    assert np.isfinite(family.rmse_holdout).all() and family.rmse_holdout.max() < 5.0
    actual = pd.read_csv(
        Path(__file__).resolve().parents[1] / "results/v2/tier3_combined46_oof_v2.csv"
    )
    actual = actual.query("scheme == 'family'")
    assert actual.groupby(["selection", "model"]).cycle.nunique().eq(46).all()
    assert len(actual) == 3 * 4 * 46
    assert np.isfinite(actual.rmse_holdout).all() and actual.rmse_holdout.max() < 5.0


def test_deposit_file_size_limits():
    root = Path(__file__).resolve().parents[1]
    oversized = [
        path.relative_to(root)
        for path in root.rglob("*")
        if ".git" not in path.relative_to(root).parts
        and path.is_file()
        and path.stat().st_size > 40_000_000
    ]
    assert not oversized, oversized
    for splits in (root / "results/v2").glob("*_fold_diagnostics.csv"):
        fits = splits.with_name(splits.name.replace("_diagnostics.csv", "_fits.csv.gz"))
        assert max(splits.stat().st_size, fits.stat().st_size) < 5_000_000
        header = pd.read_csv(splits, nrows=0)
        assert {
            "n_train_tetrads",
            "n_test_tetrads",
            "train_tetrads_sha12",
            "test_tetrads_sha12",
        } <= set(header)
        assert not {"train_tetrads", "test_tetrads"} & set(header)
