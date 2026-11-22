# Crossed Comparisons of AlphaFold 3 Scores for T-Cell Receptor Specificity

**Manuscript:** *Crossed comparisons of AlphaFold 3 scores for T-cell receptor specificity*  
**Author:** Amir Asiaee, Department of Biostatistics, Vanderbilt University Medical Center, Nashville, TN 37232, USA (`amir.asiaeetaheri@vumc.org`)

## Scientific Overview

This repository provides a reproducible bipartite identifiability, structural geometry, and template-ablation pipeline evaluating AlphaFold 3 TCR–pHLA specificity across four progressively tighter tiers of structural resolution under the unified structural model $s_{rp} = a_r + b_p + \phi_{g(r),h(p)} + \tau_{rp}$:

1. **Tier 1 — Repertoire Scale (`Woods–Altin` & `IMMREP23`):** On any bipartite assay graph $G = (V_R, V_P, E)$ of $m$ edges, $v = n_R + n_P$ vertices, and $c$ components, additive receptor ($a_r$) and pHLA ($b_p$) baselines span $k = v - c$ degrees of freedom, leaving an orthogonal cycle-contrast subspace of dimension $c_{\mathrm{rank}}(G) = m - v + c$ (**Proposition S1**). Cognate-only subgraphs collapse to $c_{\mathrm{rank}} = 0$ in CRESTA, MHC-matched, and IMMREP23 (`430` across `9,307` cognate edges in Woods–Altin IEDB). Additive baselines absorb `36.5%–68.5%` of score variance across both corpora (`42.0%–45.8%` negative ipAE in Woods–Altin; `43.9%–68.5%` across nine IMMREP23 metrics), while joint categorical prefix-by-HLA groups capture `48.7%–71.3%` in-sample (`11.9%–50.8%` adjusted; `-0.4%–35.5%` non-singleton OOF). Crossing all `1,635` same-HLA $2\times 2$ swaps (**Corollary S1**) recovers `85.7%` orientation accuracy for `pDockQ2` (`83.3%`, `0.907` symmetrized AUROC for `ipTM`) and `0.913` symmetrized (`0.903` canonical) OOF AUROC across `279` vertex-disjoint folds (`+0.440` bits/tetrad, $P = 0.001$).
2. **Tier 2 — Fixed-Scaffold Loop Scale (`Wang–Garcia B27` & `Yang 2022`):** Holding `HLA-B*27:05` and the `TRAV21`/`TRBV9` germline scaffold constant across `48` folded opposite-preference yeast swaps (`9` peptides, `43` distinct corners, cycle rank `29`, `5` motif clusters forming `6` unique motif-pair fold blocks), global `ipTM` discriminates at chance (`0.490` AUROC) and the `15`-feature baseline $B$ reaches `0.802` symmetrized AUROC (`39/48`). Sequence chemistry alone classifies all `48/48` swaps (`1.000`, `+0.357` bits vs. chance), while adding `14` local `<4.5 Å` CDR3β–peptide contacts $F$ sharpens held-out pairing probabilities to `+0.715` bits (`+0.661` bits over $B$, exact $2^6$ one-sided $P = 0.0312$, MC $P = 0.034$; `+0.358` bits over sequence-only, exact $P = 0.0156$, MC $P = 0.015$; `46/48` and `0.998` AUROC by `<4.5 Å` CDR3β contacts alone). Corner-level shuffling across the `43` corners collapses the gain (`-0.057` median bits).
3. **Tier 3 — Soluble Thermodynamics & Dynamics (`ATLAS`, `SKEMPI-TCR`, `DynaTPH`):** Single-study SPR deduplication (`PMID 23736024`, `298.15 K`, excluding typo record `347`) yields `13` A6 four-corner cycles (`29` folded corner complexes) where $\Delta\Delta\Delta G = C(\Delta G)$ correlates univariately with `CDR3α pLDDT` ($\rho = -0.780$, BH $q = 0.041$) and tight `<3.8 Å` contacts ($\rho(|C|,|\Delta\Delta\Delta G|) = +0.638$, $q = 0.275$), while LOOCV RMSE (`0.731` kcal/mol) improves over the leave-one-out training mean (`0.764` kcal/mol) by `4.3%`. In `SKEMPI-TCR` (`531` observations across `458` unique PDB–mutation pairs), buried core mutations shift $|\Delta\Delta G|$ `10.3`-fold over surface controls (`0.944` vs. `0.091` kcal/mol; PDB-cluster $P = 2.21 \times 10^{-6}$), and `39` cross-interface double mutants double `19` within-side pairs (`0.588` vs. `0.272` kcal/mol, $P = 0.0127$). In `DynaTPH` (`256` complexes, three `40–50 ns` replicates/complex, `38.4 µs` cumulative), static crystal `CDR3β` contacts mirror MD sums ($\rho = +0.902$, $n=197$), whereas uncrossed MD sums fail on equilibrium $K_d$ ($\rho = -0.069$, $n=198$) on a `195`-edge graph of cycle rank `1`.
4. **Tier 4 — Atomic Coordinate Scale (`TCR3d-Pre21 / Post21`):** Across `22` release-date-audited crystal pairs (`19` post-`2021-09-30`, `3` pre-release; `15` single-residue and `7` multi-residue swaps) and `9` template-OFF wild-type multi-seed comparisons (`3` complexes $\times$ `3` seeds), wild-type seed dispersion turns over `58.3%` of `<4.5 Å` contacts (`0.306 Å` peptide, `0.738 Å` `CDR3β`), exceeding median experimental crystal turnover (`14.6%`; `0.303 Å` peptide, `0.426 Å` `CDR3β`). Templates pin pre-release pairs (`0.098 Å`, `0.0%` turnover) while amplifying post-release peptide-mutant `CDR3β` shifts (`1.669 Å` ON vs. `1.092 Å` OFF; e.g., `8YIV/8YJ2`: `10.719 -> 1.092 Å`).

## Public Datasets & Accessions

| Cohort / Resource | Public Accession / URL | Scope Used | Role in Pipeline |
|---|---|---|---|
| **Woods–Altin AF3 triad corpus** | Zenodo `22967485` (`doi:10.1126/sciadv.aef5674`) | CRESTA (`1,433`), MHC-matched (`1,620`), IEDB (`199,960`) | Cycle rank & additive residual decomposition |
| **IMMREP23 (`AF3TCRpMHC`)** | GitHub `Alexasparis/AF3TCRpMHC` (`PMID 42568581`) | `3,484` pairs, `1,635` same-HLA swaps (`549` corners); `269`-PDB 5-sample | Same-HLA swaps, prefix×HLA grouping, dispersion |
| **Wang–Garcia B27 yeast & CD69** | Zenodo `20171908` (`19.2` + `19.2C1–C5`; `PDB 9PBG, 9PBH`) | `1,676` yeast tetrads (`48` folded / `43` corners); `40` act. tetrads | Fixed-HLA `CDR3β` swap benchmark ($B$ vs $B \cup F$) |
| **Yang 2022 B27 panel** | *Nature* `41586_2022_5501_MOESM10_ESM.xlsx` (`PMID 36477533`) | `19` 9-mers $\times$ `4` `HLA-B*27` TCRs (`7N2N–7N2S`) | Continuous CD69% swap inventory |
| **ATLAS** | `https://atlas.wenglab.org` (`PMID 28160322, 23736024`) | `958` $\Delta G$; `13` single-study A6 SPR cycles (`29` corners) | Signed $\Delta\Delta\Delta G = C(\Delta G)$ LOOCV & univariate links |
| **SKEMPI 2.0 (`SKEMPI-TCR`)** | BSC `skempi_v2.csv` (`PMID 30020414`) | `677` TCR rows (`531` single, `458` unique); `58` double cycles | Core/surface calibration (`10.3x`) & cross-interface coupling |
| **DynaTPH** | GitHub `leifugroup/DynaTPH` (`doi:10.64898/2026.08.19.745737`) | `256` MD complexes; `197` matched crystals; `198` $K_d$ ($c_{\mathrm{rank}}=1$) | Crystal `<4.5 Å` vs explicit-solvent MD persistence |
| **TCR3d 2.0 + RCSB PDB** | `https://tcr3d.ibbr.umd.edu` & `https://files.rcsb.org` | `317` Class I catalog (`249` archived PDBs); `22` paired ON/OFF pairs | Temporal cutoff template ablation & seed noise floor |

Pre-extracted structural coordinate summaries derived from our `AlphaFold 3 v3.0.3` runs are bundled under `data/precomputed_af3/` and `results/` so every statistical test, figure, table, and R Markdown report reproduces cleanly on CPU hardware without requiring a GPU or downloading raw model weights.

## Interactive R Markdown Report Suite (`notebooks/`)

Five self-contained, modular R Markdown walkthroughs (source `.Rmd` and rendered `.html`) reproduce and explain every dataset, formula, figure, and sensitivity analysis:

1. **`notebooks/00_index.Rmd` (`00_index.html`):** Master navigation hub, two-layer biological/mathematical formulation, unified notation (`Proposition S1` / `Corollary S1`), dataset registry, and cross-tier synthesis.
2. **`notebooks/01_data_loading_and_bipartite_graph_qc.Rmd` (`01_data_loading_and_bipartite_graph_qc.html`):** Raw data QC across all cohorts, `CDR3β` collision checks, two real $2\times 2$ tetrads contrasted for scale, and bipartite graph cycle-rank topology.
3. **`notebooks/02_bipartite_identifiability_and_repertoire_projection.Rmd` (`02_bipartite_identifiability_and_repertoire_projection.html`):** `SymPy` and SVD verification of `Proposition S1`, Woods–Altin LSQR projection, IMMREP23 prefix-by-HLA variance decomposition, and `1,635` same-HLA swaps across `279` vertex-disjoint folds.
4. **`notebooks/03_interface_geometry_on_crossed_loop_swaps.Rmd` (`03_interface_geometry_on_crossed_loop_swaps.html`):** Fixed-scaffold `HLA-B*27:05` swaps (`Wang–Garcia`), global `ipTM` saturation (`0.490`) vs. `<4.5 Å CDR3β` packing (`0.998`), `6` motif-pair fold blocks (`+0.358` / `+0.661` bits), and corner-shuffle placebos.
5. **`notebooks/04_thermodynamic_cycles_and_template_memorization.Rmd` (`04_thermodynamic_cycles_and_template_memorization.html`):** `ATLAS A6` SPR cycles, `SKEMPI-TCR` burial controls, `DynaTPH` crystal–MD calibration and $c_{\mathrm{rank}}=1$ uncrossed $K_d$ check, and `22` `TCR3d` `Templates ON/OFF` crystal ablations (`15` single, `7` multi) plus `9` wild-type multi-seed controls.

## Installation

```bash
# Option 1: Conda / Mamba (Python + R/R Markdown stack)
conda env create -f environment.yml
conda activate tcr-3d-causal

# Option 2: Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the Study End-to-End (CPU Mode)

All scripts honor `DATA_DIR`, `PROCESSED_DIR`, `RESULTS_DIR`, `FIGURES_DIR`, and `AF3_RUNS_DIR` environment variables (or CLI flags) and default to relative paths under the repository root.

```bash
# 1. Download public tabular archives and RCSB mmCIF structures + record SHA-256 digests
python3 scripts/00_download_data.py --data-dir ./data --processed-dir ./data/processed

# 2. Curate bipartite graphs, single-study ATLAS cycles, SKEMPI, B27 tetrads, and TCR3d crystal pairs
python3 scripts/01_preprocess.py --data-dir ./data --processed-dir ./data/processed

# 3. Run bipartite decompositions, IMMREP23 tetrads, Wang-Garcia & ATLAS adjudication, DynaTPH & ON/OFF stats
python3 scripts/02_analyze.py --data-dir ./data --processed-dir ./data/processed --results-dir ./results

# 4. Generate publication Figures 1-5, Graphical Abstract (PDF/SVG/PNG), and summary tables
python3 scripts/03_make_figures_tables.py --data-dir ./data --processed-dir ./data/processed --results-dir ./results --figures-dir ./figures

# 5. Run SymPy identifiability proofs, cross-fitter checks, and 3D geometry unit tests
pytest tests/ -v

# 6. Render the five modular R Markdown reports
Rscript -e "for (f in sort(list.files('notebooks', pattern='^0[0-4].*\\\\.Rmd$', full.names=TRUE))) rmarkdown::render(f)"
```

Alternatively, execute `bash run_all.sh` or `make all`.

## Optional AlphaFold 3 (`v3.0.3`) Structure Reproduction

To regenerate raw AlphaFold 3 (`v3.0.3`, 1 seed, 5 diffusion samples per run) structures from scratch with a local container, database mirror, and model weights:

1. Build JSON inference inputs (splitting `Templates ON` vs `Templates OFF` while holding input MSAs fixed):
   ```bash
   python3 scripts/prepare_af3_inputs.py --data-dir ./data --processed-dir ./data/processed --af3-runs-dir ./af3_runs
   ```
2. Run GPU inference using `scripts/run_af3_docker.sh` (set `AF3_DB_DIR`, `AF3_MODEL_DIR`, and `AF3_RUNS_DIR` environment variables):
   ```bash
   CUDA_VISIBLE_DEVICES=0 AF3_DB_DIR=/path/to/af3_dbs AF3_MODEL_DIR=/path/to/af3_models \
     bash scripts/run_af3_docker.sh bench_on_off arm_b_wang_k10 arm_c_a6
   ```
3. Re-extract `.cif` geometry and adjudicate directly from raw predictions by setting `--af3-runs-dir ./af3_runs` on `scripts/02_analyze.py`.

## Repository Layout

```
tcr-af3-crossed/
├── README.md
├── LICENSE
├── environment.yml
├── requirements.txt
├── Makefile
├── run_all.sh
├── data/
│   ├── precomputed_af3/          # Pre-extracted AF3 geometry & ON/OFF comparison CSVs
│   └── processed/                # Curated cohort summaries and cycle tables
├── results/
│   ├── repertoire/               # Phase 1 Woods-Altin & IMMREP23 decompositions
│   ├── adjudication/             # Wang-Garcia, ATLAS, DynaTPH, and TCR3d outputs
│   └── audit_r1/                 # Provenance ledgers, BH q-values, and comparator tables
├── figures/                      # Publication Figures 1-5 and Graphical Abstract
├── src/                          # Core Python modules
├── scripts/                      # Download, preprocessing, analysis, and plotting entrypoints
├── tests/                        # Unit tests for identifiability, cross-fitting, and 3D features
└── notebooks/                    # Modular R Markdown (.Rmd + .html) reports 00 through 04
```
