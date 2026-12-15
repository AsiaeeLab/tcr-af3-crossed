# Crossed comparisons reveal the strengths and limits of AlphaFold 3 for T-cell receptor specificity

Amir Asiaee, Kuniko Hunter, Simon A. Mallal, Elizabeth J. Phillips, and David A. Ostrov

This repository accompanies our manuscript on crossed structural specificity benchmarks for T-cell receptor–peptide–HLA complexes. The analysis asks how much of a structural score depends on which T-cell receptor encounters which peptide–HLA complex. On a crossed square the diagonal sum minus the off-diagonal sum cancels additive partner effects. The reports follow that comparison from repertoire discrimination through cellular activation to soluble coupling energies and paired crystal displacements.

## Cohorts and readouts

| Resource | Evaluation units | Readout |
|---|---|---|
| Woods–Altin (Zenodo 22967485) | 1,433 CRESTA edges, 1,620 corrected MHC-matched edges, 164,727 Class I and 35,233 Class II IEDB edges | Partner effects, discordant tetrads and cognate cycles |
| IMMREP23 (AF3TCRpMHC) | 3,484 edges and 1,635 same-HLA tetrads | Allele intervals and 32 corner-preserving refits |
| Wang–Garcia (Zenodo 20171908) | 448 B27 yeast tetrads and 40 functional CD69 tetrads | Fixed-direction contrasts, motif and two-way holdouts |
| Yang B27 (Supplementary Table 3, PMID 36477533) | 74 binary and 1,026 quantitative CD69 contrasts | Thresholded activation and percentage-point differences |
| VDJdb HLA-A*02:01 | 120 template-cleared corners, 60 paired receptors and 900 four-corner tetrads | Top-ranked −PAE AUROC of 0.802 across tetrads and 0.634 across single pairs |
| ATLAS and SKEMPI 2.0 | 27 + 19 assay-matched cycles, 531 SKEMPI single-mutant observations | Exact shared-WT permutation tests, system-holdout errors and burial controls |
| DynaTPH and Woods affinities | 197 matched crystal–MD complexes, 71 Woods cognate affinities | Contact persistence and uncrossed affinity strata |
| TCR3d and predictor archives | 24 three-seed sham pairs, 269 IMGT PDBs, 242 common six-predictor PDBs | Matched displacements, regional RMSD and release-cutoff comparisons |

## Figures and walkthroughs

The manuscript opens with the [crossed-comparison workflow (Figure 1)](figures/fig_crossed_workflow.pdf). Figures 2–6 cover [partner baselines](figures/fig1_identifiability_concept.pdf), [repertoire tetrads](figures/fig2_repertoire_cycles.pdf), [fixed-HLA assays](figures/fig3_wang_b27_gain.pdf), [soluble energetic coupling](figures/fig4_biophysical_cycles.pdf), and [crystal displacements and loop errors](figures/fig5_template_ablation.pdf). The [graphical abstract](figures/graphical_abstract.pdf) summarizes the study.

The rendered HTML reports open offline. The [executive index](notebooks/00_index.html) and [unified walkthrough](notebooks/eda_walkthrough.html) use the earlier numbering for the five results figures. Figures 1–5 in those reports correspond to Figures 2–6 in the manuscript.

1. [Data loading and graph QC](notebooks/01_data_loading_and_bipartite_graph_qc.html) parses the deposited v2 tables, reconciles the corrected Class II workbook with the legacy release and records cohort denominators.
2. [Bipartite identifiability and repertoire projection](notebooks/02_bipartite_identifiability_and_repertoire_projection.html) checks all 17 S2 rows, score scales, same-HLA tetrads and allele-level uncertainty.
3. [Interface geometry on crossed loop swaps](notebooks/03_interface_geometry_on_crossed_loop_swaps.html) compares Wang, Yang and yeast, follows the 19.2C5 polarity change and checks diffusion-sample pooling.
4. [Thermodynamic cycles and template sensitivity](notebooks/04_thermodynamic_cycles_and_template_memorization.html) checks all 46 cycles, the 24 matched shams, and regional and six-predictor accuracy.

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

## Reproducing the deposited figures and reports

Run these commands from the deposit root. The supplied numerical results and pre-extracted features are sufficient for the figures and walkthroughs on CPU.

```bash
make figures
make report
```

The figure entrypoint runs the v2 renderer, writes PDF, SVG and 300-dpi PNG for all six main figures and the graphical abstract, and refreshes `RESULTS_DIR/MASTER_RESULTS_SUMMARY.md`. If a sibling `paper/main.tex` exists it checks the manuscript estimates. If `paper/figures/` exists it also publishes the figure set there.

The report target renders stages 01, 02, 03 and 04 in dependency order, followed by the index and unified walkthrough. The stages exchange four compact `step01_*` through `step04_*` files in `RESULTS_DIR/derived/`. Set `DATA_DIR`, `PROCESSED_DIR`, `RESULTS_DIR` and `FIGURES_DIR` to select different roots. A custom results tree needs the v2 tables plus the historical repertoire, adjudication and audit inputs. Keep `PROCESSED_DIR` pointed at the supplied `data/processed` when `DATA_DIR` contains only raw downloads.

For the upstream public-data and historical curation pipeline, `RENDER_EDA=1 bash run_all.sh` runs download, preprocessing, analysis, v2 figures, the same six-report render and the test suite. The full test suite includes checks against the manuscript and its publication assets in a sibling `paper/` directory. To run every raw-data integration test, set `DATA_DIR` to the source dataset archive, `PROCESSED_DIR` to `./data/processed`, and `AF3_RUNS_DIR` and `AF3_RUNS_V2_DIR` to the historical and v2 AF3 job archives. To keep large raw downloads outside the deposit, set `DATA_DIR` to your archive directory. The v2 publication inputs ship in `results/v2/`. The final section describes regeneration of the post-GPU cycle estimates when the source structures and ledgers are configured.

All entrypoints above use one OpenMP, MKL and OpenBLAS thread. For a direct script invocation use the same settings.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 scripts/03_make_figures_tables.py --results-dir ./results --figures-dir ./figures
pytest tests/ -q
```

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
│   ├── v2/                       # Paper 18 v2 numerical tables and audits
│   ├── derived/                  # Compact handoffs generated by make report
│   ├── repertoire/               # Phase 1 Woods-Altin & IMMREP23 decompositions
│   ├── adjudication/             # Wang-Garcia, ATLAS, DynaTPH, and TCR3d outputs
│   └── audit_r1/                 # Provenance ledgers, BH q-values, and comparator tables
├── figures/                      # Publication Figures 1–6 and graphical abstract
├── src/                          # Core Python modules
├── scripts/                      # Download, preprocessing, analysis, and plotting entrypoints
├── tests/                        # Unit tests for identifiability, cross-fitting, and 3D features
└── notebooks/                    # Six R Markdown sources and self-contained HTML reports
```

### Nested-fold diagnostics and manuscript verification

Each row of `results/v2/*_fold_diagnostics.csv` identifies one train/test split by
`scheme`, `fold`, and `validation_block` (and `cohort` for the combined Yang
panels). `n_train_tetrads` and `n_test_tetrads` count zero-based rows in the
corresponding cohort. The two `*_sha12` columns give the first 12 hex digits
of SHA-256 over the sorted row IDs encoded as a UTF-8 JSON array without
spaces. The companion `*_fold_fits.csv.gz` uses the same keys and retains
each model's regularization, separation diagnostics, and recorded coefficients.

For Tier 3, `python3 -m src.run_v2_post_gpu --tier 3` writes per-cycle
predictions and pooled RMSE by scheme, model, and selection. Both holdouts omit features with
training standard deviation at or below `1e-8` in the inner and outer fits.
For top-ranked structures, sequence plus local contacts gives RMSE of
1.055 kcal/mol under family holdout and 0.997 kcal/mol under system holdout.

Run `python3 -m src.verify_v2_manuscript` with `paper/` next to the deposit,
or pass `--paper-dir` to select a manuscript checkout. The verifier reads the
v2 results and the deposited historical SKEMPI, DynaTPH, and HLA sign-test
summaries. It reports the manuscript passage and computed value on disagreement.
