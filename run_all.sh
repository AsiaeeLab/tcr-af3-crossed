#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproduction pipeline for crossed TCR-pHLA identifiability and AF3 specificity
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-python3}"
RSCRIPT="${RSCRIPT:-Rscript}"
export DATA_DIR="${DATA_DIR:-${ROOT_DIR}/data}"
export PROCESSED_DIR="${PROCESSED_DIR:-${DATA_DIR}/processed}"
export RESULTS_DIR="${RESULTS_DIR:-${ROOT_DIR}/results}"
export FIGURES_DIR="${FIGURES_DIR:-${ROOT_DIR}/figures}"

echo "[TCR-3D] 1/5 Verifying / downloading public datasets into ${DATA_DIR}"
"${PYTHON}" scripts/00_download_data.py --data-dir "${DATA_DIR}" --processed-dir "${PROCESSED_DIR}"

echo "[TCR-3D] 2/5 Curating bipartite graphs, thermodynamic cycles, and B27 tetrads"
"${PYTHON}" scripts/01_preprocess.py --data-dir "${DATA_DIR}" --processed-dir "${PROCESSED_DIR}"

echo "[TCR-3D] 3/5 Running repertoire decomposition and crossed 2x2 adjudication"
"${PYTHON}" scripts/02_analyze.py --data-dir "${DATA_DIR}" --processed-dir "${PROCESSED_DIR}" --results-dir "${RESULTS_DIR}"

echo "[TCR-3D] 4/5 Rendering Figures 1-5, Graphical Abstract, and summary tables"
"${PYTHON}" scripts/03_make_figures_tables.py --data-dir "${DATA_DIR}" --processed-dir "${PROCESSED_DIR}" --results-dir "${RESULTS_DIR}" --figures-dir "${FIGURES_DIR}"

echo "[TCR-3D] 5/5 Running unit and numerical-invariant tests"
pytest tests/ -v

if [[ "${RENDER_EDA:-0}" == "1" ]]; then
  echo "[TCR-3D] Knitting exploratory walkthrough report"
  "${RSCRIPT}" -e "rmarkdown::render('notebooks/eda_walkthrough.Rmd', output_file='eda_walkthrough.html', envir=new.env())"
fi

echo "[TCR-3D] Complete. Outputs in ${RESULTS_DIR} and ${FIGURES_DIR}."
