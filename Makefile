PYTHON ?= python3
RSCRIPT ?= Rscript
DATA_DIR ?= ./data
PROCESSED_DIR ?= ./data/processed
RESULTS_DIR ?= ./results
FIGURES_DIR ?= ./figures

override export OMP_NUM_THREADS := 1
override export MKL_NUM_THREADS := 1
override export OPENBLAS_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

.PHONY: all download preprocess analyze figures test report clean

all: download preprocess analyze figures test

download:
	"$(PYTHON)" scripts/00_download_data.py --data-dir "$(DATA_DIR)" --processed-dir "$(PROCESSED_DIR)"

preprocess:
	"$(PYTHON)" scripts/01_preprocess.py --data-dir "$(DATA_DIR)" --processed-dir "$(PROCESSED_DIR)"

analyze:
	"$(PYTHON)" scripts/02_analyze.py --data-dir "$(DATA_DIR)" --processed-dir "$(PROCESSED_DIR)" --results-dir "$(RESULTS_DIR)"

figures:
	"$(PYTHON)" scripts/03_make_figures_tables.py --data-dir "$(DATA_DIR)" --processed-dir "$(PROCESSED_DIR)" --results-dir "$(RESULTS_DIR)" --figures-dir "$(FIGURES_DIR)"

test:
	DATA_DIR="$(DATA_DIR)" PROCESSED_DIR="$(PROCESSED_DIR)" RESULTS_DIR="$(RESULTS_DIR)" pytest tests/ -v

report:
	DATA_DIR="$(DATA_DIR)" PROCESSED_DIR="$(PROCESSED_DIR)" RESULTS_DIR="$(RESULTS_DIR)" FIGURES_DIR="$(FIGURES_DIR)" "$(RSCRIPT)" -e "source('notebooks/render_suite.R')"

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__
