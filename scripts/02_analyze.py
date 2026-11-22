#!/usr/bin/env python3
"""Run bipartite repertoire decompositions and crossed 2x2 adjudication across all study arms."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.adjudicate import run_adjudication
from src.config import get_paths
from src.repertoire import run_repertoire_decomposition


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage 2 repertoire decomposition and Stage 3 crossed adjudication.")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--processed-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--af3-runs-dir", default=None, help="Optional AF3 prediction directory; uses precomputed summaries if omitted")
    args = ap.parse_args()

    paths = get_paths(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        results_dir=args.results_dir,
        af3_runs_dir=args.af3_runs_dir,
    )
    rep = run_repertoire_decomposition(paths)
    adj = run_adjudication(paths)
    print(json.dumps({"repertoire": rep["immrep23"]["same_hla_tetrad_oof_af3_confidence_vs_chance"], "wang_gate": adj["pillar2_arm_b1_wang_yeast"].get("decision_gate")}, indent=2))


if __name__ == "__main__":
    main()
