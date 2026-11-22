#!/usr/bin/env python3
"""Curate bipartite graphs, single-study ATLAS/SKEMPI thermodynamic cycles, B27 tetrads, and TCR3d pairs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import get_paths
from src.curate import run_curation


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 preprocessing and denominator curation.")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--processed-dir", default=None)
    args = ap.parse_args()

    paths = get_paths(data_dir=args.data_dir, processed_dir=args.processed_dir)
    summary = run_curation(paths)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
