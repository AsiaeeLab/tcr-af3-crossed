"""Evaluate completed five-sample AF3 jobs for the fixed Paper 18 benchmarks."""

import argparse
import fcntl
import os
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

from .config import get_paths

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"


class RunPaths:
    """Keep the configured source paths while staging tables for one evaluation."""

    def __init__(self, paths, dest):
        self.paths, self.v2_dir = paths, dest

    def __getattr__(self, name):
        return getattr(self.paths, name)


def run(paths, tier="all", available_only=False):
    import pandas as pd
    from .crystal_sham_v2 import run_crystal
    from .post_gpu_cycles import run_cycles
    from .post_gpu_io import staged_jobs
    from .post_gpu_panels import run_panels

    if paths.af3_runs_dir is None or paths.af3_runs_v2_dir is None:
        raise ValueError(
            "Set AF3_RUNS_DIR and AF3_RUNS_V2_DIR to the historical and v2 input roots"
        )
    protected = (
        paths.af3_runs_dir,
        paths.af3_runs_v2_dir,
        paths.af3_runs_v2_dir.parent / "msa_cache",
    )
    dest = (paths.results_dir / "v2").resolve()
    if any(dest.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("RESULTS_DIR overlaps the AF3 or MSA inputs")
    if not all(p.is_dir() for p in protected[:2]):
        raise FileNotFoundError("Both configured AF3 input roots must exist")
    dest.mkdir(parents=True, exist_ok=True)
    fd = os.open(dest, os.O_RDONLY)
    try:
        # Only serialize publishers to the results directory. Never lock an input.
        fcntl.flock(fd, fcntl.LOCK_EX)
        if any(p.is_symlink() for p in dest.glob("*.csv")):
            raise ValueError("Output tables must be regular files")
        staged = staged_jobs(paths)
        stage = Path(mkdtemp(prefix=".post_gpu_", dir=dest))
        rows = []
        for label, fn in [
            ("tier2", run_panels),
            ("tier3", run_cycles),
            ("tier4", run_crystal),
        ]:
            if tier in ("all", label):
                print(f"Evaluating {label}", flush=True)
                for cache in dest.glob(f"{label}_*corners_5samples.csv"):
                    copyfile(cache, stage / cache.name)
                for unit, (observed, expected) in fn(
                    RunPaths(paths, stage), staged
                ).items():
                    rows.append(
                        dict(
                            tier=label,
                            unit=unit,
                            observed=observed,
                            expected=expected,
                            status="complete" if observed == expected else "partial",
                        )
                    )
        report = pd.DataFrame(rows)
        coverage = stage / f"post_gpu_{tier}_coverage.csv"
        report.to_csv(coverage, index=False)
        if not available_only and report.status.ne("complete").any():
            raise RuntimeError(
                f"Incomplete AF3 benchmark coverage in {coverage}. "
                "Use --available-only to publish a partial batch."
            )
        # Publish only after all requested analyses succeed; coverage is written last.
        for file in sorted(stage.iterdir(), key=lambda file: file == coverage):
            os.replace(file, dest / file.name)
        stage.rmdir()
    finally:
        os.close(fd)
    print(report.to_string(index=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        type=lambda s: "tier" + s if s in ("2", "3", "4") else s,
        choices=["all", "tier2", "tier3", "tier4"],
        default="all",
    )
    parser.add_argument(
        "--available-only",
        action="store_true",
        help="Evaluate available cases and report incomplete denominators",
    )
    args = parser.parse_args()
    run(get_paths(), args.tier, args.available_only)


if __name__ == "__main__":
    main()
