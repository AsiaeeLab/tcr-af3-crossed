"""Configurable path resolution for crossed TCR-pHLA datasets, results, and AF3 caches."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class TCR3dPaths:
    repo_root: Path
    data_dir: Path
    processed_dir: Path
    results_dir: Path
    figures_dir: Path
    af3_runs_dir: Optional[Path] = None
    af3_runs_v2_dir: Optional[Path] = None

    def find_first(self, candidates: Iterable[str | Path]) -> Optional[Path]:
        for rel in candidates:
            p = Path(rel)
            if p.is_absolute():
                if p.exists():
                    return p
            else:
                for base in (self.data_dir, self.processed_dir, self.repo_root / "data"):
                    cand = base / p
                    if cand.exists():
                        return cand
        return None

    @property
    def precomputed_af3_dir(self) -> Path:
        for base in (self.data_dir / "precomputed_af3", self.repo_root / "data" / "precomputed_af3"):
            if base.exists():
                return base
        return self.repo_root / "data" / "precomputed_af3"

    @property
    def rcsb_dir(self) -> Path:
        for base in (self.data_dir / "rcsb_pdb", self.processed_dir / "rcsb_pdb"):
            if base.exists():
                return base
        return self.data_dir / "rcsb_pdb"

    @property
    def tcr3d_dir(self) -> Path:
        return self.data_dir / "tcr3d"

    @property
    def atlas_dir(self) -> Path:
        return self.data_dir / "atlas"

    @property
    def skempi_csv(self) -> Path:
        found = self.find_first(["skempi2/skempi_v2.csv", "skempi_v2.csv"])
        return found if found is not None else self.data_dir / "skempi2" / "skempi_v2.csv"

    @property
    def dynatph_dir(self) -> Path:
        for sub in ("dynatph/repo", "dynatph"):
            if (self.data_dir / sub / "descriptor.csv").exists():
                return self.data_dir / sub
        return self.data_dir / "dynatph"

    @property
    def woods_data_dir(self) -> Path:
        for sub in (
            "woods2026/tcr-af3-triad-v1.0/data",
            "woods2026/data",
            "woods2026",
        ):
            cand = self.data_dir / sub
            if (cand / "cresta_triad.conf_af3.csv").exists():
                return cand
        return self.data_dir / "woods2026" / "data"

    @property
    def immrep_confidence_csv(self) -> Path:
        found = self.find_first([
            "af3tcrpmhc/immrep_confidence.csv",
            "af3tcrpmhc/data_paper/immrep_confidence.csv",
            "tcrvdb/af3tcrpmhc_code/data_paper/immrep_confidence.csv",
        ])
        return found if found is not None else self.data_dir / "af3tcrpmhc" / "immrep_confidence.csv"

    @property
    def af3_pdb_pairwise_csv(self) -> Optional[Path]:
        return self.find_first([
            "af3tcrpmhc/AF3_pdb_model_pairwise_comparisons.csv",
            "af3tcrpmhc/data_paper/AF3_pdb/AF3_pdb_model_pairwise_comparisons.csv",
            "tcrvdb/af3tcrpmhc_code/data_paper/AF3_pdb/AF3_pdb_model_pairwise_comparisons.csv",
        ])

    def wang_file(self, filename: str) -> Path:
        found = self.find_first([
            f"wang2026/{filename}",
            f"wang2026/prp_code/PRP-TCR-Specificity-main/data/{filename}",
            f"wang2026/asdata/ASdata-all/{filename}",
            f"wang2026/ASdata-all/{filename}",
        ])
        return found if found is not None else self.data_dir / "wang2026" / filename

    @property
    def yang2022_xlsx(self) -> Path:
        found = self.find_first([
            "yang2022/41586_2022_5501_MOESM10_ESM.xlsx",
            "41586_2022_5501_MOESM10_ESM.xlsx",
        ])
        return found if found is not None else self.data_dir / "yang2022" / "41586_2022_5501_MOESM10_ESM.xlsx"

    @property
    def precomp_af3_pdb_dir(self) -> Optional[Path]:
        for sub in (
            "tcrvdb/pdb_models_classI/20250813_models_pdb_tcrpmhc_classI",
            "af3tcrpmhc/pdb_models_classI",
        ):
            cand = self.data_dir / sub
            if cand.exists():
                return cand
        return None

    @property
    def v2_dir(self) -> Path:
        dest = self.results_dir / "v2"
        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def curated_file(self, name: str) -> Path:
        """Prefer an explicitly configured processed deposit, then the bundled table."""
        path = self.stage0_dir / name
        return path if path.is_file() else self.repo_root / "data" / "processed" / "curated" / name

    @property
    def woods_figures_dir(self) -> Path:
        return self.woods_data_dir.parent / "figures"

    @property
    def benchmark_dir(self) -> Path:
        return self.immrep_confidence_csv.parent / "benchmark"

    def benchmark_reference_pdb(self, pdb: str) -> Path:
        base = self.data_dir / "tcrvdb" / "pdb_classI"
        candidate = base / "20250813_pdb_tcrpmhc_classI" / f"{pdb}.pdb"
        if candidate.is_file():
            return candidate
        matches = list(base.glob(f"*/{pdb}.pdb"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one benchmark reference complex for {pdb}")
        return matches[0]

    @property
    def stage0_dir(self) -> Path:
        return self.processed_dir / "curated"

    @property
    def stage1_dir(self) -> Path:
        return self.results_dir / "repertoire"

    @property
    def stage3_dir(self) -> Path:
        return self.results_dir / "adjudication"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.processed_dir,
            self.stage0_dir,
            self.results_dir,
            self.stage1_dir,
            self.stage3_dir,
            self.figures_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def get_paths(
    data_dir: Optional[str | Path] = None,
    processed_dir: Optional[str | Path] = None,
    results_dir: Optional[str | Path] = None,
    figures_dir: Optional[str | Path] = None,
    af3_runs_dir: Optional[str | Path] = None,
    af3_runs_v2_dir: Optional[str | Path] = None,
) -> TCR3dPaths:
    repo_root = Path(__file__).resolve().parents[1]
    d_dir = Path(data_dir or os.environ.get("DATA_DIR", repo_root / "data")).expanduser().resolve()
    p_dir = Path(processed_dir or os.environ.get("PROCESSED_DIR", d_dir / "processed")).expanduser().resolve()
    r_dir = Path(results_dir or os.environ.get("RESULTS_DIR", repo_root / "results")).expanduser().resolve()
    f_dir = Path(figures_dir or os.environ.get("FIGURES_DIR", repo_root / "figures")).expanduser().resolve()
    af3_env = af3_runs_dir or os.environ.get("AF3_RUNS_DIR")
    af3_dir = Path(af3_env).expanduser().resolve() if af3_env else None
    v2 = af3_runs_v2_dir or os.environ.get("AF3_RUNS_V2_DIR")
    return TCR3dPaths(
        repo_root=repo_root,
        data_dir=d_dir,
        processed_dir=p_dir,
        results_dir=r_dir,
        figures_dir=f_dir,
        af3_runs_dir=af3_dir,
        af3_runs_v2_dir=Path(v2).expanduser().resolve() if v2 else None,
    )
