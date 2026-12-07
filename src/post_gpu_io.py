"""Read published AF3 output folders. All derived tables live under RESULTS_DIR."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .adjudicate import _add_seq_cross_features, BASELINE_COLS, LOCAL_GEOM_COLS
from .extract_3d_features import assign_medoid_samples, extract_single_complex_features


@dataclass(frozen=True)
class Job:
    folder: Path
    seed: int = 1
    hint_cdr3a: str | None = None
    hint_cdr3b: str | None = None

    @property
    def name(self):
        return self.folder.name

    def samples(self):
        """Return samples in rank order only after the job completion marker exists."""
        ranking = self.folder / f"{self.name}_ranking_scores.csv"
        if not ranking.is_file():
            return []
        try:
            frame = pd.read_csv(ranking)
        except pd.errors.EmptyDataError:
            return []
        if (
            len(frame) < 5
            and set(frame) == {"seed", "sample", "ranking_score"}
            and not frame["sample"].duplicated().any()
            and (
                set(frame.seed) <= {self.seed} and set(frame["sample"]) <= set(range(5))
            )
        ):
            return []
        if (
            len(frame) != 5
            or set(frame["sample"]) != set(range(5))
            or set(frame.seed) != {self.seed}
            or not np.isfinite(frame.ranking_score).all()
        ):
            raise ValueError(f"Invalid five-sample ranking: {ranking}")
        samples = []
        for row in frame.sort_values(
            ["ranking_score", "sample"], ascending=[False, True]
        ).itertuples():
            sub = f"seed-{self.seed}_sample-{row.sample}"
            stem = self.folder / sub / (self.name + "_" + sub)
            files = tuple(
                stem.with_name(stem.name + suffix)
                for suffix in (
                    "_model.cif",
                    "_confidences.json",
                    "_summary_confidences.json",
                )
            )
            if not all(p.is_file() and p.stat().st_size for p in files):
                return []
            samples.append((row.sample, *files))
        return samples


def extract_job(job, samples, scaffold=False):
    rows, files = [], {}
    hints = dict(hint_cdr3a=job.hint_cdr3a, hint_cdr3b=job.hint_cdr3b)
    for rank, (sample, cif, _, summary) in enumerate(samples):
        features, pairs = extract_single_complex_features(
            cif, scaffold_interface=scaffold, canonical_af3=True, **hints
        )
        for key, hint in (("cdr3a_seq", job.hint_cdr3a), ("cdr3b_seq", job.hint_cdr3b)):
            if hint is not None and features[key] != hint:
                raise ValueError(f"Staged {key} disagrees with manifest for {job.name}")
        matrix = np.asarray(json.loads(summary.read_bytes())["chain_pair_iptm"])
        features.update(
            job_name=job.name,
            sample=sample,
            seed=job.seed,
            rank=rank,
            top_ranked=rank == 0,
            contact_pairs=json.dumps(sorted(pairs)),
            interface_iptm=matrix[np.ix_([0, 2], [3, 4])].mean(),
        )
        rows.append(features)
        files[job.name, sample] = cif
    frame = _add_seq_cross_features(pd.DataFrame(rows))
    required = BASELINE_COLS + LOCAL_GEOM_COLS + ["mean_pae_tcr_pep", "af3_ptm"]
    if scaffold:
        required.append("tcr_mhc_mean_pae")
    if not np.isfinite(frame[required]).all().all():
        raise ValueError(f"Nonfinite AF3 features for {job.name}")
    return assign_medoid_samples(frame, files, canonical_af3=True, **hints)


def sample_table(output, jobs, scaffold=False):
    """Reuse complete five-row groups only for the same ranked input file identities."""
    cache = {}
    version = hashlib.sha256()
    for name in ("post_gpu_io.py", "extract_3d_features.py", "adjudicate.py"):
        version.update(Path(__file__).with_name(name).read_bytes())
    if output.is_file():
        existing = pd.read_csv(output, float_precision="round_trip")
        if "source_stamp" in existing:
            cache = dict(tuple(existing.groupby("job_name")))
    frames = []
    for job, metadata in jobs:
        samples = job.samples()
        if not samples:
            continue
        signature = [
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for _, *files in samples
            for p in files
        ]
        stamp = hashlib.sha256(
            repr(
                (version.hexdigest(), str(job.folder.resolve()), scaffold,
                 job.hint_cdr3a, job.hint_cdr3b, signature)
            ).encode()
        ).hexdigest()
        frame = cache.get(job.name)
        if (
            frame is None
            or len(frame) != 5
            or set(frame["sample"]) != set(range(5))
            or set(frame.source_stamp) != {stamp}
        ):
            frame = extract_job(job, samples, scaffold)
        if "peptide" in metadata and not frame.pep_seq.eq(metadata["peptide"]).all():
            raise ValueError(
                f"Staged peptide disagrees with observed structure for {job.name}"
            )
        frames.append(
            frame.assign(
                source_stamp=stamp, batch=job.folder.parents[1].name, **metadata
            )
        )
    df = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(
            columns=["job_name", "sample", "rank", "seed", "source_stamp"]
        )
    )
    if df.duplicated(["job_name", "sample"]).any():
        raise ValueError(f"Duplicate AF3 samples for {output.name}")
    df.to_csv(output, index=False)
    return df


def staged_jobs(paths):
    manifest = paths.af3_runs_v2_dir / "inputs_manifest.json"
    if not manifest.is_file():
        return []
    batches = json.loads(manifest.read_bytes())["batches"]
    return [
        (
            batch.split("_")[0],
            Job(paths.af3_runs_v2_dir / batch / "out" / name, row["seed"]),
            row["origin"],
        )
        for batch, jobs in batches.items()
        for name, row in jobs.items()
    ]
