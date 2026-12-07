"""Extract five-sample raw TCR--peptide PAE and ipSAE for the IMMREP23 tetrad corners.

Pass the authors' 20231212_immrep23.tar.gz archive (or "-" on standard input).
The compact per-corner result is sufficient to rerun the allele audit offline.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

import numpy as np
import pandas as pd

from .config import get_paths
from .extract_3d_features import mean_interface_pae


CACHE = "immrep23_tetrad_raw_pae.csv"
ARCHIVE_SHA256 = "8288e9226ffc2fbad3d7509b6a40db7408f10e2254a619e512d41b181dfe2701"


def corner_key(receptor, pmhc):
    return hashlib.sha256((receptor + "\n" + pmhc).encode()).hexdigest()


def sample_scores(conf):
    """Follow the source toolkit's protein ipSAE with PAE < 10 angstroms.

    The published composite averages the four chain-pair maxima printed to six
    decimals. Distances enter the toolkit's contact counts, not the ipSAE score.
    """
    pae = np.asarray(conf["pae"])
    chains = np.asarray(conf["token_chain_ids"])
    raw_pae = mean_interface_pae(pae, chains, ["D", "E"], ["C"])

    def directional(values):
        valid = values < 10
        n = valid.sum(axis=1)
        d0 = np.maximum(1.0, 1.24 * np.cbrt(np.maximum(n, 26) - 15) - 1.8)
        terms = 1 / (1 + (values / d0[:, None]) ** 2)
        return np.max((terms * valid).sum(axis=1) / np.maximum(1, n))

    interfaces = []
    for left in ("A", "C"):
        for right in ("D", "E"):
            a, b = chains == left, chains == right
            if not a.any() or not b.any():
                raise ValueError(f"Missing ipSAE chain pair {left}, {right}")
            score = max(directional(pae[np.ix_(a, b)]), directional(pae[np.ix_(b, a)]))
            interfaces.append(float(f"{score:.6f}"))
    return raw_pae, float(np.mean(interfaces))


def sample_key(path, job):
    folder = path.parent.name
    sample = re.fullmatch(r"seed-(\d+)_sample-(\d+)", folder)
    if sample and path.name in {
        "confidences.json",
        f"tcr_{job}_{folder}_confidences.json",
    }:
        return job, int(sample[1]), int(sample[2])
    return None


def extract(stream, paths):
    try:
        from isal.igzip import IGzipFile as Reader
    except ImportError:
        Reader = gzip.GzipFile
    try:
        from orjson import loads
    except ImportError:
        loads = json.loads
    t = pd.read_csv(paths.stage1_dir / "immrep23_same_hla_tetrads.csv")
    keys = {
        corner_key(r, p)
        for v in t.itertuples()
        for r in (v.r1, v.r2)
        for p in (v.p1, v.p2)
    }
    refs = pd.read_csv(paths.immrep_confidence_csv)
    refs["corner_sha256"] = [
        corner_key(a + "|" + b, h + ":" + p)
        for a, b, h, p in zip(refs.TCRA, refs.TCRB, refs.MHC_allele, refs.Epitope)
    ]
    refs = refs[refs.corner_sha256.isin(keys)]
    by_job = refs.drop_duplicates("tcr_id").set_index("tcr_id", verify_integrity=True)
    if set(by_job.corner_sha256) != keys or len(by_job) != len(keys):
        raise ValueError("Confidence table and assay corner identities disagree")
    planned = {(r.tcr_id, r.seed, r.model_number) for r in refs.itertuples()}
    checked = set()
    samples = {}
    with (
        Reader(fileobj=stream) as decompress,
        tarfile.open(fileobj=decompress, mode="r|", bufsize=512 * 1024) as archive,
    ):
        for entry in archive:
            path = Path(entry.name)
            match = (
                re.fullmatch(r"tcr_(\d+)", path.parts[1])
                if len(path.parts) > 2
                else None
            )
            if match is None or not entry.isfile():
                continue
            job = int(match[1])
            if job not in by_job.index:
                continue
            if path.name == f"tcr_{job}_data.json":
                ref = by_job.loc[job]
                sequences = {
                    s["protein"]["id"]: s["protein"]["sequence"]
                    for s in loads(archive.extractfile(entry).read())["sequences"]
                    if "protein" in s
                }
                if [sequences.get(k) for k in ["A", "C", "D", "E"]] != [
                    ref.MHC_seq,
                    ref.Epitope,
                    ref.TCRA,
                    ref.TCRB,
                ]:
                    raise ValueError(f"Archive chain identities disagree for {job}")
                checked.add(job)
            key = sample_key(path, job)
            if key is None:
                continue
            if key not in planned or key in samples:
                raise ValueError(f"Unexpected or duplicated sample {key}")
            conf = loads(archive.extractfile(entry).read())
            samples[key] = sample_scores(conf)
    if samples.keys() != planned or checked != set(by_job.index):
        raise ValueError(
            f"Incomplete archive coverage: {len(samples)} samples, {len(checked)} verified jobs; missing {sorted(planned - samples.keys())}"
        )
    return score_frame(samples, planned, by_job)


def score_frame(samples, planned, by_job):
    rows = []
    for job, seed in sorted({(j, s) for j, s, _ in planned}):
        vals, ipsae = zip(*(samples[job, seed, k] for k in range(5)))
        rows.append(
            dict(
                corner_sha256=by_job.loc[job, "corner_sha256"],
                tcr_id=job,
                seed=seed,
                **{f"sample_{i}_PAE": v for i, v in enumerate(vals)},
                negative_mean_pae=-np.mean(vals),
                **{f"sample_{i}_ipSAE": v for i, v in enumerate(ipsae)},
                reconstructed_ipsae_mean=np.mean(ipsae),
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    args = parser.parse_args()
    paths = get_paths()
    with (
        sys.stdin.buffer if args.archive == "-" else open(args.archive, "rb")
    ) as stream:
        frame = extract(stream, paths)
    frame.to_csv(paths.repo_root / "data" / "precomputed_af3" / CACHE, index=False)
