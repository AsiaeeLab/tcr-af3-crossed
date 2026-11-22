#!/usr/bin/env python3
"""Download and SHA-256-verify all public datasets required for crossed TCR-pHLA analysis."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import get_paths

DIRECT_URLS: dict[str, str] = {
    "atlas/Mutants.tsv": "https://atlas.wenglab.org/web/tables/downloads/Mutants.tsv",
    "atlas/TCRs.tsv": "https://atlas.wenglab.org/web/tables/downloads/TCRs.tsv",
    "atlas/MHCs.tsv": "https://atlas.wenglab.org/web/tables/downloads/MHCs.tsv",
    "skempi2/skempi_v2.csv": "https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv",
    "tcr3d/tcr_complexes_data.tsv": "https://tcr3d.ibbr.umd.edu/static/download/tcr_complexes_data.tsv",
    "tcr3d/tcr_chain_data.tsv": "https://tcr3d.ibbr.umd.edu/static/download/tcr_chain_data.tsv",
    "dynatph/descriptor.csv": "https://raw.githubusercontent.com/leifugroup/DynaTPH/main/descriptor.csv",
    "dynatph/CDR3_pep_contact_freq.csv": "https://raw.githubusercontent.com/leifugroup/DynaTPH/main/CDR3_pep_contact_freq.csv",
    "dynatph/TCR_pHLA_affinity.csv": "https://raw.githubusercontent.com/leifugroup/DynaTPH/main/TCR_pHLA_affinity.csv",
    "af3tcrpmhc/immrep_confidence.csv": "https://raw.githubusercontent.com/Alexasparis/AF3TCRpMHC/main/data_paper/immrep_confidence.csv",
    "af3tcrpmhc/pdb_confidence_and_comparison.csv": "https://raw.githubusercontent.com/Alexasparis/AF3TCRpMHC/main/data_paper/pdb_confidence_and_comparison.csv",
    "af3tcrpmhc/AF3_pdb_model_pairwise_comparisons.csv": "https://raw.githubusercontent.com/Alexasparis/AF3TCRpMHC/main/data_paper/AF3_pdb/AF3_pdb_model_pairwise_comparisons.csv",
    "yang2022/41586_2022_5501_MOESM10_ESM.xlsx": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05501-7/MediaObjects/41586_2022_5501_MOESM10_ESM.xlsx",
}

WOODS_ZENODO_ZIP = "https://zenodo.org/records/22967485/files/tcr-af3-triad-v1.0.zip?download=1"
WANG_ZENODO_API = "https://zenodo.org/api/records/20171908"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "tcr-3d-causal-downloader/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                buf = resp.read(1 << 16)
                if not buf:
                    break
                out.write(buf)
        tmp.replace(dest)
        return True
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        print(f"WARN: failed to fetch {url} -> {exc}")
        return False


def _fetch_woods_archive(data_dir: Path) -> None:
    target_dir = data_dir / "woods2026"
    needed = ["cresta_triad.conf_af3.csv", "supplementaryTable2.xlsx", "supplementaryTable3.xlsx"]
    if all((target_dir / "data" / f).exists() or (target_dir / "tcr-af3-triad-v1.0" / "data" / f).exists() for f in needed):
        return
    zip_path = target_dir / "tcr-af3-triad-v1.0.zip"
    if _download_file(WOODS_ZENODO_ZIP, zip_path, timeout=300):
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if any(member.endswith("/" + f) or member == f for f in needed):
                    zf.extract(member, target_dir)


def _fetch_wang_zenodo(data_dir: Path) -> None:
    w_dir = data_dir / "wang2026"
    needed = [
        "activation_binary.csv",
        "tcr_cdr3b.csv",
        "netmhc_WBSB_9mers_clean.csv",
        "19.2_neg=rnd234c0_pos=rnd4c5.csv",
        "19.2C1_neg=rnd234c0_pos=rnd4c5.csv",
        "19.2C2_neg=rnd234c0_pos=rnd4c5.csv",
        "19.2C3_neg=rnd234c0_pos=rnd4c5.csv",
        "19.2C4_neg=rnd234c0_pos=rnd4c5.csv",
        "19.2C5_neg=rnd234c0_pos=rnd4c5.csv",
    ]
    if all((w_dir / f).exists() or (w_dir / "prp_code/PRP-TCR-Specificity-main/data" / f).exists() or (w_dir / "asdata/ASdata-all" / f).exists() for f in needed):
        return
    try:
        req = urllib.request.Request(WANG_ZENODO_API, headers={"User-Agent": "tcr-3d-causal-downloader/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        for fobj in meta.get("files", []):
            key = fobj.get("key", "")
            dl = fobj.get("links", {}).get("self", "")
            if not dl:
                continue
            dest = w_dir / key
            if _download_file(dl, dest, timeout=300) and key.endswith(".zip"):
                with zipfile.ZipFile(dest, "r") as zf:
                    for member in zf.namelist():
                        base = Path(member).name
                        if base in needed or member.endswith(".csv"):
                            zf.extract(member, w_dir)
    except Exception as exc:
        print(f"WARN: Zenodo 20171908 API fetch incomplete: {exc}")


def _fetch_rcsb_structures(data_dir: Path) -> None:
    rcsb_dir = data_dir / "rcsb_pdb"
    rcsb_dir.mkdir(parents=True, exist_ok=True)
    pdbs: set[str] = {"9PBG", "9PBH", "9WC2", "9WC3"}
    t3_path = data_dir / "tcr3d/tcr_complexes_data.tsv"
    if t3_path.exists():
        t3 = pd.read_csv(t3_path, sep="\t")
        c1 = t3[t3["TCR_complex"] == "CLASSI"]
        pdbs.update(c1["PDB_ID"].astype(str).str.upper().str.strip().tolist())
    dyn_path = data_dir / "dynatph/descriptor.csv"
    if not dyn_path.exists():
        dyn_path = data_dir / "dynatph/repo/descriptor.csv"
    if dyn_path.exists():
        dyn = pd.read_csv(dyn_path)
        pdbs.update(dyn["PDBID"].astype(str).str.upper().str.strip().tolist())

    missing = [p for p in sorted(pdbs) if not (rcsb_dir / f"{p}.cif").exists()]
    if not missing:
        return
    print(f"Downloading {len(missing)} RCSB mmCIF structures...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pdb: _download_file(f"https://files.rcsb.org/download/{pdb}.cif", rcsb_dir / f"{pdb}.cif", timeout=60), missing))


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and verify public datasets for crossed TCR-pHLA analysis.")
    ap.add_argument("--data-dir", default=None, help="Directory storing raw public datasets (default: $DATA_DIR or ./data)")
    ap.add_argument("--processed-dir", default=None, help="Directory for curated tables and SHA256_MANIFEST.tsv")
    ap.add_argument("--verify-only", action="store_true", help="Skip network downloads and verify existing files")
    ap.add_argument("--skip-rcsb", action="store_true", help="Skip downloading raw RCSB mmCIF files")
    args = ap.parse_args()

    paths = get_paths(data_dir=args.data_dir, processed_dir=args.processed_dir)
    paths.ensure_dirs()

    if not args.verify_only:
        for rel, url in DIRECT_URLS.items():
            target = paths.data_dir / rel
            if not target.exists():
                # Respect existing nested paths before writing duplicates
                if rel.endswith("immrep_confidence.csv") and paths.immrep_confidence_csv.exists():
                    continue
                if rel.endswith("AF3_pdb_model_pairwise_comparisons.csv") and paths.af3_pdb_pairwise_csv:
                    continue
                if rel.startswith("dynatph/") and (paths.dynatph_dir / Path(rel).name).exists():
                    continue
                if rel.endswith("skempi_v2.csv") and paths.skempi_csv.exists():
                    continue
                if rel.endswith("MOESM10_ESM.xlsx") and paths.yang2022_xlsx.exists():
                    continue
                _download_file(url, target)
        _fetch_woods_archive(paths.data_dir)
        _fetch_wang_zenodo(paths.data_dir)
        if not args.skip_rcsb:
            _fetch_rcsb_structures(paths.data_dir)

    check_paths = [
        paths.atlas_dir / "Mutants.tsv",
        paths.atlas_dir / "TCRs.tsv",
        paths.atlas_dir / "MHCs.tsv",
        paths.skempi_csv,
        paths.tcr3d_dir / "tcr_complexes_data.tsv",
        paths.tcr3d_dir / "tcr_chain_data.tsv",
        paths.dynatph_dir / "descriptor.csv",
        paths.dynatph_dir / "CDR3_pep_contact_freq.csv",
        paths.dynatph_dir / "TCR_pHLA_affinity.csv",
        paths.woods_data_dir / "cresta_triad.conf_af3.csv",
        paths.woods_data_dir / "supplementaryTable2.xlsx",
        paths.woods_data_dir / "supplementaryTable3.xlsx",
        paths.immrep_confidence_csv,
        paths.af3_pdb_pairwise_csv,
        paths.wang_file("activation_binary.csv"),
        paths.wang_file("tcr_cdr3b.csv"),
        paths.wang_file("netmhc_WBSB_9mers_clean.csv"),
        paths.wang_file("19.2_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C1_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C2_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C3_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C4_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.wang_file("19.2C5_neg=rnd234c0_pos=rnd4c5.csv"),
        paths.yang2022_xlsx,
    ]
    manifest = []
    missing = 0
    for p in check_paths:
        if p is not None and p.exists():
            try:
                rel = str(p.relative_to(paths.data_dir))
            except ValueError:
                rel = p.name
            manifest.append({"file": rel, "status": "ok", "bytes": int(p.stat().st_size), "sha256": _sha256(p)})
        else:
            missing += 1
            manifest.append({"file": str(p.name if p else "unknown"), "status": "missing", "bytes": 0, "sha256": ""})

    df_man = pd.DataFrame(manifest)
    out_man = paths.processed_dir / "SHA256_MANIFEST.tsv"
    df_man.to_csv(out_man, sep="\t", index=False)
    n_cifs = len(list(paths.rcsb_dir.glob("*.cif"))) if paths.rcsb_dir.exists() else 0
    print(f"Verified {len(check_paths) - missing}/{len(check_paths)} primary files (+{n_cifs} RCSB CIFs). Manifest -> {out_man}")


if __name__ == "__main__":
    main()
