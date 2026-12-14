"""Download, SHA-256 verify, and load the UCI Online Shoppers Purchasing Intention dataset."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_SHOPPERS_URL = "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip"
EXPECTED_ZIP_SHA256 = "2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14"
EXPECTED_CSV_SHA256 = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def csv_path_in(data_dir: Path | None = None) -> Path:
    base = Path(data_dir) if data_dir is not None else Path.cwd() / "data"
    return base / "online_shoppers_intention.csv"


def download_shoppers(data_dir: Path | None = None, force: bool = False) -> Path:
    """Download UCI Online Shoppers archive, verify SHA-256, and extract the CSV."""
    base = Path(data_dir) if data_dir is not None else Path.cwd() / "data"
    base.mkdir(parents=True, exist_ok=True)
    target = csv_path_in(base)

    if target.exists() and not force:
        digest = sha256_file(target)
        if digest == EXPECTED_CSV_SHA256:
            return target
        raise ValueError(f"Checksum mismatch on {target}: got {digest}")

    nested = base / "raw" / "online_shoppers_intention.csv"
    if nested.exists() and not force and sha256_file(nested) == EXPECTED_CSV_SHA256:
        target.write_bytes(nested.read_bytes())
        return target

    zip_path = base / "online_shoppers.zip"
    if not zip_path.exists() or force:
        urllib.request.urlretrieve(UCI_SHOPPERS_URL, zip_path)

    zip_sha = sha256_file(zip_path)
    if zip_sha != EXPECTED_ZIP_SHA256:
        raise ValueError(f"Zip checksum mismatch: got {zip_sha}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_bytes = zf.read("online_shoppers_intention.csv")
    target.write_bytes(csv_bytes)

    csv_sha = sha256_file(target)
    if csv_sha != EXPECTED_CSV_SHA256:
        raise ValueError(f"Extracted CSV checksum mismatch: got {csv_sha}")
    return target


def load_shoppers(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the 12,330 real e-commerce sessions with integer `target` column."""
    path = Path(csv_path) if csv_path is not None else csv_path_in()
    if not path.exists():
        alt = path.parent / "raw" / "online_shoppers_intention.csv"
        if alt.exists():
            path = alt
        else:
            raise FileNotFoundError(f"Dataset not found at {path}. Run `shopcal download` first.")
    df = pd.read_csv(path)
    df["target"] = df["Revenue"].astype(int)
    return df
