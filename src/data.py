"""Build, load and clean the matured LendingClub cohort.

Two ways to obtain the raw data (both are LendingClub's public loan files):

1. ``python -m src.data --download`` clones the ``kuhnrl30/LendingClubData`` repository (an R package
   that ships the yearly files as .rda), reads 2007-2013 with ``pyreadr`` and writes the matured cohort
   to ``data/raw/lending_club_matured_2007_2013.csv``.
2. ``python -m src.data --from-kaggle path/to/accepted_2007_to_2018Q4.csv`` builds the same cohort from
   the Kaggle copy (wordsforthewise/lending-club). Row counts can differ slightly between snapshots.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from mltoolkit.utils import ensure_dir, get_logger

log = get_logger(config.PROJECT_NAME)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cohort(frames) -> pd.DataFrame:
    """Keep matured, policy-compliant loans with a final outcome, and only listing-time columns."""
    parts = []
    snapshot = pd.Timestamp(config.SNAPSHOT_DATE)
    for df in frames:
        missing = [c for c in config.SOURCE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"source file lacks columns: {missing}")
        df = df[config.SOURCE_COLUMNS].copy()
        df["issue_d"] = pd.to_datetime(df["issue_d"], errors="coerce", format="mixed")
        df["term"] = pd.to_numeric(df["term"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        # maturity month = issue month + term; compare as month indices (year * 12 + month)
        maturity = df["issue_d"].dt.year * 12 + df["issue_d"].dt.month + df["term"]
        keep = (df["issue_d"].dt.year.isin(list(config.ISSUE_YEARS))
                & df["loan_status"].isin(config.POSITIVE_STATUS + config.NEGATIVE_STATUS)
                & (maturity <= snapshot.year * 12 + snapshot.month))
        parts.append(df.loc[keep])
    out = pd.concat(parts, ignore_index=True)
    for c in ("int_rate", "revol_util"):    # Kaggle stores "13.5%"/13.5; the R package stores 0.135
        out[c] = pd.to_numeric(out[c].astype(str).str.rstrip("%"), errors="coerce")
        if out[c].median() > 1:
            out[c] = out[c] / 100
    for c in ("issue_d", "earliest_cr_line"):
        out[c] = pd.to_datetime(out[c], errors="coerce", format="mixed").dt.strftime("%Y-%m-%d")
    return out


def download(force: bool = False) -> Path:
    """Clone the mirror and build the cohort CSV (about 200 MB clone, 40 MB output)."""
    if config.RAW_DATA.is_file() and not force:
        log.info("raw data already present: %s", config.RAW_DATA)
        return config.RAW_DATA
    try:
        import pyreadr
    except ImportError as exc:   # pragma: no cover
        raise RuntimeError("pyreadr is required to read the .rda files: pip install pyreadr") from exc
    ensure_dir(config.RAW_DIR)
    tmp = Path(tempfile.mkdtemp(prefix="lcd_"))
    try:
        log.info("cloning %s", config.SOURCE_REPO)
        subprocess.run(["git", "clone", "--depth", "1", config.SOURCE_REPO, str(tmp / "repo")], check=True)
        frames = []
        for year in config.ISSUE_YEARS:
            path = tmp / "repo" / "data" / f"LendingClubData_{year}.rda"
            if not path.is_file():
                raise FileNotFoundError(f"{path.name} not found in the cloned repository")
            frames.append(build_cohort([next(iter(pyreadr.read_r(str(path)).values()))]))
            log.info("  %d: %d matured loans", year, len(frames[-1]))
        build_cohort_frames_to_csv(frames)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return config.RAW_DATA


def build_cohort_frames_to_csv(frames) -> None:
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(config.RAW_DATA, index=False)
    digest = sha256(config.RAW_DATA)
    log.info("wrote %s (%d rows, sha256 %s)", config.RAW_DATA, len(df), digest[:12])
    if digest != config.RAW_SHA256:
        log.warning("checksum differs from the reference build; results may not match the README exactly")


def from_kaggle(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    ensure_dir(config.RAW_DIR)
    frames = [build_cohort([chunk]) for chunk in pd.read_csv(path, usecols=config.SOURCE_COLUMNS,
                                                              chunksize=200_000, low_memory=False)]
    build_cohort_frames_to_csv(frames)
    return config.RAW_DATA


def load_raw(path: str | Path = config.RAW_DATA) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data --download` first "
                                f"(or --from-kaggle <accepted_2007_to_2018Q4.csv>).")
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:  # pragma: no cover - corrupt file
        raise ValueError(f"could not parse {path}: {exc}") from exc
    missing = [c for c in config.RAW_FEATURES + ["loan_status"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {missing}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-based fixes that need no fitted statistics (so they are safe before the split)."""
    df = df.copy()
    status = df["loan_status"]
    unknown = ~status.isin(config.POSITIVE_STATUS + config.NEGATIVE_STATUS)
    if unknown.any():
        raise ValueError(f"unexpected loan_status values: {sorted(status[unknown].unique())[:5]}")
    df[config.TARGET] = status.isin(config.POSITIVE_STATUS).astype(int)
    # The 2007-2008 files store 0 instead of blank for "no delinquency / no public record" (63% and
    # 92% zeros in 2007 versus 0.0% from 2009). Zero is impossible for these fields in later years,
    # so 0 is read as "none on file".
    for c in ("mths_since_last_delinq", "mths_since_last_record"):
        df.loc[df[c] == 0, c] = np.nan
    if (df["annual_inc"] <= 0).any():
        raise ValueError("annual_inc must be positive")
    return df.drop_duplicates().reset_index(drop=True)


def load_dataset(path: str | Path = config.RAW_DATA, sample_rows: int | None = config.SAMPLE_ROWS):
    """Return X (listing-time fields) and y (1 = charged off). Optionally a stratified sample."""
    df = clean(load_raw(path))
    if sample_rows and len(df) > sample_rows:
        from sklearn.model_selection import train_test_split
        df, _ = train_test_split(df, train_size=sample_rows, stratify=df[config.TARGET],
                                 random_state=config.RANDOM_STATE)
        df = df.reset_index(drop=True)
    return df[config.RAW_FEATURES].copy(), df[config.TARGET].rename(config.TARGET)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download / build the matured LendingClub cohort.")
    parser.add_argument("--download", action="store_true", help="clone the GitHub mirror and build the CSV")
    parser.add_argument("--from-kaggle", metavar="CSV", help="build from Kaggle's accepted_2007_to_2018Q4.csv")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.from_kaggle:
        from_kaggle(args.from_kaggle)
    elif args.download:
        download(force=args.force)
    X, y = load_dataset(sample_rows=None)
    print(f"{len(X):,} matured loans, default rate {y.mean():.4f}")
