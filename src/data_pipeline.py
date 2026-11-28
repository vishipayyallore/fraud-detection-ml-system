"""Ingestion, validation, the chronological split and leak-free preprocessing for the fraud project.

The raw file is the ULB credit-card fraud data (`creditcard.csv`). Nothing here edits or re-saves it, and every learned
statistic is fitted on the training partition only (handout, phase 1).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATASET_HANDLE = "mlg-ulb/creditcardfraud"
RAW_FILENAME = "creditcard.csv"
# The file every reported result used (recorded in data/README.md); a download that differs is rejected.
EXPECTED_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
TARGET = "Class"
VALUE_COLUMNS = [f"V{number}" for number in range(1, 29)]
RAW_COLUMNS = ["Time", *VALUE_COLUMNS, "Amount", TARGET]
# Raw `Time` counts seconds from the first transaction, so it is not stationary across a chronological split. The model
# sees the hour of day instead, plus the log of the (heavy-tailed) amount.
FEATURE_COLUMNS = [*VALUE_COLUMNS, "log_amount", "hour"]
SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, read in chunks, so a result can name the exact data version it used."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_sha256(path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise ValueError(f"SHA-256 of {path.name} does not match the recorded value {expected_sha256}")


def fetch_dataset(
    destination: str | Path,
    downloader: Callable[[str], str] | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Put `creditcard.csv` in `destination` and return its path; never overwrite an existing raw file.

    `downloader` takes the Kaggle dataset handle and returns a folder holding the file; it defaults to `kagglehub`
    (imported lazily so that tests and offline runs do not need it). Credentials are read by kagglehub from the user's
    own Kaggle settings and are never handled here. With `expected_sha256`, a download that differs is rejected before
    it is copied, and an existing file that differs raises without being touched.
    """
    target = Path(destination) / RAW_FILENAME
    if target.is_file():
        _check_sha256(target, expected_sha256)
        return target
    if downloader is None:
        import kagglehub

        downloader = kagglehub.dataset_download
    downloaded = Path(downloader(DATASET_HANDLE)) / RAW_FILENAME
    if not downloaded.is_file():
        raise FileNotFoundError(f"the download did not contain {RAW_FILENAME}")
    _check_sha256(downloaded, expected_sha256)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded, target)
    return target


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw file and check its shape: every expected column present and a binary target."""
    frame = pd.read_csv(path)
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    if not frame[TARGET].isin([0, 1]).all():
        raise ValueError(f"{TARGET} must hold only 0 and 1")
    return frame


def chronological_split(
    frame: pd.DataFrame, train_fraction: float = 0.6, validation_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split by time: train, then validation, then test, with a strict cutoff time between partitions.

    The fractions are of rows in time order. Cutoffs fall on a timestamp, so rows sharing a timestamp stay together and
    no later transaction can sit in an earlier partition (no look-ahead). The input row order does not matter.
    """
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fraction must be positive and leave rows for the test partition")
    ordered = frame.sort_values("Time", kind="mergesort")
    times = ordered["Time"].to_numpy()
    rows = len(ordered)
    train_cutoff = times[max(int(rows * train_fraction) - 1, 0)]
    validation_cutoff = times[max(int(rows * (train_fraction + validation_fraction)) - 1, 0)]
    train = ordered[ordered["Time"] <= train_cutoff]
    validation = ordered[(ordered["Time"] > train_cutoff) & (ordered["Time"] <= validation_cutoff)]
    test = ordered[ordered["Time"] > validation_cutoff]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("a partition is empty: too few distinct timestamps for these fractions")
    info: dict[str, Any] = {
        "train_fraction": train_fraction,
        "validation_fraction": validation_fraction,
        "train_cutoff_time": float(train["Time"].max()),
        "validation_cutoff_time": float(validation["Time"].max()),
    }
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        info[f"{name}_rows"] = len(part)
        info[f"{name}_fraud"] = int(part[TARGET].sum())
    return train, validation, test, info


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Stateless feature engineering: hour of day from `Time`, log of `Amount`; learns nothing from any partition."""
    if (frame["Amount"] < 0).any():
        raise ValueError("Amount must not be negative")
    prepared = frame[VALUE_COLUMNS].copy()
    prepared["log_amount"] = np.log1p(frame["Amount"])
    prepared["hour"] = (frame["Time"] // SECONDS_PER_HOUR) % HOURS_PER_DAY
    return prepared[FEATURE_COLUMNS]


def build_preprocessor() -> Pipeline:
    """Median imputation then standardisation. Fit it on the training partition only, then `transform` everywhere else."""
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])


def main(
    argv: list[str] | None = None,
    downloader: Callable[[str], str] | None = None,
    expected_sha256: str | None = EXPECTED_SHA256,
) -> int:
    """Fetch the dataset into `--dest` (a no-op if it is already there), check it against the recorded SHA-256 and
    print its size and checksum. Returns 1 when the checksum differs."""
    parser = argparse.ArgumentParser(description="Fetch creditcard.csv, check and print its size and checksum.")
    parser.add_argument("--dest", default="data")
    args = parser.parse_args(argv)
    try:
        path = fetch_dataset(args.dest, downloader=downloader, expected_sha256=expected_sha256)
    except ValueError as error:
        print(f"error: {error}")
        return 1
    checked = " (matches the recorded value)" if expected_sha256 else ""
    print(f"{path.as_posix()}: {path.stat().st_size} bytes, sha256 {file_sha256(path)}{checked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
