"""Tests for the data pipeline: fetching, validation, the chronological split and leak-free preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    EXPECTED_SHA256,
    FEATURE_COLUMNS,
    RAW_FILENAME,
    TARGET,
    VALUE_COLUMNS,
    build_preprocessor,
    chronological_split,
    fetch_dataset,
    file_sha256,
    load_raw,
    prepare_features,
)


def make_frame(rows: int = 400, fraud_every: int = 20, seed: int = 0) -> pd.DataFrame:
    """A small synthetic frame shaped like creditcard.csv: Time, V1..V28, Amount, Class."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, len(VALUE_COLUMNS))), columns=VALUE_COLUMNS)
    frame.insert(0, "Time", np.sort(rng.integers(0, 172_800, size=rows)).astype(float))
    frame["Amount"] = rng.gamma(2.0, 40.0, size=rows)
    frame[TARGET] = 0
    frame.loc[frame.index % fraud_every == 0, TARGET] = 1
    return frame


# --- fetching -------------------------------------------------------------------------------------------------------


def test_fetch_copies_the_downloaded_file_into_the_destination(tmp_path: Path):
    source = tmp_path / "cache"
    source.mkdir()
    (source / RAW_FILENAME).write_text("a,b\n1,2\n", encoding="utf-8")
    destination = tmp_path / "data"

    path = fetch_dataset(destination, downloader=lambda handle: str(source))

    assert path == destination / RAW_FILENAME
    assert path.read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_fetch_never_downloads_or_overwrites_when_the_file_exists(tmp_path: Path):
    destination = tmp_path / "data"
    destination.mkdir()
    (destination / RAW_FILENAME).write_text("original", encoding="utf-8")

    def downloader(handle: str) -> str:
        raise AssertionError("must not download when the raw file already exists")

    path = fetch_dataset(destination, downloader=downloader)

    assert path.read_text(encoding="utf-8") == "original"


def test_fetch_reports_a_download_without_the_expected_file(tmp_path: Path):
    source = tmp_path / "cache"
    source.mkdir()
    with pytest.raises(FileNotFoundError, match=RAW_FILENAME):
        fetch_dataset(tmp_path / "data", downloader=lambda handle: str(source))


def test_fetch_rejects_a_download_with_the_wrong_checksum_and_writes_nothing(tmp_path: Path):
    source = tmp_path / "cache"
    source.mkdir()
    (source / RAW_FILENAME).write_bytes(b"abc")
    destination = tmp_path / "data"
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_dataset(destination, downloader=lambda handle: str(source), expected_sha256="0" * 64)
    assert not (destination / RAW_FILENAME).exists()


def test_fetch_accepts_a_download_with_the_expected_checksum(tmp_path: Path):
    source = tmp_path / "cache"
    source.mkdir()
    (source / RAW_FILENAME).write_bytes(b"abc")
    digest = file_sha256(source / RAW_FILENAME)
    path = fetch_dataset(tmp_path / "data", downloader=lambda handle: str(source), expected_sha256=digest)
    assert path.read_bytes() == b"abc"


def test_fetch_flags_an_existing_file_with_the_wrong_checksum_without_touching_it(tmp_path: Path):
    destination = tmp_path / "data"
    destination.mkdir()
    (destination / RAW_FILENAME).write_text("original", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_dataset(destination, downloader=lambda handle: "unused", expected_sha256="0" * 64)
    assert (destination / RAW_FILENAME).read_text(encoding="utf-8") == "original"


def test_the_fetch_command_checks_the_recorded_checksum_by_default(tmp_path: Path, capsys):
    from src.data_pipeline import main

    source = tmp_path / "cache"
    source.mkdir()
    (source / RAW_FILENAME).write_bytes(b"abc")
    assert main(["--dest", str(tmp_path / "data")], downloader=lambda handle: str(source)) == 1
    assert not (tmp_path / "data" / RAW_FILENAME).exists()
    assert EXPECTED_SHA256 in Path("data/README.md").read_text(encoding="utf-8")


def test_the_fetch_command_reports_the_size_and_checksum(tmp_path: Path, capsys):
    from src.data_pipeline import main

    source = tmp_path / "cache"
    source.mkdir()
    (source / RAW_FILENAME).write_bytes(b"abc")

    abc_digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert main(["--dest", str(tmp_path / "data")], downloader=lambda handle: str(source), expected_sha256=abc_digest) == 0

    output = capsys.readouterr().out
    assert "3 bytes" in output
    assert "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" in output


def test_file_sha256_matches_a_known_digest(tmp_path: Path):
    path = tmp_path / "x.txt"
    path.write_bytes(b"abc")
    assert file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# --- loading and validation -----------------------------------------------------------------------------------------


def test_load_raw_reads_a_valid_file(tmp_path: Path):
    path = tmp_path / RAW_FILENAME
    make_frame(50).to_csv(path, index=False)
    assert len(load_raw(path)) == 50


def test_load_raw_rejects_a_missing_column(tmp_path: Path):
    path = tmp_path / RAW_FILENAME
    make_frame(50).drop(columns=["V7"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="V7"):
        load_raw(path)


def test_load_raw_rejects_a_non_binary_target(tmp_path: Path):
    path = tmp_path / RAW_FILENAME
    frame = make_frame(50)
    frame.loc[3, TARGET] = 2
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=TARGET):
        load_raw(path)


# --- chronological split --------------------------------------------------------------------------------------------


def test_split_partitions_are_disjoint_complete_and_ordered_in_time():
    frame = make_frame()
    train, validation, test, info = chronological_split(frame)

    assert len(train) + len(validation) + len(test) == len(frame)
    assert train["Time"].max() < validation["Time"].min()
    assert validation["Time"].max() < test["Time"].min()
    assert info["train_rows"] == len(train) and info["test_rows"] == len(test)


def test_split_follows_the_requested_fractions_approximately():
    frame = make_frame(1000)
    train, validation, test, _ = chronological_split(frame, train_fraction=0.6, validation_fraction=0.2)
    assert abs(len(train) / 1000 - 0.6) < 0.02
    assert abs(len(validation) / 1000 - 0.2) < 0.02
    assert abs(len(test) / 1000 - 0.2) < 0.02


def test_split_keeps_rows_with_equal_time_in_one_partition():
    frame = make_frame(300)
    frame["Time"] = (np.arange(300) // 10).astype(float)  # ten rows share each timestamp
    train, validation, test, _ = chronological_split(frame)
    for left, right in ((train, validation), (validation, test)):
        assert set(left["Time"]).isdisjoint(set(right["Time"]))


def test_split_reports_cutoffs_and_class_counts():
    frame = make_frame()
    train, _, _, info = chronological_split(frame)
    assert info["train_fraud"] == int(train[TARGET].sum())
    assert info["train_cutoff_time"] == train["Time"].max()


def test_split_does_not_depend_on_input_row_order():
    frame = make_frame()
    shuffled = frame.sample(frac=1.0, random_state=3)
    a = chronological_split(frame)[0]
    b = chronological_split(shuffled)[0]
    assert sorted(a["Time"]) == sorted(b["Time"])


def test_split_rejects_fractions_that_leave_no_test_rows():
    with pytest.raises(ValueError, match="fraction"):
        chronological_split(make_frame(), train_fraction=0.7, validation_fraction=0.3)


# --- features and leak-free preprocessing ---------------------------------------------------------------------------


def test_prepare_features_derives_hour_and_log_amount_and_drops_raw_time():
    frame = make_frame(20)
    frame.loc[0, ["Time", "Amount"]] = [3600 * 25 + 10, np.e - 1]
    prepared = prepare_features(frame)

    assert list(prepared.columns) == FEATURE_COLUMNS
    assert "Time" not in prepared.columns
    assert prepared.loc[0, "hour"] == 1  # 25 h is 1 a.m. on the second day
    assert prepared.loc[0, "log_amount"] == pytest.approx(1.0)


def test_prepare_features_rejects_negative_amounts():
    frame = make_frame(20)
    frame.loc[2, "Amount"] = -1.0
    with pytest.raises(ValueError, match="Amount"):
        prepare_features(frame)


def test_preprocessor_is_fitted_on_the_training_rows_only():
    frame = make_frame(400)
    train, _, test, _ = chronological_split(frame)
    train_x, test_x = prepare_features(train), prepare_features(test)
    test_x = test_x + 50.0  # a shifted test set must not move the fitted statistics

    pre = build_preprocessor().fit(train_x)
    scaler = pre.named_steps["scale"]

    assert np.allclose(scaler.mean_, train_x.to_numpy().mean(axis=0))
    before = scaler.mean_.copy()
    pre.transform(test_x)
    assert np.array_equal(scaler.mean_, before)  # transform never refits


def test_preprocessor_output_has_one_column_per_feature_and_no_nan():
    frame = make_frame(400)
    x = prepare_features(frame)
    out = build_preprocessor().fit_transform(x)
    assert out.shape == (400, len(FEATURE_COLUMNS))
    assert not np.isnan(out).any()
