"""Tests for drift monitoring: PSI, the Kolmogorov-Smirnov test, and the per-feature report with alert statuses."""

import numpy as np
import pandas as pd
import pytest

from src.drift import PSI_ALERT, PSI_WATCH, drift_report, ks_test, population_stability_index


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_psi_is_near_zero_for_two_samples_of_the_same_distribution(rng):
    assert population_stability_index(rng.normal(size=20000), rng.normal(size=20000)) < 0.01


def test_psi_is_large_for_a_shifted_distribution(rng):
    assert population_stability_index(rng.normal(size=20000), rng.normal(loc=1.5, size=20000)) > PSI_ALERT


def test_psi_grows_with_the_size_of_the_shift(rng):
    reference = rng.normal(size=20000)
    small = population_stability_index(reference, rng.normal(loc=0.2, size=20000))
    large = population_stability_index(reference, rng.normal(loc=1.0, size=20000))
    assert 0 <= small < large


def test_psi_uses_bins_from_the_reference_only(rng):
    reference = rng.normal(size=5000)
    current = rng.normal(loc=3.0, size=5000)  # entirely outside most reference bins: must still be finite
    assert np.isfinite(population_stability_index(reference, current))


def test_psi_ignores_missing_values(rng):
    reference = rng.normal(size=5000)
    current = np.append(rng.normal(size=5000), [np.nan] * 50)
    assert np.isfinite(population_stability_index(reference, current))


def test_psi_handles_a_constant_reference_column():
    reference = np.zeros(1000)
    assert population_stability_index(reference, np.zeros(1000)) == pytest.approx(0.0)
    assert population_stability_index(reference, np.ones(1000)) > PSI_ALERT


def test_psi_rejects_empty_samples():
    with pytest.raises(ValueError, match="empty"):
        population_stability_index(np.array([]), np.array([1.0]))


def test_ks_test_is_zero_for_identical_samples(rng):
    sample = rng.normal(size=1000)
    statistic, p_value = ks_test(sample, sample.copy())
    assert statistic == pytest.approx(0.0) and p_value == pytest.approx(1.0)


def test_ks_test_detects_a_shift(rng):
    statistic, p_value = ks_test(rng.normal(size=5000), rng.normal(loc=0.5, size=5000))
    assert statistic > 0.1 and p_value < 0.01


def test_drift_report_flags_only_the_shifted_feature(rng):
    reference = pd.DataFrame({"a": rng.normal(size=10000), "b": rng.normal(size=10000)})
    current = pd.DataFrame({"a": rng.normal(size=10000), "b": rng.normal(loc=2.0, size=10000)})

    report = drift_report(reference, current, columns=["a", "b"]).set_index("feature")

    assert report.loc["a", "status"] == "OK"
    assert report.loc["b", "status"] == "ALERT"
    assert {"psi", "ks_statistic", "ks_p_value", "status"} <= set(report.columns)


def test_drift_report_has_a_watch_band_between_the_thresholds(rng):
    reference = pd.DataFrame({"a": rng.normal(size=20000)})
    # a shift of 0.4 sigma lands between the usual 0.1 and 0.25 PSI lines
    current = pd.DataFrame({"a": rng.normal(loc=0.4, size=20000)})
    psi = population_stability_index(reference["a"], current["a"])
    assert PSI_WATCH <= psi < PSI_ALERT
    assert drift_report(reference, current, columns=["a"]).loc[0, "status"] == "WATCH"


def test_the_command_line_writes_the_report_to_a_csv(tmp_path):
    from src.data_pipeline import FEATURE_COLUMNS
    from src.drift import main
    from tests.helpers import build_learnable_frame

    data_path = tmp_path / "creditcard.csv"
    build_learnable_frame().to_csv(data_path, index=False)
    out = tmp_path / "drift.csv"

    assert main(["--data", str(data_path), "--output", str(out)]) == 0

    table = pd.read_csv(out)
    assert set(table["comparison"]) == {"train_to_validation", "train_to_test"}
    assert set(table["feature"]) == set(FEATURE_COLUMNS)
    assert {"psi", "ks_statistic", "ks_p_value", "status"} <= set(table.columns)


def test_drift_report_rejects_a_missing_column(rng):
    frame = pd.DataFrame({"a": rng.normal(size=100)})
    with pytest.raises(ValueError, match="b"):
        drift_report(frame, frame, columns=["a", "b"])
