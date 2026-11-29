"""Feature drift metrics for the monitoring plan: PSI and the two-sample Kolmogorov-Smirnov test.

The PSI lines (0.1 watch, 0.25 alert) are a widely used rule of thumb in credit-risk and fraud monitoring, not a
statistical standard; the project's alert policy is in the README. Run `uv run python -m src.drift` to compare the
chronological partitions of the dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_WATCH = 0.1
PSI_ALERT = 0.25
BINS = 10
EPSILON = 1e-4  # floor for an empty bin's share, so the logarithm stays finite


def _clean(sample: Any) -> np.ndarray:
    values = np.asarray(sample, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        raise ValueError("sample is empty after dropping missing values")
    return values


def population_stability_index(reference: Any, current: Any, bins: int = BINS) -> float:
    """PSI of `current` against `reference`, with bin edges taken from the reference quantiles only."""
    expected, actual = _clean(reference), _clean(current)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    # Inner cut points only, so the two outer bins are open: a value outside the reference range still lands in a bin.
    # A constant or two-valued reference leaves one cut point, which still separates its value from any other.
    cuts = edges[1:-1] if edges.size > 2 else edges[:1]

    def share(values: np.ndarray) -> np.ndarray:
        # side="left" puts a value equal to a cut point in the lower bin, the same for both samples.
        counts = np.bincount(np.searchsorted(cuts, values, side="left"), minlength=cuts.size + 1)
        return np.clip(counts / values.size, EPSILON, None)

    expected_share, actual_share = share(expected), share(actual)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))


def ks_test(reference: Any, current: Any) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value."""
    result = ks_2samp(_clean(reference), _clean(current))
    return float(result.statistic), float(result.pvalue)


def _status(psi: float, p_value: float) -> str:
    if psi >= PSI_ALERT:
        return "ALERT"
    if psi >= PSI_WATCH:
        return "WATCH"
    return "OK"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One row per feature: PSI, KS statistic and p-value, and a status from the PSI lines.

    The status follows PSI alone. With hundreds of thousands of rows the KS p-value is almost always tiny, so it is
    reported for information and not used to alert.
    """
    missing = [column for column in columns if column not in reference.columns or column not in current.columns]
    if missing:
        raise ValueError(f"columns missing from the reference or current frame: {', '.join(missing)}")
    rows = []
    for column in columns:
        psi = population_stability_index(reference[column], current[column])
        statistic, p_value = ks_test(reference[column], current[column])
        rows.append(
            {"feature": column, "psi": psi, "ks_statistic": statistic, "ks_p_value": p_value, "status": _status(psi, p_value)}
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    from src.data_pipeline import FEATURE_COLUMNS, chronological_split, load_raw, prepare_features

    parser = argparse.ArgumentParser(description="Feature drift between the chronological partitions of the dataset.")
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--top", type=int, default=10, help="show the features with the highest PSI")
    parser.add_argument("--output", default=None, help="write every comparison and feature to this CSV")
    args = parser.parse_args(argv)

    train, validation, test, _ = chronological_split(load_raw(args.data))
    reference = prepare_features(train)
    tables = []
    for name, part in (("validation", validation), ("test", test)):
        report = drift_report(reference, prepare_features(part), FEATURE_COLUMNS).sort_values("psi", ascending=False)
        report.insert(0, "comparison", f"train_to_{name}")
        tables.append(report)
        print(f"\ntrain -> {name}: {report['status'].value_counts().to_dict()}")
        print(report.head(args.top).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(tables).to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
