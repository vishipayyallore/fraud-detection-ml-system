"""Small helpers shared by the test modules."""

import numpy as np
import pandas as pd

from src.data_pipeline import TARGET, VALUE_COLUMNS


def build_learnable_frame(rows: int = 3000, fraud_rate: float = 0.04, seed: int = 7) -> pd.DataFrame:
    """Fraud rows shift V1, V2 and V3 and spend more, so a model can learn them; fraud is spread over time."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, len(VALUE_COLUMNS))), columns=VALUE_COLUMNS)
    frame.insert(0, "Time", np.sort(rng.integers(0, 172_800, size=rows)).astype(float))
    frame["Amount"] = rng.gamma(2.0, 30.0, size=rows)
    frame[TARGET] = (rng.random(rows) < fraud_rate).astype(int)
    fraud = frame[TARGET] == 1
    frame.loc[fraud, ["V1", "V2", "V3"]] += 2.5
    frame.loc[fraud, "Amount"] *= 3.0
    return frame


def raw_payload(frame: pd.DataFrame, position: int = 0) -> dict:
    """One transaction as the API receives it: the raw feature columns, without the label."""
    row = frame.drop(columns=[TARGET]).iloc[position]
    return {name: float(value) for name, value in row.items()}
