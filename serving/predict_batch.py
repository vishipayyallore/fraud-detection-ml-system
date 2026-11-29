"""Batch scoring CLI: read unseen transactions, score them vectorised, log status and write predictions with record ids.

Example: `uv run python -m serving.predict_batch --input data/unseen.csv --output outputs/predictions.csv`
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from serving.scoring import Scorer

LOGGER = logging.getLogger("predict_batch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a CSV of unseen transactions with the saved fraud model.")
    parser.add_argument("--input", required=True, help="CSV with Time, V1..V28 and Amount (a label column is ignored)")
    parser.add_argument("--artifacts", default="artifacts", help="folder holding model.joblib and model_card.json")
    parser.add_argument("--output", default="outputs/predictions.csv")
    parser.add_argument("--id-column", default="transaction_id", help="input column with record ids; row-N if absent")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    started = time.perf_counter()
    try:
        frame = pd.read_csv(args.input)
        LOGGER.info("Read %d records from %s", len(frame), args.input)
        scorer = Scorer(args.artifacts)
        scored = scorer.score_frame(frame)
        ids = frame[args.id_column].astype(str) if args.id_column in frame.columns else pd.Series(
            [f"row-{number}" for number in range(len(frame))], index=frame.index
        )
        result = pd.DataFrame(
            {
                "transaction_id": ids.to_numpy(),
                "fraud_probability": scored["fraud_probability"].to_numpy(),
                "is_fraud": scored["is_fraud"].to_numpy(),
                "threshold": scorer.threshold,
                "model": scorer.model_name,
            }
        )
    except (FileNotFoundError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        LOGGER.error("Scoring failed, nothing written: %s", error)
        return 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    elapsed = max(time.perf_counter() - started, 1e-9)
    LOGGER.info("Scored %d records in %.3fs (%.0f records/s); wrote %s", len(result), elapsed, len(result) / elapsed, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
