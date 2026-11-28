"""Cut a label-free sample of "unseen" transactions from the validation partition, for the batch scoring demo.

The sample goes to the gitignored `data/` folder: no dataset rows are ever committed. It is taken from the validation
partition, so a demo run never touches the test partition.
Usage: `uv run python -m tools.pyscripts.make_unseen_sample --rows 1000`
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_pipeline import TARGET, chronological_split, load_raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a label-free sample of validation transactions.")
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--output", default="data/unseen_sample.csv")
    parser.add_argument("--rows", type=int, default=1000)
    args = parser.parse_args(argv)

    _, validation, _, _ = chronological_split(load_raw(args.data))
    sample = validation.drop(columns=[TARGET]).head(args.rows).copy()
    sample.insert(0, "transaction_id", [f"txn-{number:06d}" for number in range(len(sample))])
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(target, index=False)
    print(f"wrote {len(sample)} rows to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
