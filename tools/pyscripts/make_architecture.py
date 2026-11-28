"""Draw the system architecture figure for the report (`reports/figures/architecture.png`).

Three rows: offline training, serving (online and batch share one scorer) and monitoring. Drawn with matplotlib so the
picture is regenerated from code, never edited by hand. Usage: `uv run python -m tools.pyscripts.make_architecture`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

# (label, centre x, centre y, width, colour)
STAGES: list[tuple[str, float, float, float, str]] = [
    ("data/creditcard.csv\nraw, immutable,\nSHA-256 recorded", 1.7, 5.2, 3.0, "#e8eef7"),
    ("src/data_pipeline.py\nvalidate, chronological\nsplit, fit on train only", 5.2, 5.2, 3.0, "#e8eef7"),
    ("src/train.py\nweighted models, select and\ntune threshold on validation", 8.7, 5.2, 3.2, "#e8eef7"),
    ("artifacts/\nmodel.joblib + model_card.json", 12.2, 5.2, 3.0, "#e8f5e9"),
    ("Client\nPOST /predict", 1.7, 3.0, 3.0, "#fff4e0"),
    ("serving/app.py (FastAPI)\n/health, /predict, Pydantic 422", 5.2, 3.0, 3.2, "#fff4e0"),
    ("serving/scoring.py\nScorer: one code path,\nprior fallback on failure", 8.9, 3.0, 3.2, "#fff4e0"),
    ("serving/predict_batch.py\nCSV in, CSV out with record ids", 12.4, 3.0, 3.0, "#fff4e0"),
    ("src/drift.py\nPSI and KS per feature", 3.2, 0.8, 3.2, "#fdeaea"),
    ("serving/benchmark.py\np50/p95/p99, records/s", 11.2, 0.8, 3.2, "#fdeaea"),
    ("Alerts and retraining\ntriggers (proposed plan)", 7.2, 0.8, 3.0, "#fdeaea"),
]
ARROWS: list[tuple[int, int]] = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (3, 6), (7, 6), (6, 8), (6, 9), (8, 10), (9, 10)]
ROW_LABELS = [("Offline training", 5.2), ("Serving", 3.0), ("Monitoring (offline scripts; alerts proposed)", 0.8)]


def draw_architecture(path: str | Path) -> Path:
    """Write the figure and return its path."""
    figure, axis = plt.subplots(figsize=(11, 5.2))
    axis.set_xlim(-0.6, 14.2)
    axis.set_ylim(0, 6.2)
    axis.axis("off")
    for label, x, y, width, colour in STAGES:
        axis.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - 0.5), width, 1.0, boxstyle="round,pad=0.04", facecolor=colour, edgecolor="#4a5a70"
            )
        )
        axis.text(x, y, label, ha="center", va="center", fontsize=7.6)
    for start, end in ARROWS:
        (_, x1, y1, w1, _), (_, x2, y2, w2, _) = STAGES[start], STAGES[end]
        same_row = abs(y1 - y2) < 0.1
        begin = (x1 + w1 / 2, y1) if same_row and x2 > x1 else (x1, y1 - 0.5) if y2 < y1 else (x1 - w1 / 2, y1)
        finish = (x2 - w2 / 2, y2) if same_row and x2 > x1 else (x2, y2 + 0.5) if y2 < y1 else (x2 + w2 / 2, y2)
        if start == 7:  # batch CLI feeds the scorer from the right
            begin, finish = (x1 - w1 / 2, y1), (x2 + w2 / 2, y2)
        if start == 3:  # the saved artifacts feed the scorer
            begin, finish = (x1, y1 - 0.5), (x2 + 0.6, y2 + 0.5)
        axis.annotate("", xy=finish, xytext=begin, arrowprops={"arrowstyle": "->", "color": "#4a5a70", "lw": 1.2})
    for label, y in ROW_LABELS:
        axis.text(-0.55, y + 0.78, label, fontsize=8.5, fontweight="bold", color="#4a5a70")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=170, bbox_inches="tight")
    plt.close(figure)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the architecture figure.")
    parser.add_argument("--output", default="reports/figures/architecture.png")
    args = parser.parse_args(argv)
    print(f"wrote {draw_architecture(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
