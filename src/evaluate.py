"""Metrics, threshold choice and report figures for a binary fraud score.

PR-AUC (average precision) is the primary metric: with fraud near 0.17% of rows, ROC-AUC and accuracy look flattering
(a model that flags nothing is 99.8% accurate). Precision, recall and F1 describe the operating point at a threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def _arrays(y_true: Any, scores: Any) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true).astype(int)
    values = np.asarray(scores, dtype=float)
    if truth.ndim != 1 or truth.shape != values.shape:
        raise ValueError("labels and scores must be one-dimensional and the same length")
    return truth, values


def pr_auc(y_true: Any, scores: Any) -> float:
    """Average precision from continuous scores; undefined unless both classes are present."""
    truth, values = _arrays(y_true, scores)
    if truth.min() == truth.max():
        raise ValueError("both classes must be present to compute PR-AUC")
    return float(average_precision_score(truth, values))


def threshold_metrics(y_true: Any, scores: Any, threshold: float) -> dict[str, float | int]:
    """Confusion counts and precision, recall, F1 for the rule "flag when score is at least the threshold"."""
    truth, values = _arrays(y_true, scores)
    flagged = values >= threshold
    tp = int((flagged & (truth == 1)).sum())
    fp = int((flagged & (truth == 0)).sum())
    fn = int((~flagged & (truth == 1)).sum())
    tn = int((~flagged & (truth == 0)).sum())
    # Precision is zero, not an error, when nothing is flagged: the model then catches no fraud at all.
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "flagged_rate": float(flagged.mean()),
    }


def _curve(y_true: Any, scores: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    truth, values = _arrays(y_true, scores)
    precision, recall, thresholds = precision_recall_curve(truth, values)
    return precision[:-1], recall[:-1], thresholds  # the last curve point has no threshold


def choose_threshold(y_true: Any, scores: Any) -> float:
    """The threshold with the highest F1 on the given scores; a tie goes to the higher (more cautious) threshold.

    Call it on validation scores only, never on the test partition.
    """
    precision, recall, thresholds = _curve(y_true, scores)
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    best = f1.max()
    return float(thresholds[f1 >= best - 1e-12].max())


def recall_at_precision(y_true: Any, scores: Any, min_precision: float) -> tuple[float, float]:
    """The best recall whose precision is at least `min_precision`, with its threshold; (0.0, nan) if none qualifies."""
    precision, recall, thresholds = _curve(y_true, scores)
    qualifies = precision >= min_precision
    if not qualifies.any():
        return 0.0, float("nan")
    best = recall[qualifies].max()
    return float(best), float(thresholds[qualifies & (recall >= best - 1e-12)].max())


def _cost_inputs(y_true: Any, scores: Any, amounts: Any, review_cost: float) -> tuple[np.ndarray, ...]:
    truth, values = _arrays(y_true, scores)
    money = np.asarray(amounts, dtype=float)
    if money.shape != values.shape:
        raise ValueError("amounts must be one-dimensional and the same length as the scores")
    if (money < 0).any() or not np.isfinite(money).all() or review_cost < 0:
        raise ValueError("amounts and the review cost must be finite and not negative")
    return truth, values, money


def cost_at_threshold(
    y_true: Any, scores: Any, amounts: Any, threshold: float, review_cost: float
) -> dict[str, float | int]:
    """Business cost of the rule "flag when score is at least the threshold".

    A missed fraud costs its own transaction amount (the loss if it is charged back); every flagged transaction costs
    one analyst review of `review_cost`, whether it is fraud or not. The review cost is an assumption, not data.
    """
    truth, values, money = _cost_inputs(y_true, scores, amounts, review_cost)
    flagged = values >= threshold
    fraud_total = float(money[truth == 1].sum())
    caught = float(money[flagged & (truth == 1)].sum())
    reviews = float(review_cost * flagged.sum())
    return {
        "threshold": float(threshold),
        "flagged": int(flagged.sum()),
        "fraud_amount_total": fraud_total,
        "fraud_amount_caught": caught,
        "missed_fraud_amount": fraud_total - caught,
        "review_cost_total": reviews,
        "total_cost": fraud_total - caught + reviews,
    }


def min_cost_threshold(y_true: Any, scores: Any, amounts: Any, review_cost: float) -> dict[str, float | int]:
    """The threshold with the lowest `cost_at_threshold` on the given scores (infinity: flag nothing).

    A tie goes to fewer flags. Like `choose_threshold`, call it on validation scores only; the cost it reports is
    in-sample and therefore optimistic.
    """
    truth, values, money = _cost_inputs(y_true, scores, amounts, review_cost)
    order = np.argsort(-values, kind="mergesort")
    ranked, fraud_money = values[order], money[order] * truth[order]
    fraud_total = float(fraud_money.sum())
    flags = np.arange(1, len(ranked) + 1)
    # A cutoff can only fall between different scores: rows sharing a score are flagged together.
    boundary = np.append(ranked[:-1] != ranked[1:], True)
    costs = fraud_total - np.cumsum(fraud_money) + review_cost * flags
    best_cost, best_threshold = fraud_total, float("inf")  # flag nothing
    if boundary.any():
        position = int(np.argmin(np.where(boundary, costs, np.inf)))
        if costs[position] < best_cost:
            best_cost, best_threshold = float(costs[position]), float(ranked[position])
    return cost_at_threshold(truth, values, money, best_threshold, review_cost)


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% for z = 1.96); better than the normal one for small counts."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials > 0")
    share = successes / trials
    denominator = 1 + z**2 / trials
    centre = (share + z**2 / (2 * trials)) / denominator
    half = z * np.sqrt(share * (1 - share) / trials + z**2 / (4 * trials**2)) / denominator
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def bootstrap_pr_auc(
    y_true: Any, scores: Any, baseline_scores: Any, resamples: int = 1000, seed: int = 42
) -> dict[str, Any]:
    """Percentile 95% intervals for PR-AUC of two models and their difference, from the same row resamples.

    Resampling the same rows for both models (a paired bootstrap) keeps the difference interval honest: both models
    see the same lucky or unlucky sample. Resamples without a positive row are skipped.
    """
    truth, values = _arrays(y_true, scores)
    _, other = _arrays(y_true, baseline_scores)
    rng = np.random.default_rng(seed)
    selected, baseline = [], []
    for _ in range(resamples):
        rows = rng.integers(0, len(truth), len(truth))
        if truth[rows].min() == truth[rows].max():
            continue
        selected.append(average_precision_score(truth[rows], values[rows]))
        baseline.append(average_precision_score(truth[rows], other[rows]))
    selected_array, baseline_array = np.array(selected), np.array(baseline)

    def interval(estimate: float, draws: np.ndarray) -> dict[str, float]:
        low, high = np.percentile(draws, [2.5, 97.5])
        return {"estimate": float(estimate), "low": float(low), "high": float(high)}

    selected_estimate, baseline_estimate = pr_auc(truth, values), pr_auc(truth, other)
    return {
        "resamples": len(selected),
        "seed": seed,
        "selected_pr_auc": interval(selected_estimate, selected_array),
        "baseline_pr_auc": interval(baseline_estimate, baseline_array),
        "difference": interval(selected_estimate - baseline_estimate, selected_array - baseline_array),
    }


def main(argv: list[str] | None = None) -> int:
    """Validation operating points of the saved model: recall at a precision floor, threshold sensitivity, business
    cost and bootstrap intervals against the refitted logistic baseline; plus Wilson intervals for the saved test
    counts.

    Only the validation partition is scored (the baseline is refitted on the training partition, exactly as in
    selection). The test intervals come from the counts in the model card, so running this adds no test scoring.
    """
    import argparse
    import json

    from src.data_pipeline import TARGET, chronological_split, load_raw, prepare_features
    from src.train import build_baseline, load_artifacts

    parser = argparse.ArgumentParser(description="Validation operating points of the saved model (no test scoring).")
    parser.add_argument("--sensitivity", type=float, nargs="+", default=[0.99, 0.999], help="extra thresholds")
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples of the validation rows")
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--output", default="reports/validation_operating_points.json")
    parser.add_argument("--precisions", type=float, nargs="+", default=[0.8, 0.9, 0.95])
    parser.add_argument("--review-costs", type=float, nargs="+", default=[1.0, 5.0, 25.0], help="assumed cost per review")
    args = parser.parse_args(argv)

    model, card = load_artifacts(args.artifacts)
    train, validation, _, _ = chronological_split(load_raw(args.data))
    labels = validation[TARGET].to_numpy()
    features = prepare_features(validation)
    scores = model.predict_proba(features)[:, 1]
    baseline = build_baseline(int(card["seed"])).fit(prepare_features(train), train[TARGET].to_numpy())
    baseline_scores = baseline.predict_proba(features)[:, 1]
    amounts = validation["Amount"].to_numpy()
    threshold = float(card["threshold"])

    def finite(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None  # JSON has no infinity or NaN

    floors = []
    for floor in args.precisions:
        recall, at = recall_at_precision(labels, scores, floor)
        floors.append({"min_precision": floor, "recall": recall, "threshold": finite(at)})
    costs = []
    for review_cost in args.review_costs:
        chosen = cost_at_threshold(labels, scores, amounts, threshold, review_cost)
        optimal = min_cost_threshold(labels, scores, amounts, review_cost)
        optimal["threshold"] = finite(optimal["threshold"])
        costs.append({"review_cost": review_cost, "chosen": chosen, "cost_optimal_in_sample": optimal})
    result = {
        "partition": "validation",
        "rows": int(len(validation)),
        "fraud_cases": int(labels.sum()),
        "model": card["model"],
        "threshold": threshold,
        "recall_at_precision": floors,
        "threshold_sensitivity": [
            threshold_metrics(labels, scores, cut) for cut in sorted({*args.sensitivity, threshold})
        ],
        "cost": costs,
        "bootstrap": bootstrap_pr_auc(labels, scores, baseline_scores, args.resamples, int(card["seed"])),
        "test_intervals_from_saved_counts": {
            "precision": wilson_interval(card["test"]["tp"], card["test"]["tp"] + card["test"]["fp"]),
            "recall": wilson_interval(card["test"]["tp"], card["test"]["tp"] + card["test"]["fn"]),
        },
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)  # no display: figures are only written to files
    import matplotlib.pyplot as plt

    return plt


def save_pr_curve(y_true: Any, scores: Any, path: str | Path, label: str = "model") -> Path:
    """Write the precision-recall curve, with the no-skill line at the fraud rate, and return the path."""
    truth, values = _arrays(y_true, scores)
    precision, recall, _ = precision_recall_curve(truth, values)
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(6, 4.5))
    axis.plot(recall, precision, label=f"{label} (PR-AUC {pr_auc(truth, values):.3f})")
    axis.axhline(truth.mean(), linestyle="--", color="grey", label=f"no skill ({truth.mean():.4f})")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall curve")
    axis.legend()
    return _save(figure, path)


def cell_text_color(value: float, maximum: float) -> str:
    """White text on a dark cell, black on a light one (the Blues colour map darkens as a cell nears the maximum)."""
    return "white" if maximum > 0 and value / maximum > 0.5 else "black"


def save_confusion_matrix(y_true: Any, scores: Any, threshold: float, path: str | Path) -> Path:
    """Write the confusion matrix at `threshold` and return the path."""
    return save_confusion_matrix_from_counts(threshold_metrics(y_true, scores, threshold), threshold, path)


def save_confusion_matrix_from_counts(counts: dict[str, Any], threshold: float, path: str | Path) -> Path:
    """Draw the confusion matrix from stored counts (`tn`, `fp`, `fn`, `tp`), so a figure can be redrawn without scoring."""
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(4.5, 4))
    axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color=cell_text_color(matrix[row, column], matrix.max()),
            )
    axis.set_xticks([0, 1], ["Legitimate", "Fraud"])
    axis.set_yticks([0, 1], ["Legitimate", "Fraud"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"Confusion matrix at threshold {threshold:.4f}")
    return _save(figure, path)


def _save(figure: Any, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    _pyplot().close(figure)
    return target


if __name__ == "__main__":
    raise SystemExit(main())
