"""Tests for the evaluation helpers: ranking and threshold metrics, threshold choice and the report figures."""

from pathlib import Path

import numpy as np
import pytest

from src.evaluate import (
    bootstrap_pr_auc,
    choose_threshold,
    cost_at_threshold,
    main,
    min_cost_threshold,
    pr_auc,
    recall_at_precision,
    save_confusion_matrix,
    save_pr_curve,
    threshold_metrics,
    wilson_interval,
)

Y = np.array([0, 0, 0, 0, 1, 0, 1, 1])
PERFECT = np.array([0.0, 0.1, 0.1, 0.2, 0.9, 0.2, 0.8, 0.7])


def test_pr_auc_is_one_for_a_perfect_ranking():
    assert pr_auc(Y, PERFECT) == pytest.approx(1.0)


def test_pr_auc_of_a_constant_score_equals_the_positive_rate():
    assert pr_auc(Y, np.full(len(Y), 0.5)) == pytest.approx(Y.mean())


def test_pr_auc_needs_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        pr_auc(np.zeros(5), np.linspace(0, 1, 5))


def test_threshold_metrics_counts_and_rates():
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.6, 0.2, 0.3, 0.4])
    result = threshold_metrics(Y, scores, threshold=0.5)
    # flagged: indices 0,1,2,4 -> truth 0,0,0,1
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 3, 2, 2)
    assert result["precision"] == pytest.approx(1 / 4)
    assert result["recall"] == pytest.approx(1 / 3)
    assert result["f1"] == pytest.approx(2 * (1 / 4) * (1 / 3) / ((1 / 4) + (1 / 3)))


def test_threshold_metrics_flags_a_score_equal_to_the_threshold():
    result = threshold_metrics(np.array([1, 0]), np.array([0.5, 0.5]), threshold=0.5)
    assert result["tp"] == 1 and result["fp"] == 1


def test_threshold_metrics_precision_is_zero_when_nothing_is_flagged():
    result = threshold_metrics(Y, PERFECT, threshold=2.0)
    assert result["precision"] == 0.0 and result["recall"] == 0.0 and result["f1"] == 0.0


def test_choose_threshold_maximises_f1_on_the_given_scores():
    threshold = choose_threshold(Y, PERFECT)
    assert threshold_metrics(Y, PERFECT, threshold)["f1"] == pytest.approx(1.0)


def test_choose_threshold_uses_only_the_scores_it_is_given():
    a = choose_threshold(Y, PERFECT)
    b = choose_threshold(Y.copy(), PERFECT.copy())
    assert a == b


def test_recall_at_precision_returns_the_best_recall_that_meets_the_floor():
    scores = np.array([0.9, 0.8, 0.7, 0.1, 0.6, 0.2, 0.3, 0.4])
    # thresholds 0.6, 0.4 and 0.3 give precision 0.25, 0.40 and 0.50 with recall 1/3, 2/3 and 1; 0.2 drops to 0.43
    recall, threshold = recall_at_precision(Y, scores, min_precision=0.45)
    assert recall == pytest.approx(1.0)
    assert threshold == pytest.approx(0.3)
    assert threshold_metrics(Y, scores, threshold)["precision"] >= 0.45


def test_recall_at_precision_is_zero_when_the_floor_cannot_be_met():
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.2, 0.8, 0.1, 0.1])  # positives score low
    recall, _ = recall_at_precision(Y, scores, min_precision=0.99)
    assert recall == 0.0


def test_confusion_matrix_text_is_white_on_dark_cells_and_black_on_light_cells():
    from src.evaluate import cell_text_color

    assert cell_text_color(56_883, 56_883) == "white"  # the big dark cell was unreadable in black
    assert cell_text_color(4, 56_883) == "black"
    assert cell_text_color(0, 0) == "black"  # an all-zero matrix must not divide by zero


def test_the_confusion_matrix_can_be_redrawn_from_saved_counts_without_scoring(tmp_path: Path):
    from src.evaluate import save_confusion_matrix_from_counts

    counts = {"tn": 56_883, "fp": 4, "fn": 25, "tp": 50}  # the test counts stored in model_card.json
    path = save_confusion_matrix_from_counts(counts, 0.9941, tmp_path / "cm.png")
    assert path.stat().st_size > 0


def test_report_figures_are_written(tmp_path: Path):
    pr_path = save_pr_curve(Y, PERFECT, tmp_path / "pr.png")
    cm_path = save_confusion_matrix(Y, PERFECT, 0.5, tmp_path / "cm.png")
    assert pr_path.stat().st_size > 0 and cm_path.stat().st_size > 0


AMOUNTS = np.array([10.0, 20.0, 30.0, 40.0, 100.0, 50.0, 200.0, 300.0])


def test_cost_at_threshold_charges_missed_fraud_amounts_and_one_review_per_flag():
    # Threshold 0.75 flags rows 4 (fraud, 100) and 6 (fraud, 200); fraud row 7 (300) is missed.
    cost = cost_at_threshold(Y, PERFECT, AMOUNTS, threshold=0.75, review_cost=5.0)
    assert cost["flagged"] == 2
    assert cost["fraud_amount_total"] == pytest.approx(600.0)
    assert cost["fraud_amount_caught"] == pytest.approx(300.0)
    assert cost["missed_fraud_amount"] == pytest.approx(300.0)
    assert cost["review_cost_total"] == pytest.approx(10.0)
    assert cost["total_cost"] == pytest.approx(310.0)


def test_cost_at_threshold_rejects_negative_amounts_or_review_cost():
    with pytest.raises(ValueError):
        cost_at_threshold(Y, PERFECT, -AMOUNTS, threshold=0.5, review_cost=1.0)
    with pytest.raises(ValueError):
        cost_at_threshold(Y, PERFECT, AMOUNTS, threshold=0.5, review_cost=-1.0)


def test_min_cost_threshold_flags_all_fraud_when_reviews_are_cheap_and_none_when_dear():
    cheap = min_cost_threshold(Y, PERFECT, AMOUNTS, review_cost=1.0)
    assert cheap["threshold"] == pytest.approx(0.7)  # flag exactly the three fraud rows
    assert cheap["total_cost"] == pytest.approx(3.0)
    dear = min_cost_threshold(Y, PERFECT, AMOUNTS, review_cost=1_000.0)
    assert dear["flagged"] == 0  # every review costs more than any fraud it could catch
    assert dear["total_cost"] == pytest.approx(600.0)


def test_main_scores_only_the_validation_partition(tmp_path: Path, artifact_dir: Path, learnable_split):
    import json

    output = tmp_path / "validation_operating_points.json"
    data = artifact_dir.parent / "creditcard.csv"
    assert main(["--data", str(data), "--artifacts", str(artifact_dir), "--output", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    _, validation, _ = learnable_split
    assert result["partition"] == "validation"
    assert result["rows"] == len(validation)
    assert result["fraud_cases"] == int(validation["Class"].sum())
    assert [row["min_precision"] for row in result["recall_at_precision"]] == [0.8, 0.9, 0.95]
    assert [row["review_cost"] for row in result["cost"]] == [1.0, 5.0, 25.0]
    assert all(row["chosen"]["threshold"] == result["threshold"] for row in result["cost"])
    thresholds = [row["threshold"] for row in result["threshold_sensitivity"]]
    assert result["threshold"] in thresholds and thresholds == sorted(thresholds)
    interval = result["bootstrap"]["selected_pr_auc"]
    assert interval["low"] <= interval["estimate"] <= interval["high"]
    assert set(result["bootstrap"]) == {"resamples", "seed", "selected_pr_auc", "baseline_pr_auc", "difference"}
    assert set(result["test_intervals_from_saved_counts"]) == {"precision", "recall"}


def test_wilson_interval_matches_a_worked_example_and_stays_inside_zero_and_one():
    low, high = wilson_interval(50, 75)
    assert low == pytest.approx(0.554, abs=1e-3) and high == pytest.approx(0.763, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson_interval(3, 0)


def test_bootstrap_pr_auc_is_reproducible_and_brackets_the_estimates():
    rng = np.random.default_rng(0)
    labels = (rng.random(400) < 0.1).astype(int)
    strong = labels + rng.normal(0, 0.6, 400)
    weak = labels + rng.normal(0, 1.5, 400)
    first = bootstrap_pr_auc(labels, strong, weak, resamples=200, seed=1)
    assert first == bootstrap_pr_auc(labels, strong, weak, resamples=200, seed=1)
    for key in ("selected_pr_auc", "baseline_pr_auc", "difference"):
        assert first[key]["low"] <= first[key]["estimate"] <= first[key]["high"]
    assert first["difference"]["estimate"] == pytest.approx(
        first["selected_pr_auc"]["estimate"] - first["baseline_pr_auc"]["estimate"]
    )
