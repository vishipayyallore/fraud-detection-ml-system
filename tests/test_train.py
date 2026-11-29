"""Tests for model training: imbalance handling, selection on validation, the threshold, artifacts and the CLI run."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.data_pipeline import FEATURE_COLUMNS, TARGET, prepare_features
from src.evaluate import choose_threshold, pr_auc
from src.train import (
    build_baseline,
    build_lightgbm,
    compute_scale_pos_weight,
    evaluate_final,
    load_artifacts,
    run_training,
    save_artifacts,
    select_model,
)

SMALL_GRID = [{"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 7}]


@pytest.fixture(scope="module")
def selection(learnable_split):
    train, validation, _ = learnable_split
    return select_model(train, validation, seed=42, grid=SMALL_GRID)


# --- imbalance handling ---------------------------------------------------------------------------------------------


def test_scale_pos_weight_is_negatives_over_positives():
    assert compute_scale_pos_weight(np.array([0] * 90 + [1] * 10)) == pytest.approx(9.0)


def test_scale_pos_weight_needs_at_least_one_positive():
    with pytest.raises(ValueError, match="positive"):
        compute_scale_pos_weight(np.zeros(10))


def test_class_skew_is_handled_by_weights_not_by_resampling(learnable_split, selection):
    train, _, _ = learnable_split
    y_train = train[TARGET].to_numpy()
    baseline = build_baseline(seed=42)
    assert baseline.named_steps["classify"].class_weight == "balanced"
    assert selection["scale_pos_weight"] == pytest.approx(compute_scale_pos_weight(y_train))
    boosted = build_lightgbm(selection["scale_pos_weight"], seed=42, **SMALL_GRID[0])
    assert boosted.named_steps["classify"].get_params()["scale_pos_weight"] == pytest.approx(selection["scale_pos_weight"])


def test_weight_power_softens_the_fraud_class_weight():
    full = build_lightgbm(100.0, seed=42).named_steps["classify"].get_params()["scale_pos_weight"]
    soft = build_lightgbm(100.0, seed=42, weight_power=0.5).named_steps["classify"].get_params()["scale_pos_weight"]
    assert full == pytest.approx(100.0)
    assert soft == pytest.approx(10.0)


def test_weight_power_must_not_be_negative():
    with pytest.raises(ValueError, match="weight_power"):
        build_lightgbm(100.0, weight_power=-0.1)


# --- model selection ------------------------------------------------------------------------------------------------


def test_results_show_how_many_validation_rows_share_the_top_score(learnable_split, selection):
    _, validation, _ = learnable_split
    table = selection["results"].set_index("model")
    assert "top_score_ties" in table.columns
    # the dummy prior scores every row identically; a learned model should not saturate on most of the data
    assert table.loc["dummy_prior", "top_score_ties"] == len(validation)
    assert table.loc["logistic_regression", "top_score_ties"] < len(validation) * 0.1


def test_the_chosen_parameters_are_recorded(selection):
    assert selection["params"] is None or isinstance(selection["params"], dict)
    if selection["best_name"].startswith("lightgbm"):
        assert selection["params"]["n_estimators"] == SMALL_GRID[0]["n_estimators"]


def test_candidates_include_a_dummy_floor_a_baseline_and_a_boosted_model(selection):
    names = set(selection["results"]["model"])
    assert {"dummy_prior", "logistic_regression", "lightgbm_1"} <= names


def test_the_best_model_has_the_highest_validation_pr_auc_among_real_models(selection):
    table = selection["results"]
    real = table[table["model"] != "dummy_prior"]
    assert selection["best_name"] == real.loc[real["validation_pr_auc"].idxmax(), "model"]


def test_learned_models_beat_the_dummy_floor_on_validation(selection):
    table = selection["results"].set_index("model")
    assert table.loc["logistic_regression", "validation_pr_auc"] > table.loc["dummy_prior", "validation_pr_auc"]
    assert table.loc["lightgbm_1", "validation_pr_auc"] > table.loc["dummy_prior", "validation_pr_auc"]


def test_the_threshold_is_chosen_on_validation_scores(learnable_split, selection):
    _, validation, _ = learnable_split
    scores = selection["model"].predict_proba(prepare_features(validation))[:, 1]
    assert selection["threshold"] == pytest.approx(choose_threshold(validation[TARGET].to_numpy(), scores))


def test_preprocessing_inside_the_chosen_model_is_fitted_on_the_training_rows_only(learnable_split, selection):
    train, _, _ = learnable_split
    scaler = selection["model"].named_steps["preprocess"].named_steps["scale"]
    assert np.allclose(scaler.mean_, prepare_features(train).to_numpy().mean(axis=0))


def test_selection_is_deterministic_for_a_fixed_seed(learnable_split):
    train, validation, _ = learnable_split
    first = select_model(train, validation, seed=42, grid=SMALL_GRID)["results"]
    second = select_model(train, validation, seed=42, grid=SMALL_GRID)["results"]
    assert first["validation_pr_auc"].tolist() == second["validation_pr_auc"].tolist()


def test_final_evaluation_reports_ranking_and_threshold_metrics(learnable_split, selection):
    _, _, test = learnable_split
    result = evaluate_final(selection["model"], selection["threshold"], test)
    scores = selection["model"].predict_proba(prepare_features(test))[:, 1]
    assert result["pr_auc"] == pytest.approx(pr_auc(test[TARGET].to_numpy(), scores))
    assert {"precision", "recall", "f1", "tp", "fp", "fn", "tn"} <= set(result)
    assert result["tp"] + result["fp"] + result["fn"] + result["tn"] == len(test)


# --- artifacts ------------------------------------------------------------------------------------------------------


def test_artifacts_round_trip_and_predict_identically(tmp_path: Path, learnable_split, selection):
    _, validation, _ = learnable_split
    card = {"model": selection["best_name"], "threshold": selection["threshold"], "features": FEATURE_COLUMNS}
    save_artifacts(selection["model"], card, tmp_path)

    model, loaded_card = load_artifacts(tmp_path)
    features = prepare_features(validation)
    assert np.array_equal(model.predict_proba(features), selection["model"].predict_proba(features))
    assert loaded_card["threshold"] == pytest.approx(selection["threshold"])


def test_loading_from_an_empty_folder_names_the_missing_artifact(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="model.joblib"):
        load_artifacts(tmp_path)


# --- the whole run --------------------------------------------------------------------------------------------------


def test_run_training_saves_the_report_figures_when_asked(tmp_path: Path, learnable_frame):
    data_path = tmp_path / "creditcard.csv"
    learnable_frame.to_csv(data_path, index=False)
    figures = tmp_path / "figures"

    run_training(data_path, tmp_path / "artifacts", seed=42, grid=SMALL_GRID, figures_dir=figures)

    for name in ("pr_curve_validation.png", "pr_curve_test.png", "confusion_matrix_test.png"):
        assert (figures / name).stat().st_size > 0


def test_run_training_writes_no_figures_unless_asked(tmp_path: Path, learnable_frame):
    data_path = tmp_path / "creditcard.csv"
    learnable_frame.to_csv(data_path, index=False)
    run_training(data_path, tmp_path / "artifacts", seed=42, grid=SMALL_GRID)
    assert not (tmp_path / "figures").exists()


def test_run_training_writes_artifacts_and_a_complete_model_card(tmp_path: Path, learnable_frame):
    data_path = tmp_path / "creditcard.csv"
    learnable_frame.to_csv(data_path, index=False)
    out = tmp_path / "artifacts"

    summary = run_training(data_path, out, seed=42, grid=SMALL_GRID)

    assert (out / "model.joblib").is_file() and (out / "model_card.json").is_file()
    card = json.loads((out / "model_card.json").read_text(encoding="utf-8"))
    for key in ("model", "threshold", "features", "seed", "data_sha256", "split", "validation", "test", "versions"):
        assert key in card
    assert card["features"] == FEATURE_COLUMNS
    assert card["split"]["test_rows"] + card["split"]["validation_rows"] + card["split"]["train_rows"] == len(learnable_frame)
    assert summary["test"]["pr_auc"] == pytest.approx(card["test"]["pr_auc"])
