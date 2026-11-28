"""Model fitting, selection on the validation partition, threshold choice and artifact export.

Class skew is handled by class weights (balanced logistic regression, LightGBM `scale_pos_weight`) and by tuning the
decision threshold on validation scores, never by oversampling (handout, phase 2). The test partition is scored once per run,
after the model and threshold are fixed. Run it with `uv run python -m src.train`.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_pipeline import (
    FEATURE_COLUMNS,
    TARGET,
    build_preprocessor,
    chronological_split,
    file_sha256,
    load_raw,
    prepare_features,
)
from src.evaluate import choose_threshold, pr_auc, save_confusion_matrix, save_pr_curve, threshold_metrics

MODEL_FILENAME = "model.joblib"
CARD_FILENAME = "model_card.json"
# A small manual grid, scored on the chronological validation partition. Cross-validation would mix time order.
# `weight_power` sets how much of the full class ratio the fraud class gets: 1.0 is full balancing, 0.5 its square root.
# A first run showed full balancing (a weight near 474) saturating some candidates' probabilities at exactly 1.0, so the
# weight strength is tuned here too. The choice is made on validation scores only.
DEFAULT_GRID: list[dict[str, Any]] = [
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "weight_power": 0.5},
    {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 40, "weight_power": 1.0},
    {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 40, "weight_power": 0.5},
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "weight_power": 0.25},
]


def compute_scale_pos_weight(y_train: Any) -> float:
    """Negatives over positives in the training labels: the class weight LightGBM uses for the fraud class."""
    labels = np.asarray(y_train).astype(int)
    positives = int((labels == 1).sum())
    if positives == 0:
        raise ValueError("the training labels hold no positive (fraud) rows")
    return float((labels == 0).sum() / positives)


def build_baseline(seed: int = 42) -> Pipeline:
    """The interpretable baseline: class-weighted logistic regression on the standardised features."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("classify", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ]
    )


def build_lightgbm(scale_pos_weight: float, seed: int = 42, weight_power: float = 1.0, **params: Any) -> Pipeline:
    """Gradient-boosted trees with a fraud-class weight of `scale_pos_weight ** weight_power`.

    One thread and `deterministic` keep a fixed seed reproducible.
    """
    if weight_power < 0:
        raise ValueError("weight_power must not be negative")
    classifier = LGBMClassifier(
        objective="binary",
        scale_pos_weight=scale_pos_weight**weight_power,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=1,
        verbose=-1,
        **params,
    )
    return Pipeline([("preprocess", build_preprocessor()), ("classify", classifier)])


def _dummy(seed: int) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("classify", DummyClassifier(strategy="prior"))])


def select_model(
    train: pd.DataFrame, validation: pd.DataFrame, seed: int = 42, grid: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Fit every candidate on the training partition, rank them on validation PR-AUC, and tune the threshold there.

    The dummy prior is only a floor and is never selected. The test partition is not an argument, so it cannot
    influence the choice.
    """
    grid = DEFAULT_GRID if grid is None else grid
    x_train, y_train = prepare_features(train), train[TARGET].to_numpy()
    x_validation, y_validation = prepare_features(validation), validation[TARGET].to_numpy()
    weight = compute_scale_pos_weight(y_train)

    candidates: dict[str, Pipeline] = {"dummy_prior": _dummy(seed), "logistic_regression": build_baseline(seed)}
    candidate_params: dict[str, dict[str, Any] | None] = {"dummy_prior": None, "logistic_regression": None}
    for number, params in enumerate(grid, start=1):
        candidates[f"lightgbm_{number}"] = build_lightgbm(weight, seed, **params)
        candidate_params[f"lightgbm_{number}"] = dict(params)

    rows, scores = [], {}
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        scores[name] = model.predict_proba(x_validation)[:, 1]
        # Rows sharing the top score are ties that cap PR-AUC; a candidate that saturates at 1.0 shows up here.
        top_ties = int((scores[name] == scores[name].max()).sum())
        rows.append({"model": name, "validation_pr_auc": pr_auc(y_validation, scores[name]), "top_score_ties": top_ties})
    results = pd.DataFrame(rows)

    real = results[results["model"] != "dummy_prior"]
    best_name = str(real.loc[real["validation_pr_auc"].idxmax(), "model"])
    threshold = choose_threshold(y_validation, scores[best_name])
    at_threshold = threshold_metrics(y_validation, scores[best_name], threshold)
    return {
        "results": results,
        "best_name": best_name,
        "model": candidates[best_name],
        "params": candidate_params[best_name],
        "threshold": threshold,
        "scale_pos_weight": weight,
        "validation": {"pr_auc": float(real["validation_pr_auc"].max()), **at_threshold},
    }


def evaluate_final(model: Pipeline, threshold: float, test: pd.DataFrame) -> dict[str, float | int]:
    """Score the test partition with the fixed model and threshold, after selection is finished.

    Every training run calls this, so the partition is scored once per run; selection never sees the result.
    """
    scores = model.predict_proba(prepare_features(test))[:, 1]
    labels = test[TARGET].to_numpy()
    return {"pr_auc": pr_auc(labels, scores), **threshold_metrics(labels, scores, threshold)}


def save_artifacts(model: Pipeline, card: dict[str, Any], directory: str | Path) -> None:
    """Write the fitted pipeline (preprocessing and model together) and its model card."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target / MODEL_FILENAME)
    (target / CARD_FILENAME).write_text(json.dumps(card, indent=2), encoding="utf-8")


def load_artifacts(directory: str | Path) -> tuple[Pipeline, dict[str, Any]]:
    """Load the pipeline and card. Only load files this project wrote: joblib files can run code when opened."""
    source = Path(directory)
    for name in (MODEL_FILENAME, CARD_FILENAME):
        if not (source / name).is_file():
            raise FileNotFoundError(f"{name} not found in {source}; run `uv run python -m src.train` first")
    return joblib.load(source / MODEL_FILENAME), json.loads((source / CARD_FILENAME).read_text(encoding="utf-8"))


def _versions() -> dict[str, str]:
    packages = ("scikit-learn", "lightgbm", "pandas", "numpy")
    return {"python": sys.version.split()[0], **{name: metadata.version(name) for name in packages}}


def _save_report_figures(
    model: Pipeline, threshold: float, validation: pd.DataFrame, test: pd.DataFrame, directory: Path
) -> None:
    """PR curves (validation and test) and the test confusion matrix, from the already fixed model and threshold."""
    validation_scores = model.predict_proba(prepare_features(validation))[:, 1]
    test_scores = model.predict_proba(prepare_features(test))[:, 1]
    save_pr_curve(validation[TARGET], validation_scores, directory / "pr_curve_validation.png", label="validation")
    save_pr_curve(test[TARGET], test_scores, directory / "pr_curve_test.png", label="test")
    save_confusion_matrix(test[TARGET], test_scores, threshold, directory / "confusion_matrix_test.png")


def run_training(
    data_path: str | Path,
    out_dir: str | Path,
    seed: int = 42,
    grid: list[dict[str, Any]] | None = None,
    figures_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load, split by time, select on validation, score the test partition (once per run), and save the artifacts.

    With `figures_dir`, also writes the report figures from the same fixed model, so no later step has to score the
    test partition again.
    """
    frame = load_raw(data_path)
    train, validation, test, split = chronological_split(frame)
    selection = select_model(train, validation, seed=seed, grid=grid)
    test_metrics = evaluate_final(selection["model"], selection["threshold"], test)
    if figures_dir is not None:
        _save_report_figures(selection["model"], selection["threshold"], validation, test, Path(figures_dir))
    card = {
        "model": selection["best_name"],
        "threshold": selection["threshold"],
        "features": FEATURE_COLUMNS,
        "seed": seed,
        "data_sha256": file_sha256(data_path),
        "split": split,
        "class_weight_ratio": selection["scale_pos_weight"],
        "params": selection["params"],
        "candidates": selection["results"].to_dict("records"),
        "validation": selection["validation"],
        "test": test_metrics,
        "versions": _versions(),
    }
    save_artifacts(selection["model"], card, out_dir)
    return {**selection, "test": test_metrics, "card": card}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train, select and export the fraud model.")
    parser.add_argument("--data", default="data/creditcard.csv")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figures", default=None, help="folder for the report figures (PR curves, confusion matrix)")
    args = parser.parse_args(argv)
    summary = run_training(args.data, args.out, seed=args.seed, figures_dir=args.figures)
    print(summary["results"].to_string(index=False))
    print(f"selected: {summary['best_name']} | threshold {summary['threshold']:.6f} | seed {args.seed}")
    for part in ("validation", "test"):
        shown = {key: round(value, 4) if isinstance(value, float) else value for key, value in summary[part].items()}
        print(f"{part}: {shown}")
    print(f"artifacts written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
