from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.pipeline import (
    build_preprocessor,
    evaluate_candidates,
    extract_raw_feature_importance,
)
from src.schema import (
    RAW_FEATURES,
    TARGET_COL,
    ZERO_AS_MISSING_COLS,
    replace_invalid_zeros,
)


def _compute_metrics(y_true: pd.Series, proba: Any, threshold: float) -> dict[str, Any]:
    preds = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "fn": int(cm[1, 0]),
        "fp": int(cm[0, 1]),
        "tn": int(cm[0, 0]),
        "tp": int(cm[1, 1]),
    }


def run_training(
    data_path: Path = Path("heart.csv"),
    artifact_dir: Path = Path("artifacts"),
    random_state: int = 42,
    min_recall: float = 0.90,
) -> dict[str, Any]:
    """Train clean pipeline, tune threshold via OOF CV, evaluate once on locked test set."""
    df = replace_invalid_zeros(pd.read_csv(data_path))
    X = df[list(RAW_FEATURES)]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y,
    )

    cv_result = evaluate_candidates(
        X_train,
        y_train,
        random_state=random_state,
        n_splits=5,
        min_recall=min_recall,
    )

    final_pipeline = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", cv_result["best_estimator"]),
        ]
    )
    final_pipeline.fit(X_train, y_train)

    test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    test_default = _compute_metrics(y_test, test_proba, threshold=0.50)
    test_tuned = _compute_metrics(y_test, test_proba, threshold=cv_result["best_threshold"])

    feature_importance = extract_raw_feature_importance(
        final_pipeline,
        X_train,
        y_train,
        random_state=random_state,
    )
    training_medians = {
        col: round(float(X_train[col].median()), 2) for col in ZERO_AS_MISSING_COLS
    }
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": random_state,
        "min_recall_target": min_recall,
        "skipped_models": cv_result["skipped_models"],
    }

    bundle = {
        "pipeline": final_pipeline,
        "threshold": cv_result["best_threshold"],
        "model_name": cv_result["best_model_name"],
        "test_metrics": {
            "default_0_5": test_default,
            "tuned_oof": test_tuned,
        },
        "cv_leaderboard": cv_result["cv_leaderboard"],
        "feature_importance": feature_importance,
        "training_medians": training_medians,
        "metadata": metadata,
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_dir / "model_bundle.joblib")

    summary = {key: val for key, val in bundle.items() if key != "pipeline"}
    with (artifact_dir / "metrics_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary


def main() -> None:
    summary = run_training()
    print(f"Model terpilih : {summary['model_name']}")
    print(f"Threshold OOF  : {summary['threshold']:.2f}")
    if summary["metadata"]["skipped_models"]:
        print(f"Kandidat dilewati: {', '.join(summary['metadata']['skipped_models'])}")
    print("\nLeaderboard 5-Fold CV (X_train):")
    print(pd.DataFrame(summary["cv_leaderboard"]).to_string(index=False))
    print("\nEvaluasi Test Set Terkunci (n=184):")
    print("Default (0.50):", summary["test_metrics"]["default_0_5"])
    print("Tuned (OOF)   :", summary["test_metrics"]["tuned_oof"])


if __name__ == "__main__":
    main()
