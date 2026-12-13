import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.pipeline import (
    build_preprocessor,
    evaluate_candidates,
    extract_raw_feature_importance,
    select_threshold_oof,
)
from src.schema import RAW_FEATURES, TARGET_COL, replace_invalid_zeros


def _load_sample_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = replace_invalid_zeros(pd.read_csv("heart.csv"))
    X = df[list(RAW_FEATURES)]
    y = df[TARGET_COL]
    return X.iloc[:200].copy(), X.iloc[200:260].copy(), y.iloc[:200].copy(), y.iloc[200:260].copy()


def test_preprocessor_has_zero_test_leakage() -> None:
    X_train, X_test, y_train, _ = _load_sample_split()
    X_test_poisoned = X_test.copy()
    X_test_poisoned["Cholesterol"] = 99999.0
    X_test_poisoned["RestingBP"] = 99999.0

    prep_a = build_preprocessor().fit(X_train, y_train)
    prep_b = build_preprocessor().fit(X_train, y_train)
    _ = prep_b.transform(X_test_poisoned)

    num_a = prep_a.named_transformers_["num"]
    num_b = prep_b.named_transformers_["num"]
    np.testing.assert_array_equal(
        num_a.named_steps["imputer"].statistics_,
        num_b.named_steps["imputer"].statistics_,
    )
    np.testing.assert_array_equal(
        num_a.named_steps["scaler"].center_,
        num_b.named_steps["scaler"].center_,
    )
    np.testing.assert_array_equal(
        num_a.named_steps["scaler"].scale_,
        num_b.named_steps["scaler"].scale_,
    )


def test_preprocessor_handles_single_row_with_missing_lab_values() -> None:
    X_train, _, y_train, _ = _load_sample_split()
    prep = build_preprocessor().fit(X_train, y_train)
    row = X_train.iloc[[0]].copy()
    row["Cholesterol"] = np.nan
    row["RestingBP"] = np.nan

    transformed = prep.transform(row)
    assert transformed.shape[0] == 1
    assert not np.isnan(transformed).any()


def test_select_threshold_oof_meets_min_recall_and_is_deterministic() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    oof_proba = np.array([0.10, 0.20, 0.25, 0.35, 0.42, 0.38, 0.55, 0.70, 0.80, 0.90])

    t1 = select_threshold_oof(y_true, oof_proba, min_recall=0.90)
    t2 = select_threshold_oof(y_true, oof_proba, min_recall=0.90)
    assert t1 == t2
    preds = (oof_proba >= t1).astype(int)
    recall = (preds[y_true == 1] == 1).mean()
    assert recall >= 0.90


@pytest.mark.parametrize(
    "estimator",
    [
        RandomForestClassifier(n_estimators=20, random_state=42),
        LogisticRegression(max_iter=500, random_state=42),
        HistGradientBoostingClassifier(max_iter=20, random_state=42),
    ],
)
def test_extract_raw_feature_importance_returns_all_11_features(estimator: object) -> None:
    X_train, _, y_train, _ = _load_sample_split()
    pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
    pipe.fit(X_train, y_train)

    importances = extract_raw_feature_importance(pipe, X_train, y_train, random_state=42)
    assert len(importances) == len(RAW_FEATURES)
    assert {item["feature"] for item in importances} == set(RAW_FEATURES)
    assert sum(item["importance"] for item in importances) == pytest.approx(1.0, abs=1e-6)


def test_evaluate_candidates_returns_sorted_leaderboard_and_winner() -> None:
    X_train, _, y_train, _ = _load_sample_split()
    result = evaluate_candidates(X_train, y_train, random_state=42, n_splits=3, min_recall=0.90)

    assert result["best_model_name"] in {row["model"] for row in result["cv_leaderboard"]}
    assert 0.10 <= result["best_threshold"] <= 0.90
    aucs = [row["cv_roc_auc"] for row in result["cv_leaderboard"]]
    assert aucs == sorted(aucs, reverse=True)
