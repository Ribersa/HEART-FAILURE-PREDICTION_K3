from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.schema import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build leakage-safe ColumnTransformer fitted strictly on training data."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    bin_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(NUMERIC_FEATURES)),
            ("cat", cat_pipe, list(CATEGORICAL_FEATURES)),
            ("bin", bin_pipe, list(BINARY_FEATURES)),
        ],
        remainder="drop",
    )


def get_candidate_models(random_state: int = 42) -> tuple[dict[str, Any], list[str]]:
    """Return candidate estimators and any optional libraries unavailable in this env."""
    models: dict[str, Any] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=random_state),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
    }
    skipped: list[str] = []

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=random_state,
        )
    except ImportError:
        skipped.append("XGBoost")

    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=random_state,
            verbose=-1,
        )
    except ImportError:
        skipped.append("LightGBM")

    return models, skipped


def select_threshold_oof(
    y_true: np.ndarray,
    oof_proba: np.ndarray,
    min_recall: float = 0.90,
) -> float:
    """Pick operating threshold on OOF probabilities achieving min_recall with max F1."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(oof_proba, dtype=float)
    grid = np.round(np.arange(0.10, 0.901, 0.01), 2)

    feasible: list[tuple[float, float, float]] = []
    fallback: list[tuple[float, float, float]] = []

    for thr in grid:
        preds = (p_arr >= thr).astype(int)
        rec = float(recall_score(y_arr, preds, zero_division=0))
        f1 = float(f1_score(y_arr, preds, zero_division=0))
        fallback.append((rec, f1, float(thr)))
        if rec >= min_recall:
            feasible.append((f1, float(thr), rec))

    if feasible:
        feasible.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return float(feasible[0][1])

    fallback.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return float(fallback[0][2])


def evaluate_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
    n_splits: int = 5,
    min_recall: float = 0.90,
) -> dict[str, Any]:
    """Evaluate all candidate pipelines via StratifiedKFold OOF predictions."""
    candidates, skipped = get_candidate_models(random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, Any]] = []

    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        oof_proba = cross_val_predict(
            pipe,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
        )[:, 1]
        oof_preds_default = (oof_proba >= 0.5).astype(int)
        thr = select_threshold_oof(y_train.to_numpy(), oof_proba, min_recall=min_recall)
        oof_preds_tuned = (oof_proba >= thr).astype(int)

        rows.append(
            {
                "model": name,
                "cv_roc_auc": round(float(roc_auc_score(y_train, oof_proba)), 4),
                "cv_recall_default": round(
                    float(recall_score(y_train, oof_preds_default, zero_division=0)), 4
                ),
                "cv_f1_default": round(
                    float(f1_score(y_train, oof_preds_default, zero_division=0)), 4
                ),
                "cv_accuracy_default": round(
                    float(accuracy_score(y_train, oof_preds_default)), 4
                ),
                "oof_threshold": thr,
                "oof_recall_tuned": round(
                    float(recall_score(y_train, oof_preds_tuned, zero_division=0)), 4
                ),
                "oof_precision_tuned": round(
                    float(precision_score(y_train, oof_preds_tuned, zero_division=0)), 4
                ),
                "oof_f1_tuned": round(
                    float(f1_score(y_train, oof_preds_tuned, zero_division=0)), 4
                ),
            }
        )

    rows.sort(key=lambda r: (r["cv_roc_auc"], r["oof_recall_tuned"]), reverse=True)
    winner = rows[0]
    best_name = winner["model"]

    return {
        "best_model_name": best_name,
        "best_estimator": candidates[best_name],
        "best_threshold": float(winner["oof_threshold"]),
        "cv_leaderboard": rows,
        "skipped_models": skipped,
    }


def _map_transformed_name_to_raw(transformed_name: str) -> str:
    clean = transformed_name.split("__", 1)[-1]
    for raw in RAW_FEATURES:
        if clean == raw or clean.startswith(f"{raw}_"):
            return raw
    raise ValueError(f"Tidak dapat memetakan fitur tertransformasi: {transformed_name}")


def extract_raw_feature_importance(
    fitted_pipeline: Pipeline,
    X_ref: pd.DataFrame,
    y_ref: pd.Series,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Aggregate model feature importances back to the 11 raw clinical features."""
    model = fitted_pipeline.named_steps["model"]
    prep = fitted_pipeline.named_steps["prep"]
    totals: dict[str, float] = {feat: 0.0 for feat in RAW_FEATURES}

    if hasattr(model, "feature_importances_"):
        weights = np.abs(np.asarray(model.feature_importances_, dtype=float))
        for feat_name, weight in zip(prep.get_feature_names_out(), weights):
            totals[_map_transformed_name_to_raw(str(feat_name))] += float(weight)
    elif hasattr(model, "coef_"):
        weights = np.abs(np.asarray(model.coef_, dtype=float).ravel())
        for feat_name, weight in zip(prep.get_feature_names_out(), weights):
            totals[_map_transformed_name_to_raw(str(feat_name))] += float(weight)
    else:
        perm = permutation_importance(
            fitted_pipeline,
            X_ref,
            y_ref,
            scoring="roc_auc",
            n_repeats=10,
            random_state=random_state,
        )
        for feat_name, weight in zip(RAW_FEATURES, perm.importances_mean):
            totals[feat_name] = max(0.0, float(weight))

    weight_sum = sum(totals.values())
    normalized = [
        {
            "feature": feat,
            "importance": float(val / weight_sum)
            if weight_sum > 0
            else float(1.0 / len(RAW_FEATURES)),
        }
        for feat, val in totals.items()
    ]
    normalized.sort(key=lambda item: item["importance"], reverse=True)
    return normalized
