from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.inference import classify_risk, load_bundle, predict_patient
from src.pipeline import build_preprocessor, extract_raw_feature_importance
from src.schema import RAW_FEATURES, TARGET_COL, replace_invalid_zeros


def _build_dummy_bundle(tmp_path: Path) -> Path:
    df = replace_invalid_zeros(pd.read_csv("heart.csv")).iloc[:160]
    X = df[list(RAW_FEATURES)]
    y = df[TARGET_COL]
    pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(X, y)

    bundle = {
        "pipeline": pipe,
        "threshold": 0.40,
        "model_name": "LogisticRegression",
        "test_metrics": {"recall_tuned": 0.91, "roc_auc": 0.90},
        "cv_leaderboard": [{"model": "LogisticRegression", "cv_roc_auc": 0.90}],
        "feature_importance": extract_raw_feature_importance(pipe, X, y),
        "training_medians": {
            "RestingBP": float(X["RestingBP"].median()),
            "Cholesterol": float(X["Cholesterol"].median()),
        },
        "metadata": {"random_state": 42},
    }
    path = tmp_path / "model_bundle.joblib"
    joblib.dump(bundle, path)
    return path


def test_classify_risk_three_bands() -> None:
    high = classify_risk(probability=0.55, threshold=0.40)
    mid = classify_risk(probability=0.30, threshold=0.40)
    low = classify_risk(probability=0.10, threshold=0.40)

    assert high["risk_band"] == "Risiko Tinggi"
    assert high["prediction"] == 1
    assert mid["risk_band"] == "Perlu Pemantauan"
    assert mid["prediction"] == 0
    assert low["risk_band"] == "Risiko Rendah"
    assert low["prediction"] == 0


def test_load_bundle_missing_file_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_bundle(tmp_path / "missing.joblib")


def test_predict_patient_handles_missing_lab_fields_and_reports_imputation(tmp_path: Path) -> None:
    bundle = load_bundle(_build_dummy_bundle(tmp_path))
    raw_input = {
        "Age": 60,
        "Sex": "M",
        "ChestPainType": "ASY",
        "RestingBP": None,
        "Cholesterol": None,
        "FastingBS": 1,
        "RestingECG": "ST",
        "MaxHR": 115,
        "ExerciseAngina": "Y",
        "Oldpeak": 2.0,
        "ST_Slope": "Flat",
    }
    result = predict_patient(bundle, raw_input)

    assert 0.0 <= result["probability"] <= 1.0
    assert set(result["imputed_fields"]) == {"RestingBP", "Cholesterol"}
    assert len(result["top_factors"]) == 5
