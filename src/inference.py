from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.schema import NULLABLE_NUMERIC_FEATURES, validate_patient_input

REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "pipeline",
    "threshold",
    "model_name",
    "test_metrics",
    "cv_leaderboard",
    "feature_importance",
    "training_medians",
    "metadata",
)


def load_bundle(bundle_path: Path | str) -> dict[str, Any]:
    """Load serialized model bundle and verify required contract keys."""
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Artefak model tidak ditemukan di '{path}'. Jalankan 'python train.py' terlebih dahulu."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise ValueError("Format artefak model tidak valid: harus berupa dictionary.")
    missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
    if missing:
        raise ValueError(f"Artefak model tidak lengkap, kunci hilang: {', '.join(missing)}")
    return bundle


def classify_risk(
    probability: float,
    threshold: float,
    borderline_margin: float = 0.15,
) -> dict[str, Any]:
    """Map predicted probability and operating threshold to 3 clinical risk bands."""
    prob = float(probability)
    thr = float(threshold)
    borderline_floor = max(0.0, round(thr - borderline_margin, 4))

    if prob >= thr:
        band = "Risiko Tinggi"
        pred = 1
    elif prob >= borderline_floor:
        band = "Perlu Pemantauan"
        pred = 0
    else:
        band = "Risiko Rendah"
        pred = 0

    return {
        "probability": prob,
        "threshold": thr,
        "prediction": pred,
        "risk_band": band,
        "borderline_floor": borderline_floor,
    }


def predict_patient(bundle: dict[str, Any], raw_input: dict[str, Any]) -> dict[str, Any]:
    """Validate patient data, run pipeline inference, and return structured clinical output."""
    input_df = validate_patient_input(raw_input)
    imputed_fields = [
        col for col in NULLABLE_NUMERIC_FEATURES if input_df[col].isna().iloc[0]
    ]
    proba = float(bundle["pipeline"].predict_proba(input_df)[0, 1])
    risk = classify_risk(probability=proba, threshold=float(bundle["threshold"]))
    top_factors = list(bundle["feature_importance"][:5])

    return {
        **risk,
        "imputed_fields": sorted(imputed_fields),
        "top_factors": top_factors,
    }
