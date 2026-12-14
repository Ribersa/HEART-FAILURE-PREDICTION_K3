from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TARGET_COL = "HeartDisease"
NUMERIC_FEATURES: tuple[str, ...] = (
    "Age",
    "RestingBP",
    "Cholesterol",
    "MaxHR",
    "Oldpeak",
)
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope",
)
BINARY_FEATURES: tuple[str, ...] = ("FastingBS",)
RAW_FEATURES: tuple[str, ...] = (
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
)
ZERO_AS_MISSING_COLS: tuple[str, ...] = ("RestingBP", "Cholesterol")
NULLABLE_NUMERIC_FEATURES: frozenset[str] = frozenset(ZERO_AS_MISSING_COLS)

VALID_CATEGORIES: dict[str, tuple[str, ...]] = {
    "Sex": ("M", "F"),
    "ChestPainType": ("TA", "ATA", "NAP", "ASY"),
    "RestingECG": ("Normal", "ST", "LVH"),
    "ExerciseAngina": ("Y", "N"),
    "ST_Slope": ("Up", "Flat", "Down"),
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "Age": (18.0, 110.0),
    "RestingBP": (60.0, 250.0),
    "Cholesterol": (80.0, 650.0),
    "MaxHR": (50.0, 230.0),
    "Oldpeak": (-3.0, 7.0),
}
DIASTOLIC_BOUNDS: tuple[float, float] = (40.0, 140.0)


def validate_blood_pressure(
    systolic: float | None,
    diastolic: float | None,
) -> None:
    """Validate the systolic/diastolic pair collected by the UI.

    ``RestingBP`` in the training data is systolic blood pressure; the
    diastolic component exists only at input time and never reaches the
    model. Both values must be present together or both absent.
    """
    low_s, high_s = NUMERIC_BOUNDS["RestingBP"]
    low_d, high_d = DIASTOLIC_BOUNDS
    if systolic is None and diastolic is None:
        return
    if systolic is None:
        raise ValueError(
            "Tekanan darah Sistolik harus diisi bila Diastolik terisi."
        )
    if diastolic is None:
        raise ValueError(
            "Tekanan darah Diastolik harus diisi bila Sistolik terisi."
        )
    if isinstance(systolic, bool) or not isinstance(
        systolic, (int, float, np.number)
    ):
        raise ValueError("Tekanan darah Sistolik harus berupa angka.")
    if isinstance(diastolic, bool) or not isinstance(
        diastolic, (int, float, np.number)
    ):
        raise ValueError("Tekanan darah Diastolik harus berupa angka.")
    if not (low_s <= float(systolic) <= high_s):
        raise ValueError(
            f"Tekanan darah Sistolik harus berada di rentang {low_s:g} sampai {high_s:g}."
        )
    if not (low_d <= float(diastolic) <= high_d):
        raise ValueError(
            f"Tekanan darah Diastolik harus berada di rentang {low_d:g} sampai {high_d:g}."
        )
    if float(systolic) <= float(diastolic):
        raise ValueError(
            "Tekanan darah Sistolik harus lebih besar dari diastolik."
        )


def replace_invalid_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physiologically impossible 0 values in BP and Cholesterol with NaN."""
    cleaned = df.copy()
    for col in ZERO_AS_MISSING_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace(0, np.nan)
    return cleaned


def validate_patient_input(record: dict[str, Any]) -> pd.DataFrame:
    """Validate raw 11-feature patient dictionary and return an ordered 1-row DataFrame."""
    missing_keys = [col for col in RAW_FEATURES if col not in record]
    if missing_keys:
        raise ValueError(f"Kolom wajib tidak lengkap: {', '.join(missing_keys)}")

    normalized: dict[str, Any] = {}
    errors: list[str] = []

    for col in NUMERIC_FEATURES:
        val = record[col]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            if col in NULLABLE_NUMERIC_FEATURES:
                normalized[col] = np.nan
                continue
            errors.append(f"{col} tidak boleh kosong.")
            continue

        if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
            errors.append(f"{col} harus berupa angka.")
            continue

        num_val = float(val)
        low, high = NUMERIC_BOUNDS[col]
        if not (low <= num_val <= high):
            errors.append(f"{col} harus berada di rentang {low:g} sampai {high:g}.")
            continue
        normalized[col] = num_val

    for col in BINARY_FEATURES:
        val = record[col]
        if isinstance(val, bool) or val not in (0, 1):
            errors.append(f"{col} harus bernilai 0 atau 1.")
        else:
            normalized[col] = int(val)

    for col in CATEGORICAL_FEATURES:
        val = record[col]
        allowed = VALID_CATEGORIES[col]
        if val not in allowed:
            errors.append(f"{col} harus salah satu dari {', '.join(allowed)}.")
        else:
            normalized[col] = str(val)

    if errors:
        raise ValueError(" ".join(errors))

    return pd.DataFrame([{col: normalized[col] for col in RAW_FEATURES}])
