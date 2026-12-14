import numpy as np
import pandas as pd
import pytest

from src.schema import (
    RAW_FEATURES,
    replace_invalid_zeros,
    validate_blood_pressure,
    validate_patient_input,
)


def _valid_record() -> dict:
    return {
        "Age": 54,
        "Sex": "M",
        "ChestPainType": "ASY",
        "RestingBP": 130,
        "Cholesterol": 230,
        "FastingBS": 0,
        "RestingECG": "Normal",
        "MaxHR": 140,
        "ExerciseAngina": "N",
        "Oldpeak": 1.2,
        "ST_Slope": "Flat",
    }


def test_replace_invalid_zeros_only_targets_bp_and_cholesterol() -> None:
    df = pd.DataFrame(
        {
            "RestingBP": [0, 120],
            "Cholesterol": [0, 210],
            "Oldpeak": [0.0, 1.5],
            "FastingBS": [0, 1],
        }
    )
    cleaned = replace_invalid_zeros(df)

    assert df.loc[0, "RestingBP"] == 0
    assert pd.isna(cleaned.loc[0, "RestingBP"])
    assert pd.isna(cleaned.loc[0, "Cholesterol"])
    assert cleaned.loc[0, "Oldpeak"] == 0.0
    assert cleaned.loc[0, "FastingBS"] == 0


def test_validate_patient_input_returns_ordered_single_row_dataframe() -> None:
    record = _valid_record()
    record["Oldpeak"] = -2.6
    df = validate_patient_input(record)

    assert list(df.columns) == list(RAW_FEATURES)
    assert df.shape == (1, 11)
    assert df.loc[0, "Oldpeak"] == pytest.approx(-2.6)


def test_validate_patient_input_allows_missing_bp_and_cholesterol() -> None:
    record = _valid_record()
    record["RestingBP"] = None
    record["Cholesterol"] = None
    df = validate_patient_input(record)

    assert pd.isna(df.loc[0, "RestingBP"])
    assert pd.isna(df.loc[0, "Cholesterol"])


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("Age", 10),
        ("Age", 125),
        ("RestingBP", 0),
        ("Cholesterol", 0),
        ("MaxHR", 300),
        ("Oldpeak", 9.0),
        ("FastingBS", 2),
        ("Sex", "X"),
        ("ChestPainType", "UNKNOWN"),
        ("ST_Slope", "Steep"),
    ],
)
def test_validate_patient_input_rejects_invalid_values(field: str, bad_value: object) -> None:
    record = _valid_record()
    record[field] = bad_value
    with pytest.raises(ValueError, match=field):
        validate_patient_input(record)


def test_validate_patient_input_rejects_missing_required_key() -> None:
    record = _valid_record()
    del record["MaxHR"]
    with pytest.raises(ValueError, match="MaxHR"):
        validate_patient_input(record)


def test_validate_blood_pressure_accepts_valid_pair() -> None:
    validate_blood_pressure(130, 85)


def test_validate_blood_pressure_accepts_both_empty() -> None:
    validate_blood_pressure(None, None)


def test_validate_blood_pressure_rejects_partial_pair() -> None:
    with pytest.raises(ValueError, match="Diastolik"):
        validate_blood_pressure(130, None)
    with pytest.raises(ValueError, match="Sistolik"):
        validate_blood_pressure(None, 85)


def test_validate_blood_pressure_rejects_systolic_not_above_diastolic() -> None:
    with pytest.raises(ValueError, match="Sistolik"):
        validate_blood_pressure(85, 110)
    with pytest.raises(ValueError, match="Sistolik"):
        validate_blood_pressure(90, 90)


@pytest.mark.parametrize(
    ("systolic", "diastolic", "field"),
    [
        (59, 40, "Sistolik"),
        (251, 90, "Sistolik"),
        (130, 39, "Diastolik"),
        (130, 141, "Diastolik"),
    ],
)
def test_validate_blood_pressure_rejects_out_of_range(
    systolic: float, diastolic: float, field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        validate_blood_pressure(systolic, diastolic)
