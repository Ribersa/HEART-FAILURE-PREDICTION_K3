# Heart Failure Prediction Streamlit MVP Implementation Plan

> **For agentic workers:** Ikuti aturan kerja di `agent.md`. Saat mengeksekusi rencana ini, aktifkan skill `Ponytail (full)` dan `Caveman` (untuk respons chat saja, bukan untuk isi file kode/dokumen/commit), serta jalankan `AntiSlop` dalam mode `DURING`. Gunakan sintaks checkbox (`- [ ]`) untuk melacak progres langkah demi langkah.

**Goal:** Membangun MVP Web App Skrining Risiko Penyakit Jantung berbasis Streamlit dengan pipeline ML bebas data leakage, kalibrasi threshold berbasis Out-Of-Fold (OOF), pengujian otomatis penuh, dan UI klinis berbahasa Indonesia yang lolos AntiSlop Delivery Gate.

**Architecture:** Pisahkan tanggung jawab ke modul `src/` yang tipis dan deterministik: `src/schema.py` sebagai sumber kebenaran tunggal untuk 11 fitur klinis, `src/pipeline.py` untuk preprocessing dan evaluasi CV bebas leakage, `src/inference.py` untuk pemuatan artefak dan klasifikasi risiko, `train.py` sebagai CLI offline training, serta `app.py` sebagai antarmuka Streamlit. Script eksperimen lama (`data_preparation.py`, `modeling.py`, `riset_model.py`) dibiarkan utuh di root repository sebagai arsip.

**Tech Stack:** Python 3.14 (`.venv`), pandas, NumPy, scikit-learn, XGBoost, LightGBM, joblib, Matplotlib, Streamlit, pytest.

**Spec:** `agent.md` (tata kelola proyek & skill) dan `DESIGN.md` (arah desain visual AntiSlop R-37, disusun sebelum Task 6).

## Global Constraints

- Prinsip kode wajib: KISS, DRY, YAGNI, SOLID.
- Zero data leakage: seluruh transformasi *stateful* (imputasi, encoding, scaling, pemilihan model, pemilihan threshold) hanya boleh di-fit pada `X_train` (`random_state=42`, split 80:20 stratified).
- `X_test` terkunci (n=184) dan hanya dievaluasi satu kali pada pipeline dan threshold final.
- Kriteria pemenang model: `cv_roc_auc` tertinggi pada 5-fold stratified CV di `X_train` (tie-break: `oof_recall` tertinggi).
- Kriteria threshold keputusan: OOF probability pada `X_train`, syarat `recall >= 0.90`, maksimalkan `F1` (tie-break: threshold tertinggi).
- Pita risiko UI: `Risiko Tinggi` (`p >= threshold`), `Perlu Pemantauan` (`max(0.0, threshold - 0.15) <= p < threshold`), `Risiko Rendah` (`p < max(0.0, threshold - 0.15)`).
- UI klinis berbahasa Indonesia, tema terang, lolos WCAG AA (4.5:1 teks normal, 3:1 elemen non-teks), tanpa emoji dekoratif, tanpa em dash (`—`), tanpa klaim atau statistik palsu, dan mencakup empty/loading/error states.
- Script riset lama (`data_preparation.py`, `modeling.py`, `riset_model.py`) tidak dimodifikasi.
- Semua perintah dijalankan dari root repository `c:\Users\deswi\Downloads\Machine_learn\HEART-FAILURE-PREDICTION_K3` menggunakan PowerShell.

---

## File Structure

| Path | Aksi | Tanggung Jawab |
|---|---|---|
| `agent.md` | Ada | Aturan kerja agen, prinsip rekayasa, dan matriks aktivasi skill. |
| `plan.md` | Ada | Dokumen rencana implementasi ini. |
| `DESIGN.md` | Create (sebelum Task 6) | Arah desain klinis AntiSlop R-37, palet WCAG AA, dial liveliness, dan alasan desain. |
| `requirements.txt` | Modify | Dependensi runtime ML, Streamlit, joblib, dan pytest. |
| `.gitignore` | Modify | Abaikan `artifacts/*.joblib` dan `.pytest_cache/`. |
| `.streamlit/config.toml` | Create | Konfigurasi tema terang klinis Streamlit. |
| `src/__init__.py` | Create | Penanda package `src`. |
| `src/schema.py` | Create | Definisi 11 fitur mentah, kategori valid, rentang klinis, `replace_invalid_zeros`, `validate_patient_input`. |
| `src/pipeline.py` | Create | `ColumnTransformer`, kandidat model, 5-fold CV, `select_threshold_oof`, ekstraksi feature importance mentah. |
| `src/inference.py` | Create | Loader bundle, `classify_risk`, dan `predict_patient`. |
| `train.py` | Create | CLI offline training yang menghasilkan `artifacts/model_bundle.joblib` dan `artifacts/metrics_summary.json`. |
| `app.py` | Create | Web App Streamlit 2 tab (`Skrining Pasien` dan `Evaluasi Model`). |
| `tests/test_schema.py` | Create | Unit test skema, validasi batas, dan konversi `0 -> NaN`. |
| `tests/test_pipeline.py` | Create | Unit test pipeline, zero-leakage, threshold OOF, dan feature importance. |
| `tests/test_inference.py` | Create | Unit test round-trip bundle joblib dan klasifikasi 3 pita risiko. |
| `tests/test_app_smoke.py` | Create | Smoke test UI Streamlit menggunakan `streamlit.testing.v1.AppTest`. |

---

### Task 1: Environment Setup, Dependencies, dan Tema Streamlit

**Files:**
- Modify: `requirements.txt`
- Modify: `.gitignore`
- Create: `.streamlit/config.toml`
- Create: `src/__init__.py`

**Interfaces:**
- Consumes: `heart.csv` (sudah tersedia di root).
- Produces: virtual environment `.venv`, konfigurasi tema `.streamlit/config.toml`, package `src`.

- [ ] **Step 1: Perbarui `requirements.txt`**

Isi `requirements.txt`:

```text
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
xgboost>=2.0
lightgbm>=4.0
joblib>=1.3
streamlit>=1.38
pytest>=8.0
```

- [ ] **Step 2: Perbarui `.gitignore`**

Tambahkan di akhir `.gitignore`:

```text

# Artefak model biner dan cache pytest
artifacts/*.joblib
.pytest_cache/
```

- [ ] **Step 3: Buat `.streamlit/config.toml` dan `src/__init__.py`**

Isi `.streamlit/config.toml`:

```toml
[theme]
base = "light"
primaryColor = "#0F5C63"
backgroundColor = "#F7F8F6"
secondaryBackgroundColor = "#EEF1EE"
textColor = "#1B242B"
font = "sans serif"
```

Isi `src/__init__.py` dengan file kosong (atau docstring satu baris: `"""Core ML and inference modules for Heart Failure Prediction MVP."""`).

- [ ] **Step 4: Buat `.venv` dan install dependensi**

Jalankan di PowerShell (gunakan akses jaringan untuk `pip install`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Catatan fallback: jika `xgboost` atau `lightgbm` gagal instalasi wheel di Python 3.14, install paket sisanya satu per satu dan catat nama paket yang tidak tersedia (akan tercatat otomatis pada `skipped_models` di `train.py`).

- [ ] **Step 5: Verifikasi environment**

Jalankan:

```powershell
.\.venv\Scripts\python.exe -c "import pandas, numpy, sklearn, joblib, matplotlib, streamlit, pytest; print('core_ok')"
```

Expected: output `core_ok` dengan exit code `0`.

- [ ] **Step 6: Commit**

```powershell
git add requirements.txt .gitignore .streamlit/config.toml src/__init__.py
git commit -m "chore: configure venv dependencies, gitignore, and clinical streamlit theme"
```

---

### Task 2: Kontrak Skema & Validasi Input (`src/schema.py`)

**Files:**
- Create: `src/schema.py`
- Test: `tests/test_schema.py`

**Interfaces:**
- Consumes: standar kolom dan rentang nilai dari `heart.csv`.
- Produces:
  - `TARGET_COL: str`
  - `NUMERIC_FEATURES: tuple[str, ...]`
  - `CATEGORICAL_FEATURES: tuple[str, ...]`
  - `BINARY_FEATURES: tuple[str, ...]`
  - `RAW_FEATURES: tuple[str, ...]`
  - `ZERO_AS_MISSING_COLS: tuple[str, ...]`
  - `NULLABLE_NUMERIC_FEATURES: frozenset[str]`
  - `VALID_CATEGORIES: dict[str, tuple[str, ...]]`
  - `NUMERIC_BOUNDS: dict[str, tuple[float, float]]`
  - `replace_invalid_zeros(df: pd.DataFrame) -> pd.DataFrame`
  - `validate_patient_input(record: dict[str, Any]) -> pd.DataFrame`

- [ ] **Step 1: Tulis failing tests di `tests/test_schema.py`**

```python
import numpy as np
import pandas as pd
import pytest

from src.schema import (
    RAW_FEATURES,
    replace_invalid_zeros,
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
```

- [ ] **Step 2: Jalankan test untuk memastikan gagal**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_schema.py -v
```

Expected: FAIL dengan `ModuleNotFoundError: No module named 'src.schema'`.

- [ ] **Step 3: Implementasikan `src/schema.py`**

```python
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


def replace_invalid_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physiologically impossible 0 values in BP/Cholesterol with NaN."""
    cleaned = df.copy()
    for col in ZERO_AS_MISSING_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace(0, np.nan)
    return cleaned


def validate_patient_input(record: dict[str, Any]) -> pd.DataFrame:
    """Validate raw 11-feature patient dictionary and return ordered 1-row DataFrame."""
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
```

- [ ] **Step 4: Jalankan test untuk memastikan lulus**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_schema.py -v
```

Expected: seluruh test di `tests/test_schema.py` PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/schema.py tests/test_schema.py
git commit -m "feat: add clinical feature schema and input validation"
```

---

### Task 3: Pipeline Bebas Leakage, OOF Threshold, dan Feature Importance (`src/pipeline.py`)

**Files:**
- Create: `src/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `BINARY_FEATURES`, `RAW_FEATURES` dari `src/schema.py`.
- Produces:
  - `build_preprocessor() -> ColumnTransformer`
  - `get_candidate_models(random_state: int = 42) -> tuple[dict[str, Any], list[str]]`
  - `select_threshold_oof(y_true: np.ndarray, oof_proba: np.ndarray, min_recall: float = 0.90) -> float`
  - `evaluate_candidates(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42, n_splits: int = 5, min_recall: float = 0.90) -> dict[str, Any]`
  - `extract_raw_feature_importance(fitted_pipeline: Pipeline, X_ref: pd.DataFrame, y_ref: pd.Series, random_state: int = 42) -> list[dict[str, Any]]`

- [ ] **Step 1: Tulis failing tests di `tests/test_pipeline.py`**

```python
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
    np.testing.assert_array_equal(num_a.named_steps["imputer"].statistics_, num_b.named_steps["imputer"].statistics_)
    np.testing.assert_array_equal(num_a.named_steps["scaler"].center_, num_b.named_steps["scaler"].center_)
    np.testing.assert_array_equal(num_a.named_steps["scaler"].scale_, num_b.named_steps["scaler"].scale_)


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
```

- [ ] **Step 2: Jalankan test untuk memastikan gagal**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v
```

Expected: FAIL dengan `ModuleNotFoundError: No module named 'src.pipeline'`.

- [ ] **Step 3: Implementasikan `src/pipeline.py`**

```python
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
                "cv_recall_default": round(float(recall_score(y_train, oof_preds_default, zero_division=0)), 4),
                "cv_f1_default": round(float(f1_score(y_train, oof_preds_default, zero_division=0)), 4),
                "cv_accuracy_default": round(float(accuracy_score(y_train, oof_preds_default)), 4),
                "oof_threshold": thr,
                "oof_recall_tuned": round(float(recall_score(y_train, oof_preds_tuned, zero_division=0)), 4),
                "oof_precision_tuned": round(float(precision_score(y_train, oof_preds_tuned, zero_division=0)), 4),
                "oof_f1_tuned": round(float(f1_score(y_train, oof_preds_tuned, zero_division=0)), 4),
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
            "importance": float(val / weight_sum) if weight_sum > 0 else float(1.0 / len(RAW_FEATURES)),
        }
        for feat, val in totals.items()
    ]
    normalized.sort(key=lambda item: item["importance"], reverse=True)
    return normalized
```

- [ ] **Step 4: Jalankan test untuk memastikan lulus**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v
```

Expected: seluruh test di `tests/test_pipeline.py` PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/pipeline.py tests/test_pipeline.py
git commit -m "feat: implement leakage-free CV pipeline, OOF threshold tuning, and feature importance"
```

---

### Task 4: Layanan Inferensi & Klasifikasi Risiko (`src/inference.py`)

**Files:**
- Create: `src/inference.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Consumes: `NULLABLE_NUMERIC_FEATURES`, `validate_patient_input` dari `src/schema.py`; artefak bundle yang dihasilkan `train.py`.
- Produces:
  - `REQUIRED_BUNDLE_KEYS: tuple[str, ...]`
  - `load_bundle(bundle_path: Path | str) -> dict[str, Any]`
  - `classify_risk(probability: float, threshold: float, borderline_margin: float = 0.15) -> dict[str, Any]`
  - `predict_patient(bundle: dict[str, Any], raw_input: dict[str, Any]) -> dict[str, Any]`

- [ ] **Step 1: Tulis failing tests di `tests/test_inference.py`**

```python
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
    pipe = Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression(max_iter=500, random_state=42))])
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
```

- [ ] **Step 2: Jalankan test untuk memastikan gagal**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_inference.py -v
```

Expected: FAIL dengan `ModuleNotFoundError: No module named 'src.inference'`.

- [ ] **Step 3: Implementasikan `src/inference.py`**

```python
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
```

- [ ] **Step 4: Jalankan test untuk memastikan lulus**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_inference.py -v
```

Expected: seluruh test di `tests/test_inference.py` PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/inference.py tests/test_inference.py
git commit -m "feat: add model bundle loader and risk classification service"
```

---

### Task 5: Offline Training CLI (`train.py`) dan Pembuatan Artefak

**Files:**
- Create: `train.py`
- Output: `artifacts/model_bundle.joblib`, `artifacts/metrics_summary.json`

**Interfaces:**
- Consumes: `src/schema.py`, `src/pipeline.py`, `heart.csv`.
- Produces: `run_training(data_path, artifact_dir, random_state, min_recall) -> dict[str, Any]`, `artifacts/model_bundle.joblib`, `artifacts/metrics_summary.json`.

- [ ] **Step 1: Implementasikan `train.py`**

```python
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
```

- [ ] **Step 2: Jalankan `train.py` dan audit output metrik**

```powershell
.\.venv\Scripts\python.exe train.py
```

Expected: exit code `0`, terbentuk `artifacts/model_bundle.joblib` dan `artifacts/metrics_summary.json`, dan seluruh metrik berada pada rentang realistis tanpa leakage.

- [ ] **Step 3: Verifikasi artefak dapat dimuat oleh `load_bundle`**

```powershell
.\.venv\Scripts\python.exe -c "from src.inference import load_bundle; b = load_bundle('artifacts/model_bundle.joblib'); print(b['model_name'], b['threshold'], b['test_metrics']['tuned_oof'])"
```

Expected: mencetak nama model pemenang, threshold OOF, dan metrik test tanpa error.

- [ ] **Step 4: Commit**

```powershell
git add train.py artifacts/metrics_summary.json
git commit -m "feat: add clean training script and reproducible metrics summary"
```

---

### Task 6: Aplikasi Web Streamlit (`app.py`) dan Smoke Test (`tests/test_app_smoke.py`)

**Prasyarat:** `DESIGN.md` harus sudah dibuat dan disepakati sebelum menulis `app.py` (AntiSlop R-37).

**Files:**
- Create: `app.py`
- Test: `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: `DESIGN.md` (palet, tipografi, dial `ENERGY 1 / RHYTHM 2 / MOTION 1`), `NUMERIC_BOUNDS`, `VALID_CATEGORIES` dari `src/schema.py`, `load_bundle` & `predict_patient` dari `src/inference.py`, `artifacts/model_bundle.joblib`.
- Produces: Streamlit app siap jalan (`streamlit run app.py`) dengan 2 tab nyata (`Skrining Pasien` dan `Evaluasi Model`) dan 3 state UI (`empty`, `loading`, `error`).

- [ ] **Step 1: Tulis failing smoke tests di `tests/test_app_smoke.py`**

```python
from streamlit.testing.v1 import AppTest


def test_app_initial_render_shows_empty_state_without_exception() -> None:
    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()

    assert not at.exception
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "Belum ada hasil skrining" in markdown_text


def test_app_submit_valid_form_renders_risk_result() -> None:
    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()

    at.button[0].click().run()
    assert not at.exception
    markdown_text = " ".join(m.value for m in at.markdown)
    assert any(
        band in markdown_text
        for band in ("Risiko Tinggi", "Perlu Pemantauan", "Risiko Rendah")
    )
    assert "bukan diagnosis medis" in markdown_text.lower()


def test_app_allows_unknown_cholesterol_checkbox() -> None:
    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()

    chol_cb = next(cb for cb in at.checkbox if "kolesterol" in cb.label.lower())
    chol_cb.set_value(True).run()
    at.button[0].click().run()

    assert not at.exception
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "Cholesterol" in markdown_text
```

- [ ] **Step 2: Jalankan smoke test untuk memastikan gagal**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_app_smoke.py -v
```

Expected: FAIL karena `app.py` belum ada.

- [ ] **Step 3: Implementasikan `app.py` sesuai `DESIGN.md` dan AntiSlop `DURING`**

Ketentuan implementasi wajib pada `app.py`:
- `st.set_page_config(page_title="Skrining Risiko Penyakit Jantung", layout="wide", initial_sidebar_state="collapsed")` tanpa emoji ikon.
- CSS ringan inline hanya untuk motif identitas klinis (garis atas `#0F5C63` pada panel hasil, `font-variant-numeric: tabular-nums`, min-height 44px untuk tombol interaktif, kontras border `#6B7A85`, dan focus outline jelas `:focus-visible`). Tidak ada gradient dekoratif, glassmorphism, atau animasi loop.
- Header langsung pada konteks klinis tanpa eyebrow pill atau badge.
- Dua tab nyata: `Skrining Pasien` dan `Evaluasi Model`.
- Di `Skrining Pasien`:
  - Kolom kiri: 3 kelompok klinis (Profil & Vital, Keluhan Nyeri & Latihan, Hasil EKG & Lab) dengan opsi label Bahasa Indonesia yang dipetakan ke kode skema (`M`/`F`, `TA`/`ATA`/`NAP`/`ASY`, `Normal`/`ST`/`LVH`, `Y`/`N`, `Up`/`Flat`/`Down`), plus 2 checkbox eksplisit di luar `st.form` (agar langsung menonaktifkan input angkanya secara interaktif) untuk `RestingBP` dan `Cholesterol` kosong, lalu tombol `"Hitung Risiko Jantung"`.
  - Kolom kanan:
    - Error state jika `load_bundle()` gagal (`FileNotFoundError` atau `ValueError`) dengan perintah perbaikan konkret.
    - Empty state sebelum tombol ditekan: `"Belum ada hasil skrining. Isi parameter klinis pasien di sisi kiri lalu pilih Hitung Risiko Jantung."`
    - Loading state: `with st.spinner("Menghitung probabilitas risiko..."):`.
    - Result state: label pita risiko dengan warna WCAG AA + teks tegas, probabilitas dalam persen (1 desimal, tabular), ambang batas skrining OOF aktif, catatan imputasi median latih bila checkbox lab kosong dicentang, daftar 5 fitur klinis paling berpengaruh pada model (persentase asli dari bundle), dan catatan batas klinis ("Hasil ini merupakan dukungan skrining awal, bukan diagnosis medis.").
- Di `Evaluasi Model`:
  - Menampilkan model pemenang, threshold OOF, jumlah data latih/uji dari `bundle["metadata"]`, tabel perbandingan 5-fold CV seluruh kandidat, ringkasan metrik `Test Set Terkunci (n=184)` pada threshold default dan tuned (termasuk `FN` dan `FP`), serta grafik batang horizontal Matplotlib untuk 11 fitur klinis berjudul `"Fitur klinis mana yang paling memengaruhi keputusan model?"`.

- [ ] **Step 4: Jalankan seluruh suite test**

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

Expected: seluruh test di `tests/test_schema.py`, `tests/test_pipeline.py`, `tests/test_inference.py`, dan `tests/test_app_smoke.py` PASS.

- [ ] **Step 5: Commit**

```powershell
git add app.py tests/test_app_smoke.py
git commit -m "feat: build clinical streamlit mvp app and smoke tests"
```

---

### Task 7: Verifikasi Menyeluruh dan AntiSlop Delivery Gate

**Files:**
- Verify only (perbaikan hanya jika ditemukan temuan gagal saat audit).

**Interfaces:**
- Consumes: seluruh modul `src/`, `train.py`, `app.py`, `DESIGN.md`, `tests/`.
- Produces: bukti eksekusi test, bukti klik interaktif live Streamlit (desktop & mobile), dan laporan PASS/FAIL AntiSlop Delivery Gate (Block 1 sampai 4 + checklist UI, Copywriting, Human, Layoutmobile, dan Code).

- [ ] **Step 1: Jalankan ulang pipeline penuh dari awal**

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m pytest tests -v
```

Expected: exit code `0`, seluruh test PASS.

- [ ] **Step 2: Jalankan Streamlit live dan lakukan click-through test (R-35)**

Jalankan server lokal di luar sandbox bila akan diakses browser:

```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501 --server.headless true
```

Verifikasi langsung di browser (desktop ~1280px dan mobile ~390px):
1. Empty state tampil bersih tanpa traceback atau console error.
2. Submit profil risiko rendah menghasilkan pita `Risiko Rendah` atau `Perlu Pemantauan`.
3. Submit profil risiko tinggi (`ChestPainType=ASY`, `ExerciseAngina=Y`, `ST_Slope=Flat`, `Oldpeak=2.5`) menghasilkan `Risiko Tinggi`.
4. Centang checkbox kolesterol kosong -> field kolesterol nonaktif -> submit tetap berhasil dengan catatan imputasi median latih.
5. Pindah ke tab `Evaluasi Model` -> angka sesuai `artifacts/metrics_summary.json`, grafik terbaca tanpa terpotong.
6. Uji navigasi keyboard (`Tab`, `Enter`, `Space`) dan pastikan indikator fokus terlihat.
7. Uji lebar mobile ~390px: tidak ada horizontal overflow dan tombol memenuhi target sentuh >= 44px.

- [ ] **Step 3: Jalankan AntiSlop Delivery Gate & Code Comment Audit**

Audit `app.py`, `src/*.py`, `train.py`, dan `DESIGN.md` terhadap:
- Core Delivery Gate Block 1 (Hard Gate), Block 2 (Purpose-Gate), Block 3 (Liveliness), Block 4 (Craftsmanship & Quality Locks).
- Checklist `antislop-ui`, `antislop-copywriting`, `antislop-human`, `antislop-layoutmobile`, dan `antislop-code`.
- Perbaiki semua item yang berstatus FAIL sebelum menyatakan pekerjaan selesai.
