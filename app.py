from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.inference import load_bundle, predict_patient
from src.schema import DIASTOLIC_BOUNDS, NUMERIC_BOUNDS, validate_blood_pressure

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "artifacts" / "model_bundle.joblib"
DISPLAY_FONT_PATH = BASE_DIR / "assets" / "fonts" / "GROZEN-MEDICAL-Bold.otf"

FEATURE_LABELS_ID: dict[str, str] = {
    "ST_Slope": "Kemiringan segmen ST (ST_Slope)",
    "ChestPainType": "Tipe nyeri dada (ChestPainType)",
    "ExerciseAngina": "Angina saat olahraga (ExerciseAngina)",
    "Oldpeak": "Depresi segmen ST (Oldpeak)",
    "MaxHR": "Detak jantung maksimum (MaxHR)",
    "Cholesterol": "Kolesterol serum (Cholesterol)",
    "Age": "Usia pasien (Age)",
    "RestingBP": "Tekanan darah sistolik saat istirahat (RestingBP)",
    "Sex": "Jenis kelamin (Sex)",
    "FastingBS": "Gula darah puasa > 120 mg/dL (FastingBS)",
    "RestingECG": "Hasil EKG istirahat (RestingECG)",
}

SEX_OPTIONS = {"Laki-laki (M)": "M", "Perempuan (F)": "F"}
CHEST_PAIN_OPTIONS = {
    "ASY: Tanpa gejala nyeri dada": "ASY",
    "NAP: Nyeri non-anginal": "NAP",
    "ATA: Angina atipikal": "ATA",
    "TA: Angina tipikal": "TA",
}
ECG_OPTIONS = {
    "Normal: EKG istirahat normal": "Normal",
    "ST: Kelainan gelombang ST-T": "ST",
    "LVH: Hipertrofi ventrikel kiri": "LVH",
}
ANGINA_OPTIONS = {"Tidak (N)": "N", "Ya (Y)": "Y"}
SLOPE_OPTIONS = {
    "Up: Menanjak (upsloping)": "Up",
    "Flat: Mendatar (flat)": "Flat",
    "Down: Menurun (downsloping)": "Down",
}
FASTING_BS_OPTIONS = {"Tidak (<= 120 mg/dL)": 0, "Ya (> 120 mg/dL)": 1}

RISK_STYLES: dict[str, tuple[str, str]] = {
    "Risiko Tinggi": ("#9E1F32", "#FDF2F4"),
    "Perlu Pemantauan": ("#8A4B08", "#FFF8EB"),
    "Risiko Rendah": ("#1B5E3A", "#EFF8F3"),
}

# Token warna untuk CSS custom dan grafik. Streamlit menyediakan tema lewat
# config.toml [theme.light]/[theme.dark]; st.context.theme.type memberi tahu
# tema aktif agar panel custom dan matplotlib ikut berubah.
THEME_TOKENS: dict[str, dict[str, str]] = {
    "light": {
        "canvas": "#F7F8F6",
        "surface": "#EEF1EE",
        "panel": "#FFFFFF",
        "text": "#1B242B",
        "muted": "#4B5963",
        "primary": "#0F5C63",
        "accent": "#0F5C63",
        "border": "#C8D1D0",
        "control_border": "#6B7A85",
        "button_text": "#FFFFFF",
    },
    "dark": {
        "canvas": "#11161A",
        "surface": "#1B2B33",
        "panel": "#1B2B33",
        "text": "#E6EDF2",
        "muted": "#9FB0BD",
        "primary": "#128091",
        "accent": "#7DD3C8",
        "border": "#3A4A52",
        "control_border": "#6B7A85",
        "button_text": "#FFFFFF",
    },
}


def _theme_name() -> str:
    theme_type = getattr(st.context.theme, "type", None)
    return "dark" if theme_type == "dark" else "light"


@st.cache_resource
def get_model_bundle(bundle_path: str = str(BUNDLE_PATH)) -> dict[str, Any]:
    return load_bundle(bundle_path)


@st.cache_data
def _load_display_font_b64(font_path: str = str(DISPLAY_FONT_PATH)) -> str:
    path = Path(font_path)
    if not path.is_file():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _inject_styles() -> None:
    tokens = THEME_TOKENS[_theme_name()]
    font_b64 = _load_display_font_b64()
    font_face = (
        f"""
        @font-face {{
            font-family: 'Grozen Medical';
            src: url('data:font/otf;base64,{font_b64}') format('opentype');
            font-weight: 700;
            font-style: normal;
            font-display: swap;
        }}
        """
        if font_b64
        else ""
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
        {font_face}

        html, body, [class*="css"], .stApp {{
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {tokens["text"]};
            background-color: {tokens["canvas"]};
        }}

        .block-container {{
            max-width: 1120px;
            padding-top: 4.25rem;
            padding-bottom: 3rem;
        }}

        .clinical-header {{
            border-bottom: 1px solid {tokens["border"]};
            padding-bottom: 1rem;
            margin-bottom: 1.5rem;
        }}

        h1.clinical-title, .clinical-title {{
            font-family: 'Grozen Medical', 'IBM Plex Sans', sans-serif !important;
            font-size: clamp(1.25rem, 2.1vw, 1.85rem) !important;
            line-height: 1.25 !important;
            letter-spacing: 0.02em;
            color: {tokens["text"]};
            margin: 0 0 0.45rem 0;
            padding: 0 !important;
        }}

        .clinical-subtitle {{
            font-size: 0.96rem;
            line-height: 1.5;
            color: {tokens["muted"]};
            margin: 0;
        }}

        .section-heading {{
            font-size: 0.95rem;
            font-weight: 600;
            color: {tokens["text"]};
            margin: 1.25rem 0 0.75rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid {tokens["border"]};
        }}

        .section-heading-first {{
            margin-top: 0.25rem;
        }}

        div[data-testid="stCheckbox"] {{
            margin-top: -0.35rem;
            margin-bottom: 0.25rem;
        }}

        .decision-panel {{
            background-color: {tokens["panel"]};
            border: 1px solid {tokens["border"]};
            border-top: 3px solid {tokens["primary"]};
            border-radius: 8px;
            padding: 1.25rem;
        }}

        .decision-panel-empty {{
            background-color: {tokens["surface"]};
            border: 1px solid {tokens["border"]};
            border-top: 3px solid {tokens["primary"]};
            border-radius: 8px;
            padding: 1.25rem;
        }}

        .decision-panel-error {{
            background-color: #FDF2F4;
            border: 1px solid #9E1F32;
            border-top: 3px solid #9E1F32;
            border-radius: 8px;
            padding: 1.1rem 1.25rem;
            color: #9E1F32;
        }}

        .risk-label {{
            display: inline-block;
            font-size: 0.88rem;
            font-weight: 600;
            padding: 0.25rem 0.65rem;
            border-radius: 4px;
            margin-bottom: 0.75rem;
        }}

        .prob-value {{
            font-size: clamp(2rem, 3.2vw, 2.75rem);
            font-weight: 700;
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
            color: {tokens["text"]};
            margin: 0.15rem 0 0.5rem 0;
        }}

        .meta-line {{
            font-size: 0.88rem;
            color: {tokens["muted"]};
            font-variant-numeric: tabular-nums;
            margin: 0.2rem 0;
        }}

        .factor-row {{
            display: flex;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.35rem 0;
            border-bottom: 1px solid {tokens["surface"]};
            font-size: 0.88rem;
        }}

        .factor-weight {{
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: {tokens["accent"]};
            white-space: nowrap;
        }}

        .clinical-note {{
            margin-top: 1rem;
            padding: 0.75rem 0.9rem;
            background-color: {tokens["surface"]};
            border-radius: 6px;
            font-size: 0.84rem;
            line-height: 1.45;
            color: {tokens["text"]};
        }}

        .stButton > button, button[kind="primary"] {{
            min-height: 44px;
            border-radius: 6px;
            font-weight: 600;
            padding: 0.5rem 1.1rem;
        }}

        .stButton > button:focus-visible,
        input:focus-visible,
        select:focus-visible,
        button:focus-visible {{
            outline: 2px solid {tokens["accent"]} !important;
            outline-offset: 2px !important;
        }}

        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {{
            border-color: {tokens["control_border"]} !important;
            border-radius: 6px !important;
        }}

        .prob-meter {{
            margin: 0.6rem 0 0.25rem 0;
        }}

        .prob-meter-track {{
            position: relative;
            height: 8px;
            border-radius: 4px;
            background-color: {tokens["surface"]};
            border: 1px solid {tokens["border"]};
        }}

        .prob-meter-fill {{
            position: absolute;
            left: 0;
            top: 0;
            bottom: 0;
            border-radius: 4px 0 0 4px;
        }}

        .prob-meter-marker {{
            position: absolute;
            top: -3px;
            bottom: -3px;
            width: 2px;
            background-color: {tokens["text"]};
        }}

        .prob-meter-floor {{
            position: absolute;
            top: -3px;
            bottom: -3px;
            width: 2px;
            background-color: {tokens["muted"]};
        }}

        .imp-row {{
            display: grid;
            grid-template-columns: minmax(180px, 1fr) 2fr 3.5rem;
            align-items: center;
            gap: 0.75rem;
            padding: 0.3rem 0;
            border-bottom: 1px solid {tokens["surface"]};
            font-size: 0.88rem;
        }}

        .imp-track {{
            height: 10px;
            border-radius: 5px;
            background-color: {tokens["surface"]};
            border: 1px solid {tokens["border"]};
            overflow: hidden;
        }}

        .imp-fill {{
            height: 100%;
            background-color: {tokens["primary"]};
        }}

        .imp-value {{
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: {tokens["accent"]};
            text-align: right;
            white-space: nowrap;
        }}

        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                transition: none !important;
                animation: none !important;
            }}
        }}

        @media (max-width: 600px) {{
            .block-container {{
                padding-top: 4rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }}
            .clinical-title {{
                font-size: 1.2rem;
            }}
            .stButton > button {{
                width: 100%;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_result_panel(result: dict[str, Any], bundle: dict[str, Any]) -> None:
    band = result["risk_band"]
    fg_color, bg_color = RISK_STYLES[band]
    prob_pct = result["probability"] * 100.0
    thr_pct = result["threshold"] * 100.0
    floor_pct = result["borderline_floor"] * 100.0

    factor_rows_html = "".join(
        f"<div class='factor-row'>"
        f"<span>{FEATURE_LABELS_ID.get(item['feature'], item['feature'])}</span>"
        f"<span class='factor-weight'>{item['importance'] * 100.0:.1f}%</span>"
        f"</div>"
        for item in result["top_factors"]
    )

    imputation_html = ""
    if result["imputed_fields"]:
        medians = bundle["training_medians"]
        details = ", ".join(
            f"{col} (median latih: {medians.get(col, '-')})"
            for col in result["imputed_fields"]
        )
        imputation_html = (
            f"<div class='clinical-note'>"
            f"<strong>Catatan imputasi data lab:</strong> Nilai kosong diisi otomatis oleh pipeline "
            f"menggunakan median data latih untuk {details}."
            f"</div>"
        )

    panel_parts = [
        f'<div class="decision-panel" style="border-top-color: {fg_color};">',
        f'<div class="risk-label" style="color: {fg_color}; background-color: {bg_color}; border: 1px solid {fg_color};">{band}</div>',
        '<div class="meta-line">Probabilitas risiko penyakit jantung</div>',
        f'<div class="prob-value">{prob_pct:.1f}%</div>',
        (
            '<div class="prob-meter" aria-hidden="true">'
            '<div class="prob-meter-track">'
            f'<div class="prob-meter-fill" style="width: {prob_pct:.1f}%; background-color: {fg_color};"></div>'
            f'<div class="prob-meter-marker" style="left: calc({thr_pct:.1f}% - 1px);"></div>'
            f'<div class="prob-meter-floor" style="left: calc({floor_pct:.1f}% - 1px);"></div>'
            "</div></div>"
        ),
        f'<div class="meta-line">Ambang batas Risiko Tinggi (OOF): >= {thr_pct:.1f}%</div>',
        f'<div class="meta-line">Rentang Perlu Pemantauan: {floor_pct:.1f}% sampai {thr_pct - 0.1:.1f}%</div>',
        f'<div class="meta-line">Model aktif: {bundle["model_name"]}</div>',
        '<div class="section-heading">Lima faktor paling berpengaruh pada model</div>',
        factor_rows_html,
    ]
    if imputation_html:
        panel_parts.append(imputation_html)
    panel_parts.extend(
        [
            '<div class="clinical-note">Hasil ini merupakan dukungan skrining awal, bukan diagnosis medis. Keputusan klinis tetap memerlukan evaluasi dokter dan pemeriksaan lanjutan.</div>',
            "</div>",
        ]
    )
    st.markdown("\n".join(panel_parts), unsafe_allow_html=True)


def _render_screening_tab(bundle: dict[str, Any]) -> None:
    col_form, col_result = st.columns([1.15, 0.85], gap="large")

    with col_form:
        st.markdown(
            "<div class='section-heading section-heading-first'>1. Profil pasien dan tanda vital</div>",
            unsafe_allow_html=True,
        )
        r1_left, r1_right = st.columns(2, gap="medium")
        with r1_left:
            age = st.number_input(
                "Usia (tahun)",
                min_value=int(NUMERIC_BOUNDS["Age"][0]),
                max_value=int(NUMERIC_BOUNDS["Age"][1]),
                value=54,
                step=1,
            )
        with r1_right:
            sex_label = st.selectbox("Jenis kelamin", list(SEX_OPTIONS.keys()))

        r2_left, r2_right = st.columns(2, gap="medium")
        with r2_left:
            bp_systolic = st.number_input(
                "Tekanan darah sistolik (mm Hg)",
                min_value=int(NUMERIC_BOUNDS["RestingBP"][0]),
                max_value=int(NUMERIC_BOUNDS["RestingBP"][1]),
                value=130,
                step=1,
                disabled=st.session_state.get("bp_unknown", False),
                help="Tekanan darah sistolik saat istirahat dalam mm Hg.",
            )
        with r2_right:
            bp_diastolic = st.number_input(
                "Tekanan darah diastolik (mm Hg)",
                min_value=int(DIASTOLIC_BOUNDS[0]),
                max_value=int(DIASTOLIC_BOUNDS[1]),
                value=85,
                step=1,
                disabled=st.session_state.get("bp_unknown", False),
                help="Tekanan darah diastolik saat istirahat dalam mm Hg.",
           )

        bp_unknown = st.checkbox(
            "Belum ada data tekanan darah",
            value=False,
            key="bp_unknown",
        )
        st.caption("Model memakai tekanan darah sistolik; diastolik hanya konteks klinis.")
        r2b_left, _ = st.columns(2, gap="medium")
        with r2b_left:
            max_hr = st.number_input(
                "Detak jantung maksimum (bpm)",
                min_value=int(NUMERIC_BOUNDS["MaxHR"][0]),
                max_value=int(NUMERIC_BOUNDS["MaxHR"][1]),
                value=140,
                step=1,
                help="Denyut jantung tertinggi yang tercapai saat uji latih.",
            )

        st.markdown(
            "<div class='section-heading'>2. Keluhan nyeri dan laboratorium</div>",
            unsafe_allow_html=True,
        )
        r3_left, r3_right = st.columns(2, gap="medium")
        with r3_left:
            cp_label = st.selectbox(
                "Tipe nyeri dada (ChestPainType)",
                list(CHEST_PAIN_OPTIONS.keys()),
            )
        with r3_right:
            angina_label = st.selectbox(
                "Angina akibat olahraga (ExerciseAngina)",
                list(ANGINA_OPTIONS.keys()),
            )

        r4_left, r4_right = st.columns(2, gap="medium")
        with r4_left:
            cholesterol = st.number_input(
                "Kolesterol serum (mg/dL)",
                min_value=int(NUMERIC_BOUNDS["Cholesterol"][0]),
                max_value=int(NUMERIC_BOUNDS["Cholesterol"][1]),
                value=230,
                step=1,
                disabled=st.session_state.get("chol_unknown", False),
                help="Kadar kolesterol total serum dalam mg/dL.",
            )
            chol_unknown = st.checkbox(
                "Belum ada hasil lab kolesterol",
                value=False,
                key="chol_unknown",
            )
        with r4_right:
            fasting_label = st.selectbox(
                "Gula darah puasa (FastingBS)",
                list(FASTING_BS_OPTIONS.keys()),
                help="Pilih Ya jika kadar gula darah puasa > 120 mg/dL.",
            )

        st.markdown(
            "<div class='section-heading'>3. Hasil EKG</div>",
            unsafe_allow_html=True,
        )
        r5_left, r5_right = st.columns(2, gap="medium")
        with r5_left:
            ecg_label = st.selectbox(
                "EKG istirahat (RestingECG)",
                list(ECG_OPTIONS.keys()),
            )
        with r5_right:
            slope_label = st.selectbox(
                "Kemiringan segmen ST (ST_Slope)",
                list(SLOPE_OPTIONS.keys()),
            )

        r6_left, _ = st.columns(2, gap="medium")
        with r6_left:
            oldpeak = st.number_input(
                "Depresi segmen ST (Oldpeak)",
                min_value=float(NUMERIC_BOUNDS["Oldpeak"][0]),
                max_value=float(NUMERIC_BOUNDS["Oldpeak"][1]),
                value=1.0,
                step=0.1,
                format="%.1f",
                help="Depresi ST akibat olahraga dibanding istirahat.",
            )

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        submitted = st.button("Hitung Risiko Jantung", type="primary", width="stretch")

    with col_result:
        if submitted:
            payload = {
                "Age": age,
                "Sex": SEX_OPTIONS[sex_label],
                "ChestPainType": CHEST_PAIN_OPTIONS[cp_label],
                "RestingBP": None if bp_unknown else bp_systolic,
                "Cholesterol": None if chol_unknown else cholesterol,
                "FastingBS": FASTING_BS_OPTIONS[fasting_label],
                "RestingECG": ECG_OPTIONS[ecg_label],
                "MaxHR": max_hr,
                "ExerciseAngina": ANGINA_OPTIONS[angina_label],
                "Oldpeak": oldpeak,
                "ST_Slope": SLOPE_OPTIONS[slope_label],
            }
            try:
                validate_blood_pressure(
                    None if bp_unknown else bp_systolic,
                    None if bp_unknown else bp_diastolic,
                )
                with st.spinner("Menghitung probabilitas risiko..."):
                    result = predict_patient(bundle, payload)
                st.session_state["last_result"] = result
                st.session_state["last_error"] = None
            except ValueError as exc:
                st.session_state["last_error"] = str(exc)

        if st.session_state.get("last_error"):
            st.markdown(
                f"""
                <div class="decision-panel-error">
                    <strong>Input tidak valid</strong><br/>
                    {st.session_state['last_error']}
                    Periksa kembali nilai parameter di sisi kiri lalu hitung ulang.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif st.session_state.get("last_result"):
            _render_result_panel(st.session_state["last_result"], bundle)
        else:
            st.markdown(
                """
                <div class="decision-panel-empty">
                    <strong>Belum ada hasil skrining</strong>
                    <p class="meta-line" style="margin-top: 0.5rem;">
                        Isi 11 parameter klinis pasien di sisi kiri, centang kotak data lab kosong bila
                        hasil kolesterol atau tekanan darah belum tersedia, lalu pilih
                        <strong>Hitung Risiko Jantung</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_evaluation_tab(bundle: dict[str, Any]) -> None:
    meta = bundle["metadata"]
    test_default = bundle["test_metrics"]["default_0_5"]
    test_tuned = bundle["test_metrics"]["tuned_oof"]
    skipped = meta.get("skipped_models") or []
    skipped_text = ", ".join(skipped) if skipped else "Tidak ada"
    trained_at = str(meta.get("trained_at_utc", "-")).replace("T", " ")

    st.markdown(
        f"""
        <div class="decision-panel" style="margin-bottom: 1.25rem;">
            <strong>Ringkasan model aktif: {bundle['model_name']}</strong>
            <div class="meta-line" style="margin-top: 0.35rem;">
                Split data stratified 80:20 tanpa leakage ({meta['train_rows']} data latih, {meta['test_rows']} data uji terkunci, seed {meta['random_state']}).
                Threshold skrining OOF aktif: {bundle['threshold']:.2f} (target recall minimal {meta['min_recall_target']:.2f}).
            </div>
            <div class="meta-line">
                Dataset: {meta.get('dataset_rows', '-')} baris. Terakhir dilatih (UTC): {trained_at}. Kandidat dilewati: {skipped_text}.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='section-heading'>Perbandingan 5-Fold Cross-Validation pada Data Latih</div>", unsafe_allow_html=True)
    cv_df = pd.DataFrame(bundle["cv_leaderboard"]).rename(
        columns={
            "model": "Model",
            "cv_roc_auc": "CV ROC-AUC",
            "cv_recall_default": "Recall (0.50)",
            "cv_accuracy_default": "Accuracy (0.50)",
            "cv_f1_default": "F1 (0.50)",
            "oof_threshold": "Threshold OOF",
            "oof_recall_tuned": "Recall (OOF)",
            "oof_precision_tuned": "Precision (OOF)",
            "oof_f1_tuned": "F1 (OOF)",
        }
    )
    st.dataframe(
        cv_df[
            [
                "Model",
                "CV ROC-AUC",
                "Recall (0.50)",
                "Accuracy (0.50)",
                "F1 (0.50)",
                "Threshold OOF",
                "Recall (OOF)",
                "Precision (OOF)",
                "F1 (OOF)",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            col: st.column_config.NumberColumn(format="%.4f")
            for col in (
                "CV ROC-AUC",
                "Recall (0.50)",
                "Accuracy (0.50)",
                "F1 (0.50)",
                "Recall (OOF)",
                "Precision (OOF)",
                "F1 (OOF)",
            )
        },
    )

    st.markdown("<div class='section-heading'>Evaluasi Sekali pada Test Set Terkunci (n=184)</div>", unsafe_allow_html=True)
    test_df = pd.DataFrame(
        [
            {"Mode Ambang": "Default (0.50)", **test_default},
            {"Mode Ambang": f"Skrining OOF ({bundle['threshold']:.2f})", **test_tuned},
        ]
    ).rename(
        columns={
            "threshold": "Threshold",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "roc_auc": "ROC-AUC",
            "tp": "TP",
            "tn": "TN",
            "fn": "FN (Terlewat)",
            "fp": "FP (Alarm Palsu)",
        }
    )
    st.dataframe(
        test_df[
            [
                "Mode Ambang",
                "Threshold",
                "Accuracy",
                "Recall",
                "Precision",
                "F1",
                "ROC-AUC",
                "TP",
                "TN",
                "FN (Terlewat)",
                "FP (Alarm Palsu)",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            col: st.column_config.NumberColumn(format="%.4f")
            for col in ("Accuracy", "Recall", "Precision", "F1", "ROC-AUC")
        },
    )

    st.markdown("<div class='section-heading'>Fitur klinis mana yang paling memengaruhi keputusan model?</div>", unsafe_allow_html=True)
    tokens = THEME_TOKENS[_theme_name()]
    imp_rows = [
        (
            FEATURE_LABELS_ID.get(item["feature"], item["feature"]),
            float(item["importance"]) * 100.0,
        )
        for item in sorted(
            bundle["feature_importance"], key=lambda row: float(row["importance"])
        )
    ]
    max_pct = max((pct for _, pct in imp_rows), default=0.0)
    scale = max_pct * 1.18 if max_pct > 0 else 1.0
    imp_html_parts = ['<div class="imp-chart">']
    for label, pct in imp_rows:
        width_pct = (pct / scale) * 100.0 if scale > 0 else 0.0
        imp_html_parts.append(
            '<div class="imp-row">'
            f"<span>{label}</span>"
            f'<span class="imp-track"><span class="imp-fill" style="display:block; width: {width_pct:.2f}%;"></span></span>'
            f'<span class="imp-value">{pct:.1f}%</span>'
            "</div>"
        )
    imp_html_parts.append("</div>")
    imp_html_parts.append(
        f'<div class="meta-line" style="color: {tokens["muted"]};">Proporsi bobot kepentingan model (%)</div>'
    )
    st.markdown("\n".join(imp_html_parts), unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Skrining Risiko Penyakit Jantung",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_styles()

    st.markdown(
        """
        <div class="clinical-header">
            <h1 class="clinical-title">Skrining Risiko Penyakit Jantung</h1>
            <p class="clinical-subtitle">
                Alat bantu skrining awal berbasis 11 parameter klinis untuk memperkirakan probabilitas
                risiko penyakit jantung dengan prioritas meminimalkan kasus berisiko yang terlewat.
                Tema terang atau gelap dapat diganti lewat menu Settings pada pojok kanan atas.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        bundle = get_model_bundle()
    except (FileNotFoundError, ValueError) as exc:
        st.markdown(
            f"""
            <div class="decision-panel-error">
                <strong>Artefak model belum siap</strong><br/>
                {exc}
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    tab_screen, tab_eval = st.tabs(["Skrining Pasien", "Evaluasi Model"])
    with tab_screen:
        _render_screening_tab(bundle)
    with tab_eval:
        _render_evaluation_tab(bundle)


if __name__ == "__main__":
    main()
