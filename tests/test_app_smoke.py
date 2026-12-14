from pathlib import Path
import tomllib

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_initial_render_shows_empty_state_without_exception() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()

    assert not at.exception
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "Belum ada hasil skrining" in markdown_text
    labels = [n.label.lower() for n in at.number_input]
    assert any("sistolik" in label for label in labels)
    assert any("diastolik" in label for label in labels)


def test_app_submit_valid_form_renders_risk_result() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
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
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()

    chol_cb = next(cb for cb in at.checkbox if "kolesterol" in cb.label.lower())
    chol_cb.set_value(True).run()
    at.button[0].click().run()

    assert not at.exception
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "Cholesterol" in markdown_text


def test_streamlit_config_defines_light_and_dark_themes() -> None:
    config_path = APP_PATH.parent / ".streamlit" / "config.toml"
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))

    theme = config["theme"]
    required = ("primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor")
    for mode in ("light", "dark"):
        assert mode in theme, f"[theme.{mode}] tidak ditemukan di config.toml"
        for key in required:
            assert key in theme[mode], f"{key} hilang dari [theme.{mode}]"


def test_evaluation_tab_shows_full_metric_columns() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception

    rendered = []
    for el in at.dataframe:
        rendered.append(set(el.value.columns))

    assert any(
        {"Accuracy (0.50)", "F1 (0.50)"}.issubset(cols) for cols in rendered
    ), "kolom CV Accuracy (0.50) / F1 (0.50) tidak tampil"
    assert any(
        {"Threshold", "TP", "TN"}.issubset(cols) for cols in rendered
    ), "kolom test Threshold / TP / TN tidak tampil"


def test_dark_theme_css_variables_present() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()
    assert not at.exception

    markdown_text = " ".join(m.value for m in at.markdown)
    assert "#F7F8F6" in markdown_text
    config = tomllib.loads(
        (APP_PATH.parent / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    )
    dark = config["theme"]["dark"]
    assert dark["backgroundColor"] == "#11161A"
    assert dark["primaryColor"] == "#128091"
    assert dark["textColor"] == "#E6EDF2".upper() or dark["textColor"] == "#E6EDF2"
