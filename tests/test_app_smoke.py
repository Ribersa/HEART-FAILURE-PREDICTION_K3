from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_initial_render_shows_empty_state_without_exception() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=45)
    at.run()

    assert not at.exception
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "Belum ada hasil skrining" in markdown_text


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
