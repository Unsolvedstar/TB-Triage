"""
Smoke tests for the Streamlit app's startup behavior.

Streamlit's AppTest harness doesn't support scripting file_uploader
interactions (as of streamlit 1.57), so this only covers what a real user
sees before uploading anything: does the app run without crashing, and does
it show the right guidance when no trained model is present yet.
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def test_app_shows_error_when_no_model_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert any("No trained model found" in e.value for e in at.error)


def test_app_shows_error_when_model_present_but_config_missing(tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "best_model.pt").touch()
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert any("No trained model found" in e.value for e in at.error)


def test_app_renders_title_and_disclaimer_caption(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert any("TB Screening Triage" in t.value for t in at.title)
    assert any("not a diagnostic device" in c.value for c in at.caption)
