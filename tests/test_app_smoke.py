"""
Smoke tests for the Streamlit app's startup behavior.

Does the app run without crashing, does it show the right guidance when no
trained model is present yet, and does an upload stay off the disk. The upload
is a stand-in for st.file_uploader, which AppTest cannot fill in.
"""
import io
import shutil
from pathlib import Path

import streamlit as st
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


class Upload(io.BytesIO):
    def __init__(self, name, raw):
        super().__init__(raw)
        self.name, self.size = name, len(raw)


def test_an_upload_never_becomes_a_file(tmp_path, tiny_model_dir, make_xray_png, monkeypatch):
    """Its name comes from outside, and "..\\" in it once wrote the film to any folder."""
    film = make_xray_png("film.png", size=128, seed=1).read_bytes()
    folder = tmp_path / "a" / "b"
    shutil.copytree(tiny_model_dir, folder / "models")
    monkeypatch.chdir(folder)
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: [Upload("..\\..\\escaped.png", film), Upload("../../escaped2.png", film), Upload("notes.png", b"no picture")])
    before = set(tmp_path.rglob("*"))

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()

    assert not at.exception
    assert set(tmp_path.rglob("*")) == before
    assert any("notes.png" in w.value for w in at.warning)
    assert any("flagged for priority review" in s.value for s in at.subheader)
