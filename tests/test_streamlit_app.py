from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_is_synthetic_only_and_fails_open_to_illustration(monkeypatch, tmp_path):
    # An incomplete local package gives a deterministic model-load failure with
    # no network access; the safe synthetic page must still render.
    monkeypatch.setenv("CARDIAC_MRI_MODEL_DIR", str(tmp_path / "missing-model"))
    app_path = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=45).run()
    assert not app.exception
    assert any("Synthetic demo only" in item.value for item in app.error)
    assert any("could not be fetched or verified" in item.value for item in app.warning)
    assert len(app.file_uploader) == 0
    assert not any(button.label.lower().startswith("run segmentation") for button in app.button)
    source = app_path.read_text(encoding="utf-8")
    assert "load_best_model" not in source
    assert "predict_slices" not in source
    assert "prepare_uploaded_nifti" not in source

def test_streamlit_app_rejects_unsafe_mode_flags(monkeypatch):
    monkeypatch.setenv("CARDIAC_MRI_DEMO_MODE", "false")
    monkeypatch.setenv("CARDIAC_MRI_REAL_INFERENCE", "true")
    app_path = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=45).run()
    assert not app.exception
    assert any("Unsafe application mode configuration" in item.value for item in app.error)
