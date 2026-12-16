from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest


pytestmark = pytest.mark.data_dependent


def _synthetic_upload(tmp_path: Path) -> bytes:
    shape = (48, 64, 5)
    x, y = np.indices(shape[:2])
    radial = ((x - 24) / 12) ** 2 + ((y - 32) / 18) ** 2
    z = np.arange(shape[2])[None, None, :]
    data = np.where(radial[:, :, None] < 5, 10 + x[:, :, None] * 0.1 + y[:, :, None] * 0.08 + z * 0.2, 0)
    image = nib.Nifti1Image(data.astype(np.float32), np.diag([1.4, 1.4, 8.0, 1.0]))
    image.header.set_xyzt_units("mm")
    path = tmp_path / "synthetic_mri.nii.gz"
    nib.save(image, path)
    return path.read_bytes()


def test_streamlit_app_upload_to_render_with_saved_checkpoint(tmp_path):
    app_path = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=45).run()
    assert not app.exception
    assert len(app.success) >= 1
    assert len(app.file_uploader) == 1

    app.file_uploader[0].upload("synthetic_mri.nii.gz", _synthetic_upload(tmp_path), "application/gzip").run()
    assert not app.exception
    assert any(button.label == "Run segmentation" for button in app.button)
    app.button[0].click().run(timeout=45)
    assert not app.exception
    assert len(app.tabs) == 2
    assert app.session_state["cardiac_mri_analysis"]["mask"].shape == (48, 64, 5)
