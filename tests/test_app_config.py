import pytest

from cardiac_mri_seg.app_config import get_app_mode


def test_defaults_are_demo_only():
    mode = get_app_mode({})
    assert mode.demo_mode is True
    assert mode.real_inference_enabled is False


@pytest.mark.parametrize("values", [
    {"CARDIAC_MRI_DEMO_MODE": "false"},
    {"CARDIAC_MRI_REAL_INFERENCE": "true"},
    {"CARDIAC_MRI_DEMO_MODE": "false", "CARDIAC_MRI_REAL_INFERENCE": "false"},
])
def test_unsafe_modes_fail_closed(values):
    with pytest.raises(ValueError, match="synthetic-demo-only"):
        get_app_mode(values)


def test_invalid_boolean_is_rejected():
    with pytest.raises(ValueError, match="Invalid boolean"):
        get_app_mode({"CARDIAC_MRI_REAL_INFERENCE": "maybe"})
