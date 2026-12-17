"""Fail-closed mode settings for the public Streamlit application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class AppMode:
    demo_mode: bool
    real_inference_enabled: bool


def _read_bool(name: str, default: bool, environ: Mapping[str, str]) -> bool:
    raw = environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean setting for {name}; use true or false.")


def get_app_mode(environ: Mapping[str, str] | None = None) -> AppMode:
    """Return safe demo defaults and reject every real-inference configuration.

    Enabling real inference is intentionally unsupported in this release. A
    separate geometry and scientific validation review plus code review is
    required before that capability can be implemented.
    """
    environ = environ if environ is not None else os.environ
    demo_mode = _read_bool("CARDIAC_MRI_DEMO_MODE", True, environ)
    real_inference = _read_bool("CARDIAC_MRI_REAL_INFERENCE", False, environ)
    if not demo_mode or real_inference:
        raise ValueError(
            "This application release is synthetic-demo-only. Keep "
            "CARDIAC_MRI_DEMO_MODE=true and CARDIAC_MRI_REAL_INFERENCE=false."
        )
    return AppMode(demo_mode=True, real_inference_enabled=False)
