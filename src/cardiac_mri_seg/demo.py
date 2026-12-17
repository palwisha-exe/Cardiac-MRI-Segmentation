"""Deterministic synthetic illustration for the public demo (not ACDC data)."""

from __future__ import annotations

import numpy as np


def make_synthetic_scene(slice_index: int = 1, size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return a generated grayscale scene and label map for UI illustration only.

    The shapes are abstract and are neither patient images nor model predictions.
    Labels follow the project convention: background=0, RV=1, MYO=2, LV=3.
    """
    if size < 64:
        raise ValueError("size must be at least 64 pixels")
    if slice_index not in (0, 1, 2):
        raise ValueError("slice_index must be 0, 1, or 2")
    yy, xx = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    shift = (slice_index - 1) * 0.045
    # Abstract ring and chamber shapes, deliberately schematic.
    lv_outer = ((xx + 0.12) / 0.36) ** 2 + ((yy - shift) / 0.48) ** 2 <= 1
    lv_inner = ((xx + 0.12) / 0.23) ** 2 + ((yy - shift) / 0.34) ** 2 <= 1
    myo = lv_outer & ~lv_inner
    lv = lv_inner
    rv = ((xx - 0.38) / 0.22) ** 2 + ((yy + 0.05 + shift) / 0.36) ** 2 <= 1
    labels = np.zeros((size, size), dtype=np.uint8)
    labels[rv] = 1
    labels[myo] = 2
    labels[lv] = 3
    rng = np.random.default_rng(8173 + slice_index)
    texture = np.exp(-2.2 * (xx**2 + yy**2)) * 0.35
    signal = np.where(labels == 0, 0.12 + texture, 0.48 + texture)
    signal = signal + rng.normal(0, 0.025, (size, size))
    return np.clip(signal, 0, 1).astype(np.float32), labels
