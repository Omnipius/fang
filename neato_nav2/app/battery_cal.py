# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Single source of truth for Neato battery calibration (piecewise cliff-safe curve)."""

import math
import os
from typing import Optional

BATT_EMPTY_RAW_PCT = float(os.environ.get("NEATO_BATT_EMPTY_RAW_PCT", "40.0"))
BATT_FULL_RAW_PCT = float(os.environ.get("NEATO_BATT_FULL_RAW_PCT", "100.0"))
_BATT_RAW_CURVE = (
    (40.0, 0.0),
    (55.0, 14.0),
    (65.0, 28.0),
    (74.0, 45.0),
    (85.0, 72.0),
    (100.0, 100.0),
)


def _interp_seg(x: float, pts: tuple) -> float:
    p0, p1 = next((a, b) for a, b in zip(pts, pts[1:]) if x <= b[0])
    return p0[1] + (x - p0[0]) * (p1[1] - p0[1]) / (p1[0] - p0[0])


def _interp_curve(x: float, pts: tuple) -> float:
    if not math.isfinite(x):
        return 0.0
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    return _interp_seg(x, pts)


def _battery_inputs_finite(raw: float, eff_empty: float, eff_full: float) -> bool:
    return math.isfinite(raw) and math.isfinite(eff_empty) and math.isfinite(eff_full)


def _is_default_battery_range(eff_empty: float, eff_full: float) -> bool:
    return math.isclose(eff_empty, 40.0, abs_tol=1e-9) and math.isclose(eff_full, 100.0, abs_tol=1e-9)


def calibrate_battery_pct(
    raw_pct: float,
    empty_raw: Optional[float] = None,
    full_raw: Optional[float] = None,
) -> float:
    """Rescale raw Neato FuelPercent to 0-100% using piecewise cliff-safe curve or custom bounds."""
    raw = float(raw_pct)
    eff_empty = BATT_EMPTY_RAW_PCT if empty_raw is None else float(empty_raw)
    eff_full = BATT_FULL_RAW_PCT if full_raw is None else float(full_raw)
    if not _battery_inputs_finite(raw, eff_empty, eff_full):
        return 0.0
    if _is_default_battery_range(eff_empty, eff_full):
        return round(max(0.0, min(100.0, _interp_curve(raw, _BATT_RAW_CURVE))), 1)
    span = max(1.0, eff_full - eff_empty)
    return round(max(0.0, min(100.0, ((raw - eff_empty) / span) * 100.0)), 1)
