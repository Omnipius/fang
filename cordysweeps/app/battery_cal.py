# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Single source of truth for Neato battery calibration profiles."""

import math
import os
from typing import Optional

def _env_float(name: str, default: float) -> tuple[float, bool]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default, False
    try:
        val = float(raw.strip())
    except ValueError:
        return default, False
    return (val, True) if math.isfinite(val) else (default, False)


BATT_EMPTY_RAW_PCT, _EMPTY_RAW_EXPLICIT = _env_float("NEATO_BATT_EMPTY_RAW_PCT", 10.0)
BATT_FULL_RAW_PCT, _FULL_RAW_EXPLICIT = _env_float("NEATO_BATT_FULL_RAW_PCT", 100.0)
_INIT_EMPTY_RAW_PCT = BATT_EMPTY_RAW_PCT
_INIT_FULL_RAW_PCT = BATT_FULL_RAW_PCT
BATT_PROFILE = os.environ.get("NEATO_BATT_PROFILE", "liion_standard").strip().lower() or "liion_standard"
BATT_CHARGE_DONE_MA, _ = _env_float("NEATO_BATT_CHARGE_DONE_MA", 300.0)

_BATT_RAW_CURVE = (
    (40.0, 0.0),
    (55.0, 14.0),
    (65.0, 28.0),
    (74.0, 45.0),
    (85.0, 72.0),
    (100.0, 100.0),
)

BATTERY_PROFILES = {
    "neato_d3_liion_degraded": _BATT_RAW_CURVE,
    "liion_standard": (
        (10.0, 0.0),
        (20.0, 12.0),
        (50.0, 48.0),
        (80.0, 82.0),
        (100.0, 100.0),
    ),
    "nimh_gen2": (
        (15.0, 0.0),
        (30.0, 18.0),
        (55.0, 50.0),
        (80.0, 80.0),
        (100.0, 100.0),
    ),
}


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
    return math.isclose(eff_full, 100.0, abs_tol=1e-9) and (
        math.isclose(eff_empty, 40.0, abs_tol=1e-9) or math.isclose(eff_empty, 10.0, abs_tol=1e-9)
    )


def _rescale_curve(curve: tuple, eff_empty: float, eff_full: float) -> tuple:
    lo0, hi0 = curve[0][0], curve[-1][0]
    if math.isclose(eff_empty, lo0, abs_tol=1e-6) and math.isclose(eff_full, hi0, abs_tol=1e-6):
        return curve
    old_span, new_span = max(1.0, hi0 - lo0), max(1.0, eff_full - eff_empty)
    return tuple((eff_empty + ((x - lo0) / old_span) * new_span, y) for x, y in curve)


def _selected_curve(profile_name: str, eff_empty: float, eff_full: float):
    if profile_name == "custom" or profile_name not in BATTERY_PROFILES:
        return None
    return _rescale_curve(BATTERY_PROFILES[profile_name], eff_empty, eff_full)


def _linear_battery_pct(raw: float, eff_empty: float, eff_full: float) -> float:
    span = max(1.0, eff_full - eff_empty)
    return round(max(0.0, min(100.0, ((raw - eff_empty) / span) * 100.0)), 1)


def _resolve_profile(profile: Optional[str]) -> str:
    return (BATT_PROFILE if profile is None else str(profile)).strip().lower()


def _schema_default_empty(env_val: float, full_val: float, prof: str) -> bool:
    return prof in BATTERY_PROFILES and math.isclose(env_val, 10.0, abs_tol=1e-9) and math.isclose(full_val, 100.0, abs_tol=1e-9)


def _use_profile_default(explicit_flag: bool, env_val: float, init_val: float, prof: str, idx: int) -> bool:
    if not math.isclose(env_val, init_val, abs_tol=1e-9):
        return False
    if (not explicit_flag) and prof in BATTERY_PROFILES:
        return True
    return idx == 0 and _schema_default_empty(env_val, BATT_FULL_RAW_PCT, prof)


def _default_bound(explicit_flag: bool, env_val: float, init_val: float, prof: str, idx: int) -> float:
    if _use_profile_default(explicit_flag, env_val, init_val, prof, idx):
        return BATTERY_PROFILES[prof][idx][0]
    return env_val


def _fallback_bounds_if_invalid(eff_empty: float, eff_full: float, prof: str) -> tuple:
    if math.isfinite(eff_empty) and math.isfinite(eff_full) and eff_empty >= eff_full:
        curve = BATTERY_PROFILES.get(prof)
        return (curve[0][0], curve[-1][0]) if curve else (10.0, 100.0)
    return eff_empty, eff_full


def _resolve_batt_bounds(empty_raw: Optional[float], full_raw: Optional[float], prof: str = "") -> tuple:
    eff_empty = _default_bound(_EMPTY_RAW_EXPLICIT, BATT_EMPTY_RAW_PCT, _INIT_EMPTY_RAW_PCT, prof, 0) if empty_raw is None else float(empty_raw)
    eff_full = _default_bound(_FULL_RAW_EXPLICIT, BATT_FULL_RAW_PCT, _INIT_FULL_RAW_PCT, prof, -1) if full_raw is None else float(full_raw)
    return _fallback_bounds_if_invalid(eff_empty, eff_full, prof)


def _eval_battery_pct(raw: float, eff_empty: float, eff_full: float, prof: str) -> float:
    if prof in ("raw", "direct"):
        return round(max(0.0, min(100.0, raw)), 1)
    curve = _selected_curve(prof, eff_empty, eff_full)
    if curve is not None:
        return round(max(0.0, min(100.0, _interp_curve(raw, curve))), 1)
    return _linear_battery_pct(raw, eff_empty, eff_full)


def _clean_lower(rec: dict, key: str) -> str:
    return str(rec.get(key) or "").strip().lower() if isinstance(rec, dict) else ""


VALID_BATTERY_PROFILES = frozenset(("raw", "direct", "liion_standard", "neato_d3_liion_degraded", "nimh_gen2", "custom", "linear"))


def validate_battery_profile(raw) -> str:
    """Validate an optional per-robot battery_profile name."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("battery_profile must be a string")
    s = raw.strip().lower()
    if s and s not in VALID_BATTERY_PROFILES:
        raise ValueError(f"Unsupported battery_profile '{s}'")
    return s


def _ros2_env_battery_profile(environ=None) -> str:
    env = os.environ if environ is None else environ
    return str(env.get("NEATO_ROS2_BATT_PROFILE") or "").strip().lower() or "raw"


def battery_profile_for_robot(rec: dict, is_ros2: bool = False, environ=None) -> str:
    """Resolve effective battery calibration profile name for a robot record."""
    if (prof := _clean_lower(rec, "battery_profile")): return prof
    if is_ros2: return _ros2_env_battery_profile(environ)
    return "raw" if _clean_lower(rec, "model") in ("generic_round", "generic_rect") else ""


def effective_battery_profile(rec: dict, environ=None) -> str:
    """Resolve effective battery calibration profile including backend/model defaults."""
    from robot_tuning_env import normalize_robot_backend
    if not isinstance(rec, dict):
        return ""
    bk = normalize_robot_backend(rec.get("robot_backend"), rec.get("model", ""), environ=environ)
    return battery_profile_for_robot(rec, is_ros2=(bk == "ros2_cmd_vel"), environ=environ)


def battery_profile_changed(existing: dict, body: dict) -> bool:
    """Return True when body changes the effective battery profile compared to existing."""
    if not isinstance(existing, dict) or not isinstance(body, dict) or "battery_profile" not in body:
        return False
    return effective_battery_profile({**existing, **body}) != effective_battery_profile(existing)


def calibrate_battery_pct(
    raw_pct: float,
    empty_raw: Optional[float] = None,
    full_raw: Optional[float] = None,
    profile: Optional[str] = None,
) -> float:
    """Rescale raw Neato FuelPercent to 0-100% using the selected profile curve or linear bounds."""
    raw = float(raw_pct)
    prof = _resolve_profile(profile)
    eff_empty, eff_full = _resolve_batt_bounds(empty_raw, full_raw, prof)
    if not _battery_inputs_finite(raw, eff_empty, eff_full):
        return 0.0
    return _eval_battery_pct(raw, eff_empty, eff_full, prof)


def parse_finite_float(raw):
    """Parse a finite float while rejecting booleans and malformed values."""
    if isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def parse_vext_volts(raw):
    """Parse finite external charger voltage in [0.0, 100.0] V, else None."""
    val = parse_finite_float(raw)
    return val if (val is not None and 0.0 <= val <= 100.0) else None


_EXT_PWR_TRUE = frozenset(("1", "1.0", "true", "on"))
_EXT_PWR_FALSE = frozenset(("0", "0.0", "false", "off"))


def parse_ext_pwr_flag(raw):
    """Parse ExtPwrPresent cleanly across int/float/bool strings, returning 1, 0, or None."""
    low = str("" if raw is None else raw).strip().lower()
    if low in _EXT_PWR_TRUE:
        return 1
    return 0 if low in _EXT_PWR_FALSE else None


def has_valid_power_kv(kv) -> bool:
    """Return True when kv contains a valid ExtPwrPresent flag or VExtV voltage."""
    if not isinstance(kv, dict):
        return False
    return parse_ext_pwr_flag(kv.get("ExtPwrPresent")) is not None or parse_vext_volts(kv.get("VExtV")) is not None


def has_valid_charger_kv(kv) -> bool:
    """Return True when kv contains valid power telemetry or a finite FuelPercent in [0, 100]."""
    if not isinstance(kv, dict):
        return False
    if has_valid_power_kv(kv):
        return True
    fuel = parse_finite_float(kv.get("FuelPercent"))
    return fuel is not None and 0.0 <= fuel <= 100.0


def _strict_bit_val(raw):
    s = "" if raw is None else str(raw).strip()
    return int(s) if s in ("0", "1") else None


def _present_wheel_drop_bits(kv: dict) -> list:
    return [_strict_bit_val(kv.get(k)) for k in ("SNSR_LEFT_WHEEL_EXTENDED", "SNSR_RIGHT_WHEEL_EXTENDED") if k in kv]


def parse_wheel_drop_kv(kv) -> tuple:
    """Return (valid, dropped) strictly requiring both wheel-drop keys with '0'/'1' values."""
    if not isinstance(kv, dict):
        return False, False
    bits = _present_wheel_drop_bits(kv)
    if len(bits) != 2 or None in bits:
        return False, False
    return True, 1 in bits
