# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure metadata and coordinate validation helpers for ZonesManager."""

import math


def _is_real_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _parse_finite_float(val, label: str) -> float:
    if not _is_real_num(val):
        raise ValueError(f"Invalid map {label}")
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid map {label}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"Invalid map {label}")
    return fv


def pos_nonbool_int(val, label: str) -> int:
    fv = _parse_finite_float(val, label)
    if not fv.is_integer():
        raise ValueError(f"Invalid map {label}")
    iv = int(fv) if abs(fv) <= 1e6 else 0
    if iv <= 0:
        raise ValueError(f"Invalid map {label}")
    return iv


def pos_nonbool_float(val, label: str) -> float:
    fv = _parse_finite_float(val, label)
    if fv <= 0.0:
        raise ValueError(f"Invalid map {label}")
    return fv


def _pair_is_nonbool(pt) -> bool:
    return isinstance(pt, (list, tuple)) and len(pt) >= 2 and _is_real_num(pt[0]) and _is_real_num(pt[1])


def valid_centroid_pt(pt):
    if not _pair_is_nonbool(pt):
        return None
    try:
        fx, fy = float(pt[0]), float(pt[1])
    except (TypeError, ValueError, OverflowError):
        return None
    return (fx, fy) if (math.isfinite(fx) and math.isfinite(fy)) else None


def poly_centroid(poly: list) -> list:
    raw = poly if isinstance(poly, list) else []
    pts = list(filter(lambda p: p is not None, map(valid_centroid_pt, raw)))
    if not pts:
        return [0.0, 0.0]
    n = len(pts)
    return [round(sum(p[0] for p in pts) / n, 3), round(sum(p[1] for p in pts) / n, 3)]


def keepout_origin(meta: dict) -> tuple:
    pt = valid_centroid_pt(meta.get("origin"))
    if pt is None:
        raise ValueError("Invalid map origin for keepout mask")
    return pt


_FALSE_ENABLED_STRS = ("", "0", "false", "no", "off")


def _val_is_enabled(val) -> bool:
    if val is None or isinstance(val, bool):
        return bool(val)
    if isinstance(val, (int, float)):
        return bool(val) and math.isfinite(float(val))
    return str(val).strip().lower() not in _FALSE_ENABLED_STRS


def zone_is_enabled(z) -> bool:
    """Return True if z is a dict whose enabled flag is truthy (defaults True when omitted)."""
    return isinstance(z, dict) and _val_is_enabled(z.get("enabled", True))


def keepout_meta_params(meta: dict) -> tuple:
    if not isinstance(meta, dict):
        raise ValueError("Invalid map metadata for keepout mask")
    w = pos_nonbool_int(meta.get("width"), "width")
    h = pos_nonbool_int(meta.get("height"), "height")
    res = pos_nonbool_float(meta.get("resolution"), "resolution")
    if res < 1e-4 or (w * h) > 400_000_000:
        raise ValueError("Invalid map metadata bounds for keepout mask")
    return (w, h, res, *keepout_origin(meta))
