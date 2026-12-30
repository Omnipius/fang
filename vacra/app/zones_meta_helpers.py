# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure metadata and coordinate validation helpers for ZonesManager."""

import math
import re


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


_ASCII_WS = " \t\r\n\f\v"
_FALSE_ENABLED_STRS = ("", "0", "false", "no", "off")
_NON_FINITE_RE = re.compile(r"^[+-]?(?:inf(?:inity)?|nan)$")
_RADIX_PREFIXES = {"0x": 16, "0b": 2, "0o": 8}
_RADIX_RES = {
    16: re.compile(r"^[0-9a-f]+(?:_[0-9a-f]+)*$"),
    2: re.compile(r"^[01]+(?:_[01]+)*$"),
    8: re.compile(r"^[0-7]+(?:_[0-7]+)*$"),
}
_DEC_NUM_RE = re.compile(r"^[+-]?(?:[0-9]+(?:_[0-9]+)*(?:\.(?:[0-9]+(?:_[0-9]+)*)?)?|\.[0-9]+(?:_[0-9]+)*)(?:e[+-]?[0-9]+(?:_[0-9]+)*)?$")


def _parse_radix_enabled(norm: str):
    stripped = norm[1:] if norm[:1] in "+-" else norm
    base = _RADIX_PREFIXES.get(stripped[:2])
    if base is None:
        return None
    body = stripped[2:]
    if not _RADIX_RES[base].match(body):
        return True
    return bool(int(body.replace("_", ""), base))


def _float_str_is_enabled(norm: str) -> bool:
    if not _DEC_NUM_RE.match(norm):
        return True
    try:
        fv = float(norm.replace("_", ""))
    except (ValueError, OverflowError):
        return False
    return math.isfinite(fv) and bool(fv)


def _str_is_enabled(val: str) -> bool:
    norm = val.strip(_ASCII_WS).lower()
    if norm in _FALSE_ENABLED_STRS or _NON_FINITE_RE.match(norm):
        return False
    rad = _parse_radix_enabled(norm)
    return _float_str_is_enabled(norm) if rad is None else rad


def _float_is_enabled(val: float) -> bool:
    return math.isfinite(val) and bool(val)


def _val_is_enabled(val) -> bool:
    if val is None or isinstance(val, int):
        return bool(val)
    if isinstance(val, float):
        return _float_is_enabled(val)
    return _str_is_enabled(val) if isinstance(val, str) else bool(val)


def zone_is_enabled(z) -> bool:
    """Return True if z is a dict whose enabled flag is truthy (defaults True when omitted)."""
    return isinstance(z, dict) and _val_is_enabled(z.get("enabled", True))


def _check_keepout_bounds(w: int, h: int, res: float) -> None:
    if not (1e-4 <= res <= 10.0) or max(w, h) > 20_000 or (w * h) > 50_000_000:
        raise ValueError("Invalid map metadata bounds for keepout mask")


def keepout_meta_params(meta: dict) -> tuple:
    if not isinstance(meta, dict):
        raise ValueError("Invalid map metadata for keepout mask")
    w = pos_nonbool_int(meta.get("width"), "width")
    h = pos_nonbool_int(meta.get("height"), "height")
    res = pos_nonbool_float(meta.get("resolution"), "resolution")
    _check_keepout_bounds(w, h, res)
    return (w, h, res, *keepout_origin(meta))


_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def normalize_room_color(color):
    """Validate and normalize an optional #RRGGBB room color string."""
    if color is None:
        return None
    if not isinstance(color, str):
        raise TypeError("Expected string")
    clean = color.strip()
    if not clean:
        return None
    if not _HEX_COLOR_RE.match(clean):
        raise ValueError("Room color must be a #RRGGBB hex color")
    return clean.lower()


_ROOM_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug_room_token(val) -> str:
    return _ROOM_SLUG_RE.sub("_", str(val or "").strip().lower()).strip("_")


def _zone_matches_tokens(z: dict, exact_ids: set, fallback_slugs: set) -> bool:
    zid = z.get("id")
    if isinstance(zid, str) and zid in exact_ids:
        return True
    return bool(fallback_slugs and _slug_room_token(z.get("name")) in fallback_slugs)


def _valid_zone_dicts(all_zones: list) -> list:
    return [z for z in (all_zones or []) if isinstance(z, dict)]


def _existing_zone_ids(valid: list) -> set:
    return {z["id"] for z in valid if isinstance(z.get("id"), str)}


def _split_zone_tokens(zone_ids, existing_ids: set) -> tuple:
    exact_ids = {tok for tok in zone_ids if tok in existing_ids}
    fallback_slugs = {_slug_room_token(tok) for tok in zone_ids if tok not in existing_ids}
    fallback_slugs.discard("")
    return exact_ids, fallback_slugs


def select_cleaning_zones(all_zones: list, zone_ids) -> list:
    """Select cleaning zones by exact ID first, falling back to room name or slug."""
    valid = _valid_zone_dicts(all_zones)
    if zone_ids is None:
        return list(valid)
    exact_ids, fallback_slugs = _split_zone_tokens(zone_ids, _existing_zone_ids(valid))
    return [z for z in valid if _zone_matches_tokens(z, exact_ids, fallback_slugs)]


def keepout_px_pt(v, h: int, res: float, ox: float, oy: float):
    """Convert a world [x, y] vertex to bounded keep-out mask pixel coordinates."""
    pt = valid_centroid_pt(v)
    if pt is None:
        return None
    try:
        px = int(round((pt[0] - ox) / res))
        py = h - 1 - int(round((pt[1] - oy) / res))
    except (ValueError, TypeError, OverflowError):
        return None
    return (px, py) if (abs(px) <= 10_000_000 and abs(py) <= 10_000_000) else None


def keepout_px_pts(polygon: list, h: int, res: float, ox: float, oy: float):
    """Convert a keep-out polygon into pixel coordinates, returning [] if invalid."""
    pts = [keepout_px_pt(v, h, res, ox, oy) for v in polygon]
    if any(p is None for p in pts) or len(pts) < 3:
        return []
    return pts


def keepout_enabled_poly(z):
    """Return the polygon list for an enabled keep-out dict, else None."""
    if not zone_is_enabled(z):
        return None
    poly = z.get("polygon")
    return poly if isinstance(poly, list) else None


def draw_keepout_poly(draw, z: dict, h: int, res: float, ox: float, oy: float) -> int:
    """Rasterize one enabled keep-out polygon onto draw, returning 1 if drawn."""
    poly = keepout_enabled_poly(z) if res > 0.0 else None
    if not poly:
        return 0
    pts = keepout_px_pts(poly, h, res, ox, oy)
    if not pts:
        import logging
        logging.getLogger("zones_manager").warning("Skipping keep-out zone %r: malformed or insufficient polygon vertices", z.get("id"))
        return 0
    draw.polygon(pts, fill=0, outline=0)
    return 1
