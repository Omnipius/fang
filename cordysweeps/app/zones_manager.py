#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Persistent management of wall-to-wall room dividers and Keep-Out polygons."""

import copy
import json
import math
import os
import re
import threading

import numpy as np
from PIL import Image, ImageDraw

from zones_meta_helpers import keepout_meta_params, keepout_origin, normalize_room_color, poly_centroid, valid_centroid_pt, zone_is_enabled
from room_partition import ROOM_PALETTE, merge_cleaning_zone_fields, migrate_legacy_dividers, partition_rooms_data, snap_divider_endpoints_to_walls
from web.paths import active_paths

DEFAULT_ZONES_PATH = active_paths()["zones_json"]

DEFAULT_CLEANING_ZONES = []


def _clean_opt_str(val, default: str = "") -> str:
    if val is None:
        return default
    if not isinstance(val, str):
        raise TypeError("Expected string")
    return val.strip()


def _parse_enabled(val, default: bool) -> bool:
    from web.routes_map_helpers import parse_bool_opt
    return parse_bool_opt({"enabled": val}, "enabled", default)


def _slugify(name: str, fallback: str = "zone") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    if slug == "all":
        return f"{fallback or 'zone'}_all"
    return slug or fallback


def _atomic_write_bytes(path: str, payload: bytes):
    from web.atomic_io import atomic_write_bytes
    atomic_write_bytes(path, payload)


def _atomic_write_text(path: str, text: str):
    _atomic_write_bytes(path, text.encode("utf-8"))


def _validate_zone_id(raw_id: str) -> str:
    if raw_id in (".", ".."):
        raise ValueError("Zone id cannot be '.' or '..'")
    if raw_id and not re.fullmatch(r"[A-Za-z0-9._-]+", raw_id):
        raise ValueError("Zone id may only contain letters, digits, '.', '_', and '-'")
    return raw_id


def _parse_finite_num(val, label: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{label} vertices must be finite numbers")
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} vertices must be finite numbers") from exc
    if not math.isfinite(num):
        raise ValueError(f"{label} vertices must be finite numbers")
    if abs(num) > 1e4:
        raise ValueError(f"{label} coordinates must be within [-10000, 10000] m")
    return round(num, 3)


def _parse_coord_pair(pt, label: str) -> list:
    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
        raise ValueError(f"Each {label.lower()} vertex must be [x, y]")
    return [_parse_finite_num(pt[0], label), _parse_finite_num(pt[1], label)]


class ZonesManager:
    """Thread-safe CRUD store for room dividers, partitioned rooms, and Keep-Out polygons."""

    def __init__(self, path: str = None):
        self.path = path if path is not None else active_paths()["zones_json"]
        self.lock = threading.RLock()
        self._corrupt_on_disk = False
        self.data = self._load_or_init()

    def _default_data(self) -> dict:
        return {"cleaning_zones": copy.deepcopy(DEFAULT_CLEANING_ZONES), "keepout_zones": [], "brush_off_zones": [], "room_dividers": [], "room_labels": []}
    def _ensure_list_field(self, key: str) -> list:
        if not isinstance(self.data.get(key), list): self.data[key] = []
        return self.data[key]

    @staticmethod
    def _dict_list_or_empty(raw) -> list: return [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []
    @classmethod
    def _normalize_loaded_lists(cls, loaded: dict) -> dict:
        for key in ("cleaning_zones", "keepout_zones", "brush_off_zones", "room_labels"): loaded[key] = cls._dict_list_or_empty(loaded.get(key))
        if "room_dividers" in loaded: loaded["room_dividers"] = cls._dict_list_or_empty(loaded.get("room_dividers"))
        return loaded

    def _try_load_existing(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
        except Exception:
            return None
        if not isinstance(loaded, dict):
            return None
        # Leave absent room_dividers unset until recompute_rooms runs legacy migration
        return self._normalize_loaded_lists(loaded)

    def _load_or_init(self) -> dict:
        with self.lock:
            if os.path.exists(self.path):
                loaded = self._try_load_existing()
                if loaded is not None:
                    return loaded
                import logging
                logging.getLogger("zones_manager").warning("zones.json at %s is corrupt or unreadable; refusing to overwrite", self.path)
                self._corrupt_on_disk = True
                return self._default_data()
            data = self._default_data()
            self._save_locked(data)
            return data

    def _save_locked(self, data: dict = None):
        if getattr(self, "_corrupt_on_disk", False):
            raise RuntimeError("zones.json is corrupt or unreadable; refusing to overwrite")
        payload = self.data if data is None else data
        _atomic_write_text(self.path, json.dumps(payload, indent=2) + "\n")
        if data is not None:
            self.data = data

    def _save_or_restore(self, prev: dict):
        try:
            self._save_locked()
        except Exception:
            self.data = prev
            raise

    def get_all(self) -> dict:
        with self.lock:
            out = copy.deepcopy(self.data)
            out.setdefault("brush_off_zones", [])
            out.setdefault("room_dividers", [])
            out.setdefault("room_labels", [])
            return out

    def _unique_id(self, base: str, existing_ids: set) -> str:
        if base not in existing_ids:
            return base
        idx = 2
        while f"{base}_{idx}" in existing_ids:
            idx += 1
        return f"{base}_{idx}"

    @staticmethod
    def _parse_poly_vertex(pt) -> list:
        return _parse_coord_pair(pt, "Polygon")

    def _clean_polygon(self, poly) -> list:
        if not isinstance(poly, list) or len(poly) < 3:
            raise ValueError("Polygon must have at least 3 [x, y] vertices")
        return [self._parse_poly_vertex(pt) for pt in poly]

    @staticmethod
    def _parse_divider_pt(pt) -> list: return _parse_coord_pair(pt, "Divider")
    def _clean_divider_points(self, points) -> list:
        if not isinstance(points, list) or len(points) < 2: raise ValueError("Divider must have at least 2 [x, y] points")
        return [self._parse_divider_pt(pt) for pt in points]
    @staticmethod
    def _find_idx_by_id(entries: list, item_id: str) -> int:
        return next((i for i, z in enumerate(entries) if isinstance(z, dict) and z.get("id") == item_id), -1)

    def _replace_zone_by_id(self, existing: list, zid: str, entry: dict):
        idx = self._find_idx_by_id(existing, zid)
        if idx < 0:
            return None
        prev = copy.deepcopy(self.data)
        existing[idx] = entry
        self._save_or_restore(prev)
        return copy.deepcopy(entry)

    @staticmethod
    def _taken_ids(existing: list) -> set: return {z.get("id") for z in existing if isinstance(z, dict) and z.get("id")}
    def _resolve_poly_fields(self, zone: dict, prev) -> tuple:
        if prev is None: return _parse_enabled(zone.get("enabled"), True), self._clean_polygon(zone.get("polygon"))
        en = _parse_enabled(zone["enabled"], True) if "enabled" in zone else zone_is_enabled(prev)
        return en, self._clean_polygon(zone["polygon"]) if "polygon" in zone else copy.deepcopy(prev.get("polygon", []))
    def _lookup_existing_poly(self, existing: list, raw_id: str, default_name: str, preserve_missing: bool):
        if not preserve_missing: return None
        prev = self._find_by_id(existing, raw_id) if raw_id else None
        if prev is None: raise KeyError(f"{default_name} '{raw_id}' not found")
        return prev
    def _build_poly_zone_entry(self, default_name: str, slug_fb: str, zone: dict, existing: list, preserve_missing: bool = False) -> tuple:
        name, raw_id = _clean_opt_str(zone.get("name"), default_name) or default_name, _validate_zone_id(_clean_opt_str(zone.get("id"), ""))
        prev = self._lookup_existing_poly(existing, raw_id, default_name, preserve_missing)
        zid = raw_id or self._unique_id(_slugify(name, slug_fb), self._taken_ids(existing))
        en, poly = self._resolve_poly_fields(zone, prev); return raw_id, {"id": zid, "name": name, "enabled": en, "polygon": poly}
    def _upsert_poly_zone(self, key: str, default_name: str, slug_fb: str, zone: dict, update_only: bool = False) -> dict:
        with self.lock:
            prev, existing = copy.deepcopy(self.data), self._ensure_list_field(key)
            raw_id, entry = self._build_poly_zone_entry(default_name, slug_fb, zone, existing, preserve_missing=update_only)
            replaced = self._replace_zone_by_id(existing, entry["id"], entry) if raw_id else None
            if replaced is not None: return replaced
            if update_only: raise KeyError(f"{default_name} '{raw_id or entry['id']}' not found")
            existing.append(entry); self._save_or_restore(prev); return copy.deepcopy(entry)

    def _toggle_poly_locked(self, key: str, zone_id: str, enabled):
        prev = copy.deepcopy(self.data)
        z = self._find_by_id(self._ensure_list_field(key), zone_id)
        if z is None:
            return None
        cur = zone_is_enabled(z)
        z["enabled"] = (not cur) if enabled is None else _parse_enabled(enabled, cur)
        self._save_or_restore(prev)
        return copy.deepcopy(z)

    def _toggle_poly_zone(self, key: str, label: str, zone_id: str, enabled=None) -> dict:
        with self.lock:
            toggled = self._toggle_poly_locked(key, zone_id, enabled)
        if toggled is None:
            raise KeyError(f"{label} '{zone_id}' not found")
        return toggled

    def _delete_poly_zone(self, key: str, zone_id: str) -> bool:
        with self.lock:
            prev = copy.deepcopy(self.data)
            existing = self._ensure_list_field(key)
            before = len(existing)
            self.data[key] = [z for z in existing if not isinstance(z, dict) or z.get("id") != zone_id]
            if len(self.data[key]) == before:
                return False
            self._save_or_restore(prev)
            return True

    def upsert_keepout(self, zone: dict, update_only: bool = False) -> dict: return self._upsert_poly_zone("keepout_zones", "Keep-Out", "keepout", zone, update_only=update_only)
    def toggle_keepout(self, zone_id: str, enabled=None) -> dict: return self._toggle_poly_zone("keepout_zones", "Keep-out zone", zone_id, enabled)
    def delete_keepout(self, zone_id: str) -> bool: return self._delete_poly_zone("keepout_zones", zone_id)
    def upsert_brush_off(self, zone: dict, update_only: bool = False) -> dict: return self._upsert_poly_zone("brush_off_zones", "Brush-Off", "brush_off", zone, update_only=update_only)
    def toggle_brush_off(self, zone_id: str, enabled=None) -> dict: return self._toggle_poly_zone("brush_off_zones", "Brush-off zone", zone_id, enabled)
    def delete_brush_off(self, zone_id: str) -> bool: return self._delete_poly_zone("brush_off_zones", zone_id)

    def _replace_cleaning_zone_locked(self, existing: list, zid: str, entry: dict, zone: dict = None):
        idx = self._find_idx_by_id(existing, zid)
        if idx < 0:
            return None
        prev = copy.deepcopy(self.data)
        if zone is not None:
            merge_cleaning_zone_fields(existing[idx], entry, zone)
        existing[idx] = entry
        self._sync_renamed_label(zid, zid, entry["name"], entry["color"] if entry.get("color_custom") else "", entry)
        self._save_or_restore(prev)
        return copy.deepcopy(entry)

    def _resolve_cleaning_zone_id(self, zone: dict, name: str, existing: list) -> str:
        raw_id = _validate_zone_id(_clean_opt_str(zone.get("id"), ""))
        taken = {z.get("id") for z in existing if isinstance(z, dict) and z.get("id")}
        return raw_id or self._unique_id(_slugify(name, "zone"), taken)

    def _new_cleaning_zone_entry(self, zone: dict, existing: list) -> dict:
        name = _clean_opt_str(zone.get("name"), "Zone") or "Zone"
        color = normalize_room_color(zone.get("color")) or ROOM_PALETTE[len(existing) % len(ROOM_PALETTE)]
        return {"id": self._resolve_cleaning_zone_id(zone, name, existing), "name": name, "color": color, "polygon": self._clean_polygon(zone.get("polygon"))}

    def upsert_cleaning_zone(self, zone: dict) -> dict:
        with self.lock:
            prev = copy.deepcopy(self.data)
            existing = self._ensure_list_field("cleaning_zones")
            entry = self._new_cleaning_zone_entry(zone, existing)
            replaced = self._replace_cleaning_zone_locked(existing, entry["id"], entry, zone)
            if replaced is not None:
                return replaced
            existing.append(entry)
            self._save_or_restore(prev)
            return copy.deepcopy(entry)

    def delete_cleaning_zone(self, zone_id: str) -> bool:
        with self.lock:
            prev = copy.deepcopy(self.data)
            existing = self._ensure_list_field("cleaning_zones")
            before = len(existing)
            self.data["cleaning_zones"] = [z for z in existing if not isinstance(z, dict) or z.get("id") != zone_id]
            if len(self.data["cleaning_zones"]) == before:
                return False
            self._save_or_restore(prev)
            return True

    def clear_cleaning_zones(self) -> dict:
        with self.lock:
            prev = copy.deepcopy(self.data)
            self.data["cleaning_zones"] = []
            self._save_or_restore(prev)
            return copy.deepcopy(self.data)

    def reset_default_rooms(self) -> dict:
        return self.clear_cleaning_zones()

    def _migrate_legacy_dividers(self, main_free: np.ndarray, meta: dict):
        migrate_legacy_dividers(self.data, main_free, meta, _slugify)

    @staticmethod
    def _default_map_pgm(map_pgm: str = None) -> str:
        if map_pgm:
            return map_pgm
        from web.paths import active_paths
        return active_paths()["map_pgm"]

    def _partition_rooms_locked(self, meta: dict, mp: str) -> tuple:
        had_prev = bool(self.data.get("cleaning_zones") or self.data.get("room_labels"))
        new_zones = partition_rooms_data(self.data, meta, mp, _slugify, self._unique_id)
        return new_zones, bool(new_zones or (had_prev and not self.data.get("cleaning_zones")))

    def recompute_rooms(self, meta: dict, map_pgm: str = None) -> list:
        """Partition the cleanable floor mask along wall-to-wall dividers into wall-hugging rooms."""
        mp = self._default_map_pgm(map_pgm)
        with self.lock:
            prev = copy.deepcopy(self.data)
            try:
                new_zones, should_save = self._partition_rooms_locked(meta, mp)
                if should_save:
                    self._save_locked()
                return copy.deepcopy(new_zones)
            except Exception:
                self.data = prev
                raise

    def _recompute_and_save_locked(self, prev: dict, meta: dict, mp: str) -> list:
        try:
            zones, _ = self._partition_rooms_locked(meta, mp)
            self._save_locked()
            return copy.deepcopy(zones)
        except Exception:
            self.data = prev
            raise

    def add_divider(self, points: list, meta: dict, map_pgm: str = None) -> dict:
        pts, mp = self._clean_divider_points(points), self._default_map_pgm(map_pgm)
        with self.lock:
            prev = copy.deepcopy(self.data)
            divs = self._ensure_list_field("room_dividers")
            pts = snap_divider_endpoints_to_walls(pts, divs, meta, mp)
            did = self._unique_id("div", {d.get("id") for d in divs if isinstance(d, dict) and d.get("id")})
            created = {"id": did, "points": pts}
            divs.append(created)
            zones = self._recompute_and_save_locked(prev, meta, mp)
            return {"divider": copy.deepcopy(created), "cleaning_zones": zones}

    def delete_divider(self, div_id: str, meta: dict, map_pgm: str = None) -> tuple:
        mp = self._default_map_pgm(map_pgm)
        with self.lock:
            prev = copy.deepcopy(self.data)
            divs = self._ensure_list_field("room_dividers")
            before = len(divs)
            self.data["room_dividers"] = [d for d in divs if not isinstance(d, dict) or d.get("id") != div_id]
            if len(self.data["room_dividers"]) == before: return False, copy.deepcopy(self.data.get("cleaning_zones", []))
            return True, self._recompute_and_save_locked(prev, meta, mp)

    def clear_dividers(self, meta: dict, map_pgm: str = None) -> list:
        mp = self._default_map_pgm(map_pgm)
        with self.lock:
            prev = copy.deepcopy(self.data)
            self.data["room_dividers"] = []; self.data["room_labels"] = []
            return self._recompute_and_save_locked(prev, meta, mp)

    @staticmethod
    def _apply_rename_entry(entry: dict, new_id: str, clean_name: str, color: str):
        entry["id"] = new_id
        entry["name"] = clean_name
        if color:
            entry["color"] = color
            entry["color_custom"] = True

    @staticmethod
    def _find_by_id(entries: list, item_id: str):
        return next((entry for entry in entries if isinstance(entry, dict) and entry.get("id") == item_id), None)

    _valid_centroid_pt = staticmethod(valid_centroid_pt)
    _poly_centroid = staticmethod(poly_centroid)

    @classmethod
    def _default_room_anchor(cls, target: dict) -> list:
        if target.get("label_xy"):
            return target["label_xy"]
        poly = target.get("polygon") or []
        return cls._poly_centroid(poly) if poly else [0.0, 0.0]

    def _sync_renamed_label(self, room_id: str, new_id: str, clean_name: str, color: str, target: dict):
        labels = self._ensure_list_field("room_labels")
        lbl = self._find_by_id(labels, room_id)
        if lbl is not None:
            self._apply_rename_entry(lbl, new_id, clean_name, color)
            return
        entry = {
            "id": new_id, "name": clean_name,
            "color": target.get("color") or ROOM_PALETTE[0],
            "anchor": self._default_room_anchor(target),
        }
        if target.get("color_custom"):
            entry["color_custom"] = True
        labels.append(entry)

    def _rename_room_locked(self, room_id: str, clean_name: str, color: str) -> dict:
        prev = copy.deepcopy(self.data)
        zones_list = self._ensure_list_field("cleaning_zones")
        target = self._find_by_id(zones_list, room_id)
        if target is None:
            raise KeyError(f"Room '{room_id}' not found")
        self._apply_rename_entry(target, room_id, clean_name, color)
        self._sync_renamed_label(room_id, room_id, clean_name, color, target)
        self._save_or_restore(prev)
        return copy.deepcopy(target)

    def rename_room(self, room_id: str, new_name: str, color: str = None) -> dict:
        clean_name = _clean_opt_str(new_name, "")
        clean_color = normalize_room_color(color)
        if not clean_name:
            raise ValueError("Room name cannot be empty")
        with self.lock:
            return self._rename_room_locked(room_id, clean_name, clean_color)

    @staticmethod
    def _keepout_px_pt(v, h: int, res: float, ox: float, oy: float):
        pt = valid_centroid_pt(v)
        if pt is None:
            return None
        try:
            px = int(round((pt[0] - ox) / res))
            py = h - 1 - int(round((pt[1] - oy) / res))
        except (ValueError, TypeError, OverflowError):
            return None
        return (px, py) if (abs(px) <= 10_000_000 and abs(py) <= 10_000_000) else None

    @classmethod
    def _keepout_px_pts(cls, polygon: list, h: int, res: float, ox: float, oy: float):
        pts = [cls._keepout_px_pt(v, h, res, ox, oy) for v in polygon]
        if any(p is None for p in pts) or len(pts) < 3:
            return []
        return pts

    @classmethod
    def _keepout_enabled_poly(cls, z):
        if not zone_is_enabled(z):
            return None
        poly = z.get("polygon")
        return poly if isinstance(poly, list) else None

    @classmethod
    def _draw_keepout_poly(cls, draw, z: dict, h: int, res: float, ox: float, oy: float) -> int:
        poly = cls._keepout_enabled_poly(z) if res > 0.0 else None
        if not poly:
            return 0
        pts = cls._keepout_px_pts(poly, h, res, ox, oy)
        if not pts:
            import logging
            logging.getLogger("zones_manager").warning("Skipping keep-out zone %r: malformed or insufficient polygon vertices", z.get("id"))
            return 0
        draw.polygon(pts, fill=0, outline=0)
        return 1

    @staticmethod
    def _resolve_keepout_paths(pgm_path: str = None, yaml_path: str = None) -> tuple:
        if pgm_path is not None and yaml_path is not None:
            return pgm_path, yaml_path
        from web.paths import active_paths
        ap = active_paths()
        return pgm_path or ap["keepout_pgm"], yaml_path or ap["keepout_yaml"]

    _keepout_origin = staticmethod(keepout_origin)
    _keepout_meta_params = staticmethod(keepout_meta_params)

    def compile_keepout_mask(self, meta: dict, pgm_path: str = None, yaml_path: str = None) -> dict:
        """Rasterize enabled keep-out polygons into a trinary Nav2 KeepoutFilter PGM/YAML."""
        pgm_path, yaml_path = self._resolve_keepout_paths(pgm_path, yaml_path)
        with self.lock:
            if getattr(self, "_corrupt_on_disk", False):
                import logging
                logging.getLogger("zones_manager").warning("Skipping keepout mask compile because zones.json is corrupt: %s", self.path)
                return {"enabled_keepouts": 0, "pgm_path": pgm_path, "yaml_path": yaml_path, "skipped_corrupt": True}
            w, h, res, ox, oy = self._keepout_meta_params(meta)
            img = Image.new("L", (w, h), 254)
            draw = ImageDraw.Draw(img)
            ko_list = self.data.get("keepout_zones")
            enabled_count = sum(self._draw_keepout_poly(draw, z, h, res, ox, oy) for z in (ko_list if isinstance(ko_list, list) else []))
            from map_yaml_helpers import _format_yaml_image
            from web.atomic_io import atomic_write_pgm_yaml_pair
            yaml_text = (
                f"image: {_format_yaml_image(os.path.basename(pgm_path))}\nmode: trinary\nresolution: {res}\n"
                f"origin: [{ox:.4f}, {oy:.4f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
            )
            atomic_write_pgm_yaml_pair(pgm_path, img, yaml_path, yaml_text)
            return {"enabled_keepouts": enabled_count, "pgm_path": pgm_path, "yaml_path": yaml_path}
