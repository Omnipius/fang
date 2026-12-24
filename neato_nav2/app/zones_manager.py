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

from room_partition import ROOM_PALETTE, migrate_legacy_dividers, partition_rooms_data

DEFAULT_ZONES_PATH = "/data/zones.json"

DEFAULT_CLEANING_ZONES = []


def _slugify(name: str, fallback: str = "zone") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return slug or fallback


def _atomic_write_bytes(path: str, payload: bytes):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_text(path: str, text: str):
    _atomic_write_bytes(path, text.encode("utf-8"))


class ZonesManager:
    """Thread-safe CRUD store for room dividers, partitioned rooms, and Keep-Out polygons."""

    def __init__(self, path: str = DEFAULT_ZONES_PATH):
        self.path = path
        self.lock = threading.RLock()
        self.data = self._load_or_init()

    def _default_data(self) -> dict:
        return {
            "cleaning_zones": copy.deepcopy(DEFAULT_CLEANING_ZONES),
            "keepout_zones": [],
            "brush_off_zones": [],
            "room_dividers": [],
            "room_labels": [],
        }

    def _load_or_init(self) -> dict:
        with self.lock:
            if os.path.exists(self.path):
                try:
                    with open(self.path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        loaded.setdefault("cleaning_zones", copy.deepcopy(DEFAULT_CLEANING_ZONES))
                        loaded.setdefault("keepout_zones", [])
                        loaded.setdefault("brush_off_zones", [])
                        # Leave absent room_dividers unset until recompute_rooms runs legacy migration
                        loaded.setdefault("room_labels", [])
                        return loaded
                except Exception:
                    pass
            data = self._default_data()
            self._save_locked(data)
            return data

    def _save_locked(self, data: dict = None):
        if data is not None:
            self.data = data
        _atomic_write_text(self.path, json.dumps(self.data, indent=2) + "\n")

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
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            raise ValueError("Each polygon vertex must be [x, y]")
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Polygon vertices must be finite numbers")
        return [round(x, 3), round(y, 3)]

    def _clean_polygon(self, poly) -> list:
        if not isinstance(poly, list) or len(poly) < 3:
            raise ValueError("Polygon must have at least 3 [x, y] vertices")
        return [self._parse_poly_vertex(pt) for pt in poly]

    def _clean_divider_points(self, points) -> list:
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError("Divider must have at least 2 [x, y] points")
        cleaned = []
        for pt in points:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise ValueError("Each divider vertex must be [x, y]")
            cleaned.append([round(float(pt[0]), 3), round(float(pt[1]), 3)])
        return cleaned

    def _upsert_poly_zone(self, key: str, default_name: str, slug_fb: str, zone: dict) -> dict:
        with self.lock:
            name = (zone.get("name") or default_name).strip()
            poly = self._clean_polygon(zone.get("polygon"))
            enabled = bool(zone.get("enabled", True))
            zid = (zone.get("id") or "").strip()
            existing = self.data.setdefault(key, [])
            if zid:
                for i, z in enumerate(existing):
                    if z["id"] == zid:
                        existing[i] = {"id": zid, "name": name, "enabled": enabled, "polygon": poly}
                        self._save_locked()
                        return copy.deepcopy(existing[i])
            else:
                zid = self._unique_id(_slugify(name, slug_fb), {z["id"] for z in existing})
            created = {"id": zid, "name": name, "enabled": enabled, "polygon": poly}
            existing.append(created)
            self._save_locked()
            return copy.deepcopy(created)

    def _toggle_poly_zone(self, key: str, label: str, zone_id: str, enabled=None) -> dict:
        with self.lock:
            for z in self.data.setdefault(key, []):
                if z["id"] == zone_id:
                    z["enabled"] = (not z.get("enabled", True)) if enabled is None else bool(enabled)
                    self._save_locked()
                    return copy.deepcopy(z)
        raise KeyError(f"{label} '{zone_id}' not found")

    def _delete_poly_zone(self, key: str, zone_id: str) -> bool:
        with self.lock:
            existing = self.data.setdefault(key, [])
            before = len(existing)
            self.data[key] = [z for z in existing if z["id"] != zone_id]
            if len(self.data[key]) == before:
                return False
            self._save_locked()
            return True

    def upsert_keepout(self, zone: dict) -> dict:
        return self._upsert_poly_zone("keepout_zones", "Keep-Out", "keepout", zone)

    def toggle_keepout(self, zone_id: str, enabled=None) -> dict:
        return self._toggle_poly_zone("keepout_zones", "Keep-out zone", zone_id, enabled)

    def delete_keepout(self, zone_id: str) -> bool:
        return self._delete_poly_zone("keepout_zones", zone_id)

    def upsert_brush_off(self, zone: dict) -> dict:
        return self._upsert_poly_zone("brush_off_zones", "Brush-Off", "brush_off", zone)

    def toggle_brush_off(self, zone_id: str, enabled=None) -> dict:
        return self._toggle_poly_zone("brush_off_zones", "Brush-off zone", zone_id, enabled)

    def delete_brush_off(self, zone_id: str) -> bool:
        return self._delete_poly_zone("brush_off_zones", zone_id)

    def _replace_cleaning_zone_locked(self, existing: list, zid: str, entry: dict):
        for i, z in enumerate(existing):
            if z["id"] == zid:
                existing[i] = entry
                self._save_locked()
                return copy.deepcopy(entry)
        return None

    def upsert_cleaning_zone(self, zone: dict) -> dict:
        with self.lock:
            name = (zone.get("name") or "Zone").strip()
            poly = self._clean_polygon(zone.get("polygon"))
            existing = self.data["cleaning_zones"]
            color = zone.get("color") or ROOM_PALETTE[len(existing) % len(ROOM_PALETTE)]
            zid = (zone.get("id") or "").strip() or self._unique_id(_slugify(name, "zone"), {z["id"] for z in existing})
            entry = {"id": zid, "name": name, "color": color, "polygon": poly}
            replaced = self._replace_cleaning_zone_locked(existing, zid, entry)
            if replaced is not None:
                return replaced
            existing.append(entry)
            self._save_locked()
            return copy.deepcopy(entry)

    def delete_cleaning_zone(self, zone_id: str) -> bool:
        with self.lock:
            before = len(self.data["cleaning_zones"])
            self.data["cleaning_zones"] = [z for z in self.data["cleaning_zones"] if z["id"] != zone_id]
            if len(self.data["cleaning_zones"]) == before:
                return False
            self._save_locked()
            return True

    def clear_cleaning_zones(self) -> dict:
        with self.lock:
            self.data["cleaning_zones"] = []
            self._save_locked()
            return copy.deepcopy(self.data)

    def reset_default_rooms(self) -> dict:
        return self.clear_cleaning_zones()

    def _migrate_legacy_dividers(self, main_free: np.ndarray, meta: dict):
        migrate_legacy_dividers(self.data, main_free, meta, _slugify)

    def recompute_rooms(self, meta: dict, map_pgm: str = "/data/maps/map.pgm") -> list:
        """Partition the cleanable floor mask along wall-to-wall dividers into wall-hugging rooms."""
        with self.lock:
            new_zones = partition_rooms_data(self.data, meta, map_pgm, _slugify, self._unique_id)
            if new_zones:
                self._save_locked()
            return copy.deepcopy(new_zones)

    def add_divider(self, points: list, meta: dict, map_pgm: str = "/data/maps/map.pgm") -> dict:
        pts = self._clean_divider_points(points)
        with self.lock:
            divs = self.data.setdefault("room_dividers", [])
            did = self._unique_id("div", {d["id"] for d in divs})
            created = {"id": did, "points": pts}
            divs.append(created)
            zones = self.recompute_rooms(meta, map_pgm)
            return {"divider": copy.deepcopy(created), "cleaning_zones": zones}

    def delete_divider(self, div_id: str, meta: dict, map_pgm: str = "/data/maps/map.pgm") -> tuple:
        with self.lock:
            divs = self.data.setdefault("room_dividers", [])
            before = len(divs)
            self.data["room_dividers"] = [d for d in divs if d["id"] != div_id]
            if len(self.data["room_dividers"]) == before:
                return False, copy.deepcopy(self.data.get("cleaning_zones", []))
            zones = self.recompute_rooms(meta, map_pgm)
            return True, zones

    def clear_dividers(self, meta: dict, map_pgm: str = "/data/maps/map.pgm") -> list:
        with self.lock:
            self.data["room_dividers"] = []
            self.data["room_labels"] = []
            return self.recompute_rooms(meta, map_pgm)

    @staticmethod
    def _apply_rename_entry(entry: dict, new_id: str, clean_name: str, color: str):
        entry["id"] = new_id
        entry["name"] = clean_name
        if color:
            entry["color"] = color

    @staticmethod
    def _find_by_id(entries: list, item_id: str):
        for entry in entries:
            if entry.get("id") == item_id:
                return entry
        return None

    @staticmethod
    def _default_room_anchor(target: dict) -> list:
        if target.get("label_xy"):
            return target["label_xy"]
        poly = target.get("polygon") or []
        if not poly:
            return [0.0, 0.0]
        return [round(sum(p[0] for p in poly) / len(poly), 3), round(sum(p[1] for p in poly) / len(poly), 3)]

    def _sync_renamed_label(self, room_id: str, new_id: str, clean_name: str, color: str, target: dict):
        labels = self.data.setdefault("room_labels", [])
        lbl = self._find_by_id(labels, room_id)
        if lbl is not None:
            self._apply_rename_entry(lbl, new_id, clean_name, color)
            return
        labels.append({
            "id": new_id,
            "name": clean_name,
            "color": target.get("color") or ROOM_PALETTE[0],
            "anchor": self._default_room_anchor(target),
        })

    def rename_room(self, room_id: str, new_name: str, color: str = None) -> dict:
        clean_name = (new_name or "").strip()
        if not clean_name:
            raise ValueError("Room name cannot be empty")
        with self.lock:
            zones_list = self.data.get("cleaning_zones") or []
            other_ids = {z["id"] for z in zones_list if z["id"] != room_id}
            new_id = self._unique_id(_slugify(clean_name, "room"), other_ids)
            target = self._find_by_id(zones_list, room_id)
            if target is None:
                raise KeyError(f"Room '{room_id}' not found")
            self._apply_rename_entry(target, new_id, clean_name, color)
            self._sync_renamed_label(room_id, new_id, clean_name, color, target)
            self._save_locked()
            return copy.deepcopy(target)

    def compile_keepout_mask(
        self,
        meta: dict,
        pgm_path: str = "/data/maps/keepout_mask.pgm",
        yaml_path: str = "/data/maps/keepout_mask.yaml",
    ) -> dict:
        """Rasterize enabled keep-out polygons into a trinary Nav2 KeepoutFilter PGM/YAML."""
        with self.lock:
            w = int(meta["width"])
            h = int(meta["height"])
            res = float(meta["resolution"])
            ox, oy = float(meta["origin"][0]), float(meta["origin"][1])

            img = Image.new("L", (w, h), 254)
            draw = ImageDraw.Draw(img)
            enabled_count = 0
            for z in self.data["keepout_zones"]:
                if not z.get("enabled", True):
                    continue
                pts = []
                for wx, wy in z["polygon"]:
                    c = int(round((float(wx) - ox) / res))
                    r = h - 1 - int(round((float(wy) - oy) / res))
                    pts.append((c, r))
                if len(pts) >= 3:
                    draw.polygon(pts, fill=0, outline=0)
                    enabled_count += 1

            parent = os.path.dirname(pgm_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_pgm = f"{pgm_path}.tmp.{os.getpid()}.{threading.get_ident()}.pgm"
            img.save(tmp_pgm, format="PPM")
            os.replace(tmp_pgm, pgm_path)

            yaml_text = (
                f"image: {os.path.basename(pgm_path)}\n"
                f"mode: trinary\n"
                f"resolution: {res}\n"
                f"origin: [{ox:.3f}, {oy:.3f}, 0.0]\n"
                f"negate: 0\n"
                f"occupied_thresh: 0.65\n"
                f"free_thresh: 0.196\n"
            )
            _atomic_write_text(yaml_path, yaml_text)
            return {"enabled_keepouts": enabled_count, "pgm_path": pgm_path, "yaml_path": yaml_path}
