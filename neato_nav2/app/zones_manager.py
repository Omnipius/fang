#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Persistent management of Neato cleaning zones and Keep-Out polygons."""

import copy
import json
import os
import re
import threading

from PIL import Image, ImageDraw

DEFAULT_ZONES_PATH = "/data/zones.json"

DEFAULT_CLEANING_ZONES = []

ROOM_PALETTE = ["#38bdf8", "#818cf8", "#34d399", "#fbbf24", "#f472b6", "#22d3ee", "#fb923c"]


def _slugify(name: str, fallback: str = "zone") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return slug or fallback


def _atomic_write_bytes(path: str, payload: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_text(path: str, text: str):
    _atomic_write_bytes(path, text.encode("utf-8"))


class ZonesManager:
    """Thread-safe CRUD store for cleaning zones and Nav2 Keep-Out polygons."""

    def __init__(self, path: str = DEFAULT_ZONES_PATH):
        self.path = path
        self.lock = threading.RLock()
        self.data = self._load_or_init()

    def _default_data(self) -> dict:
        return {
            "cleaning_zones": copy.deepcopy(DEFAULT_CLEANING_ZONES),
            "keepout_zones": [],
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
            return copy.deepcopy(self.data)

    def _unique_id(self, base: str, existing_ids: set) -> str:
        if base not in existing_ids:
            return base
        idx = 2
        while f"{base}_{idx}" in existing_ids:
            idx += 1
        return f"{base}_{idx}"

    def _clean_polygon(self, poly) -> list:
        if not isinstance(poly, list) or len(poly) < 3:
            raise ValueError("Polygon must have at least 3 [x, y] vertices")
        cleaned = []
        for pt in poly:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise ValueError("Each polygon vertex must be [x, y]")
            cleaned.append([round(float(pt[0]), 3), round(float(pt[1]), 3)])
        return cleaned

    def upsert_keepout(self, zone: dict) -> dict:
        with self.lock:
            name = (zone.get("name") or "Keep-Out").strip()
            poly = self._clean_polygon(zone.get("polygon"))
            enabled = bool(zone.get("enabled", True))
            zid = (zone.get("id") or "").strip()
            existing = self.data["keepout_zones"]
            if zid:
                for i, z in enumerate(existing):
                    if z["id"] == zid:
                        updated = {"id": zid, "name": name, "enabled": enabled, "polygon": poly}
                        existing[i] = updated
                        self._save_locked()
                        return copy.deepcopy(updated)
            else:
                zid = self._unique_id(_slugify(name, "keepout"), {z["id"] for z in existing})
            created = {"id": zid, "name": name, "enabled": enabled, "polygon": poly}
            existing.append(created)
            self._save_locked()
            return copy.deepcopy(created)

    def toggle_keepout(self, zone_id: str, enabled=None) -> dict:
        with self.lock:
            for z in self.data["keepout_zones"]:
                if z["id"] == zone_id:
                    z["enabled"] = (not z.get("enabled", True)) if enabled is None else bool(enabled)
                    self._save_locked()
                    return copy.deepcopy(z)
        raise KeyError(f"Keep-out zone '{zone_id}' not found")

    def delete_keepout(self, zone_id: str) -> bool:
        with self.lock:
            before = len(self.data["keepout_zones"])
            self.data["keepout_zones"] = [z for z in self.data["keepout_zones"] if z["id"] != zone_id]
            if len(self.data["keepout_zones"]) == before:
                return False
            self._save_locked()
            return True

    def upsert_cleaning_zone(self, zone: dict) -> dict:
        with self.lock:
            name = (zone.get("name") or "Zone").strip()
            poly = self._clean_polygon(zone.get("polygon"))
            existing = self.data["cleaning_zones"]
            color = zone.get("color") or ROOM_PALETTE[len(existing) % len(ROOM_PALETTE)]
            zid = (zone.get("id") or "").strip()
            if zid:
                for i, z in enumerate(existing):
                    if z["id"] == zid:
                        updated = {"id": zid, "name": name, "color": color, "polygon": poly}
                        existing[i] = updated
                        self._save_locked()
                        return copy.deepcopy(updated)
            else:
                zid = self._unique_id(_slugify(name, "zone"), {z["id"] for z in existing})
            created = {"id": zid, "name": name, "color": color, "polygon": poly}
            existing.append(created)
            self._save_locked()
            return copy.deepcopy(created)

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

            os.makedirs(os.path.dirname(pgm_path), exist_ok=True)
            tmp_pgm = f"{pgm_path}.tmp.{os.getpid()}.pgm"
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
