#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Persistent management of wall-to-wall room dividers and Keep-Out polygons."""

from collections import deque
import copy
import json
import math
import os
import re
import threading

import numpy as np
from PIL import Image, ImageDraw

from map_cleaner import _dp_simplify_closed, _trace_boundary_polygons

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
    """Thread-safe CRUD store for room dividers, partitioned rooms, and Keep-Out polygons."""

    def __init__(self, path: str = DEFAULT_ZONES_PATH):
        self.path = path
        self.lock = threading.RLock()
        self.data = self._load_or_init()

    def _default_data(self) -> dict:
        return {
            "cleaning_zones": copy.deepcopy(DEFAULT_CLEANING_ZONES),
            "keepout_zones": [],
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

    def _clean_polygon(self, poly) -> list:
        if not isinstance(poly, list) or len(poly) < 3:
            raise ValueError("Polygon must have at least 3 [x, y] vertices")
        cleaned = []
        for pt in poly:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise ValueError("Each polygon vertex must be [x, y]")
            cleaned.append([round(float(pt[0]), 3), round(float(pt[1]), 3)])
        return cleaned

    def _clean_divider_points(self, points) -> list:
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError("Divider must have at least 2 [x, y] points")
        cleaned = []
        for pt in points:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                raise ValueError("Each divider vertex must be [x, y]")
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

    def _migrate_legacy_dividers(self, main_free: np.ndarray, meta: dict):
        """Convert legacy rectangle zones into initial room labels and wall-to-wall dividers once."""
        h, w = main_free.shape
        res = float(meta["resolution"])
        ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
        f_rs, f_cs = np.where(main_free)
        if len(f_rs) == 0:
            return

        labels = []
        raw_segs = []
        for z in self.data.get("cleaning_zones") or []:
            poly = z.get("polygon") or []
            if len(poly) < 3:
                continue
            cx = sum(float(p[0]) for p in poly) / len(poly)
            cy = sum(float(p[1]) for p in poly) / len(poly)
            cr = h - 1 - (cy - oy) / res
            cc = (cx - ox) / res
            best_i = int(np.argmin((f_rs - cr) ** 2 + (f_cs - cc) ** 2))
            ar, ac = int(f_rs[best_i]), int(f_cs[best_i])
            labels.append({
                "id": z.get("id") or _slugify(z.get("name", "room"), "room"),
                "name": z.get("name") or "Room",
                "color": z.get("color") or ROOM_PALETTE[len(labels) % len(ROOM_PALETTE)],
                "anchor": [round(ox + ac * res, 3), round(oy + (h - 1 - ar) * res, 3)],
            })
            for i in range(len(poly)):
                ax, ay = float(poly[i][0]), float(poly[i][1])
                bx, by = float(poly[(i + 1) % len(poly)][0]), float(poly[(i + 1) % len(poly)][1])
                seg_len = math.hypot(bx - ax, by - ay)
                if seg_len < 0.35:
                    continue
                steps = max(4, int(math.ceil(seg_len / (res * 0.5))))
                run_start = None
                for k in range(steps + 1):
                    t = k / float(steps)
                    wx = ax + t * (bx - ax)
                    wy = ay + t * (by - ay)
                    r = h - 1 - int(round((wy - oy) / res))
                    c = int(round((wx - ox) / res))
                    inside = 0 <= r < h and 0 <= c < w and bool(main_free[r, c])
                    if inside and run_start is None:
                        run_start = (wx, wy)
                    elif (not inside) and run_start is not None:
                        p0 = run_start
                        p1 = (ax + (k - 1) / float(steps) * (bx - ax), ay + (k - 1) / float(steps) * (by - ay))
                        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 0.40:
                            raw_segs.append(([round(p0[0], 3), round(p0[1], 3)], [round(p1[0], 3), round(p1[1], 3)]))
                        run_start = None
                if run_start is not None:
                    p0 = run_start
                    p1 = (bx, by)
                    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 0.40:
                        raw_segs.append(([round(p0[0], 3), round(p0[1], 3)], [round(p1[0], 3), round(p1[1], 3)]))

        # Deduplicate overlapping / parallel legacy crossing segments
        dedup = []
        for p0, p1 in raw_segs:
            mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) % math.pi
            dup = False
            for q0, q1 in dedup:
                qmx, qmy = 0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1])
                qang = math.atan2(q1[1] - q0[1], q1[0] - q0[0]) % math.pi
                da = min(abs(ang - qang), math.pi - abs(ang - qang))
                if da < math.radians(18.0) and math.hypot(mx - qmx, my - qmy) < 0.45:
                    dup = True
                    break
            if not dup:
                dedup.append([p0, p1])

        self.data["room_labels"] = labels
        self.data["room_dividers"] = [
            {"id": f"div_{idx + 1}", "points": seg} for idx, seg in enumerate(dedup)
        ]

    def recompute_rooms(self, meta: dict, map_pgm: str = "/data/maps/map.pgm") -> list:
        """Partition the cleanable floor mask along wall-to-wall dividers into wall-hugging rooms."""
        if not os.path.exists(map_pgm):
            return []
        with Image.open(map_pgm) as im:
            arr = np.array(im.convert("L"), dtype=np.uint8)
        h, w = arr.shape
        res = float(meta["resolution"])
        ox, oy = float(meta["origin"][0]), float(meta["origin"][1])

        free = arr >= 230
        if not np.any(free):
            return []

        # Largest 4-connected free floor component
        vis = np.zeros((h, w), dtype=bool)
        best_comp = []
        f_rs, f_cs = np.where(free)
        for y0, x0 in zip(f_rs.tolist(), f_cs.tolist()):
            if vis[y0, x0]:
                continue
            q = deque([(y0, x0)])
            vis[y0, x0] = True
            comp = []
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and free[ny, nx] and not vis[ny, nx]:
                        vis[ny, nx] = True
                        q.append((ny, nx))
            if len(comp) > len(best_comp):
                best_comp = comp

        main_free = np.zeros((h, w), dtype=bool)
        if best_comp:
            by, bx = zip(*best_comp)
            main_free[list(by), list(bx)] = True

        def w2rc(wx: float, wy: float) -> tuple:
            r = h - 1 - int(round((float(wy) - oy) / res))
            c = int(round((float(wx) - ox) / res))
            return (r, c)

        def rc2w(r: float, c: float) -> list:
            return [round(ox + float(c) * res, 3), round(oy + (h - 1 - float(r)) * res, 3)]

        with self.lock:
            if "room_dividers" not in self.data:
                self._migrate_legacy_dividers(main_free, meta)
            self.data.setdefault("room_dividers", [])
            self.data.setdefault("room_labels", [])

            dividers = list(self.data["room_dividers"])
            div_bases = []
            for d in dividers:
                pts = d.get("points") or []
                if len(pts) < 2:
                    div_bases.append(None)
                    continue
                di = Image.new("L", (w, h), 0)
                pxs = [(w2rc(p[0], p[1])[1], w2rc(p[0], p[1])[0]) for p in pts]
                ImageDraw.Draw(di).line(pxs, fill=255, width=2)
                div_bases.append(np.array(di, dtype=np.uint8) > 0)

            div_img = Image.new("L", (w, h), 0)
            div_draw = ImageDraw.Draw(div_img)
            for idx, d in enumerate(dividers):
                pts = d.get("points") or []
                if len(pts) < 2:
                    continue

                def hit_stop(rr: int, cc: int) -> bool:
                    if not (0 <= rr < h and 0 <= cc < w) or not main_free[rr, cc]:
                        return True
                    for j, base_arr in enumerate(div_bases):
                        if j != idx and base_arr is not None and base_arr[rr, cc]:
                            return True
                    return False

                px_pts = [w2rc(p[0], p[1]) for p in pts]
                # Extend first endpoint backward toward wall or intersecting divider
                r0, c0 = px_pts[0]
                r1, c1 = px_pts[1]
                dr, dc = r0 - r1, c0 - c1
                ll = math.hypot(dr, dc)
                if ll > 1e-6:
                    ur, uc = dr / ll, dc / ll
                    sr, sc = float(r0), float(c0)
                    for _ in range(14):
                        if hit_stop(int(round(sr)), int(round(sc))):
                            break
                        sr += ur
                        sc += uc
                    px_pts[0] = (int(round(sr)), int(round(sc)))

                # Extend last endpoint forward toward wall or intersecting divider
                ra, ca = px_pts[-2]
                rb, cb = px_pts[-1]
                dr, dc = rb - ra, cb - ca
                ll = math.hypot(dr, dc)
                if ll > 1e-6:
                    ur, uc = dr / ll, dc / ll
                    er, ec = float(rb), float(cb)
                    for _ in range(14):
                        if hit_stop(int(round(er)), int(round(ec))):
                            break
                        er += ur
                        ec += uc
                    px_pts[-1] = (int(round(er)), int(round(ec)))

                div_draw.line([(c, r) for r, c in px_pts], fill=255, width=2)

            div_mask = np.array(div_img, dtype=np.uint8) > 0
            part_floor = main_free & (~div_mask)

            label_grid = np.full((h, w), -1, dtype=np.int32)
            large_seeds = deque()
            large_count = 0
            p_rs, p_cs = np.where(part_floor)
            raw_id = 0
            raw_comps = []
            for y0, x0 in zip(p_rs.tolist(), p_cs.tolist()):
                if label_grid[y0, x0] != -1:
                    continue
                q = deque([(y0, x0)])
                label_grid[y0, x0] = raw_id
                comp = []
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and part_floor[ny, nx] and label_grid[ny, nx] == -1:
                            label_grid[ny, nx] = raw_id
                            q.append((ny, nx))
                raw_comps.append(comp)
                raw_id += 1

            # Keep components >= 100 cells (>= 0.25 m2) and absorb divider/sliver cells into neighbors
            kept_map = {}
            label_grid.fill(-1)
            for comp in raw_comps:
                if len(comp) >= 100:
                    cid = large_count
                    large_count += 1
                    kept_map[cid] = comp
                    for cy, cx in comp:
                        label_grid[cy, cx] = cid
                        large_seeds.append((cy, cx))

            if large_count == 0:
                label_grid[main_free] = 0
                large_count = 1
            else:
                while large_seeds:
                    cy, cx = large_seeds.popleft()
                    cid = int(label_grid[cy, cx])
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and main_free[ny, nx] and label_grid[ny, nx] == -1:
                            label_grid[ny, nx] = cid
                            large_seeds.append((ny, nx))

            # Build per-room descriptors sorted bottom-to-top, left-to-right
            room_objs = []
            for cid in range(large_count):
                mask = label_grid == cid
                rys, rxs = np.where(mask)
                if len(rys) == 0:
                    continue
                cen_r = float(rys.mean())
                cen_c = float(rxs.mean())
                sort_y, sort_x = rc2w(cen_r, cen_c)[1], rc2w(cen_r, cen_c)[0]
                best_idx = int(np.argmin((rys - cen_r) ** 2 + (rxs - cen_c) ** 2))
                label_xy = rc2w(int(rys[best_idx]), int(rxs[best_idx]))

                polys = _trace_boundary_polygons(mask)
                if not polys:
                    continue
                polys.sort(key=len, reverse=True)
                simp = _dp_simplify_closed(polys[0], eps=0.9)
                world_poly = [rc2w(py, px) for px, py in simp]
                if len(world_poly) < 3:
                    continue
                room_objs.append({
                    "mask": mask,
                    "sort_key": (sort_y, sort_x),
                    "label_xy": label_xy,
                    "area_m2": round(len(rys) * res * res, 2),
                    "polygon": world_poly,
                })

            room_objs.sort(key=lambda r: r["sort_key"])

            existing_labels = list(self.data.get("room_labels") or [])
            used_label_indices = set()
            used_ids = set()
            used_names = set()
            new_zones = []
            new_labels = []

            for r_idx, ro in enumerate(room_objs):
                mask = ro["mask"]
                matched_lbl = None
                for li, lbl in enumerate(existing_labels):
                    if li in used_label_indices:
                        continue
                    anc = lbl.get("anchor")
                    if not anc or len(anc) < 2:
                        continue
                    ar, ac = w2rc(anc[0], anc[1])
                    if 0 <= ar < h and 0 <= ac < w and mask[ar, ac]:
                        matched_lbl = lbl
                        used_label_indices.add(li)
                        break

                if matched_lbl:
                    rname = (matched_lbl.get("name") or f"Room {r_idx + 1}").strip()
                    rcolor = matched_lbl.get("color") or ROOM_PALETTE[r_idx % len(ROOM_PALETTE)]
                    rid = self._unique_id(matched_lbl.get("id") or _slugify(rname, "room"), used_ids)
                else:
                    if len(room_objs) == 1 and not dividers:
                        rname = "Whole Floor"
                    else:
                        n_num = 1
                        while f"Room {n_num}" in used_names:
                            n_num += 1
                        rname = f"Room {n_num}"
                    rcolor = ROOM_PALETTE[r_idx % len(ROOM_PALETTE)]
                    rid = self._unique_id(_slugify(rname, "room"), used_ids)

                used_ids.add(rid)
                used_names.add(rname)
                new_zones.append({
                    "id": rid,
                    "name": rname,
                    "color": rcolor,
                    "polygon": ro["polygon"],
                    "label_xy": ro["label_xy"],
                    "area_m2": ro["area_m2"],
                })
                new_labels.append({
                    "id": rid,
                    "name": rname,
                    "color": rcolor,
                    "anchor": ro["label_xy"],
                })

            self.data["cleaning_zones"] = new_zones
            self.data["room_labels"] = new_labels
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

    def rename_room(self, room_id: str, new_name: str, color: str = None) -> dict:
        clean_name = (new_name or "").strip()
        if not clean_name:
            raise ValueError("Room name cannot be empty")
        with self.lock:
            zones_list = self.data.get("cleaning_zones") or []
            other_ids = {z["id"] for z in zones_list if z["id"] != room_id}
            new_id = self._unique_id(_slugify(clean_name, "room"), other_ids)
            updated = None
            for z in zones_list:
                if z["id"] == room_id:
                    z["id"] = new_id
                    z["name"] = clean_name
                    if color:
                        z["color"] = color
                    updated = copy.deepcopy(z)
                    break
            if updated is None:
                raise KeyError(f"Room '{room_id}' not found")
            for lbl in self.data.get("room_labels") or []:
                if lbl.get("id") == room_id:
                    lbl["id"] = new_id
                    lbl["name"] = clean_name
                    if color:
                        lbl["color"] = color
                    break
            self._save_locked()
            return updated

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
