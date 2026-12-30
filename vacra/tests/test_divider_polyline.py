# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for wall-to-wall polyline room dividers and finite-coordinate validation."""

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from room_partition import snap_divider_endpoints_to_walls
from zones_manager import ZonesManager


def _make_box_map(td: str, w: int = 80, h: int = 60, res: float = 0.05):
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[0:2, :] = 0
    arr[-2:, :] = 0
    arr[:, 0:2] = 0
    arr[:, -2:] = 0
    pgm = os.path.join(td, "map.pgm")
    Image.fromarray(arr, mode="L").save(pgm)
    meta = {"width": w, "height": h, "resolution": res, "origin": [0.0, 0.0, 0.0]}
    return pgm, meta


class DividerPolylineTests(unittest.TestCase):
    def test_l_shaped_divider_snaps_wall_to_wall_and_splits_room(self):
        with tempfile.TemporaryDirectory() as td:
            pgm, meta = _make_box_map(td)
            zm = ZonesManager(os.path.join(td, "zones.json"))
            # Interior L-shape: top end at (2.0, 2.2), bend at (2.0, 1.4), right end at (3.2, 1.4)
            # Map spans x=[0.0, 3.95], y=[0.0, 2.95] with walls at border 2px (~0.05m/2.90m).
            res = zm.add_divider([[2.0, 2.2], [2.0, 1.4], [3.2, 1.4]], meta, pgm)
            pts = res["divider"]["points"]
            self.assertEqual(len(pts), 3)
            self.assertEqual(pts[1], [2.0, 1.4])
            self.assertGreaterEqual(pts[0][1], 2.85)
            self.assertAlmostEqual(pts[0][0], 2.0, delta=0.1)
            self.assertGreaterEqual(pts[2][0], 3.85)
            self.assertAlmostEqual(pts[2][1], 1.4, delta=0.1)
            self.assertEqual(len(res["cleaning_zones"]), 2)

    def test_divider_endpoint_stops_at_existing_divider(self):
        with tempfile.TemporaryDirectory() as td:
            pgm, meta = _make_box_map(td)
            zm = ZonesManager(os.path.join(td, "zones.json"))
            zm.add_divider([[2.0, 0.5], [2.0, 2.5]], meta, pgm)
            res = zm.add_divider([[1.5, 1.5], [0.5, 1.5]], meta, pgm)
            pts = res["divider"]["points"]
            self.assertAlmostEqual(pts[0][0], 2.0, delta=0.15)
            self.assertLessEqual(pts[1][0], 0.15)
            self.assertEqual(len(res["cleaning_zones"]), 3)

    def test_non_finite_and_missing_map_handling(self):
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(os.path.join(td, "zones.json"))
            with self.assertRaises(ValueError):
                zm.add_divider([[0.0, float("nan")], [1.0, 1.0]], {}, "missing.pgm")
            with self.assertRaises(ValueError):
                zm.add_divider([[float("inf"), 0.0], [1.0, 1.0]], {}, "missing.pgm")
            unchanged = snap_divider_endpoints_to_walls([[0.5, 0.5], [1.5, 0.5]], [], {}, "missing.pgm")
            self.assertEqual(unchanged, [[0.5, 0.5], [1.5, 0.5]])
            unchanged2 = snap_divider_endpoints_to_walls([[0.5, 0.5], [1.5, 0.5]], [], {"resolution": 0.05, "origin": [0, 0, 0]}, "missing.pgm")
            self.assertEqual(unchanged2, [[0.5, 0.5], [1.5, 0.5]])

    def test_update_divider_preserves_id_order_and_room_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            pgm, meta = _make_box_map(td)
            zm = ZonesManager(os.path.join(td, "zones.json"))
            zm.add_divider([[1.0, 0.5], [1.0, 2.5]], meta, pgm)
            second = zm.add_divider([[2.5, 0.5], [2.5, 2.5]], meta, pgm)
            did = second["divider"]["id"]
            rid = zm.get_all()["cleaning_zones"][0]["id"]
            zm.rename_room(rid, "Study", "#112233")

            added = zm.update_divider(did, [[2.6, 2.2], [2.6, 1.4], [3.2, 1.4]], meta, pgm)
            self.assertEqual(added["divider"]["id"], did)
            self.assertEqual([d["id"] for d in zm.get_all()["room_dividers"]], ["div", did])
            self.assertEqual(len(added["divider"]["points"]), 3)
            self.assertEqual(added["divider"]["points"][1], [2.6, 1.4])
            self.assertGreaterEqual(added["divider"]["points"][2][0], 3.85)
            study = next(z for z in added["cleaning_zones"] if z["id"] == rid)
            self.assertEqual(study["name"], "Study")
            self.assertEqual(study["color"], "#112233")

            removed = zm.update_divider(did, [[2.6, 0.5], [2.6, 2.5]], meta, pgm)
            self.assertEqual(len(removed["divider"]["points"]), 2)
            self.assertAlmostEqual(removed["divider"]["points"][0][0], 2.6, delta=0.1)

    def test_update_divider_excludes_self_when_snapping(self):
        with tempfile.TemporaryDirectory() as td:
            pgm, meta = _make_box_map(td)
            zm = ZonesManager(os.path.join(td, "zones.json"))
            first = zm.add_divider([[2.0, 0.5], [2.0, 2.5]], meta, pgm)
            did = first["divider"]["id"]
            # Shift horizontal divider across its previous vertical line (x=2.0)
            res = zm.update_divider(did, [[1.5, 1.5], [2.5, 1.5]], meta, pgm)
            pts = res["divider"]["points"]
            self.assertLessEqual(pts[0][0], 0.15)
            self.assertGreaterEqual(pts[1][0], 3.85)
            self.assertEqual(len(res["cleaning_zones"]), 2)

    def test_update_divider_errors_leave_data_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            pgm, meta = _make_box_map(td)
            zm = ZonesManager(os.path.join(td, "zones.json"))
            created = zm.add_divider([[2.0, 0.5], [2.0, 2.5]], meta, pgm)
            did = created["divider"]["id"]
            before = zm.get_all()
            with self.assertRaises(KeyError):
                zm.update_divider("missing_div", [[1.0, 0.5], [1.0, 2.5]], meta, pgm)
            with self.assertRaises(ValueError):
                zm.update_divider(did, [[1.0, 0.5]], meta, pgm)
            with self.assertRaises(ValueError):
                zm.update_divider(did, [[1.0, float("nan")], [1.0, 2.5]], meta, pgm)
            self.assertEqual(zm.get_all(), before)


if __name__ == "__main__":
    unittest.main()
