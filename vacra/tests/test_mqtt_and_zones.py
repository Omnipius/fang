# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for mqtt_bridge and zones_manager."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()
import mqtt_bridge as mb  # noqa: E402
import zones_manager as zm_mod  # noqa: E402


class _FakeMqttClient:
    def __init__(self, *args, **kwargs):
        self.published = []
        self.subscribed = []
        self.will = None
        self.auth = None

    def will_set(self, topic, payload=None, qos=0, retain=False):
        self.will = (topic, payload)

    def username_pw_set(self, u, p):
        self.auth = (u, p)

    def subscribe(self, topic, qos=0):
        self.subscribed.append(topic)

    def publish(self, topic, payload="", qos=0, retain=False):
        self.published.append((topic, payload))


def _make_bridge(zones_mgr, **cb):
    with patch.object(mb.MqttBridge, "_run", lambda self: None):
        b = mb.MqttBridge(
            zones_mgr,
            on_clean_all=cb.get("clean_all", MagicMock()),
            on_clean_zone=cb.get("clean_zone", MagicMock()),
            on_stop=cb.get("stop", MagicMock()),
            on_dock=cb.get("dock", MagicMock()),
            on_toggle_keepout=cb.get("toggle_ko", MagicMock()),
            get_state_fn=cb.get("get_state", lambda: {"state": "idle"}),
            logger=MagicMock(),
            on_clear_error=cb.get("clear_err", MagicMock()),
            on_clean_zones=cb.get("clean_zones"),
        )
    b.client = _FakeMqttClient()
    return b


class MqttBridgeTests(unittest.TestCase):
    def test_connect_discovery_prune_and_state_publish(self):
        with tempfile.TemporaryDirectory() as td:
            zm = zm_mod.ZonesManager(os.path.join(td, "zones.json"))
            zm.upsert_cleaning_zone({"id": "lr", "name": "Living Room", "polygon": [[0, 0], [1, 0], [1, 1]]})
            zm.upsert_keepout({"id": "k1", "name": "Rug", "polygon": [[0, 0], [1, 0], [1, 1]]})
            b = _make_bridge(zm)
            b._on_connect(b.client, None, None, SimpleNamespace(value=1))
            self.assertFalse(b.connected)
            b._on_connect(b.client, None, None, SimpleNamespace(value=0))
            self.assertTrue(b.connected)
            self.assertIn(f"{b.prefix}/cmd/#", b.client.subscribed)
            topics = [t for t, _ in b.client.published]
            self.assertIn(f"homeassistant/button/{b.prefix}/clean_lr/config", topics)
            self.assertIn(f"homeassistant/switch/{b.prefix}/keepout_k1/config", topics)
            # Deleting keepout prunes stale discovery topic
            zm.delete_keepout("k1")
            b.client.published.clear()
            b.publish_discovery()
            self.assertIn((f"homeassistant/switch/{b.prefix}/keepout_k1/config", ""), b.client.published)
            b._on_disconnect(b.client, None, None, 0)
            self.assertFalse(b.connected)
            b.connected = True
            b.stop()
            self.assertTrue(b.stop_ev.is_set())

    def test_payload_parsing_and_command_dispatch(self):
        clean_all, clean_zone, stop, dock, toggle_ko, clear_err = [MagicMock() for _ in range(6)]
        zm = MagicMock()
        b = _make_bridge(zm, clean_all=clean_all, clean_zone=clean_zone, stop=stop, dock=dock, toggle_ko=toggle_ko, clear_err=clear_err)
        self.assertEqual(b._parse_clean_zones_payload(""), (None, True, True, True))
        self.assertEqual(b._parse_clean_zones_payload("lr, kt"), (["lr", "kt"], True, True, True))
        self.assertEqual(b._parse_clean_zones_payload('["a","b"]'), (["a", "b"], True, True, True))
        self.assertEqual(b._parse_clean_zones_payload('{"zone_ids":["a"],"vacuum":false,"brush":true,"dock_after":false}'), (["a"], False, True, False))
        self.assertEqual(b._parse_clean_zones_payload("42"), (["42"], True, True, True))

        for suffix, payload in (
            ("clean_all", ""),
            ("clean_zones", ""),
            ("clean_zones", "lr"),
            ("clean_zones", "lr,kt"),
            ("clean/kitchen", ""),
            ("keepout/k1", "OFF"),
            ("stop", ""),
            ("dock", ""),
            ("clear_error", ""),
        ):
            msg = SimpleNamespace(topic=f"{b.prefix}/cmd/{suffix}", payload=payload.encode("utf-8"))
            b._on_message(None, None, msg)
        self.assertEqual(clean_all.call_count, 2)
        self.assertEqual(clean_zone.call_count, 2)
        stop.assert_called_once()
        dock.assert_called_once()
        clear_err.assert_called_once()
        toggle_ko.assert_called_once_with("k1", False)

        # Fetch creds returns None (gracefully disables MQTT) when SUPERVISOR_TOKEN & MQTT_HOST missing
        b.sup_token = ""
        self.assertIsNone(b._fetch_mqtt_creds())
        b.sup_token = "tok"
        with patch("mqtt_bridge.supervisor_json", return_value={"data": {"host": "broker", "port": 1883}}):
            self.assertEqual(b._fetch_mqtt_creds()["host"], "broker")
        with patch("mqtt_bridge.mqtt.Client", _FakeMqttClient):
            cl = b._make_client()
            b._apply_mqtt_auth(cl, {"username": "u", "password": "p"})
            self.assertEqual(cl.auth, ("u", "p"))


class ZonesManagerTests(unittest.TestCase):
    def test_keepout_brush_off_cleaning_divider_rename_and_compile(self):
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "zones.json")
            zm = zm_mod.ZonesManager(zp)
            ko1 = zm.upsert_keepout({"name": "Rug", "polygon": [[0, 0], [1, 0], [1, 1]]})
            ko2 = zm.upsert_keepout({"name": "Rug", "polygon": [[0, 0], [2, 0], [2, 2]]})
            self.assertNotEqual(ko1["id"], ko2["id"])
            zm.upsert_keepout({"id": ko1["id"], "name": "Rug2", "polygon": [[0, 0], [1, 0], [1, 1]]})
            self.assertFalse(zm.toggle_keepout(ko1["id"])["enabled"])
            self.assertTrue(zm.toggle_keepout(ko1["id"], True)["enabled"])
            with self.assertRaises(KeyError):
                zm.toggle_keepout("missing")
            self.assertTrue(zm.delete_keepout(ko2["id"]))
            self.assertFalse(zm.delete_keepout("missing"))

            bo = zm.upsert_brush_off({"name": "Tassels", "polygon": [[0, 0], [1, 0], [1, 1]]})
            self.assertFalse(zm.toggle_brush_off(bo["id"], False)["enabled"])
            self.assertTrue(zm.delete_brush_off(bo["id"]))

            c1 = zm.upsert_cleaning_zone({"name": "Kitchen", "polygon": [[0, 0], [2, 0], [2, 2]]})
            c2 = zm.upsert_cleaning_zone({"id": c1["id"], "name": "Kitchen2", "polygon": [[0, 0], [2, 0], [2, 2]]})
            self.assertEqual(c2["name"], "Kitchen2")
            renamed = zm.rename_room(c1["id"], "Dining", "#112233")
            self.assertEqual(renamed["name"], "Dining")
            self.assertEqual(renamed["color"], "#112233")
            with self.assertRaises(ValueError):
                zm.rename_room(renamed["id"], "  ")
            with self.assertRaises(KeyError):
                zm.rename_room("nope", "Hall")
            self.assertTrue(zm.delete_cleaning_zone(renamed["id"]))
            self.assertFalse(zm.delete_cleaning_zone("nope"))
            zm.reset_default_rooms()

            # Compile keepout PGM/YAML
            meta = {"width": 40, "height": 40, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            pgm = os.path.join(td, "ko.pgm")
            yml = os.path.join(td, "ko.yaml")
            res = zm.compile_keepout_mask(meta, pgm_path=pgm, yaml_path=yml)
            self.assertEqual(res["enabled_keepouts"], 1)
            self.assertTrue(os.path.exists(pgm))
            self.assertTrue(os.path.exists(yml))
            with Image.open(pgm) as im:
                self.assertEqual(im.size, (40, 40))

    def test_validation_errors_corrupt_file_and_dividers(self):
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "zones.json")
            with open(zp, "w", encoding="utf-8") as f:
                f.write("{not json")
            zm_bad = zm_mod.ZonesManager(zp)
            self.assertEqual(zm_bad.get_all()["keepout_zones"], [])
            with self.assertRaises(RuntimeError):
                zm_bad.upsert_keepout({"polygon": [[0, 0], [1, 0], [1, 1]]})
            with open(zp, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "{not json")
            zm = zm_mod.ZonesManager(os.path.join(td, "zones_clean.json"))
            with self.assertRaises(ValueError):
                zm.upsert_keepout({"polygon": [[0, 0], [1, 1]]})
            with self.assertRaises(ValueError):
                zm.upsert_keepout({"polygon": [[0, 0], [1, float("nan")], [1, 1]]})
            with self.assertRaises(ValueError):
                zm.upsert_keepout({"polygon": ["bad", [1, 0], [1, 1]]})
            with self.assertRaises(ValueError):
                zm.add_divider([[0, 0]], {}, "m.pgm")
            with patch("zones_manager.partition_rooms_data", return_value=[{"id": "r1", "name": "R1"}]):
                out = zm.add_divider([[0, 0], [1, 1]], {}, "m.pgm")
                did = out["divider"]["id"]
                self.assertEqual(zm.delete_divider(did, {}, "m.pgm")[0], True)
                self.assertEqual(zm.delete_divider("none", {}, "m.pgm")[0], False)
                self.assertEqual(len(zm.clear_dividers({}, "m.pgm")), 1)
            self.assertTrue(json.dumps(zm.get_all()).startswith("{"))


if __name__ == "__main__":
    unittest.main()
