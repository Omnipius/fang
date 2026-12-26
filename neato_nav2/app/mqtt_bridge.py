#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Home Assistant MQTT Discovery & command bridge for Neato Nav2."""

import json
import os
import threading
import time
from ha_supervisor import supervisor_json

import paho.mqtt.client as mqtt


class MqttBridge:
    """Connects to Supervisor MQTT broker, publishes HA Discovery, and handles commands."""

    def __init__(
        self,
        zones_mgr,
        on_clean_all,
        on_clean_zone,
        on_stop,
        on_dock,
        on_toggle_keepout,
        get_state_fn,
        logger=None,
        sw_version: str = "0.0.1-alpha.1",
        on_clear_error=None,
        on_clean_zones=None,
    ):
        self.zones_mgr = zones_mgr
        self.on_clean_all = on_clean_all
        self.on_clean_zone = on_clean_zone
        self.on_clean_zones = on_clean_zones
        self.on_stop = on_stop
        self.on_dock = on_dock
        self.on_toggle_keepout = on_toggle_keepout
        self.get_state_fn = get_state_fn
        self.logger = logger
        self.sw_version = str(sw_version or "0.0.1-alpha.1")
        self.on_clear_error = on_clear_error

        self.prefix = os.environ.get("NEATO_MQTT_PREFIX", "neato_nav2").strip() or "neato_nav2"
        self.robot_name = os.environ.get("NEATO_ROBOT_NAME", "Neato Nav2").strip() or "Neato Nav2"
        self.sup_token = os.environ.get("SUPERVISOR_TOKEN", "")
        self.client = None
        self.connected = False
        self.stop_ev = threading.Event()
        self.pub_lock = threading.Lock()
        self.published_discovery_topics = set()
        self.last_error = ""

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _log(self, level: str, msg: str):
        if self.logger is not None:
            getattr(self.logger, level, self.logger.info)(f"[MqttBridge] {msg}")
        else:
            print(f"[MqttBridge] {msg}", flush=True)

    @staticmethod
    def _env_pair(primary: str, secondary: str, default: str = "") -> str:
        val = os.environ.get(primary) or os.environ.get(secondary)
        return val if val else default

    @classmethod
    def _direct_mqtt_creds(cls):
        host = cls._env_pair("MQTT_HOST", "NEATO_MQTT_HOST").strip()
        if not host:
            return None
        return {
            "host": host,
            "port": int(cls._env_pair("MQTT_PORT", "NEATO_MQTT_PORT", "1883")),
            "username": cls._env_pair("MQTT_USERNAME", "NEATO_MQTT_USERNAME"),
            "password": cls._env_pair("MQTT_PASSWORD", "NEATO_MQTT_PASSWORD"),
        }

    def _fetch_mqtt_creds(self):
        direct = self._direct_mqtt_creds()
        if direct is not None:
            return direct
        if not self.sup_token:
            return None
        body = supervisor_json("GET", "/services/mqtt", self.sup_token, timeout=8.0)
        data = body.get("data", body)
        if not data or not data.get("host"):
            raise RuntimeError(f"Invalid Supervisor MQTT response: {body!r}")
        return data

    def _make_client(self) -> mqtt.Client:
        if hasattr(mqtt, "CallbackAPIVersion"):
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{self.prefix}_bridge")
        else:
            client = mqtt.Client(client_id=f"{self.prefix}_bridge")
        client.will_set(f"{self.prefix}/availability", payload="offline", qos=1, retain=True)
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message
        return client

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        rc_val = getattr(reason_code, "value", reason_code)
        if rc_val != 0:
            self.last_error = f"MQTT connect rc={reason_code}"
            self._log("warning", self.last_error)
            return
        self.connected = True
        self.last_error = ""
        self._log("info", "Connected to MQTT broker; publishing HA Discovery")
        client.subscribe(f"{self.prefix}/cmd/#", qos=1)
        client.publish(f"{self.prefix}/availability", payload="online", qos=1, retain=True)
        self.publish_discovery()
        self.publish_state()

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code=None, properties=None):
        self.connected = False
        self._log("warning", f"Disconnected from MQTT broker (rc={reason_code})")

    @staticmethod
    def _clean_str_list(items) -> list:
        out = [str(z).strip() for z in items if str(z).strip()]
        return out or None

    @classmethod
    def _parse_zone_ids(cls, raw_ids) -> list:
        if isinstance(raw_ids, list):
            return cls._clean_str_list(raw_ids)
        if isinstance(raw_ids, str):
            return cls._clean_str_list(raw_ids.split(","))
        return None

    @staticmethod
    def _is_json_payload(payload: str) -> bool:
        return payload.startswith("{") or payload.startswith("[")

    @classmethod
    def _parse_clean_zones_payload(cls, payload: str) -> tuple:
        if not payload:
            return None, True, True, True
        if not cls._is_json_payload(payload):
            return cls._parse_zone_ids(payload), True, True, True
        parsed = json.loads(payload)
        if isinstance(parsed, list):
            return cls._parse_zone_ids(parsed), True, True, True
        if isinstance(parsed, dict):
            return (
                cls._parse_zone_ids(parsed.get("zone_ids")),
                bool(parsed.get("vacuum", True)),
                bool(parsed.get("brush", True)),
                bool(parsed.get("dock_after", True)),
            )
        return None, True, True, True

    def _handle_clean_zones(self, payload: str):
        zone_ids, vacuum, brush, dock_after = self._parse_clean_zones_payload(payload)
        if self.on_clean_zones is not None:
            self.on_clean_zones(zone_ids, vacuum, brush, dock_after)
        elif not zone_ids:
            self.on_clean_all()
        elif len(zone_ids) == 1:
            self.on_clean_zone(zone_ids[0])
        else:
            self._log("warning", f"on_clean_zones not configured; ignoring multi-zone request {zone_ids}")

    def _handle_keepout(self, zid: str, payload: str):
        toggle_map = {"ON": True, "TRUE": True, "1": True, "OFF": False, "FALSE": False, "0": False}
        self.on_toggle_keepout(zid, toggle_map.get(payload.upper(), None))

    def _dispatch_command(self, topic: str, payload: str):
        exact = {
            f"{self.prefix}/cmd/clean_all": lambda: self.on_clean_all(),
            f"{self.prefix}/cmd/clean_zones": lambda: self._handle_clean_zones(payload),
            f"{self.prefix}/cmd/stop": lambda: self.on_stop(),
            f"{self.prefix}/cmd/dock": lambda: self.on_dock(),
            f"{self.prefix}/cmd/clear_error": lambda: self.on_clear_error() if self.on_clear_error else None,
        }
        handler = exact.get(topic)
        if handler is not None:
            handler()
            return
        if topic.startswith(f"{self.prefix}/cmd/clean/"):
            self.on_clean_zone(topic.split(f"{self.prefix}/cmd/clean/", 1)[1])
        elif topic.startswith(f"{self.prefix}/cmd/keepout/"):
            self._handle_keepout(topic.split(f"{self.prefix}/cmd/keepout/", 1)[1], payload)

    def _run_command_safe(self, topic: str, payload: str):
        try:
            self._dispatch_command(topic, payload)
        except Exception as exc:
            self._log("error", f"Command error on {topic}: {exc}")

    def _on_message(self, client, userdata, msg):
        topic = msg.topic
        payload = msg.payload.decode("utf-8", errors="replace").strip()
        if client is None:
            self._run_command_safe(topic, payload)
            return
        threading.Thread(target=self._run_command_safe, args=(topic, payload), daemon=True).start()

    def _device_block(self) -> dict:
        return {
            "identifiers": [self.prefix],
            "name": self.robot_name,
            "manufacturer": "Neato / ROS 2 Jazzy",
            "model": "Botvac Nav2 Add-on",
            "sw_version": self.sw_version,
        }

    def _build_discovery_map(self, zones: dict) -> dict:
        device, avail = self._device_block(), [{"topic": f"{self.prefix}/availability"}]
        desired = {
            f"homeassistant/sensor/{self.prefix}/state/config": {
                "name": "State", "default_entity_id": f"sensor.{self.prefix}_state", "unique_id": f"{self.prefix}_state",
                "state_topic": f"{self.prefix}/state", "value_template": "{{ value_json.state }}",
                "json_attributes_topic": f"{self.prefix}/state", "icon": "mdi:robot-vacuum", "availability": avail, "device": device,
            }
        }
        for oid, name, icon, cmd in (
            ("clean_all", "Clean All Zones", "mdi:broom", f"{self.prefix}/cmd/clean_all"),
            ("stop", "Stop", "mdi:stop-circle-outline", f"{self.prefix}/cmd/stop"),
            ("dock", "Return to Dock", "mdi:home-import-outline", f"{self.prefix}/cmd/dock"),
            ("clear_error", "Clear Error", "mdi:alert-remove-outline", f"{self.prefix}/cmd/clear_error"),
        ):
            desired[f"homeassistant/button/{self.prefix}/{oid}/config"] = {
                "name": name, "default_entity_id": f"button.{self.prefix}_{oid}", "unique_id": f"{self.prefix}_{oid}",
                "command_topic": cmd, "icon": icon, "availability": avail, "device": device,
            }
        for z in zones.get("cleaning_zones", []):
            zid = z["id"]
            desired[f"homeassistant/button/{self.prefix}/clean_{zid}/config"] = {
                "name": f"Clean {z['name']}", "default_entity_id": f"button.{self.prefix}_clean_{zid}", "unique_id": f"{self.prefix}_clean_{zid}",
                "command_topic": f"{self.prefix}/cmd/clean/{zid}", "icon": "mdi:robot-vacuum-variant", "availability": avail, "device": device,
            }
        for ko in zones.get("keepout_zones", []):
            kid = ko["id"]
            desired[f"homeassistant/switch/{self.prefix}/keepout_{kid}/config"] = {
                "name": f"Keep-Out: {ko['name']}", "default_entity_id": f"switch.{self.prefix}_keepout_{kid}", "unique_id": f"{self.prefix}_keepout_{kid}",
                "command_topic": f"{self.prefix}/cmd/keepout/{kid}", "state_topic": f"{self.prefix}/keepout/{kid}/state",
                "payload_on": "ON", "payload_off": "OFF", "state_on": "ON", "state_off": "OFF", "icon": "mdi:cancel", "availability": avail, "device": device,
            }
        return desired

    @staticmethod
    def _ko_state_payload(ko: dict) -> str:
        return "ON" if ko.get("enabled", True) else "OFF"

    def _publish_discovery_locked(self):
        zones = self.zones_mgr.get_all()
        desired = self._build_discovery_map(zones)
        for stale_topic in list(self.published_discovery_topics - set(desired.keys())):
            self.client.publish(stale_topic, payload="", qos=1, retain=True)
            self.published_discovery_topics.discard(stale_topic)
        for topic, cfg in desired.items():
            self.client.publish(topic, payload=json.dumps(cfg), qos=1, retain=True)
            self.published_discovery_topics.add(topic)
        for ko in zones.get("keepout_zones", []):
            self.client.publish(f"{self.prefix}/keepout/{ko['id']}/state", payload=self._ko_state_payload(ko), qos=1, retain=True)

    def publish_discovery(self):
        if not self.client or not self.connected:
            return
        with self.pub_lock:
            self._publish_discovery_locked()

    def publish_state(self):
        if not self.client or not self.connected:
            return
        try:
            payload = self.get_state_fn()
            self.client.publish(f"{self.prefix}/state", payload=json.dumps(payload), qos=0, retain=False)
        except Exception as exc:
            self._log("debug", f"publish_state error: {exc}")

    def _apply_mqtt_auth(self, client, creds: dict):
        if creds.get("username"):
            client.username_pw_set(creds["username"], creds.get("password") or "")

    def _poll_connected_state(self):
        time.sleep(5.0)
        if self.connected:
            self.publish_state()

    def _run_mqtt_session(self) -> bool:
        creds = self._fetch_mqtt_creds()
        if creds is None:
            self._log("info", "MQTT disabled (no MQTT_HOST or SUPERVISOR_TOKEN configured)")
            return False
        client = self._make_client()
        self._apply_mqtt_auth(client, creds)
        self.client = client
        client.connect(creds["host"], int(creds.get("port", 1883)), keepalive=30)
        client.loop_start()
        while not self.stop_ev.is_set():
            self._poll_connected_state()
        client.loop_stop()
        client.disconnect()
        return True

    def _run_mqtt_step(self) -> bool:
        try:
            return self._run_mqtt_session()
        except Exception as exc:
            self.last_error = str(exc)
            self.connected = False
            self._log("warning", f"MQTT loop retry in 5s: {exc}")
            time.sleep(5.0)
            return True

    def _run(self):
        keep_going = True
        while keep_going and not self.stop_ev.is_set():
            keep_going = self._run_mqtt_step()

    def _publish_offline_safe(self):
        try:
            self.client.publish(f"{self.prefix}/availability", payload="offline", qos=1, retain=True)
        except Exception:
            pass

    def stop(self):
        self.stop_ev.set()
        if self.client and self.connected:
            self._publish_offline_safe()
