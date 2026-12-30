#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Home Assistant MQTT Discovery & command bridge for Vac'Ra."""

import json
import os
import threading
import time
from ha_supervisor import supervisor_json
from mqtt_discovery import (
    build_discovery_map,
    build_vacuum_state_payload,
    device_block,
    load_persisted_topics,
    save_persisted_topics,
)

import paho.mqtt.client as mqtt


def _default_discovery_store() -> str:
    return os.path.join(os.environ.get("NEATO_DATA_DIR", "/data").strip() or "/data", "mqtt_discovery_topics.json")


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
        on_pause=None,
        on_resume=None,
        on_toggle_brush_off=None,
        on_suction_preset=None,
        on_select_floor=None,
        get_floors_fn=None,
        discovery_store_path: str = None,
        robot_name: str = None,
    ):
        self.zones_mgr = zones_mgr
        self.on_clean_all = on_clean_all
        self.on_clean_zone = on_clean_zone
        self.on_clean_zones = on_clean_zones
        self.on_stop = on_stop
        self.on_dock = on_dock
        self.on_toggle_keepout = on_toggle_keepout
        self.on_pause = on_pause
        self.on_resume = on_resume
        self.on_toggle_brush_off = on_toggle_brush_off
        self.on_suction_preset = on_suction_preset
        self.on_select_floor = on_select_floor
        self.get_floors_fn = get_floors_fn
        self.get_state_fn = get_state_fn
        self.logger = logger
        self.sw_version = str(sw_version or "0.0.1-alpha.1")
        self.on_clear_error = on_clear_error

        self.prefix = os.environ.get("NEATO_MQTT_PREFIX", "vacra").strip() or "vacra"
        self.robot_name = self._resolve_robot_name(robot_name)
        self.sup_token = os.environ.get("SUPERVISOR_TOKEN", "")
        self.client = None
        self.connected = False
        self.stop_ev = threading.Event()
        self.pub_lock = threading.Lock()
        default_store = _default_discovery_store()
        self._discovery_store_path = default_store if discovery_store_path is None else discovery_store_path
        self.published_discovery_topics = load_persisted_topics(self._discovery_store_path)
        self._last_state_json = None
        self.last_error = ""

        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @staticmethod
    def _resolve_robot_name(robot_name) -> str:
        return str(robot_name or "").strip() or os.environ.get("NEATO_ROBOT_NAME", "Vac'Ra").strip() or "Vac'Ra"

    def _log(self, level: str, msg: str):
        if self.logger is not None:
            getattr(self.logger, level, self.logger.info)(f"[MqttBridge] {msg}")
        else:
            print(f"[MqttBridge] {msg}", flush=True)

    @staticmethod
    def _env_pair(primary: str, secondary: str, default: str = "") -> str:
        p = os.environ.get(primary)
        if p and p.strip():
            return p
        s = os.environ.get(secondary)
        return s if (s and s.strip()) else default

    @classmethod
    def _env_bool(cls, primary: str, secondary: str) -> bool:
        return cls._env_pair(primary, secondary).strip().lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _parse_port(raw, default: int = 1883) -> int:
        try:
            port = int(str(raw).strip())
        except (ValueError, TypeError):
            return default
        return port if 1 <= port <= 65535 else default

    @classmethod
    def _direct_mqtt_creds(cls):
        host = cls._env_pair("MQTT_HOST", "NEATO_MQTT_HOST").strip()
        if not host:
            return None
        return {
            "host": host,
            "port": cls._parse_port(cls._env_pair("MQTT_PORT", "NEATO_MQTT_PORT", "1883")),
            "username": cls._env_pair("MQTT_USERNAME", "NEATO_MQTT_USERNAME"),
            "password": cls._env_pair("MQTT_PASSWORD", "NEATO_MQTT_PASSWORD"),
            "tls": cls._env_bool("MQTT_TLS", "NEATO_MQTT_TLS"),
            "ca_certs": cls._env_pair("MQTT_CA_CERTS", "NEATO_MQTT_CA_CERTS").strip(),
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
        self._last_state_json = None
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
        out = [z.strip() for z in items if isinstance(z, str) and z.strip()]
        if not out:
            raise ValueError("zone_ids must contain at least one non-empty string")
        return out

    @staticmethod
    def _mqtt_bool(data: dict, key: str, default: bool) -> bool:
        from web.routes_map_helpers import parse_bool_opt
        return parse_bool_opt(data, key, default)

    @classmethod
    def _parse_zone_ids(cls, raw_ids) -> list:
        if isinstance(raw_ids, list):
            return cls._clean_str_list(raw_ids)
        if isinstance(raw_ids, str):
            return cls._clean_str_list(raw_ids.split(","))
        raise ValueError("zone_ids must be a list of strings or comma-separated string")

    @staticmethod
    def _is_json_payload(payload: str) -> bool:
        return payload.startswith(("{", "[", '"')) or payload.lower() in ("null", "true", "false")

    @staticmethod
    def _bad_plain_zone_token(tok: str) -> bool:
        return any(ch in tok for ch in ("{", "}", "[", "]", '"', "'"))

    @classmethod
    def _parse_clean_zones_dict(cls, parsed: dict) -> tuple:
        raw_ids = parsed.get("zone_ids")
        zids = None if raw_ids is None else cls._parse_zone_ids(raw_ids)
        return (
            zids,
            cls._mqtt_bool(parsed, "vacuum", True),
            cls._mqtt_bool(parsed, "brush", True),
            cls._mqtt_bool(parsed, "dock_after", True),
        )

    @classmethod
    def _parse_plain_zone_ids(cls, payload: str) -> list:
        ids = cls._parse_zone_ids(payload)
        if any(cls._bad_plain_zone_token(z) for z in ids):
            raise ValueError("Invalid characters in plain zone_ids payload")
        return ids

    @classmethod
    def _parse_clean_zones_payload(cls, payload: str) -> tuple:
        if not payload:
            return None, True, True, True
        if not cls._is_json_payload(payload):
            return cls._parse_plain_zone_ids(payload), True, True, True
        parsed = json.loads(payload)
        if isinstance(parsed, list):
            return cls._parse_zone_ids(parsed), True, True, True
        if isinstance(parsed, dict):
            return cls._parse_clean_zones_dict(parsed)
        raise ValueError("clean_zones payload must be a JSON object, list, or zone string")

    def _log_dispatch_failure(self, action: str, res):
        if isinstance(res, dict) and res.get("success") is False:
            self._log("warning", f"MQTT {action} rejected: {res.get('message') or 'unknown error'}")

    def _handle_clean_zones(self, payload: str):
        try:
            zone_ids, vacuum, brush, dock_after = self._parse_clean_zones_payload(payload)
        except (ValueError, TypeError) as exc:
            self._log("warning", f"Ignoring invalid clean_zones payload: {exc}")
            return
        if self.on_clean_zones is not None:
            self._log_dispatch_failure(f"clean_zones {zone_ids}", self.on_clean_zones(zone_ids, vacuum, brush, dock_after))
        elif not zone_ids:
            self._log_dispatch_failure("clean_all", self.on_clean_all())
        elif len(zone_ids) == 1:
            self._log_dispatch_failure(f"clean/{zone_ids[0]}", self.on_clean_zone(zone_ids[0]))
        else:
            self._log("warning", f"on_clean_zones not configured; ignoring multi-zone request {zone_ids}")

    @staticmethod
    def _parse_toggle_payload(payload: str) -> tuple:
        norm = str(payload or "").strip().upper()
        if norm in ("", "TOGGLE"):
            return True, None
        if norm in ("ON", "TRUE", "1", "YES"):
            return True, True
        if norm in ("OFF", "FALSE", "0", "NO"):
            return True, False
        return False, None

    def _handle_keepout(self, zid: str, payload: str):
        ok, val = self._parse_toggle_payload(payload)
        if not ok:
            self._log("warning", f"Ignoring invalid keepout toggle payload for {zid}: {payload!r}")
            return
        self.on_toggle_keepout(zid, val)

    def _handle_brush_off(self, zid: str, payload: str):
        if self.on_toggle_brush_off is None:
            return
        ok, val = self._parse_toggle_payload(payload)
        if not ok:
            self._log("warning", f"Ignoring invalid brush_off toggle payload for {zid}: {payload!r}")
            return
        self.on_toggle_brush_off(zid, val)

    def _is_paused_state(self) -> bool:
        if self.get_state_fn is None:
            return False
        try:
            st = self.get_state_fn() or {}
        except Exception:
            return False
        return st.get("mission_state") == "paused" or st.get("state") == "paused"

    def _handle_vacuum_start(self):
        if self._is_paused_state() and self.on_resume is not None:
            self.on_resume()
        else:
            self.on_clean_all()

    def _handle_vacuum_cmd(self, payload: str):
        cmd = payload.strip().lower()
        actions = {
            "start": self._handle_vacuum_start,
            "pause": self.on_pause,
            "stop": self.on_stop,
            "return_to_base": self.on_dock,
        }
        fn = actions.get(cmd)
        if fn is not None:
            fn()

    def _handle_fan_speed(self, payload: str):
        preset = payload.strip().lower()
        if self.on_suction_preset is not None and preset in ("eco", "normal", "turbo"):
            self.on_suction_preset(preset)

    def _handle_floor_select(self, payload: str):
        if self.on_select_floor is None:
            return
        want = payload.strip()
        if not want:
            return
        self.on_select_floor(want)

    def _dispatch_prefix_cmd(self, topic: str, payload: str):
        if topic.startswith(f"{self.prefix}/cmd/clean/"):
            zid = topic.split(f"{self.prefix}/cmd/clean/", 1)[1]
            self._log_dispatch_failure(f"clean/{zid}", self.on_clean_zone(zid))
        elif topic.startswith(f"{self.prefix}/cmd/keepout/"):
            self._handle_keepout(topic.split(f"{self.prefix}/cmd/keepout/", 1)[1], payload)
        elif topic.startswith(f"{self.prefix}/cmd/brush_off/"):
            self._handle_brush_off(topic.split(f"{self.prefix}/cmd/brush_off/", 1)[1], payload)

    def _dispatch_command(self, topic: str, payload: str):
        exact = {
            f"{self.prefix}/cmd/clean_all": lambda: self._log_dispatch_failure("clean_all", self.on_clean_all()),
            f"{self.prefix}/cmd/clean_zones": lambda: self._handle_clean_zones(payload),
            f"{self.prefix}/cmd/vacuum": lambda: self._handle_vacuum_cmd(payload),
            f"{self.prefix}/cmd/fan_speed": lambda: self._handle_fan_speed(payload),
            f"{self.prefix}/cmd/floor": lambda: self._handle_floor_select(payload),
            f"{self.prefix}/cmd/stop": lambda: self.on_stop(),
            f"{self.prefix}/cmd/dock": lambda: self.on_dock(),
            f"{self.prefix}/cmd/clear_error": lambda: self.on_clear_error() if self.on_clear_error else None,
        }
        handler = exact.get(topic)
        if handler is not None:
            handler()
            return
        self._dispatch_prefix_cmd(topic, payload)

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
        return device_block(self.prefix, self.robot_name, self.sw_version)

    def _build_discovery_map(self, zones: dict) -> dict:
        floors = self.get_floors_fn() if self.get_floors_fn is not None else None
        return build_discovery_map(self.prefix, self.robot_name, self.sw_version, zones, floors=floors)

    @staticmethod
    def _ko_state_payload(ko: dict) -> str:
        from zones_meta_helpers import zone_is_enabled
        return "ON" if zone_is_enabled(ko) else "OFF"

    @staticmethod
    def _valid_zone_id(z) -> str:
        from mqtt_discovery import _safe_zone_id
        return _safe_zone_id(z)

    def _publish_switch_states(self, items: list, kind: str):
        seen_zids = set()
        for z in (items if isinstance(items, list) else []):
            zid = self._valid_zone_id(z)
            if zid and zid not in seen_zids:
                seen_zids.add(zid)
                self.client.publish(f"{self.prefix}/{kind}/{zid}/state", payload=self._ko_state_payload(z), qos=1, retain=True)

    def _publish_discovery_locked(self):
        zones = self.zones_mgr.get_all()
        desired = self._build_discovery_map(zones)
        for stale_topic in list(self.published_discovery_topics - set(desired.keys())):
            self.client.publish(stale_topic, payload="", qos=1, retain=True)
            self.published_discovery_topics.discard(stale_topic)
        for topic, cfg in desired.items():
            self.client.publish(topic, payload=json.dumps(cfg), qos=1, retain=True)
            self.published_discovery_topics.add(topic)
        from mqtt_discovery import _dict_list
        self._publish_switch_states(_dict_list(zones, "keepout_zones"), "keepout")
        self._publish_switch_states(_dict_list(zones, "brush_off_zones"), "brush_off")
        save_persisted_topics(self._discovery_store_path, self.published_discovery_topics)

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
            state_json = json.dumps(payload, sort_keys=True)
            if state_json == self._last_state_json:
                return
            self._last_state_json = state_json
            vac_json = json.dumps(build_vacuum_state_payload(payload), sort_keys=True)
            self.client.publish(f"{self.prefix}/state", payload=state_json, qos=0, retain=True)
            self.client.publish(f"{self.prefix}/vacuum_state", payload=vac_json, qos=0, retain=True)
        except Exception as exc:
            self._log("debug", f"publish_state error: {exc}")

    def _apply_mqtt_auth(self, client, creds: dict):
        if creds.get("username"):
            client.username_pw_set(creds["username"], creds.get("password") or "")

    @staticmethod
    def _cred_bool(creds: dict, key: str) -> bool:
        val = creds.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            return False
        from web.routes_map_helpers import parse_bool_opt
        try:
            return parse_bool_opt(creds, key, False)
        except ValueError:
            return False

    @classmethod
    def _tls_enabled(cls, creds: dict) -> bool:
        return cls._cred_bool(creds, "ssl") or cls._cred_bool(creds, "tls") or cls._env_bool("MQTT_TLS", "NEATO_MQTT_TLS")

    @classmethod
    def _apply_mqtt_tls(cls, client, creds: dict):
        if not cls._tls_enabled(creds):
            return
        ca = str(creds.get("ca_certs") or cls._env_pair("MQTT_CA_CERTS", "NEATO_MQTT_CA_CERTS") or "").strip() or None
        client.tls_set(ca_certs=ca)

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
        self._apply_mqtt_tls(client, creds)
        self.client = client
        client.connect(creds["host"], self._parse_port(creds.get("port", 1883)), keepalive=30)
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
