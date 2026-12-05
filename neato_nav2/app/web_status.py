#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Phase 3 Ingress Web UI, Keep-Out live compiler, Boustrophedon Clean Runner & MQTT Bridge (port 8099)."""

import asyncio
import html
import io
import json
import math
import os
import threading
import time

from aiohttp import web
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_msgs.srv import LoadMap
from PIL import Image
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger

from coverage_planner import plan_coverage
from mqtt_bridge import MqttBridge
from zones_manager import ZonesManager

ROBOT_NAME = os.environ.get("NEATO_ROBOT_NAME", "Neato Nav2").strip() or "Neato Nav2"
MAP_PGM = "/data/maps/map.pgm"
MAP_YAML = "/data/maps/map.yaml"
KEEPOUT_PGM = "/data/maps/keepout_mask.pgm"
KEEPOUT_YAML = "/data/maps/keepout_mask.yaml"


def load_map_meta() -> dict:
    meta = {"resolution": 0.05, "origin": [-4.0, -4.0, 0.0], "width": 160, "height": 160}
    if os.path.exists(MAP_YAML):
        with open(MAP_YAML, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("resolution:"):
                    meta["resolution"] = float(ln.split(":", 1)[1])
                elif ln.startswith("origin:"):
                    meta["origin"] = json.loads(ln.split(":", 1)[1])
    if os.path.exists(MAP_PGM):
        with Image.open(MAP_PGM) as im:
            meta["width"], meta["height"] = im.size
    return meta


class WebBridgeNode(Node):
    def __init__(self, meta: dict):
        super().__init__("neato_web_bridge")
        self.meta = meta
        self.cb_group = ReentrantCallbackGroup()

        self.latest_status = {
            "engaged": False,
            "auto_mode": False,
            "busy": None,
            "nav_state": "idle",
            "odom": [0, 0, 0],
            "amcl": [0, 0, 0],
            "fuel_pct": 0,
            "ext_pwr": 0,
            "valid_rays": 0,
            "lds_hz": 0,
            "vacuum_on": False,
            "brush_on": False,
            "wheel_drops": False,
            "bumpers": {},
            "last_event": "",
            "last_error": "",
        }
        self.latest_scan = []
        self.nav_state = "idle"
        self.keepout_sync_ok = False
        self.keepout_sync_msg = "Pending startup sync"
        self.last_preview = {"waypoints": [], "segments": [], "stats": {}}

        self.create_subscription(String, "/neato/status", self.on_status, 10, callback_group=self.cb_group)
        self.create_subscription(LaserScan, "/scan", self.on_scan, 10, callback_group=self.cb_group)
        self.pub_init_pose = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10, callback_group=self.cb_group)
        self.pub_goal_cmd = self.create_publisher(String, "/neato/goal_cmd", 10, callback_group=self.cb_group)

        self.cli_engage = self.create_client(Trigger, "/neato/engage", callback_group=self.cb_group)
        self.cli_disengage = self.create_client(Trigger, "/neato/disengage", callback_group=self.cb_group)
        self.cli_undock = self.create_client(Trigger, "/neato/undock", callback_group=self.cb_group)
        self.cli_dock = self.create_client(Trigger, "/neato/dock", callback_group=self.cb_group)
        self.cli_stop = self.create_client(Trigger, "/neato/stop", callback_group=self.cb_group)
        self.cli_vacuum_on = self.create_client(Trigger, "/neato/vacuum_on", callback_group=self.cb_group)
        self.cli_vacuum_off = self.create_client(Trigger, "/neato/vacuum_off", callback_group=self.cb_group)
        self.cli_brush_on = self.create_client(Trigger, "/neato/brush_on", callback_group=self.cb_group)
        self.cli_brush_off = self.create_client(Trigger, "/neato/brush_off", callback_group=self.cb_group)
        self.cli_load_mask = self.create_client(LoadMap, "/filter_mask_server/load_map", callback_group=self.cb_group)

        self.zones_mgr = ZonesManager("/data/zones.json")
        self.sync_lock = threading.Lock()
        self.mqtt_bridge = None

    def on_status(self, msg: String):
        try:
            data = json.loads(msg.data)
            self.latest_status = data
            if "nav_state" in data:
                self.nav_state = data["nav_state"]
        except json.JSONDecodeError:
            pass

    def on_scan(self, msg: LaserScan):
        pts = []
        for i in range(0, len(msg.ranges), 3):
            r = msg.ranges[i]
            if msg.range_min <= r <= msg.range_max:
                ang = msg.angle_min + i * msg.angle_increment
                pts.append([round(r * math.cos(ang), 3), round(r * math.sin(ang), 3)])
        self.latest_scan = pts

    def call_trigger(self, client, timeout=15.0) -> dict:
        if not client.wait_for_service(timeout_sec=3.0):
            return {"success": False, "message": "Service unavailable"}
        fut = client.call_async(Trigger.Request())
        ev = threading.Event()
        fut.add_done_callback(lambda _: ev.set())
        if not ev.wait(timeout=timeout):
            return {"success": False, "message": "Timeout"}
        r = fut.result()
        return {"success": r.success, "message": r.message}

    def publish_initial_pose(self, x: float, y: float, yaw: float) -> dict:
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.orientation.z = math.sin(0.5 * float(yaw))
        msg.pose.pose.orientation.w = math.cos(0.5 * float(yaw))
        msg.pose.covariance[0] = 0.08
        msg.pose.covariance[7] = 0.08
        msg.pose.covariance[35] = 0.08
        self.pub_init_pose.publish(msg)
        return {"success": True, "message": f"Initial pose set to ({x:.2f}, {y:.2f}, {yaw:.2f})"}

    def send_nav_goal(self, x: float, y: float, yaw: float = 0.0, has_yaw: bool = False, goal_id: str = None) -> dict:
        if not self.latest_status.get("engaged"):
            return {"success": False, "message": "Engage robot first"}
        self.nav_state = "navigating"
        payload = {"x": float(x), "y": float(y), "yaw": float(yaw), "has_yaw": bool(has_yaw)}
        if goal_id:
            payload["id"] = goal_id
        m = String()
        m.data = json.dumps(payload)
        self.pub_goal_cmd.publish(m)
        return {"success": True, "message": f"Goal ({x:.2f}, {y:.2f}) accepted"}

    def cancel_nav(self):
        m = String()
        m.data = json.dumps({"cancel": True})
        self.pub_goal_cmd.publish(m)
        self.nav_state = "cancelled"

    def sync_keepout_mask(self) -> dict:
        with self.sync_lock:
            compiled = self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
            ok = False
            result_code = -1
            msg_txt = "filter_mask_server unavailable"
            if self.cli_load_mask.wait_for_service(timeout_sec=3.0):
                req = LoadMap.Request()
                req.map_url = KEEPOUT_YAML
                fut = self.cli_load_mask.call_async(req)
                ev = threading.Event()
                fut.add_done_callback(lambda _: ev.set())
                if ev.wait(timeout=6.0) and fut.result() is not None:
                    result_code = int(fut.result().result)
                    ok = (result_code == 0)
                    msg_txt = (
                        f"KeepoutFilter synced ({compiled['enabled_keepouts']} active)"
                        if ok
                        else f"load_map returned result={result_code}"
                    )
                else:
                    msg_txt = "filter_mask_server/load_map timed out"
            self.keepout_sync_ok = ok
            self.keepout_sync_msg = msg_txt
            self.get_logger().info(f"Keepout mask sync: ok={ok} result={result_code} ({msg_txt})")
            return {
                "nav2_reload_ok": ok,
                "result": result_code,
                "enabled_keepouts": compiled["enabled_keepouts"],
                "message": msg_txt,
            }


class CleanMissionRunner:
    """Executes multi-room boustrophedon cleaning missions using onboard smooth path following."""

    def __init__(self, node: WebBridgeNode):
        self.node = node
        self.lock = threading.Lock()
        self.cancel_ev = threading.Event()
        self.thread = None
        self.state = "idle"
        self.active_zones = []
        self.wp_index = 0
        self.wp_total = 0
        self.message = "Idle"

    def get_status(self) -> dict:
        with self.lock:
            return {
                "state": self.state,
                "active_zones": list(self.active_zones),
                "wp_index": self.wp_index,
                "wp_total": self.wp_total,
                "message": self.message,
            }

    def cancel(self):
        self.cancel_ev.set()
        self.node.cancel_nav()
        with self.lock:
            if self.state == "running":
                self.state = "stopping"
                self.message = "Stopping clean mission..."

    def start(self, zone_ids=None, vacuum: bool = True, brush: bool = True, dock_after: bool = True) -> dict:
        with self.lock:
            if self.thread and self.thread.is_alive():
                return {"success": False, "message": "Cleaning mission already running"}

        sync_info = self.node.sync_keepout_mask()
        all_zones = self.node.zones_mgr.get_all()["cleaning_zones"]
        if zone_ids:
            wanted = set(zone_ids)
            selected = [z for z in all_zones if z["id"] in wanted]
        else:
            selected = list(all_zones)

        if not selected:
            return {"success": False, "message": "No matching cleaning zones selected"}

        amcl = self.node.latest_status.get("amcl") or [0.0, 0.0, 0.0]
        plan = plan_coverage(
            selected,
            self.node.meta,
            map_pgm=MAP_PGM,
            keepout_pgm=KEEPOUT_PGM,
            start_xy=(float(amcl[0]), float(amcl[1])),
        )
        self.node.last_preview = plan
        wps = plan["waypoints"]
        if not wps:
            return {"success": False, "message": "No reachable cleanable cells in selected zones"}

        with self.lock:
            self.cancel_ev.clear()
            self.state = "running"
            self.active_zones = [z["name"] for z in selected]
            self.wp_index = 0
            self.wp_total = len(wps)
            self.message = f"Starting clean ({len(selected)} zone(s), {len(wps)} waypoints)"
            self.thread = threading.Thread(
                target=self._run,
                args=(wps, bool(vacuum), bool(brush), bool(dock_after)),
                daemon=True,
            )
            self.thread.start()
        return {"success": True, "message": self.message, "stats": plan["stats"], "keepout_sync": sync_info}

    def _wait_nav_done(self, timeout_s: float = 65.0) -> str:
        time.sleep(0.25)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.cancel_ev.is_set():
                return "cancelled"
            if not self.node.latest_status.get("engaged") or self.node.latest_status.get("wheel_drops"):
                return "fault"
            st = str(self.node.nav_state)
            if st.startswith("done:") or st == "cancelled":
                return st
            time.sleep(0.25)
        return "timeout"

    def _ensure_engaged(self, max_tries: int = 3) -> bool:
        if self.node.latest_status.get("engaged"):
            return True
        for attempt in range(1, max_tries + 1):
            if self.cancel_ev.is_set() or self.node.latest_status.get("wheel_drops"):
                return False
            self._set_msg(f"Reconnecting robot (attempt {attempt}/{max_tries})...")
            r = self.node.call_trigger(self.node.cli_engage, timeout=25.0)
            if r["success"] and self.node.latest_status.get("engaged"):
                return True
            time.sleep(3.0)
        return bool(self.node.latest_status.get("engaged"))

    def _run(self, wps: list, vacuum: bool, brush: bool, dock_after: bool):
        final_state = "done"
        final_msg = "Clean completed"
        try:
            if not self._ensure_engaged(max_tries=3):
                raise RuntimeError("Unable to engage robot")

            if self.node.latest_status.get("ext_pwr", 0) == 1:
                self._set_msg("Undocking...")
                r = self.node.call_trigger(self.node.cli_undock, timeout=35.0)
                if not r["success"]:
                    raise RuntimeError(r["message"])

            if self.cancel_ev.is_set():
                final_state = "cancelled"
                final_msg = "Cancelled before transit"
                return

            start_idx = None
            for cand in range(min(5, len(wps))):
                if self.cancel_ev.is_set():
                    final_state = "cancelled"
                    final_msg = "Cancelled during transit"
                    return
                if not self.node.latest_status.get("engaged") and not self._ensure_engaged(max_tries=2):
                    break
                wp0 = wps[cand]
                self._set_msg(f"Transiting to {wp0['zone_name']} (entry {cand + 1})...")
                self.node.send_nav_goal(wp0["x"], wp0["y"], wp0["yaw"], has_yaw=True)
                st = self._wait_nav_done(timeout_s=90.0)
                if st == "done:4":
                    start_idx = cand
                    break
                if st == "cancelled":
                    final_state = "cancelled"
                    final_msg = "Cancelled during transit"
                    return
            if start_idx is None:
                raise RuntimeError(f"Transit to {wps[0]['zone_name']} failed after trying {min(5, len(wps))} entry points")

            if vacuum:
                self.node.call_trigger(self.node.cli_vacuum_on, timeout=8.0)
            if brush:
                self.node.call_trigger(self.node.cli_brush_on, timeout=8.0)

            consec_fail = 0
            idx = start_idx + 1
            while idx < len(wps):
                wp = wps[idx]
                if self.cancel_ev.is_set():
                    final_state = "cancelled"
                    final_msg = f"Cancelled at waypoint {idx}/{len(wps)}"
                    break
                fuel = float(self.node.latest_status.get("fuel_pct", 100.0) or 100.0)
                if 0.0 < fuel <= 20.0:
                    self.node.get_logger().warning(f"Battery low ({fuel:.0f}%); ending sweep early to dock")
                    final_msg = f"Low battery ({fuel:.0f}%) — returning to dock"
                    break
                if not self.node.latest_status.get("engaged"):
                    if self.node.latest_status.get("wheel_drops") or not self._ensure_engaged(max_tries=2):
                        final_state = "fault"
                        final_msg = f"Stopped during {wp['zone_name']} (fault)"
                        break
                    if vacuum:
                        self.node.call_trigger(self.node.cli_vacuum_on, timeout=8.0)
                    if brush:
                        self.node.call_trigger(self.node.cli_brush_on, timeout=8.0)

                with self.lock:
                    self.wp_index = idx + 1
                    self.message = f"Cleaning {wp['zone_name']} ({idx + 1}/{len(wps)})"

                self.node.send_nav_goal(wp["x"], wp["y"], wp["yaw"], has_yaw=False)
                st = self._wait_nav_done(timeout_s=50.0)
                if st == "done:4":
                    consec_fail = 0
                    idx += 1
                elif st == "cancelled":
                    final_state = "cancelled"
                    final_msg = f"Stopped during {wp['zone_name']} (cancelled)"
                    break
                elif st == "fault" and self.node.latest_status.get("wheel_drops"):
                    final_state = "fault"
                    final_msg = f"Stopped during {wp['zone_name']} (wheel_drop)"
                    break
                else:
                    if st == "fault" and not self.node.latest_status.get("engaged"):
                        if self._ensure_engaged(max_tries=2):
                            if vacuum:
                                self.node.call_trigger(self.node.cli_vacuum_on, timeout=8.0)
                            if brush:
                                self.node.call_trigger(self.node.cli_brush_on, timeout=8.0)
                    consec_fail += 1
                    self.node.get_logger().warning(f"Skipping waypoint {idx + 1} ({st}, consec={consec_fail})")
                    if consec_fail >= 3:
                        cur_zone = wp["zone_id"]
                        jump = min(idx + 4, len(wps))
                        for k in range(idx + 1, min(idx + 5, len(wps))):
                            if wps[k]["zone_id"] != cur_zone:
                                jump = k
                                break
                        self.node.get_logger().warning(
                            f"Bypassing blocked area in {wp['zone_name']}: jumping wp {idx + 1} -> {jump + 1}"
                        )
                        consec_fail = 0
                        idx = jump
                    else:
                        idx += 1
        except Exception as exc:
            final_state = "error"
            final_msg = f"Clean mission error: {exc}"
            self.node.get_logger().error(final_msg)
        finally:
            try:
                self.node.call_trigger(self.node.cli_vacuum_off, timeout=6.0)
                self.node.call_trigger(self.node.cli_brush_off, timeout=6.0)
            except Exception:
                pass
            time.sleep(0.3)
            if dock_after and not self.cancel_ev.is_set() and not self.node.latest_status.get("wheel_drops"):
                if not self.node.latest_status.get("engaged"):
                    self._ensure_engaged(max_tries=2)
                if self.node.latest_status.get("engaged"):
                    self._set_msg("Returning to dock...")
                    dr = self.node.call_trigger(self.node.cli_dock, timeout=180.0)
                    if dr["success"]:
                        self.node.call_trigger(self.node.cli_disengage, timeout=15.0)
                        final_msg = f"{final_msg} & docked"
                    else:
                        self.node.call_trigger(self.node.cli_disengage, timeout=15.0)
                        final_state = "error"
                        final_msg = f"Clean finished but dock failed: {dr['message']}"
            with self.lock:
                self.state = final_state
                self.message = final_msg
            if self.node.mqtt_bridge:
                self.node.mqtt_bridge.publish_state()

    def _set_msg(self, txt: str):
        with self.lock:
            self.message = txt


HTML_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__ROBOT_NAME__</title>
<style>
  :root{--bg:#0b1220;--panel:#111a2e;--border:#26334d;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--ok:#22c55e;--warn:#f59e0b;--danger:#ef4444}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font-family:Inter,Segoe UI,sans-serif;padding:14px}
  .top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px}
  h2{margin:0;font-size:19px} .badges{display:flex;gap:8px;flex-wrap:wrap;font-size:12px}
  .badge{background:var(--panel);border:1px solid var(--border);border-radius:999px;padding:4px 10px}
  .badge.ok{border-color:#16a34a;color:#86efac} .badge.warn{border-color:#d97706;color:#fde68a}
  .layout{display:grid;grid-template-columns:1fr 330px;gap:14px;align-items:start}
  @media(max-width:980px){.layout{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px}
  .toolbar{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;align-items:center}
  button{background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:8px;padding:7px 11px;cursor:pointer;font-weight:600;font-size:12px}
  button:hover{background:#334155} button.active{background:#0284c7;border-color:#7dd3fc}
  button.primary{background:#0369a1;border-color:#38bdf8} button.ok{background:#166534;border-color:#22c55e}
  button.danger{background:#7f1d1d;border-color:#ef4444} button.sm{padding:4px 8px;font-size:11px}
  canvas{background:#070d18;border:1px solid var(--border);border-radius:10px;width:100%;height:auto;cursor:crosshair;display:block}
  h3{margin:10px 0 6px;font-size:14px;color:#cbd5e1;display:flex;justify-content:space-between;align-items:center}
  .list{display:flex;flex-direction:column;gap:5px;max-height:240px;overflow-y:auto}
  .item{display:flex;align-items:center;justify-content:space-between;gap:6px;background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:6px 8px;font-size:12px}
  .item label{display:flex;align-items:center;gap:6px;cursor:pointer;flex:1}
  .dot{width:10px;height:10px;border-radius:50%;display:inline-block}
  .drawbar{display:none;background:#172554;border:1px solid #3b82f6;border-radius:8px;padding:8px;margin-bottom:8px;gap:6px;flex-wrap:wrap;align-items:center;font-size:12px}
  .drawbar.show{display:flex}
  input[type=text]{background:#0b1220;border:1px solid #334155;color:#f8fafc;border-radius:6px;padding:5px 8px;font-size:12px}
  .sub{font-size:11px;color:var(--muted);margin-top:4px}
</style></head><body>
<div class="top">
  <h2>__ROBOT_NAME__ Control</h2>
  <div class="badges" id="badges">Loading...</div>
</div>

<div class="layout">
  <div class="card">
    <div class="toolbar">
      <button id="m_select" class="active" onclick="setMode('select')">Select Rooms</button>
      <button id="m_nav" onclick="setMode('nav')">Navigate Here</button>
      <button id="m_ko" onclick="setMode('draw_ko')">+ Draw Keep-Out</button>
      <button id="m_room" onclick="setMode('draw_room')">+ Draw Cleaning Zone</button>
      <span style="flex:1"></span>
      <button onclick="callApi('api/engage')">Engage</button>
      <button onclick="callApi('api/undock')">Undock</button>
      <button onclick="callApi('api/dock')">Dock</button>
      <button class="danger" onclick="callApi('api/stop')">STOP</button>
      <button onclick="callApi('api/disengage')">Disengage</button>
    </div>
    <div id="drawbar" class="drawbar">
      <span id="draw_hint">Click corners on map (3+ points)</span>
      <input id="draw_name" type="text" placeholder="Zone name..." />
      <button class="ok sm" onclick="finishPoly()">Save Zone</button>
      <button class="sm" onclick="polyPts.pop();draw()">Undo Point</button>
      <button class="danger sm" onclick="setMode('select')">Cancel</button>
    </div>
    <canvas id="cv"></canvas>
    <div class="sub" id="foot">Click the map to select zones, draw keep-out areas, or set a navigation goal.</div>
  </div>

  <div class="card">
    <div id="mission_box" style="font-size:12px;background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:8px">
      <strong>Mission:</strong> <span id="mission_txt">Idle</span>
    </div>

    <h3>Cleaning Zones <button class="sm" onclick="resetRooms()">Clear Zones</button></h3>
    <div class="list" id="rooms_list"></div>
    <div class="toolbar" style="margin-top:8px;margin-bottom:4px">
      <button onclick="previewClean()">Preview Path</button>
      <button class="ok" onclick="startClean(false)">Clean Selected</button>
      <button class="primary" onclick="startClean(true)">Clean All</button>
    </div>
    <div class="sub" id="preview_stats"></div>

    <h3>Keep-Out Zones <span id="ko_sync" class="badge" style="font-size:10px">--</span></h3>
    <div class="list" id="ko_list"></div>
  </div>
</div>

<script>
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let meta = null, mapImg = new Image(), st = {}, zones = {cleaning_zones:[], keepout_zones:[]}, S = 3;
let mode = 'select', selectedRooms = new Set(), polyPts = [], preview = null;
mapImg.src = 'api/map.png';

async function init() {
  meta = await (await fetch('api/meta')).json();
  S = Math.max(1, Math.min(4, Math.floor(900 / Math.max(meta.width, meta.height))));
  cv.width = meta.width * S; cv.height = meta.height * S;
  await refreshZones();
  await poll();
  setInterval(poll, 750);
}

async function refreshZones() {
  zones = await (await fetch('api/zones')).json();
  renderLists();
  draw();
}

async function poll() {
  try {
    st = await (await fetch('api/state')).json();
    if (st.preview && st.preview.segments && st.preview.segments.length && !preview) preview = st.preview;
    renderStatus();
    draw();
  } catch(e) {}
}

async function callApi(url, body=null, method='POST') {
  const opt = body ? {method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {method};
  const r = await (await fetch(url, opt)).json();
  document.getElementById('foot').innerText = r.message || JSON.stringify(r);
  poll();
  return r;
}

function setMode(m) {
  mode = m; polyPts = [];
  ['m_select','m_nav','m_ko','m_room'].forEach(id => document.getElementById(id).classList.remove('active'));
  const mapBtn = {select:'m_select', nav:'m_nav', draw_ko:'m_ko', draw_room:'m_room'};
  document.getElementById(mapBtn[m]).classList.add('active');
  const db = document.getElementById('drawbar');
  db.classList.toggle('show', m === 'draw_ko' || m === 'draw_room');
  document.getElementById('draw_name').value = m === 'draw_ko' ? 'Keep-Out' : 'Custom Zone';
  draw();
}

function worldToCanvas(wx, wy) {
  const col = (wx - meta.origin[0]) / meta.resolution;
  const rowFromTop = meta.height - 1 - ((wy - meta.origin[1]) / meta.resolution);
  return [col * S, rowFromTop * S];
}
function canvasToWorld(px, py) {
  const col = px / S;
  const rowFromTop = py / S;
  return [meta.origin[0] + col * meta.resolution, meta.origin[1] + (meta.height - 1 - rowFromTop) * meta.resolution];
}

function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-9) + xi)) inside = !inside;
  }
  return inside;
}

cv.addEventListener('click', async (ev) => {
  if (!meta) return;
  const r = cv.getBoundingClientRect();
  const px = (ev.clientX - r.left) * (cv.width / r.width);
  const py = (ev.clientY - r.top) * (cv.height / r.height);
  const [wx, wy] = canvasToWorld(px, py);
  if (mode === 'nav') {
    callApi('api/navigate', {x: wx, y: wy, yaw: 0.0, has_yaw: false});
  } else if (mode === 'draw_ko' || mode === 'draw_room') {
    polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]);
    draw();
  } else if (mode === 'select') {
    for (const z of zones.cleaning_zones) {
      if (pointInPoly(wx, wy, z.polygon)) {
        if (selectedRooms.has(z.id)) selectedRooms.delete(z.id); else selectedRooms.add(z.id);
        renderLists(); draw(); break;
      }
    }
  }
});

async function finishPoly() {
  if (polyPts.length < 3) { alert('Need at least 3 points'); return; }
  const name = document.getElementById('draw_name').value.trim() || (mode === 'draw_ko' ? 'Keep-Out' : 'Zone');
  if (mode === 'draw_ko') {
    await callApi('api/zones/keepout', {name, enabled: true, polygon: polyPts});
  } else {
    await callApi('api/zones/cleaning', {name, polygon: polyPts});
  }
  setMode('select');
  await refreshZones();
}

async function toggleKeepout(id) {
  await callApi(`api/zones/keepout/${id}/toggle`, {});
  await refreshZones();
}
async function delKeepout(id) {
  await callApi(`api/zones/keepout/${id}`, null, 'DELETE');
  await refreshZones();
}
async function delRoom(id) {
  selectedRooms.delete(id);
  await callApi(`api/zones/cleaning/${id}`, null, 'DELETE');
  await refreshZones();
}
async function resetRooms() {
  if (!confirm('Clear all cleaning zones?')) return;
  selectedRooms.clear();
  await callApi('api/zones/reset_rooms', {});
  await refreshZones();
}
async function previewClean() {
  const ids = Array.from(selectedRooms);
  const res = await callApi('api/preview_coverage', {zone_ids: ids});
  preview = res;
  if (res.stats) {
    document.getElementById('preview_stats').innerText =
      `Sweep: ${res.stats.waypoint_count} pts, ${res.stats.est_length_m} m, ${res.stats.cleanable_area_m2} m^2`;
  }
  draw();
}
async function startClean(all) {
  const ids = all ? [] : Array.from(selectedRooms);
  const res = await callApi('api/clean_zones', {zone_ids: ids, vacuum: true, brush: true, dock_after: true});
  if (res.stats) document.getElementById('preview_stats').innerText = `Cleaning ${res.stats.waypoint_count} pts`;
}

function renderLists() {
  const rl = document.getElementById('rooms_list'); rl.innerHTML = '';
  for (const z of zones.cleaning_zones) {
    const chk = selectedRooms.has(z.id) ? 'checked' : '';
    const d = document.createElement('div'); d.className = 'item';
    d.innerHTML = `<label><input type="checkbox" ${chk} onchange="if(this.checked)selectedRooms.add('${z.id}');else selectedRooms.delete('${z.id}');draw()"><span class="dot" style="background:${z.color||'#38bdf8'}"></span>${z.name}</label><button class="danger sm" onclick="delRoom('${z.id}')">X</button>`;
    rl.appendChild(d);
  }
  const kl = document.getElementById('ko_list'); kl.innerHTML = '';
  for (const k of zones.keepout_zones) {
    const d = document.createElement('div'); d.className = 'item';
    const on = k.enabled !== false;
    d.innerHTML = `<span style="flex:1">${k.name}</span><button class="${on?'ok':'sm'} sm" onclick="toggleKeepout('${k.id}')">${on?'ON':'OFF'}</button><button class="danger sm" onclick="delKeepout('${k.id}')">X</button>`;
    kl.appendChild(d);
  }
}

function renderStatus() {
  const s = st.status || {};
  const m = st.mission || {};
  const ks = st.keepout_sync || {};
  document.getElementById('badges').innerHTML =
    `<span class="badge ${s.engaged?'ok':''}">Engaged: ${!!s.engaged}</span>` +
    `<span class="badge">Battery: ${s.fuel_pct||0}% ${s.ext_pwr?'(Docked)':''}</span>` +
    `<span class="badge">Nav: ${st.nav_state||'idle'}</span>` +
    `<span class="badge">LDS: ${s.valid_rays||0} (${s.lds_hz||0}Hz)</span>`;
  document.getElementById('mission_txt').innerText = `${m.state||'idle'} - ${m.message||''}`;
  const kb = document.getElementById('ko_sync');
  kb.innerText = ks.ok ? 'Nav2 Synced' : (ks.message || 'Pending');
  kb.className = 'badge ' + (ks.ok ? 'ok' : 'warn');
}

function drawPoly(poly, fill, stroke, dash=[]) {
  if (!poly || poly.length < 2) return;
  ctx.save(); ctx.beginPath();
  poly.forEach((p, idx) => { const [x,y] = worldToCanvas(p[0], p[1]); if(idx===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
  if (poly.length >= 3) ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  ctx.setLineDash(dash); ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke();
  ctx.restore();
}

function draw() {
  if (!meta) return;
  const s = st.status || {};
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (mapImg.complete) {
    ctx.save();
    ctx.imageSmoothingEnabled = false; ctx.drawImage(mapImg, 0, 0, cv.width, cv.height); ctx.restore();
  }
  for (const z of zones.cleaning_zones) {
    const sel = selectedRooms.has(z.id);
    const col = z.color || '#38bdf8';
    drawPoly(z.polygon, sel ? col+'55' : col+'22', sel ? '#ffffff' : col, sel ? [] : [4,4]);
    const cx = z.polygon.reduce((a,p)=>a+p[0],0)/z.polygon.length;
    const cy = z.polygon.reduce((a,p)=>a+p[1],0)/z.polygon.length;
    const [tx, ty] = worldToCanvas(cx, cy);
    ctx.fillStyle = '#e2e8f0'; ctx.font = 'bold 12px Inter,sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(z.name, tx, ty);
  }
  for (const k of zones.keepout_zones) {
    const on = k.enabled !== false;
    drawPoly(k.polygon, on ? 'rgba(239,68,68,0.38)' : 'rgba(148,163,184,0.12)', on ? '#ef4444' : '#64748b', on ? [] : [5,5]);
  }
  if (preview && preview.segments) {
    ctx.save(); ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 1.6;
    for (const seg of preview.segments) {
      const [x1,y1] = worldToCanvas(seg[0][0], seg[0][1]);
      const [x2,y2] = worldToCanvas(seg[1][0], seg[1][1]);
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.restore();
  }
  if (polyPts.length) drawPoly(polyPts, 'rgba(56,189,248,0.2)', '#38bdf8', [3,3]);

  const p = s.amcl || s.odom || [0,0,0];
  const th = p[2] || 0;
  ctx.fillStyle = '#38bdf8';
  for (const pt of (st.scan || [])) {
    const wx = p[0] + pt[0]*Math.cos(th) - pt[1]*Math.sin(th);
    const wy = p[1] + pt[0]*Math.sin(th) + pt[1]*Math.cos(th);
    const [sx, sy] = worldToCanvas(wx, wy);
    ctx.fillRect(sx-1.5, sy-1.5, 3, 3);
  }
  const [rx, ry] = worldToCanvas(p[0], p[1]);
  ctx.fillStyle = '#f43f5e'; ctx.beginPath(); ctx.arc(rx, ry, 7, 0, Math.PI*2); ctx.fill();
  const [ax, ay] = worldToCanvas(p[0] + 0.35*Math.cos(th), p[1] + 0.35*Math.sin(th));
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(ax, ay); ctx.stroke();
}
init();
</script></body></html>
"""


def main():
    rclpy.init()
    meta = load_map_meta()
    node = WebBridgeNode(meta)
    mission = CleanMissionRunner(node)

    def get_mqtt_state():
        s = node.latest_status
        ms = mission.get_status()
        if ms["state"] == "running":
            top_state = "cleaning"
        elif node.nav_state == "navigating":
            top_state = "navigating"
        elif s.get("ext_pwr") == 1:
            top_state = "docked"
        elif s.get("wheel_drops"):
            top_state = "error"
        else:
            top_state = "idle"
        return {
            "state": top_state,
            "engaged": s.get("engaged", False),
            "fuel_pct": s.get("fuel_pct", 0),
            "ext_pwr": s.get("ext_pwr", 0),
            "amcl": s.get("amcl", [0, 0, 0]),
            "mission_state": ms["state"],
            "active_zones": ms["active_zones"],
            "wp_index": ms["wp_index"],
            "wp_total": ms["wp_total"],
            "mission_message": ms["message"],
            "keepout_synced": node.keepout_sync_ok,
        }

    def handle_mqtt_toggle_keepout(kid, val):
        node.zones_mgr.toggle_keepout(kid, val)
        node.sync_keepout_mask()
        if node.mqtt_bridge:
            node.mqtt_bridge.publish_discovery()
            node.mqtt_bridge.publish_state()

    def handle_mqtt_stop():
        mission.cancel()
        node.call_trigger(node.cli_stop, timeout=5.0)

    node.mqtt_bridge = MqttBridge(
        node.zones_mgr,
        on_clean_all=lambda: mission.start(None, True, True, True),
        on_clean_zone=lambda zid: mission.start([zid], True, True, True),
        on_stop=handle_mqtt_stop,
        on_dock=lambda: (mission.cancel(), node.call_trigger(node.cli_dock, timeout=180.0)),
        on_toggle_keepout=handle_mqtt_toggle_keepout,
        get_state_fn=get_mqtt_state,
        logger=node.get_logger(),
    )

    def startup_sync():
        time.sleep(8.0)
        for _ in range(4):
            res = node.sync_keepout_mask()
            if res["nav2_reload_ok"]:
                if node.mqtt_bridge:
                    node.mqtt_bridge.publish_discovery()
                break
            time.sleep(3.0)

    threading.Thread(target=startup_sync, daemon=True).start()

    exe = MultiThreadedExecutor(num_threads=4)
    exe.add_node(node)
    threading.Thread(target=exe.spin, daemon=True).start()

    app = web.Application()

    async def run_bg(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    async def h_index(_):
        return web.Response(text=HTML_PAGE.replace("__ROBOT_NAME__", html.escape(ROBOT_NAME)), content_type="text/html")

    async def h_meta(_):
        return web.json_response(node.meta)

    async def h_state(_):
        return web.json_response({
            "status": node.latest_status,
            "scan": node.latest_scan,
            "nav_state": node.nav_state,
            "mission": mission.get_status(),
            "keepout_sync": {"ok": node.keepout_sync_ok, "message": node.keepout_sync_msg},
            "preview": node.last_preview if mission.get_status()["state"] == "running" else None,
        })

    async def h_map(_):
        buf = io.BytesIO()
        with Image.open(MAP_PGM) as im:
            im.convert("RGB").save(buf, format="PNG")
        return web.Response(body=buf.getvalue(), content_type="image/png")

    async def h_engage(_):
        return web.json_response(await run_bg(node.call_trigger, node.cli_engage, 25.0))

    async def h_disengage(_):
        mission.cancel()
        return web.json_response(await run_bg(node.call_trigger, node.cli_disengage, 15.0))

    async def h_undock(_):
        return web.json_response(await run_bg(node.call_trigger, node.cli_undock, 35.0))

    async def h_dock(_):
        mission.cancel()
        return web.json_response(await run_bg(node.call_trigger, node.cli_dock, 180.0))

    async def h_stop(_):
        mission.cancel()
        return web.json_response(await run_bg(node.call_trigger, node.cli_stop, 5.0))

    async def h_nav(request):
        data = await request.json()
        return web.json_response(node.send_nav_goal(data["x"], data["y"], data.get("yaw", 0.0), data.get("has_yaw", "yaw" in data)))

    async def h_initialpose(request):
        data = await request.json()
        return web.json_response(node.publish_initial_pose(data.get("x", 0.0), data.get("y", 0.0), data.get("yaw", 0.0)))

    async def h_vac_on(_):
        return web.json_response(await run_bg(node.call_trigger, node.cli_vacuum_on, 10.0))

    async def h_vac_off(_):
        return web.json_response(await run_bg(node.call_trigger, node.cli_vacuum_off, 10.0))

    async def h_brush_on(_):
        return web.json_response(await run_bg(node.call_trigger, node.cli_brush_on, 10.0))

    async def h_brush_off(_):
        return web.json_response(await run_bg(node.call_trigger, node.cli_brush_off, 10.0))

    async def h_zones_get(_):
        return web.json_response(node.zones_mgr.get_all())

    async def h_keepout_upsert(request):
        data = await request.json()
        z = node.zones_mgr.upsert_keepout(data)
        sync_res = await run_bg(node.sync_keepout_mask)
        if node.mqtt_bridge:
            node.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "zone": z, **sync_res})

    async def h_keepout_toggle(request):
        zid = request.match_info["id"]
        try:
            body = await request.json()
        except Exception:
            body = {}
        z = node.zones_mgr.toggle_keepout(zid, body.get("enabled") if isinstance(body, dict) else None)
        sync_res = await run_bg(node.sync_keepout_mask)
        if node.mqtt_bridge:
            node.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "zone": z, **sync_res})

    async def h_keepout_del(request):
        zid = request.match_info["id"]
        deleted = node.zones_mgr.delete_keepout(zid)
        sync_res = await run_bg(node.sync_keepout_mask)
        if node.mqtt_bridge:
            node.mqtt_bridge.publish_discovery()
        return web.json_response({"success": deleted, **sync_res})

    async def h_cleaning_upsert(request):
        data = await request.json()
        z = node.zones_mgr.upsert_cleaning_zone(data)
        if node.mqtt_bridge:
            node.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "zone": z})

    async def h_cleaning_del(request):
        zid = request.match_info["id"]
        deleted = node.zones_mgr.delete_cleaning_zone(zid)
        if node.mqtt_bridge:
            node.mqtt_bridge.publish_discovery()
        return web.json_response({"success": deleted})

    async def h_reset_rooms(_):
        node.zones_mgr.reset_default_rooms()
        if node.mqtt_bridge:
            node.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "message": "All cleaning zones cleared"})

    async def h_preview(request):
        data = await request.json()
        zone_ids = data.get("zone_ids") or []
        def compute():
            node.zones_mgr.compile_keepout_mask(node.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
            all_z = node.zones_mgr.get_all()["cleaning_zones"]
            sel = [z for z in all_z if z["id"] in set(zone_ids)] if zone_ids else list(all_z)
            amcl = node.latest_status.get("amcl") or [0.0, 0.0, 0.0]
            return plan_coverage(sel, node.meta, MAP_PGM, KEEPOUT_PGM, start_xy=(float(amcl[0]), float(amcl[1])))
        res = await run_bg(compute)
        node.last_preview = res
        return web.json_response(res)

    async def h_clean(request):
        data = await request.json()
        res = await run_bg(
            mission.start,
            data.get("zone_ids"),
            bool(data.get("vacuum", True)),
            bool(data.get("brush", True)),
            bool(data.get("dock_after", True)),
        )
        return web.json_response(res)

    app.router.add_get("/", h_index)
    app.router.add_get("/api/meta", h_meta)
    app.router.add_get("/api/state", h_state)
    app.router.add_get("/api/map.png", h_map)
    app.router.add_post("/api/engage", h_engage)
    app.router.add_post("/api/disengage", h_disengage)
    app.router.add_post("/api/undock", h_undock)
    app.router.add_post("/api/dock", h_dock)
    app.router.add_post("/api/stop", h_stop)
    app.router.add_post("/api/navigate", h_nav)
    app.router.add_post("/api/initialpose", h_initialpose)
    app.router.add_post("/api/vacuum_on", h_vac_on)
    app.router.add_post("/api/vacuum_off", h_vac_off)
    app.router.add_post("/api/brush_on", h_brush_on)
    app.router.add_post("/api/brush_off", h_brush_off)
    app.router.add_get("/api/zones", h_zones_get)
    app.router.add_post("/api/zones/keepout", h_keepout_upsert)
    app.router.add_post("/api/zones/keepout/{id}/toggle", h_keepout_toggle)
    app.router.add_delete("/api/zones/keepout/{id}", h_keepout_del)
    app.router.add_post("/api/zones/cleaning", h_cleaning_upsert)
    app.router.add_delete("/api/zones/cleaning/{id}", h_cleaning_del)
    app.router.add_post("/api/zones/reset_rooms", h_reset_rooms)
    app.router.add_post("/api/preview_coverage", h_preview)
    app.router.add_post("/api/clean_zones", h_clean)

    web.run_app(app, host="0.0.0.0", port=8099, handle_signals=True)


if __name__ == "__main__":
    main()
