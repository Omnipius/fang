# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""SLAM mapping lifecycle, dock calibration, and atomic PGM/YAML persistence."""

import io
import math
import os
import socket
import threading
import time

import numpy as np
from PIL import Image

from driver.dock_geometry import estimate_rear_dock_angle, estimate_side_dock_wall
from driver.map_persistence import (
    build_raw_map_from_msg,
    copy_posegraph_mirrors,
    persist_dock_calibration,
    persist_remap_sensor_features,
    remove_stale_posegraphs,
    write_checkpoint_dir,
    write_map_dir,
)
from map_cardinal_align import align_raw_map_cardinal
from map_cleaner import reconstruct_multilayer_maps
from map_layers import _mirror_to_ha, clear_aux_layers, load_sensor_features, rasterize_bumper_overhangs, rebuild_layers_from_clean, save_sensor_features


class MappingControllerMixin:
    def _compute_dock_calibration(self, ranges: list) -> dict:
        cal = {"dock_wall_target_m": 0.0, "dock_wall_yaw_ref_rad": 0.0, "dock_rear_angle_deg": 180.0}
        if not ranges or len(ranges) < 360:
            return cal
        cal["dock_rear_angle_deg"] = estimate_rear_dock_angle(ranges)
        side = estimate_side_dock_wall(ranges)
        if side is not None:
            cal["dock_wall_target_m"], cal["dock_wall_yaw_ref_rad"] = side
        return cal

    def _open_bridge_socket(self, hot_reconnect: bool):
        try:
            self.ha_switch(True)
        except Exception as exc:
            if not hot_reconnect:
                raise
            self.get_logger().warning(f"Hot reconnect HA switch call skipped: {exc}")
        time.sleep(0.2 if hot_reconnect else 0.8)
        s = None
        for conn_try in range(4):
            try:
                s = socket.create_connection((self.robot_host, self.robot_port), timeout=3.5)
                break
            except (ConnectionRefusedError, TimeoutError, OSError):
                if conn_try >= 3:
                    raise
                time.sleep(0.8)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._apply_tcp_keepalive(s)
        return s

    @staticmethod
    def _apply_tcp_keepalive(s):
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            for opt_name, opt_val in (("TCP_KEEPIDLE", 5), ("TCP_KEEPINTVL", 2), ("TCP_KEEPCNT", 3)):
                opt = getattr(socket, opt_name, None)
                if opt is not None:
                    s.setsockopt(socket.IPPROTO_TCP, opt, opt_val)
        except OSError:
            pass

    def _reset_mapping_session_state(self):
        self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        self._slam_odom_offset = [0.0, 0.0, 0.0]
        self._slam_odom_started = True
        self._last_telem_ts = 0.0
        with self.map_lock:
            self.latest_map = None
        self.dock_calib_ranges = None

    def _start_manual_mapping(self) -> dict:
        self._handshake_cmd("TestMode On", wait_s=3.0)
        self._handshake_cmd("SetLDSRotation On", wait_s=2.5)
        self._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.5)
        time.sleep(2.5)
        ack = self._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
        if "AUTO_ON" not in ack:
            raise RuntimeError(f"Failed to enter #AUTO ON: {ack!r}")
        self._send_geom_config()
        self.auto_mode = True
        self.engaged = True
        return {"success": True, "mode": "manual", "slam_active": self.is_slam_active(), "message": "Manual mapping started (robot engaged)"}

    def _finish_passive_handshake(self) -> bool:
        pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
        if "#PONG" not in pong or self.rx_stop_ev.is_set():
            return False
        ack = self._handshake_cmd("#PASSIVE ON", wait_s=2.0, expect="#ACK PASSIVE_ON")
        return "PASSIVE_ON" in ack and not self.rx_stop_ev.is_set()

    def _reconnect_passive_mapping_once(self) -> bool:
        with self.ctrl_lock:
            if self.rx_stop_ev.is_set():
                return False
            try:
                if hasattr(self, "_accumulate_slam_odom_before_reset"):
                    self._accumulate_slam_odom_before_reset(zero_odom=True)
                s = self._open_bridge_socket(hot_reconnect=True)
                if self.rx_stop_ev.is_set():
                    s.close()
                    return False
                self.sock = s
                self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
                self.rx_thread.start()
                if not self._finish_passive_handshake():
                    raise RuntimeError("Passive reconnect aborted or handshake failed")
                self._last_telem_ts = 0.0
                self.passive_mapping = True
                return True
            except Exception as exc:
                self.get_logger().warning(f"[PASSIVE_RECONNECT] Attempt failed: {exc}")
                self._close_sock_quiet()
                return False

    def _finish_manual_handshake(self) -> bool:
        pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
        if "#PONG" not in pong or self.rx_stop_ev.is_set():
            return False
        self._handshake_cmd("TestMode On", wait_s=2.5)
        self._handshake_cmd("SetLDSRotation On", wait_s=2.0)
        self._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.0)
        time.sleep(1.0)
        ack = self._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
        return "AUTO_ON" in ack and not self.rx_stop_ev.is_set()

    def _reconnect_safe_to_engage(self) -> bool:
        if self.rx_stop_ev.is_set() or getattr(self, "wheel_drops", False):
            return False
        exp = getattr(self, "_frontier_explorer", None)
        if exp is not None and exp._stop_ev.is_set():
            return False
        err = (getattr(self, "last_error", "") or "").lower()
        return ("watchdog" not in err) and (not err.startswith("wheel extended"))

    def _finalize_manual_reconnect(self) -> bool:
        self._send_geom_config()
        if hasattr(self, "_push_initial_tf_line"):
            self._push_initial_tf_line()
        tr = getattr(self, "_realtime_tracker", None)
        if tr is not None and hasattr(tr, "mark_wide_search"):
            tr.mark_wide_search()
        if not self._reconnect_safe_to_engage():
            return False
        if hasattr(self, "goal_cancel_ev"):
            self.goal_cancel_ev.clear()
        self.last_error = ""
        self.valid_rays = 0
        self._last_scan_ts = self._last_telem_ts = 0.0
        self.auto_mode = self.engaged = True
        self.get_logger().info("[MANUAL_RECONNECT] Resumed manual mapping bridge cleanly")
        return True

    def _reconnect_manual_mapping_once(self) -> bool:
        with self.ctrl_lock:
            if not self._reconnect_safe_to_engage():
                return False
            self._engage_handshake_active = True
            try:
                if hasattr(self, "_accumulate_slam_odom_before_reset"):
                    self._accumulate_slam_odom_before_reset(zero_odom=True)
                s = self._open_bridge_socket(hot_reconnect=True)
                if not self._reconnect_safe_to_engage():
                    s.close()
                    return False
                self.sock = s
                self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
                self.rx_thread.start()
                if not self._finish_manual_handshake() or not self._finalize_manual_reconnect():
                    raise RuntimeError("Manual reconnect aborted or handshake failed")
                return True
            except Exception as exc:
                self.get_logger().warning(f"[MANUAL_RECONNECT] Attempt failed: {exc}")
                self._close_sock_quiet()
                return False
            finally:
                self._engage_handshake_active = False

    def _start_stock_mapping(self) -> dict:
        ack = self._handshake_cmd("#PASSIVE ON", wait_s=2.0, expect="#ACK PASSIVE_ON")
        if "PASSIVE_ON" not in ack:
            raise RuntimeError(f"Failed to enter #PASSIVE ON: {ack!r}")
        self.passive_mapping = True
        self.scan_ev.clear()
        if self.scan_ev.wait(timeout=3.5) and (self.ext_pwr == 1 or self.vext_v >= 10.0) and self.valid_rays >= 50:
            self.dock_calib_ranges = list(self.last_ranges)
        self._send_line("Clean House")
        return {"success": True, "mode": "stock_clean", "slam_active": self.is_slam_active(), "message": "Mapping started (stock Clean House + slam_toolbox)"}

    def _start_frontier_mapping(self, auto_save: bool, auto_calibrate: bool) -> dict:
        from driver.frontier_explorer import FrontierExplorer
        res = self._start_manual_mapping()
        exp = FrontierExplorer(self)
        self._frontier_explorer = exp
        exp.start(auto_save=auto_save, auto_calibrate=auto_calibrate)
        return {**res, "mode": "frontier_explore", "message": "Autonomous zero-prior frontier exploration started"}

    def start_auto_calibration(self) -> dict:
        from driver.auto_calibrator import AutoCalibrator
        cal = getattr(self, "_auto_calibrator", None) or AutoCalibrator()
        self._auto_calibrator = cal
        ok = cal.start(self)
        return {"success": bool(ok), "status": cal.get_status()}

    def stop_auto_calibration(self) -> dict:
        cal = getattr(self, "_auto_calibrator", None)
        if cal is not None:
            cal.stop()
        return {"success": True}

    def start_mapping(self, mode: str = "stock_clean", dry_run: bool = False, auto_save: bool = True, auto_calibrate: bool = False) -> dict:
        if dry_run:
            slam_ok = self.is_slam_active()
            return {"success": bool(slam_ok), "slam_active": bool(slam_ok), "message": "Mapping stack active (dry run)" if slam_ok else "slam_toolbox not active yet"}
        with self.ctrl_lock:
            try:
                hot_reconnect = self._last_disconnect_ts > 0.0 and (time.monotonic() - self._last_disconnect_ts) < 60.0
                s = self._open_bridge_socket(hot_reconnect)
                self.rx_stop_ev.clear()
                self.auto_mode = self.passive_mapping = self.engaged = False
                self.sock = s
                self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
                self.rx_thread.start()
                pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
                if "#PONG" not in pong:
                    raise RuntimeError(f"Unexpected PING response: {pong!r}")
                self._reset_mapping_session_state()
                if mode == "frontier_explore":
                    return self._start_frontier_mapping(auto_save, auto_calibrate)
                return self._start_manual_mapping() if mode == "manual" else self._start_stock_mapping()
            except Exception as exc:
                self.last_error = str(exc)
                self._handle_disconnect()
                return {"success": False, "message": f"Mapping start failed: {exc}"}

    def render_live_map_png(self):
        builder = getattr(self, "_remap_2cm", None)
        if builder is not None:
            return builder.render_png()
        with self.map_lock:
            msg = self.latest_map
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return None
        w, h = int(msg.info.width), int(msg.info.height)
        raw = np.array(msg.data, dtype=np.int16).reshape((h, w))
        grid = np.full((h, w), 205, dtype=np.uint8)
        known = raw >= 0
        grid[known] = np.clip(254.0 - (np.clip(raw[known], 0, 100).astype(np.float32) * 2.54), 0, 254).astype(np.uint8)
        grid[raw >= 65] = 0
        grid[(raw >= 0) & (raw <= 25)] = 254
        buf = io.BytesIO()
        Image.fromarray(np.flipud(grid), mode="L").convert("RGB").save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def _write_map_dir(d: str, raw_img, img, disp_img, yaml_text: str):
        write_map_dir(d, raw_img, img, disp_img, yaml_text)

    def _copy_posegraph_mirrors(self, src_dir: str, base_name: str, targets: list):
        copy_posegraph_mirrors(src_dir, base_name, targets)

    def _destroy_client_quiet(self, cli):
        if cli is not None and hasattr(self, "destroy_client"):
            try:
                self.destroy_client(cli)
            except Exception:
                pass

    def _serialize_posegraph_to(self, src_dir: str, base_name: str, targets: list) -> bool:
        cli = None
        try:
            from slam_toolbox.srv import SerializePoseGraph
            cli = self.create_client(SerializePoseGraph, "/slam_toolbox/serialize_map")
            if not cli.wait_for_service(timeout_sec=1.5):
                return False
            os.makedirs(src_dir, exist_ok=True)
            req = SerializePoseGraph.Request()
            req.filename = os.path.join(src_dir, base_name)
            fut, ev = cli.call_async(req), threading.Event()
            fut.add_done_callback(lambda _: ev.set())
            res_obj = fut.result() if ev.wait(timeout=10.0) else None
            if res_obj is None or (hasattr(res_obj, "result") and int(res_obj.result) != 0):
                return False
            self._copy_posegraph_mirrors(src_dir, base_name, targets)
            return True
        except Exception as exc:
            self.get_logger().warning(f"SLAM posegraph serialization skipped: {exc}")
            return False
        finally:
            self._destroy_client_quiet(cli)

    def _serialize_slam_posegraph(self, targets: list):
        return self._serialize_posegraph_to("/data/maps", "map", targets)

    @staticmethod
    def _build_raw_map_from_msg(msg) -> tuple:
        return build_raw_map_from_msg(msg)

    @staticmethod
    def _write_checkpoint_dir(d: str, raw_img, yaml_text: str):
        write_checkpoint_dir(d, raw_img, yaml_text)

    def _get_save_lock(self):
        lock = getattr(self, "_save_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._save_lock = lock
        return lock

    def _extract_active_slam_raw(self):
        builder = getattr(self, "_remap_2cm", None)
        if builder is not None:
            exported = builder.export_raw_map()
            return (exported, None) if exported is not None else (None, "No 2 cm Chamfer-locked scans integrated yet")
        with self.map_lock:
            msg = self.latest_map
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return None, "No SLAM map received yet"
        return self._build_raw_map_from_msg(msg), None

    def _persist_remap_sensor_features(self, maps_dir: str = "/data/maps") -> dict:
        return persist_remap_sensor_features(
            self, maps_dir,
            load_fn=load_sensor_features,
            save_fn=save_sensor_features,
            mirror_fn=_mirror_to_ha,
        )

    @staticmethod
    def _remove_stale_posegraphs(targets: list):
        remove_stale_posegraphs(targets)

    def checkpoint_mapping(self, tag: str = "") -> dict:
        """Atomically save a non-destructive SLAM checkpoint without overwriting active map files."""
        with self._get_save_lock():
            exported, err = self._extract_active_slam_raw()
            if exported is None:
                return {"success": False, "message": err}
            raw_arr, w, h, res, ox, oy = exported
            yaml_text = (
                f"image: map_checkpoint.raw.pgm\nmode: trinary\nresolution: {res}\n"
                f"origin: [{ox:.3f}, {oy:.3f}, 0.0]\nnegate: 0\n"
                f"occupied_thresh: 0.65\nfree_thresh: 0.196\n"
            )
            raw_img = Image.fromarray(raw_arr, mode="L")
            ckpt_dir = "/data/maps/checkpoint"
            targets = [ckpt_dir]
            ha_ckpt = "/homeassistant/neato_nav2/checkpoint"
            if os.path.isdir("/homeassistant"):
                targets.append(ha_ckpt)
            pg_ok = False if getattr(self, "_remap_2cm", None) is not None else self._serialize_posegraph_to(ckpt_dir, "map_checkpoint", targets)
            self._write_checkpoint_dir(ckpt_dir, raw_img, yaml_text)
            if ha_ckpt in targets:
                try:
                    self._write_checkpoint_dir(ha_ckpt, raw_img, yaml_text)
                except Exception as exc:
                    self.get_logger().warning(f"HA checkpoint mirror skipped: {exc}")
            self.get_logger().info(f"[SLAM_CHECKPOINT] tag={tag or 'auto'} {w}x{h}@{res} origin=({ox},{oy}) posegraph={pg_ok}")
            return {"success": True, "tag": tag, "posegraph_saved": pg_ok, "meta": {"width": w, "height": h, "resolution": res, "origin": [ox, oy, 0.0]}}

    def _persist_dock_calibration(self, cal_path: str = "/data/dock_calibration.json", dock_pose=None) -> dict:
        return persist_dock_calibration(self.dock_calib_ranges, self._compute_dock_calibration, cal_path, dock_pose=dock_pose)

    def _safe_write_ha_mirror(self, ha_dir: str, raw_img, img, disp_img, yaml_text: str):
        try:
            if os.path.isdir(os.path.dirname(ha_dir)):
                self._write_map_dir(ha_dir, raw_img, img, disp_img, yaml_text)
        except Exception as exc:
            self.get_logger().warning(f"HA map mirror skipped ({ha_dir}): {exc}")

    def save_mapping(self) -> dict:
        with self._get_save_lock():
            return self._save_mapping_locked()

    def _export_from_builder(self, builder):
        if hasattr(builder, "export_snapshot"):
            snap = builder.export_snapshot()
            return (snap["exported"], snap["close_occ"], snap["aux_layers"], "") if snap else (None, None, None, "No 2 cm Chamfer-locked scans integrated yet")
        if hasattr(builder, "export_raw_map_and_close_occ"):
            exported, close_occ = builder.export_raw_map_and_close_occ()
            aux = builder.export_aux_layers() if hasattr(builder, "export_aux_layers") else None
            return exported, close_occ, aux, "No 2 cm Chamfer-locked scans integrated yet"
        return None

    def _export_mapping_source(self) -> tuple:
        builder = getattr(self, "_remap_2cm", None)
        if builder is not None and (res := self._export_from_builder(builder)) is not None:
            return res
        exported, err = self._extract_active_slam_raw()
        close_occ = builder.export_close_occ_mask() if (builder is not None and hasattr(builder, "export_close_occ_mask")) else None
        return exported, close_occ, None, err

    def _align_if_mapping(self, raw_arr, res, ox, oy, w, h, close_occ, aux_layers):
        if getattr(self, "mode", "") != "mapping":
            return raw_arr, res, ox, oy, w, h, close_occ, aux_layers, 0.0, False, None
        al = align_raw_map_cardinal(raw_arr, res, ox, oy, aux_layers=aux_layers)
        rot = bool(al["rotated"])
        c_occ = (al["aux_layers"] or {}).get("close_occ") if rot else close_occ
        dock = list(al["dock_pose"])
        return al["raw"], res, al["ox"], al["oy"], al["w"], al["h"], c_occ, al["aux_layers"], float(al["angle_deg"]), rot, dock

    def _with_bumper_aux(self, aux_layers, h: int, w: int, res: float, ox: float, oy: float, aligned_rot: bool):
        if aligned_rot or getattr(self, "mode", "") == "mapping":
            return aux_layers
        feats = load_sensor_features("/data/maps/sensor_features.json")
        if not any(f.get("kind") == "bumper_overhang" for f in feats):
            return aux_layers
        return {**(aux_layers or {}), "bumper_mask": rasterize_bumper_overhangs(feats, h, w, res, ox, oy, min_hits=2)}

    def _finalize_save_layers(self, raw_arr, cleaned_arr, display_arr, rec, res, ox, oy, aux_layers, targets, aligned_rot):
        use_2cm = getattr(self, "_remap_2cm", None) is not None
        if not use_2cm and aux_layers is None:
            clear_aux_layers("/data/maps")
        sf_stats = self._persist_remap_sensor_features("/data/maps") if use_2cm else {}
        rebuild_layers_from_clean(rec["lidar"], display_arr, "/data/maps", res, ox, oy, raw_arr=raw_arr, aux_layers=aux_layers, islands=rec["islands"], specular_mask=rec["specular_mask"], nav_arr=cleaned_arr, bake_features_to_nav=False)
        pg_saved = (self._remove_stale_posegraphs(targets), False)[1] if (use_2cm or aligned_rot) else self._serialize_slam_posegraph(targets)
        return use_2cm, sf_stats, pg_saved

    def _save_mapping_locked(self) -> dict:
        exported, close_occ, aux_layers, err = self._export_mapping_source()
        if exported is None:
            return {"success": False, "message": f"{err} — let the robot scan more before saving"}
        raw_arr, w, h, res, ox, oy = exported
        raw_arr, res, ox, oy, w, h, close_occ, aux_layers, cardinal_deg, aligned_rot, aligned_dock = self._align_if_mapping(raw_arr, res, ox, oy, w, h, close_occ, aux_layers)
        save_meta = {"width": w, "height": h, "resolution": res, "origin": [ox, oy, 0.0]}
        rec = reconstruct_multilayer_maps(raw_arr, resolution=res, close_occ=close_occ, aux_layers=self._with_bumper_aux(aux_layers, h, w, res, ox, oy, aligned_rot), meta=save_meta, dock_pose=aligned_dock)
        cleaned_arr, display_arr, clean_stats = rec["nav"], rec["display"], rec["stats"]
        yaml_text = f"image: map.pgm\nmode: trinary\nresolution: {res}\norigin: [{ox:.3f}, {oy:.3f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
        raw_img, img, disp_img = Image.fromarray(raw_arr, mode="L"), Image.fromarray(cleaned_arr, mode="L"), Image.fromarray(display_arr, mode="L")
        self._write_map_dir("/data/maps", raw_img, img, disp_img, yaml_text)
        targets = ["/data/maps"] + (["/homeassistant/neato_nav2"] if os.path.isdir("/homeassistant") else [])
        if "/homeassistant/neato_nav2" in targets:
            self._safe_write_ha_mirror("/homeassistant/neato_nav2", raw_img, img, disp_img, yaml_text)
        from map_furniture_recognition import persist_furniture_outlines
        persist_furniture_outlines(rec.get("furniture_outlines", []), targets)
        use_2cm, sf_stats, posegraph_saved = self._finalize_save_layers(raw_arr, cleaned_arr, display_arr, rec, res, ox, oy, aux_layers, targets, aligned_rot)
        use_chamfer = use_2cm and getattr(self, "mode", "") != "mapping"
        self._static_map_cache = self._lidar_map_cache = self._live_plan_map_cache = None
        self._live_plan_map_ver = self._nav2_live_map_ver = -1
        self._nav2_live_map_syncing = False
        dock_cal = self._persist_dock_calibration(dock_pose=aligned_dock)
        self.get_logger().info(f"Saved SLAM map {w}x{h}@{res} origin=({ox},{oy}) rot={cardinal_deg}deg clean={clean_stats} posegraph={posegraph_saved} sf={sf_stats} dock_cal={dock_cal}")
        out = {
            "success": True, "message": f"Saved map ({w}x{h} @ {res}m/px)",
            "meta": {"width": w, "height": h, "resolution": res, "origin": [ox, oy, 0.0]},
            "cardinal_align_deg": cardinal_deg,
            "map_clean": clean_stats, "posegraph_saved": posegraph_saved, "sensor_features": sf_stats, "dock_calibration": dock_cal,
        }
        if aligned_dock is not None:
            out["dock_pose"] = aligned_dock
        return out

    def stop_mapping(self) -> dict:
        self.rx_stop_ev.set()
        exp = getattr(self, "_frontier_explorer", None)
        if exp is not None:
            exp.stop(timeout_s=10.0)
        # Wait for any in-flight save_mapping() before disconnecting/exiting.
        with self._get_save_lock():
            with self.ctrl_lock:
                try:
                    if self.sock:
                        if self.passive_mapping:
                            if self.ext_pwr == 0 and self.vext_v < 5.0:
                                self._send_line("Clean Stop")
                                time.sleep(0.3)
                            self._handshake_cmd("#PASSIVE OFF", wait_s=1.5, expect="#ACK PASSIVE_OFF")
                        elif self.auto_mode:
                            self._send_line("#STOP")
                            self._handshake_cmd("SetLDSRotation Off", wait_s=1.5)
                            self._handshake_cmd("#AUTO OFF", wait_s=1.5, expect="#ACK AUTO_OFF")
                            self._handshake_cmd("TestMode Off", wait_s=1.5)
                    self.rx_stop_ev.set()
                    self._handle_disconnect()
                    self.ha_switch(False)
                    return {"success": True, "message": "Mapping stopped"}
                except Exception as exc:
                    self.rx_stop_ev.set()
                    self._handle_disconnect()
                    return {"success": True, "message": f"Mapping stopped ({exc})"}
