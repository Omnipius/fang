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
from driver.mapping_lifecycle_helpers import (
    apply_tcp_keepalive,
    build_save_response, capture_dock_calib_if_live,
    checkpoint_targets,
    checkpoint_yaml_text,
    connect_bridge_tcp,
    dispatch_mapping_mode, dry_run_mapping_status,
    has_bumper_overhang, map_yaml_text, maybe_clear_fresh_map_artifacts,
    mirror_checkpoint_ha,
    open_and_ping_mapping, passive_reconnect_blocked, passive_reconnect_gen_stale,
    poll_digital_wheel_drop,
    reconnect_session_busy,
    start_manual_mapping_impl,
    posegraph_ok,
    reset_mapping_caches,
    safe_destroy_client,
    save_mapping_targets,
    send_mapping_teardown,
    start_rx_thread,
    teardown_failed_mapping,
)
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
        cal = {"dock_wall_target_m": 0.0, "dock_wall_yaw_ref_rad": 0.0, "dock_rear_angle_deg": 180.0, "dock_wall_side": "none"}
        if not ranges or len(ranges) < 360:
            return cal
        lds_min_m = float(getattr(self, "lds_min_range_m", 0.16))
        cal["dock_rear_angle_deg"] = estimate_rear_dock_angle(ranges, lds_min_m=lds_min_m)
        side = estimate_side_dock_wall(ranges, lds_min_m=lds_min_m)
        if side is not None:
            cal["dock_wall_target_m"], cal["dock_wall_yaw_ref_rad"] = side[0], side[1]
            cal["dock_wall_side"] = side[2] if len(side) >= 3 else "right"
        return cal

    def _on_wake_switch_err(self, hot_reconnect: bool, exc: Exception):
        if not hot_reconnect:
            raise exc
        self.get_logger().warning(f"Hot reconnect HA switch call skipped: {exc}")

    def _wake_ha_switch_for_socket(self, hot_reconnect: bool):
        try:
            self.ha_switch(True)
        except Exception as exc:
            self._on_wake_switch_err(hot_reconnect, exc)

    def _open_bridge_socket(self, hot_reconnect: bool):
        self._wake_ha_switch_for_socket(hot_reconnect)
        time.sleep(0.2 if hot_reconnect else 0.8)
        s = connect_bridge_tcp(self.robot_host, self.robot_port)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._apply_tcp_keepalive(s)
        return s

    @staticmethod
    def _apply_tcp_keepalive(s):
        apply_tcp_keepalive(s)

    def _reset_mapping_session_state(self):
        self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        self._slam_odom_offset = [0.0, 0.0, 0.0]
        self._slam_odom_started = True
        self._last_telem_ts = 0.0
        with self.map_lock:
            self.latest_map = None
        self.dock_calib_ranges = None

    def _start_manual_mapping(self) -> dict:
        return start_manual_mapping_impl(self)

    def _finish_passive_handshake(self) -> bool:
        pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
        if "#PONG" not in pong or not self._reconnect_safe_to_engage():
            return False
        ack = self._handshake_cmd("#PASSIVE ON", wait_s=2.0, expect="#ACK PASSIVE_ON")
        return "PASSIVE_ON" in ack and self._reconnect_safe_to_engage()

    def _try_reconnect_passive_inner(self, gen: int = None) -> bool:
        if hasattr(self, "_accumulate_slam_odom_before_reset"):
            self._accumulate_slam_odom_before_reset(zero_odom=True)
        s = self._open_bridge_socket(hot_reconnect=True)
        if passive_reconnect_blocked(self, gen):
            s.close()
            return False
        start_rx_thread(self, s)
        if passive_reconnect_gen_stale(self, gen) or not self._finish_passive_handshake():
            raise RuntimeError("Passive reconnect aborted or handshake failed")
        self._last_telem_ts = 0.0
        self.passive_mapping = True
        return True

    def _reconnect_passive_mapping_once(self, gen: int = None) -> bool:
        with self.ctrl_lock:
            if passive_reconnect_blocked(self, gen):
                return False
            try:
                return self._try_reconnect_passive_inner(gen)
            except Exception as exc:
                self.get_logger().warning(f"[PASSIVE_RECONNECT] Attempt failed: {exc}")
                teardown_failed_mapping(self, disconnect=False, force_passive=True)
                return False

    def _manual_digital_ready(self) -> bool:
        return poll_digital_wheel_drop(self) and self._reconnect_safe_to_engage()

    def _finish_manual_handshake(self) -> bool:
        pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
        if "#PONG" not in pong or self.rx_stop_ev.is_set():
            return False
        self._handshake_cmd("TestMode On", wait_s=2.5)
        self._handshake_cmd("SetLDSRotation On", wait_s=2.0)
        if not self._manual_digital_ready():
            return False
        self._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.0)
        time.sleep(1.0)
        self._send_geom_config()
        ack = self._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
        self._engage_handshake_active = False
        return "AUTO_ON" in ack and self._reconnect_safe_to_engage()

    def _explorer_stopped(self) -> bool:
        exp = getattr(self, "_frontier_explorer", None)
        return exp is not None and exp._stop_ev.is_set()

    def _last_error_blocks_reconnect(self) -> bool:
        err = (getattr(self, "last_error", "") or "").lower()
        return any(tok in err for tok in ("watchdog", "wheel extended", "cliff"))

    def _reconnect_safe_to_engage(self) -> bool:
        from driver.dock_controller_helpers import dock_hazard_active
        if self.rx_stop_ev.is_set() or dock_hazard_active(self) or reconnect_session_busy(self):
            return False
        return (not self._explorer_stopped()) and (not self._last_error_blocks_reconnect())

    def _reset_tracker_for_reconnect(self):
        tr = getattr(self, "_realtime_tracker", None)
        if tr is not None and hasattr(tr, "mark_wide_search"):
            tr.mark_wide_search()

    def _finalize_manual_reconnect(self) -> bool:
        if hasattr(self, "_push_initial_tf_line"):
            self._push_initial_tf_line()
        self._reset_tracker_for_reconnect()
        if not self._reconnect_safe_to_engage():
            return False
        if hasattr(self, "goal_cancel_ev"):
            self.goal_cancel_ev.clear()
        self.last_error, self.valid_rays = "", 0
        self._last_scan_ts = self._last_telem_ts = 0.0
        self.auto_mode = self.engaged = True
        self.get_logger().info("[MANUAL_RECONNECT] Resumed manual mapping bridge cleanly")
        return True

    def _try_reconnect_manual_inner(self) -> bool:
        if hasattr(self, "_accumulate_slam_odom_before_reset"):
            self._accumulate_slam_odom_before_reset(zero_odom=True)
        s = self._open_bridge_socket(hot_reconnect=True)
        if not self._reconnect_safe_to_engage():
            s.close()
            return False
        start_rx_thread(self, s)
        if not self._finish_manual_handshake() or not self._finalize_manual_reconnect():
            raise RuntimeError("Manual reconnect aborted or handshake failed")
        return True

    def _reconnect_manual_mapping_once(self) -> bool:
        with self.ctrl_lock:
            if not self._reconnect_safe_to_engage():
                return False
            self._engage_handshake_active = True
            try:
                return self._try_reconnect_manual_inner()
            except Exception as exc:
                self.get_logger().warning(f"[MANUAL_RECONNECT] Attempt failed: {exc}")
                teardown_failed_mapping(self, disconnect=False)
                return False
            finally:
                self._engage_handshake_active = False

    def _capture_dock_calib_on_start(self):
        if not self.scan_ev.wait(timeout=3.5):
            return
        if (self.ext_pwr == 1 or self.vext_v >= 10.0) and self.valid_rays >= 50:
            self.dock_calib_ranges = list(self.last_ranges)

    def _start_stock_mapping(self) -> dict:
        ack = self._handshake_cmd("#PASSIVE ON", wait_s=2.0, expect="#ACK PASSIVE_ON")
        if "PASSIVE_ON" not in ack: raise RuntimeError(f"Failed to enter #PASSIVE ON: {ack!r}")
        self.scan_ev.clear(); self._capture_dock_calib_on_start()
        from driver.dock_controller_helpers import dock_hazard_active
        if dock_hazard_active(self): teardown_failed_mapping(self, disconnect=False, force_passive=True); raise RuntimeError("Mapping blocked by safety hazard")
        if not self._send_line("Clean House"): teardown_failed_mapping(self, disconnect=False, force_passive=True); raise RuntimeError("Failed to send Clean House")
        self.passive_mapping = True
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
        from driver.mapping_lifecycle_helpers import auto_cal_start_conflict
        if (err := auto_cal_start_conflict(self)): return {"success": False, "message": err}
        cal = getattr(self, "_auto_calibrator", None) or AutoCalibrator(); self._auto_calibrator = cal
        return {"success": bool(cal.start(self)), "status": cal.get_status()}

    def stop_auto_calibration(self) -> dict:
        cal = getattr(self, "_auto_calibrator", None)
        if cal is not None:
            cal.stop()
        return {"success": True}

    def _dry_run_mapping_status(self) -> dict:
        return dry_run_mapping_status(self)

    def start_mapping(self, mode: str = "stock_clean", dry_run: bool = False, auto_save: bool = True, auto_calibrate: bool = False) -> dict:
        if dry_run:
            return self._dry_run_mapping_status()
        with self.ctrl_lock:
            try:
                hot_reconnect = self._last_disconnect_ts > 0.0 and (time.monotonic() - self._last_disconnect_ts) < 60.0
                open_and_ping_mapping(self, hot_reconnect)
                self._reset_mapping_session_state()
                return dispatch_mapping_mode(self, mode, auto_save, auto_calibrate)
            except Exception as exc:
                self.last_error = str(exc)
                teardown_failed_mapping(self)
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
            safe_destroy_client(self, cli)

    def _call_serialize_srv(self, cli, src_dir: str, base_name: str, req_cls) -> bool:
        os.makedirs(src_dir, exist_ok=True)
        req = req_cls()
        req.filename = os.path.join(src_dir, base_name)
        fut, ev = cli.call_async(req), threading.Event()
        fut.add_done_callback(lambda _: ev.set())
        return posegraph_ok(fut.result() if ev.wait(timeout=10.0) else None)

    def _serialize_posegraph_to(self, src_dir: str, base_name: str, targets: list) -> bool:
        cli = None
        try:
            from slam_toolbox.srv import SerializePoseGraph
            cli = self.create_client(SerializePoseGraph, "/slam_toolbox/serialize_map")
            if not cli.wait_for_service(timeout_sec=1.5):
                return False
            if not self._call_serialize_srv(cli, src_dir, base_name, SerializePoseGraph.Request):
                return False
            self._copy_posegraph_mirrors(src_dir, base_name, targets)
            return True
        except Exception as exc:
            self.get_logger().warning(f"SLAM posegraph serialization skipped: {exc}")
            return False
        finally:
            self._destroy_client_quiet(cli)

    def _serialize_slam_posegraph(self, targets: list):
        from web.paths import active_paths
        return self._serialize_posegraph_to(active_paths()["maps_dir"], "map", targets)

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

    def _extract_latest_msg_raw(self):
        with self.map_lock:
            msg = self.latest_map
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return None, "No SLAM map received yet"
        return self._build_raw_map_from_msg(msg), None

    def _extract_active_slam_raw(self):
        builder = getattr(self, "_remap_2cm", None)
        if builder is None:
            return self._extract_latest_msg_raw()
        exported = builder.export_raw_map()
        return (exported, None) if exported is not None else (None, "No 2 cm Chamfer-locked scans integrated yet")

    def _persist_remap_sensor_features(self, maps_dir: str = None) -> dict:
        from web.paths import active_paths
        return persist_remap_sensor_features(self, maps_dir or active_paths()["maps_dir"], load_fn=load_sensor_features, save_fn=save_sensor_features, mirror_fn=_mirror_to_ha)

    @staticmethod
    def _remove_stale_posegraphs(targets: list):
        remove_stale_posegraphs(targets)

    def _checkpoint_posegraph(self, ckpt_dir: str, targets: list) -> bool:
        if getattr(self, "_remap_2cm", None) is not None:
            return False
        return self._serialize_posegraph_to(ckpt_dir, "map_checkpoint", targets)

    def _maybe_mirror_checkpoint(self, ha_ckpt: str, targets: list, raw_img, yaml_text: str):
        if ha_ckpt and ha_ckpt in targets:
            mirror_checkpoint_ha(self, ha_ckpt, raw_img, yaml_text)

    def checkpoint_mapping(self, tag: str = "") -> dict:
        """Atomically save a non-destructive SLAM checkpoint without overwriting active map files."""
        with self._get_save_lock():
            exported, err = self._extract_active_slam_raw()
            if exported is None:
                return {"success": False, "message": err}
            raw_arr, w, h, res, ox, oy = exported
            yaml_text, raw_img = checkpoint_yaml_text(res, ox, oy), Image.fromarray(raw_arr, mode="L")
            ckpt_dir, ha_ckpt, targets = checkpoint_targets()
            pg_ok = self._checkpoint_posegraph(ckpt_dir, targets)
            self._write_checkpoint_dir(ckpt_dir, raw_img, yaml_text)
            self._maybe_mirror_checkpoint(ha_ckpt, targets, raw_img, yaml_text)
            self.get_logger().info(f"[SLAM_CHECKPOINT] tag={tag or 'auto'} {w}x{h}@{res} origin=({ox},{oy}) posegraph={pg_ok}")
            return {"success": True, "tag": tag, "posegraph_saved": pg_ok, "meta": {"width": w, "height": h, "resolution": res, "origin": [ox, oy, 0.0]}}

    def _persist_dock_calibration(self, cal_path: str = None, dock_pose=None) -> dict:
        from web.paths import active_paths
        try: return persist_dock_calibration(self.dock_calib_ranges, self._compute_dock_calibration, cal_path or active_paths()["dock_cal_json"], dock_pose=dock_pose, fresh_map=(getattr(self, "mode", "") == "mapping"))
        except RuntimeError as exc: self.get_logger().warning(f"Dock calibration save skipped: {exc}"); return {"warning": str(exc)}

    def _safe_write_ha_mirror(self, ha_dir: str, raw_img, img, disp_img, yaml_text: str):
        from web.paths import active_paths, ha_mirror_root_available, write_mirror_hash
        try:
            if ha_mirror_root_available()[0]:
                self._write_map_dir(ha_dir, raw_img, img, disp_img, yaml_text)
                write_mirror_hash(active_paths()["maps_dir"], ha_dir)
        except Exception as exc:
            self.get_logger().warning(f"HA map mirror skipped ({ha_dir}): {exc}")

    def save_mapping(self) -> dict:
        with self._get_save_lock():
            return self._save_mapping_locked()

    @staticmethod
    def _export_snapshot_tuple(snap):
        if snap:
            return snap["exported"], snap["close_occ"], snap["aux_layers"], ""
        return None, None, None, "No 2 cm Chamfer-locked scans integrated yet"

    def _export_legacy_builder(self, builder):
        exported, close_occ = builder.export_raw_map_and_close_occ()
        aux = builder.export_aux_layers() if hasattr(builder, "export_aux_layers") else None
        return exported, close_occ, aux, "No 2 cm Chamfer-locked scans integrated yet"

    def _export_from_builder(self, builder):
        if hasattr(builder, "export_snapshot"):
            return self._export_snapshot_tuple(builder.export_snapshot())
        return self._export_legacy_builder(builder) if hasattr(builder, "export_raw_map_and_close_occ") else None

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
        from web.paths import active_paths
        feats = load_sensor_features(active_paths()["sensor_features_json"])
        if not has_bumper_overhang(feats):
            return aux_layers
        return {**(aux_layers or {}), "bumper_mask": rasterize_bumper_overhangs(feats, h, w, res, ox, oy, min_hits=2)}

    def _persist_or_clear_posegraph(self, targets: list, skip_pg: bool) -> bool:
        if skip_pg:
            self._remove_stale_posegraphs(targets)
            return False
        return self._serialize_slam_posegraph(targets)

    def _finalize_save_layers(self, raw_arr, cleaned_arr, display_arr, rec, res, ox, oy, aux_layers, targets, aligned_rot):
        from web.paths import active_paths
        md = active_paths()["maps_dir"]
        use_2cm = getattr(self, "_remap_2cm", None) is not None
        if aux_layers is None:
            clear_aux_layers(md)
        maybe_clear_fresh_map_artifacts(md, targets, getattr(self, "mode", "") == "mapping")
        sf_stats = self._persist_remap_sensor_features(md) if use_2cm else {}
        rebuild_layers_from_clean(rec["lidar"], display_arr, md, res, ox, oy, raw_arr=raw_arr, aux_layers=aux_layers, islands=rec["islands"], specular_mask=rec["specular_mask"], nav_arr=cleaned_arr, bake_features_to_nav=False)
        pg_saved = self._persist_or_clear_posegraph(targets, use_2cm or aligned_rot)
        return use_2cm, sf_stats, pg_saved

    def _write_save_targets(self, raw_arr, cleaned_arr, display_arr, yaml_text: str) -> list:
        from web.paths import active_paths, ha_floor_mirror_dir
        raw_img, img, disp_img = Image.fromarray(raw_arr, mode="L"), Image.fromarray(cleaned_arr, mode="L"), Image.fromarray(display_arr, mode="L")
        self._write_map_dir(active_paths()["maps_dir"], raw_img, img, disp_img, yaml_text)
        targets, hd = save_mapping_targets(), ha_floor_mirror_dir()
        if hd and hd in targets:
            self._safe_write_ha_mirror(hd, raw_img, img, disp_img, yaml_text)
        return targets

    def _save_mapping_locked(self) -> dict:
        exported, close_occ, aux_layers, err = self._export_mapping_source()
        if exported is None:
            return {"success": False, "message": f"{err} — let the robot scan more before saving"}
        raw_arr, w, h, res, ox, oy = exported
        raw_arr, res, ox, oy, w, h, close_occ, aux_layers, cardinal_deg, aligned_rot, aligned_dock = self._align_if_mapping(raw_arr, res, ox, oy, w, h, close_occ, aux_layers)
        rec = reconstruct_multilayer_maps(raw_arr, resolution=res, close_occ=close_occ, aux_layers=self._with_bumper_aux(aux_layers, h, w, res, ox, oy, aligned_rot), meta={"width": w, "height": h, "resolution": res, "origin": [ox, oy, 0.0]}, dock_pose=aligned_dock)
        targets = self._write_save_targets(raw_arr, rec["nav"], rec["display"], map_yaml_text(res, ox, oy))
        from map_furniture_recognition import persist_furniture_outlines
        persist_furniture_outlines(rec.get("furniture_outlines", []), targets)
        _use_2cm, sf_stats, pg_saved = self._finalize_save_layers(raw_arr, rec["nav"], rec["display"], rec, res, ox, oy, aux_layers, targets, aligned_rot)
        reset_mapping_caches(self)
        dock_cal = self._persist_dock_calibration(dock_pose=aligned_dock)
        self.get_logger().info(f"Saved SLAM map {w}x{h}@{res} origin=({ox},{oy}) rot={cardinal_deg}deg clean={rec['stats']} posegraph={pg_saved} sf={sf_stats} dock_cal={dock_cal}")
        return build_save_response(w, h, res, ox, oy, cardinal_deg, rec["stats"], pg_saved, sf_stats, dock_cal, aligned_dock)

    def stop_mapping(self) -> dict:
        from driver.mapping_lifecycle_helpers import stop_active_background_tasks
        self.rx_stop_ev.set(); stop_active_background_tasks(self)
        with self._get_save_lock():
            with self.ctrl_lock:
                try:
                    send_mapping_teardown(self)
                    self.rx_stop_ev.set()
                    self._handle_disconnect()
                    self.ha_switch(False)
                    return {"success": True, "message": "Mapping stopped"}
                except Exception as exc:
                    self.rx_stop_ev.set()
                    self._handle_disconnect()
                    return {"success": True, "message": f"Mapping stopped ({exc})"}
