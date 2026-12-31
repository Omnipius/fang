# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Consolidated firmware bridge header, bundle, and overlay contract assertions."""

import unittest

from web_test_stubs import read_fw_bundle, read_fw_header, read_repo_text

HEADER_CONTRACTS = {
    '00_header_and_types.h': (
        'namespace vacra_bridge {',
        'cliff_thresh_mm',
        '#define NAV2_LDS_TAP_RX_PIN (-1)',
        '#define NAV2_WIFI_ROAM_ENABLED 0',
        'ESPHOME_VERSION_CODE >= VERSION_CODE(2026, 3, 0)',
        '#include <cmath>',
        'chassis_eff_rear_r() + laser_x_offset',
        'fmaxf(d_front_x, fmaxf(d_half_w, d_rear_r))',
        'return false;',
        'lds_left_lat_m',
        'turret_to_front_m() { return fmaxf(0.05f, chassis_eff_front_x() - laser_x_offset); }',
        'turret_to_rear_m() { return fmaxf(0.05f, chassis_eff_rear_r() + laser_x_offset); }',
        'lds_left_lat_m = 9.9f;',
        'lds_right_lat_m = 9.9f;',
        'last_lds_attempt_ms = 0;',
        'bumper_rear_tight_latched = false;',
        'LDS_CLI_FRESH_MS = 3000;',
        'lds_fresh_window_ms()',
        'inline bool raw_wheel_drop = false;',
        'inline uint32_t lds_tap_last_good_scan_ms = 0;',
        'CLEAN_MOTOR_MAX_REARMS = 6;',
        'inline bool ms_before(uint32_t now_ms, uint32_t deadline_ms)',
        'inline bool ms_reached(uint32_t now_ms, uint32_t deadline_ms)',
        'desired_vac_pct = 0;',
        'SIDE_BRUSH_STALL_MA = 250;',
        'inline bool side_brush_rpm_key_seen = false;',
        'side_brush_rpm_key_seen = false;',
        'last_analog_ms = 0;',
        'inline bool side_brush_host_disabled = false;',
        'side_brush_host_disabled = false;',
        'inline bool chassis_is_rect = false;',
        'pending_side_brush_disable',
        'inline bool pending_side_brush_disable = false;',
        'inline uint8_t raw_clean_motor_mask = 0;',
        'pending_side_brush_disable = false;',
        '#if NAV2_LDS_TAP_RX_PIN >= 0',
        '#if NAV2_WIFI_ROAM_ENABLED',
        'NAV2_SIDE_BRUSH_ENABLED',
        'VERSION_CODE(2026, 3, 0)',
        'edge_max_lin_vel_cfg',
        'max_ang_vel_cfg',
        'LDS_TAP_PORT_NONE',
        'NAV2_STOP_DIST_MM_AUTO',
        'pillar_blind_lo[4] = {248, 294, -1, -1};',
        'pillar_blind_hi[4] = {258, 302, -1, -1};',
        'side_brush_rpm_seen = false;',
        'side_brush_ma_seen = false;',
        'for (int i = 0; i < 4; ++i)',
        '(lo <= hi) ? (deg >= lo && deg <= hi) : (deg >= lo || deg <= hi)',
        'inline bool is_pillar_blind_deg(int deg)',
    ),
    '10_lds_tap_and_transport.h': (
        'if (lds_tap_rx_pin < 0)',
        'SideBrushDisable',
        '!std::isfinite(v)',
        'lds_ring_max_m()',
        'if (!std::isfinite(v))',
        'max_wall_mm',
        'if (max_wall_mm <= min_wall_mm)',
        'out_conf = 0.0f;',
        '(int32_t)(now_ms - prev_odom_ms) > 0',
        'inline void clear_aux_wheel_cmds()',
        'LWheelDist',
        'SetMotor SideBrushDisable',
        'clear_aux_side_brush_cmds()',
        'if (auto_mode || passive_mode)',
        '} else if (stop_dist_mm <= 0) {',
        'has_active_clean_motor_cmd',
        'is_nonzero_wheel_cmd(cmd)',
        'bool is_nonzero_wheel_cmd(',
        'bool has_active_clean_motor_cmd(',
        'inline bool peek_nonzero_int(',
        'inline bool update_raw_clean_motor_mask(',
        'inline bool side_brush_needs_disable()',
        '#if NAV2_LDS_TAP_RX_PIN < 0',
        'is_pillar_blind_deg(deg)',
    ),
    '20_uart_and_sensors.h': (
        'inline bool is_docked_power()',
        'bool live_rear_tight = lds_fresh && !lds_rear_retract_clear(0.10f);',
        'bool can_retract = ((v_cmd > 0.01f || ctrl_mode == MODE_ROTATE || fabsf(w_cmd) > 0.05f || was_confirm) && lds_fresh && lds_rear_retract_clear(0.10f));',
        'lds_ray_body_xy(deg, rm, bx, by);',
        'DropSensorLeft',
        '#E CLIFF',
        'cap_accel = false;',
        'cap_analog = false;',
        'emit_frame("#E CAP_DISABLED accel\\x1A");',
        'turret_to_rear_m() + 0.09f',
        '-(turret_to_rear_m() + 0.09f)',
        'fb_x_min',
        'lds_left_lat_m = ml_lat;',
        'lds_front_m = lds_left_m = lds_right_m = lds_rear_m = 9.9f;',
        'last_lds_ms = 0;\n        last_lds_attempt_ms = 0;\n        fast_cycles_since_lds = 0;\n        clear_lds_scan_cache();',
        'const float x_lo = -(turret_to_rear_m() + 0.09f);',
        'const float x_hi = turret_to_front_m() + 0.08f;',
        'lds_edge_fit_ry_front_proj = (ry_zero + slope * turret_to_front_m()) * cos_fit;',
        'vel_target_v > 0.01f || fabsf(vel_target_w) > 0.05f',
        'lds_age_lim = lds_fresh_window_ms();',
        'if (lds_fresh) bumper_rear_tight_latched = live_rear_tight;',
        'brake_and_retract(uart, stop_dist_mm, stop_dist_mm, (stop_dist_mm > 0) ? 20 : 0);',
        'last_lds_attempt_ms = now_ms;\n      fast_cycles_since_lds = 0;',
        'if (lds_tap_active && (now_ms - lds_tap_last_good_scan_ms < 1500))',
        'raw_wheel_drop = raw_drop;',
        '!wheel_drops && !raw_wheel_drop',
        '#E MOTOR_INTERLOCK vac\\x1A',
        '#E MOTOR_INTERLOCK brush\\x1A',
        '#E MOTOR_INTERLOCK side_brush\\x1A',
        'lds_tap_rpm >= 60.0f && lds_tap_scan_valid_cnt > 0',
        'lds_tap_last_good_scan_ms = now_ms;',
        'bool rear_tight = !lds_fresh || live_rear_tight || bumper_rear_tight_latched;',
        'queue_clean_motor_off(RAW_CLEAN_SIDE, "SideBrush", "SetMotor SideBrushDisable");',
        'ext_pwr == 1 || vext_v >= 10.0f || dock_seat_stage == 2',
        'int valid_cnt = 0;',
        'if ((lds_rot_rpm >= 0.0f && lds_rot_rpm < 1.0f) || valid_cnt == 0)',
        'lds_tap_active = false;\n      last_lds_ms = 0;',
        'clear_aux();\n          rear_clear_until_ms = 0;\n          rear_clear_recovery_cmd.clear();\n          analog_refresh_pending = false;\n          analog_refresh_until_ms = 0;\n          disable_clean_motors_queue();',
        'inline bool handle_cliff_sensor(',
        'disable_clean_motors_queue();',
        'inline void maybe_stop_clean_motors_on_pwr()',
        'if (single_drop && wheel_drop_ctx_backing && !dock_seated_drop)',
        'if (side_brush_rpm > 0) {\n          side_brush_rpm_seen = true;',
        'if (ms_before(lfront_onset_ms, rfront_onset_ms))',
        'payload.find("DropSensorLeft")',
        'payload.find("WallSensor")',
        'side_brush_rpm_key_seen = true;',
        'if ((left_drop && right_drop) || (!both_drops_seen && raw_drop)) {',
        'bool dock_seated_drop = wheel_drop_ctx_dock_back && (ext_pwr == 1 || vext_v >= 10.0f || dock_seat_stage == 2);',
        '(rear_clear_until_ms != 0 && ms_before(now_ms, rear_clear_until_ms))',
        'if (!side_brush_host_disabled) cap_side_brush = true;',
        'if (side_brush_ma > 0 && !side_brush_host_disabled) cap_side_brush = true;',
        '(int32_t)(now_ms - accel_prev_ms) > 0',
        'drop_clear_is_fwd || (bmask & 48) != 0',
        'ExternalVoltageInmV,',
        'LeftDropInMM,',
        'RightDropInMM,',
        'SideBrush_mA,',
        'wall_sensor_side != 0',
        '-side_s * (py_w + laser_y_offset)',
        'scan_oth - side_s * fit_th',
        'if (wall_sensor_side != 0 && bmask == (wall_sensor_side > 0 ? 1 : 8))',
        'if (side_brush_rpm > 0) {\n          side_brush_rpm_seen = true;\n          if (!side_brush_host_disabled) cap_side_brush = true;\n        }',
        'ry_w = -side_s * (py_w + laser_y_offset);',
        'ry_pt = -side_s * (py + laser_y_offset);',
        'lds_edge_fit_ry_zero + lds_edge_fit_slope * px',
        'float fb_wall_max = chassis_is_round ? (eff_hw - 0.005f) : (eff_hw - 0.022f);',
        'if (wall_sensor_side != 0) cap_wall_sensor = true;',
        'if (is_pillar_blind_deg(deg)) { lds_dist_mm[deg] = 0; continue; }',
    ),
    '30_path_and_clearance.h': (
        'if (fx < 0.080f) fx = 0.080f;',
        'if (!full_ring && px < -0.05f) continue;',
        'fabsf(py) >= (rev_hw - 0.004f)',
        'if (chassis_is_rect) {',
        'fminf(hx, half_w_eff) * 0.90f',
        'fmaxf(hypotf(d_front_x, d_half_w), hypotf(d_rear_r, d_half_w))',
        'if (chassis_is_round)',
    ),
    '35_motion_control.h': (
        'chassis_eff_half_w() + 0.072f',
        't_front + 0.295f',
        'lds_left_lat_m < nudge_near',
        'if (v_t > stale_cap) v_t = stale_cap;',
        'spd = fminf(spd, 0.05f);',
        'stale_cap = (lds_front_m < (turret_to_front_m() + 0.235f)) ? 0.06f : 0.08f;',
        '(raw_wheel_drop || wheel_drop_start_ms != 0) && rear_clear_until_ms == 0',
        'uint32_t lds_max_age_ms = lds_fresh_window_ms();',
        'ms_reached(now_ms, dock_seat_until_ms + 3000)',
        '(int32_t)(now_ms - last_ctrl_ms) > 0',
        'fminf(0.06f, edge_max_lin_vel_cfg)',
        'fminf(min_v_goal, prof_max_v)',
        'fminf(0.06f, prof_max_v)',
        'd_half_w - 0.013f',
        'motion_profile == PROFILE_EDGE && wall_sensor_side != 0',
        'w_t = side_s * w_t_away;',
        'bool peel_away = (wall_sensor_side != 0) && ((wall_sensor_side > 0) ? (w_t < w_cmd) : (w_t > w_cmd));',
        'fmaxf(clean_prof ? 0.50f : 0.44f, front_stop + (clean_prof ? 0.25f : 0.20f))',
    ),
    '40_tcp_protocol.h': (
        '"#CAPS"',
        '"#GEOM2 "',
        '"#SIDE_BRUSH "',
        '"#CLEAR_ERR"',
        'clampf(lx, -0.50f, 0.50f)',
        'clampf(v, 0.08f, 0.60f)',
        'clampf(v, -0.50f, 0.50f)',
        'clampf(v, -0.30f, 0.30f)',
        'clampf(v, -0.20f, 0.20f)',
        'clampf(v, 0.0f, 0.50f)',
        'clampf(v, 50.0f, 1000.0f)',
        'clampf(v, 1000.0f, 30000.0f)',
        'clampf(v, 0.20f, 3.00f)',
        'cliff_mm',
        'cap_wall_sensor = (wall_sensor_side != 0) && cap_analog;',
        'std::isfinite(wb)',
        'if (lds_max_mm <= lds_min_mm)',
        'if (starts_with(line, "#SIDE_BRUSH ")) {\n    int pct = atoi(line.c_str() + 12);\n    last_motion_ms = esphome::millis();\n    if (pct <= 0) {\n      clean_motor_rearm_ms = last_motion_ms;',
        'side_brush_host_disabled = !sb_en;',
        'chassis_is_rect = (sh == 2);',
        'if (pending_side_brush_disable || (pending_clean_off_mask & RAW_CLEAN_SIDE))',
        'if (!wheels_moving && !pending_stop_wheels && raw_clean_motor_mask == 0 && no_desired_clean)',
        'NAV2_LDS_TAP_RX_PIN >= 0 && lds_tap_rx_pin >= 0',
        'clampf(v, -40.0f, 120.0f)',
        'emit_frame("#E CAP_DISABLED side_brush',
        'CAP_DISABLED side_brush',
        '"shape"',
        '"wall_side"',
        'clampf(wall0, -40.0f, 120.0f)',
        'd_half_w = clampf(v, 0.08f, 0.60f);',
        'corner_r = clampf(v, 0.0f, 0.50f);',
        'clampf(v, 0.15f, 0.45f)',
        'clampf(wb, 0.15f, 0.45f)',
        "p[1] >= '0' && p[1] <= '3'",
        'memcmp(p, "side_brush", 10) == 0',
    ),
    '50_scheduler_and_wifi.h': (
        'set_wifi_active_ps(client_fd >= 0);',
        'namespace nav2_bridge = vacra_bridge;',
        '#if !NAV2_WIFI_ROAM_ENABLED',
        't_front + 0.235f',
        't_front + 0.155f',
        'if (wait_state == WAIT_LDS) {\n        last_lds_attempt_ms = now_ms;',
        'last_lds_attempt_ms == 0 && fast_cycles_since_lds >= 1',
        '? 1800 : ((motion_profile == PROFILE_CLEAN || contact_zone) ? 1700 : 2000)',
        'lds_front_m < (t_front + 0.235f) && v_cmd <= 0.02f',
        '#E VAC_STALLED\\x1A',
        '#E BRUSH_STALLED\\x1A',
        '#E SIDE_BRUSH_STALLED\\x1A',
        'side_brush_ma >= SIDE_BRUSH_STALL_MA',
        'bool ma_normal = side_brush_ma_seen && side_brush_ma > 10 && side_brush_ma < SIDE_BRUSH_STALL_MA;',
        'bool rpm_stalled = (side_brush_rpm_seen && side_brush_rpm < 100) ||',
        'bool ma_overcurrent = side_brush_ma_seen && side_brush_ma >= SIDE_BRUSH_STALL_MA;',
        'is_moving ? 150u : ANALOG_IDLE_INTERVAL_MS',
        'ctrl_mode != MODE_DOCK_BACK || !analog_seen',
        'if (cap_side_brush && desired_side_brush_pct > 0 && side_brush_stalled)',
        'bool edge_wall_close = (wall_sensor_side != 0)',
    ),
    'overlay_yaml': (
        '#ifdef NAV2_STOP_DIST_MM_AUTO',
        'dummy_receiver: true',
        'bytes: 0',
        'timeout: 400ms',
    ),
}

COUNT_CONTRACTS = (
    ('10_lds_tap_and_transport.h', 'rear_clear_until_ms = 0;', 6, True),
    ('40_tcp_protocol.h', 'rear_clear_until_ms = 0;', 7, False),
    ('40_tcp_protocol.h', 'clear_aux_wheel_cmds();', 8, False),
    ('20_uart_and_sensors.h', 'dock_seat_stage = 0;', 4, False),
    ('20_uart_and_sensors.h', 'dock_rock_start_ms = 0;', 4, False),
    ('20_uart_and_sensors.h', 'dock_seat_stage == 2', 3, False),
    ('20_uart_and_sensors.h', 'bool dock_seated = (ctrl_mode == MODE_DOCK_BACK)', 2, False),
    ('20_uart_and_sensors.h', 'brake_and_retract(uart, stop_dist_mm, stop_dist_mm,', 2, False),
    ('20_uart_and_sensors.h', 'ctrl_mode == MODE_DOCK_BACK', 3, False),
    ('20_uart_and_sensors.h', 'ctrl_mode == MODE_VEL', 2, False),
    ('20_uart_and_sensors.h', 'lds_left_lat_m = lds_right_lat_m = 9.9f;', 2, False),
    ('20_uart_and_sensors.h', 'emit_frame("#E DOCK_MISS\\x1A");', 2, False),
)

FORBIDDEN_BUNDLE_SNIPPETS = (
    'uart_is_driver_installed(UART_NUM_0)',
    'b > 15 && b < 57',
    'if (wait_state == WAIT_LDS) {\n        last_lds_ms = now_ms;',
    '(lds_tap_active ? 1200u : 2500u)',
    'lds_tap_last_scan_ms < 1500',
    'ctrl_mode != MODE_DOCK_BACK && v_cmd > 0.01f',
    'dock_seat_stage >= 2',
    'now_ms < rear_clear_until_ms',
    'now_ms >= dock_seat_until_ms',
    'now_ms < side_graze_until_ms',
    'replace_or_queue_aux_side_brush',
    '#define UART_NUM_MAX',
)


def _load_contract_source(name: str, bundle: str) -> str:
    if name == 'bundle':
        return bundle
    if name == 'overlay_yaml':
        return read_repo_text('firmware', 'esphome', 'vacra-neato.yaml')
    return read_fw_header(name)


class FirmwareBridgeContractTests(unittest.TestCase):
    def test_header_and_overlay_contracts_present(self):
        bundle = read_fw_bundle()
        for name, snippets in HEADER_CONTRACTS.items():
            src = _load_contract_source(name, bundle)
            for snippet in snippets:
                self.assertIn(snippet, src, f'{name} missing {snippet!r}')

    def test_forbidden_bundle_snippets_absent(self):
        bundle = read_fw_bundle()
        for snippet in FORBIDDEN_BUNDLE_SNIPPETS:
            self.assertNotIn(snippet, bundle, f'forbidden {snippet!r} found')

    def test_scoped_forbidden_snippets_absent(self):
        t20 = read_fw_header('20_uart_and_sensors.h')
        tm_block = t20.split('testmode_lost', 1)[0].split('handle_testmode', -1)[-1]
        self.assertNotIn('Unknown Cmd', tm_block)
        fwd_block = t20.split('wheel_drop_ctx_fwd', 1)[1].split('emit_frame', 1)[0]
        self.assertNotIn('write_wheel_stop(uart);', fwd_block)
        self.assertNotIn('0.155f', read_fw_header('35_motion_control.h'))
        proto = read_fw_header('40_tcp_protocol.h')
        vac_block = proto.split('"#VAC "', 1)[1].split('return;', 1)[0]
        self.assertNotIn('cap_side_brush', vac_block)

    def test_header_occurrence_counts(self):
        for name, snippet, expected, exact in COUNT_CONTRACTS:
            count = read_fw_header(name).count(snippet)
            if exact:
                self.assertEqual(count, expected, f'{name}: {snippet!r} count={count}')
            else:
                self.assertGreaterEqual(count, expected, f'{name}: {snippet!r} count={count}')

    def test_rooted_bridge_safety_caps_header_validation_and_rx_limit(self):
        import os, sys, tempfile
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if root not in sys.path:
            sys.path.insert(0, root)
        from firmware.rooted_vacuum_bridge import BridgeProtocolSession, LoopbackSimAdapter, SysfsLinuxAdapter
        from firmware.rooted_vacuum_bridge.vacra_linux_bridge import VacRaBridgeServer, _MAX_RX_BUF_BYTES
        from firmware.rooted_vacuum_bridge.motion_stepper import _path_lin_speed, parse_path_points
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=90.0)
        sess = BridgeProtocolSession(ad)
        self.assertEqual(parse_path_points('bad 0.0 0.5,0.0'), [])
        self.assertEqual(parse_path_points('0 nan 0.5,0.0'), [])
        sess.handle_line('#VEL 0.15 0.0')
        self.assertEqual(sess.handle_line('#PATH'), ['#E BAD_PATH'])
        self.assertEqual((ad.vx, ad.vth), (0.0, 0.0))
        sess.handle_line('#VEL 0.15 0.0')
        self.assertEqual(sess.handle_line('#PATH 0 nan 0.5,0.0'), ['#E BAD_PATH'])
        self.assertEqual((ad.vx, ad.vth), (0.0, 0.0))
        sess.handle_line('#GEOM2 max_v=0.25 clean_v=0.14 edge_v=0.09')
        sess.handle_line('#PROFILE CLEAN')
        self.assertAlmostEqual(_path_lin_speed(sess, 0.0), 0.14, places=3)
        br_vals = []
        ad.set_brush = lambda v: br_vals.append(v)
        sess.handle_line('#BRUSH 9999')
        self.assertEqual(br_vals[-1], 3000)
        sess.handle_line('#DOCK_BACK 500 120 0')
        self.assertEqual(sess.mode, 5)
        self.assertIn('hold_yaw', sess._motion)
        self.assertAlmostEqual(sess._motion['speed'], 0.035, places=3)
        sess.handle_line('#DOCK_STEER 0.3 120 300')
        self.assertAlmostEqual(sess._motion['speed'], 0.035, places=3)
        ad.oth = sess._motion['hold_yaw']
        sess.tick_motion(0.0)
        self.assertAlmostEqual(ad.vth, 0.0, places=3)
        with tempfile.TemporaryDirectory() as td:
            bad_gpio = os.path.join(td, 'bumper_missing')
            s_ad = SysfsLinuxAdapter(sysfs_root=td, gpio_paths={'lfront': bad_gpio})
            self.assertTrue(bool(s_ad.read_sensors()['bmask'] & 2))
        srv = VacRaBridgeServer(ad)
        srv._last_rx_ts = 12.5
        self.assertEqual(srv._process_rx_chunk(b'junk_no_delim', ''), ('junk_no_delim', True))
        self.assertEqual(srv._last_rx_ts, 12.5)
        self.assertEqual(srv._process_rx_chunk(b'#UNKNOWN\n', ''), ('', True))
        self.assertEqual(srv._last_rx_ts, 12.5)
        self.assertEqual(srv._process_rx_chunk(b'#PING\n', ''), ('', True))
        self.assertGreater(srv._last_rx_ts, 12.5)
        self.assertTrue(sess.handle_line('#PATH_FOO')[0].startswith('#E UNKNOWN_CMD'))
        self.assertTrue(sess.handle_line('#DOCK_BACK_CANCEL')[0].startswith('#E UNKNOWN_CMD'))
        self.assertEqual(sess.handle_line('#DOCK_BACK'), ['#ACK DOCK_BACK'])
        self.assertEqual(srv._process_rx_chunk(b'x' * (_MAX_RX_BUF_BYTES + 1), ''), ('', False))


if __name__ == '__main__':
    unittest.main()
