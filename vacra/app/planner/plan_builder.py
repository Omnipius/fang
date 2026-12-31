# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""High-level coverage plan builder combining live map overlays, edge loops, and sweeps."""

import math
import os

import numpy as np
from PIL import Image

from chassis_geom import chassis_radius_m, normalize_chassis_shape, normalize_wall_sensor
from grid_ops import area_cells_for_m2, cells_for_m
from planner.cell_order import insert_pockets_min_cost, order_blocks_hk_multi, order_furniture_loops_opt
from planner.edge_planner import (
    _annotate_edge_corners, _expand_kinematic_edge_waypoints,
    _expand_kinematic_stripe_waypoints, _subdivide_waypoints_max_step,
)
from planner.edge_tighten import compute_divider_inset_mask
from planner.grid_routing import (
    DEFAULT_FRONT_X, DEFAULT_HALF_W, _box_erosion, _disk_dilation, _disk_erosion,
    _distance_from_obstacles, _keep_reachable_component, _line_clear_on_mask,
    _nearest_true_rc, _route_on_mask,
)
from planner.live_map_prep import _cluster_dense_legs, _expand_alcoves_by_zone, _merge_live_env, _split_solid_and_small_obs
from planner.plan_builder_helpers import (
    append_stripe_run_pts, build_world_wp, emit_kin_step, empty_stripe_choice,
    is_long_extra_loop, load_pgm_mask, loop_ref_xy, record_seg_if_long,
    resolve_edge_stripe_mask, resolve_stripe_cleanable, snap_one_floop_pt,
    stamp_loop_pts, stamp_polyline_pts, stripe_step_emit, update_edge_entry_xy,
    zone_mask_roi,
)
from planner.pocket_helpers import filter_pockets_by_cleanable_gain
from planner.pocket_planner import _bbox_slice, _plan_leg_maze_probes, _plan_pocket_stripes, _stamp_polyline, _stamp_segment, compute_pocket_nav, filter_and_cluster_leg_probes
from planner.ring_cleaner import _extract_edge_loops, _extract_furniture_loops, _find_edge_entry, _rotate_closed_loop
from planner.stripe_planner import _room_orthogonal_angles
from planner.sweep_subdivider import _reverse_runs, plan_subdivided_stripes
from planner.sweep_trim_helpers import compute_edge_sweep_inset_m, trim_ordered_runs_against_covered
from planner.zone_order import _zone_mask as _get_zone_mask, find_zone_doorway_rc, order_zones_optimal

EDGE_SWEEP_INSET_FRAC = 0.76


def _empty_plan() -> dict:
    return {
        "waypoints": [], "zone_plans": [], "segments": [],
        "stats": {"waypoint_count": 0, "edge_waypoint_count": 0, "diversion_turns": 0, "est_length_m": 0.0, "cleanable_area_m2": 0.0, "zone_count": 0},
    }


def _to_world_wps(pts_list: list, h: int, res: float, ox: float, oy: float) -> list:
    out_wps = []
    for idx in range(len(pts_list)):
        out_wps.append(build_world_wp(pts_list, idx, out_wps, h, res, ox, oy))
    return out_wps


def _emit_segment(state: dict, a_rc, b_rc, nav_mask, phase: str, zid: str, wp_seq: int, ctx: dict):
    min_skip = max(0.25, 0.0125 / max(0.01, ctx["res"]))
    if math.hypot(b_rc[0] - a_rc[0], b_rc[1] - a_rc[1]) <= min_skip:
        state["prev_rc"] = b_rc
        return
    chain = [a_rc, b_rc] if _line_clear_on_mask(nav_mask, a_rc, b_rc) else _route_on_mask(nav_mask, a_rc, b_rc)
    for p1, p2 in zip(chain[:-1], chain[1:]):
        record_seg_if_long(state, p1, p2, phase, zid, wp_seq, ctx)
    state["prev_rc"] = b_rc


def _map_furn_phase(raw_ph: str, phase_prefix: str) -> str:
    if phase_prefix != "furniture":
        return raw_ph
    return {"edge": "furniture", "edge_rev": "furniture_rev", "edge_reengage": "furniture_reengage"}.get(raw_ph, raw_ph)


def _init_kin_prev(state: dict, first_rc: tuple, phase_prefix: str, seq_offset: int, zid: str, ctx: dict):
    if state["prev_rc"] is None:
        state["prev_rc"] = first_rc
        return
    tr_phase = "transit" if phase_prefix == "edge" else "transit_furniture"
    _emit_segment(state, state["prev_rc"], first_rc, ctx["edge_safe"], tr_phase, zid, seq_offset, ctx)


def _emit_kin_loop_segments(state: dict, loop_wps: list, phase_prefix: str, seq_offset: int, zid: str, ctx: dict):
    if not loop_wps:
        return
    h, res, ox, oy = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]
    first_rc = ((h - 1) - (float(loop_wps[0]["y"]) - oy) / res, (float(loop_wps[0]["x"]) - ox) / res)
    _init_kin_prev(state, first_rc, phase_prefix, seq_offset, zid, ctx)
    prev_xy = (float(loop_wps[0]["x"]), float(loop_wps[0]["y"]))
    for wi, wpt in enumerate(loop_wps[1:], 1):
        prev_xy = emit_kin_step(state, prev_xy, wpt, phase_prefix, seq_offset + wi, zid, ctx, _map_furn_phase)


def _stripe_seg_phase(wpt: dict, prev_rc: tuple, w_rc: tuple, safe_m, res: float, lane_step: int) -> str:
    if str(wpt.get("phase") or "") == "transit_stripe":
        return "transit_stripe"
    jump = math.hypot(w_rc[0] - prev_rc[0], w_rc[1] - prev_rc[1])
    if jump > max(1.10 / max(0.01, res), 1.85 * lane_step) or not _line_clear_on_mask(safe_m, prev_rc, w_rc):
        return "transit_stripe"
    return "stripe"


def _init_stripe_prev(state: dict, s0_rc: tuple, safe_m, zid: str, ctx: dict):
    if state["prev_rc"] is not None:
        _emit_segment(state, state["prev_rc"], s0_rc, safe_m, "transit_stripe", zid, 0, ctx)
    else:
        state["prev_rc"] = s0_rc


def _emit_stripe_segments(state: dict, stripe_world: list, zid: str, ctx: dict):
    if not stripe_world:
        return
    h, res, ox, oy = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]
    safe_m = ctx["safe_leg"] if ctx.get("has_leg_probes") else ctx["safe"]
    s0_rc = ((h - 1) - (float(stripe_world[0]["y"]) - oy) / res, (float(stripe_world[0]["x"]) - ox) / res)
    _init_stripe_prev(state, s0_rc, safe_m, zid, ctx)
    for wi, wpt in enumerate(stripe_world[1:], 1):
        stripe_step_emit(state, wpt, wi, safe_m, zid, ctx, _stripe_seg_phase, _emit_segment)


def _floop_pt_dist(dmap, pt, cur_rc, h: int, w: int) -> float:
    pr, pc = int(round(pt[0])), int(round(pt[1]))
    if 0 <= pr < h and 0 <= pc < w and math.isfinite(dmap[pr, pc]):
        return float(dmap[pr, pc])
    return math.hypot(pt[0] - cur_rc[0], pt[1] - cur_rc[1]) + 25.0


def _snap_floop_pts(rot: list, z: dict, ctx: dict) -> list:
    h, w, edge_safe, leg_blocked = ctx["h"], ctx["w"], ctx["edge_safe"], ctx["leg_blocked"]
    return [snap_one_floop_pt(rr, cc, z, h, w, edge_safe, leg_blocked, _nearest_true_rc) for rr, cc in rot]


def _order_furniture_loops(raw_floops: list, z: dict, z_mask: np.ndarray, cur_rc: tuple, ctx: dict) -> tuple:
    return order_furniture_loops_opt(raw_floops, z, z_mask, cur_rc, ctx, _snap_floop_pts, _floop_pt_dist, rot_fn=_rotate_closed_loop)


def _expand_and_subdivide_edge(pts: list, z_obs_dist: np.ndarray, ctx: dict, ref_xy: tuple = None, zone_nav_mask=None) -> list:
    ws = str(ctx.get("wall_sensor", "right"))
    raw_world = _annotate_edge_corners(_to_world_wps(pts, ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]), ctx["inside_backup_m"], ctx["outside_backup_max_m"], wall_sensor=ws)
    expanded = _expand_kinematic_edge_waypoints(raw_world, z_obs_dist, ctx["solid_obs"], ctx["edge_safe_tight"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"], ctx["kin"], ref_xy=ref_xy)
    subdiv_mask = zone_nav_mask if zone_nav_mask is not None else ctx["edge_safe_tight"]
    return _subdivide_waypoints_max_step(expanded, max_step_m=1.0, solid_obs=ctx["solid_obs"], nav_mask=subdiv_mask, res=ctx["res"], ox=ctx["ox"], oy=ctx["oy"], h=ctx["h"], w=ctx["w"], d_half_w=ctx["d_half_w"], wall_sensor=ws)


def _zone_edge_masks(z: dict, ctx: dict) -> tuple:
    z_mask = _get_zone_mask(z, ctx)
    cleanable = ctx["safe"] & z_mask
    z_inset, div_band = compute_divider_inset_mask(z_mask, ctx["edge_safe_walls"], ctx["lane_spacing_m"], ctx["res"])
    ctx["edge_tighten"] = {**ctx["edge_tighten"], "div_band": div_band}
    wall_edge = ctx["edge_safe_walls"] & z_inset
    edge_cleanable = resolve_edge_stripe_mask(ctx["edge_safe_tight"] & z_inset, wall_edge)
    ec_stripe = resolve_edge_stripe_mask(ctx["edge_safe_rect"] & z_inset, wall_edge)
    ctx["ec_stripe"] = ec_stripe
    inset = max(1, int(round(compute_edge_sweep_inset_m(ctx["kin"], ctx["d_half_w"], ctx["lane_spacing_m"]) / ctx["res"])))
    return z_mask, cleanable, edge_cleanable, resolve_stripe_cleanable(ec_stripe, cleanable, ctx["perimeter_pass"], inset, _box_erosion)


def _unpack_primary_edge_loop(edge_loops: list, z: dict, ctx: dict, cur_rc: tuple) -> tuple:
    if not edge_loops:
        return [], None, [], cur_rc
    h, res, ox, oy = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]
    edge_loop = edge_loops[0]
    z_edge = [(float(pr), float(pc), z["id"], z["name"], "edge") for pr, pc in edge_loop]
    edge_entry = _find_edge_entry(edge_loop, ctx["wall_occ"], (ox + cur_rc[1] * res, oy + (h - 1 - cur_rc[0]) * res), res, ox, oy, h, ctx["w"])
    extras = list(filter(lambda sec: is_long_extra_loop(sec, res, _loop_perimeter_m), edge_loops[1:]))
    return z_edge, edge_entry, extras, (edge_loop[-1][0], edge_loop[-1][1])


def _plan_zone_loops(z: dict, z_mask, edge_cleanable, cur_rc: tuple, ctx: dict) -> tuple:
    if not (ctx["perimeter_pass"] and np.any(edge_cleanable)):
        return [], None, [], cur_rc
    edge_loops = _extract_edge_loops(edge_cleanable, cur_rc, inside_shift_cells=ctx["inside_shift_cells"], res=ctx["res"], nav_mask=ctx["edge_safe_tight"], edge_tighten_ctx=ctx["edge_tighten"], wall_sensor=str(ctx.get("wall_sensor", "right")))
    z_edge, edge_entry, extra_pockets, cur_rc = _unpack_primary_edge_loop(edge_loops, z, ctx, cur_rc)
    raw_fl = extra_pockets + _extract_furniture_loops(ctx["edge_safe_walls"] & z_mask, z_mask, ctx["res"], inside_shift_cells=ctx["inside_shift_cells"], min_area_m2=0.10, wall_sensor=str(ctx.get("wall_sensor", "right")))
    floops, cur_rc = _order_furniture_loops(raw_fl, z, z_mask, cur_rc, ctx)
    return z_edge, edge_entry, floops, cur_rc


def _loop_perimeter_m(loop_rc: list, res: float) -> float:
    return sum(math.hypot(loop_rc[i][0] - loop_rc[i - 1][0], loop_rc[i][1] - loop_rc[i - 1][1]) for i in range(1, len(loop_rc))) * res


def _stamp_loops_and_runs(covered: np.ndarray, ordered_runs: list, loops: list, res: float = 0.05, brush_half_w: float = 0.140):
    br = float(brush_half_w) / max(0.01, float(res))
    for run in ordered_runs:
        stamp_polyline_pts(covered, run, br, _stamp_segment)
    for loop in loops:
        stamp_loop_pts(covered, loop, br, _stamp_segment)


def _build_stripe_pts(ordered_runs: list, z: dict, ctx: dict) -> list:
    out, prev_end = [], None
    jump_lim = max(1.10 / max(0.01, ctx["res"]), 1.85 * ctx["lane_step"])
    for ri, run in enumerate(ordered_runs):
        prev_end = append_stripe_run_pts(out, run, ri, prev_end, z, ctx["safe"], jump_lim, _line_clear_on_mask)
    return out


def _zone_roi(z_mask: np.ndarray, h: int, w: int, res: float) -> tuple:
    roi = zone_mask_roi(z_mask, h, w, cells_for_m(0.70, res, min_cells=14))
    return roi if roi is not None else (0, h - 1, 0, w - 1)


def _order_bvs_runs(bvs: list, nav_m, cur_rc: tuple, next_rc, z_mask, h: int, w: int, res: float) -> list:
    if not bvs:
        return []
    return order_blocks_hk_multi(bvs, nav_m, cur_rc, next_rc, _zone_roi(z_mask, h, w, res), res)[0]


def _collect_zone_runs(chosen: dict, pocket_runs: list, probe_clusters: list, z_mask, cur_rc: tuple, next_rc, ctx: dict) -> list:
    bvs = list(chosen.get("block_variants") or [])
    bvs.extend([cl, _reverse_runs(cl)] for cl in probe_clusters)
    nav_m = ctx["safe_leg"] if probe_clusters else ctx["safe"]
    ordered = _order_bvs_runs(bvs, nav_m, cur_rc, next_rc, z_mask, ctx["h"], ctx["w"], ctx["res"])
    return insert_pockets_min_cost(ordered, pocket_runs, ctx["safe"], res=ctx["res"], exit_rc=next_rc, start_rc=cur_rc) if pocket_runs else ordered


def _choose_zone_stripes(stripe_cleanable, z: dict, z_mask, cur_rc: tuple, next_rc, ctx: dict) -> dict:
    if not np.any(stripe_cleanable):
        return empty_stripe_choice()
    return plan_subdivided_stripes(stripe_cleanable, ctx["safe"], z["polygon"], ctx["lane_step"], cur_rc, ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], leg_blocked=ctx["leg_blocked"], safe_walls=ctx["safe_walls"] & z_mask, exit_rc=next_rc)


def _plan_zone_pockets(covered, edge_cleanable, cleanable, chosen: dict, angles, cur_rc: tuple, ctx: dict) -> list:
    res = ctx["res"]
    pocket_nav = compute_pocket_nav(ctx["perimeter_pass"], edge_cleanable & ctx["edge_safe_rect"], cleanable, ctx["lane_spacing_m"], res, inset_frac=EDGE_SWEEP_INSET_FRAC, small_obs=ctx["small_obs"])
    last_rc = chosen["runs"][-1][-1] if chosen.get("runs") else cur_rc
    pocket_runs = _plan_pocket_stripes(pocket_nav & (~covered), pocket_nav, ctx["safe"], angles, ctx["lane_step"], last_rc, res=res)
    if pocket_runs:
        _stamp_loops_and_runs(covered, pocket_runs, [], res=res, brush_half_w=ctx.get("brush_half_w", 0.140))
    return pocket_runs


def _stamp_probe_clusters(covered, probe_clusters: list, res: float, brush_half_w: float) -> None:
    if not probe_clusters:
        return
    runs = []
    for cl in probe_clusters:
        runs.extend(cl)
    _stamp_loops_and_runs(covered, runs, [], res=res, brush_half_w=brush_half_w)


def _plan_post_probe_pockets(covered, cleanable, chosen: dict, probe_clusters: list, angles, cur_rc: tuple, ctx: dict) -> list:
    res, brush_half_w = ctx["res"], ctx.get("brush_half_w", 0.140)
    _stamp_probe_clusters(covered, probe_clusters, res, brush_half_w)
    rem_clean = cleanable & (~covered)
    if int(np.count_nonzero(rem_clean)) < area_cells_for_m2(0.055, res, min_cells=14):
        return []
    last_rc = chosen["runs"][-1][-1] if chosen.get("runs") else cur_rc
    raw = _plan_pocket_stripes(rem_clean, cleanable, ctx["safe"], angles, ctx["lane_step"], last_rc, res=res)
    if not raw:
        return []
    return filter_pockets_by_cleanable_gain(raw, covered, cleanable, res, brush_half_w, 0.055, _bbox_slice, _stamp_polyline)


def _effective_stripe_mask(stripe_cleanable, cleanable, edge_cov, ec_s):
    base = (ec_s & cleanable) if ec_s is not None else cleanable
    return stripe_cleanable | (base & (~edge_cov))


def _plan_zone_sweeps(z: dict, z_mask, cleanable, edge_cleanable, stripe_cleanable, z_edge, floops, cur_rc: tuple, ctx: dict, next_rc=None) -> tuple:
    h, w, res, ox, oy = ctx["h"], ctx["w"], ctx["res"], ctx["ox"], ctx["oy"]
    edge_cov, angles = np.zeros((h, w), dtype=bool), _room_orthogonal_angles(z["polygon"], res, ox, oy, h)
    _stamp_loops_and_runs(edge_cov, [], [z_edge] + floops, res=res, brush_half_w=ctx.get("brush_half_w", 0.140))
    chosen = _choose_zone_stripes(_effective_stripe_mask(stripe_cleanable, cleanable, edge_cov, ctx.get("ec_stripe")), z, z_mask, cur_rc, next_rc, ctx)
    covered = edge_cov.copy()
    _stamp_loops_and_runs(covered, chosen.get("runs") or [], [], res=res, brush_half_w=ctx.get("brush_half_w", 0.140))
    pocket_runs = _plan_zone_pockets(covered, edge_cleanable, cleanable, chosen, angles, cur_rc, ctx)
    probe_clusters = filter_and_cluster_leg_probes(_plan_leg_maze_probes(ctx["safe_leg"], z_mask, ctx["small_obs"], covered, angles, cur_rc, res=res), ctx["safe_leg"], z_mask, covered, cur_rc, res=res)
    extra_pockets = _plan_post_probe_pockets(covered, cleanable, chosen, probe_clusters, angles, cur_rc, ctx)
    if extra_pockets:
        pocket_runs = list(pocket_runs) + extra_pockets
    ordered_runs = trim_ordered_runs_against_covered(_collect_zone_runs(chosen, pocket_runs, probe_clusters, z_mask, cur_rc, next_rc, ctx), edge_cov, res, ctx["kin"], _stamp_polyline)
    ctx["has_leg_probes"] = bool(probe_clusters)
    sweep_info = {"angle_deg": chosen["angle_deg"], "num_runs": len(ordered_runs), "u_turns": max(0, len(ordered_runs) - 1), "diversion_turns": int(chosen.get("diversion_turns", 0)), "leg_probe_count": sum(len(cl) for cl in probe_clusters), "subzone_count": int(chosen.get("subzone_count", 1))}
    z_stripe_pts = _build_stripe_pts(ordered_runs, z, ctx)
    return z_stripe_pts, sweep_info, (z_stripe_pts[-1][:2] if z_stripe_pts else cur_rc)


def _emit_floop_worlds(floop_world: list, state: dict, zid: str, ctx: dict) -> None:
    f_seq = 0
    for flw in floop_world:
        _emit_kin_loop_segments(state, flw, "furniture", f_seq, zid, ctx)
        f_seq += len(flw)


def _emit_zone_paths(z: dict, z_mask, z_edge, floops, z_stripe_pts, state: dict, ctx: dict, ref_xy: tuple = None) -> tuple:
    h, w, res, ox, oy = ctx["h"], ctx["w"], ctx["res"], ctx["ox"], ctx["oy"]
    roi = zone_mask_roi(z_mask, h, w, cells_for_m(0.80, res, min_cells=16))
    z_obs_dist = np.maximum(0.0, (_distance_from_obstacles(ctx["raw_obs"], bound_box=roi, max_dist=0.60 / max(0.01, res)) - 0.5) * res)
    zone_edge_nav = ctx["edge_safe_tight"] & _disk_dilation(z_mask, max(1.0, 0.20 / max(0.01, res)))
    edge_world = _expand_and_subdivide_edge(z_edge, z_obs_dist, ctx, ref_xy=ref_xy, zone_nav_mask=zone_edge_nav)
    floop_world = [_expand_and_subdivide_edge(fl, z_obs_dist, ctx, ref_xy=loop_ref_xy(fl, ox, oy, h, res), zone_nav_mask=zone_edge_nav) for fl in floops]
    nav_m = ctx["safe_leg"] if ctx.get("has_leg_probes") else ctx["safe"]
    stripe_world = _subdivide_waypoints_max_step(_expand_kinematic_stripe_waypoints(_to_world_wps(z_stripe_pts, h, res, ox, oy)), max_step_m=1.0, solid_obs=ctx["solid_obs"], nav_mask=nav_m, res=res, ox=ox, oy=oy, h=h, w=w, d_half_w=ctx["d_half_w"], wall_sensor=str(ctx.get("wall_sensor", "right")))
    _emit_kin_loop_segments(state, edge_world, "edge", 0, z["id"], ctx)
    _emit_floop_worlds(floop_world, state, z["id"], ctx)
    _emit_stripe_segments(state, stripe_world, z["id"], ctx)
    return edge_world, floop_world, stripe_world


def _count_corner_kind(wps: list, kind: str) -> int:
    return sum(map(lambda wp: int(wp.get("corner") == kind), wps))


def _accum_zone_stats(state: dict, all_edge: list, stripe_world: list, sweep_info: dict, floop_cnt: int) -> None:
    state["edge_count_all"] += len(all_edge)
    state["stripe_wps_all"].extend(stripe_world)
    state["total_runs"] += int(sweep_info["num_runs"])
    state["total_turns"] += int(sweep_info["u_turns"])
    state["total_diversion_turns"] += int(sweep_info.get("diversion_turns", 0))
    state["total_furniture_loops"] += floop_cnt


def _build_single_zone(z: dict, state: dict, ctx: dict, next_rc=None):
    z_mask, cleanable, edge_cleanable, stripe_cleanable = _zone_edge_masks(z, ctx)
    cells = int(np.count_nonzero(cleanable | edge_cleanable | (ctx["safe_leg"] & z_mask)))
    min_reach = min(max(1, int(np.count_nonzero(z_mask)) // 4), area_cells_for_m2(0.15, ctx["res"], min_cells=12))
    if cells < min_reach:
        return None
    state["total_cleanable_cells"] += cells
    zone_in_rc = state["cur_rc"]
    ref_xy = (ctx["ox"] + zone_in_rc[1] * ctx["res"], ctx["oy"] + (ctx["h"] - 1 - zone_in_rc[0]) * ctx["res"])
    z_edge, edge_entry, floops, cur_rc = _plan_zone_loops(z, z_mask, edge_cleanable, zone_in_rc, ctx)
    z_stripe_pts, sweep_info, state["cur_rc"] = _plan_zone_sweeps(z, z_mask, cleanable, edge_cleanable, stripe_cleanable, z_edge, floops, cur_rc, ctx, next_rc=next_rc)
    edge_world, floop_world, stripe_world = _emit_zone_paths(z, z_mask, z_edge, floops, z_stripe_pts, state, ctx, ref_xy=ref_xy)
    edge_entry = update_edge_entry_xy(edge_entry, edge_world)
    all_edge = edge_world + [wp for fl in floop_world for wp in fl]
    _accum_zone_stats(state, all_edge, stripe_world, sweep_info, len(floop_world))
    return {
        "zone_id": z["id"], "zone_name": z["name"], "polygon": z["polygon"], "edge_entry": edge_entry,
        "edge_waypoints": edge_world, "furniture_edge_waypoints": floop_world,
        "sweep_angle_deg": sweep_info["angle_deg"], "run_count": sweep_info["num_runs"],
        "turn_count": sweep_info["u_turns"], "leg_probe_count": int(sweep_info.get("leg_probe_count", 0)),
        "inside_corners": _count_corner_kind(all_edge, "inside"), "outside_corners": _count_corner_kind(all_edge, "outside"),
        "stripe_waypoints": stripe_world,
    }


def _load_keepout_and_legs(arr, static_free, keepout_pgm: str, display_pgm: str) -> tuple:
    keepout_obs = load_pgm_mask(keepout_pgm, arr.shape, lambda ko: ko < 230)
    legs_occ = load_pgm_mask(display_pgm, arr.shape, lambda da: static_free & (da < 100))
    return keepout_obs, legs_occ


def _dilate_small_obs(small_obs: np.ndarray, free: np.ndarray, rad_cells: float) -> np.ndarray:
    return _disk_dilation(small_obs, rad_cells) if np.any(small_obs) else np.zeros_like(free, dtype=bool)


def _small_obs_dist_m(small_obs: np.ndarray, h: int, w: int, res: float) -> np.ndarray:
    return _distance_from_obstacles(small_obs, max_dist=0.80 / res) * res if np.any(small_obs) else np.full((h, w), 9.9)


def _resolve_chassis_dims(kin: dict, edge_clearance_m: float) -> tuple:
    from chassis_geom import chassis_front_x_m, chassis_half_w_m
    chassis_shape = normalize_chassis_shape(kin)
    is_round = chassis_shape == "round"
    eff_r = chassis_radius_m(kin)
    d_front_x = eff_r if is_round else chassis_front_x_m(kin)
    d_half_w = eff_r if is_round else chassis_half_w_m(kin)
    wall_offset_m = max(d_half_w + 0.005, float(edge_clearance_m or 0.0))
    return chassis_shape, is_round, eff_r, d_front_x, d_half_w, wall_offset_m


def _edge_safe_erode(free_solid: np.ndarray, edge_box_r: int, is_round: bool) -> np.ndarray:
    return _disk_erosion(free_solid, edge_box_r) if is_round else _box_erosion(free_solid, edge_box_r)


def _inside_backup_for_shape(d_front_x: float, d_half_w: float, is_round: bool) -> float:
    return 0.0 if is_round else round(max(0.060, math.hypot(d_front_x, d_half_w) - d_front_x), 3)


def _build_plan_context(selected_zones, meta, map_pgm, keepout_pgm, lane_spacing_m, wall_clearance_m, start_xy, perimeter_pass, edge_clearance_m, display_pgm, leg_clearance_m, live_env_pgm, all_zones, kin):
    chassis_shape, is_round, eff_r, d_front_x, d_half_w, wall_offset_m = _resolve_chassis_dims(kin, edge_clearance_m)
    wall_sensor = normalize_wall_sensor(kin)
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    with Image.open(map_pgm) as im:
        arr = np.array(im.convert("L"))
    h, w = arr.shape
    static_free = arr >= 230
    keepout_obs, legs_occ = _load_keepout_and_legs(arr, static_free, keepout_pgm, display_pgm)
    env_path = live_env_pgm if live_env_pgm is not None else os.path.join(os.path.dirname(map_pgm), "map_live_plan.pgm")
    free, wall_occ, legs_occ, cleared_live = _merge_live_env(arr, static_free.copy(), arr < 100, legs_occ, env_path, res=res)
    alcove_by_zid = _expand_alcoves_by_zone(cleared_live & (~static_free) & free & (~keepout_obs), list(all_zones or selected_zones), w, h, res, ox, oy)
    edge_box_r, leg_cells = max(1, int(math.floor((wall_offset_m / res) - 0.5))), max(1.0, max(float(leg_clearance_m), d_half_w + 0.005) / res)
    start_rc = (h - 1 - int(round((float(start_xy[1]) - oy) / res)), int(round((float(start_xy[0]) - ox) / res)))
    phys_obs = ~free
    solid_obs, small_obs = _split_solid_and_small_obs(phys_obs, legs_occ, res)
    free_solid = (~solid_obs) & (~keepout_obs)
    safe_walls = _keep_reachable_component(_disk_erosion(free_solid, max(1, int(round(max(float(wall_clearance_m), d_half_w + 0.010) / res)))), start_rc)
    edge_safe_walls = _keep_reachable_component(_edge_safe_erode(free_solid, edge_box_r, is_round), start_rc)
    leg_blocked = _dilate_small_obs(small_obs, free, leg_cells)
    tight_leg_blocked = _dilate_small_obs(small_obs, free, max(1.0, (d_half_w + 0.015) / res))
    probe_leg_blocked = _dilate_small_obs(small_obs, free, max(1.0, (d_half_w + 0.008) / res))
    edge_leg_blocked = _cluster_dense_legs(small_obs & (wall_occ | legs_occ), max(1, int(math.ceil(leg_cells))), res=res)
    inside_backup_m = _inside_backup_for_shape(d_front_x, d_half_w, is_round)
    return {
        "h": h, "w": w, "res": res, "ox": ox, "oy": oy, "kin": kin, "d_half_w": d_half_w,
        "brush_half_w": 0.5 * __import__("chassis_geom").brush_geometry(kin)[1],
        "chassis_shape": chassis_shape, "chassis_radius_m": eff_r, "corner_r": __import__("chassis_geom")._opt_float(kin, "corner_r", 0.018, lo=0.0, hi=0.5), "wall_sensor": wall_sensor,
        "inside_backup_m": inside_backup_m, "outside_backup_max_m": round(d_front_x + 0.045, 3),
        "edge_box_r": edge_box_r, "inside_shift_cells": max(0.0, (wall_offset_m / res) - (edge_box_r + 0.5)),
        "lane_spacing_m": lane_spacing_m, "lane_step": max(4, int(round(lane_spacing_m / res))),
        "perimeter_pass": perimeter_pass, "start_rc": start_rc, "wall_occ": wall_occ, "small_obs": small_obs,
        "raw_obs": phys_obs | keepout_obs, "solid_obs": solid_obs, "free_solid": free_solid, "leg_blocked": leg_blocked,
        "safe_walls": safe_walls, "safe": _keep_reachable_component(safe_walls & (~leg_blocked), start_rc),
        "edge_safe_walls": edge_safe_walls, "edge_safe": _keep_reachable_component(edge_safe_walls & (~leg_blocked), start_rc),
        "edge_safe_rect": _keep_reachable_component(edge_safe_walls & (~edge_leg_blocked), start_rc),
        "edge_safe_tight": _keep_reachable_component(edge_safe_walls & (~tight_leg_blocked), start_rc),
        "edge_tighten": {"solid_edge_mask": edge_safe_walls, "solid_dist_m": _distance_from_obstacles(~free_solid, max_dist=0.80 / res) * res, "leg_dist_m": _small_obs_dist_m(small_obs, h, w, res), "wall_offset_m": wall_offset_m, "tight_leg_m": d_half_w + 0.015},
        "safe_leg": _keep_reachable_component(safe_walls & (~probe_leg_blocked), start_rc),
        "alcove_by_zid": alcove_by_zid, "zone_masks": {}, "has_leg_probes": False,
    }


def _assemble_plan_stats(state: dict, zone_plans: list, res: float) -> dict:
    return {
        "waypoint_count": len(state["stripe_wps_all"]), "edge_waypoint_count": state["edge_count_all"],
        "edge_entry_count": sum(map(lambda zp: int(zp["edge_entry"] is not None), zone_plans)),
        "furniture_loop_count": state["total_furniture_loops"], "total_runs": state["total_runs"],
        "total_turns": state["total_turns"], "diversion_turns": state["total_diversion_turns"],
        "leg_probe_runs": sum(zp.get("leg_probe_count", 0) for zp in zone_plans),
        "est_length_m": round(state["est_len"], 2), "transit_length_m": round(state["transit_len"], 2),
        "cleanable_area_m2": round(state["total_cleanable_cells"] * res * res, 2), "zone_count": len(zone_plans),
    }


def _zone_next_rc(active: list, i: int, ctx: dict):
    return find_zone_doorway_rc(active[i][0], active[i + 1][0], ctx["edge_safe"], ctx["safe_leg"], ctx) if i + 1 < len(active) else None


def _active_zone_pairs(ordered_zones: list, ordered_reps: list, nav_any: np.ndarray, ctx: dict) -> list:
    return list(filter(lambda zr: bool(np.any(nav_any & _get_zone_mask(zr[0], ctx))), zip(ordered_zones, ordered_reps)))


def _resolve_plan_map_paths(map_pgm: str, keepout_pgm: str) -> tuple:
    if map_pgm is not None and keepout_pgm is not None:
        return map_pgm, keepout_pgm
    from web.paths import active_paths
    ap = active_paths()
    return map_pgm or ap["map_pgm"], keepout_pgm or ap["keepout_pgm"]


def plan_coverage(
    selected_zones: list, meta: dict, map_pgm: str = None, keepout_pgm: str = None,
    lane_spacing_m: float = 0.25, wall_clearance_m: float = 0.20, start_xy: tuple = (0.0, 0.0), perimeter_pass: bool = True,
    edge_clearance_m: float = 0.165, display_pgm: str = None, leg_clearance_m: float = 0.175, live_env_pgm: str = None,
    all_zones: list = None, kin_loader=None,
) -> dict:
    """Compute kinematic perimeter, boustrophedon stripes, shortest transits, and leg-maze probes."""
    if not selected_zones:
        return _empty_plan()
    map_pgm, keepout_pgm = _resolve_plan_map_paths(map_pgm, keepout_pgm)
    ctx = _build_plan_context(selected_zones, meta, map_pgm, keepout_pgm, lane_spacing_m, wall_clearance_m, start_xy, perimeter_pass, edge_clearance_m, display_pgm, leg_clearance_m, live_env_pgm, all_zones, kin_loader() if kin_loader else {})
    ordered_zones, ordered_reps = order_zones_optimal(selected_zones, ctx["edge_safe"], ctx["safe_leg"], ctx, ctx["start_rc"])
    active = _active_zone_pairs(ordered_zones, ordered_reps, ctx["safe"] | ctx["edge_safe_walls"] | ctx["safe_leg"], ctx)
    state = {"segments": [], "stripe_wps_all": [], "edge_count_all": 0, "total_runs": 0, "total_turns": 0, "total_diversion_turns": 0, "total_furniture_loops": 0, "total_cleanable_cells": 0, "est_len": 0.0, "transit_len": 0.0, "prev_rc": None, "cur_rc": ctx["start_rc"]}
    zone_plans = list(filter(None, (_build_single_zone(z, state, ctx, next_rc=_zone_next_rc(active, i, ctx)) for i, (z, _rep) in enumerate(active))))
    return {"waypoints": state["stripe_wps_all"], "zone_plans": zone_plans, "segments": state["segments"], "stats": _assemble_plan_stats(state, zone_plans, ctx["res"])}
