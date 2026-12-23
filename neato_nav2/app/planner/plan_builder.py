# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""High-level coverage plan builder combining live map overlays, edge loops, and sweeps."""

from collections import deque
import math
import os

import numpy as np
from PIL import Image

from grid_ops import cells_for_m
from planner.edge_planner import (
    _annotate_edge_corners,
    _expand_kinematic_edge_waypoints,
    _expand_kinematic_stripe_waypoints,
    _subdivide_waypoints_max_step,
)
from planner.edge_tighten import compute_divider_inset_mask
from planner.grid_routing import (
    NEATO_FRONT_X,
    NEATO_HALF_W,
    _box_erosion,
    _dijkstra_dist_map,
    _disk_dilation,
    _disk_erosion,
    _distance_from_obstacles,
    _keep_reachable_component,
    _line_clear_on_mask,
    _nearest_true_rc,
    _poly_centroid,
    _rasterize_polygon,
    _route_on_mask,
)
from planner.live_map_prep import (
    _cluster_dense_legs,
    _expand_alcoves_by_zone,
    _merge_live_env,
    _split_solid_and_small_obs,
)
from planner.cell_order import insert_pockets_min_cost, order_blocks_hk_multi, order_furniture_loops_opt
from planner.pocket_planner import _plan_leg_maze_probes, _plan_pocket_stripes, _stamp_segment, filter_and_cluster_leg_probes
from planner.ring_cleaner import (
    _extract_edge_loop,
    _extract_edge_loops,
    _extract_furniture_loops,
    _find_edge_entry,
    _rotate_closed_loop,
)
from planner.stripe_planner import _room_orthogonal_angles
from planner.sweep_subdivider import _reverse_runs, plan_subdivided_stripes
from planner.zone_order import _zone_mask as _get_zone_mask, find_zone_doorway_rc, order_zones_optimal


def _empty_plan() -> dict:
    return {
        "waypoints": [],
        "zone_plans": [],
        "segments": [],
        "stats": {
            "waypoint_count": 0, "edge_waypoint_count": 0, "diversion_turns": 0,
            "est_length_m": 0.0, "cleanable_area_m2": 0.0, "zone_count": 0,
        },
    }


def _to_world_wps(pts_list: list, h: int, res: float, ox: float, oy: float) -> list:
    out_wps = []
    for idx, item in enumerate(pts_list):
        rr, cc, zid, zname, phase = item[:5]
        wx, wy = round(ox + cc * res, 3), round(oy + (h - 1 - rr) * res, 3)
        if idx + 1 < len(pts_list):
            nrr, ncc = pts_list[idx + 1][0], pts_list[idx + 1][1]
            yaw = round(math.atan2(oy + (h - 1 - nrr) * res - wy, ox + ncc * res - wx), 3)
        else:
            yaw = out_wps[-1]["yaw"] if out_wps else 0.0
        wp = {"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname, "phase": phase}
        if len(item) >= 6 and item[5] is not None:
            wp["run_id"] = item[5]
        out_wps.append(wp)
    return out_wps


def _emit_segment(state: dict, a_rc, b_rc, nav_mask, phase: str, zid: str, wp_seq: int, ctx: dict):
    min_skip = max(0.25, 0.0125 / max(0.01, ctx["res"]))
    if math.hypot(b_rc[0] - a_rc[0], b_rc[1] - a_rc[1]) <= min_skip:
        state["prev_rc"] = b_rc
        return
    h, res, ox, oy = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]
    chain = [a_rc, b_rc] if _line_clear_on_mask(nav_mask, a_rc, b_rc) else _route_on_mask(nav_mask, a_rc, b_rc)
    for p1, p2 in zip(chain[:-1], chain[1:]):
        x1, y1 = round(ox + p1[1] * res, 3), round(oy + (h - 1 - p1[0]) * res, 3)
        x2, y2 = round(ox + p2[1] * res, 3), round(oy + (h - 1 - p2[0]) * res, 3)
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len > 0.01:
            state["segments"].append([[x1, y1], [x2, y2], phase, zid, wp_seq])
            state["est_len"] += seg_len
            if phase.startswith("transit"):
                state["transit_len"] += seg_len
    state["prev_rc"] = b_rc


def _map_furn_phase(raw_ph: str, phase_prefix: str) -> str:
    if phase_prefix != "furniture":
        return raw_ph
    return {"edge": "furniture", "edge_rev": "furniture_rev", "edge_reengage": "furniture_reengage"}.get(raw_ph, raw_ph)


def _emit_kin_loop_segments(state: dict, loop_wps: list, phase_prefix: str, seq_offset: int, zid: str, ctx: dict):
    if not loop_wps:
        return
    h, res, ox, oy = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]
    first_rc = ((h - 1) - (float(loop_wps[0]["y"]) - oy) / res, (float(loop_wps[0]["x"]) - ox) / res)
    if state["prev_rc"] is not None:
        _emit_segment(state, state["prev_rc"], first_rc, ctx["edge_safe"], "transit" if phase_prefix == "edge" else "transit_furniture", zid, seq_offset, ctx)
    else:
        state["prev_rc"] = first_rc
    prev_xy = (float(loop_wps[0]["x"]), float(loop_wps[0]["y"]))
    for wi in range(1, len(loop_wps)):
        wpt = loop_wps[wi]
        nx, ny = float(wpt["x"]), float(wpt["y"])
        seg_l = math.hypot(nx - prev_xy[0], ny - prev_xy[1])
        if seg_l > 0.01:
            ph = _map_furn_phase(str(wpt.get("phase") or "edge"), phase_prefix)
            state["segments"].append([[round(prev_xy[0], 3), round(prev_xy[1], 3)], [round(nx, 3), round(ny, 3)], ph, zid, seq_offset + wi])
            state["est_len"] += seg_l
            prev_xy = (nx, ny)
            state["prev_rc"] = ((h - 1) - (ny - oy) / res, (nx - ox) / res)


def _emit_stripe_segments(state: dict, stripe_world: list, zid: str, ctx: dict):
    if not stripe_world:
        return
    h, res, ox, oy, safe, lane_step = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"], ctx["safe"], ctx["lane_step"]
    safe_m = ctx["safe_leg"] if ctx.get("has_leg_probes") else ctx["safe"]
    s0_rc = ((h - 1) - (float(stripe_world[0]["y"]) - oy) / res, (float(stripe_world[0]["x"]) - ox) / res)
    if state["prev_rc"] is not None:
        _emit_segment(state, state["prev_rc"], s0_rc, safe_m, "transit_stripe", zid, 0, ctx)
    else:
        state["prev_rc"] = s0_rc
    for wi in range(1, len(stripe_world)):
        wpt = stripe_world[wi]
        if wpt.get("action") == "rotate":
            continue
        w_rc = ((h - 1) - (float(wpt["y"]) - oy) / res, (float(wpt["x"]) - ox) / res)
        jump_cells = math.hypot(w_rc[0] - state["prev_rc"][0], w_rc[1] - state["prev_rc"][1])
        if jump_cells <= 0.25:
            state["prev_rc"] = w_rc
            continue
        is_transit_wp = str(wpt.get("phase") or "") == "transit_stripe"
        s_ph = "transit_stripe" if (is_transit_wp or jump_cells > max(1.10 / max(0.01, res), 1.85 * lane_step) or not _line_clear_on_mask(safe_m, state["prev_rc"], w_rc)) else "stripe"
        _emit_segment(state, state["prev_rc"], w_rc, safe_m, s_ph, zid, wi, ctx)


def _floop_pt_dist(dmap, pt, cur_rc, h: int, w: int) -> float:
    pr, pc = int(round(pt[0])), int(round(pt[1]))
    if 0 <= pr < h and 0 <= pc < w and math.isfinite(dmap[pr, pc]):
        return float(dmap[pr, pc])
    return math.hypot(pt[0] - cur_rc[0], pt[1] - cur_rc[1]) + 25.0


def _snap_floop_pts(rot: list, z: dict, ctx: dict) -> list:
    h, w, edge_safe, leg_blocked = ctx["h"], ctx["w"], ctx["edge_safe"], ctx["leg_blocked"]
    clean_fl = []
    for rr, cc in rot:
        if leg_blocked[min(h - 1, max(0, int(round(rr)))), min(w - 1, max(0, int(round(cc))))]:
            snap = _nearest_true_rc(edge_safe, (rr, cc))
            if snap is not None:
                rr, cc = float(snap[0]), float(snap[1])
        clean_fl.append((float(rr), float(cc), z["id"], z["name"], "edge"))
    return clean_fl


def _order_furniture_loops(raw_floops: list, z: dict, z_mask: np.ndarray, cur_rc: tuple, ctx: dict) -> tuple:
    return order_furniture_loops_opt(raw_floops, z, z_mask, cur_rc, ctx, _snap_floop_pts, _floop_pt_dist, rot_fn=_rotate_closed_loop)


def _compute_pocket_nav(perimeter_pass: bool, edge_cleanable: np.ndarray, cleanable: np.ndarray, lane_spacing_m: float, res: float) -> np.ndarray:
    if not (perimeter_pass and np.any(edge_cleanable)):
        return cleanable
    inset = max(3, int(round(lane_spacing_m / res)) - 1)
    h, w = edge_cleanable.shape
    er, ec = np.where(edge_cleanable)
    pad = inset + 2
    r0, r1 = max(0, int(er.min()) - pad), min(h, int(er.max()) + pad + 1)
    c0, c1 = max(0, int(ec.min()) - pad), min(w, int(ec.max()) + pad + 1)
    ec_obs = ~edge_cleanable[r0:r1, c0:c1]
    sh, sw = ec_obs.shape
    ext_obs = np.zeros_like(ec_obs, dtype=bool)
    border = (np.arange(sh)[:, None] == 0) | (np.arange(sh)[:, None] == sh - 1) | (np.arange(sw)[None, :] == 0) | (np.arange(sw)[None, :] == sw - 1)
    by, bx = np.where(ec_obs & border)
    if len(by) > 0:
        q = deque(zip(by.tolist(), bx.tolist()))
        ext_obs[by, bx] = True
        while q:
            cr, cc = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < sh and 0 <= nc < sw and ec_obs[nr, nc] and not ext_obs[nr, nc]:
                    ext_obs[nr, nc] = True
                    q.append((nr, nc))
    out = np.zeros_like(cleanable, dtype=bool)
    out[r0:r1, c0:c1] = cleanable[r0:r1, c0:c1] & _box_erosion(~ext_obs, inset)
    return out


def _expand_and_subdivide_edge(pts: list, z_obs_dist: np.ndarray, ctx: dict, ref_xy: tuple = None) -> list:
    raw_world = _annotate_edge_corners(_to_world_wps(pts, ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]), ctx["inside_backup_m"], ctx["outside_backup_max_m"])
    nav_mask = ctx["edge_safe_tight"]
    expanded = _expand_kinematic_edge_waypoints(raw_world, z_obs_dist, ctx["solid_obs"], nav_mask, ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"], ctx["kin"], ref_xy=ref_xy)
    return _subdivide_waypoints_max_step(expanded, max_step_m=1.0, solid_obs=ctx["solid_obs"], nav_mask=nav_mask, res=ctx["res"], ox=ctx["ox"], oy=ctx["oy"], h=ctx["h"], w=ctx["w"], d_half_w=ctx["d_half_w"])


def _zone_edge_masks(z: dict, ctx: dict) -> tuple:
    z_mask = _get_zone_mask(z, ctx)
    cleanable = ctx["safe"] & z_mask
    z_inset, div_band = compute_divider_inset_mask(z_mask, ctx["edge_safe_walls"], ctx["lane_spacing_m"], ctx["res"])
    ctx["edge_tighten"] = {**ctx["edge_tighten"], "div_band": div_band}
    # Inset open-floor dividers into each zone at half sweep spacing while keeping transits on z_mask.
    ec_tight = ctx["edge_safe_tight"] & z_inset
    edge_cleanable = ec_tight if np.any(ec_tight) else (ctx["edge_safe_walls"] & z_inset)
    ec_stripe = ctx["edge_safe_rect"] & z_inset
    if not np.any(ec_stripe):
        ec_stripe = ctx["edge_safe_walls"] & z_inset
    inset = max(1, int(round(ctx["lane_spacing_m"] / ctx["res"])) - 1)
    stripe_cleanable = (_box_erosion(ec_stripe, inset) & cleanable) if (ctx["perimeter_pass"] and np.any(ec_stripe)) else cleanable
    return z_mask, cleanable, edge_cleanable, stripe_cleanable


def _plan_zone_loops(z: dict, z_mask, edge_cleanable, cur_rc: tuple, ctx: dict) -> tuple:
    if not (ctx["perimeter_pass"] and np.any(edge_cleanable)):
        return [], None, [], cur_rc
    h, res, ox, oy = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]
    edge_loops = _extract_edge_loops(edge_cleanable, cur_rc, inside_shift_cells=ctx["inside_shift_cells"], res=res, nav_mask=ctx["edge_safe_tight"], edge_tighten_ctx=ctx["edge_tighten"])
    z_edge, edge_entry, extra_pockets = [], None, []
    if edge_loops:
        edge_loop = edge_loops[0]
        z_edge = [(float(pr), float(pc), z["id"], z["name"], "edge") for pr, pc in edge_loop]
        edge_entry = _find_edge_entry(edge_loop, ctx["wall_occ"], (ox + cur_rc[1] * res, oy + (h - 1 - cur_rc[0]) * res), res, ox, oy, h, ctx["w"])
        cur_rc = (edge_loop[-1][0], edge_loop[-1][1])
        for sec in edge_loops[1:]:
            if len(sec) >= 4 and _loop_perimeter_m(sec, res) >= 0.8:
                extra_pockets.append(sec)
    raw_fl = extra_pockets + _extract_furniture_loops(ctx["edge_safe_walls"] & z_mask, z_mask, res, inside_shift_cells=ctx["inside_shift_cells"], min_area_m2=0.10)
    floops, cur_rc = _order_furniture_loops(raw_fl, z, z_mask, cur_rc, ctx)
    return z_edge, edge_entry, floops, cur_rc


def _loop_perimeter_m(loop_rc: list, res: float) -> float:
    return sum(math.hypot(loop_rc[i][0] - loop_rc[i - 1][0], loop_rc[i][1] - loop_rc[i - 1][1]) for i in range(1, len(loop_rc))) * res


def _stamp_loops_and_runs(covered: np.ndarray, ordered_runs: list, loops: list, res: float = 0.05):
    br = 0.140 / max(0.01, float(res))
    for run in ordered_runs:
        for a_pt, b_pt in zip(run[:-1], run[1:]):
            _stamp_segment(covered, a_pt, b_pt, brush_r=br)
    for loop in loops:
        for i in range(len(loop) - 1):
            _stamp_segment(covered, (loop[i][0], loop[i][1]), (loop[i + 1][0], loop[i + 1][1]), brush_r=br)


def _build_stripe_pts(ordered_runs: list, z: dict, ctx: dict) -> list:
    z_stripe_pts, prev_end = [], None
    jump_lim = max(1.10 / max(0.01, ctx["res"]), 1.85 * ctx["lane_step"])
    for ri, run in enumerate(ordered_runs):
        a_pt, b_pt = run[0], run[-1]
        need_transit = prev_end is not None and (math.hypot(a_pt[0] - prev_end[0], a_pt[1] - prev_end[1]) > jump_lim or not _line_clear_on_mask(ctx["safe"], prev_end, a_pt))
        z_stripe_pts.append((a_pt[0], a_pt[1], z["id"], z["name"], "transit_stripe" if need_transit else "stripe", ri))
        for mid_pt in run[1:]:
            z_stripe_pts.append((mid_pt[0], mid_pt[1], z["id"], z["name"], "stripe", ri))
        prev_end = b_pt
    return z_stripe_pts


def _zone_roi(z_mask: np.ndarray, h: int, w: int, res: float) -> tuple:
    zr, zc = np.where(z_mask)
    if not len(zr):
        return (0, h - 1, 0, w - 1)
    pad = cells_for_m(0.70, res, min_cells=14)
    return (max(0, int(zr.min()) - pad), min(h - 1, int(zr.max()) + pad), max(0, int(zc.min()) - pad), min(w - 1, int(zc.max()) + pad))


def _collect_zone_runs(chosen: dict, pocket_runs: list, probe_clusters: list, z_mask, cur_rc: tuple, next_rc, ctx: dict) -> list:
    h, w, res = ctx["h"], ctx["w"], ctx["res"]
    bvs = list(chosen.get("block_variants") or [])
    bvs.extend([cl, _reverse_runs(cl)] for cl in probe_clusters)
    nav_m = ctx["safe_leg"] if probe_clusters else ctx["safe"]
    ordered_runs = order_blocks_hk_multi(bvs, nav_m, cur_rc, next_rc, _zone_roi(z_mask, h, w, res), res)[0] if bvs else []
    if pocket_runs:
        ordered_runs = insert_pockets_min_cost(ordered_runs, pocket_runs, ctx["safe"], res=res, exit_rc=next_rc, start_rc=cur_rc)
    return ordered_runs


def _plan_zone_sweeps(z: dict, z_mask, cleanable, edge_cleanable, stripe_cleanable, z_edge, floops, cur_rc: tuple, ctx: dict, next_rc=None) -> tuple:
    h, w, res, ox, oy = ctx["h"], ctx["w"], ctx["res"], ctx["ox"], ctx["oy"]
    covered = np.zeros((h, w), dtype=bool)
    angles = _room_orthogonal_angles(z["polygon"], res, ox, oy, h)
    chosen = (
        plan_subdivided_stripes(stripe_cleanable, ctx["safe"], z["polygon"], ctx["lane_step"], cur_rc, res, ox, oy, h, leg_blocked=ctx["leg_blocked"], safe_walls=ctx["safe_walls"] & z_mask, exit_rc=next_rc)
        if np.any(stripe_cleanable) else {"runs": [], "block_variants": [], "angle_deg": 0.0, "num_runs": 0, "u_turns": 0, "subzone_count": 0}
    )
    _stamp_loops_and_runs(covered, chosen.get("runs") or [], [z_edge] + floops, res=res)
    pocket_nav = _compute_pocket_nav(ctx["perimeter_pass"], edge_cleanable & ctx["edge_safe_rect"], cleanable, ctx["lane_spacing_m"], res)
    last_rc = chosen["runs"][-1][-1] if chosen.get("runs") else cur_rc
    pocket_runs = _plan_pocket_stripes(pocket_nav & (~covered), pocket_nav, ctx["safe"], angles, ctx["lane_step"], last_rc, res=res)
    if pocket_runs:
        _stamp_loops_and_runs(covered, pocket_runs, [], res=res)
    probe_clusters = filter_and_cluster_leg_probes(_plan_leg_maze_probes(ctx["safe_leg"], z_mask, ctx["small_obs"], covered, angles, cur_rc, res=res), ctx["safe_leg"], z_mask, covered, cur_rc, res=res)
    ordered_runs = _collect_zone_runs(chosen, pocket_runs, probe_clusters, z_mask, cur_rc, next_rc, ctx)
    ctx["has_leg_probes"] = bool(probe_clusters)
    sweep_info = {"angle_deg": chosen["angle_deg"], "num_runs": len(ordered_runs), "u_turns": max(0, len(ordered_runs) - 1), "diversion_turns": int(chosen.get("diversion_turns", 0)), "leg_probe_count": sum(len(cl) for cl in probe_clusters), "subzone_count": int(chosen.get("subzone_count", 1))}
    z_stripe_pts = _build_stripe_pts(ordered_runs, z, ctx)
    return z_stripe_pts, sweep_info, (z_stripe_pts[-1][:2] if z_stripe_pts else cur_rc)


def _emit_zone_paths(z: dict, z_mask, z_edge, floops, z_stripe_pts, state: dict, ctx: dict, ref_xy: tuple = None) -> tuple:
    h, w, res, ox, oy = ctx["h"], ctx["w"], ctx["res"], ctx["ox"], ctx["oy"]
    pad = cells_for_m(0.80, res, min_cells=16)
    zr, zc = np.where(z_mask)
    roi = (max(0, int(zr.min()) - pad), min(h - 1, int(zr.max()) + pad), max(0, int(zc.min()) - pad), min(w - 1, int(zc.max()) + pad)) if len(zr) else None
    z_obs_dist = np.maximum(0.0, (_distance_from_obstacles(ctx["raw_obs"], bound_box=roi, max_dist=0.60 / max(0.01, res)) - 0.5) * res)
    edge_world = _expand_and_subdivide_edge(z_edge, z_obs_dist, ctx, ref_xy=ref_xy)
    floop_world = [
        _expand_and_subdivide_edge(
            fl, z_obs_dist, ctx,
            ref_xy=(ox + fl[0][1] * res, oy + (h - 1 - fl[0][0]) * res) if fl else None,
        )
        for fl in floops
    ]
    stripe_world = _subdivide_waypoints_max_step(
        _expand_kinematic_stripe_waypoints(_to_world_wps(z_stripe_pts, h, res, ox, oy)),
        max_step_m=1.0, solid_obs=ctx["solid_obs"], nav_mask=(ctx["safe_leg"] if ctx.get("has_leg_probes") else ctx["safe"]), res=res, ox=ox, oy=oy, h=h, w=w, d_half_w=ctx["d_half_w"],
    )
    _emit_kin_loop_segments(state, edge_world, "edge", 0, z["id"], ctx)
    f_seq = 0
    for flw in floop_world:
        _emit_kin_loop_segments(state, flw, "furniture", f_seq, z["id"], ctx)
        f_seq += len(flw)
    _emit_stripe_segments(state, stripe_world, z["id"], ctx)
    return edge_world, floop_world, stripe_world


def _build_single_zone(z: dict, state: dict, ctx: dict, next_rc=None):
    z_mask, cleanable, edge_cleanable, stripe_cleanable = _zone_edge_masks(z, ctx)
    cells = int(np.count_nonzero(cleanable | edge_cleanable | (ctx["safe_leg"] & z_mask)))
    if cells == 0:
        return None
    state["total_cleanable_cells"] += cells
    zone_in_rc = state["cur_rc"]
    ref_xy = (ctx["ox"] + zone_in_rc[1] * ctx["res"], ctx["oy"] + (ctx["h"] - 1 - zone_in_rc[0]) * ctx["res"])
    z_edge, edge_entry, floops, cur_rc = _plan_zone_loops(z, z_mask, edge_cleanable, zone_in_rc, ctx)
    z_stripe_pts, sweep_info, state["cur_rc"] = _plan_zone_sweeps(z, z_mask, cleanable, edge_cleanable, stripe_cleanable, z_edge, floops, cur_rc, ctx, next_rc=next_rc)
    edge_world, floop_world, stripe_world = _emit_zone_paths(z, z_mask, z_edge, floops, z_stripe_pts, state, ctx, ref_xy=ref_xy)
    if edge_entry is not None and edge_world:
        edge_entry = {**edge_entry, "x": edge_world[0]["x"], "y": edge_world[0]["y"], "yaw": edge_world[0]["yaw"]}
    state["edge_count_all"] += len(edge_world) + sum(len(fl) for fl in floop_world)
    state["stripe_wps_all"].extend(stripe_world)
    state["total_runs"] += int(sweep_info["num_runs"])
    state["total_turns"] += int(sweep_info["u_turns"])
    state["total_diversion_turns"] += int(sweep_info.get("diversion_turns", 0))
    state["total_furniture_loops"] += len(floop_world)
    all_edge = edge_world + [wp for fl in floop_world for wp in fl]
    return {
        "zone_id": z["id"], "zone_name": z["name"], "polygon": z["polygon"], "edge_entry": edge_entry,
        "edge_waypoints": edge_world, "furniture_edge_waypoints": floop_world,
        "sweep_angle_deg": sweep_info["angle_deg"], "run_count": sweep_info["num_runs"],
        "turn_count": sweep_info["u_turns"], "leg_probe_count": int(sweep_info.get("leg_probe_count", 0)),
        "inside_corners": sum(1 for wp in all_edge if wp.get("corner") == "inside"),
        "outside_corners": sum(1 for wp in all_edge if wp.get("corner") == "outside"),
        "stripe_waypoints": stripe_world,
    }


def _load_keepout_and_legs(arr, static_free, keepout_pgm: str, display_pgm: str) -> tuple:
    # Confirmed overhang/passthrough features stay in sensor_features.json / map_ir.pgm;
    # planning reads map.pgm (base navigation) and map_display.pgm (furniture legs layer).
    keepout_obs = np.zeros_like(static_free, dtype=bool)
    legs_occ = np.zeros_like(static_free, dtype=bool)
    if keepout_pgm and os.path.exists(keepout_pgm):
        with Image.open(keepout_pgm) as kim:
            ko = np.array(kim.convert("L"))
        if ko.shape == arr.shape:
            keepout_obs = ko < 230
    if display_pgm and os.path.exists(display_pgm):
        with Image.open(display_pgm) as dim:
            da = np.array(dim.convert("L"))
        if da.shape == arr.shape:
            legs_occ = static_free & (da < 100)
    return keepout_obs, legs_occ


def _build_plan_context(selected_zones, meta, map_pgm, keepout_pgm, lane_spacing_m, wall_clearance_m, start_xy, perimeter_pass, edge_clearance_m, display_pgm, leg_clearance_m, live_env_pgm, all_zones, kin):
    d_front_x, d_half_w = float(kin.get("d_front_x", NEATO_FRONT_X)), float(kin.get("d_half_w", NEATO_HALF_W))
    d_corner_swing_r = math.hypot(d_front_x, d_half_w)
    wall_offset_m = max(d_half_w + 0.020, float(edge_clearance_m or 0.0))
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    with Image.open(map_pgm) as im:
        arr = np.array(im.convert("L"))
    h, w = arr.shape
    static_free = arr >= 230
    keepout_obs, legs_occ = _load_keepout_and_legs(arr, static_free, keepout_pgm, display_pgm)
    env_path = live_env_pgm if live_env_pgm is not None else os.path.join(os.path.dirname(map_pgm), "map_live_plan.pgm")
    free, wall_occ, legs_occ, cleared_live = _merge_live_env(arr, static_free.copy(), arr < 100, legs_occ, env_path, res=res)
    alcove_by_zid = _expand_alcoves_by_zone(cleared_live & (~static_free) & free & (~keepout_obs), list(all_zones) if all_zones else list(selected_zones), w, h, res, ox, oy)
    edge_box_r = max(1, int(math.floor((wall_offset_m / res) - 0.5)))
    leg_cells = max(1.0, max(float(leg_clearance_m), d_half_w + 0.025) / res)
    tight_leg_cells = max(1.0, (d_half_w + 0.015) / res)
    start_rc = (h - 1 - int(round((float(start_xy[1]) - oy) / res)), int(round((float(start_xy[0]) - ox) / res)))
    phys_obs = ~free
    solid_obs, small_obs = _split_solid_and_small_obs(phys_obs, legs_occ, res)
    raw_obs = phys_obs | keepout_obs
    free_solid = (~solid_obs) & (~keepout_obs)
    safe_walls = _keep_reachable_component(_disk_erosion(free_solid, max(1, int(round(wall_clearance_m / res)))), start_rc)
    edge_safe_walls = _keep_reachable_component(_box_erosion(free_solid, edge_box_r), start_rc)
    leg_blocked = _disk_dilation(small_obs, leg_cells) if np.any(small_obs) else np.zeros_like(free, dtype=bool)
    tight_leg_blocked = _disk_dilation(small_obs, tight_leg_cells) if np.any(small_obs) else np.zeros_like(free, dtype=bool)
    probe_leg_blocked = _disk_dilation(small_obs, max(1.0, (d_half_w + 0.008) / res)) if np.any(small_obs) else np.zeros_like(free, dtype=bool)
    edge_leg_blocked = _cluster_dense_legs(small_obs & (wall_occ | legs_occ), max(1, int(math.ceil(leg_cells))), res=res)
    return {
        "h": h, "w": w, "res": res, "ox": ox, "oy": oy, "kin": kin, "d_half_w": d_half_w,
        "inside_backup_m": round(max(0.060, d_corner_swing_r - d_front_x), 3), "outside_backup_max_m": round(d_front_x + 0.045, 3),
        "edge_box_r": edge_box_r, "inside_shift_cells": max(0.0, (wall_offset_m / res) - (edge_box_r + 0.5)),
        "lane_spacing_m": lane_spacing_m, "lane_step": max(4, int(round(lane_spacing_m / res))),
        "perimeter_pass": perimeter_pass, "start_rc": start_rc, "wall_occ": wall_occ, "small_obs": small_obs,
        "raw_obs": raw_obs, "solid_obs": solid_obs, "free_solid": free_solid, "leg_blocked": leg_blocked,
        "safe_walls": safe_walls,
        "safe": _keep_reachable_component(safe_walls & (~leg_blocked), start_rc), "edge_safe_walls": edge_safe_walls,
        "edge_safe": _keep_reachable_component(edge_safe_walls & (~leg_blocked), start_rc),
        "edge_safe_rect": _keep_reachable_component(edge_safe_walls & (~edge_leg_blocked), start_rc),
        "edge_safe_tight": _keep_reachable_component(edge_safe_walls & (~tight_leg_blocked), start_rc),
        "edge_tighten": {"solid_edge_mask": edge_safe_walls, "solid_dist_m": _distance_from_obstacles(~free_solid, max_dist=0.80 / res) * res, "leg_dist_m": (_distance_from_obstacles(small_obs, max_dist=0.80 / res) * res if np.any(small_obs) else np.full((h, w), 9.9)), "wall_offset_m": wall_offset_m, "tight_leg_m": d_half_w + 0.015},
        "safe_leg": _keep_reachable_component(safe_walls & (~probe_leg_blocked), start_rc),
        "alcove_by_zid": alcove_by_zid, "zone_masks": {}, "has_leg_probes": False,
    }


def plan_coverage(
    selected_zones: list,
    meta: dict,
    map_pgm: str = "/data/maps/map.pgm",
    keepout_pgm: str = "/data/maps/keepout_mask.pgm",
    lane_spacing_m: float = 0.25,
    wall_clearance_m: float = 0.20,
    start_xy: tuple = (0.0, 0.0),
    perimeter_pass: bool = True,
    edge_clearance_m: float = 0.165,
    display_pgm: str = None,
    leg_clearance_m: float = 0.175,
    live_env_pgm: str = None,
    all_zones: list = None,
    kin_loader=None,
) -> dict:
    """Compute kinematic perimeter, boustrophedon stripes, shortest transits, and leg-maze probes."""
    if not selected_zones:
        return _empty_plan()
    kin = kin_loader() if kin_loader else {}
    ctx = _build_plan_context(selected_zones, meta, map_pgm, keepout_pgm, lane_spacing_m, wall_clearance_m, start_xy, perimeter_pass, edge_clearance_m, display_pgm, leg_clearance_m, live_env_pgm, all_zones, kin)
    ordered_zones, ordered_reps = order_zones_optimal(selected_zones, ctx["edge_safe"], ctx["safe_leg"], ctx, ctx["start_rc"])
    active = [
        (z, rep) for z, rep in zip(ordered_zones, ordered_reps)
        if np.any((ctx["safe"] | ctx["edge_safe_walls"] | ctx["safe_leg"]) & _get_zone_mask(z, ctx))
    ]
    state = {
        "segments": [], "stripe_wps_all": [], "edge_count_all": 0, "total_runs": 0, "total_turns": 0,
        "total_diversion_turns": 0, "total_furniture_loops": 0, "total_cleanable_cells": 0,
        "est_len": 0.0, "transit_len": 0.0, "prev_rc": None, "cur_rc": ctx["start_rc"],
    }
    zone_plans = [
        zp for i, (z, _rep) in enumerate(active)
        if (zp := _build_single_zone(
            z, state, ctx,
            next_rc=(find_zone_doorway_rc(z, active[i + 1][0], ctx["edge_safe"], ctx["safe_leg"], ctx) if i + 1 < len(active) else None),
        )) is not None
    ]
    return {
        "waypoints": state["stripe_wps_all"],
        "zone_plans": zone_plans,
        "segments": state["segments"],
        "stats": {
            "waypoint_count": len(state["stripe_wps_all"]),
            "edge_waypoint_count": state["edge_count_all"],
            "edge_entry_count": sum(1 for zp in zone_plans if zp["edge_entry"] is not None),
            "furniture_loop_count": state["total_furniture_loops"],
            "total_runs": state["total_runs"],
            "total_turns": state["total_turns"],
            "diversion_turns": state["total_diversion_turns"],
            "leg_probe_runs": sum(zp.get("leg_probe_count", 0) for zp in zone_plans),
            "est_length_m": round(state["est_len"], 2),
            "transit_length_m": round(state["transit_len"], 2),
            "cleanable_area_m2": round(state["total_cleanable_cells"] * ctx["res"] * ctx["res"], 2),
            "zone_count": len(zone_plans),
        },
    }
