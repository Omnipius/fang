#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Boustrophedon room/zone coverage path planner façade (delegates to planner/)."""

from planner.edge_planner import (  # noqa: F401
    _annotate_edge_corners,
    _expand_kinematic_edge_waypoints,
    _expand_kinematic_stripe_waypoints,
    _subdivide_waypoints_max_step,
)
from planner.grid_routing import (  # noqa: F401
    NEATO_BRUSH_OFFSET_X,
    NEATO_CORNER_SWING_R,
    NEATO_FRONT_X,
    NEATO_HALF_W,
    NEATO_REAR_R,
    _box_erosion,
    _dijkstra_dist_map,
    _disk_dilation,
    _disk_erosion,
    _distance_from_obstacles,
    _keep_reachable_component,
    _line_clear_on_mask,
    _min_rot_clearance_m,
    _nearest_true_rc,
    _poly_centroid,
    _rasterize_polygon,
    _route_on_mask,
    _sample_obs_dist_m,
    _solidify_live_obstacles,
    _wrap_angle,
    d_shape_min_clearance_m,
    has_right_wall_on_map,
    has_wall_on_map,
)
from planner.plan_builder import plan_coverage as _plan_coverage_impl
from planner.pocket_planner import (  # noqa: F401
    _plan_leg_maze_probes,
    _plan_pocket_stripes,
    _stamp_segment,
)
from planner.ring_cleaner import (  # noqa: F401
    _clean_orthogonal_ring_rc,
    _extract_edge_loop,
    _extract_furniture_loops,
    _find_edge_entry,
    _grid_edge_adjacent_free,
    _rotate_closed_loop,
)
from planner.stripe_planner import (  # noqa: F401
    _choose_min_turn_stripes,
    _extract_runs,
    _plan_stripes_for_angle,
    _room_orthogonal_angles,
)

try:
    from kinematics_calibrator import load_kinematics
except Exception:
    load_kinematics = None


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
) -> dict:
    """Compute kinematic perimeter, boustrophedon stripes, shortest transits, and leg-maze probes."""
    return _plan_coverage_impl(
        selected_zones=selected_zones,
        meta=meta,
        map_pgm=map_pgm,
        keepout_pgm=keepout_pgm,
        lane_spacing_m=lane_spacing_m,
        wall_clearance_m=wall_clearance_m,
        start_xy=start_xy,
        perimeter_pass=perimeter_pass,
        edge_clearance_m=edge_clearance_m,
        display_pgm=display_pgm,
        leg_clearance_m=leg_clearance_m,
        live_env_pgm=live_env_pgm,
        all_zones=all_zones,
        kin_loader=load_kinematics,
    )
