# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for MissionHelpersMixin."""

import math

from battery_cal import BATT_CHARGE_DONE_MA


def pose3_valid(pose) -> bool:
    return bool(pose and len(pose) >= 3)


def status_pose(s: dict):
    return (s or {}).get("amcl") or (s or {}).get("odom")


def fuel_display_tag(raw_fuel: float) -> str:
    return f" (raw {raw_fuel:.0f}%)" if raw_fuel > 0.0 else ""


def charger_ma_over_limit(state: str, ma, limit_ma: float = None) -> bool:
    eff_lim = BATT_CHARGE_DONE_MA if limit_ma is None else float(limit_ma)
    return state != "off" and ma is not None and ma > eff_lim


def recharge_ready_eval(chg_s: str, charger_ma, fuel: float, target_pct: float, elapsed_s: float, norm_fn, parse_fn, wait_fn, done_fn) -> bool:
    if not math.isfinite(fuel):
        return False
    state, ma = norm_fn(chg_s), parse_fn(charger_ma)
    if charger_ma_over_limit(state, ma):
        return False
    if elapsed_s < wait_fn(state, ma):
        return False
    return fuel >= (done_fn(target_pct) if state == "off" else target_pct)


def battery_glitch_hit(last_good: float, fuel: float, streak: int) -> bool:
    return last_good > 0.0 and (last_good - fuel) > 15.0 and streak < 3


def engage_blocked(runner) -> bool:
    return bool(runner.cancel_ev.is_set() or runner.mgr.latest_status.get("wheel_drops"))
