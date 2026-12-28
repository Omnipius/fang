# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Subprocess worker pool for CPU-bound coverage planning and kinematic simulation."""

import atexit
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import threading

from coverage_planner import plan_coverage as _ORIG_PLAN_COVERAGE
from kinematic_sim import simulate_plan as _ORIG_SIMULATE_PLAN

_POOL_LOCK = threading.Lock()
_POOL = None


def _worker_plan_coverage(selected_zones: list, meta: dict, kwargs: dict) -> dict:
    from coverage_planner import plan_coverage
    eff_kw = dict(kwargs)
    eff_kw.pop("_use_default_kin_loader", None)
    return plan_coverage(selected_zones, meta, **eff_kw)


def _worker_simulate_plan(plan: dict, map_pgm: str, meta: dict, kwargs: dict) -> dict:
    from kinematic_sim import simulate_plan
    from kinematics_calibrator import load_kinematics
    eff_kw = dict(kwargs)
    if eff_kw.pop("_use_default_kin_loader", False):
        eff_kw["kinematics"] = load_kinematics()
    return simulate_plan(plan, map_pgm, meta, **eff_kw)


def _get_pool() -> ProcessPoolExecutor:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            ctx = multiprocessing.get_context("spawn")
            _POOL = ProcessPoolExecutor(max_workers=1, mp_context=ctx)
        return _POOL


def shutdown_plan_worker() -> None:
    """Terminate the shared planning subprocess pool if running."""
    global _POOL
    with _POOL_LOCK:
        pool, _POOL = _POOL, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


atexit.register(shutdown_plan_worker)


def _is_default_kin_loader(kl) -> bool:
    if kl is None:
        return True
    from kinematics_calibrator import load_kinematics
    return kl is load_kinematics


def _in_process_requested() -> bool:
    return os.environ.get("NEATO_PLAN_IN_PROCESS") == "1"


def _can_offload_plan(plan_fn, kwargs: dict) -> bool:
    if _in_process_requested() or plan_fn is not _ORIG_PLAN_COVERAGE:
        return False
    return "kin_loader" not in kwargs or _is_default_kin_loader(kwargs.get("kin_loader"))


def _prepare_ipc_plan_kwargs(kwargs: dict) -> dict:
    ipc_kw = dict(kwargs)
    kl = ipc_kw.pop("kin_loader", None)
    if kl is not None:
        ipc_kw["_use_default_kin_loader"] = True
    return ipc_kw


def _run_in_pool(worker_fn, *args):
    try:
        return _get_pool().submit(worker_fn, *args).result()
    except Exception:
        shutdown_plan_worker()
        return None


def run_plan_coverage(plan_fn, selected_zones: list, meta: dict, **kwargs) -> dict:
    """Run plan_coverage in a dedicated subprocess to keep the web event loop GIL-free."""
    if not _can_offload_plan(plan_fn, kwargs):
        return plan_fn(selected_zones, meta, **kwargs)
    out = _run_in_pool(_worker_plan_coverage, selected_zones, meta, _prepare_ipc_plan_kwargs(kwargs))
    return out if out is not None else plan_fn(selected_zones, meta, **kwargs)


def run_simulate_plan(sim_fn, plan: dict, map_pgm: str, meta: dict, **kwargs) -> dict:
    """Run simulate_plan in a dedicated subprocess to keep the web event loop GIL-free."""
    if _in_process_requested() or sim_fn is not _ORIG_SIMULATE_PLAN:
        return sim_fn(plan, map_pgm, meta, **kwargs)
    ipc_kw = dict(kwargs)
    if "kinematics" not in ipc_kw:
        ipc_kw["_use_default_kin_loader"] = True
    out = _run_in_pool(_worker_simulate_plan, plan, map_pgm, meta, ipc_kw)
    return out if out is not None else sim_fn(plan, map_pgm, meta, **kwargs)
