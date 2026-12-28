# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Subprocess worker pool for CPU-bound coverage planning and kinematic simulation."""

import atexit
from concurrent.futures import CancelledError, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import logging
import multiprocessing
import os
import pickle
import threading

from coverage_planner import plan_coverage as _ORIG_PLAN_COVERAGE
from kinematic_sim import simulate_plan as _ORIG_SIMULATE_PLAN

_LOG = logging.getLogger(__name__)
_POOL_LOCK = threading.Lock()
_POOL = None
_POOL_DISABLED = False
_IPC_ERRORS = (BrokenProcessPool, OSError, EOFError, pickle.PicklingError, TimeoutError, CancelledError)


def _worker_plan_coverage(selected_zones: list, meta: dict, kwargs: dict) -> dict:
    from coverage_planner import plan_coverage
    return plan_coverage(selected_zones, meta, **dict(kwargs))


def _worker_simulate_plan(plan: dict, map_pgm: str, meta: dict, kwargs: dict) -> dict:
    from kinematic_sim import simulate_plan
    from kinematics_calibrator import load_kinematics
    eff_kw = dict(kwargs)
    if eff_kw.pop("_use_default_kinematics", False):
        eff_kw["kinematics"] = load_kinematics()
    return simulate_plan(plan, map_pgm, meta, **eff_kw)


def _create_spawn_pool():
    global _POOL_DISABLED
    try:
        return ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    except (OSError, PermissionError) as exc:
        _POOL_DISABLED = True
        _LOG.warning("Disabling planning subprocess worker (in-process fallback): %s", exc)
        return None


def _get_pool():
    global _POOL
    with _POOL_LOCK:
        if _POOL_DISABLED:
            return None
        if _POOL is None:
            _POOL = _create_spawn_pool()
        return _POOL


def shutdown_plan_worker(cancel_futures: bool = True) -> None:
    """Terminate the shared planning subprocess pool if running."""
    global _POOL
    with _POOL_LOCK:
        pool, _POOL = _POOL, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=cancel_futures)


atexit.register(shutdown_plan_worker)


def _in_process_requested() -> bool:
    return _POOL_DISABLED or os.environ.get("NEATO_PLAN_IN_PROCESS") == "1"


def _can_offload_plan(plan_fn, kwargs: dict) -> bool:
    return not _in_process_requested() and plan_fn is _ORIG_PLAN_COVERAGE and not kwargs.get("kin_loader")


def _submit_pool_future(worker_fn, *args):
    pool = _get_pool()
    if pool is None:
        return None
    with _POOL_LOCK:
        try:
            return pool.submit(worker_fn, *args)
        except RuntimeError as exc:
            _LOG.warning("Planning subprocess submit failed during shutdown, falling back in-process: %s", exc)
            return None


def _run_in_pool(worker_fn, *args):
    try:
        fut = _submit_pool_future(worker_fn, *args)
        return None if fut is None else fut.result()
    except _IPC_ERRORS as exc:
        _LOG.warning("Planning subprocess IPC error, falling back in-process: %s", exc)
        if isinstance(exc, BrokenProcessPool):
            shutdown_plan_worker(cancel_futures=False)
        return None


def run_plan_coverage(plan_fn, selected_zones: list, meta: dict, **kwargs) -> dict:
    """Run plan_coverage in a dedicated subprocess to keep the web event loop GIL-free."""
    if not _can_offload_plan(plan_fn, kwargs):
        return plan_fn(selected_zones, meta, **kwargs)
    out = _run_in_pool(_worker_plan_coverage, selected_zones, meta, dict(kwargs))
    return out if out is not None else plan_fn(selected_zones, meta, **kwargs)


def run_simulate_plan(sim_fn, plan: dict, map_pgm: str, meta: dict, **kwargs) -> dict:
    """Run simulate_plan in a dedicated subprocess to keep the web event loop GIL-free."""
    if _in_process_requested() or sim_fn is not _ORIG_SIMULATE_PLAN:
        return sim_fn(plan, map_pgm, meta, **kwargs)
    ipc_kw = dict(kwargs)
    if "kinematics" not in ipc_kw:
        ipc_kw["_use_default_kinematics"] = True
    out = _run_in_pool(_worker_simulate_plan, plan, map_pgm, meta, ipc_kw)
    return out if out is not None else sim_fn(plan, map_pgm, meta, **kwargs)
