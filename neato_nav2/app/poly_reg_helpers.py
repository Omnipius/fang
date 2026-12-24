# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for polygon regularization (ripples, diagonals, blips, 1px steps)."""


def axis_ripple_bounds(res: float) -> tuple:
    d_perp_max = 1.05 if res >= 0.035 else 0.65
    along_lo = 0.20 / res
    along_hi = (1.20 if res >= 0.035 else 0.70) / res
    span_max = 3.0 if res >= 0.035 else max(1.0, 0.025 / res)
    return d_perp_max, along_lo, along_hi, span_max


def mids_within_perp(mids: list, perp: int, mid_perp: float, d_perp_max: float) -> bool:
    return all(abs(m[perp] - mid_perp) <= d_perp_max for m in mids)


def drop_span_indices(p: list, i: int, span: int) -> list:
    n = len(p)
    drop = {(i + k) % n for k in range(span)}
    return [pt for idx, pt in enumerate(p) if idx not in drop]


def is_cardinal_pair(ax_prev: str, ax_next: str) -> bool:
    return ax_prev == ax_next and ax_prev in ("H", "V")


def step_1px_aligned(p_b, p_c, along: int, perp: int) -> bool:
    return abs(p_c[perp] - p_b[perp]) <= 1.05 and abs(p_c[along] - p_b[along]) <= 0.5
