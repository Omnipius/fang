# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure YAML scalar, key, directive, indentation, and image-line helpers for map_yaml."""

import re


def _unescape_double(s: str) -> str:
    return s.replace('\\"', '"').replace("\\\\", "\\")


def _is_wrapped(s: str, q: str) -> bool:
    return len(s) >= 2 and s[0] == q and s[-1] == q


def _maybe_strip(inner: str, strip_inner: bool) -> str:
    return inner.strip() if strip_inner else inner


def _unquote_raw(raw_val: str, strip_inner: bool) -> str:
    s = str(raw_val).strip()
    if _is_wrapped(s, "'"):
        return _maybe_strip(s[1:-1].replace("''", "'"), strip_inner)
    if _is_wrapped(s, '"'):
        return _maybe_strip(_unescape_double(s[1:-1]), strip_inner)
    return s


def _unquote_scalar(raw_val: str) -> str:
    return _unquote_raw(raw_val, strip_inner=True)


def _unquote_key(raw_key: str) -> str:
    return _unquote_raw(raw_key, strip_inner=False)


def _single_quote_step(raw_val: str, i: int, n: int) -> tuple:
    if raw_val[i] != "'":
        return i + 1, False
    return (i + 2, False) if (i + 1 < n and raw_val[i + 1] == "'") else (i, True)


def _double_quote_step(raw_val: str, i: int) -> tuple:
    ch = raw_val[i]
    if ch == "\\":
        return i + 2, False
    return (i, True) if ch == '"' else (i + 1, False)


def _find_quoted_end(raw_val: str, q: str) -> int:
    i, n = 1, len(raw_val)
    while i < n:
        i, done = _double_quote_step(raw_val, i) if q == '"' else _single_quote_step(raw_val, i, n)
        if done:
            return i
    return -1


def _strip_yaml_comment(raw_val: str) -> str:
    if raw_val[:1] in ('"', "'"):
        end = _find_quoted_end(raw_val, raw_val[0])
        return raw_val[: end + 1] if end > 0 else raw_val.strip()
    return re.split(r"(?:^|\s)#", raw_val, maxsplit=1)[0].strip()


def _directive_kind(ln: str) -> str:
    s = ln.strip()
    if not s or s.startswith("#"):
        return "skip"
    return "dir" if s.startswith("%") else "body"


def _last_directive_idx(lines: list) -> int:
    last = -1
    for i, ln in enumerate(lines):
        kind = _directive_kind(ln)
        if kind == "body":
            break
        if kind == "dir":
            last = i
    return last


def _first_doc_line_idx(lines: list, start_idx: int = 0) -> int:
    for i in range(start_idx, len(lines)):
        s = lines[i].strip()
        if s and not s.startswith("#"):
            return i
    return -1


def _doc_start_kind(ln: str) -> str:
    s = ln.lstrip()
    if not s.startswith("---"):
        return ""
    rest = s[3:].strip()
    return "bare" if (not rest or rest.startswith("#")) else "flow"


def _doc_body_idx(lines: list) -> tuple:
    dir_i = _last_directive_idx(lines)
    doc_i = _first_doc_line_idx(lines, dir_i + 1)
    dk = _doc_start_kind(lines[doc_i]) if doc_i >= 0 else ""
    body_i = _first_doc_line_idx(lines, doc_i + 1) if dk == "bare" else doc_i
    return dir_i, doc_i, dk, body_i


def _doc_is_flow_mapping(lines: list, dk: str, body_i: int) -> bool:
    if dk == "flow":
        return True
    return body_i >= 0 and lines[body_i].lstrip().startswith("{")


def _doc_base_indent(lines: list) -> str:
    _dir_i, _doc_i, dk, body_i = _doc_body_idx(lines)
    if _doc_is_flow_mapping(lines, dk, body_i) or body_i < 0:
        return ""
    ln = lines[body_i]
    n_sp = len(ln) - len(ln.lstrip(" "))
    return ln[:n_sp]


def _is_top_level_kv(line: str, base_indent: str = "") -> bool:
    if not line.startswith(base_indent):
        return False
    rest = line[len(base_indent):]
    return bool(rest) and not rest[0].isspace() and not rest.startswith("#") and ":" in rest


def _is_image_line(ln: str, base_indent: str = "") -> bool:
    return _is_top_level_kv(ln, base_indent) and _unquote_key(ln.split(":", 1)[0]) == "image"


def _find_image_line_idx(lines: list, base_indent: str = None) -> int:
    ind = _doc_base_indent(lines) if base_indent is None else base_indent
    return next((i for i, ln in enumerate(lines) if _is_image_line(ln, ind)), -1)


def _insert_image_by_doc(lines: list, pgm_name: str, dir_i: int, doc_i: int, dk: str, ind: str) -> list:
    entry = f"{ind}image: {pgm_name}"
    if dk == "bare":
        return [*lines[: doc_i + 1], entry, *lines[doc_i + 1 :]]
    if dir_i >= 0:
        return [*lines[: dir_i + 1], "---", entry, *lines[dir_i + 1 :]]
    return [entry, *lines]


def _replace_image_lines(lines: list, pgm_name: str) -> list:
    dir_i, doc_i, dk, body_i = _doc_body_idx(lines)
    if _doc_is_flow_mapping(lines, dk, body_i):
        return list(lines)
    ind = _doc_base_indent(lines)
    idx = _find_image_line_idx(lines, ind)
    if idx >= 0:
        return [*lines[:idx], f"{ind}image: {pgm_name}", *lines[idx + 1:]]
    return _insert_image_by_doc(lines, pgm_name, dir_i, doc_i, dk, ind)
