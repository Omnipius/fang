# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure YAML scalar, key, directive, indentation, and image-line helpers for map_yaml."""

import re

from map_yaml_scalars import (
    _YAML_LEAD_CH,
    _YAML_SPECIAL_CH,
    _WS_HASH_RE,
    _bad_yaml_token,
    _expand_yaml_escapes,
    _expand_yaml_hex,
    _format_yaml_image,
    _has_unsafe_yaml_text,
    _hex_esc_at,
    _is_ctrl_or_sep,
    _is_top_level_kv,
    _is_wrapped,
    _line_closes_quote as _line_closes_quote_core,
    _line_opens_quote as _line_opens_quote_core,
    _maybe_strip,
    _multiline_quote_mask_core,
    _needs_yaml_quote,
    _quoted_body_range_core,
    _unescape_double,
    _unquote_key,
    _unquote_raw,
    _unquote_scalar,
    doc_is_flow_mapping_body,
    skip_flow_atom,
)


_YAML_SPLIT_RE = re.compile(r"\r\n|\n|\r|\u2028|\u2029")


def _split_yaml_lines(text: str) -> list:
    parts = _YAML_SPLIT_RE.split(text)
    return parts[:-1] if (text.endswith(("\n", "\r", "\u2028", "\u2029")) and parts and parts[-1] == "") else parts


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
    clean = _strip_yaml_props(raw_val)
    if clean[:1] in ('"', "'"):
        end = _find_quoted_end(clean, clean[0])
        return (raw_val[: len(raw_val) - len(clean) + end + 1] if end > 0 else raw_val.strip())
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


def _is_yaml_prop(s: str) -> bool:
    return s.startswith("!") or s.startswith("&")


def _strip_yaml_props(rest: str) -> str:
    s = rest.lstrip()
    while s and _is_yaml_prop(s):
        parts = s.split(None, 1)
        s = parts[1].lstrip() if len(parts) > 1 else ""
    return "" if s.startswith("#") else s


def _is_doc_sep(ln: str, marker: str) -> bool:
    return ln.startswith(marker) and (len(ln) == 3 or ln[3].isspace())


def _strip_inline_doc_prefix(ln: str) -> tuple:
    rem = _strip_yaml_props(ln[3:])
    return ln[: len(ln) - len(rem)], rem


def _doc_start_kind(ln: str) -> str:
    if not _is_doc_sep(ln, "---"):
        return ""
    rem = _strip_yaml_props(ln[3:])
    if not rem:
        return "bare"
    return "flow" if rem.startswith("{") else "inline"


def _doc_body_idx(lines: list) -> tuple:
    dir_i = _last_directive_idx(lines)
    doc_i = _first_doc_line_idx(lines, dir_i + 1)
    dk = _doc_start_kind(lines[doc_i]) if doc_i >= 0 else ""
    body_i = _first_doc_line_idx(lines, doc_i + 1) if dk == "bare" else doc_i
    return dir_i, doc_i, dk, body_i


def _is_doc_end_at(line: str, idx: int, doc_i: int) -> bool:
    return _is_doc_sep(line, "...") or (idx > doc_i and _is_doc_sep(line, "---"))


def _first_doc_end_idx(lines: list, doc_i: int, body_i: int) -> int:
    start = max(0, body_i)
    return next((i for i in range(start, len(lines)) if _is_doc_end_at(lines[i], i, doc_i)), len(lines))


def _is_noncomment_line(ln: str) -> bool:
    return bool(ln.strip()) and not ln.lstrip().startswith("#")


def _inline_key_ind(line: str) -> str:
    prefix, _rem = _strip_inline_doc_prefix(line)
    return " " * len(prefix)


def _split_yaml_kv(rem: str):
    i, n, at_start, after_q = 0, len(rem), True, False
    while i < n:
        prev_q = after_q
        i, at_start, after_q, ch = _skip_quote_or_step(rem, i, at_start, after_q)
        if ch == ":" and _is_colon_sep(rem, i - 1, prev_q):
            return rem[: i - 1].strip(), rem[i:].strip()
    return None


def _block_header_kind(rem: str) -> str:
    kv = _split_yaml_kv(rem)
    if kv is None:
        return ""
    rhs = _strip_yaml_props(_strip_yaml_comment(kv[1]).strip()).strip()
    if not rhs:
        return "empty"
    return "scalar" if rhs[0] in ("|", ">") else ""


def _is_block_header_val(rem: str) -> bool:
    return bool(_block_header_kind(rem))


def _line_is_block_body(ln: str, base_len: int, kind: str) -> bool:
    lead = len(ln) - len(ln.lstrip(" \t"))
    return lead > base_len or (kind == "empty" and lead == base_len and ln.lstrip().startswith("-"))


def _block_value_end(lines: list, key_idx: int, end_i: int, base_ind: str, kind: str) -> int:
    last_body, base_len, i = key_idx + 1, len(base_ind), key_idx + 1
    while i < end_i:
        if not lines[i].strip():
            i += 1
            continue
        if not _line_is_block_body(lines[i], base_len, kind):
            break
        last_body = i + 1
        i += 1
    return last_body


def _inline_base_indent(lines: list, doc_i: int, end_i: int) -> str:
    key_ind = _inline_key_ind(lines[doc_i])
    siblings = list(filter(_is_noncomment_line, lines[doc_i + 1 : end_i]))
    if not siblings:
        return key_ind
    return key_ind if all(ln.startswith(key_ind) for ln in siblings) else ""


def _first_doc_lines(lines: list) -> tuple:
    _dir_i, doc_i, dk, body_i = _doc_body_idx(lines)
    if body_i < 0:
        return [], body_i, dk, ""
    end_i = _first_doc_end_idx(lines, doc_i, body_i)
    doc_lines = list(lines[body_i:end_i])
    if dk == "inline" and doc_lines:
        ind = _inline_base_indent(lines, body_i, end_i)
        doc_lines[0] = ind + _strip_inline_doc_prefix(doc_lines[0])[1]
        return doc_lines, body_i, dk, ind
    return doc_lines, body_i, dk, _doc_base_indent(lines)


def _doc_is_flow_mapping(lines: list, dk: str, body_i: int) -> bool:
    return dk == "flow" or doc_is_flow_mapping_body(lines, body_i, _strip_yaml_props, _first_doc_line_idx)


def _flow_quote_step(s: str, i: int, q: str) -> tuple:
    if q == '"':
        return _double_quote_step(s, i)
    return _single_quote_step(s, i, len(s))


def _advance_flow_quote(s: str, i: int) -> int:
    q, n = s[i], len(s)
    j = i + 1
    while j < n:
        j, done = _flow_quote_step(s, j, q)
        if done:
            return j + 1
    return n


def _is_colon_sep(text: str, i: int, after_quote: bool = False) -> bool:
    if after_quote or i + 1 >= len(text):
        return True
    nxt = text[i + 1]
    return nxt.isspace() or nxt in ("{", "[", ",", "}", "]")


def _is_flow_delim(text: str, i: int, after_quote: bool = False) -> bool:
    ch = text[i]
    return ch in ("{", "[", ",") or (ch == ":" and _is_colon_sep(text, i, after_quote))


def _next_flow_flags(text: str, i: int, at_start: bool, after_quote: bool) -> tuple:
    if _is_flow_delim(text, i, after_quote):
        return True, False
    return (at_start, after_quote) if text[i].isspace() else (False, False)


def _is_comment_hash(ln: str, i: int) -> bool:
    return ln[i] == "#" and (i == 0 or ln[i - 1].isspace())


def _flow_comment_step(text: str, i: int, at_start: bool, after_q: bool, out: list) -> tuple:
    atom = skip_flow_atom(text, i, at_start, _advance_flow_quote)
    if atom is not None:
        out.append(text[i : atom[0]])
        return atom[0], atom[1], atom[2]
    if _is_comment_hash(text, i):
        nl = text.find("\n", i)
        return (len(text) if nl < 0 else nl), at_start, after_q
    out.append(text[i])
    ns, nq = _next_flow_flags(text, i, at_start, after_q)
    return i + 1, ns, nq


def _strip_flow_comments(text: str) -> str:
    out, i, n, at_start, after_q = [], 0, len(text), True, False
    while i < n:
        i, at_start, after_q = _flow_comment_step(text, i, at_start, after_q, out)
    return "".join(out)


def _depth_delta(ch: str) -> int:
    if ch in ("{", "["):
        return 1
    return -1 if ch in ("}", "]") else 0


def _skip_quote_or_step(text: str, i: int, at_start: bool, after_q: bool = False) -> tuple:
    atom = skip_flow_atom(text, i, at_start, _advance_flow_quote)
    if atom is not None:
        return atom
    ns, nq = _next_flow_flags(text, i, at_start, after_q)
    return i + 1, ns, nq, text[i]


def _find_matching_brace(text: str, start: int) -> int:
    depth, i, n, at_start, after_q = 0, start, len(text), True, False
    while i < n:
        i, at_start, after_q, ch = _skip_quote_or_step(text, i, at_start, after_q)
        if ch is None:
            continue
        depth += _depth_delta(ch)
        if depth == 0:
            return i - 1
    return -1


def _extract_flow_inner(lines: list, body_i: int, end_i: int):
    joined = _strip_flow_comments("\n".join(lines[body_i:end_i]))
    start = joined.find("{")
    if start < 0:
        return None
    end = _find_matching_brace(joined, start)
    return joined[start + 1 : end] if end > start else None


def _flow_split_step(inner: str, i: int, buf_start: int, depth: int, at_start: bool, after_q: bool, items: list) -> tuple:
    ni, ns, nq, ch = _skip_quote_or_step(inner, i, at_start, after_q)
    if ch is None:
        return ni, buf_start, depth, ns, nq
    depth += _depth_delta(ch)
    if depth == 0 and ch == ",":
        items.append(inner[buf_start:i])
        return ni, ni, depth, True, False
    return ni, buf_start, depth, ns, nq


def _split_flow_items(inner: str) -> list:
    items, buf_start, depth, i, n, at_start, after_q = [], 0, 0, 0, len(inner), True, False
    while i < n:
        i, buf_start, depth, at_start, after_q = _flow_split_step(inner, i, buf_start, depth, at_start, after_q, items)
    items.append(inner[buf_start:])
    return [it.strip() for it in items if it.strip()]


def _split_flow_kv(item: str):
    i, n, at_start, after_q = 0, len(item), True, False
    while i < n:
        prev_q = after_q
        i, at_start, after_q, ch = _skip_quote_or_step(item, i, at_start, after_q)
        if ch == ":" and _is_colon_sep(item, i - 1, prev_q):
            return item[: i - 1].strip(), item[i:].strip()
    return None


def _flow_pairs_or_none(lines: list, doc_i: int, body_i: int):
    inner = _extract_flow_inner(lines, body_i, _first_doc_end_idx(lines, doc_i, body_i))
    if inner is None:
        return None
    pairs = (_split_flow_kv(it) for it in _split_flow_items(inner))
    return [p for p in pairs if p is not None]


def _flow_mapping_state(lines: list) -> tuple:
    _dir_i, doc_i, dk, body_i = _doc_body_idx(lines)
    if not _doc_is_flow_mapping(lines, dk, body_i):
        return False, None
    return True, _flow_pairs_or_none(lines, doc_i, body_i)


def _parse_flow_mapping_items(lines: list):
    is_flow, items = _flow_mapping_state(lines)
    if not is_flow:
        return None
    return [] if items is None else items


def _doc_base_indent(lines: list) -> str:
    _dir_i, _doc_i, dk, body_i = _doc_body_idx(lines)
    if _doc_is_flow_mapping(lines, dk, body_i) or body_i < 0:
        return ""
    ln = lines[body_i]
    n_sp = len(ln) - len(ln.lstrip(" "))
    return ln[:n_sp]


def _is_image_line(ln: str, base_indent: str = "") -> bool:
    if not _is_top_level_kv(ln, base_indent):
        return False
    kv = _split_yaml_kv(ln[len(base_indent):])
    return kv is not None and _unquote_key(_strip_yaml_props(kv[0])) == "image"


def _line_opens_quote(ln: str, ind: str) -> str:
    return _line_opens_quote_core(ln, ind, _split_yaml_kv, _find_quoted_end)


def _line_closes_quote(ln: str, q: str) -> bool:
    return _line_closes_quote_core(ln, q, _find_quoted_end)


def _multiline_quote_mask(lines: list, ind: str = "") -> list:
    return _multiline_quote_mask_core(lines, ind, _split_yaml_kv, _find_quoted_end)


def _quoted_body_range(lines: list, idx: int, end_i: int, ind: str, rem=None):
    return _quoted_body_range_core(lines, idx, end_i, ind, _split_yaml_kv, _find_quoted_end, rem=rem)


def _find_image_line_idxs(lines: list, ind: str, body_i: int, end_i: int) -> list:
    start = max(0, body_i)
    mask = _multiline_quote_mask(lines[start:end_i], ind)
    return [start + off for off, is_cont in enumerate(mask) if (not is_cont) and _is_image_line(lines[start + off], ind)]


def _find_image_line_idx(lines: list, base_indent: str = None) -> int:
    _dir_i, doc_i, _dk, body_i = _doc_body_idx(lines)
    if body_i < 0:
        return -1
    ind = _doc_base_indent(lines) if base_indent is None else base_indent
    end_i = _first_doc_end_idx(lines, doc_i, body_i)
    idxs = _find_image_line_idxs(lines, ind, body_i, end_i)
    return idxs[0] if idxs else -1


def _insert_image_by_doc(lines: list, pgm_name: str, dir_i: int, doc_i: int, dk: str, ind: str) -> list:
    entry = f"{ind}image: {_format_yaml_image(pgm_name)}"
    if dk in ("bare", "inline"):
        return [*lines[: doc_i + 1], entry, *lines[doc_i + 1 :]]
    if dir_i >= 0:
        return [*lines[: dir_i + 1], "---", entry, *lines[dir_i + 1 :]]
    return [entry, *lines]


def _block_body_range(lines: list, idx: int, end_i: int, ind: str, rem=None):
    text = lines[idx][len(ind):] if rem is None else rem
    kind = _block_header_kind(text)
    if kind:
        return range(idx + 1, _block_value_end(lines, idx, end_i, ind, kind))
    return _quoted_body_range(lines, idx, end_i, ind, rem=rem)


def _collect_image_drops(lines: list, idxs: list, end_i: int, ind: str) -> set:
    drop = set()
    for idx in idxs:
        drop.update(_block_body_range(lines, idx, end_i, ind))
    return drop


def _replace_image_occurrences(lines: list, img_idxs: list, ind: str, pgm_name: str, end_i: int = None) -> list:
    eff_end = len(lines) if end_i is None else end_i
    first = img_idxs[0]
    drop = set(img_idxs[1:]) | _collect_image_drops(lines, img_idxs, eff_end, ind)
    entry = f"{ind}image: {_format_yaml_image(pgm_name)}"
    return [entry if i == first else ln for i, ln in enumerate(lines) if i not in drop]


def _replace_prefix_image(lines: list, doc_i: int, prefix: str, tail_idxs: list, pgm_name: str, rem: str, end_i: int, sib_ind: str) -> list:
    drop = set(tail_idxs) | set(_block_body_range(lines, doc_i, end_i, sib_ind, rem=rem))
    drop.update(_collect_image_drops(lines, tail_idxs, end_i, sib_ind))
    entry = f"{prefix}image: {_format_yaml_image(pgm_name)}"
    return [entry if i == doc_i else ln for i, ln in enumerate(lines) if i not in drop]


def _inline_scan_start(lines: list, doc_i: int, end_i: int, sib_ind: str, rem: str) -> int:
    kind = _block_header_kind(rem)
    if kind:
        return _block_value_end(lines, doc_i, end_i, sib_ind, kind)
    qbody = _quoted_body_range(lines, doc_i, end_i, sib_ind, rem=rem)
    return qbody.stop if qbody else doc_i + 1


def _replace_inline_image_lines(lines: list, doc_i: int, end_i: int, pgm_name: str) -> list:
    prefix, rem = _strip_inline_doc_prefix(lines[doc_i])
    sib_ind = _inline_base_indent(lines, doc_i, end_i)
    scan_start = _inline_scan_start(lines, doc_i, end_i, sib_ind, rem)
    tail_idxs = _find_image_line_idxs(lines, sib_ind, scan_start, end_i)
    if _is_image_line(rem, ""):
        return _replace_prefix_image(lines, doc_i, prefix, tail_idxs, pgm_name, rem, end_i, sib_ind)
    if tail_idxs:
        return _replace_image_occurrences(lines, tail_idxs, sib_ind, pgm_name, end_i=end_i)
    return [*lines[:scan_start], f"{sib_ind}image: {_format_yaml_image(pgm_name)}", *lines[scan_start:]]


def _replace_image_lines(lines: list, pgm_name: str) -> list:
    dir_i, doc_i, dk, body_i = _doc_body_idx(lines)
    if _doc_is_flow_mapping(lines, dk, body_i):
        return list(lines)
    end_i = _first_doc_end_idx(lines, doc_i, max(0, body_i))
    if dk == "inline" and doc_i >= 0:
        return _replace_inline_image_lines(lines, doc_i, end_i, pgm_name)
    ind = _doc_base_indent(lines)
    idxs = _find_image_line_idxs(lines, ind, body_i, end_i)
    if idxs:
        return _replace_image_occurrences(lines, idxs, ind, pgm_name, end_i=end_i)
    return _insert_image_by_doc(lines, pgm_name, dir_i, doc_i, dk, ind)


def _rm_tmp_quiet(path: str) -> None:
    import os
    try:
        if os.path.exists(path): os.remove(path)
    except OSError: pass


def _copy_raw_backup_to_mirror(maps_dir: str, mir: str, pgm_path: str) -> None:
    import os, shutil
    mir_raw, loc_raw = os.path.join(mir, "map.raw.pgm"), os.path.join(maps_dir, "map.raw.pgm")
    if not (os.path.isfile(mir_raw) or os.path.isfile(loc_raw)): return
    tmp = f"{mir_raw}.tmp.{os.getpid()}"
    try: shutil.copy2(loc_raw if os.path.isfile(loc_raw) else pgm_path, tmp); os.replace(tmp, mir_raw)
    finally: _rm_tmp_quiet(tmp)
