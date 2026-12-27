# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure YAML scalar, key, directive, indentation, and image-line helpers for map_yaml."""

import json
import re


_YAML_SPECIAL_CH = ("'", '"', "[", "]", "{", "}", ",", "\n", "\r", "\t")
_YAML_LEAD_CH = ("#", "&", "*", "!", "|", ">", "%", "@", "`", "-", "?")
_WS_HASH_RE = re.compile(r"\s#")
_YAML_SPLIT_RE = re.compile(r"\r\n|\n|\r")


def _split_yaml_lines(text: str) -> list:
    parts = _YAML_SPLIT_RE.split(text)
    return parts[:-1] if (text.endswith(("\n", "\r")) and parts and parts[-1] == "") else parts


def _is_ctrl_or_sep(ch: str) -> bool:
    o = ord(ch)
    return o < 0x20 or (0x7F <= o <= 0x9F) or o in (0x2028, 0x2029)


def _bad_yaml_token(name: str) -> bool:
    return name.endswith(":") or ": " in name or bool(_WS_HASH_RE.search(name))


def _has_unsafe_yaml_text(name: str) -> bool:
    if not name or name != name.strip():
        return True
    return name in ("...", "---") or _bad_yaml_token(name)


def _needs_yaml_quote(name: str) -> bool:
    if _has_unsafe_yaml_text(name) or name[0] in _YAML_LEAD_CH:
        return True
    return any(ch in _YAML_SPECIAL_CH or _is_ctrl_or_sep(ch) for ch in name)


def _format_yaml_image(name: str) -> str:
    if not _needs_yaml_quote(name):
        return name
    raw = json.dumps(name, ensure_ascii=False)
    return raw.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029").replace("\x85", "\\u0085")


_HEX_DIGITS = set("0123456789abcdefABCDEF")


def _hex_esc_at(s: str, i: int) -> bool:
    return i + 3 < len(s) and s[i + 1] == "x" and s[i + 2] in _HEX_DIGITS and s[i + 3] in _HEX_DIGITS


def _expand_hex_step(s: str, i: int, out: list) -> int:
    if s[i] != "\\":
        out.append(s[i])
        return i + 1
    if _hex_esc_at(s, i):
        out.append(f"\\u00{s[i + 2 : i + 4]}")
        return i + 4
    nxt = s[i : i + 2]
    out.append(nxt)
    return i + len(nxt)


def _expand_yaml_hex(s: str) -> str:
    out, i, n = [], 0, len(s)
    while i < n:
        i = _expand_hex_step(s, i, out)
    return "".join(out)


def _unescape_double(s: str) -> str:
    try:
        return json.loads(f'"{_expand_yaml_hex(s)}"')
    except (ValueError, TypeError):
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


def _is_block_header_val(rem: str) -> bool:
    if ":" not in rem:
        return False
    rhs = _strip_yaml_comment(rem.split(":", 1)[1]).strip()
    return not rhs or rhs[0] in ("|", ">")


def _inline_block_end(lines: list, doc_i: int, end_i: int) -> int:
    i = doc_i + 1
    while i < end_i and (not lines[i].strip() or lines[i][0] in (" ", "\t")):
        i += 1
    return i


def _inline_base_indent(lines: list, doc_i: int, end_i: int) -> str:
    _prefix, rem = _strip_inline_doc_prefix(lines[doc_i])
    if _is_block_header_val(rem):
        return ""
    key_ind = _inline_key_ind(lines[doc_i])
    siblings = list(filter(_is_noncomment_line, lines[doc_i + 1 : end_i]))
    if not siblings:
        return ""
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
    if dk == "flow":
        return True
    return body_i >= 0 and lines[body_i].lstrip().startswith("{")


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
    ch = text[i]
    if at_start and ch in ("'", '"'):
        end = _advance_flow_quote(text, i)
        out.append(text[i:end])
        return end, False, True
    if _is_comment_hash(text, i):
        nl = text.find("\n", i)
        return (len(text) if nl < 0 else nl), at_start, after_q
    out.append(ch)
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
    ch = text[i]
    if at_start and ch in ("'", '"'):
        return _advance_flow_quote(text, i), False, True, None
    ns, nq = _next_flow_flags(text, i, at_start, after_q)
    return i + 1, ns, nq, ch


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
    ch = inner[i]
    if at_start and ch in ("'", '"'):
        return _advance_flow_quote(inner, i), buf_start, depth, False, True
    depth += _depth_delta(ch)
    if depth == 0 and ch == ",":
        items.append(inner[buf_start:i])
        return i + 1, i + 1, depth, True, False
    ns, nq = _next_flow_flags(inner, i, at_start, after_q)
    return i + 1, buf_start, depth, ns, nq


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


def _is_top_level_kv(line: str, base_indent: str = "") -> bool:
    if not line.startswith(base_indent):
        return False
    rest = line[len(base_indent):]
    return bool(rest) and not rest[0].isspace() and not rest.startswith("#") and ":" in rest


def _is_image_line(ln: str, base_indent: str = "") -> bool:
    return _is_top_level_kv(ln, base_indent) and _unquote_key(ln.split(":", 1)[0]) == "image"


def _find_image_line_idxs(lines: list, ind: str, body_i: int, end_i: int) -> list:
    start = max(0, body_i)
    return [i for i in range(start, end_i) if _is_image_line(lines[i], ind)]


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


def _replace_image_occurrences(lines: list, img_idxs: list, ind: str, pgm_name: str) -> list:
    first, drop = img_idxs[0], set(img_idxs[1:])
    entry = f"{ind}image: {_format_yaml_image(pgm_name)}"
    return [entry if i == first else ln for i, ln in enumerate(lines) if i not in drop]


def _replace_prefix_image(lines: list, doc_i: int, prefix: str, tail_idxs: list, pgm_name: str) -> list:
    drop = set(tail_idxs)
    entry = f"{prefix}image: {_format_yaml_image(pgm_name)}"
    return [entry if i == doc_i else ln for i, ln in enumerate(lines) if i not in drop]


def _replace_inline_image_lines(lines: list, doc_i: int, end_i: int, pgm_name: str) -> list:
    prefix, rem = _strip_inline_doc_prefix(lines[doc_i])
    sib_ind = _inline_base_indent(lines, doc_i, end_i)
    scan_start = _inline_block_end(lines, doc_i, end_i) if _is_block_header_val(rem) else doc_i + 1
    tail_idxs = _find_image_line_idxs(lines, sib_ind, scan_start, end_i)
    if _is_image_line(rem, ""):
        return _replace_prefix_image(lines, doc_i, prefix, tail_idxs, pgm_name)
    if tail_idxs:
        return _replace_image_occurrences(lines, tail_idxs, sib_ind, pgm_name)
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
        return _replace_image_occurrences(lines, idxs, ind, pgm_name)
    return _insert_image_by_doc(lines, pgm_name, dir_i, doc_i, dk, ind)
