# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure linear-time YAML section and scalar editing helpers for runtime Nav2 params."""

import json
import re

_CRLF_SPLIT_RE = re.compile(r"\r\n|\n|\r|\u2028|\u2029|\x85")
_UNICODE_LINE_SEPS = ("\u2028", "\u2029", "\x85", "\x0b", "\x0c")
_QUOTE_PREV_CH = frozenset((" ", "\t", "[", "{", ",", ":"))
_FLOW_OPEN = frozenset(("[", "{"))
_FLOW_CLOSE = frozenset(("]", "}"))
_YAML_FN_PAT = re.compile(r"^(\s*yaml_filename:(?=[ \t]|$))([ \t]*)")
_VALID_BLOCK_TAILS = frozenset(
    ("", "+", "-")
    + tuple(str(d) for d in range(1, 10))
    + tuple(f"{c}{d}" for c in "+-" for d in range(1, 10))
    + tuple(f"{d}{c}" for c in "+-" for d in range(1, 10))
)
_INIT_STATE = ("", -1, 0)


def _split_crlf_keepends(text: str) -> list:
    parts, pos = [], 0
    for m in _CRLF_SPLIT_RE.finditer(text):
        parts.append(text[pos : m.end()])
        pos = m.end()
    if pos < len(text):
        parts.append(text[pos:])
    return parts


def _split_line_eol(raw: str) -> tuple:
    if raw.endswith("\r\n"):
        return raw[:-2], "\r\n"
    if raw.endswith(("\n", "\r", "\u2028", "\u2029", "\x85")):
        return raw[:-1], raw[-1]
    return raw, ""


def _leading_indent(body: str) -> int:
    return len(body) - len(body.lstrip(" \t"))


def _is_blank_line(body: str) -> bool:
    return not body.strip(" \t")


def _is_doc_marker_line(ln: str) -> bool:
    body = _split_line_eol(ln)[0]
    return body in ("---", "...") or body.startswith(("--- ", "---\t", "... ", "...\t"))


def _is_top_level_key_line(ln: str) -> bool:
    return bool(ln.strip()) and not ln[0].isspace() and not ln.lstrip().startswith("#")


def _sec_header_match(ln: str, section: str) -> bool:
    return bool(re.match(rf"^{re.escape(section)}:(?=[ \t]|$)[ \t]*(?:#.*)?$", _split_line_eol(ln)[0]))


def _first_ws_hash(val: str) -> int:
    i, n = 1, len(val)
    while i < n:
        if val[i] == "#" and val[i - 1] in (" ", "\t"):
            return i
        i += 1
    return -1


def _strip_unquoted_comment(val: str) -> tuple:
    if val.startswith("#"):
        return "", val
    idx = _first_ws_hash(val)
    if idx < 0:
        return val, ""
    head = val[:idx].rstrip(" \t")
    return head, val[len(head):]


def _unquoted_comment_tail(val: str, had_ws: bool) -> str:
    if val.startswith("#"):
        return (" " + val) if had_ws else ""
    idx = _first_ws_hash(val)
    return "" if idx < 0 else val[len(val[:idx].rstrip(" \t")):]


def _is_escaped_quote_char(val: str, i: int, q: str) -> bool:
    return q == '"' and val[i] == "\\"


def _is_doubled_single(val: str, i: int, n: int, q: str) -> bool:
    return q == "'" and val[i] == "'" and i + 1 < n and val[i + 1] == "'"


def _quoted_step(val: str, i: int, n: int, q: str) -> tuple:
    if _is_escaped_quote_char(val, i, q) or _is_doubled_single(val, i, n, q):
        return i + 2, False
    return (i + 1, True) if val[i] == q else (i + 1, False)


def _find_quoted_val_end(val: str) -> int:
    q, i, n = val[0], 1, len(val)
    while i < n:
        i, done = _quoted_step(val, i, n, q)
        if done:
            return i
    return -1


def _quoted_val_end(val: str) -> int:
    end = _find_quoted_val_end(val)
    return end if end >= 0 else len(val)


def _find_closing_q(text: str, _q: str) -> int:
    return _find_quoted_val_end(text)


def _first_unicode_sep(val: str) -> int:
    idxs = [pos for sep in _UNICODE_LINE_SEPS if (pos := val.find(sep)) >= 0]
    return min(idxs) if idxs else len(val)


def _scalar_comment_tail(val: str, had_ws: bool = False) -> str:
    if val[:1] in ('"', "'"):
        end = _find_quoted_val_end(val)
        return val[end:] if end >= 0 else ""
    return _unquoted_comment_tail(val, had_ws)


def _yaml_fn_tail(val: str) -> str:
    if val[:1] in ('"', "'"):
        return val[_quoted_val_end(val):]
    return val[_first_unicode_sep(val):]


def _escape_json_yaml(yaml_path: str) -> str:
    from map_yaml_scalars import _escape_ctrl_char
    return "".join(_escape_ctrl_char(ch) for ch in json.dumps(yaml_path, ensure_ascii=False))


def _strip_yaml_node_props(head: str) -> str:
    s = head.lstrip(" \t")
    while s[:1] in ("&", "!"):
        ws = next((i for i, ch in enumerate(s) if ch in (" ", "\t")), -1)
        if ws < 0:
            return ""
        s = s[ws:].lstrip(" \t")
    return s


def _valid_block_header_tail(tail: str) -> bool:
    return tail.strip(" \t") in _VALID_BLOCK_TAILS


def _is_block_scalar_val(val: str) -> bool:
    head, _comment = _strip_unquoted_comment(val.lstrip(" \t"))
    clean = _strip_yaml_node_props(head)
    return clean[:1] in ("|", ">") and _valid_block_header_tail(clean[1:])


def _block_comment_tail(val: str, had_ws: bool) -> str:
    _head, comment = _strip_unquoted_comment(val.lstrip(" \t"))
    if not comment:
        return ""
    return comment if (comment[0] in (" ", "\t") or not had_ws) else " " + comment


def _is_block_cont_line(raw: str, key_indent: int) -> bool:
    if _is_doc_marker_line(raw):
        return False
    body = _split_line_eol(raw)[0]
    return _is_blank_line(body) or _leading_indent(body) > key_indent


def _consume_block_scalar(lines: list, start: int, key_indent: int) -> int:
    cur = start
    while cur < len(lines) and _is_block_cont_line(lines[cur], key_indent):
        cur += 1
    return cur - 1


def _can_open_quote(body: str, i: int) -> bool:
    return body[i] in ('"', "'") and (i == 0 or body[i - 1] in _QUOTE_PREV_CH)


def _is_comment_start(body: str, i: int) -> bool:
    return body[i] == "#" and (i == 0 or body[i - 1] in (" ", "\t"))


def _step_flow_char(ch: str, i: int, depth: int) -> tuple:
    if ch in _FLOW_OPEN:
        return i + 1, "", depth + 1
    delta = -1 if ch in _FLOW_CLOSE else 0
    return i + 1, "", max(0, depth + delta)


def _step_scan_quote(body: str, i: int, depth: int) -> tuple:
    end = _find_quoted_val_end(body[i:])
    return (len(body), body[i], depth) if end < 0 else (i + end, "", depth)


def _step_scan_char(body: str, i: int, depth: int) -> tuple:
    if _is_comment_start(body, i):
        return len(body), "", depth
    if _can_open_quote(body, i):
        return _step_scan_quote(body, i, depth)
    return _step_flow_char(body[i], i, depth)


def _scan_line_state(body: str, depth: int = 0) -> tuple:
    i, n = 0, len(body)
    while i < n:
        i, open_q, depth = _step_scan_char(body, i, depth)
        if open_q:
            return open_q, depth
    return "", depth


def _step_open_quote_rem(body: str, open_q: str, depth: int) -> tuple:
    from map_yaml_scalars import _line_closes_quote
    if not _line_closes_quote(body, open_q, _find_closing_q):
        return open_q, depth
    end = _find_quoted_val_end(open_q + body)
    rem = body[max(0, end - 1):] if end >= 0 else ""
    return _scan_line_state(rem, depth)


def _skip_block_line(lines: list, i: int, block_indent: int) -> int:
    if _is_doc_marker_line(lines[i]):
        return -1
    body = _split_line_eol(lines[i])[0]
    return block_indent if (_is_blank_line(body) or _leading_indent(body) > block_indent) else -1


def _strip_seq_markers(s: str) -> str:
    t = s.lstrip(" \t")
    while t.startswith(("- ", "-\t")):
        t = t[2:].lstrip(" \t")
    return t


def _is_plain_colon_at(s: str, i: int) -> bool:
    return s[i] == ":" and (i + 1 == len(s) or s[i + 1] in (" ", "\t"))


def _next_plain_colon_idx(s: str) -> int:
    for i in range(len(s)):
        if _is_comment_start(s, i):
            return -1
        if _is_plain_colon_at(s, i):
            return i
    return -1


def _after_quoted_val(s: str) -> str:
    end = _find_quoted_val_end(s)
    rest = s[end:].lstrip(" \t") if end >= 0 else ""
    return rest[1:] if rest.startswith(":") else ""


def _after_mapping_val(s: str) -> str:
    if s[:1] in ('"', "'"):
        return _after_quoted_val(s)
    idx = _next_plain_colon_idx(s)
    return s[idx + 1:] if idx >= 0 else ""


def _line_starts_block_scalar(body: str) -> int:
    stripped = _strip_seq_markers(body)
    val = _after_mapping_val(stripped)
    hit = _is_block_scalar_val(val) or (not val and _is_block_scalar_val(stripped))
    return _leading_indent(body) if hit else -1


def _yaml_fn_multiline_tail(lines: list, start: int, q: str) -> tuple:
    from map_yaml_scalars import _line_closes_quote
    cur = start
    while cur < len(lines) and not _is_doc_marker_line(lines[cur]):
        body, _eol = _split_line_eol(lines[cur])
        if _line_closes_quote(body, q, _find_closing_q):
            return cur, _closed_tail(body, q)
        cur += 1
    return cur - 1, ""


def _closed_tail(body: str, q: str) -> str:
    end = _find_quoted_val_end(q + body)
    return body[max(0, end - 1):] if end >= 0 else ""


def _replace_yaml_fn_multiline(lines: list, i: int, prefix: str, val: str, eol: str) -> None:
    last_i, tail = _yaml_fn_multiline_tail(lines, i + 1, val[0])
    end_eol = _split_line_eol(lines[last_i])[1] if last_i >= i else eol
    lines[i : last_i + 1] = [f"{prefix}{tail}{end_eol}"]


def _step_flow_line(body: str, open_q: str, depth: int) -> tuple:
    if open_q:
        return _step_open_quote_rem(body, open_q, depth)
    return _scan_line_state(body, depth)


def _flow_multiline_tail(lines: list, start: int, depth: int) -> int:
    cur, open_q = start, ""
    while cur < len(lines) and not _is_doc_marker_line(lines[cur]):
        open_q, depth = _step_flow_line(_split_line_eol(lines[cur])[0], open_q, depth)
        if not open_q and depth == 0:
            return cur
        cur += 1
    return cur - 1


def _replace_flow_multiline(lines: list, i: int, prefix: str, depth: int, eol: str) -> None:
    last_i = _flow_multiline_tail(lines, i + 1, depth)
    end_eol = _split_line_eol(lines[last_i])[1] if last_i >= i else eol
    lines[i : last_i + 1] = [f"{prefix}{end_eol}"]


def _flow_val_open_depth(val: str) -> int:
    s = val.lstrip(" \t")
    if s[:1] not in _FLOW_OPEN:
        return 0
    open_q, depth = _scan_line_state(s, 0)
    return 0 if open_q else depth


def _replace_block_multiline(lines: list, i: int, prefix: str, val: str, eol: str) -> None:
    last_i = _consume_block_scalar(lines, i + 1, _leading_indent(_split_line_eol(lines[i])[0]))
    end_eol = _split_line_eol(lines[last_i])[1] if last_i >= i else eol
    lines[i : last_i + 1] = [f"{prefix}{_block_comment_tail(val, False)}{end_eol}"]


def _is_unclosed_quoted_val(val: str) -> bool:
    return val[:1] in ('"', "'") and _find_quoted_val_end(val) < 0


def _replace_matched_value(lines: list, i: int, prefix: str, val: str, eol: str, is_fn: bool) -> None:
    if _is_unclosed_quoted_val(val):
        _replace_yaml_fn_multiline(lines, i, prefix, val, eol)
        return
    if _is_block_scalar_val(val):
        _replace_block_multiline(lines, i, prefix, val, eol)
        return
    depth = _flow_val_open_depth(val)
    if depth > 0:
        _replace_flow_multiline(lines, i, prefix, depth, eol)
        return
    tail = _yaml_fn_tail(val) if is_fn else _scalar_comment_tail(val, True)
    lines[i] = f"{prefix}{tail}{eol}"


def _match_key_prefix(body: str, pat, value_str: str):
    m = pat.match(body)
    if not m:
        return None
    ws = m.group(2) or " "
    return f"{m.group(1)}{ws}{value_str}", body[m.end():]


def _advance_non_match(body: str, flow_depth: int = 0) -> tuple:
    open_q, depth = _scan_line_state(body, flow_depth)
    block_ind = -1 if (open_q or depth > 0) else _line_starts_block_scalar(body)
    return open_q, block_ind, depth


def _step_open_state(lines: list, i: int, state: tuple, body: str):
    open_q, block_ind, depth = state
    if open_q:
        nq, nd = _step_open_quote_rem(body, open_q, depth)
        return (nq, -1, nd)
    if block_ind >= 0:
        nxt_b = _skip_block_line(lines, i, block_ind)
        return ("", nxt_b, depth) if nxt_b >= 0 else None
    if depth > 0:
        nq, nd = _scan_line_state(body, depth)
        return (nq, -1, nd)
    return None


def _match_cmp_ok(val: str, pred) -> bool:
    if pred is None:
        return True
    head, _comment = _strip_unquoted_comment(val.lstrip(" \t"))
    try:
        return bool(pred(float(head)))
    except (ValueError, OverflowError):
        return False


def _step_scalar_state(lines: list, i: int, state: tuple, pat, value_str: str, pred=None) -> tuple:
    if _is_doc_marker_line(lines[i]):
        return i + 1, _INIT_STATE
    body, eol = _split_line_eol(lines[i])
    cont = _step_open_state(lines, i, state, body)
    if cont is not None:
        return i + 1, cont
    hit = _match_key_prefix(body, pat, value_str)
    if hit is not None and _match_cmp_ok(hit[1], pred):
        _replace_matched_value(lines, i, hit[0], hit[1], eol, False)
        return i + 1, _INIT_STATE
    return i + 1, _advance_non_match(body, 0)


def _replace_yaml_scalar(text: str, key: str, value_str: str, pred=None) -> str:
    pat = re.compile(rf"^(\s*{re.escape(key)}:(?=[ \t]|$))([ \t]*)")
    lines, i, state = _split_crlf_keepends(text), 0, _INIT_STATE
    while i < len(lines):
        i, state = _step_scalar_state(lines, i, state, pat, value_str, pred)
    return "".join(lines)


def _replace_yaml_fn_line(lines: list, i: int, escaped: str) -> bool:
    body, eol = _split_line_eol(lines[i])
    hit = _match_key_prefix(body, _YAML_FN_PAT, escaped)
    if hit is None:
        return False
    _replace_matched_value(lines, i, hit[0], hit[1], eol, True)
    return True


def _step_section_state(lines: list, i: int, state: tuple, escaped: str) -> tuple:
    if _is_doc_marker_line(lines[i]):
        return True, _INIT_STATE
    body = _split_line_eol(lines[i])[0]
    cont = _step_open_state(lines, i, state, body)
    if cont is not None:
        return False, cont
    if _is_top_level_key_line(lines[i]) or _replace_yaml_fn_line(lines, i, escaped):
        return True, _INIT_STATE
    return False, _advance_non_match(body, 0)


def _replace_in_section(lines: list, start: int, escaped: str) -> None:
    i, state = start, _INIT_STATE
    while i < len(lines):
        done, state = _step_section_state(lines, i, state, escaped)
        if done:
            return
        i += 1


def _step_header_line(lines: list, i: int, state: tuple, section: str) -> tuple:
    ln = lines[i]
    if _is_doc_marker_line(ln):
        return False, _INIT_STATE
    body = _split_line_eol(ln)[0]
    cont = _step_open_state(lines, i, state, body)
    if cont is not None:
        return False, cont
    return (_sec_header_match(ln, section), _advance_non_match(body, 0))


def _find_section_header_idx(lines: list, section: str) -> int:
    state = _INIT_STATE
    for i in range(len(lines)):
        matched, state = _step_header_line(lines, i, state, section)
        if matched:
            return i
    return -1


def _replace_section_yaml_filename(text: str, section: str, yaml_path: str) -> str:
    lines = _split_crlf_keepends(text)
    idx = _find_section_header_idx(lines, section)
    if idx >= 0:
        _replace_in_section(lines, idx + 1, _escape_json_yaml(yaml_path))
    return "".join(lines)
