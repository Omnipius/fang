# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure linear-time YAML section and scalar editing helpers for runtime Nav2 params."""

import json
import re

from launch_yaml_scan import (
    _FLOW_CLOSE, _FLOW_OPEN, _after_mapping_val, _block_comment_tail,
    _find_closing_q, _find_quoted_val_end, _first_ws_hash, _is_blank_line,
    _is_block_scalar_val, _is_comment_start, _is_doc_marker_line,
    _is_top_level_key_line, _leading_indent, _scalar_comment_tail,
    _split_crlf_keepends, _split_line_eol, _strip_seq_markers,
    _strip_unquoted_comment, _strip_yaml_node_props, _unquote_scalar_head,
    _yaml_fn_tail, find_flow_yaml_fn_span,
)

_YAML_FN_PAT = re.compile(r"^(\s*yaml_filename:(?=[ \t]|$))([ \t]*)")
_INIT_STATE = ("", -1, 0)
_FLOW_ALLOW_PREV = frozenset((" ", "\t", "[", "{", ",", ":"))


def _sec_header_match(ln: str, section: str) -> bool:
    return bool(re.match(rf"^{re.escape(section)}:(?=[ \t]|$)[ \t]*(?:[&!][^ \t#]+[ \t]*)*(?:\{{.*|#.*)?$", _split_line_eol(ln)[0]))


def _escape_json_yaml(yaml_path: str) -> str:
    from map_yaml_scalars import _escape_ctrl_char
    return "".join(_escape_ctrl_char(ch) for ch in json.dumps(yaml_path, ensure_ascii=False))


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


def _step_flow_char(ch: str, i: int, depth: int) -> tuple:
    if ch in _FLOW_OPEN:
        return i + 1, "", depth + 1
    delta = -1 if ch in _FLOW_CLOSE else 0
    return i + 1, "", max(0, depth + delta)


def _step_scan_quote(body: str, i: int, depth: int) -> tuple:
    end = _find_quoted_val_end(body[i:])
    return (len(body), body[i], depth) if end < 0 else (i + end, "", depth)


def _can_scan_flow(ch: str, depth: int, allow_open: bool) -> bool:
    return depth > 0 or (allow_open and ch in _FLOW_OPEN)


def _step_scan_char(body: str, i: int, depth: int, allow_open: bool) -> tuple:
    if _is_comment_start(body, i):
        return len(body), "", depth
    if allow_open and body[i] in ('"', "'"):
        return _step_scan_quote(body, i, depth)
    if _can_scan_flow(body[i], depth, allow_open):
        return _step_flow_char(body[i], i, depth)
    return i + 1, "", depth


def _allow_flow_open_at(body: str, i: int) -> bool:
    return True if i == 0 else body[i - 1] in _FLOW_ALLOW_PREV


def _scan_line_state_raw(body: str, depth: int) -> tuple:
    i, n = 0, len(body)
    while i < n:
        i, open_q, depth = _step_scan_char(body, i, depth, _allow_flow_open_at(body, i))
        if open_q:
            return open_q, depth
    return "", depth


def _scan_value_start(val: str) -> tuple:
    clean = _strip_yaml_node_props(val.lstrip(" \t"))
    if clean[:1] not in ('"', "'", "[", "{"):
        return "", 0
    if clean[:1] in ('"', "'"):
        end = _find_quoted_val_end(clean)
        return (clean[0], 0) if end < 0 else ("", 0)
    return _scan_line_state_raw(clean, 0)


def _scan_block_line_state(body: str) -> tuple:
    stripped = _strip_seq_markers(body)
    if not stripped or _is_comment_start(stripped, 0):
        return "", 0
    val = _after_mapping_val(stripped)
    return _scan_value_start(val if val else stripped)


def _scan_line_state(body: str, depth: int = 0) -> tuple:
    return _scan_block_line_state(body) if depth == 0 else _scan_line_state_raw(body, depth)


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


def _line_starts_block_scalar(body: str) -> int:
    stripped = _strip_seq_markers(body)
    val = _after_mapping_val(stripped)
    if _is_block_scalar_val(val):
        return len(body) - len(stripped)
    return _leading_indent(body) if (not val and _is_block_scalar_val(stripped)) else -1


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


def _replace_yaml_fn_multiline(lines: list, i: int, prefix: str, clean: str, eol: str) -> None:
    last_i, tail = _yaml_fn_multiline_tail(lines, i + 1, clean[0])
    end_eol = _split_line_eol(lines[last_i])[1] if last_i >= i else eol
    lines[i : last_i + 1] = [f"{prefix}{tail}{end_eol}"]


def _step_flow_line(body: str, open_q: str, depth: int) -> tuple:
    return _step_open_quote_rem(body, open_q, depth) if open_q else _scan_line_state(body, depth)


def _flow_multiline_tail(lines: list, start: int, open_q: str, depth: int) -> int:
    cur = start
    while cur < len(lines) and not _is_doc_marker_line(lines[cur]):
        open_q, depth = _step_flow_line(_split_line_eol(lines[cur])[0], open_q, depth)
        if not open_q and depth == 0:
            return cur
        cur += 1
    return cur - 1


def _replace_flow_multiline(lines: list, i: int, prefix: str, open_q: str, depth: int, eol: str) -> None:
    last_i = _flow_multiline_tail(lines, i + 1, open_q, depth)
    end_eol = _split_line_eol(lines[last_i])[1] if last_i >= i else eol
    lines[i : last_i + 1] = [f"{prefix}{end_eol}"]


def _flow_val_open(clean: str) -> tuple:
    return _scan_line_state_raw(clean, 0) if clean[:1] in _FLOW_OPEN else ("", 0)


def _replace_block_multiline(lines: list, i: int, prefix: str, val: str, eol: str) -> None:
    last_i = _consume_block_scalar(lines, i + 1, _leading_indent(_split_line_eol(lines[i])[0]))
    end_eol = _split_line_eol(lines[last_i])[1] if last_i >= i else eol
    lines[i : last_i + 1] = [f"{prefix}{_block_comment_tail(val, False)}{end_eol}"]


def _is_unclosed_quoted_val(clean: str) -> bool:
    return clean[:1] in ('"', "'") and _find_quoted_val_end(clean) < 0


def _is_empty_or_comment(val: str) -> bool:
    head, _comment = _strip_unquoted_comment(val.lstrip(" \t"))
    return not head.strip(" \t")


def _last_noncomment_cont_idx(lines: list, start: int, key_ind: int) -> int:
    cur, last_real = start, start - 1
    while cur < len(lines) and _is_block_cont_line(lines[cur], key_ind):
        body = _split_line_eol(lines[cur])[0]
        if not _is_blank_line(body) and not body.lstrip(" \t").startswith("#"):
            last_real = cur
        cur += 1
    return last_real


def _replace_next_line_scalar(lines: list, i: int, prefix: str, clean: str, eol: str) -> bool:
    if not _is_empty_or_comment(clean):
        return False
    last_i = _last_noncomment_cont_idx(lines, i + 1, _leading_indent(_split_line_eol(lines[i])[0]))
    if last_i < i + 1:
        return False
    end_eol = _split_line_eol(lines[last_i])[1]
    lines[i : last_i + 1] = [f"{prefix}{_block_comment_tail(clean, True)}{end_eol}"]
    return True


def _replace_multiline_value(lines: list, i: int, prefix: str, val: str, clean: str, eol: str) -> bool:
    if _is_unclosed_quoted_val(clean):
        _replace_yaml_fn_multiline(lines, i, prefix, clean, eol)
        return True
    if _is_block_scalar_val(val):
        _replace_block_multiline(lines, i, prefix, val, eol)
        return True
    open_q, depth = _flow_val_open(clean)
    if open_q or depth > 0:
        _replace_flow_multiline(lines, i, prefix, open_q, depth, eol)
        return True
    return _replace_next_line_scalar(lines, i, prefix, clean, eol)


def _replace_matched_value(lines: list, i: int, prefix: str, val: str, eol: str, is_fn: bool) -> None:
    clean = _strip_yaml_node_props(val.lstrip(" \t"))
    if _replace_multiline_value(lines, i, prefix, val, clean, eol):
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


def _peek_next_line_scalar_val(lines: list, i: int) -> str:
    key_ind = _leading_indent(_split_line_eol(lines[i])[0])
    cur = i + 1
    while cur < len(lines) and _is_block_cont_line(lines[cur], key_ind):
        body = _split_line_eol(lines[cur])[0]
        if not _is_blank_line(body) and not body.lstrip(" \t").startswith("#"):
            return _strip_unquoted_comment(body.lstrip(" \t"))[0]
        cur += 1
    return ""


def _effective_cmp_head(val: str, lines, i: int) -> str:
    head, _comment = _strip_unquoted_comment(val.lstrip(" \t"))
    clean = _strip_yaml_node_props(head)
    if not clean.strip(" \t") and lines is not None and i >= 0:
        return _peek_next_line_scalar_val(lines, i)
    return clean


def _match_cmp_ok(val: str, pred, lines=None, i: int = -1) -> bool:
    if pred is None:
        return True
    try:
        return bool(pred(float(_unquote_scalar_head(_effective_cmp_head(val, lines, i)))))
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
    if hit is not None and _match_cmp_ok(hit[1], pred, lines, i):
        _replace_matched_value(lines, i, hit[0], hit[1], eol, False)
        return i + 1, _INIT_STATE
    return i + 1, _advance_non_match(body, 0)


def _replace_yaml_scalar(text: str, key: str, value_str: str, pred=None) -> str:
    pat = re.compile(rf"^(\s*{re.escape(key)}:(?=[ \t]|$))([ \t]*)")
    lines, i, state = _split_crlf_keepends(text), 0, _INIT_STATE
    while i < len(lines):
        i, state = _step_scalar_state(lines, i, state, pat, value_str, pred)
    return "".join(lines)


def _flow_val_delim_end(rest: str, i: int):
    if rest[i] in (",", "}"):
        return i
    if _is_comment_start(rest, i):
        return len(rest[:i].rstrip(" \t"))
    return -1


def _flow_val_depth_delta(ch: str) -> int:
    if ch in _FLOW_OPEN:
        return 1
    return -1 if ch in _FLOW_CLOSE else 0


def _step_flow_val_char(rest: str, i: int, depth: int) -> tuple:
    if depth == 0 and (end_i := _flow_val_delim_end(rest, i)) >= 0:
        return end_i, depth, True
    if rest[i] in ('"', "'"):
        end = _find_quoted_val_end(rest[i:])
        return (len(rest), depth, True) if end < 0 else (i + end, depth, False)
    return i + 1, max(0, depth + _flow_val_depth_delta(rest[i])), False


def _scan_unquoted_flow_val_end(rest: str) -> int:
    i, depth, n = 0, 0, len(rest)
    while i < n:
        i, depth, done = _step_flow_val_char(rest, i, depth)
        if done:
            return i
    return n


def _flow_val_end(rest: str) -> int:
    clean = _strip_yaml_node_props(rest)
    if clean[:1] in ('"', "'"):
        end = _find_quoted_val_end(clean)
        return -1 if end < 0 else (len(rest) - len(clean) + end)
    return _scan_unquoted_flow_val_end(rest)


def _replace_flow_yaml_fn(lines: list, i: int, escaped: str, start_depth: int = 0, target_depth: int = 1, require_params: bool = False) -> bool:
    body, eol = _split_line_eol(lines[i])
    span = find_flow_yaml_fn_span(body, start_depth=start_depth, target_depth=target_depth, require_params=require_params)
    if span is None:
        return False
    key_end, val_start = span
    ws = body[key_end:val_start] or " "
    rest = body[val_start:]
    val_end = _flow_val_end(rest)
    if val_end < 0:
        clean = _strip_yaml_node_props(rest)
        last_i, tail = _yaml_fn_multiline_tail(lines, i + 1, clean[0])
        end_eol = _split_line_eol(lines[last_i])[1] if last_i >= i else eol
        lines[i : last_i + 1] = [f"{body[:key_end]}{ws}{escaped}{tail}{end_eol}"]
        return True
    lines[i] = f"{body[:key_end]}{ws}{escaped}{rest[val_end:]}{eol}"
    return True


def _replace_yaml_fn_line(lines: list, i: int, escaped: str) -> bool:
    body, eol = _split_line_eol(lines[i])
    hit = _match_key_prefix(body, _YAML_FN_PAT, escaped)
    if hit is None:
        return _replace_flow_yaml_fn(lines, i, escaped)
    _replace_matched_value(lines, i, hit[0], hit[1], eol, True)
    return True


def _params_flow_at(text: str) -> bool:
    return text.startswith("ros__parameters:") and _strip_yaml_node_props(text[len("ros__parameters:"):]).startswith("{")


def _body_opens_top_params_flow(body: str) -> bool:
    return _params_flow_at(body.lstrip(" \t"))


def _body_has_hdr_params_flow(body: str) -> bool:
    from launch_yaml_scan import body_has_hdr_params_flow
    return body_has_hdr_params_flow(body, _params_flow_at)


def _in_flow_key_mode(state: tuple, params_depth: int) -> bool:
    return params_depth > 0 and not state[0] and state[1] < 0 and state[2] >= params_depth


def _flow_key_replaced(lines: list, i: int, state: tuple, params_depth: int, escaped: str) -> bool:
    if _in_flow_key_mode(state, params_depth):
        return _replace_flow_yaml_fn(lines, i, escaped, start_depth=state[2], target_depth=params_depth)
    if not state[0] and state[1] < 0 and state[2] == 1:
        return _replace_flow_yaml_fn(lines, i, escaped, start_depth=1, target_depth=2, require_params=True)
    return False


def _section_line_done(lines: list, i: int, escaped: str) -> bool:
    return _is_top_level_key_line(lines[i]) or _replace_yaml_fn_line(lines, i, escaped)


def _opened_top_params(body: str, nxt_depth: int) -> int:
    return 1 if (nxt_depth == 1 and _body_opens_top_params_flow(body)) else 0


def _opened_nested_params(body: str, prev_depth: int, nxt_depth: int) -> int:
    return (prev_depth + 1) if (nxt_depth > prev_depth and _body_has_hdr_params_flow(body)) else 0


def _opened_params_depth(body: str, prev_depth: int, nxt_depth: int) -> int:
    return _opened_top_params(body, nxt_depth) if prev_depth == 0 else _opened_nested_params(body, prev_depth, nxt_depth)


def _next_params_depth(body: str, prev_depth: int, nxt: tuple, prev_params: int) -> int:
    if prev_params > 0:
        return prev_params if nxt[2] >= prev_params else 0
    return _opened_params_depth(body, prev_depth, nxt[2])


def _section_done_or_flow(lines: list, i: int, state: tuple, params_depth: int, escaped: str) -> bool:
    return _is_doc_marker_line(lines[i]) or _flow_key_replaced(lines, i, state, params_depth, escaped)


def _step_section_state(lines: list, i: int, state: tuple, params_depth: int, escaped: str) -> tuple:
    if _section_done_or_flow(lines, i, state, params_depth, escaped):
        return True, _INIT_STATE, 0
    body = _split_line_eol(lines[i])[0]
    cont = _step_open_state(lines, i, state, body)
    if cont is not None:
        return False, cont, _next_params_depth(body, state[2], cont, params_depth)
    if _section_line_done(lines, i, escaped):
        return True, _INIT_STATE, 0
    nxt = _advance_non_match(body, 0)
    return False, nxt, _next_params_depth(body, 0, nxt, 0)


def _replace_in_section(lines: list, start: int, escaped: str, init_state: tuple = _INIT_STATE, init_params: int = 0) -> None:
    i, state, params_depth = start, init_state, init_params
    while i < len(lines):
        done, state, params_depth = _step_section_state(lines, i, state, params_depth, escaped)
        if done:
            return
        i += 1


def _section_init_from_header(header_line: str) -> tuple:
    body = _split_line_eol(header_line)[0]
    st = _advance_non_match(body, 0)
    p_depth = 2 if (st[2] >= 2 and _body_has_hdr_params_flow(body)) else 0
    return st, p_depth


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
    lines, escaped = _split_crlf_keepends(text), _escape_json_yaml(yaml_path)
    idx = _find_section_header_idx(lines, section)
    if idx >= 0 and not _replace_flow_yaml_fn(lines, idx, escaped, start_depth=0, target_depth=2, require_params=True):
        init_st, init_p = _section_init_from_header(lines[idx])
        _replace_in_section(lines, idx + 1, escaped, init_state=init_st, init_params=init_p)
    return "".join(lines)
