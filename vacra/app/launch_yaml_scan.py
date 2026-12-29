# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure linear-time YAML scalar/comment/quote lexing helpers."""

import re

_CRLF_SPLIT_RE = re.compile(r"\r\n|\n|\r|\u2028|\u2029|\x85")
_UNICODE_LINE_SEPS = ("\u2028", "\u2029", "\x85", "\x0b", "\x0c")
_FLOW_OPEN = frozenset(("[", "{"))
_FLOW_CLOSE = frozenset(("]", "}"))
_VALID_BLOCK_TAILS = frozenset(
    ("", "+", "-")
    + tuple(str(d) for d in range(1, 10))
    + tuple(f"{c}{d}" for c in "+-" for d in range(1, 10))
    + tuple(f"{d}{c}" for c in "+-" for d in range(1, 10))
)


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


def _strip_yaml_node_props(head: str) -> str:
    s = head.lstrip(" \t")
    while s[:1] in ("&", "!"):
        ws = next((i for i, ch in enumerate(s) if ch in (" ", "\t")), -1)
        if ws < 0:
            return ""
        s = s[ws:].lstrip(" \t")
    return s


def _scalar_comment_tail(val: str, had_ws: bool = False) -> str:
    clean = _strip_yaml_node_props(val)
    if clean[:1] in ('"', "'"):
        end = _find_quoted_val_end(clean)
        return clean[end:] if end >= 0 else ""
    return _unquoted_comment_tail(val, had_ws)


def _yaml_fn_tail(val: str) -> str:
    clean = _strip_yaml_node_props(val)
    if clean[:1] in ('"', "'"):
        return clean[_quoted_val_end(clean):]
    sep = _first_unicode_sep(val)
    return _unquoted_comment_tail(val[:sep], True) + val[sep:]


def _is_block_scalar_val(val: str) -> bool:
    head, _comment = _strip_unquoted_comment(val.lstrip(" \t"))
    clean = _strip_yaml_node_props(head)
    return clean[:1] in ("|", ">") and clean[1:].strip(" \t") in _VALID_BLOCK_TAILS


def _block_comment_tail(val: str, had_ws: bool) -> str:
    _head, comment = _strip_unquoted_comment(val.lstrip(" \t"))
    if not comment:
        return ""
    return comment if (comment[0] in (" ", "\t") or not had_ws) else " " + comment


def _is_comment_start(body: str, i: int) -> bool:
    return bool(body) and body[i] == "#" and (i == 0 or body[i - 1] in (" ", "\t"))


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


def _unquote_scalar_head(head: str) -> str:
    clean = _strip_yaml_node_props(head).rstrip(" \t")
    if clean[:1] in ('"', "'") and len(clean) >= 2 and clean[-1] == clean[0]:
        return clean[1:-1]
    return clean


def _skip_flow_quote(body: str, i: int) -> int:
    end = _find_quoted_val_end(body[i:])
    return len(body) if end < 0 else i + end


def _skip_ws_tabs(body: str, pos: int) -> int:
    while pos < len(body) and body[pos] in (" ", "\t"):
        pos += 1
    return pos


def _match_flow_key_at(body: str, i: int, key: str):
    if not body.startswith(key, i):
        return None
    key_end = i + len(key)
    if key_end < len(body) and body[key_end] not in (" ", "\t", ",", "}"):
        return None
    return (key_end, _skip_ws_tabs(body, key_end))


def _match_flow_yaml_fn_at(body: str, i: int):
    return _match_flow_key_at(body, i, "yaml_filename:")


def _stack_top_is_brace(stack: list) -> bool:
    return bool(stack) and stack[-1] == "{"


def _can_match_yaml_fn(st: dict, target_depth: int, require_params: bool) -> bool:
    if not st["after_delim"] or not _stack_top_is_brace(st["stack"]):
        return False
    want = st["params_depth"] if require_params else target_depth
    return want > 0 and len(st["stack"]) == want


def _consume_yaml_prop(body: str, i: int) -> int:
    n = len(body)
    while i < n and body[i] not in (" ", "\t", "{", "[", ",", "}", "]"):
        i += 1
    return i


def _try_flow_yaml_fn(body: str, i: int, st: dict, target_depth: int, require_params: bool):
    return _match_flow_yaml_fn_at(body, i) if _can_match_yaml_fn(st, target_depth, require_params) else None


def _consume_token_fallback(body: str, i: int, st: dict) -> int:
    if st["pending_params"] and body[i] in ("&", "!"):
        return _consume_yaml_prop(body, i)
    if body[i] not in (" ", "\t"):
        st["after_delim"], st["pending_params"] = False, False
    return i + 1


def _advance_non_yaml_token(body: str, i: int, st: dict) -> int:
    p_hit = _match_flow_key_at(body, i, "ros__parameters:") if st["after_delim"] else None
    if p_hit is not None:
        st["pending_params"], st["after_delim"] = True, False
        return p_hit[1]
    return _consume_token_fallback(body, i, st)


def _step_flow_token(body: str, i: int, st: dict, target_depth: int, require_params: bool):
    hit = _try_flow_yaml_fn(body, i, st, target_depth, require_params)
    if hit is not None:
        return len(body), hit
    return _advance_non_yaml_token(body, i, st), None


def _push_flow_open(ch: str, st: dict) -> None:
    st["stack"].append(ch)
    if ch == "{" and st["pending_params"]:
        st["params_depth"] = len(st["stack"])
    st["after_delim"], st["pending_params"] = (ch == "{"), False


def _pop_flow_close(st: dict) -> None:
    if st["stack"]:
        st["stack"].pop()
    if len(st["stack"]) < st["params_depth"]:
        st["params_depth"] = 0
    st["after_delim"], st["pending_params"] = False, False


def _apply_flow_brace(ch: str, st: dict) -> None:
    if ch in ("{", "["):
        _push_flow_open(ch, st)
        return
    _pop_flow_close(st)


def _step_flow_fn_scan(body: str, i: int, st: dict, target_depth: int, require_params: bool):
    ch = body[i]
    if ch in ('"', "'"):
        st["after_delim"], st["pending_params"] = False, False
        return _skip_flow_quote(body, i), None
    if _is_comment_start(body, i):
        return len(body), None
    if ch in ("{", "[", "}", "]"):
        _apply_flow_brace(ch, st)
        return i + 1, None
    if ch == ",":
        st["after_delim"], st["pending_params"] = True, False
        return i + 1, None
    return _step_flow_token(body, i, st, target_depth, require_params)


def find_flow_yaml_fn_span(body: str, start_depth: int = 0, target_depth: int = 1, require_params: bool = False):
    """Return (key_end, val_start) for yaml_filename inside a flow mapping, respecting nesting/quotes/comments."""
    st = {"stack": ["{"] * start_depth, "after_delim": start_depth > 0, "params_depth": 0, "pending_params": False}
    i, n = 0, len(body)
    while i < n:
        i, hit = _step_flow_fn_scan(body, i, st, target_depth, require_params)
        if hit is not None:
            return hit
    return None


def _is_doubled_sq(body: str, j: int, q: str) -> bool:
    return q == "'" and body[j] == "'" and j + 1 < len(body) and body[j + 1] == "'"


def _quote_step_linear(body: str, j: int, q: str) -> tuple:
    ch = body[j]
    if (q == '"' and ch == "\\") or _is_doubled_sq(body, j, q):
        return j + 2, False
    return (j + 1, True) if ch == q else (j + 1, False)


def _skip_quoted_linear(body: str, i: int, q: str) -> int:
    j, n = i + 1, len(body)
    while j < n:
        j, done = _quote_step_linear(body, j, q)
        if done:
            return j
    return n


def _is_params_flow_token(body: str, i: int, params_flow_at_fn) -> bool:
    if not body.startswith("ros__parameters:", i):
        return False
    prev = body[i - 1] if i > 0 else " "
    if prev.isalnum() or prev in ("_", "-"):
        return False
    return params_flow_at_fn(body[i:])


def _step_hdr_params_char(body: str, i: int, params_flow_at_fn) -> tuple:
    ch = body[i]
    if ch in ('"', "'"):
        return _skip_quoted_linear(body, i, ch), False
    if _is_comment_start(body, i):
        return len(body), False
    return i + 1, (ch == "r" and _is_params_flow_token(body, i, params_flow_at_fn))


def body_has_hdr_params_flow(body: str, params_flow_at_fn) -> bool:
    """Detect an unquoted, non-comment `ros__parameters: {` token in linear time."""
    i, n = 0, len(body)
    while i < n:
        i, found = _step_hdr_params_char(body, i, params_flow_at_fn)
        if found:
            return True
    return False
