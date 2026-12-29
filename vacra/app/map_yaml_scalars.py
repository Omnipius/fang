# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure linear-time YAML scalar quoting, unquoting, and escape helpers."""

import json
import re


_YAML_SPECIAL_CH = ("'", '"', "[", "]", "{", "}", ",", "\n", "\r", "\t")
_YAML_LEAD_CH = ("#", "&", "*", "!", "|", ">", "%", "@", "`", "-", "?")
_WS_HASH_RE = re.compile(r"\s#")
_HEX_DIGITS = set("0123456789abcdefABCDEF")
_YAML_TYPED_LITERALS = frozenset({
    "true", "false", "yes", "no", "on", "off", "y", "n",
    "null", "~", ".nan", ".inf", "+.inf", "-.inf",
})
_RADIX_PREFIXES = ("0x", "0o", "0b", "+0x", "-0x", "+0o", "-0o", "+0b", "-0b")
_SEXAGESIMAL_RE = re.compile(r"^[+-]?\d+(?::[0-5]?\d)+(?:\.\d+)?$")
_SIMPLE_YAML_ESCS = {
    "0": "\\u0000",
    "a": "\\u0007",
    "v": "\\u000b",
    "e": "\\u001b",
    "\t": "\\t",
    " ": " ",
    "/": "/",
    "N": "\\u0085",
    "_": "\\u00a0",
    "L": "\\u2028",
    "P": "\\u2029",
}


def _is_ctrl_or_sep(ch: str) -> bool:
    o = ord(ch)
    return o < 0x20 or (0x7F <= o <= 0x9F) or o in (0x2028, 0x2029)


def _escape_ctrl_char(ch: str) -> str:
    o = ord(ch)
    return f"\\u{o:04x}" if ((0x7F <= o <= 0x9F) or o in (0x2028, 0x2029)) else ch


def _bad_yaml_token(name: str) -> bool:
    return name.endswith(":") or ": " in name or bool(_WS_HASH_RE.search(name))


def _is_yaml_num_literal(name: str) -> bool:
    low = name.lower()
    if low.startswith(_RADIX_PREFIXES) or _SEXAGESIMAL_RE.match(low):
        return True
    try:
        float(name)
        return True
    except (ValueError, OverflowError):
        return False


def _is_yaml_typed_literal(name: str) -> bool:
    return name.lower() in _YAML_TYPED_LITERALS or _is_yaml_num_literal(name)


def _has_unsafe_yaml_text(name: str) -> bool:
    if not name or name != name.strip():
        return True
    return name in ("...", "---") or _bad_yaml_token(name) or _is_yaml_typed_literal(name)


def _needs_yaml_quote(name: str) -> bool:
    if _has_unsafe_yaml_text(name) or name[0] in _YAML_LEAD_CH:
        return True
    return any(ch in _YAML_SPECIAL_CH or _is_ctrl_or_sep(ch) for ch in name)


def _format_yaml_image(name: str) -> str:
    if not _needs_yaml_quote(name):
        return name
    raw = json.dumps(name, ensure_ascii=False)
    return "".join(_escape_ctrl_char(ch) for ch in raw)


def _all_hex(text: str) -> bool:
    return all(ch in _HEX_DIGITS for ch in text)


def _hex_esc_at(s: str, i: int) -> bool:
    return i + 3 < len(s) and s[i + 1] == "x" and _all_hex(s[i + 2 : i + 4])


def _unicode8_esc_at(s: str, i: int) -> bool:
    return i + 9 < len(s) and s[i + 1] == "U" and _all_hex(s[i + 2 : i + 10])


def _encode_codepoint(hex_str: str) -> str:
    cp = int(hex_str, 16)
    if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
        raise ValueError(f"Invalid Unicode escape: \\U{hex_str}")
    return json.dumps(chr(cp), ensure_ascii=False)[1:-1]


def _expand_esc_step(s: str, i: int, out: list) -> int:
    if s[i] == "\n":
        out.append("\\n")
        return i + 1
    if s[i] != "\\":
        out.append(s[i])
        return i + 1
    if _hex_esc_at(s, i):
        out.append(f"\\u00{s[i + 2 : i + 4]}")
        return i + 4
    if _unicode8_esc_at(s, i):
        out.append(_encode_codepoint(s[i + 2 : i + 10]))
        return i + 10
    return _expand_simple_or_raw_esc(s, i, out)


def _eol_esc_step(s: str, i: int) -> int:
    if i + 1 < len(s) and s[i + 1] in ("\n", "\r", "\u2028", "\u2029"):
        return 3 if s[i + 1 : i + 3] == "\r\n" else 2
    return 0


def _skip_ws_after(s: str, i: int) -> int:
    while i < len(s) and s[i] in (" ", "\t"):
        i += 1
    return i


def _expand_simple_or_raw_esc(s: str, i: int, out: list) -> int:
    skip = _eol_esc_step(s, i)
    if skip:
        return _skip_ws_after(s, i + skip)
    if i + 1 < len(s) and s[i + 1] in _SIMPLE_YAML_ESCS:
        out.append(_SIMPLE_YAML_ESCS[s[i + 1]])
        return i + 2
    nxt = s[i : i + 2]
    out.append(nxt)
    return i + len(nxt)


def _expand_yaml_escapes(s: str) -> str:
    out, i, n = [], 0, len(s)
    while i < n:
        i = _expand_esc_step(s, i, out)
    return "".join(out)


def _expand_yaml_hex(s: str) -> str:
    return _expand_yaml_escapes(s)


def _unescape_double(s: str) -> str:
    try:
        return json.loads(f'"{_expand_yaml_escapes(s)}"')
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


def _is_top_level_kv(line: str, base_indent: str = "") -> bool:
    if not line.startswith(base_indent):
        return False
    rest = line[len(base_indent):]
    return bool(rest) and not rest[0].isspace() and not rest.startswith("#") and ":" in rest


def _is_unclosed_quote(val: str, find_end) -> bool:
    q = val[:1]
    return q in ('"', "'") and find_end(val, q) < 0


def _line_opens_quote(ln: str, ind: str, split_kv, find_end) -> str:
    if not _is_top_level_kv(ln, ind):
        return ""
    from map_yaml_helpers import _strip_yaml_props
    kv = split_kv(ln[len(ind):])
    val = _strip_yaml_props(kv[1].lstrip()) if kv is not None else ""
    return val[0] if _is_unclosed_quote(val, find_end) else ""


def _line_closes_quote(ln: str, q: str, find_end) -> bool:
    return find_end(q + ln, q) >= 0


def _quote_mask_step(ln: str, open_q: str, ind: str, split_kv, find_end) -> tuple:
    if not open_q:
        return False, _line_opens_quote(ln, ind, split_kv, find_end)
    return True, ("" if _line_closes_quote(ln, open_q, find_end) else open_q)


def _multiline_quote_mask_core(lines: list, ind: str, split_kv, find_end) -> list:
    mask, open_q = [], ""
    for ln in lines:
        is_cont, open_q = _quote_mask_step(ln, open_q, ind, split_kv, find_end)
        mask.append(is_cont)
    return mask


def _quoted_body_range_core(lines: list, idx: int, end_i: int, ind: str, split_kv, find_end, rem=None):
    first = lines[idx] if rem is None else (ind + rem)
    open_q = _line_opens_quote(first, ind, split_kv, find_end)
    if not open_q:
        return ()
    cur = idx + 1
    while cur < end_i and open_q:
        _c, open_q = _quote_mask_step(lines[cur], open_q, ind, split_kv, find_end)
        cur += 1
    return range(idx + 1, cur)


def _has_unquoted_char(s: str, target: str) -> bool:
    in_tag, in_q, esc = False, "", False
    for i, ch in enumerate(s):
        if _outside_flow_atom(in_tag, in_q) and ch == target:
            return True
        in_tag, in_q, esc = _step_flow_state(s, i, in_tag, in_q, esc)
    return False


def _unclosed_flow_val(raw_val: str, strip_comment_fn, strip_props_fn=None):
    val = strip_comment_fn(raw_val)
    if strip_props_fn is not None:
        val = strip_props_fn(val)
    return val if (val.startswith("[") and not _has_unquoted_char(val, "]")) else None


def _norm_key(raw_key: str, unquote_key_fn, strip_props_fn=None) -> str:
    return unquote_key_fn(strip_props_fn(raw_key) if strip_props_fn is not None else raw_key)


def _is_prop_char(ch: str) -> bool:
    return not ch.isspace() and ch not in ",[]{}"


def _advance_prop_end(text: str, i: int) -> int:
    if text[i : i + 2] == "!<":
        end = text.find(">", i + 2)
        return (end + 1) if end >= 0 else len(text)
    j, n = i + 1, len(text)
    while j < n and _is_prop_char(text[j]):
        j += 1
    return j


def advance_flow_prop(text: str, i: int, at_start: bool) -> int:
    if not at_start or text[i] not in ("!", "&"):
        return -1
    return _advance_prop_end(text, i)


def skip_flow_atom(text: str, i: int, at_start: bool, adv_quote_fn):
    if at_start and text[i] in ("'", '"'):
        return adv_quote_fn(text, i), False, True, None
    prop_end = advance_flow_prop(text, i, at_start)
    if prop_end >= 0:
        return prop_end, True, False, None
    return None


def origin_flow_prefix(line: str, base_indent: str, is_top_fn, split_kv_fn, unquote_key_fn, strip_comment_fn, strip_props_fn=None):
    if not is_top_fn(line, base_indent):
        return None
    kv = split_kv_fn(line[len(base_indent):])
    if kv is None or _norm_key(kv[0], unquote_key_fn, strip_props_fn) != "origin":
        return None
    return _unclosed_flow_val(kv[1], strip_comment_fn, strip_props_fn)


def _safe_apply_origin(meta: dict, text: str, apply_origin_fn) -> None:
    try:
        apply_origin_fn(meta, text)
    except (ValueError, TypeError, OverflowError):
        return


def _is_key_colon(s: str, i: int) -> bool:
    return s[i] == ":" and (i + 1 == len(s) or s[i + 1].isspace())


def _outside_flow_atom(in_tag: bool, in_q: str) -> bool:
    return not in_tag and not in_q


def _has_unquoted_key_colon(s: str) -> bool:
    in_tag, in_q, esc = False, "", False
    for i in range(len(s)):
        if _outside_flow_atom(in_tag, in_q) and _is_key_colon(s, i):
            return True
        in_tag, in_q, esc = _step_flow_state(s, i, in_tag, in_q, esc)
    return False


def _ends_with_odd_bs(s: str) -> bool:
    n = 0
    for ch in reversed(s):
        if ch != "\\":
            break
        n += 1
    return (n % 2) == 1


def _join_escaped_nl(prev: str, nxt: str) -> str:
    return (prev[:-1] + "\n") if not nxt.strip() else (prev[:-1] + nxt.lstrip(" \t"))


def _is_closing_quote_only(nxt_s: str, open_q: str) -> bool:
    if not nxt_s.startswith(open_q):
        return False
    tail = nxt_s[1:].lstrip(" \t")
    return not tail or tail.startswith("#")


def _join_plain_cont(prev: str, nxt: str, open_q: str) -> str:
    nxt_s = nxt.lstrip(" \t")
    if prev.endswith("\n"):
        return prev + nxt_s
    return (prev.rstrip(" \t") + nxt_s) if _is_closing_quote_only(nxt_s, open_q) else (prev.rstrip(" \t") + " " + nxt_s)


def _join_quoted_cont(prev: str, nxt: str, open_q: str) -> str:
    if open_q == '"' and _ends_with_odd_bs(prev):
        return _join_escaped_nl(prev, nxt)
    if not nxt.strip():
        return prev.rstrip(" \t") + "\n"
    return _join_plain_cont(prev, nxt, open_q)


def _fold_quote_step(out: list, line: str, is_cont: bool, open_q: str, base_indent: str, split_kv, find_end) -> str:
    if is_cont and out:
        out[-1] = _join_quoted_cont(out[-1], line, open_q)
        return open_q
    out.append(line)
    return _line_opens_quote(line, base_indent, split_kv, find_end)


def fold_quoted_doc_lines(doc_lines: list, qmask: list, base_indent: str, split_kv, find_end) -> list:
    out, open_q = [], ""
    for line, is_cont in zip(doc_lines, qmask):
        open_q = _fold_quote_step(out, line, is_cont, open_q, base_indent, split_kv, find_end)
    return out


def _fold_flow_lines(lines: list, q: str) -> str:
    out = lines[0]
    for nxt in lines[1:]:
        out = _join_quoted_cont(out, nxt, q)
    return out


def fold_flow_scalar(raw_val: str, strip_props_fn) -> str:
    clean = strip_props_fn(raw_val).strip()
    if "\n" not in clean or clean[:1] not in ('"', "'"):
        return raw_val
    return _fold_flow_lines(clean.splitlines(), clean[0])


def _flow_line_starts_new_key(part: str, strip_props_fn) -> bool:
    check = strip_props_fn(part).strip() if strip_props_fn else part
    return (not check.startswith(("-", "[", "]", ","))) and _has_unquoted_key_colon(check)


def _step_in_quote(ch: str, in_tag: bool, in_q: str, esc: bool) -> tuple:
    if esc:
        return in_tag, in_q, False
    if in_q == '"' and ch == "\\":
        return in_tag, in_q, True
    return in_tag, ("" if ch == in_q else in_q), False


def _opens_flow_tag(s: str, i: int) -> bool:
    return s[i] == "<" and i > 0 and s[i - 1] == "!"


def _step_flow_state(s: str, i: int, in_tag: bool, in_q: str, esc: bool) -> tuple:
    ch = s[i]
    if in_q:
        return _step_in_quote(ch, in_tag, in_q, esc)
    if in_tag:
        return (ch != ">"), "", False
    return _opens_flow_tag(s, i), (ch if ch in ('"', "'") else ""), False


def _ends_in_flow_atom(s: str) -> bool:
    in_tag, in_q, esc = False, "", False
    for i in range(len(s)):
        in_tag, in_q, esc = _step_flow_state(s, i, in_tag, in_q, esc)
    return not _outside_flow_atom(in_tag, in_q)


def doc_is_flow_mapping_body(lines: list, body_i: int, strip_props_fn, first_line_fn) -> bool:
    idx = body_i
    while idx >= 0:
        rem = strip_props_fn(lines[idx])
        if rem:
            return rem.startswith("{")
        idx = first_line_fn(lines, idx + 1)
    return False


def split_flow_list_items(inner: str) -> list:
    parts, cur, in_tag, in_q, esc = [], [], False, "", False
    for i, ch in enumerate(inner):
        if ch == "," and _outside_flow_atom(in_tag, in_q):
            parts.append("".join(cur)); cur = []
            continue
        in_tag, in_q, esc = _step_flow_state(inner, i, in_tag, in_q, esc)
        cur.append(ch)
    parts.append("".join(cur))
    return parts


def _join_flow_origin_line(buf: str, line: str, in_atom: bool, strip_comment_fn) -> str:
    if in_atom:
        return f"{buf}\n{line}"
    part = strip_comment_fn(line).strip()
    return f"{buf} {part}" if part else ""


def _is_origin_new_key(line: str, in_atom: bool, strip_comment_fn, strip_props_fn) -> bool:
    return (not in_atom) and _flow_line_starts_new_key(strip_comment_fn(line).strip(), strip_props_fn)


def _apply_closed_origin_flow(meta: dict, joined: str, in_atom: bool, strip_comment_fn, apply_origin_fn) -> None:
    _safe_apply_origin(meta, strip_comment_fn(joined).strip() if in_atom else joined, apply_origin_fn)


def step_origin_flow(meta: dict, buf: str, line: str, strip_comment_fn, apply_origin_fn, strip_props_fn=None):
    in_atom = _ends_in_flow_atom(buf)
    if _is_origin_new_key(line, in_atom, strip_comment_fn, strip_props_fn):
        return None, False
    joined = _join_flow_origin_line(buf, line, in_atom, strip_comment_fn)
    if not joined:
        return buf, True
    if not _has_unquoted_char(joined, "]"):
        return joined, True
    _apply_closed_origin_flow(meta, joined, in_atom, strip_comment_fn, apply_origin_fn)
    return None, True


def step_origin_standalone_flow(meta: dict, s: str, strip_comment_fn, strip_props_fn, apply_origin_fn):
    clean = strip_props_fn(strip_comment_fn(s)).strip()
    if not _has_unquoted_char(clean, "]"):
        return clean, True
    _safe_apply_origin(meta, clean, apply_origin_fn)
    return None, True
