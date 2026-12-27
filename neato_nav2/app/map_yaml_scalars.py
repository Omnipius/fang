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
_RADIX_PREFIXES = ("0x", "0o", "+0x", "-0x", "+0o", "-0o")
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
    if low.startswith(_RADIX_PREFIXES):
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
    if i + 1 < len(s) and s[i + 1] in ("\n", "\r"):
        return 3 if s[i + 1 : i + 3] == "\r\n" else 2
    return 0


def _expand_simple_or_raw_esc(s: str, i: int, out: list) -> int:
    skip = _eol_esc_step(s, i)
    if skip:
        return i + skip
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
