# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""SonarSource-spec Cognitive Complexity checkers for Python and JS quality gates."""

import ast
import re

JS_TOK_RE = re.compile(
    r"//[^\n]*|/\*[\s\S]*?\*/"
    r"|'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`"
    r"|\?\?|\?\.|&&|\|\||=>"
    r"|[A-Za-z_$][\w$]*"
    r"|[{}()\[\]?;:,=!<>&|+\-*/%^~]"
)
_JS_REGEX_PREV = frozenset({
    "(", "[", "{", ",", ";", ":", "=", "!", "?", "&", "|",
    "return", "typeof", "throw", "case", "in", "of", "=>",
    "==", "===", "!=", "!==", "+=", "-=", "&&", "||", "??",
})
_JS_CTRL_KW = frozenset({"if", "for", "while", "switch", "catch"})
_JS_BOOL_BREAK = frozenset({";", ",", "{", "}", ")", "]", "?", ":", "(", "["})
_PY_STMT_DISPATCH = {}


def _collect_bool_ops(node, ops: list) -> None:
    if not isinstance(node, ast.BoolOp):
        return
    for idx, val in enumerate(node.values):
        _collect_bool_ops(val, ops)
        if idx < len(node.values) - 1:
            ops.append(type(node.op))


def _bool_op_runs(node) -> int:
    ops = []
    _collect_bool_ops(node, ops)
    if not ops:
        return 0
    return 1 + sum(1 for i in range(1, len(ops)) if ops[i] is not ops[i - 1])


def _walk_bool_leaves(node, nesting: int) -> int:
    if isinstance(node, ast.BoolOp):
        return sum(_walk_bool_leaves(val, nesting) for val in node.values)
    return _score_py_expr(node, nesting)


def _score_py_expr(node, nesting: int) -> int:
    if isinstance(node, ast.BoolOp):
        return _bool_op_runs(node) + _walk_bool_leaves(node, nesting)
    if isinstance(node, ast.IfExp):
        return (
            1 + nesting
            + _score_py_expr(node.test, nesting)
            + _score_py_expr(node.body, nesting + 1)
            + _score_py_expr(node.orelse, nesting + 1)
        )
    if isinstance(node, ast.Lambda):
        return _score_py_expr(node.body, nesting + 1)
    return sum(_score_py_expr(child, nesting) for child in ast.iter_child_nodes(node))


def _score_py_if(node: ast.If, nesting: int) -> int:
    score = 1 + nesting + _score_py_expr(node.test, nesting) + _score_py_stmts(node.body, nesting + 1)
    orelse = node.orelse
    while len(orelse) == 1 and isinstance(orelse[0], ast.If):
        ei = orelse[0]
        score += 1 + _score_py_expr(ei.test, nesting) + _score_py_stmts(ei.body, nesting + 1)
        orelse = ei.orelse
    if orelse:
        score += 1 + _score_py_stmts(orelse, nesting + 1)
    return score


def _score_py_loop(node, nesting: int) -> int:
    hdr = node.test if isinstance(node, ast.While) else node.iter
    score = 1 + nesting + _score_py_expr(hdr, nesting) + _score_py_stmts(node.body, nesting + 1)
    if node.orelse:
        score += 1 + _score_py_stmts(node.orelse, nesting + 1)
    return score


def _score_py_try(node: ast.Try, nesting: int) -> int:
    score = _score_py_stmts(node.body, nesting)
    for handler in node.handlers:
        score += 1 + nesting + _score_py_stmts(handler.body, nesting + 1)
    if node.orelse:
        score += _score_py_stmts(node.orelse, nesting)
    if node.finalbody:
        score += _score_py_stmts(node.finalbody, nesting)
    return score


def _score_py_with(node, nesting: int) -> int:
    expr_sum = sum(_score_py_expr(item.context_expr, nesting) for item in node.items)
    return expr_sum + _score_py_stmts(node.body, nesting)


def _score_py_nested_fn(node, nesting: int) -> int:
    return _score_py_stmts(node.body, nesting + 1)


def _score_py_class(_node, _nesting: int) -> int:
    return 0


_PY_STMT_DISPATCH.update({
    ast.FunctionDef: _score_py_nested_fn,
    ast.AsyncFunctionDef: _score_py_nested_fn,
    ast.ClassDef: _score_py_class,
    ast.If: _score_py_if,
    ast.For: _score_py_loop,
    ast.AsyncFor: _score_py_loop,
    ast.While: _score_py_loop,
    ast.Try: _score_py_try,
    ast.With: _score_py_with,
    ast.AsyncWith: _score_py_with,
})


def _score_py_stmt(stmt, nesting: int) -> int:
    handler = _PY_STMT_DISPATCH.get(type(stmt))
    return handler(stmt, nesting) if handler is not None else _score_py_expr(stmt, nesting)


def _score_py_stmts(stmts: list, nesting: int) -> int:
    return sum(_score_py_stmt(stmt, nesting) for stmt in stmts)


def py_cognitive_complexity(fn_node) -> int:
    """Compute SonarSource-spec Cognitive Complexity for a Python function AST node."""
    return _score_py_stmts(fn_node.body, 0)


def _skip_js_regex_flags(src: str, idx: int) -> int:
    while idx < len(src) and src[idx].isalpha():
        idx += 1
    return idx


_REGEX_BRACKET_STATE = {"[": True, "]": False}


def _step_js_regex(src: str, idx: int, start: int, in_class: bool):
    ch = src[idx]
    if ch == "\\":
        return idx + 2, in_class, False
    if ch == "\n":
        return start + 1, False, True
    if ch == "/" and not in_class:
        return _skip_js_regex_flags(src, idx + 1), False, True
    return idx + 1, _REGEX_BRACKET_STATE.get(ch, in_class), False


def _skip_js_regex(src: str, start: int) -> int:
    idx = start + 1
    in_class = False
    while idx < len(src):
        idx, in_class, done = _step_js_regex(src, idx, start, in_class)
        if done:
            return idx
    return idx


def _is_js_regex_start(src: str, pos: int, prev_tok: str) -> bool:
    if src[pos] != "/" or pos + 1 >= len(src) or src[pos + 1] in ("/", "*"):
        return False
    return prev_tok == "" or prev_tok in _JS_REGEX_PREV


def _decode_js_match(src: str, pos: int, line: int, match):
    tok = match.group(0)
    end = match.end()
    next_line = line + src.count("\n", pos, end)
    if tok.startswith("//") or tok.startswith("/*"):
        return None, end, next_line
    kind = "STR" if tok[0] in "'\"`" else tok
    return (kind, line), end, next_line


def _consume_js_token(src: str, pos: int, line: int, prev_tok: str):
    if _is_js_regex_start(src, pos, prev_tok):
        end = _skip_js_regex(src, pos)
        return ("REG", line), end, line + src.count("\n", pos, end)
    match = JS_TOK_RE.match(src, pos)
    if not match:
        return None, pos + 1, line + int(src[pos] == "\n")
    return _decode_js_match(src, pos, line, match)


def _advance_ws(src: str, pos: int, line: int):
    while pos < len(src) and src[pos].isspace():
        line += int(src[pos] == "\n")
        pos += 1
    return pos, line


def _tokenize_js(src: str) -> list:
    tokens = []
    pos, line, prev_tok = 0, 1, ""
    while pos < len(src):
        pos, line = _advance_ws(src, pos, line)
        if pos >= len(src):
            break
        item, pos, line = _consume_js_token(src, pos, line, prev_tok)
        if item is not None:
            tokens.append(item)
            prev_tok = item[0]
    return tokens


def _brace_delta(val: str, open_ch: str, close_ch: str) -> int:
    if val == open_ch:
        return 1
    return -1 if val == close_ch else 0


def _find_matching(toks: list, idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for pos in range(idx, len(toks)):
        depth += _brace_delta(toks[pos][0], open_ch, close_ch)
        if depth == 0:
            return pos
    return len(toks) - 1


def _expr_tok_step(tok: str, nest: int, prev_bool):
    if tok in ("&&", "||"):
        return (1 if prev_bool != tok else 0), tok
    if tok == "?":
        return 1 + nest, None
    return 0, (None if tok in _JS_BOOL_BREAK else prev_bool)


def _score_js_expr(toks: list, start: int, end: int, nest: int) -> int:
    score, prev_bool = 0, None
    for idx in range(start, end):
        inc, prev_bool = _expr_tok_step(toks[idx][0], nest, prev_bool)
        score += inc
    return score


def _fn_body_after_parens(toks: list, paren_idx: int, end: int):
    if paren_idx >= end or toks[paren_idx][0] != "(":
        return None
    p_close = _find_matching(toks, paren_idx, "(", ")")
    if p_close + 1 >= end or toks[p_close + 1][0] != "{":
        return None
    return p_close + 2, _find_matching(toks, p_close + 1, "{", "}")


def _js_nested_fn_body(toks: list, idx: int, end: int):
    pos = idx + 1
    if pos < end and toks[pos][0] not in ("(", "{"):
        pos += 1
    return _fn_body_after_parens(toks, pos, end)


def _js_arrow_body(toks: list, idx: int, end: int):
    if idx + 1 >= end or toks[idx + 1][0] != "{":
        return None
    return idx + 2, _find_matching(toks, idx + 1, "{", "}")


def _release_single_line_stmts(st: dict, line: int) -> None:
    single = st["single"]
    while single and line > single[-1]:
        single.pop()
        st["nest"] -= 1


def _consume_opt_cond(toks: list, nxt: int, end: int, st: dict) -> int:
    if nxt < end and toks[nxt][0] == "(":
        p_close = _find_matching(toks, nxt, "(", ")")
        st["score"] += _score_js_expr(toks, nxt + 1, p_close, st["nest"])
        return p_close + 1
    return nxt


def _handle_js_else(toks: list, idx: int, end: int, st: dict) -> int:
    st["score"] += 1
    is_else_if = idx + 1 < end and toks[idx + 1][0] == "if"
    nxt = _consume_opt_cond(toks, idx + 2, end, st) if is_else_if else idx + 1
    st["pending_ctrl"] = True
    return nxt


def _handle_js_ctrl(toks: list, idx: int, end: int, st: dict) -> int:
    st["score"] += 1 + st["nest"]
    nxt = _consume_opt_cond(toks, idx + 1, end, st)
    st["pending_ctrl"] = True
    return nxt


def _handle_js_brace(tok: str, st: dict) -> None:
    if tok == "{":
        is_ctrl = 1 if st["pending_ctrl"] else 0
        st["braces"].append(is_ctrl)
        st["nest"] += is_ctrl
        st["pending_ctrl"] = False
        return
    if st["braces"]:
        st["nest"] -= st["braces"].pop()


def _handle_js_bool_or_ternary(tok: str, st: dict) -> bool:
    inc, prev = _expr_tok_step(tok, st["nest"], st["prev_bool"])
    st["score"] += inc
    st["prev_bool"] = prev
    return tok in ("&&", "||", "?")


def _step_js_fn_or_arrow(toks: list, idx: int, end: int, st: dict):
    tok = toks[idx][0]
    span = _js_nested_fn_body(toks, idx, end) if tok == "function" else (_js_arrow_body(toks, idx, end) if tok == "=>" else None)
    if span is None:
        return None
    st["score"] += _score_js_body(toks, span[0], span[1], st["nest"] + 1)
    return span[1] + 1


def _handle_single_stmt_mark(tok: str, line: int, st: dict) -> None:
    if st["pending_ctrl"]:
        st["pending_ctrl"] = False
        st["single"].append(line)
        st["nest"] += 1
    elif tok == ";" and st["single"]:
        st["single"].pop()
        st["nest"] -= 1


def _dispatch_js_ctrl_or_other(toks: list, idx: int, end: int, st: dict) -> int:
    tok, line = toks[idx]
    if tok == "else":
        return _handle_js_else(toks, idx, end, st)
    if tok in _JS_CTRL_KW:
        return _handle_js_ctrl(toks, idx, end, st)
    if tok in ("{", "}"):
        _handle_js_brace(tok, st)
    else:
        _handle_single_stmt_mark(tok, line, st)
    return idx + 1


def _dispatch_js_token(toks: list, idx: int, end: int, st: dict):
    if _handle_js_bool_or_ternary(toks[idx][0], st):
        return idx + 1
    after_nested = _step_js_fn_or_arrow(toks, idx, end, st)
    if after_nested is not None:
        return after_nested
    return _dispatch_js_ctrl_or_other(toks, idx, end, st)


def _score_js_body(toks: list, start: int, end: int, base_nest: int = 0) -> int:
    st = {"score": 0, "nest": base_nest, "braces": [], "single": [], "pending_ctrl": False, "prev_bool": None}
    idx = start
    while idx < end:
        _release_single_line_stmts(st, toks[idx][1])
        idx = _dispatch_js_token(toks, idx, end, st)
    return st["score"]


def _js_top_fn_span(toks: list, idx: int):
    if idx + 2 >= len(toks) or toks[idx][0] != "function":
        return None
    span = _fn_body_after_parens(toks, idx + 2, len(toks))
    if span is None:
        return None
    return toks[idx + 1][0], toks[idx][1], span[0], span[1]


def _maybe_record_js_fn(toks: list, idx: int, max_cog: int, bad: list):
    span = _js_top_fn_span(toks, idx)
    if span is None:
        return None
    name, line, b_start, b_end = span
    cog = _score_js_body(toks, b_start, b_end, 0)
    if cog > max_cog:
        bad.append(f"{name}@L{line} (cog={cog})")
    return b_end + 1


def find_js_cog_violations(path: str, max_cog: int) -> list:
    """Return formatted Cognitive Complexity violations for top-level named JS functions."""
    with open(path, encoding="utf-8") as fp:
        toks = _tokenize_js(fp.read())
    bad, depth, idx = [], 0, 0
    while idx < len(toks):
        nxt = _maybe_record_js_fn(toks, idx, max_cog, bad) if depth == 0 else None
        if nxt is not None:
            idx = nxt
            continue
        depth = max(0, depth + _brace_delta(toks[idx][0], "{", "}"))
        idx += 1
    return bad


_SEQ_NAME_RE = re.compile(
    r"(?:^|_)(?:wave|review|sprint|ticket|iter|pass_?\d+|pr_?\d+|v\d+|[shup]\d+)(?=_|$)",
    re.I,
)
_JS_TITLE_SEQ_RE = re.compile(r"\b(?:wave\b|review\b|sprint\b|ticket\b|v\d+\b)", re.I)


def _strip_allowed_words(name: str) -> str:
    for ok in ("preview", "Preview", "nav2", "Nav2", "vext", "Vext"):
        name = name.replace(ok, "")
    return name


def _check_ast_symbol(node, rel: str):
    import ast
    if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    return f"{rel}:{node.lineno} symbol {node.name}" if _SEQ_NAME_RE.search(_strip_allowed_words(node.name)) else None


def _py_name_violations(path: str, rel: str) -> list:
    import ast
    with open(path, encoding="utf-8-sig") as fp:
        tree = ast.parse(fp.read(), filename=path)
    return [msg for node in ast.walk(tree) if (msg := _check_ast_symbol(node, rel))]


def _js_title_violations(mjs_path: str, rel: str) -> list:
    out = []
    with open(mjs_path, encoding="utf-8-sig") as fp:
        for idx, line in enumerate(fp, 1):
            m = re.match(r"^\s*test\(\s*(['\"])(.+?)\1", line)
            if m and _JS_TITLE_SEQ_RE.search(_strip_allowed_words(m.group(2))):
                out.append(f"{rel}:{idx} title {m.group(2)!r}")
    return out


def _check_one_test_file(full: str, name: str, rel: str) -> list:
    import os
    out = [f"{rel}: filename"] if _SEQ_NAME_RE.search(_strip_allowed_words(os.path.splitext(name)[0])) else []
    if name.startswith("test_") and name.endswith(".py"):
        out.extend(_py_name_violations(full, rel))
    elif name.endswith(".mjs"):
        out.extend(_js_title_violations(full, rel))
    return out


def find_semantic_naming_violations(tests_dir: str, repo_root: str) -> list:
    """Reject sequential wave/review/version identifiers in test filenames, symbols, and JS titles."""
    import os
    bad = []
    for name in sorted(os.listdir(tests_dir)):
        full = os.path.join(tests_dir, name)
        if os.path.isfile(full) and name != "test_code_quality.py":
            bad.extend(_check_one_test_file(full, name, os.path.relpath(full, repo_root).replace("\\", "/")))
    return bad
