# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Ratcheting code quality gate for cordysweeps Python sources and tests."""

import ast
import os
import subprocess
import unittest

from _quality_helpers import find_js_cog_violations, find_semantic_naming_violations, py_cognitive_complexity

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NEATO_ROOT = os.path.join(REPO_ROOT, "cordysweeps")
APP_JS_PATH = os.path.join(NEATO_ROOT, "app", "static", "app.js")

# Temporary allowlist for monoliths slated for Phases 5-6. Shrinks to empty by Phase 7.
LEGACY_LINE_ALLOWLIST = set()

LEGACY_CC_ALLOWLIST = set()
LEGACY_COG_ALLOWLIST = set()

HARD_LINE_CAP = 1000
TARGET_LINE_CAP = 500
MAX_CC = 5
TARGET_CC = 5
MAX_COG = 5
MAX_JS_COG = 6


def _py_entry(dirpath: str, fn: str) -> tuple:
    full = os.path.join(dirpath, fn)
    return os.path.relpath(full, REPO_ROOT).replace("\\", "/"), full


def _dir_py_entries(dirpath: str, filenames: list) -> list:
    return [_py_entry(dirpath, fn) for fn in sorted(filenames) if fn.endswith(".py")]


def _iter_python_files():
    for dirpath, dirnames, filenames in os.walk(NEATO_ROOT):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        yield from _dir_py_entries(dirpath, filenames)


def _cyclomatic_complexity(node) -> int:
    score = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp)):
            score += 1
        elif isinstance(child, ast.BoolOp):
            score += len(child.values) - 1
        elif isinstance(child, ast.comprehension):
            score += 1 + len(child.ifs)
    return score


def _fn_cc_label(node):
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    cc = _cyclomatic_complexity(node)
    return f"{node.name}@L{node.lineno} (cc={cc})" if cc > MAX_CC else None


def _fn_cog_label(node):
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    cog = py_cognitive_complexity(node)
    return f"{node.name}@L{node.lineno} (cog={cog})" if cog > MAX_COG else None


def _find_cc_violations(path: str) -> list:
    with open(path, encoding="utf-8") as fp:
        tree = ast.parse(fp.read(), filename=path)
    return [lbl for node in ast.walk(tree) if (lbl := _fn_cc_label(node))]


def _find_cog_violations(path: str) -> list:
    with open(path, encoding="utf-8") as fp:
        tree = ast.parse(fp.read(), filename=path)
    return [lbl for node in ast.walk(tree) if (lbl := _fn_cog_label(node))]


def _find_version_assertions(path: str) -> list:
    hits = []
    with open(path, encoding="utf-8") as fp:
        for idx, line in enumerate(fp, 1):
            stripped = line.strip()
            if "assert" in stripped and ("0.0.1-alpha" in stripped or "version:" in stripped):
                hits.append(f"L{idx}: {stripped}")
    return hits


def _line_cap_for(rel: str) -> int:
    is_target = rel.startswith("cordysweeps/app/") or rel.startswith("cordysweeps/tests/")
    return TARGET_LINE_CAP if is_target else HARD_LINE_CAP


def _check_line_count(rel: str, full: str):
    if rel in LEGACY_LINE_ALLOWLIST:
        return None
    with open(full, encoding="utf-8") as fp:
        count = sum(1 for _ in fp)
    cap = _line_cap_for(rel)
    return f"{rel}: {count} lines (limit {cap})" if count > cap else None


def _is_checked_test_file(rel: str, full: str) -> bool:
    name = os.path.basename(full)
    return rel.startswith("cordysweeps/tests/") and name.startswith("test_") and name != "test_code_quality.py"


class CodeQualityGateTests(unittest.TestCase):
    def test_python_line_counts(self):
        violations = [msg for rel, full in _iter_python_files() if (msg := _check_line_count(rel, full))]
        self.assertEqual(violations, [], "Line-count violations:\n" + "\n".join(violations))

    def test_cyclomatic_complexity_under_limit(self):
        violations = []
        for rel, full in _iter_python_files():
            if rel in LEGACY_CC_ALLOWLIST:
                continue
            bad = _find_cc_violations(full)
            if bad:
                violations.append(f"{rel}: {', '.join(bad)}")
        self.assertEqual(violations, [], "Complexity violations (must be <= 5):\n" + "\n".join(violations))

    def test_python_cognitive_complexity_under_limit(self):
        violations = []
        for rel, full in _iter_python_files():
            if rel in LEGACY_COG_ALLOWLIST:
                continue
            bad = _find_cog_violations(full)
            if bad:
                violations.append(f"{rel}: {', '.join(bad)}")
        self.assertEqual(violations, [], f"Python cognitive complexity violations (must be <= {MAX_COG}):\n" + "\n".join(violations))

    def test_js_cognitive_complexity_under_limit(self):
        if not os.path.exists(APP_JS_PATH):
            self.skipTest("app.js not present")
        bad = find_js_cog_violations(APP_JS_PATH, MAX_JS_COG)
        self.assertEqual(bad, [], f"app.js cognitive complexity violations (must be <= {MAX_JS_COG}):\n" + "\n".join(bad))

    def test_no_version_assertions_in_tests(self):
        violations = [f"{rel}:{hit}" for rel, full in _iter_python_files() if _is_checked_test_file(rel, full) for hit in _find_version_assertions(full)]
        self.assertEqual(violations, [], "Version assertions found in tests:\n" + "\n".join(violations))

    def test_semantic_test_naming(self):
        violations = find_semantic_naming_violations(os.path.join(NEATO_ROOT, "tests"), REPO_ROOT)
        self.assertEqual(violations, [], "Sequential/non-semantic test names found:\n" + "\n".join(violations))

    def test_no_tracked_pyc_files(self):
        if not os.path.isdir(os.path.join(REPO_ROOT, ".git")):
            return
        proc = subprocess.run(
            ["git", "-C", REPO_ROOT, "ls-files", "*.pyc"],
            capture_output=True,
            text=True,
            check=False,
        )
        tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(tracked, [], f"Tracked .pyc files found: {tracked}")

    def test_nav2_bridge_bundle_in_sync(self):
        parts_dir = os.path.join(REPO_ROOT, "firmware", "esp32_bridge", "parts")
        out_path = os.path.join(REPO_ROOT, "firmware", "esp32_bridge", "cordysweeps_bridge.h")
        bundler = os.path.join(REPO_ROOT, "scripts", "bundle_cordysweeps_bridge.py")
        if not (os.path.isdir(parts_dir) and os.path.exists(out_path) and os.path.exists(bundler)):
            self.skipTest("nav2_bridge bundle files not present")
        import sys as _sys
        proc = subprocess.run(
            [_sys.executable, bundler, "--check", "--parts-dir", parts_dir, "--out", out_path],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
