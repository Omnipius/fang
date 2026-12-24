# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Ratcheting code quality gate for neato_nav2 Python sources and tests."""

import ast
import os
import subprocess
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NEATO_ROOT = os.path.join(REPO_ROOT, "neato_nav2")

# Temporary allowlist for monoliths slated for Phases 5-6. Shrinks to empty by Phase 7.
LEGACY_LINE_ALLOWLIST = set()

LEGACY_CC_ALLOWLIST = set()

HARD_LINE_CAP = 1000
TARGET_LINE_CAP = 500
MAX_CC = 10
TARGET_CC = 5


def _iter_python_files():
    for dirpath, dirnames, filenames in os.walk(NEATO_ROOT):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, REPO_ROOT).replace("\\", "/")
                yield rel, full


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


def _find_cc_violations(path: str) -> list:
    with open(path, encoding="utf-8") as fp:
        tree = ast.parse(fp.read(), filename=path)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            cc = _cyclomatic_complexity(node)
            if cc > MAX_CC:
                bad.append(f"{node.name}@L{node.lineno} (cc={cc})")
    return bad


def _find_version_assertions(path: str) -> list:
    hits = []
    with open(path, encoding="utf-8") as fp:
        for idx, line in enumerate(fp, 1):
            stripped = line.strip()
            if "assert" in stripped and ("0.0.1-alpha" in stripped or "version:" in stripped):
                hits.append(f"L{idx}: {stripped}")
    return hits


class CodeQualityGateTests(unittest.TestCase):
    def test_python_line_counts(self):
        violations = []
        for rel, full in _iter_python_files():
            if rel in LEGACY_LINE_ALLOWLIST:
                continue
            with open(full, encoding="utf-8") as fp:
                count = sum(1 for _ in fp)
            cap = TARGET_LINE_CAP if rel.startswith("neato_nav2/app/") or rel.startswith("neato_nav2/tests/") else HARD_LINE_CAP
            if count > cap:
                violations.append(f"{rel}: {count} lines (limit {cap})")
        self.assertEqual(violations, [], "Line-count violations:\n" + "\n".join(violations))

    def test_cyclomatic_complexity_under_limit(self):
        violations = []
        for rel, full in _iter_python_files():
            if rel in LEGACY_CC_ALLOWLIST:
                continue
            bad = _find_cc_violations(full)
            if bad:
                violations.append(f"{rel}: {', '.join(bad)}")
        self.assertEqual(violations, [], "Complexity violations (must be <= 10; target <= 5):\n" + "\n".join(violations))

    def test_no_version_assertions_in_tests(self):
        violations = []
        for rel, full in _iter_python_files():
            if rel.startswith("neato_nav2/tests/") and os.path.basename(full).startswith("test_"):
                if os.path.basename(full) == "test_code_quality.py":
                    continue
                for hit in _find_version_assertions(full):
                    violations.append(f"{rel}:{hit}")
        self.assertEqual(violations, [], "Version assertions found in tests:\n" + "\n".join(violations))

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
        parts_dir = os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge")
        out_path = os.path.join(REPO_ROOT, "config", "comp", "nav2_tcp_bridge.h")
        bundler = os.path.join(REPO_ROOT, "scripts", "bundle_nav2_bridge.py")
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
