#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Run offline unit tests under coverage.py and emit POSIX-normalized Cobertura XML for SonarQube."""

import os
import shutil
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

import coverage

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
NEATO_DIR = os.path.dirname(TESTS_DIR)
APP_DIR = os.path.join(NEATO_DIR, "app")
XML_OUT = os.path.join(NEATO_DIR, "coverage.xml")
LCOV_OUT = os.path.join(NEATO_DIR, "lcov.info")
JS_TEST = os.path.join(TESTS_DIR, "test_ui_app.mjs")


def _ensure_paths():
    for path in (TESTS_DIR, APP_DIR):
        if path not in sys.path:
            sys.path.insert(0, path)


def _normalize_filename(raw_name: str, app_prefix: str) -> str:
    posix = raw_name.replace("\\", "/").lstrip("./")
    marker = "cordysweeps/app/"
    low = posix.lower()
    if marker in low:
        return posix[low.index(marker) + len(marker) :]
    if app_prefix and low.startswith(app_prefix):
        return posix[len(app_prefix) :].lstrip("/")
    return posix


def _set_sources(root: ET.Element, source_value: str):
    sources = root.find("sources")
    if sources is None:
        sources = ET.Element("sources")
        root.insert(0, sources)
    sources.clear()
    src_el = ET.SubElement(sources, "source")
    src_el.text = source_value


def _normalize_cobertura_xml(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    _set_sources(root, "cordysweeps/app")
    app_prefix = APP_DIR.replace("\\", "/").rstrip("/").lower() + "/"
    for cls in root.iter("class"):
        fname = cls.get("filename")
        if fname:
            cls.set("filename", _normalize_filename(fname, app_prefix))
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def _lcov_line_keep(line: str, keeping: bool, out: list) -> bool:
    if line.startswith("SF:"):
        matched = line.replace("\\", "/").endswith("cordysweeps/app/static/app.js")
        if matched:
            out.append("SF:cordysweeps/app/static/app.js")
        return matched
    if not keeping:
        return False
    out.append(line)
    return line != "end_of_record"


def _extract_app_js_lcov(lcov_text: str) -> str:
    keeping = False
    out = []
    for line in lcov_text.splitlines():
        keeping = _lcov_line_keep(line, keeping, out)
    return ("\n".join(out) + "\n") if out else ""


def _run_js_coverage() -> int:
    node = shutil.which("node")
    if not node:
        print("WARN: node not found; skipping app.js LCOV generation")
        return 0
    cmd = [node, "--test", "--experimental-test-coverage", "--test-reporter=lcov", JS_TEST]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    app_lcov = _extract_app_js_lcov(proc.stdout)
    if app_lcov:
        with open(LCOV_OUT, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(app_lcov)
    print(f"JS tests exit={proc.returncode}, lcov_bytes={len(app_lcov)}")
    return proc.returncode


def main() -> int:
    _ensure_paths()
    cov = coverage.Coverage(source=[APP_DIR], branch=True, data_file=None, omit=["*/__pycache__/*"])
    cov.start()
    try:
        suite = unittest.defaultTestLoader.discover(start_dir=TESTS_DIR, pattern="test_*.py")
        result = unittest.TextTestRunner(verbosity=1).run(suite)
    finally:
        cov.stop()
    cov.report(skip_empty=True, show_missing=False)
    cov.xml_report(outfile=XML_OUT)
    _normalize_cobertura_xml(XML_OUT)
    js_rc = _run_js_coverage()
    return 0 if (result.wasSuccessful() and js_rc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
