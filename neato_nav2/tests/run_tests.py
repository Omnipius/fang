#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Run offline unit tests under coverage.py and emit POSIX-normalized Cobertura XML for SonarQube."""

import os
import sys
import unittest
import xml.etree.ElementTree as ET

import coverage

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
NEATO_DIR = os.path.dirname(TESTS_DIR)
APP_DIR = os.path.join(NEATO_DIR, "app")
XML_OUT = os.path.join(NEATO_DIR, "coverage.xml")


def _ensure_paths():
    for path in (TESTS_DIR, APP_DIR):
        if path not in sys.path:
            sys.path.insert(0, path)


def _normalize_filename(raw_name: str, app_prefix: str) -> str:
    posix = raw_name.replace("\\", "/").lstrip("./")
    marker = "neato_nav2/app/"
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
    _set_sources(root, "neato_nav2/app")
    app_prefix = APP_DIR.replace("\\", "/").rstrip("/").lower() + "/"
    for cls in root.iter("class"):
        fname = cls.get("filename")
        if fname:
            cls.set("filename", _normalize_filename(fname, app_prefix))
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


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
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
