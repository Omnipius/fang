# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Deterministic bundler for firmware/esp32_bridge/parts/*.h -> firmware/esp32_bridge/cordysweeps_bridge.h."""

import argparse
import hashlib
import os
import shutil
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_PARTS_DIR = os.path.join(REPO_ROOT, "firmware", "esp32_bridge", "parts")
DEFAULT_OUT_PATH = os.path.join(REPO_ROOT, "firmware", "esp32_bridge", "cordysweeps_bridge.h")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bundle(parts_dir: str) -> tuple:
    names = sorted(fn for fn in os.listdir(parts_dir) if fn.endswith(".h"))
    if not names:
        raise RuntimeError(f"No .h parts found in {parts_dir}")
    chunks = []
    for name in names:
        with open(os.path.join(parts_dir, name), "rb") as fp:
            chunks.append(fp.read())
    return b"".join(chunks), names


def _check_bundle(out_path: str, bundled: bytes, ha_copy: str) -> int:
    if not os.path.exists(out_path):
        print(f"MISSING: {out_path}", file=sys.stderr)
        return 1
    with open(out_path, "rb") as fp:
        existing = fp.read()
    h_exp, h_act = _sha256_bytes(bundled), _sha256_bytes(existing)
    if existing != bundled:
        print(f"MISMATCH: {out_path} ({h_act}) != parts ({h_exp})", file=sys.stderr)
        return 1
    if ha_copy and os.path.exists(ha_copy):
        with open(ha_copy, "rb") as fp:
            ha_bytes = fp.read()
        if ha_bytes != bundled:
            print(f"MISMATCH: HA copy {ha_copy} ({_sha256_bytes(ha_bytes)}) != parts ({h_exp})", file=sys.stderr)
            return 1
    print(f"OK: {out_path} matches parts (sha256={h_exp})")
    return 0


def _write_bundle(out_path: str, bundled: bytes, ha_copy: str) -> int:
    with open(out_path, "wb") as fp:
        fp.write(bundled)
    if ha_copy:
        shutil.copy2(out_path, ha_copy)
    print(f"WROTE: {out_path} ({len(bundled)} bytes, sha256={_sha256_bytes(bundled)})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Bundle firmware/esp32_bridge/parts/*.h into cordysweeps_bridge.h")
    ap.add_argument("--parts-dir", default=DEFAULT_PARTS_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT_PATH)
    ap.add_argument("--ha-copy", default="")
    ap.add_argument("--check", action="store_true", help="Verify output matches parts byte-for-byte")
    args = ap.parse_args(argv)
    bundled, names = build_bundle(args.parts_dir)
    print(f"Parts ({len(names)}): {', '.join(names)}")
    if args.check:
        return _check_bundle(args.out, bundled, args.ha_copy)
    return _write_bundle(args.out, bundled, args.ha_copy)


if __name__ == "__main__":
    raise SystemExit(main())
