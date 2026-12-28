# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared atomic file I/O and canonical directory-comparison helpers."""

import os
import shutil
import threading


def _samefile_if_exists(a: str, b: str):
    try:
        return os.path.samefile(a, b) if (os.path.exists(a) and os.path.exists(b)) else None
    except OSError:
        return None


def same_dir(a: str, b: str) -> bool:
    """Return True if two directory paths refer to the same location across case/symlinks."""
    if not a or not b:
        return False
    sf = _samefile_if_exists(a, b)
    if sf is not None:
        return sf
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def tmp_path_for(dst: str, suffix: str = "") -> str:
    """Build a PID+thread-unique temp path in the same directory as dst."""
    return f"{dst}.tmp.{os.getpid()}.{threading.get_ident()}{suffix}"


def rm_quiet(path: str) -> None:
    """Remove a file if present, ignoring OSError."""
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _fsync_quiet(fp) -> None:
    try:
        fp.flush()
        fd = fp.fileno()
        if isinstance(fd, int):
            os.fsync(fd)
    except (OSError, AttributeError, ValueError):
        pass


def atomic_write_text(path: str, text: str, encoding: str = "utf-8", newline: str = "\n") -> None:
    """Atomically write UTF-8 text to path with fsync and guaranteed temp-file cleanup."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = tmp_path_for(path)
    try:
        with open(tmp, "w", encoding=encoding, newline=newline) as fp:
            fp.write(text)
            _fsync_quiet(fp)
        os.replace(tmp, path)
    finally:
        rm_quiet(tmp)


def atomic_write_bytes(path: str, data: bytes) -> None:
    """Atomically write raw bytes to path with fsync and guaranteed temp-file cleanup."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = tmp_path_for(path)
    try:
        with open(tmp, "wb") as fp:
            fp.write(data)
            _fsync_quiet(fp)
        os.replace(tmp, path)
    finally:
        rm_quiet(tmp)


def atomic_copy_file(src: str, dst: str) -> None:
    """Atomically copy file bytes without copystat (safe on CIFS/NFS/FAT32 HA mounts)."""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    tmp = tmp_path_for(dst)
    try:
        with open(src, "rb") as sfp, open(tmp, "wb") as dfp:
            shutil.copyfileobj(sfp, dfp)
            _fsync_quiet(dfp)
        os.replace(tmp, dst)
    finally:
        rm_quiet(tmp)


def atomic_save_pgm(path: str, arr) -> None:
    """Atomically save a uint8 grayscale numpy array as a binary PGM via PIL."""
    from PIL import Image
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = tmp_path_for(path, ".pgm")
    try:
        with open(tmp, "wb") as fp:
            Image.fromarray(arr, mode="L").save(fp, format="PPM")
            _fsync_quiet(fp)
        os.replace(tmp, path)
    finally:
        rm_quiet(tmp)


def _restore_backup(dst_a: str, bak_a: str) -> None:
    if not bak_a:
        rm_quiet(dst_a)
        return
    try:
        os.replace(bak_a, dst_a)
    except OSError as exc:
        import logging
        logging.getLogger("web.atomic_io").warning("Failed to restore %s from %s: %s", dst_a, bak_a, exc)


def _copy_backup_fsync(src: str, dst: str) -> None:
    with open(src, "rb") as sfp, open(dst, "wb") as dfp:
        shutil.copyfileobj(sfp, dfp)
        _fsync_quiet(dfp)


def _backup_existing(dst_a: str) -> str:
    if not os.path.isfile(dst_a):
        return ""
    bak_a = tmp_path_for(dst_a, ".bak")
    try:
        os.link(dst_a, bak_a)
    except OSError:
        try:
            _copy_backup_fsync(dst_a, bak_a)
        except OSError:
            rm_quiet(bak_a)
            raise
    return bak_a


def replace_file_pair_with_rollback(tmp_a: str, tmp_b: str, dst_a: str, dst_b: str) -> None:
    """Atomically swap a pair of staged files while keeping dst_a live via hardlink/copy backup."""
    bak_a = _backup_existing(dst_a)
    try:
        os.replace(tmp_a, dst_a)
        os.replace(tmp_b, dst_b)
    except OSError:
        _restore_backup(dst_a, bak_a)
        raise
    else:
        if bak_a:
            rm_quiet(bak_a)


def atomic_copy_pair(src_a: str, src_b: str, dst_a: str, dst_b: str) -> None:
    """Copy a pair of files into place as a staged fsynced swap with same-FS rename rollback."""
    os.makedirs(os.path.dirname(dst_a) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(dst_b) or ".", exist_ok=True)
    tmp_a, tmp_b = tmp_path_for(dst_a), tmp_path_for(dst_b)
    try:
        with open(src_a, "rb") as sfa, open(tmp_a, "wb") as dfa:
            shutil.copyfileobj(sfa, dfa)
            _fsync_quiet(dfa)
        with open(src_b, "rb") as sfb, open(tmp_b, "wb") as dfb:
            shutil.copyfileobj(sfb, dfb)
            _fsync_quiet(dfb)
        replace_file_pair_with_rollback(tmp_a, tmp_b, dst_a, dst_b)
    finally:
        rm_quiet(tmp_a)
        rm_quiet(tmp_b)


def atomic_write_pgm_yaml_pair(pgm_path: str, img, yaml_path: str, yaml_text: str) -> None:
    """Stage and replace a PGM/YAML pair atomically, rolling back the PGM if YAML replace fails."""
    os.makedirs(os.path.dirname(pgm_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(yaml_path) or ".", exist_ok=True)
    tmp_p, tmp_y = tmp_path_for(pgm_path, ".pgm"), tmp_path_for(yaml_path)
    try:
        with open(tmp_p, "wb") as pfp:
            img.save(pfp, format="PPM")
            _fsync_quiet(pfp)
        with open(tmp_y, "w", encoding="utf-8", newline="\n") as yfp:
            yfp.write(yaml_text)
            _fsync_quiet(yfp)
        replace_file_pair_with_rollback(tmp_p, tmp_y, pgm_path, yaml_path)
    finally:
        rm_quiet(tmp_p)
        rm_quiet(tmp_y)
