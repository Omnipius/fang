# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Portable cross-process advisory file lock using fcntl (POSIX) or msvcrt (Windows)."""

from contextlib import contextmanager
import os

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import msvcrt
except ImportError:
    msvcrt = None


def _ensure_lock_parent(lock_path: str) -> None:
    parent = os.path.dirname(lock_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _acquire_fd_lock(fp) -> None:
    if fcntl is not None:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        return
    if msvcrt is not None:
        fp.seek(0)
        msvcrt.locking(fp.fileno(), msvcrt.LK_LOCK, 1)


def _release_fd_lock(fp) -> None:
    if fcntl is not None:
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        return
    if msvcrt is not None:
        fp.seek(0)
        msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)


def _unlock_quiet(fp) -> None:
    try:
        _release_fd_lock(fp)
    except OSError:
        pass


def _ensure_lock_byte(fp) -> None:
    if fp.tell() == 0 and os.fstat(fp.fileno()).st_size == 0:
        fp.write(b"\0")
        fp.flush()


@contextmanager
def interprocess_file_lock(lock_path: str):
    """Hold an exclusive cross-process lock on ``lock_path`` for the wrapped block."""
    _ensure_lock_parent(lock_path)
    with open(lock_path, "a+b") as fp:
        _ensure_lock_byte(fp)
        _acquire_fd_lock(fp)
        try:
            yield
        finally:
            _unlock_quiet(fp)
