"""Non-blocking, process-owned locks for operations on local files."""

from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class LockBusyError(RuntimeError):
    """Another process owns the lock."""


@contextmanager
def exclusive_file_lock(path: Path) -> Iterator[None]:
    """Hold the lock until the context exits or the OS closes this process."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        )
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL

        # Exclusive sharing also rejects an open marker from an older release.
        # OPEN_ALWAYS reclaims stale markers; delete-on-close removes the marker
        # atomically when the owner exits, including abnormal termination.
        delete_access = 0x00010000
        open_always = 4
        delete_on_close = 0x04000000
        handle = kernel.CreateFileW(str(path), delete_access, 0, None, open_always, delete_on_close, None)
        if handle == wintypes.HANDLE(-1).value:
            error = ctypes.get_last_error()
            if error == 32:  # ERROR_SHARING_VIOLATION
                raise LockBusyError(str(path))
            raise ctypes.WinError(error)
        try:
            yield
        finally:
            kernel.CloseHandle(handle)
    else:
        import fcntl

        # On POSIX, retain the marker so all contenders lock the same inode.
        with path.open("a+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN}:
                    raise LockBusyError(str(path)) from exc
                raise
            yield
