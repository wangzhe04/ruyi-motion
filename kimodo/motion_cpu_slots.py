"""Optional Windows CPU concurrency behind the existing studio queue.

Each worker shares byte zero of cpu.lock, the same byte that Windows FileLock
takes exclusively. It owns one of bytes 1..4 and shares all slots beyond its
own limit. A lower limit therefore also binds later workers with a higher one.
No file content, process table or cleanup timeout determines ownership.
"""
import ctypes
import os
from pathlib import Path
import re

import ruyi_compute as compute

_MAX_SLOTS = 4
_GIB = 1 << 30


class _Range(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_size_t), ("other", ctypes.c_size_t), ("offset", ctypes.c_uint32),
                ("high", ctypes.c_uint32), ("event", ctypes.c_void_p)]


class _Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32), ("physical", ctypes.c_uint64),
                ("free", ctypes.c_uint64), ("commit", ctypes.c_uint64), ("available", ctypes.c_uint64),
                ("virtual", ctypes.c_uint64), ("remaining", ctypes.c_uint64), ("extended", ctypes.c_uint64)]


def _local(home):
    """Use the shared byte protocol only on a local fixed NTFS volume."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    root, kind = ctypes.create_unicode_buffer(32768), ctypes.create_unicode_buffer(64)
    if not kernel.GetVolumePathNameW(str(home), root, len(root)) or kernel.GetDriveTypeW(root) != 3:
        return False
    return bool(kernel.GetVolumeInformationW(root, None, 0, None, None, None, kind, len(kind)) and kind.value == "NTFS")


def _cores():
    """Inspect affinity before taking the queue registry lock."""
    import psutil
    try:
        return min(psutil.cpu_count(logical=False) or 0, len(psutil.Process().cpu_affinity()))
    except psutil.Error:
        return 0


def _available():
    """Check physical and commit headroom at admission, after any time in the queue."""
    state = _Memory(length=ctypes.sizeof(_Memory))
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(state)):
        return 0
    return min(state.free, state.available)


def _capacity(requested, cores, available):
    # Keep the existing 4 GiB margin and allow 2 GiB per admitted CPU process,
    # even if another process has only just acquired its slot and is still loading.
    return max(1, min(requested, cores//2, (available-4*_GIB)//(2*_GIB)))


def _eligible(request):
    operation, args = request.get("name"), request.get("args")
    if not isinstance(args, dict) or args.get("blender") or args.get("unreal") or "versions" in args:
        return False
    if any(k in args for k in ("output", "destination", "project")):
        return False
    return operation in ("motion_keyframe", "motion_analyze") or (operation == "kimodo_review" and args.get("quick") is True)


def candidate(home, request, progress):
    """Called before joining the queue. Unknown work and ordinary installations retain the old exclusive lock."""
    value = os.environ.get("RUYI_MOTION_CPU_SLOTS")
    if os.name != "nt" or value not in ("2", "3", "4") or not compute.setting("RUYI_MOTION_CPU_PARALLEL", 1, 1):
        return None
    if not _eligible(request) or not isinstance(getattr(progress, "job", None), Path):
        return None
    job = progress.job
    if not re.fullmatch("[0-9a-f]{32}", job.name) or job.parent != home/"jobs":
        return None
    try:
        if not _local(home) or job.resolve(strict=True) != home.resolve(strict=True)/"jobs"/job.name:
            return None
        # A duplicate launch for the very same job must wait even with a free slot.
        # Distinct jobs mapping to the same byte merely serialize.
        return _Admission(home/"cpu.lock", int(value), 16+(int(job.name, 16) % (1 << 62)), _cores())
    except (ImportError, OSError, RuntimeError):
        return None


def _take(fd, start, count=1, *, shared=False):
    import msvcrt
    lock = ctypes.WinDLL("kernel32", use_last_error=True).LockFileEx
    lock.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_Range)]
    at = _Range(offset=start & 0xffffffff, high=start >> 32)
    # FAIL_IMMEDIATELY, optionally EXCLUSIVE_LOCK. Never wait while the queue registry is held.
    if lock(msvcrt.get_osfhandle(fd), 1 if shared else 3, 0, count, 0, ctypes.byref(at)):
        return True
    error = ctypes.get_last_error()
    if error == 33:  # ERROR_LOCK_VIOLATION
        return False
    raise ctypes.WinError(error)


class _Admission:
    def __init__(self, path, limit, job, cores):
        self.path, self.limit, self.job, self.cores = path, limit, job, cores

    def acquire(self, locks):
        """True for a slot, False for contention, None for the existing exclusive path."""
        fd = None
        try:
            count = _capacity(self.limit, self.cores, _available())
            if count < 2:
                return None
            fd = compute._open(self.path, create=True)
            if not _take(fd, 0, shared=True) or not _take(fd, self.job):
                return False
            if count < _MAX_SLOTS and not _take(fd, count+1, _MAX_SLOTS-count, shared=True):
                return False
            if not any(_take(fd, k) for k in range(1, count+1)):
                return False
            locks.callback(os.close, fd)
            fd = None
            return True
        except InterruptedError:
            raise
        except OSError:
            return None
        finally:
            if fd is not None:
                os.close(fd)
