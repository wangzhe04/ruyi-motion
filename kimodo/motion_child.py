"""Run an editor that cannot outlive its worker.

The project lanes are free again as soon as a worker dies. An editor left behind would go on writing
to the project next to the one that the following job starts.
"""
import contextlib
import os
import subprocess

_KILL_ON_CLOSE, _CHILDREN_LEAVE = 0x2000, 0x1000


@contextlib.contextmanager
def _bound(process, shared_helpers):
    """Windows ends a job object with its last handle, also when the owner crashes or is killed."""
    if os.name != "nt":
        yield
        return
    import ctypes
    from ctypes import wintypes

    class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("sets", ctypes.c_size_t * 2),
                    ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2),
                    ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    job = api.CreateJobObjectW(None, None)
    limits = Limits(flags=_KILL_ON_CLOSE | (_CHILDREN_LEAVE if shared_helpers else 0))
    # Without a job object the editor still runs as before.
    if job and api.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        api.AssignProcessToJobObject(job, int(process._handle))
    try:
        yield
    finally:
        if job:
            api.CloseHandle(job)


def run(command, *, timeout, shared_helpers=False, **options):
    """subprocess.run(check=True). shared_helpers leaves services alone that other editors may use as well."""
    with subprocess.Popen(command, **options) as process:
        with _bound(process, shared_helpers):
            try:
                code = process.wait(timeout)
            except BaseException:
                process.kill()
                raise
    if code:
        raise subprocess.CalledProcessError(code, command)
