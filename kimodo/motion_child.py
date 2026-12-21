"""Run an editor that cannot outlive its worker.

The project lanes are free again as soon as a worker dies. An editor left behind would go on writing
to the project next to the one that the following job starts.
"""
import contextlib
import os
import re
import subprocess
import time

PROJECT_ERRORS = "The project logged errors of its own while UE was open. The result is complete. See Saved/Logs."
_KILL_ON_CLOSE, _CHILDREN_LEAVE = 0x2000, 0x1000


def environment(**extra):
    """For editors that run the scripts of a project: no Python settings and no secrets of this process."""
    return {**{k: v for k, v in os.environ.items()
               if not k.upper().startswith(("PYTHON", "HF_", "HUGGINGFACE", "UE_PYTHON"))
               and not re.search("KEY|AUTH|PASSWORD|TOKEN|SECRET|CREDENTIAL", k.upper())}, **extra}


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


def _wait(process, timeout, progress):
    check = getattr(progress, "check_cancel", None)
    if check is None:
        return process.wait(timeout)
    end = time.monotonic()+timeout
    while True:
        check()
        try:
            return process.wait(max(0., min(.5, end-time.monotonic())))
        except subprocess.TimeoutExpired:
            if time.monotonic() >= end:
                raise subprocess.TimeoutExpired(process.args, timeout) from None


def run(command, *, timeout, shared_helpers=False, progress=None, **options):
    """subprocess.run(check=True). shared_helpers leaves services alone that other editors may use as well.

    With the progress of a job, its cancellation ends the process. Only for work that writes nothing outside the job.
    """
    with subprocess.Popen(command, **options) as process:
        with _bound(process, shared_helpers):
            try:
                code = _wait(process, timeout, progress)
            except BaseException:
                process.kill()
                raise
    if code:
        raise subprocess.CalledProcessError(code, command)
