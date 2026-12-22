"""A worker that has loaded its modules before a job comes.

Most of a short job is the start of Python with numpy, scipy and torch. So the server keeps one worker ready that has done
that. It takes one job, does it and ends like any other worker, and only then the next one gets ready: every job still has a
process of its own that knows nothing of the one before, so its result is the same to the bit.
"""
import os
from pathlib import Path
import subprocess
import sys
import threading

IDLE = 900                                    # seconds that a ready worker waits before it gives the memory back
ROOM, PROMISE = 3, 8                          # GiB of RAM, and of RAM with page file, that have to be free for one


def wanted():
    """Off unless RUYI_MOTION_WARM is 1."""
    return os.environ.get("RUYI_MOTION_WARM") == "1"


def code_stamp(folder):
    """Changes with every file of the engine, also when an older one comes back, so that no worker goes on with what it was before."""
    rows = []
    for place in (Path(folder), *(Path(folder)/name for name in ("guide", "guide/examples", "guide/actions"))):
        try:
            with os.scandir(place) as entries:
                rows += [(place.name, e.name, e.stat().st_mtime_ns, e.stat().st_size) for e in entries if e.name.endswith((".py", ".json"))]
        except OSError:
            pass
    return hash(tuple(sorted(rows)))


class Ready:
    """The one worker that waits, seen from the server."""

    def __init__(self, script, environment, wanted=wanted):
        self.script, self.environment, self.wanted = str(script), environment, wanted
        self.lock, self.waiting, self.stamp, self.over, self.jobs = threading.Lock(), None, None, False, 0

    def prepare(self):
        """Start one unless there is one, a job runs or there is no room for it. Returns at once."""
        with self.lock:
            if self.over or self.jobs or self.waiting is not None and self.waiting.poll() is None or not self.wanted() or not _room():
                return
            try:
                self.stamp = code_stamp(Path(self.script).parent)
                self.waiting = subprocess.Popen(
                    [sys.executable, "-I", "-X", "utf8", self.script, "ready"], cwd=Path(self.script).parent, env=self.environment(),
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError:
                self.waiting = None               # Then the job starts its own, as before.

    def take(self, job):
        """Give the job to the worker that waits. None if there is none, then the caller starts one."""
        with self.lock:
            process, self.waiting = self.waiting, None
        if process is None:
            return None
        try:
            if process.poll() is not None or self.stamp != code_stamp(Path(self.script).parent):
                process.stdin.close()             # If it is still there it ends by itself.
                return None
            process.stdin.write((job+"\n").encode("ascii"))
            process.stdin.close()
        except OSError:
            return None
        return process

    def follow(self, process):
        """A job runs in this process. The next worker gets ready when it is done, so that it does not take the time of the job."""
        def wait():
            process.wait()
            with self.lock:
                self.jobs -= 1
            self.prepare()
        with self.lock:
            self.jobs += 1
        threading.Thread(target=wait, daemon=True).start()

    def close(self):
        """The server ends. The worker that waits goes with it, one that has a job finishes that."""
        with self.lock:
            process, self.waiting, self.over = self.waiting, None, True
        if process is not None:
            try:
                process.stdin.close()
            except OSError:
                pass


def _free():
    """GiB of RAM that are free, and on Windows also what the system still promises to anybody: RAM and page file, less what is taken."""
    import psutil
    ram = psutil.virtual_memory().available/1024**3
    if os.name != "nt":
        return ram, None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)]+[(name, ctypes.c_ulonglong) for name in (
            "ram", "free", "promise", "promised", "space", "left", "more")]
    status = Status(size=ctypes.sizeof(Status))
    return ram, status.promised/1024**3 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None


def _room():
    """Is there memory for a worker that only waits? It takes 0.6 GiB of RAM and 1 GiB of the promise, and jobs need the rest."""
    try:
        ram, promised = _free()
    except (ImportError, OSError, AttributeError):
        return False
    return ram > ROOM and (promised is None or promised > PROMISE)


def wait_for_job(home, valid):
    """The worker's side: load, and do the job whose name comes in. Without one it ends with the server or after a while."""
    try:
        from engine import light_package
        light_package()
        import motion_keys_solve
        import motion_quality                                # noqa: F401
        motion_keys_solve.skeleton(77)
    except Exception:
        # The job will say what is wrong. It starts the same way as any other.
        pass
    name, came = [], threading.Event()

    def listen():
        line = sys.stdin.buffer.readline(200).decode("ascii", "replace").strip()
        if not line:
            os._exit(0)                           # The server is gone, or does not need it any more.
        name.append(line)
        came.set()
    # Only now: on Windows a library that looks at stdin while it loads waits as long as another thread reads from it.
    threading.Thread(target=listen, daemon=True).start()
    if not came.wait(IDLE):
        os._exit(0)
    if not valid(name[0]):
        raise ValueError("job id")
    job = Path(home)/"jobs"/name[0]
    os.chdir(job)
    log, nothing = os.open(job/"log.txt", os.O_WRONLY | os.O_CREAT | os.O_APPEND), os.open(os.devnull, os.O_RDONLY)
    for old, streams in ((log, (1, 2)), (nothing, (0,))):
        for stream in streams:
            os.dup2(old, stream)
        os.close(old)
    return job
