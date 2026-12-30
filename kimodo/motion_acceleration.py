"""Optional, process-local Motion CUDA helper for independent whole-body checks.

The server owns the helper. CPU workers never import CUDA for a check. A request is just two
bounded float64 arrays on an authenticated local pipe. Responses are bounded JSON. No paths or
Python objects cross the pipe. A missed deadline, unavailable device or invalid result selects CPU.
"""
import contextlib
import json
import os
from pathlib import Path
import queue
import re
import secrets
import struct
import subprocess
import sys
import threading
import time

# Imported by the MCP host, before any numerical libraries.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import ruyi_compute as compute

ENV = "RUYI_MOTION_ACCELERATION"
_CHANNEL = "_RUYI_MOTION_PIPE"
_CHANNEL_RE = re.compile("[0-9a-f]{32}:[0-9a-f]{64}")
_ADDRESS = "\\\\.\\pipe\\ruyi-motion-"
_MAX_FRAMES, _STRIDE, _ANSWER = 512, 77*12*8, 2*1024*1024
_MAX_INPUT = 4+_MAX_FRAMES*_STRIDE
_READY = b"ready\n"
_PRESSURE = 1 << 31
_PRESSURE_ENV = "RUYI_MOTION_CUDA_SURFACE"


def policy():
    option = os.environ.get(ENV, "cpu").lower()
    return option if option in ("auto", "cuda") else "cpu"


def _room():
    free = compute.card_free_mib()
    return free is not None and free >= 1024+compute.setting("RUYI_GPU_RESERVE_MIB", 512, 65536)


def _can_start():
    # Loading the runtime consumes committed memory even on an otherwise idle GPU.
    from motion_cpu_slots import _available
    return _available() >= 4*1024**3 and _room() and compute.snapshot().get("state") == "idle"


def _eligible(operation, args):
    return (operation == "motion_keyframe" and not args.get("draft") and not args.get("base")
            or operation == "kimodo_review" and args.get("quick")
            or operation == "motion_analyze" and "interaction" in args)


def _possible(operation, args, mode):
    """Skip cold starts when the solver cannot submit the resulting body to this helper."""
    if not _eligible(operation, args):
        return False
    if operation != "motion_keyframe":
        return True
    if args.get("characterScale", 1.) != 1.:
        return False
    n = args.get("frames")
    poses = args.get("poses")
    if n is None and isinstance(poses, list) and poses and isinstance(poses[-1], dict):
        last = poses[-1].get("frame")
        if type(last) is int:
            n = last+1
    return type(n) is not int or (48 if mode == "auto" else 1) <= n <= _MAX_FRAMES


def _auto_room():
    """Keep 4 GiB free, 2 GiB for each requested CPU slot and 2 GiB for the cold helper."""
    from motion_cpu_slots import _available
    slots = os.environ.get("RUYI_MOTION_CPU_SLOTS")
    parallel = slots in ("2", "3", "4") and compute.setting("RUYI_MOTION_CPU_PARALLEL", 1, 1)
    return _available() >= (6+2*(int(slots) if parallel else 1))*1024**3


def _credentials(channel):
    if not _CHANNEL_RE.fullmatch(channel):
        raise ValueError("Missing local helper.")
    name, key = channel.split(":")
    return _ADDRESS+name, bytes.fromhex(key)


class Host:
    """One disposable service per enabled MCP host. Only CPU workers of that host receive the endpoint."""
    def __init__(self):
        self.channel = secrets.token_hex(16)+":"+secrets.token_hex(32)
        self.mode = policy()
        self.child = None
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.since = None
        self.closed = False
        if os.name != "nt" or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
            self.mode = "cpu"

    def worker(self):
        return {_CHANNEL: self.channel} if self.mode != "cpu" and not self.closed else {}

    def prepare(self, operation, args):
        if self.mode == "cpu" or not _possible(operation, args, self.mode):
            return
        with self.lock:
            if self.closed or self.child and self.child.poll() is None:
                return
            now = time.monotonic()
            if self.since and now-self.since < 15:
                return
            self.ready.clear()
            try:
                if self.child is not None:
                    with contextlib.suppress(OSError):
                        self.child.stdin.close()
                    self.child = None
                # A memory deferral is not a launch failure. Recheck on the next request.
                if self.mode == "auto" and not _auto_room():
                    return
                self.since = now
                if not _can_start():
                    return
                env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
                env.pop(_CHANNEL, None)
                child = subprocess.Popen([sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()), "serve"],
                                         cwd=Path(__file__).resolve().parent, env=env, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.child = child
                child.stdin.write(self.channel.encode("ascii")+b"\n")
                child.stdin.flush()
                def monitor():
                    try:
                        for line in child.stdout:
                            if line == _READY and self.child is child:
                                self.ready.set()
                    except (OSError, ValueError):
                        pass
                    finally:
                        if self.child is child:
                            self.ready.clear()
                        with contextlib.suppress(OSError):
                            child.stdout.close()
                threading.Thread(target=monitor, daemon=True).start()
            except (OSError, ValueError):
                self.ready.clear()

    def close(self):
        with self.lock:
            self.closed = True
            child, self.child = self.child, None
            self.ready.clear()
            if child is None:
                return
            with contextlib.suppress(OSError):
                child.stdin.close()
            try:
                child.wait(5)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    child.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    child.wait(2)


def _pack(job, *, pressure=False):
    from motion_selfclip import valid_job
    if not valid_job(job):
        raise ValueError("Unsupported body")
    t, x = job["turned"], job["xyz"]
    return struct.pack("<I", len(t) | (_PRESSURE if pressure else 0))+t.tobytes()+x.tobytes()


def _unpack(raw, *, pressure=False):
    import numpy as np
    from motion_selfclip import valid_job
    if not 4 < len(raw) <= _MAX_INPUT:
        raise ValueError("Bad batch length")
    n, = struct.unpack_from("<I", raw)
    surface = pressure and bool(n & _PRESSURE)
    if surface:
        n &= ~_PRESSURE
        if n < 48:
            raise ValueError("Bad surface dimensions")
    if not 1 <= n <= _MAX_FRAMES or len(raw) != 4+n*_STRIDE:
        raise ValueError("Bad batch dimensions")
    values = np.frombuffer(raw, dtype="<f8", offset=4).copy()
    job = dict(turned=values[:n*77*9].reshape(n, 77, 3, 3), xyz=values[n*77*9:].reshape(n, 77, 3))
    if not valid_job(job):
        raise ValueError("Bad batch data")
    if surface:
        job["surface"] = True
    return job


def _exchange(channel, payload, timeout, reply):
    """A short-lived thread bounds connection and handshake time as well as device time."""
    from multiprocessing.connection import Client
    address, auth = _credentials(channel)
    try:
        with Client(address, family="AF_PIPE", authkey=auth) as connection:
            connection.send_bytes(payload)
            result = json.loads(connection.recv_bytes(_ANSWER)) if connection.poll(timeout) else None
    except Exception:
        result = None
    reply.put_nowait(result)


def dispatch(channel, mode, stats, cancel=None, *, timeout=None, pressure=False):
    """Make a callback for this one CPU worker. Keep accounting outside the animation receipt."""
    from motion_selfclip import valid_rows
    def ask(job):
        n = len(job["turned"])
        def local(key):
            stats[key] = stats.get(key, 0)+1
            return None
        if mode not in ("auto", "cuda") or (mode == "auto" and n < 48):
            return local("small")
        if stats.get("timeouts", 0) or stats.get("unavailable", 0):
            return local("local")
        if not channel or not _CHANNEL_RE.fullmatch(channel):
            return local("unavailable")
        start = time.perf_counter()
        reply = queue.Queue(1)
        limit = timeout if timeout is not None else (5. if mode == "cuda" else min(2.5, .20+.007*n))
        payload = _pack(job, pressure=pressure)
        threading.Thread(target=_exchange, args=(channel, payload, limit, reply), daemon=True).start()
        deadline = start+limit
        try:
            while True:
                if cancel is not None:
                    cancel()
                remaining = deadline-time.perf_counter()
                if remaining <= 0:
                    return local("timeouts")
                try:
                    data = reply.get(timeout=min(remaining, .10))
                    break
                except queue.Empty:
                    pass
            if not isinstance(data, dict):
                return local("unavailable")
            if data.get("local"):
                return local("busy")
            rows = data.get("rows")
            if type(data.get("jobs")) is not int or not 1 <= data["jobs"] <= 4:
                return local("invalid")
            if pressure:
                import motion_surface_near
                result = motion_surface_near._unpack(rows, n)
                if data["jobs"] != 1 or result is None:
                    return local("invalid")
                stats["ties"] = stats.get("ties", 0)+rows["ties"]
                rows = result
            elif not valid_rows(rows, n):
                return local("invalid")
            stats["cudaCalls"] = stats.get("cudaCalls", 0)+1
            stats["cudaFrames"] = stats.get("cudaFrames", 0)+n
            stats["largestBatch"] = max(stats.get("largestBatch", 0), data["jobs"])
            return rows
        finally:
            stats["dispatchMs"] = round(stats.get("dispatchMs", 0.)+1000*(time.perf_counter()-start), 3)
    return ask


@contextlib.contextmanager
def checking(request, progress):
    opts = policy()
    channel = os.environ.pop(_CHANNEL, None)
    stats = {}
    if channel and opts != "cpu" and _possible(request["name"], request["args"], opts):
        import motion_selfclip
        sender = dispatch(channel, opts, stats, progress.check_cancel)
        early = None
        if request["name"] == "motion_keyframe" and os.environ.get("RUYI_MOTION_SELFCLIP_PREFETCH") == "1":
            import motion_rules
            if motion_rules.rule() >= 21:
                from motion_selfclip_prefetch import Prefetch
                def send(job, detail):
                    return dispatch(channel, opts, detail)(job)
                early = Prefetch(sender, send, stats, progress.check_cancel)
        surface = contextlib.nullcontext()
        if early and os.environ.get(_PRESSURE_ENV) == "1":
            detail = {}
            def pressure(job):
                if any(stats.get(k) for k in ("unavailable", "timeouts", "invalid", "busy")):
                    return None
                try:
                    return dispatch(channel, opts, detail, progress.check_cancel, pressure=True)(job)
                finally:
                    for key, value in detail.items():
                        stats["surface"+key[0].upper()+key[1:]] = value
            try:
                import motion_surface_near
                surface = motion_surface_near.routing(pressure)
            except ImportError:
                pass
        with motion_selfclip.backend(early or sender), surface:
            try:
                yield stats
            finally:
                if early is not None:
                    early.close()
    else:
        yield stats


def _answer(connection, rows=None, count=0):
    try:
        raw = (json.dumps(dict(rows=rows, jobs=count), allow_nan=False, separators=(",", ":")).encode()
               if rows is not None else b"")
        connection.send_bytes(raw if 0 < len(raw) <= _ANSWER else b'{"local":true}')
    except (EOFError, OSError, ValueError, TypeError):
        pass
    finally:
        with contextlib.suppress(OSError):
            connection.close()


def _intake(server, pending, stop, pressure=None):
    """Only accept one bounded request per client. Application data never go through pickle."""
    from multiprocessing import AuthenticationError
    while not stop.is_set():
        conn = None
        admitted = False
        try:
            conn = server.accept()
            if conn.poll(1.5):
                job = _unpack(conn.recv_bytes(_MAX_INPUT), pressure=os.environ.get(_PRESSURE_ENV) == "1")
                # A single producer owns set(). A waiting or active pressure job already
                # has this optional slot. Keep ordinary whole-body work out of its queue.
                if pressure is not None and job.get("surface"):
                    if pressure.is_set() or not pending.empty():
                        continue
                    pressure.set()
                    admitted = True
                pending.put_nowait((conn, job, time.monotonic()))
                conn = None
        except (AuthenticationError, EOFError, OSError, ValueError, queue.Full):
            if stop.is_set():
                return
        finally:
            if conn is not None:
                if admitted:
                    pressure.clear()
                _answer(conn)


def _watch(stop):
    # The parent's write handle is private and closes even on abrupt MCP exit.
    # A blocking CRT read on stdin can prevent extension DLLs initializing on Windows.
    import ctypes
    import msvcrt
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    waiting = ctypes.c_ulong()
    try:
        while not stop.wait(.3):
            if not ctypes.windll.kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(waiting), None) or waiting.value:
                return
    finally:
        stop.set()


def _batch(first, pending, *, frames=1744, jobs=4, delay=.004):
    group = [first]
    if first[1].get("surface"):
        return group, None
    size = len(first[1]["turned"])
    until = time.monotonic()+delay
    while len(group) < jobs:
        try:
            request = pending.get(timeout=max(0., until-time.monotonic()))
        except queue.Empty:
            break
        if request[1].get("surface"):
            return group, request
        size += len(request[1]["turned"])
        if size > frames:
            return group, request
        group.append(request)
    return group, None


def _reserved(call):
    lease = compute.Lease("motion")
    try:
        lease.acquire(timeout=.05)
        if _room():
            return call()
    except (OSError, ValueError, RuntimeError):
        pass
    finally:
        lease.release()


def _process(service, pending, stop, pressure=None):
    carry, idle = None, time.monotonic()
    while not stop.is_set():
        if carry is None:
            try:
                carry = pending.get(timeout=.5)
            except queue.Empty:
                if time.monotonic()-idle >= 120 or compute.snapshot().get("state") != "idle":
                    break
                continue
        group, carry = _batch(carry, pending)
        active = []
        for conn, job, at in group:
            if time.monotonic()-at > .5:
                _answer(conn)
            else:
                active.append((conn, job))
        if group[0][1].get("surface"):
            try:
                job = group[0][1]
                rows = [service.pressure(dict(turned=job["turned"], xyz=job["xyz"]), _reserved)] if active else []
            finally:
                if pressure is not None:
                    pressure.clear()
        else:
            rows = _reserved(lambda: service.compute([job for _, job in active])) if active else []
        for index, (conn, _) in enumerate(active):
            _answer(conn, rows[index] if rows else None, len(active))
        if service.error:
            break
        idle = time.monotonic()


def _serve():
    if os.name != "nt":
        return
    import ctypes
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    from multiprocessing.connection import Listener
    address, auth = _credentials(sys.stdin.buffer.readline(120).decode("ascii").strip())
    stop = threading.Event()
    threading.Thread(target=_watch, args=(stop,), daemon=True).start()
    from engine import light_package
    light_package()
    from motion_selfclip_cuda import Service
    service, pending = Service(memory_mib=128), queue.Queue(8)
    try:
        if stop.is_set() or not _can_start() or not _reserved(service.warm) or stop.is_set():
            return
        with Listener(address, family="AF_PIPE", authkey=auth) as server:
            pressure = threading.Event()
            threading.Thread(target=_intake, args=(server, pending, stop, pressure), daemon=True).start()
            sys.stdout.buffer.write(_READY)
            sys.stdout.buffer.flush()
            _process(service, pending, stop, pressure)
    finally:
        stop.set()
        service.close()


if __name__ == "__main__" and sys.argv[1:] == ["serve"]:
    _serve()
