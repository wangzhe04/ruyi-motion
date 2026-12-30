"""Opt-in placement for a busy Windows CPU worker. Never change process affinity or priority."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import math
import os
import struct
import threading
import time

from motion_cpu_slots import _eligible

_INTERVAL = .4
_RECHECK = .8
_WORKER = ContextVar("motion_cpu_placement", default=None)


def _choose(topology, load, *, starved=False):
    """Select at most one available hardware thread per quiet fast core, with room for foreground work."""
    if len(topology) != len(load) or {r[1] for r in topology} != set(range(len(load))):
        return ()
    if not all(0 <= value <= 100 for value in load):
        return ()
    classes = {r[3] for r in topology}
    if len(classes) != 2:
        return ()
    fast, slow = {}, []
    for key, index, core, level, flags in topology:
        if flags & ~1:                             # allocated, real-time or unrecognized CPU set flags
            return ()
        if level == min(classes):
            if not flags & 1:
                slow.append(load[index])
        else:
            fast.setdefault(core, []).append((bool(flags & 1), load[index], key))
    if not slow:
        # A park flag need not agree with a sampled load. Only consider this case
        # if this very thread observed contention while running in that group.
        parked = [load[row[1]] for row in topology if row[3] == min(classes)]
        if not starved or len(parked) < 2 or min(parked) < 90:
            return ()
    elif sum(slow)/len(slow) < 75:
        return ()
    quiet = []
    for group in fast.values():
        parked, _, key = min(group)
        busy = max(item[1] for item in group)
        if not parked and busy <= 35:
            quiet.append((busy, key))
    # Leave at least two fast physical cores outside this pool, including at least one idle core.
    count = min(4, len(fast)-2, len(quiet)-1)
    return tuple(sorted(key for _, key in sorted(quiet)[:count])) if count >= 2 else ()


class _Group(ctypes.Structure):
    _fields_ = [("mask", ctypes.c_size_t), ("group", ctypes.c_ushort), ("reserved", ctypes.c_ushort * 3)]


class _Windows:
    """Pseudo-handles always refer to this process and the calling thread."""
    process, thread = ctypes.c_void_p(-1), ctypes.c_void_p(-2)

    def __init__(self):
        import psutil
        self.usage = psutil.cpu_percent
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.set_thread = self.kernel.SetThreadSelectedCpuSets
        self.processor = self.kernel.GetCurrentProcessorNumber

    def _sets(self, function, handle):
        count = ctypes.c_ulong()
        ids = (ctypes.c_ulong * 64)()
        if not function(handle, ids, len(ids), ctypes.byref(count)) or count.value > len(ids):
            raise ctypes.WinError(ctypes.get_last_error())
        return tuple(sorted(ids[:count.value]))

    def selected(self):
        return self._sets(self.kernel.GetThreadSelectedCpuSets, self.thread)

    def topology(self):
        """Decline manual masks, assigned CPU sets, other processor groups and unknown layouts."""
        if self._sets(self.kernel.GetProcessDefaultCpuSets, self.process):
            return ()
        process, system, thread = ctypes.c_size_t(), ctypes.c_size_t(), _Group()
        if (not self.kernel.GetProcessAffinityMask(self.process, ctypes.byref(process), ctypes.byref(system))
                or not self.kernel.GetThreadGroupAffinity(self.thread, ctypes.byref(thread))
                or thread.group or process.value != system.value or thread.mask != system.value):
            return ()
        raw, size = ctypes.create_string_buffer(8192), ctypes.c_ulong()
        if not self.kernel.GetSystemCpuSetInformation(raw, len(raw), ctypes.byref(size), self.process, 0):
            return ()
        rows, offset = [], 0
        while offset < size.value:
            length, kind, key, group, index, core, _, _, level, flags = struct.unpack_from("<IIIHBBBBBB", raw, offset)
            if kind or length < 32 or offset+length > size.value or group:
                return ()
            rows.append((key, index, core, level, flags))
            offset += length
        if system.value != (1 << len(rows))-1 or len({r[0] for r in rows}) != len(rows):
            return ()
        return rows

    def load(self, first):
        return self.usage(interval=.12 if first else None, percpu=True)

    def apply(self, chosen):
        ids = (ctypes.c_ulong * len(chosen))(*chosen) if chosen else None
        if not self.set_thread(self.thread, ids, len(chosen)):
            raise ctypes.WinError(ctypes.get_last_error())


class _Placement:
    def __init__(self, api):
        self.api, self.owner = api, threading.get_ident()
        self.last, self.current, self.stopped = -math.inf, (), False
        self.spent, self.slow = 0., ()
        self.observed, self.after = -math.inf, math.inf

    def _starved(self, now, spent):
        ran = spent-self.spent
        return math.isfinite(self.last) and .16 <= ran < .6*(now-self.last)

    def retry(self):
        """A long solve can span seconds without a progress update. Only sample an unplaced, delayed worker."""
        if self.stopped or self.current or not self.slow or self.owner != threading.get_ident():
            return
        now = time.monotonic()
        if now < self.after:
            return
        self.after = now+_RECHECK
        try:
            if self.api.processor() in self.slow and self._starved(now, time.thread_time()):
                self()
        except Exception:
            self.close()

    def __call__(self):
        if self.stopped or self.owner != threading.get_ident() or time.monotonic()-self.last < _INTERVAL:
            return
        try:
            if self.api.selected() != self.current:
                # An external selection, including one made after this worker started, takes precedence.
                self.current, self.stopped = (), True
                return
            rows = self.api.topology()
            if len({row[3] for row in rows}) != 2:
                self.close()
                return
            load = self.api.load(self.last == -math.inf)
            low = min(row[3] for row in rows)
            self.slow = tuple(index for _, index, _, level, _ in rows if level == low)
            now, spent, index = time.monotonic(), time.thread_time(), self.api.processor()
            observed = index in self.slow and self._starved(now, spent)
            if observed:
                self.observed = now
            # A recent recovery can survive the next phase only on our own selected CPU.
            holding = (now-self.observed < 8. and spent-self.spent >= .6*(now-self.last)
                       and any(i == index and key in self.current for key, i, *_ in rows))
            chosen = _choose(rows, load, starved=observed or holding)
            self.last, self.spent, self.after = now, spent, now+_RECHECK
            if chosen != self.current:
                self.api.apply(chosen)
                self.current = chosen
        except Exception:                         # Optional scheduling must never invalidate the take.
            self.close()

    def close(self):
        self.stopped = True
        if self.current and self.owner == threading.get_ident():
            try:
                selected = self.api.selected()
            except Exception:
                selected = self.current           # attempt to clear our earlier selection even if the query failed
            try:
                if selected == self.current:
                    self.api.apply(())
                self.current = ()
            except Exception:
                # If a stage lost access, retry on exit. The thread belongs to this one-shot worker.
                pass


def recheck():
    placement = _WORKER.get()
    if placement is not None:
        placement.retry()


@contextmanager
def worker(request, progress):
    """Enter only after admission. The first observation runs after the next cancellation check."""
    placement = None
    if (os.name == "nt" and os.environ.get("RUYI_MOTION_CPU_PLACEMENT") == "auto"
            and progress.lane == "cpu" and progress.priority in ("interactive", "normal") and _eligible(request)
            and getattr(progress, "placement", None) is None):
        try:
            placement = _Placement(_Windows())
        except Exception:                         # Windows without the API, or no local load monitor
            pass
    if placement is not None:
        progress.placement = placement
    token = _WORKER.set(placement)
    try:
        yield
    finally:
        _WORKER.reset(token)
        if placement is not None:
            progress.placement = None
            placement.close()
