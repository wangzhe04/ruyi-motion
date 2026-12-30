"""Bounded priority among waiting Motion jobs in the same studio.

The original file lock still owns the resource, including when an older
worker shares this directory. GPU admission is independent and remains FIFO.
"""
import contextlib
import os
import re
import secrets
import time
from pathlib import Path

from filelock import FileLock, Timeout
import ruyi_compute as compute

LEVELS = ("interactive", "normal", "background")
BIAS_NS = 15_000_000_000
MAX_WAITERS = 64
_DIRECTORY_LIMIT = 4096
_NAME = re.compile(r"(\d{20})-([012])-([a-f0-9]{24})\.wait", re.ASCII)


def _rank(name):
    """Older jobs win ties. Even background has at most 30s of relative disadvantage."""
    stamp, level, unique = _NAME.fullmatch(name).groups()
    t = int(stamp)
    return t+BIAS_NS*int(level), t, unique


def _registered(root):
    # Stray files never count against the waiter cap. Stale entries are left
    # for _live to reclaim; only a directory clearly used for something else fails.
    names = []
    with os.scandir(root) as entries:
        for i, entry in enumerate(entries):
            if i >= _DIRECTORY_LIMIT:
                raise OSError("Motion wait queue is not dedicated")
            if _NAME.fullmatch(entry.name):
                names.append(entry.name)
    return sorted(names, key=_rank)


def _live(root, names, own=None):
    # The registry lock is held. A crash leaves no descriptor lease. Polling
    # workers only need to probe the first living entry, even in a long queue.
    for name in names:
        if name != own:
            path = root / name
            try:
                fd = compute._open(path)
            except (FileNotFoundError, PermissionError):
                # Windows refuses to open a file whose deletion is pending: its owner
                # already holds the lane and is withdrawing. A live waiter keeps its
                # handle open, which never blocks another opener.
                continue
            try:
                stale = compute._lock(fd)
            finally:
                os.close(fd)
            if stale:
                with contextlib.suppress(FileNotFoundError, PermissionError):
                    path.unlink()
                continue
        yield name


@contextlib.contextmanager
def _registry(root, progress):
    """Hold the registry gate. A slow or busy registry delays a waiter; it never fails the job."""
    with contextlib.ExitStack() as stack:
        while True:
            progress.check_cancel()
            try:
                stack.enter_context(compute._gate(root, timeout=1.0))
                break
            except TimeoutError:
                progress("queued")
        yield


def _since(progress):
    """Nanoseconds since the request came in, as the timing of its worker knows them. A worker that takes longer to start keeps its
    place before those that were sent after it. At most a minute, in case somebody set the clock."""
    start, totals = getattr(progress, "start", None), getattr(progress, "totals", None)
    if type(start) is not int or not isinstance(totals, dict):
        return 0
    return min(60_000_000_000, max(0, time.perf_counter_ns()-start+int(totals.get("startupMs", 0))))


@contextlib.contextmanager
def _waiting_ticket(root, priority, progress):
    with _registry(root, progress):
        live = list(_live(root, _registered(root)))
        if len(live) >= MAX_WAITERS:
            raise TimeoutError(f"{MAX_WAITERS} jobs already wait here, so this one was not started. "
                               "Submit it again when some of them have finished.")
        # The monotonic clock may tick only every ~15.6 ms on Windows. Stamps are
        # issued under the gate, so of two that came in the same tick the later one
        # gets the later stamp. Only live entries count: a stale file from before a
        # reboot must not shift the timeline that the priority bias is added to.
        stamp, taken = max(0, time.monotonic_ns()-_since(progress)), {int(n[:20]) for n in live}
        while stamp in taken:
            stamp += 1
        name = f"{stamp:020d}-{LEVELS.index(priority)}-{secrets.token_hex(12)}.wait"
        path = root / name
        fd = compute._open(path, create=True, exclusive=True)
        try:
            if not compute._lock(fd):
                raise OSError("Could not lock Motion queue entry")
        except BaseException:
            os.close(fd)
            raise
    try:
        yield name
    finally:
        os.close(fd)
        with contextlib.suppress(FileNotFoundError, PermissionError):
            path.unlink()


def acquire(home, name, priority, locks, progress, *, request=None):
    """Join before trying the legacy lock so a fresh job cannot cut a waiting line."""
    if priority not in LEVELS or name not in ("cpu.lock", "host.lock", "worker.lock"):
        raise ValueError("Unknown Motion lane or priority")
    lane = Path(name).stem
    root = home / (".queue-v1-" + lane)
    lock = FileLock(str(home / name))
    shared = None
    if name == "cpu.lock" and request is not None and os.environ.get("RUYI_MOTION_CPU_SLOTS") in ("2", "3", "4"):
        from motion_cpu_slots import candidate
        shared = candidate(home, request, progress)
    progress.check_cancel()
    # Rank only waiting jobs. Never release another job's lock or hold our
    # registry while waiting for an engine lock, another queue or the GPU.
    with _waiting_ticket(root, priority, progress) as ticket:
        report = time.monotonic()+.5
        while True:
            progress.check_cancel()
            with _registry(root, progress):
                names = _registered(root)
                if ticket not in names:
                    raise OSError("Missing Motion queue entry")
                if next(_live(root, names, ticket)) == ticket:
                    slot = shared.acquire(locks) if shared else None
                    if slot:
                        progress.check_cancel()
                        return True
                    if slot is None:
                        try:
                            lock.acquire(timeout=0)
                        except Timeout:
                            pass
                        else:
                            locks.callback(lock.release)
                            progress.check_cancel()
                            return
            if time.monotonic() >= report:
                # The job that runs counts too.
                progress(f"queued ({names.index(ticket)+1} ahead)")
                report = time.monotonic()+.5
            time.sleep(.10)

