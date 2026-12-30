"""Optional early whole-body checks for one keyframe worker. No device imports or cross-job cache.

The full report has both directions of the leg pair. Its depth ordering and deduplication
operate within each unordered pair, so filtering the final rows preserves the leg report.
"""
from concurrent.futures import Future
from copy import deepcopy
import hashlib
import threading

import numpy as np

import motion_rules as rules

LEGS = (("left-leg", "right-leg"),)


def _key(job):
    import motion_selfclip as sc
    if not sc.valid_job(job):
        return None
    digest = hashlib.sha256()
    for field in ("turned", "xyz"):
        digest.update(memoryview(job[field]).cast("B"))
    return rules.rule(), len(job["turned"]), digest.digest()


def _send(send, job, future):
    # The transport already has a deadline. A late answer must never mutate a closed worker's stats.
    stats = {}
    try:
        rows = send(job, stats)
    except InterruptedError as exc:
        future.set_exception(exc)
        return
    except Exception:
        rows = None
    future.set_result((rows, stats))


class Prefetch:
    """At most one speculative check while solving and one after replay, one pending at a time."""

    def __init__(self, direct, send, stats, cancel):
        self.direct, self.send, self.stats, self.cancel = direct, send, stats, cancel
        self.owner = threading.get_ident()
        self.pending, self.used = {}, set()
        self.disabled = False

    def close(self):
        self.owner = None
        self.pending.clear()

    def _active(self):
        return self.owner == threading.get_ident() and rules.rule() >= 21

    def _count(self, key):
        self.stats[key] = self.stats.get(key, 0)+1

    def start(self, tracks, sk, args, *, published=False):
        import motion_skin
        if (not self._active() or published in self.used or self.disabled
                or any(self.stats.get(k) for k in ("timeouts", "unavailable", "invalid", "busy"))
                or any(not future.done() for future in self.pending.values())):
            return
        try:
            if args.get("characterScale", 1.) != 1. or not motion_skin.can(sk, tracks):
                return
            t, x = tracks["global_rot_mats"], tracks["posed_joints"]
            if not 48 <= len(x) <= 512 or t.shape != (len(x), 77, 3, 3) or x.shape != t.shape[:-1]:
                return
            # Copy before fingerprinting. The solver can still change its arrays while the pipe is busy.
            job = dict(turned=np.array(t, dtype=float, order="C"), xyz=np.array(x, dtype=float, order="C"))
            key = _key(job)
            if key is None or key in self.pending:
                return
            self.cancel()
            future = Future()
            thread = threading.Thread(target=_send, args=(self.send, job, future), daemon=True)
            thread.start()
            self.pending[key] = future
            self.used.add(published)
            self._count("prefetched")
        except InterruptedError:
            raise
        except Exception:
            self.disabled = True

    def _read(self, key):
        import motion_selfclip as sc
        self.cancel()
        future = self.pending[key]
        # Only take ready answers. A busy GPU must not stall a worker or delay cancellation.
        if not future.done():
            self._count("prefetchLate")
            return None
        rows, detail = future.result()
        if detail:
            for k, n in detail.items():
                prev = self.stats.get(k, 0)
                self.stats[k] = max(prev, n) if k == "largestBatch" else prev+n
            if "dispatchMs" in detail:
                self.stats["dispatchMs"] = round(self.stats["dispatchMs"], 3)
            detail.clear()
        if not sc.valid_rows(rows, key[1]):
            self.disabled = True
            return None
        return rows

    def legs(self, turned, xyz):
        if not self.pending or not self._active():
            return None
        job = dict(turned=np.ascontiguousarray(turned), xyz=np.ascontiguousarray(xyz))
        key = _key(job)
        if key not in self.pending:
            return None
        rows = self._read(key)
        if rows is None:
            return None
        self._count("prefetchLegHits")
        a, b = LEGS[0]
        return deepcopy([row for row in rows if (row["part"].replace("foot", "leg"), row["other"]) in ((a, b), (b, a))])

    def __call__(self, job):
        if self.pending and self._active():
            key = _key(job)
            if key in self.pending:
                rows = self._read(key)
                if rows is not None:
                    self._count("prefetchFullHits")
                    return deepcopy(rows)
                return None
        return self.direct(job) if self.owner is not None else None
