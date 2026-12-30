"""A bounded memo for identical numeric inputs during one keyframe worker's solve and local receipt check.

The caller still reads the published data, rebuilds the report and checks it. No path, job ID, mtime, or
object identity stands in for a measurement's inputs. Other workers and stand-alone verifiers have no memo.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import hashlib
import os
import pickle
import sys
from threading import get_ident
from types import MethodType, SimpleNamespace

import motion_rules

_CURRENT = ContextVar("keyframe_geometry", default=None)
# A constrained take may run several pose/life comparisons before publication.
# Keep room for its final trace, legs and clearance without raising the byte cap.
_ENTRIES = 20
_BYTES = 8 * 1024**2
_INPUT = 40 * 1024**2


class _Memo(dict):
    """Lend unused decision slots to geometry. Reclaim them only for an actual, valid result."""
    def __init__(self):
        super().__init__()
        self.targets = {}
        self.charges = {}

    def clear(self):
        super().clear()
        self.targets.clear()
        self.charges.clear()

    def wanted(self, kind):
        return (kind in self.targets and
                sum(name == kind for name, size in self.charges.values()) < self.targets[kind])

    def admit(self, key, kind, snapshot, size, stats):
        if key in self or None in self:
            return
        total = stats["bytes"] + size
        count = len(self) + 1
        evict = []
        if total > _BYTES or count > _ENTRIES:
            if not self.wanted(kind):
                return
            used = {}
            for name, _ in self.charges.values():
                used[name] = used.get(name, 0)+1
            for candidate, (name, cost) in self.charges.items():
                if used[name] <= self.targets.get(name, 0):
                    continue
                evict.append(candidate)
                used[name] -= 1
                total -= cost
                count -= 1
                if total <= _BYTES and count <= _ENTRIES:
                    break
            else:
                return
        # No victim is discarded on failed measurement, failed copying,
        # mutable input, oversize result or a reservation that cannot fit.
        self.charges[key] = (kind, size)
        try:
            self[key] = snapshot
        except MemoryError:
            del self.charges[key]
            raise
        for candidate in evict:
            del self[candidate], self.charges[candidate]
        stats.update(entries=count, bytes=total)
        if evict:
            stats["evictions"] = stats.get("evictions", 0)+len(evict)


def reserve(**slots):
    """Request minimum counts by kind for this worker. Other kinds may borrow the space."""
    current = _CURRENT.get()
    if current is None:
        return False
    process, thread, memo, _ = current
    if process != os.getpid() or thread != get_ident() or None in memo:
        return False
    if any(type(n) is not int or n < 0 for n in slots.values()):
        return False
    desired = dict(memo.targets)
    for name, n in slots.items():
        desired[name] = max(desired.get(name, 0), n)
    if sum(desired.values()) > _ENTRIES:
        return False
    memo.targets = desired
    return True


@contextmanager
def job(*, enabled=True):
    """Use around a single worker, never around independent reviews or the server's request loop."""
    memo = _Memo() if enabled else None
    stats = dict(entries=0, bytes=0, hits={}, misses={})
    token = _CURRENT.set((os.getpid(), get_ident(), memo, stats) if enabled else None)
    try:
        yield stats
    finally:
        if enabled:
            # A copied context may outlive this block. It must not keep the data or reactivate the job.
            memo.clear()
            memo[None] = None
        _CURRENT.reset(token)


def _size(value, room, np, layout):
    """Conservatively charge a private copy. Only primitive containers and plain numeric arrays qualify."""
    kind = type(value)
    used = sys.getsizeof(value)
    if kind is np.ndarray:
        if value.dtype.kind not in "biuf" or value.dtype.metadata:
            raise TypeError
        if not value.flags.owndata:
            used += value.nbytes
        if layout is not None:
            layout.append(value.strides)
    elif kind in (dict, list, tuple):
        for item in value:
            used += _size(item, room-used, np, layout)
            if kind is dict:
                used += _size(value[item], room-used, np, layout)
    elif kind not in (str, bytes, int, float, bool, type(None)) and not (
            isinstance(value, np.generic) and kind is value.dtype.type and value.dtype.kind in "biuf"):
        raise TypeError
    if used > room:
        raise OverflowError
    return used


def _stored(kind, function, value):
    # trace["late"] normally keeps the entire solver alive. Solver.arrival reads only n and delay.
    # Cache those two fields, never a live bound method or the solver's other mutable state.
    if kind == "trace":
        method = value["late"]
        if method.__func__ is not function.__globals__["Solver"].arrival:
            raise TypeError
        owner = method.__self__
        return dict(value, late=(owner.n, owner.delay))
    return value


def _restored(kind, function, stored):
    result = deepcopy(stored)
    if kind == "trace":
        n, delay = result["late"]
        result["late"] = MethodType(function.__globals__["Solver"].arrival, SimpleNamespace(n=n, delay=delay))
    return result


def _rig(sk):
    if getattr(sk, "name", None) != "somaskel77":
        raise TypeError
    return (sk.name, tuple(sk.bone_order_names), sk.joint_parents.numpy(),
            sk.neutral_joints.numpy(), sk.relaxed_hands_rest_pose.numpy())


def _names_by_value(data):
    """Use one local reference per equal string. Preserve mutable sharing and numeric layout.

    A rebuilt step may spell a limb with a fresh string. Pickle's reference
    numbers otherwise distinguish that string from an equal cached step name.
    No string is interned globally, and array buffers are not copied here.
    """
    pool, seen = {}, {}

    def visit(x):
        kind = type(x)
        if kind is str:
            return pool.setdefault(x, x)
        if kind not in (dict, list, tuple):
            return x
        ident = id(x)
        if ident not in seen:
            if kind is dict:
                seen[ident] = {visit(k): visit(v) for k, v in x.items()}
            else:
                seen[ident] = kind(visit(v) for v in x)
        return seen[ident]

    return visit(data)


def _key(kind, function, args, kwargs, np):
    extra = None
    if kind == "trace":
        # A source read may carry additional state. Restrict reuse to fresh unsourced keyframes.
        if args[1] is not None or args[3]:
            return None
        extra = _rig(function.__globals__["skeleton"](77))
    elif kind in ("seatFit", "lapFit"):
        extra = _rig(args[2])
        args = (*args[:2], *args[3:])
    elif kind in ("palmPickup", "pinchGrip"):
        extra = _rig(args[1])
        args = (args[0],)
    elif kind == "oppositeHands":
        stage = args[0]
        extra = _rig(stage.sk)
        args = (stage.n, stage.size, stage.local, stage.turned, stage.xyz, stage.root, *args[1:])
    elif kind == "clearance":
        extra = function.__globals__["_BODY"]
        args = (args[0], _rig(args[1]), *args[2:])
    elif kind == "legs":
        # The full-body path can dispatch to an accelerator or a cancellable callback.
        if kwargs.get("pairs") != (("left-leg", "right-leg"),):
            return None
        backend = function.__globals__.get("_BACKEND")
        if isinstance(backend, ContextVar):
            # Never turn a prefetched result into independent local evidence.
            extra = backend.get() is None
    else:
        return None
    skin = sys.modules.get("motion_skin")
    body = skin.body() if skin and skin.body.cache_info().currsize else None
    data = (motion_rules.rule(), motion_rules.TABLE, body, extra, args, kwargs)
    layout = []
    _size(data, _INPUT, np, layout)
    active = _CURRENT.get()
    if active and active[2].targets.get(kind):
        data = _names_by_value(data)
    # Local serialization for hashing only. No deserialization, on-disk cache or user-provided pickle.
    return hashlib.sha256(pickle.dumps((data, layout), protocol=5)).digest()


_SKIP = (AttributeError, IndexError, KeyError, MemoryError, OverflowError, RecursionError, TypeError, ValueError, pickle.PickleError)


def legs_clear(measure, turned, xyz, size):
    """Did the same CPU worker check both legs on this exact body with standard options?"""
    current = _CURRENT.get()
    if current is None:
        return False
    process, thread, memo, stats = current
    if process != os.getpid() or thread != get_ident() or not memo or None in memo:
        return False
    import numpy as np
    from inspect import unwrap
    try:
        function = unwrap(measure)
        if function.__globals__["_BACKEND"].get() is not None:
            return False
        options = dict(pairs=(("left-leg", "right-leg"),), before=None)
        key = _key("legs", function, (turned, xyz, size), options, np)
        previous = memo.get((function, key))
    except _SKIP:
        return False
    if type(previous) is not list or previous:
        return False
    stats["hits"]["clearLegs"] = stats["hits"].get("clearLegs", 0)+1
    return True


def remember(kind):
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            current = _CURRENT.get()
            if current is None:
                return function(*args, **kwargs)
            process, thread, memo, stats = current
            if process != os.getpid() or thread != get_ident() or None in memo:
                return function(*args, **kwargs)
            import numpy as np
            try:
                digest = _key(kind, function, args, kwargs, np)
                if digest is not None and (function, digest) in memo:
                    answer = _restored(kind, function, memo[function, digest])
                    stats["hits"][kind] = stats["hits"].get(kind, 0)+1
                    return answer
            except _SKIP:
                digest = None
            result = function(*args, **kwargs)
            if digest is not None and (len(memo) < _ENTRIES or memo.wanted(kind)):
                stats["misses"][kind] = stats["misses"].get(kind, 0)+1
                try:
                    room = _BYTES-256-(0 if memo.wanted(kind) else stats["bytes"])
                    payload = _stored(kind, function, result)
                    _size(payload, room, np, None)
                    # A call which changes its arguments, or loads a new body, must not be memoized.
                    if digest == _key(kind, function, args, kwargs, np):
                        snapshot = deepcopy(payload)
                        size = _size(snapshot, room, np, None)
                        # A plan can share gait rows with its request on the first
                        # call. Isolate it on both calls so the downstream input
                        # signature also agrees on object sharing.
                        isolated = _restored(kind, function, snapshot) if memo.targets.get(kind) else result
                        memo.admit((function, digest), kind, snapshot, size+256, stats)
                        if (function, digest) in memo:
                            return isolated
                except _SKIP:
                    pass
            return result
        return call
    return decorate
