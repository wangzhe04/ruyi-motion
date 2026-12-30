"""Triangle surface against a box, in the box's local coordinates and real metres.

depth is the largest uniform inset of all six faces that still touches the
surface. Equivalently, maximize the inward distance to the closest face over
all points on the triangles inside the box. This is not the translation needed
to separate two bodies. Outside, no positive clearance is reported here.
"""

import numpy as np


def _inputs(points, faces, half):
    x, t, h = map(np.asarray, (points, faces, half))
    if x.ndim != 3 or x.shape[2] != 3 or x.dtype.kind not in "fiu":
        raise ValueError("Expected local coordinates (frames, vertices, 3)")
    if not t.size and t.shape == (0,):
        t = np.empty((0, 3), dtype=np.intp)
    if t.ndim != 2 or t.shape[1] != 3 or t.dtype.kind not in "iu":
        raise ValueError("Expected integer vertex indices (triangles, 3)")
    if t.size and (t.min() < 0 or t.max() >= x.shape[1]):
        raise ValueError("Triangle index outside the vertex array")
    if h.shape != (3,) or h.dtype.kind not in "fiu" or not np.all(h > 0.0):
        raise ValueError("Expected three positive box half lengths")
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    if not np.isfinite(h).all() or not np.isfinite(x).all():
        raise ValueError("Expected finite geometry")
    return x, t.astype(np.intp, copy=False), h


def _sat(t, h):
    """One signed inset per triangle. Only its positive part is a depth."""
    # A box with half lengths h-t projects onto axis u with radius
    # dot(h, abs(u)) - t*sum(abs(u)). The limiting axis gives the inset.
    # Include all box normals, the face normal and edge cross box axes.
    a, b, c = t.transpose(1, 0, 2)
    near = np.maximum(np.minimum(np.minimum(a, b), c), -np.maximum(np.maximum(a, b), c))
    inset = np.minimum((h - near).min(axis=1), h.min())
    e = np.stack((b - a, c - b, a - c), axis=1)
    normal = np.cross(e[:, 0], e[:, 1])[:, None]
    axes = np.concatenate((normal, np.cross(e[:, :, None], np.eye(3)).reshape(len(t), 9, 3)), axis=1)
    size = np.abs(axes)
    norm = size.sum(axis=2)
    p = axes @ t.swapaxes(1, 2)
    limit = size @ h - np.maximum(p.min(axis=2), -p.max(axis=2))
    # A zero direction imposes no additional constraint, even for a
    # degenerate point or segment.
    np.divide(limit, norm, out=limit, where=norm > 0.0)
    limit[norm == 0.0] = np.inf
    return np.minimum(inset, limit.min(axis=1))


def _outside(x, faces, radius):
    # For any plane with all three vertices on or outside this plane, the
    # triangle cannot improve the current frame's lower bound.
    codes = np.zeros(x.shape[:2], dtype=np.uint8)
    for k in range(3):
        p, extent = x[:, :, k], radius[:, None, k]
        codes |= (p >= extent).astype(np.uint8) << (2 * k)
        codes |= (p <= -extent).astype(np.uint8) << (2 * k + 1)
    a, b, c = (codes[:, i] for i in faces.T)
    return (a & b & c) != 0


def _run(points, faces, half, threshold, witness):
    x, faces, h = _inputs(points, faces, half)
    detect = threshold is not None
    out = np.zeros(len(x), dtype=bool if detect else float)
    ids = np.full(len(x), -1, dtype=np.intp) if witness else None
    if not len(x) or not len(faces) or (detect and threshold >= h.min()):
        return (out, ids) if witness else out
    # Unreferenced vertices are not part of the surface.
    loose = np.ones(x.shape[1], dtype=bool)
    loose[faces] = False
    if witness:
        owner = np.full(x.shape[1], len(faces), dtype=np.intp)
        indices = np.arange(len(faces))
        for column in faces.T:
            np.minimum.at(owner, column, indices)
    # Early proof on a few referenced vertices, with exact agreement at a
    # vertex threshold. Missing a probe here only triggers the full test.
    if detect and x.shape[1] > 192:
        sample = faces[:: max(1, len(faces) // 48), 0]
        q = x[:, sample]
        out[:] = ((h - np.abs(q)) > threshold).all(axis=2).any(axis=1)
        if out.all():
            return out
    # Frame rejection is especially effective for the hand opposite a
    # held object and torso parts far from a chair until the last second.
    margin = np.nextafter(h - threshold, np.inf) if detect and threshold else h
    frames = np.flatnonzero(~out) if detect else np.arange(len(x))
    for k in np.argsort(h):
        p = x[:, :, k]
        use = (p.min(axis=1) < margin[k]) & (p.max(axis=1) > -margin[k])
        frames = frames[use[frames]]
        if not len(frames):
            return (out, ids) if witness else out
    batch = max(1, 262144 // max(x.shape[1], len(faces)))
    for start in range(0, len(frames), batch):
        active = frames[start : start + batch]
        group = x[active[0] : active[-1] + 1] if active[-1] - active[0] == len(active) - 1 else x[active]
        if detect:
            good = h[0] - np.abs(group[:, :, 0]) > threshold
            good &= h[1] - np.abs(group[:, :, 1]) > threshold
            good &= h[2] - np.abs(group[:, :, 2]) > threshold
            good[:, loose] = False
            best = good.any(axis=1)
            out[active] = best
            todo = ~best
            radius = margin[None]
        else:
            v = np.minimum(np.minimum(h[0] - abs(group[:, :, 0]), h[1] - abs(group[:, :, 1])), h[2] - abs(group[:, :, 2]))
            v[:, loose] = -np.inf
            vertex = np.argmax(v, axis=1)
            best = np.maximum(0.0, v[np.arange(len(v)), vertex])
            out[active] = best
            if witness:
                ids[active] = np.where(best > 0.0, owner[vertex], -1)
            todo = best < h.min()
            radius = h - best[todo, None]
        if not todo.any():
            continue
        if not todo.all():
            active, group = active[todo], group[todo]
        pos, tri = np.nonzero(~_outside(group, faces, radius))
        for first in range(0, len(pos), 4096):
            i, j = pos[first : first + 4096], tri[first : first + 4096]
            if detect:
                alive = ~out[active[i]]
                if not alive.any():
                    continue
                i, j = i[alive], j[alive]
            delta = _sat(group[i[:, None], faces[j]], h)
            target = active[i]
            if detect:
                out[target[delta > threshold]] = True
            else:
                previous = out[target] if witness else None
                np.maximum.at(out, target, delta)
                if witness:
                    changed = (delta == out[target]) & (delta > previous)
                    ids[target[changed]] = j[changed]
    return (out, ids) if witness else out


def depth(points, faces, half, *, witness=False):
    """Per-frame nonnegative depths in metres. With witness=True, also return triangle IDs (-1 for zero)."""
    return _run(points, faces, half, None, witness)


def over(points, faces, half, threshold=0.0):
    """Per-frame boolean: does a triangle reach strictly deeper than this nonnegative inset?"""
    value = np.asarray(threshold)
    if value.ndim or value.dtype.kind not in "fiu" or not np.isfinite(value) or value < 0.0:
        raise ValueError("Expected a finite nonnegative depth threshold")
    return _run(points, faces, half, float(value), False)
