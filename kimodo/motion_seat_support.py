"""What supports the pelvis, independent of declared support and incidental contact with walls or knees."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


UNKNOWN, AWAY, SEATED = -1, 0, 1


@dataclass
class Evidence:
    state: np.ndarray
    seated: np.ndarray


@lru_cache(maxsize=1)
def patch():
    """Pelvis and the proximal third of each thigh, measured along the leg in the bind pose."""
    import motion_skin
    from motion_surface import Patch
    skin = motion_skin.body()
    at, names = skin["bind"][:, :3, 3], skin["names"]
    keep = skin["owner"] == names.index("Hips")
    for side in ("Left", "Right"):
        leg, knee = (names.index(side+name) for name in ("Leg", "Shin"))
        along = at[knee]-at[leg]
        keep |= (skin["owner"] == leg) & ((skin["points"]-at[leg]) @ along <= (along @ along)/3.)
    return Patch(np.flatnonzero(keep), *(skin[key] for key in ("points", "normals", "joints", "weights", "bind")))


def _gap(solid, points, up, size):
    """Signed distance to a surface below the skin. A backrest near the hips does not carry them from underneath."""
    if solid.shape == "box":
        local = (points-solid.middle) @ solid.turned
        axis = up @ solid.turned
        # There can be only one face that points up by more than 45 degrees.
        gaps = np.full(points.shape[:2], np.inf)
        for i in range(3):
            normal = axis[:, i]
            frames = np.flatnonzero(np.abs(normal) > .71)
            if not len(frames):
                continue
            p = local[frames]
            j, k = (i+1)%3, (i+2)%3
            inside = (np.abs(p[:, :, j]) <= solid.half[j]) & (np.abs(p[:, :, k]) <= solid.half[k])
            height = np.sign(normal[frames, None])*p[:, :, i]-solid.half[i]
            gaps[frames] = np.where(inside, height, np.inf)
        return gaps
    distance = solid.distance(points)
    above = solid.distance(points+.02*size*up[:, None])
    return np.where(above-distance > .014*size, distance, np.inf)


def measure(stage, *, static_seats=False):
    """Three-valued physical evidence. Resolve a short borderline gap only between two supported samples."""
    import motion_skin
    if not motion_skin.can(stage.sk, stage.tracks):
        return None
    size, hips = stage.size, stage.joint("Hips")
    state = np.full(stage.n, AWAY, np.int8)
    up = np.broadcast_to([0., 1., 0.], hips.shape)
    present, possible = False, []
    active = np.zeros(stage.n, bool)
    for solid in stage.placed:
        if solid.ghost or (static_seats and (solid.kind != "seat" or solid.carrier)):
            continue
        present = True
        way = stage.placed.way(solid, stage.n)
        centers = hips if way is None else np.einsum("ni,nij->nj", hips-way[1], way[0])
        near = solid.distance(centers) <= .37*size
        if near.any():
            possible.append((solid, way, near))
            active |= near
    # Test the skin once in each frame, even if the seat has several cushions and a back.
    index = np.flatnonzero(active)
    for first in range(0, len(index), 64):
        frames = index[first:first+64]
        skin = patch().points_at(stage.turned[frames], stage.xyz[frames]/size)*size
        under = skin[:, :, 1] < hips[frames, 1, None]-.06*size
        for solid, way, near in possible:
            selected = near[frames] & (state[frames] != SEATED)
            if not selected.any():
                continue
            at = frames[selected]
            points = skin[selected]
            vertical = up[at]
            if way is not None:
                turn = way[0][at]
                points = (points-way[1][at, None]) @ turn
                vertical = np.einsum("ni,nij->nj", vertical, turn)
            gap = _gap(solid, points, vertical, size)
            below = under[selected]
            close = below & (gap >= -.020*size-solid.soft) & (gap <= .018*size)
            maybe = below & (gap >= -.040*size-solid.soft) & (gap <= .035*size)
            state[at[maybe.any(axis=1)]] = UNKNOWN
            state[at[close.sum(axis=1) >= 3]] = SEATED
    if not present:
        state.fill(UNKNOWN)
    seat = state == SEATED
    # Sitting and rising use a continuous interval. Do not move either end out into unmeasured frames.
    for gap in (1, 2):
        if stage.n <= gap+1:
            break
        fill = seat[:-gap-1] & seat[gap+1:]
        for i in range(1, gap+1):
            fill &= state[i:i+len(fill)] == UNKNOWN
        for i in range(1, gap+1):
            seat[i:i+len(fill)] |= fill
    return Evidence(state, seat)
