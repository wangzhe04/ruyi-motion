"""Find an underside support patch from posed hand skin, in skeleton metres."""

from functools import lru_cache
from types import SimpleNamespace
from itertools import combinations
import numpy as np
from scipy.spatial import ConvexHull, QhullError
import motion_palm_pose as pose


@lru_cache(maxsize=48)
def basis(side, mcp, pip, dip, thumb, spread):
    import motion_keys_solve as solver
    import motion_grasp_contact as contact
    import motion_skin as skin
    from compose import skeleton

    sk = skeleton(77)
    shape = dict(
        shape="open", thumb=thumb, spread=spread, **{finger: [mcp, pip, dip] for finger in ("index", "middle", "ring", "pinky")}
    )
    bone = solver.SIDES[side]
    wrist = bone["arm"][-1]
    r = sk.relaxed_hands_rest_pose.numpy().astype(float)[None]
    r[0, wrist + 1 : wrist + 25] = solver.finger_joints(side, shape)
    played = solver.replay(dict(local_rot_mats=r, root_positions=np.zeros((1, 3))), sk)
    turn, pos = played["global_rot_mats"], played["posed_joints"]
    part = side + "-hand"
    vertex = skin.all_of(part, turn, pos, 1.0)[0]
    normal = skin._every(part).normals_at(turn)[0]
    normal /= np.maximum(1.0e-12, np.linalg.norm(normal, axis=1))[:, None]
    flip = np.diag([bone["sign"], 1.0, 1.0])
    points = ((vertex - pos[0, wrist]) @ turn[0, wrist] - bone["palm"]) @ flip
    return SimpleNamespace(
        point=points,
        normal=normal @ turn[0, wrist] @ flip,
        mask=contact._regions(part) == 0,
        shape=shape,
        bones=np.array(skin.body()["names"])[skin.owners(part)],
    )


def centred(points, x_range=(-0.12, 0.12)):
    """Return negative centre and inradius of a 2-D patch within the allowed X offset."""
    if len(points) < 3:
        return None
    try:
        eq = ConvexHull(points).equations
    except QhullError:
        return None
    # n·(0 - shift) + b <= -radius. Find the maximum of the lower envelope.
    cons = np.c_[eq[:, :2], -np.ones(len(eq))]
    cons = np.vstack([cons, [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    rhs = np.r_[eq[:, 2], x_range[0], -x_range[1]]
    tri = triples(len(cons))
    A = cons[tri]
    ok = np.abs(np.linalg.det(A)) > 1.0e-10
    if not ok.any():
        return None
    x = np.linalg.solve(A[ok], rhs[tri[ok], None])[:, :, 0]
    valid = (x @ cons.T >= rhs[None, :] - 1.0e-9).all(1)
    return x[valid][x[valid, 2].argmax()] if valid.any() else None


@lru_cache(maxsize=96)
def triples(k):
    return np.array(list(combinations(range(k), 3)), int)


def score_one(b, heading, pitch, roll, half, *, to_edge, guard, lip, move, band, gap, jitter=0.0015):
    """Canonical X goes into the shelf, Y up; heading is relative to the character."""
    rot = to_edge @ pose.orientation(heading, pitch, roll)
    p = b.point @ rot.T
    n = b.normal @ rot.T
    w, h, d = half
    # Palm offsets relative to object centre. Before pull the object starts farther inward.
    xlim = lip - guard - p[:, 0].max()
    upper = min(xlim + move, 0.080)
    if upper < -0.085:
        return None
    mask = b.mask & (n[:, 1] > 0.56)
    near = p[mask]
    if not len(near):
        return None
    anchor = np.array([min(upper, -0.020), 0.010])
    for _ in range(7):
        x = p[:, 0] + anchor[0]
        z = p[:, 2] + anchor[1]
        # Reject fingers that would clip the side as the load slides past.
        inside = (x >= -w - jitter) & (x <= w + move + jitter) & (np.abs(z) <= d + jitter)
        if not inside.any():
            return None
        high = int(np.argmax(np.where(inside, p[:, 1], -np.inf)))
        top = p[high, 1]
        dz0 = -gap - top
        valid = mask & (p[:, 1] + dz0 >= -band) & (x >= -w + 0.005 + move) & (x <= w - 0.005) & (np.abs(z) <= d - 0.005)
        if valid.sum() < 5:
            return None
        patch = p[valid][:, [0, 2]]
        fit = centred(patch, (-0.085, upper))
        if fit is None or fit[2] < 0.0004:
            return None
        if np.max(np.abs(fit[:2] - anchor)) < 0.00008:
            break
        anchor = fit[:2]
    else:
        return None
    lower = anchor[0] - move
    margin = lip - (p[:, 0].max() + lower)
    if margin < guard - 0.0001:
        return None
    return dict(
        heading=heading,
        pitch=pitch,
        roll=roll,
        anchor=[float(anchor[0]), float(dz0 - h), float(anchor[1])],
        slide=move,
        radius=float(fit[2]),
        contact=int(valid.sum()),
        hand=b.shape,
        high=str(b.bones[high]),
        clearance=float(margin),
    )
