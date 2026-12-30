"""Conservative candidate intervals for triangle tests between the hands and opposite arms.

A centre with fixed blend coefficients is a sum of rotated vectors relative to the root.
The triangle inequality gives a covering radius valid for all the poses in a sweep. For
each interval, enlarge the endpoint boxes by a bound on the deviation from the chord.
The same root translation applies to all points, so it drops out of the comparison.
"""
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

import motion_hand_cross as mesh
import motion_keys_solve as solver
import motion_skin
from motion_surface import Patch


@lru_cache(maxsize=8)
def _balls(part, parents, offsets):
    side, limb = part.split("-")
    skin = motion_skin.body()
    arm = [np.flatnonzero(skin["part"] == motion_skin.PARTS.index(side+"-"+k)) for k in ("hand", "arm")]
    indices = np.concatenate(arm)[mesh._patch(side, limb == "hand")[1]]
    patch = Patch(indices, *(skin[k] for k in ("points", "normals", "joints", "weights", "bind")))
    # Unroll FK to the root. Each parent carries its own offsets plus the rest
    # offsets to the children, scaled by their total influence on this vertex.
    contributors = set(patch.joints[patch.share > 0].tolist())
    for j in tuple(contributors):
        while parents[j] >= 0:
            j = parents[j]
            if j in contributors:
                break
            contributors.add(j)
    order = np.array(sorted(contributors))
    index = np.zeros(len(parents), int)
    index[order] = np.arange(len(order))
    targets = np.arange(patch.count)[:, None], index[patch.joints]
    share = np.zeros((patch.count, len(order)))
    vectors = np.zeros((*share.shape, 3))
    np.add.at(vectors, targets, patch.points*patch.share[:, :, None])
    np.add.at(share, targets, patch.share)
    for j in order[::-1]:
        if parents[j] >= 0:
            k, p = index[j], index[parents[j]]
            vectors[:, p] += share[:, k, None]*offsets[j]
            share[:, p] += share[:, k]
    # This grid only groups vertices. No part of a finger is thinned or discarded.
    grid = np.floor(skin["points"][indices]/(.04 if limb == "hand" else .085))
    _, group = np.unique(np.column_stack((skin["owner"][indices], grid)), axis=0, return_inverse=True)
    group = group.ravel()
    lengths = np.bincount(group)
    centre = np.zeros((len(lengths), *vectors.shape[1:]))
    np.add.at(centre, group, vectors)
    centre /= lengths[:, None, None]
    radius = np.zeros(len(centre))
    np.maximum.at(radius, group, np.linalg.norm(vectors-centre[group], axis=2).sum(1))
    return order, centre.reshape(len(centre), -1).T.copy(), radius, np.linalg.norm(centre, axis=2).T.copy()


def _swing(local, world, parents):
    # Same relative slerp as the skin samples. For unit time the norm of the second
    # derivative of a product of rotations is bounded by the squared sum of speeds.
    # Even small orthogonality errors can change the slerp endpoint. Charge its
    # actual difference from the next integer rotation to both ends.
    if len(local) == 1:
        return np.empty((0, len(parents)))
    relative = local[:-1].swapaxes(-1, -2) @ local[1:]
    rotation = Rotation.from_matrix(relative.reshape(-1, 3, 3))
    speed = rotation.magnitude().reshape(relative.shape[:2])
    end = local[:-1] @ rotation.as_matrix().reshape(relative.shape)
    for j, p in enumerate(parents):
        if p >= 0:
            speed[:, j] += speed[:, p]
            end[:, j] = end[:, p] @ end[:, j]
    # Chord deviation <= acceleration/8. Products of at most 77 matrices
    # passing the orthogonality check below have operator norm below 1.002.
    return .126*speed**2+np.linalg.norm(end-world[1:], axis=(2, 3))


def candidates(stage, first, end):
    """Return disjoint half-open frame spans. Include both endpoints of any possible crossing."""
    parents = tuple(stage.sk.joint_parents.tolist())
    rest = solver.offsets_of(stage.sk)
    offsets = tuple(map(tuple, rest))
    local = stage.local[first:end]
    world, pos = solver.forward(local, stage.root[first:end], stage.sk, rest*stage.size)
    # An imported track may have inconsistent translations. Do not prune it.
    if (np.max(abs(world-stage.turned[first:end])) > 2.e-6 or
            np.max(abs(pos-stage.xyz[first:end])) > 2.e-6*stage.size or
            np.max(abs(local.swapaxes(-1, -2)@local-np.eye(3))) > 1.e-5):
        return [(first, end)]
    travel = _swing(local, world, parents)
    boxes = {}
    for part in sorted({p for pair in mesh.PAIRS for p in pair}):
        order, coefs, radius, levers = _balls(part, parents, offsets)
        data = world[:, order].transpose(0, 2, 1, 3).reshape(len(world)*3, -1)
        at = (data@coefs).reshape(len(world), 3, -1)
        swing = travel[:, order]@levers
        margin = np.zeros((len(world), len(radius)))
        margin[1:] = swing
        np.maximum(margin[:-1], swing, out=margin[:-1])
        reach = margin[:, None, :]+1.002*radius+.0001
        boxes[part] = (at-reach).min(-1), (at+reach).max(-1)
    near = np.zeros(len(world), bool)
    for a, b in mesh.PAIRS:
        lo, hi = boxes[a]
        bot, top = boxes[b]
        near |= ((lo <= top) & (bot <= hi)).all(1)
        together = ((np.minimum(lo[:-1], lo[1:]) <= np.maximum(top[:-1], top[1:])) &
                    (np.minimum(bot[:-1], bot[1:]) <= np.maximum(hi[:-1], hi[1:]))).all(1)
        near[1:] |= together
        near[:-1] |= together
    spans = np.flatnonzero(np.diff(np.r_[False, near, False])).reshape(-1, 2)
    return [(int(start)+first, int(stop)+first) for start, stop in spans]
