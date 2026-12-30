"""Where the skin of the reference body is, and how far a hand or a forearm stands off the trunk. Metres, CPU."""
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import numpy as np

import motion_cpu_placement
import motion_rules

TRUNK = ("Hips", "Spine1", "Spine2", "Chest", "LeftShoulder", "RightShoulder")
BESIDE = ("LeftArm", "RightArm", "LeftLeg", "RightLeg", "Neck1")
SPREAD, NEAR = .015, 8                        # metres and number of the skin points that decide together
# Skin gives way a little. What lies deeper than the first number is moved out, so that nothing lies deeper than the second.
HAND, FOREARM = (.004, .010), (.006, .014)
TOUCH, RESTS, LIFTED = (.025, .05), 6, 4      # metres; frames that a rest lasts at least; frames between two rests that are one
REACH, HANGS = .34, .97                       # metres of the wrist from the spine; share of its length from which an arm is straight
_PRESSURE = ContextVar("motion_surface_pressure", default=None)


class Patch:
    """Some points of the skin, carried by the joints like the mesh itself."""

    def __init__(self, ids, points, normals, joints, weights, bind):
        order = np.argsort(-weights[ids], axis=1)[:, :4]
        self.joints = np.take_along_axis(joints[ids], order, 1)
        share = np.take_along_axis(weights[ids], order, 1).astype(float)
        self.share = share/share.sum(axis=1, keepdims=True)
        turned, at = bind[self.joints, :3, :3].swapaxes(-1, -2), bind[self.joints, :3, 3]
        self.points = np.einsum("mkij,mkj->mki", turned, points[ids][:, None]-at)
        self.normals = np.einsum("mkij,mj->mki", turned, normals[ids])
        self.count = len(ids)
        self._maps = {}

    def _map(self, normal):
        """Rows map joint transforms to skin points. Bind coordinates already include the inverse bind pose."""
        try:
            from scipy.sparse import csr_matrix
        except ImportError:
            return None
        if not np.isfinite(self.share).all():
            return None
        row, slot = np.nonzero(self.share)
        joints, column = np.unique(self.joints[row, slot], return_inverse=True)
        # A point gets a translation as well as a rotation. A normal gets only the rotation.
        local = self.normals[row, slot] if normal else np.column_stack((self.points[row, slot], np.ones(len(row))))
        width = local.shape[1]
        values = local*self.share[row, slot, None]
        columns = column[:, None]*width+np.arange(width)
        matrix = csr_matrix((values.ravel(), (np.repeat(row, width), columns.ravel())), shape=(self.count, len(joints)*width))
        return joints, matrix

    def _project(self, turned, xyz=None):
        """One sparse product over all frames. Pack the transforms of just the contributing joints."""
        normal = xyz is None
        if self.count*len(turned) < 2048 or motion_rules.rule() < 12:
            return None
        if not isinstance(turned, np.ndarray) or turned.ndim != 4 or turned.shape[-2] not in (1, 2, 3) or turned.shape[-1] != 3:
            return None
        if not normal and (not isinstance(xyz, np.ndarray) or xyz.shape != turned.shape[:-1]):
            return None
        if normal not in self._maps:
            self._maps[normal] = self._map(normal)
        if self._maps[normal] is None:
            return None
        joints, matrix = self._maps[normal]
        n, axes = turned.shape[0], turned.shape[2]
        # Skipping a zero weight should never hide a nonfinite transform.
        if not np.isfinite(turned).all() or (not normal and not np.isfinite(xyz).all()):
            return None
        packed = np.empty((n, axes, len(joints), 3 if normal else 4))
        packed[..., :3] = turned[:, joints].swapaxes(1, 2)
        if not normal:
            packed[..., 3] = xyz[:, joints].swapaxes(1, 2)
        out = matrix.dot(packed.reshape(n*axes, -1).T).reshape(self.count, n, axes)
        if normal:
            length = np.sqrt(np.einsum("mni,mni->mn", out, out))
            if np.any(length < 1e-12):
                return None
            out /= length[..., None]
        return out.swapaxes(0, 1)

    def points_at(self, turned, xyz):
        posed = self._project(turned, xyz)
        if posed is not None:
            return posed
        return sum(self.share[:, k, None]*(np.einsum("nmij,mj->nmi", turned[:, self.joints[:, k]], self.points[:, k])
                                           + xyz[:, self.joints[:, k]]) for k in range(self.share.shape[1]))

    def normals_at(self, turned):
        posed = self._project(turned)
        if posed is not None:
            return posed
        way = sum(self.share[:, k, None]*np.einsum("nmij,mj->nmi", turned[:, self.joints[:, k]], self.normals[:, k])
                  for k in range(self.share.shape[1]))
        return way/np.linalg.norm(way, axis=-1, keepdims=True)


def thinned(ids, points, size):
    """One point of each cube, the one nearest to its middle."""
    cell = np.floor(points[ids]/size)
    away = np.linalg.norm(points[ids]-(cell+.5)*size, axis=1)
    order = np.lexsort((ids, away))
    _, first = np.unique(cell[order], axis=0, return_index=True)
    return np.sort(ids[order[first]])


@lru_cache(maxsize=1)
def skin():
    """The trunk with what grows out of it, both hands and both forearms, from the mesh that ships with the skeleton."""
    import kimodo
    from compose import skeleton
    data = np.load(Path(kimodo.__file__).parent/"assets/skeletons/somaskel77/skin_standard.npz")
    names, points, faces = data["rig_joint_names"].tolist(), data["bind_vertices"].astype(float), data["faces"]
    if names != list(skeleton(77).bone_order_names):
        raise ValueError("The skin does not belong to this skeleton")
    joints, weights, bind = data["lbs_indices"], data["lbs_weights"], data["bind_rig_transform"].astype(float)
    a, b, c = (points[faces[:, k]] for k in range(3))
    normals = np.zeros_like(points)
    for k in range(3):
        np.add.at(normals, faces[:, k], np.cross(b-a, c-a))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    owner = np.array(names)[joints[np.arange(len(points)), weights.argmax(axis=1)]]
    pick = lambda test, size: thinned(np.flatnonzero([test(name) for name in owner]), points, size)  # noqa: E731
    patch = lambda ids: Patch(ids, points, normals, joints, weights, bind)  # noqa: E731
    trunk, beside = pick(TRUNK.__contains__, .022), pick(BESIDE.__contains__, .025)
    result = dict(names=names, body=patch(np.r_[trunk, beside]), trunk=np.arange(len(trunk)+len(beside)) < len(trunk))
    for side in ("Left", "Right"):
        result[side.lower()] = (patch(pick(lambda name: name.startswith(side+"Hand"), .016)),  # noqa: B023
                                patch(pick((side+"ForeArm").__eq__, .025)))
    return result


class Trunk:
    """The skin of the trunk in the frames of a motion that somebody asks about. Asking again about a frame is quick, and
    finds the skin where it was the first time."""

    def __init__(self, turned, xyz):
        self.turned, self.xyz, self.mine, self.known = turned, xyz, skin()["trunk"], {}

    def learn(self, frames):
        from scipy.spatial import cKDTree
        body, new = skin()["body"], [t for t in dict.fromkeys(map(int, frames)) if t not in self.known]
        for k in range(0, len(new), 128):                      # A long motion does not fit into memory at once.
            part = new[k:k+128]
            rows = zip(part, body.points_at(self.turned[part], self.xyz[part]), body.normals_at(self.turned[part]))
            self.known.update((t, (points.copy(), ways.copy(), cKDTree(points, balanced_tree=False))) for t, points, ways in rows)

    def gaps(self, points, frames):
        """Distance of every point from the skin, below zero inside, the way out there, and whether this skin is the trunk's."""
        motion_cpu_placement.recheck()
        self.learn(frames)
        gap, out, owned = np.empty(points.shape[:2]), np.empty(points.shape), np.empty(points.shape[:2])
        for k, t in enumerate(frames):
            body, ways, tree = self.known[int(t)]
            away, ids = tree.query(points[k], k=NEAR)
            gap[k], share, way, mine = _signed(points[k], body, ways, self.mine, away, ids)
            out[k], owned[k] = np.sum(share[..., None]*way, axis=1), mine
        return gap, out/np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9), owned


def _signed(points, body, ways, owner, away, ids):
    """Keep the same CPU arithmetic no matter which device selected the neighbours."""
    share = np.exp((away[:, :1]**2-away**2)/(2*SPREAD**2))
    share /= share.sum(axis=1, keepdims=True)
    way = ways[ids]
    flat = np.sum(share*np.einsum("mki,mki->mk", points[:, None]-body[ids], way), axis=1)
    # A point in an arm, a thigh or the neck is not in the trunk.
    mine = np.clip((np.sum(share*owner[ids], axis=1)-.3)/.4, 0., 1.)
    gap = np.where(flat < 0, flat*mine*mine*(3.-2.*mine), np.maximum(flat, away[:, 0]-SPREAD))
    return gap, share, way, mine


def _weights(gap, soft=.003):
    least = gap.min(axis=1)
    share = np.exp((least[:, None]-gap)/soft)
    share /= share.sum(axis=1, keepdims=True)
    return least, share


def closest(gap, out, soft=.003):
    """The least distance of each frame and the way out of its point. Points about as close share the way."""
    least, share = _weights(gap, soft)
    way = np.sum(share[..., None]*out, axis=1)
    return least, way/np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9), share


def excess(depth, give):
    """How far something this deep has to come out. It sets in softly."""
    low, high = give
    over = np.maximum(0., depth-low)
    return over-(high-low)*(1.-np.exp(-over/(high-low)))


def arm_gaps(trunk, turned, xyz, side, frames=None):
    """For the hand and the forearm of one side: distance from the trunk, the way out, and the place on the arm that is
    closest. frames says which frames of the trunk the rows of turned and xyz are."""
    rows = []
    for patch in skin()[side]:
        points = patch.points_at(turned, xyz)
        gap, out, _ = trunk.gaps(points, range(len(points)) if frames is None else frames)
        least, way, share = closest(gap, out)
        rows.append((least, way, np.sum(share[..., None]*points, axis=1)))
    return rows


def standing_off(trunk, turned, xyz, side, frames):
    """How far a hand is from the trunk, and how much it rests there: 1 up to 4 cm away, nothing from 14 cm or next to
    an arm, a thigh or the neck."""
    gap, out, owned = trunk.gaps(skin()[side][0].points_at(turned, xyz), frames)
    least, _, share = closest(gap, out)
    x = np.clip((.14-least)/.1, 0., 1.)
    return least, x*x*(3.-2.*x)*np.sum(share*owned, axis=1)


def near_trunk(xyz, sides=("Left", "Right")):
    """Frames in which a lower arm is close enough to the trunk to ask about the skin."""
    near = np.zeros(len(xyz), bool)
    names = skin()["names"]
    for side in sides:
        arm = xyz[:, [names.index(side+"ForeArm"), names.index(side+"Hand")]]
        for point in (arm[:, 0], arm.mean(axis=1), arm[:, 1]):
            for bone in ("Hips", "Spine2", "Chest"):
                near |= np.linalg.norm(point-xyz[:, names.index(bone)], axis=1) < .4
    return near


def resting(turned, xyz, taken=(), loop=False):
    """Windows in which a hand lies on the trunk, found in the motion itself: on the belt, the waist, the chest, the back.

    A hand comes to rest at the first distance and leaves at the second. Shorter touches are a hand that passes by, and
    a straight arm only hangs there. taken are the windows somebody asked for, they stay free. In a loop the last frame
    is the first one again.
    """
    rows, names, count = [], skin()["names"], len(xyz)
    low, high = (xyz[:, names.index(name)] for name in ("Hips", "Chest"))
    line = high-low
    for side in ("left", "right"):
        arm = [xyz[:, names.index(side.capitalize()+name)] for name in ("Arm", "ForeArm", "Hand")]
        along = np.clip(((arm[2]-low)*line).sum(1)/np.maximum((line*line).sum(1), 1e-9), 0., 1.)
        bent = np.linalg.norm(arm[2]-arm[0], axis=1) < HANGS*(np.linalg.norm(arm[1]-arm[0], axis=1)+np.linalg.norm(arm[2]-arm[1], axis=1))
        busy = np.flatnonzero(bent & (np.linalg.norm(arm[2]-low-line*along[:, None], axis=1) < REACH))
        gap, rests = np.full(count, np.inf), np.zeros(count)
        for k in range(0, len(busy), 128):                     # The skin of a long motion does not fit into memory at once.
            part = busy[k:k+128]
            gap[part], rests[part] = standing_off(Trunk(turned[part], xyz[part]), turned[part], xyz[part], side, range(len(part)))
        sure, still = (gap < TOUCH[0]) & (rests > .5), (gap < TOUCH[1]) & (rests > .2)
        free = np.ones(count, bool)
        for row in taken:
            if row["joint"] == side+"-hand":
                free[max(0, row["startFrame"]):max(0, row["endFrame"])] = False
        turn = count-1 if loop and still[0] and still[-1] and not still.all() else 0
        if turn:
            # Begin where the hand is away, so that a rest over the seam is one.
            turn = int(np.flatnonzero(~still)[0])
            sure, still = (np.r_[x[turn:-1], x[:turn+1]] for x in (sure, still))
        edge, spans = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0])), []
        for a, b in zip(edge[::2].tolist(), edge[1::2].tolist()):
            if not sure[a:b].any():
                continue
            if spans and a-spans[-1][1] <= LIFTED:
                spans[-1][1] = b
            else:
                spans.append([a, b])
        found = np.zeros(count, bool)
        for a, b in spans:
            if b-a >= RESTS:
                frames = np.arange(a, b)+turn
                found[frames if not turn else frames % (count-1)] = True
        if turn:
            found[-1] = found[0]
        edge = np.flatnonzero(np.diff(np.r_[0, (found & free).astype(int), 0]))
        rows += [dict(joint=side+"-hand", startFrame=a, endFrame=b, body=True, found=True) for a, b in zip(edge[::2].tolist(), edge[1::2].tolist())]
    return rows


def depths(turned, xyz):
    """How deep every hand and forearm is inside the trunk in each frame, and where."""
    busy, result = np.flatnonzero(near_trunk(xyz)), {}
    remote = _PRESSURE.get()
    if remote is not None:
        report = remote(turned, xyz, busy)
        if report is not None:
            return report
    trunk = Trunk(turned[busy], xyz[busy]) if len(busy) else None
    for side in ("left", "right"):
        rows = arm_gaps(trunk, turned[busy], xyz[busy], side) if trunk else [(np.zeros(0), None, np.zeros((0, 3)))]*2
        for part, (least, _, spot) in zip(("hand", "forearm"), rows):
            depth, where = np.zeros(len(xyz)), np.zeros((len(xyz), 3))
            depth[busy], where[busy] = np.maximum(0., -least), spot
            result[side, part] = depth, where
    return result
