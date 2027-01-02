"""Still pictures of a take with everything around it: several views and frames on one sheet, within seconds.

The body is the real skin of the reference skeleton. Solids are drawn with their shape, see-through where they hide the body.
What lies too deep in something is red, what touches is green. Views are chosen for judging an interaction.
"""
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

import motion_chains
import motion_skin
from motion_around import FPS
from motion_clearance import thickness
from motion_solids import Solid, across, kind_of

CLOSE = {"left-hand": .55, "right-hand": .55, "left-foot": .8, "right-foot": .8, "head": .75}      # metres that a close view shows
WIDTH, GAP = 1600, 6
ANGLE = 32.                                    # degrees that a perspective view sees from side to side
BACKGROUND, FLOOR, GRID = (.80, .82, .85), (.98, .98, .98), (.60, .63, .68)
# Clay: trunk and head, the left limbs, the right limbs, too deep in something, touching something, in it as far as the checks let it pass.
BODY = ((.80, .74, .66), (.36, .60, .74), (.87, .58, .34), (.90, .04, .05), (.25, .72, .30), (.58, .22, .74))
DEEP, TOUCH, WITHIN = 3, 4, 5
SKIN, STUCK, THIN = .006, .05, .05             # metres: this near is a touch, this deep is wrong whatever the checks say, this thin is no volume
KINDS = dict(seat=(.47, .33, .26), back=(.52, .38, .30), handle=(.93, .78, .22), wheel=(.22, .24, .28), panel=(.42, .53, .68), glass=(.60, .80, .86),
             floor=(.50, .51, .53), frame=(.52, .56, .62), body=(.60, .62, .66))
STILL, MOVES, HELD = (.62, .65, .70), (.45, .57, .74), (.93, .78, .22)
MATE, NEARBY = (.66, .62, .74), 2.2            # colour of a partner, and metres within which one belongs into the picture
GHOST, SMALL = .13, .45                        # how much is left of a solid that hides the body, and of a small one


def unit(way):
    way = np.asarray(way, float)
    return way/max(np.linalg.norm(way), 1e-9)


def towards(yaw, pitch):
    """The way from the target to a camera that looks at the front of someone who faces `yaw`. Degrees."""
    a, b = math.radians(yaw), math.radians(pitch)
    return np.array([math.sin(a)*math.cos(b), math.sin(b), math.cos(a)*math.cos(b)])


def looking(at, target, up=(0., 1., 0.)):
    """The axes of a camera: right, up and back."""
    back = unit(np.asarray(at, float)-target)
    up = np.asarray(up, float) if abs(back @ unit(up)) < .999 else np.array([0., 0., 1.])
    right = unit(np.cross(up, back))
    return right, np.cross(back, right), back


class Views:
    """The cameras of one stage."""

    def __init__(self, stage, frames):
        self.stage, self.frames = stage, frames
        hips = stage.joint("Hips")
        half = max(1, round(.3*FPS))
        soft = np.pad(hips, ((half, half), (0, 0)), mode="edge")
        weights = np.hanning(2*half+3)[1:-1]
        self.path = np.stack([np.convolve(soft[:, k], weights/weights.sum(), "valid") for k in range(3)], axis=1)
        # Partners who are close by belong into the picture, and so do hair, capes and ropes.
        near = [other.xyz for other in stage.partners.values() if np.linalg.norm(other.joint("Hips")-hips, axis=1)[self.frames].min() < NEARBY]
        self.points = np.concatenate([stage.xyz, *near, *(row["at"] for row in stage.loose)], axis=1)
        self.heading = self._headings()

    def _headings(self):
        """Degrees that the hips face in every frame, smoothed. While they point up or down the last heading stays."""
        front, left = self.stage.turned[:, 0, :, 2], self.stage.turned[:, 0, :, 0]
        front = np.where(np.abs(front[:, 1:2]) > .8, np.stack((-left[:, 2], 0*left[:, 0], left[:, 0]), axis=1), front)
        yaw = np.unwrap(np.arctan2(front[:, 0], front[:, 2]))
        half = max(1, round(.4*FPS))
        weights = np.hanning(2*half+3)[1:-1]
        return np.degrees(np.convolve(np.pad(yaw, half, mode="edge"), weights/weights.sum(), "valid"))

    def eye(self, spec, frame):
        """Camera of one cell. spec is a name of motion_views.NAMES or a camera of the caller."""
        name = spec if isinstance(spec, str) else spec.get("name", "camera")
        if not isinstance(spec, str):
            return self._own(spec, frame)
        if name in CLOSE:
            return self._close(name, frame)
        start = self.heading[self.frames[0]]
        if name == "top":
            return self._whole(frame, np.array([0., 1., 0.]), up=(0., 0., 1.), flat=True)
        if name == "section":
            return self._section(frame)
        if name in ("opening", "inside"):
            return self._portal(name, frame)
        yaw = dict(front=start+35, side=start+90, back=start+215, follow=self.heading[frame]+35)[name]
        return self._whole(frame, towards(yaw, 6 if name == "side" else 15), flat=name == "side")

    def _span(self, right, up, still):
        """The middle over the pelvis path and the size that keep the body of all shown frames in the picture."""
        base = np.zeros((len(self.frames), 3)) if still else self.path[self.frames]*[1., 0., 1.]
        points = self.points[self.frames]-base[:, None]
        u, v = points @ right, points @ up
        wide, high = np.ptp(u)+.35, np.ptp(v)+.35
        middle = right*(u.min()+u.max())/2+up*(v.min()+v.max())/2
        return base, middle, wide, high

    def _whole(self, frame, back, up=(0., 1., 0.), flat=False, room=1.12):
        right, above, back = looking(np.asarray(back, float), np.zeros(3), up)
        still = np.ptp(self.path[self.frames][:, [0, 2]], axis=0).max() < 1.6
        base, middle, wide, high = self._span(right, above, still)
        where = (base[self.frames.index(frame)] if not still else 0.)+middle
        depth = self.points[frame].mean(axis=0) @ back
        return dict(target=where+back*(depth-where @ back), right=right, up=above, back=back, wide=wide*room, high=high*room, flat=flat)

    def _section(self, frame):
        """From the side, with everything nearer than the middle of the body cut off."""
        stage, rests = self.stage, np.zeros(self.stage.n, bool)
        for a, b in zip(stage.poses, [*stage.poses[1:], None]):
            if any(text.startswith("pelvis") for text in a.get("support", ())):
                rests[a["frame"]:b["frame"] if b else None] = True
        some = np.flatnonzero(rests) if rests.any() else np.array(self.frames)
        yaw = float(np.median(self.heading[some]))
        sides = [towards(yaw+turn, 4) for turn in (90, -90)]
        # From the side where the body comes from: there is the opening.
        hips = stage.joint("Hips")
        back = max(sides, key=lambda way: float((hips[0]-hips[some].mean(axis=0)) @ way)+.05*(way is sides[0]))
        eye = self._whole(frame, back, flat=True)
        flat = unit(back*[1., 0., 1.])
        return dict(eye, cut=(-flat, float(-flat @ hips[frame])))

    def portal(self):
        """Middle and outward way of the opening that a turning or sliding leaf closes, or the way from the things to the body."""
        stage, best = self.stage, None
        for row in stage.objects:
            leaves = [s for s in stage.placed.solids if s.carrier == row["name"] and not s.ghost]
            if not leaves or row.get("held") or row["name"] not in stage.moving:
                continue
            leaf = max(leaves, key=lambda s: float(np.sort(np.ptp(s.corners, axis=0))[1:].prod()))
            spin, shift = stage.placed.way(leaf, stage.n)
            way = np.einsum("nij,j->ni", spin, leaf.middle)+shift-leaf.middle
            far = np.linalg.norm(way, axis=1).max()
            if far > .15 and (best is None or far > best[0]):
                size, axes = (leaf.half, leaf.turned.T) if leaf.shape == "box" else (np.ptp(leaf.corners, axis=0), np.eye(3))
                normal = axes[int(np.argmin(size))]
                out = way[np.linalg.norm(way, axis=1).argmax()] @ normal
                best = far, leaf.middle, unit(normal*[1., 0., 1.])*(1. if out >= 0 else -1.)
        if best and np.linalg.norm(best[2]) > .5:
            return best[1], best[2]
        solids = [s for s in stage.placed.solids if not s.ghost]
        hips = stage.joint("Hips")
        middle = np.mean([s.middle for s in solids], axis=0) if solids else hips.mean(axis=0)
        way = (hips[0]-middle)*[1., 0., 1.]
        return middle, unit(way) if np.linalg.norm(way) > .1 else towards(self.heading[0], 0)

    def _portal(self, name, frame):
        middle, out = self.portal()
        yaw = math.degrees(math.atan2(out[0], out[2]))
        eye = self._whole(frame, towards(yaw+(-22 if name == "opening" else 180+14), 12))
        return eye

    def _close(self, name, frame):
        stage = self.stage
        side, _, part = name.partition("-")
        cap = side.capitalize()
        joints = dict(hand=[f"{cap}Hand", f"{cap}HandMiddle1", f"{cap}HandMiddle3", f"{cap}HandIndex3", f"{cap}HandThumb3"], foot=[f"{cap}Foot", f"{cap}ToeBase"]).get(
            part, ["Head", "HeadEnd"])
        spots = np.stack([stage.joint(joint) for joint in joints], axis=1)
        back = self._clear(name, spots, frame)
        right, up, back = looking(back, np.zeros(3))
        size = CLOSE[name]*max(1., stage.size)
        return dict(target=spots[frame].mean(axis=0), right=right, up=up, back=back, wide=size, high=size, flat=False)

    def _clear(self, name, spots, frame):
        """The way from which most of these spots can be seen in all shown frames, not from below."""
        known = self.__dict__.setdefault("_ways", {})
        if name not in known:
            low, high = (8, 30) if name.endswith("foot") else (-10, 55)
            ways = [towards(yaw, pitch) for yaw in range(0, 360, 24) for pitch in sorted({low, (low+high)//2, high})]
            known[name] = max(ways, key=lambda way: self._seen(way, spots, name))
        return known[name]

    def _seen(self, way, spots, name):
        """Share of the spots that nothing of the body stands before. Solids count less, because they are drawn see-through."""
        stage, share = self.stage, 0.
        steps = np.linspace(.09, 1.4, 14)[:, None, None]*way
        limbs = _limbs(stage)
        side, _, part = name.partition("-")
        for f in self.frames[::max(1, len(self.frames)//6)]:
            rays = (spots[f]+steps).reshape(-1, 3)
            other = np.array([p for p in range(len(limbs.radii)) if p not in limbs.own.get(name, ())])
            gap = np.linalg.norm(rays[:, None]-limbs.points[f, other][None], axis=2)-limbs.radii[other]*1.1
            hidden = (gap.min(axis=1) < 0).reshape(14, -1).any(axis=0)
            share += 1.-hidden.mean()
            for solid in stage.placed.solids:
                if not solid.ghost and kind_of(solid) != "handle":
                    at = stage.placed.way(solid, stage.n)
                    local = rays if at is None else (rays-at[1][f]) @ at[0][f]
                    share -= .12*(solid.distance(local).reshape(14, -1) < 0).any(axis=0).mean()
        # The back of a hand hides its fingers.
        if part == "hand":
            share += .5*float(np.mean([abs(way @ stage.turned[f, stage.names.index(side.capitalize()+"Hand"), :, 2]) for f in self.frames]))
        return share-.2*abs(way[1])

    def _own(self, spec, frame):
        """A camera that the caller placed, or an orbit around a joint or a point."""
        target = spec.get("target", spec.get("lookAt"))
        spot = self.stage.joint(_joint(target))[frame] if isinstance(target, str) else (
            np.array(target, float) if target is not None else self.path[frame])
        if "position" in spec:
            at = np.array(spec["position"], float)
            right, up, back = looking(at, spot)
            wide = 2*np.linalg.norm(at-spot)*math.tan(math.radians(spec.get("angleDegrees", 50.))/2)
            return dict(target=spot, at=at, right=right, up=up, back=back, wide=wide, high=wide*.8, flat=False, angle=spec.get("angleDegrees", 50.))
        back = towards(spec.get("yawDegrees", 35.), spec.get("pitchDegrees", 12.))
        # A direction alone asks for a view of the action. Preserve manual framing
        # for named joints, fixed points, close-ups and pelvis-relative cuts.
        if target is None and "widthMetres" not in spec and not spec.get("cut"):
            return self._whole(frame, back, flat=spec.get("flat", False))
        right, up, back = looking(back, np.zeros(3))
        wide = spec.get("widthMetres", 1.2)
        eye = dict(target=spot, right=right, up=up, back=back, wide=wide, high=wide*.8, flat=spec.get("flat", False))
        if spec.get("cut"):
            flat = unit(back*[1., 0., 1.])
            eye["cut"] = -flat, float(-flat @ spot)
        return eye


JOINTS = {"left-hand": "LeftHandMiddle1", "right-hand": "RightHandMiddle1", "left-foot": "LeftFoot", "right-foot": "RightFoot", "pelvis": "Hips", "head": "Head",
          "chest": "Chest", "left-knee": "LeftShin", "right-knee": "RightShin", "left-elbow": "LeftForeArm", "right-elbow": "RightForeArm"}


def _joint(name):
    return JOINTS.get(name, name)


def _limbs(stage):
    if not hasattr(stage, "_picture_limbs"):
        from motion_clearance import Limbs
        import motion_readback
        limbs = Limbs(stage.tracks, stage.sk, motion_readback._BODY, stage.size)
        limbs.own = {}
        for side in ("left", "right"):
            limbs.own[f"{side}-hand"] = {*limbs.parts[f"{side}-hand"], *limbs.parts[f"{side}-arm"][-7:]}
            limbs.own[f"{side}-foot"] = {*limbs.parts[f"{side}-foot"], *limbs.parts[f"{side}-leg"][-7:]}
        limbs.own["head"] = {*limbs.parts["head"], *limbs.parts["torso"][-5:]}
        stage._picture_limbs = limbs
    return stage._picture_limbs


def place(eye, aspect):
    """Where the camera stands and how much it sees, for a cell this much higher than wide."""
    wide = max(eye["wide"], eye["high"]/aspect)
    row = dict(right=eye["right"].tolist(), up=eye["up"].tolist(), back=eye["back"].tolist(), wide=float(wide))
    if eye["flat"]:
        return dict(row, at=(eye["target"]+eye["back"]*20.).tolist(), span=float(wide), near=.05, far=60.)
    angle = eye.get("angle", ANGLE)
    away = np.linalg.norm(eye["at"]-eye["target"]) if "at" in eye else wide/2/math.tan(math.radians(angle)/2)
    return dict(row, at=(eye["target"]+eye["back"]*away).tolist(), angle=angle, near=.03, far=float(away+40.))


def project(points, eye, size):
    """Pixels of points of the scene in a cell, and how far they are in front of the camera."""
    way = np.asarray(points, float)-eye["at"]
    x, y, z = way @ eye["right"], way @ eye["up"], -(way @ np.array(eye["back"]))
    if "span" in eye:
        scale = size[0]/eye["span"]
    else:
        scale = size[0]/2/math.tan(math.radians(eye["angle"])/2)/np.maximum(z, 1e-3)
    return np.stack((size[0]/2+x*scale, size[1]/2-y*scale), axis=-1), z


def hiding(stage, frame, eye, size, wrong=()):
    """How much is left of every solid in this cell: see-through where it stands before the body or has a part of it inside."""
    limbs, at = _limbs(stage), np.array(eye["at"])
    spots = limbs.points[frame]
    pixel, front = project(spots, eye, size)
    seen = (front > 0) & (pixel > -10).all(axis=1) & (pixel < np.array(size)+10).all(axis=1)
    spots = spots[seen] if seen.any() else spots
    way = at-spots if "span" not in eye else np.tile(np.array(eye["back"])*6., (len(spots), 1))
    long = np.minimum(np.linalg.norm(way, axis=1), 6.)
    rays = spots[:, None]+(way/np.linalg.norm(way, axis=1, keepdims=True))[:, None]*np.linspace(.0, 1., 40)[None, :, None]**1.5*long[:, None, None]
    alpha, pierced = [], {row["obstacle"] for row in wrong if "obstacle" in row and row["startFrame"] <= frame < row["endFrame"]}
    for solid in stage.placed.solids:
        place_ = stage.placed.way(solid, stage.n)
        back = lambda points: points if place_ is None else (points-place_[1][frame]) @ place_[0][frame]  # noqa: B023,E731
        blocked = float((solid.distance(back(rays)) < 0).any(axis=1).mean())
        # A bar or a rim hides little, and nobody would find it again if it were gone.
        small = np.sort(solid.bounds[1]-solid.bounds[0])[1] < .16 or solid.shape in ("ring", "capsule") and thickness(solid) < .09
        if "span" not in eye and solid.distance(back(at[None]))[0] < .05:
            alpha.append(0.)
        elif kind_of(solid) == "glass":
            alpha.append(.22)
        elif solid.name in pierced:
            alpha.append(SMALL if small else GHOST)
        elif solid.ghost or small or blocked <= .03:
            alpha.append(1. if blocked <= .2 else SMALL)
        else:
            alpha.append(GHOST)
    return alpha


# ---------------------------------------------------------------- meshes

def flat_faces(faces):
    return dict(faces=np.array([k for face in faces for k in face], np.int32), sizes=np.array([len(face) for face in faces], np.int32))


def bars(lines, radius):
    """Thin square bars along lines, as one mesh."""
    points, faces = [], []
    for a, b in lines:
        a, b = np.asarray(a, float), np.asarray(b, float)
        if np.linalg.norm(b-a) < 1e-6:
            continue
        one, other = across(b-a)
        k = len(points)
        points += [end+radius*(x*one+y*other) for end in (a, b) for x, y in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        faces += [[k, k+3, k+2, k+1], [k+4, k+5, k+6, k+7], *([k+i, k+(i+1) % 4, k+4+(i+1) % 4, k+4+i] for i in range(4))]
    return np.array(points if points else np.zeros((0, 3))), faces


def creases(points, faces, least=30.):
    """The edges of a mesh where its faces bend by more than `least` degrees."""
    normals, edges = [], {}
    for face in faces:
        a, b, c = (points[face[k]] for k in (0, 1, 2))
        normals.append(unit(np.cross(b-a, c-a)))
    for i, face in enumerate(faces):
        for a, b in zip(face, [*face[1:], face[0]]):
            edges.setdefault((min(a, b), max(a, b)), []).append(i)
    limit = math.cos(math.radians(least))
    return [(points[a], points[b]) for (a, b), owners in edges.items() if len(owners) < 2 or normals[owners[0]] @ normals[owners[1]] < limit]


def cut_off(points, normal, offset):
    """The part of a hull on the side where normal @ x + offset <= 0, as points of a new hull, or None."""
    from scipy.spatial import ConvexHull, QhullError
    height = points @ normal+offset
    if (height <= 1e-6).all():
        return points
    if (height >= -1e-6).all():
        return None
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    rows = [points[height <= 0]]
    for simplex in hull.simplices:
        for a, b in zip(simplex, np.roll(simplex, 1)):
            if height[a]*height[b] < 0:
                t = height[a]/(height[a]-height[b])
                rows.append((points[a]+t*(points[b]-points[a]))[None])
    rows = np.unique(np.concatenate(rows).round(5), axis=0)
    return rows if len(rows) >= 4 else None


def grid_of(stage, views):
    """A floor under all that is shown with a line every half metre."""
    points = [stage.xyz.reshape(-1, 3)]
    for solid in stage.placed.solids:
        points.append(solid.corners)
    points = np.concatenate(points)
    low, high = np.floor(points.min(axis=0)-1.), np.ceil(points.max(axis=0)+1.)
    low, high = np.maximum(low, points.min(axis=0)-8), np.minimum(high, points.max(axis=0)+8)
    y = stage.ground
    x0, x1, z0, z1 = low[0], high[0], low[2], high[2]
    plane = np.array([[x0, y-.004, z0], [x0, y-.004, z1], [x1, y-.004, z1], [x1, y-.004, z0]])
    lines = [((x, y, z0), (x, y, z1)) for x in np.arange(math.ceil(x0*2)/2, x1+.01, .5)]+[((x0, y, z), (x1, y, z)) for z in np.arange(math.ceil(z0*2)/2, z1+.01, .5)]
    if len(lines) > 160:
        lines = lines[::4]
    return (plane, [[0, 1, 2, 3]]), bars(lines, .003)


def sweep(stage):
    """The floor that a turning or sliding part passes over, as a flat shape."""
    from scipy.spatial import ConvexHull, QhullError
    points, faces = [], []
    for row in stage.objects:
        leaves = [s for s in stage.placed.solids if s.carrier == row["name"] and not s.ghost]
        if row.get("held") or not leaves or row["name"] not in stage.moving:
            continue
        spin, at = stage.moving[row["name"]]
        if np.linalg.norm(at-at[0], axis=1).max() < .02 and np.abs(spin-spin[0]).max() < .02:
            continue
        leaf = max(leaves, key=lambda s: float(np.ptp(s.corners, axis=0).max()))
        way = stage.placed.way(leaf, stage.n)
        some = np.unique(np.linspace(0, stage.n-1, min(stage.n, 90)).astype(int))
        rows = np.einsum("nij,kj->nki", way[0][some], leaf.corners)+way[1][some][:, None]
        for a, b in zip(rows, rows[1:]):
            flat = np.concatenate((a, b))[:, [0, 2]]
            try:
                order = ConvexHull(flat).vertices
            except QhullError:
                continue
            k = len(points)
            points += [(flat[i, 0], stage.ground+.004, flat[i, 1]) for i in order]
            faces.append(list(range(k, k+len(order)))[::-1])
    return (np.array(points), faces) if faces else None


def trail(stage, name, frame, reach=12):
    """The way that a hand or a foot takes around this frame, as a thin line."""
    joint = dict(hand="HandMiddle1", foot="ToeBase").get(name.partition("-")[2])
    if not joint:
        return None
    track = stage.joint(name.partition("-")[0].capitalize()+joint)[max(0, frame-reach):frame+reach+1]
    lines = [(a, b) for a, b in zip(track, track[1:]) if np.linalg.norm(b-a) > 1e-4]
    return bars(lines, .003) if lines else None


# ---------------------------------------------------------------- the colours of the body

def region(name):
    """Estimated intersections name a segment in words. The mesh uses a side and a skin region."""
    if name in motion_skin.PARTS:
        return name
    side, _, segment = name.partition(" ")
    limb = {"upper arm": "arm", "forearm": "arm", "hand": "hand", "thigh": "leg", "shin": "leg", "foot": "foot"}.get(segment)
    return side+"-"+limb if side in ("left", "right") and limb else None


def paint(stage, frame, wrong):
    """Colour number of every triangle of the skin: red where it is too deep in something, green where it only touches.

    wrong are the rows of the checks. What is in a solid without one of them is purple, never green: a sheet must not show a body that is
    stuck as good contact. Something thin has no depth, so a limb that goes through it is red on both sides of it."""
    data, points = motion_skin.body(), stage.skin(frame)
    part = data["part"]
    names = np.array(motion_skin.PARTS)[part]
    tone = np.where(np.char.startswith(names, "left"), 1, np.where(np.char.startswith(names, "right"), 2, 0))
    low, high = points.min(axis=0)-.05, points.max(axis=0)+.05
    for solid in stage.placed.solids:
        if solid.ghost:
            continue
        way = stage.placed.way(solid, stage.n)
        local = points if way is None else (points-way[1][frame]) @ way[0][frame]
        a, b = solid.bounds
        near = ((local > a-.02) & (local < b+.02)).all(axis=1)
        if not near.any():
            continue
        gap = np.full(len(points), 1.)
        gap[near] = solid.distance(local[near])
        bad = np.isin(names, [row["part"] for row in wrong if row.get("obstacle") == solid.name and row["startFrame"] <= frame < row["endFrame"]])
        reach = .025*stage.size if thickness(solid) < THIN else 0.
        deep = (gap < reach) & bad | (gap < -STUCK*stage.size)
        for number, where in ((TOUCH, (np.abs(gap) <= SKIN) & ~bad & (tone < DEEP)), (WITHIN, (gap < -SKIN) & (tone != DEEP)), (DEEP, deep)):
            tone[where] = number
    for row in wrong:
        if "into" in row and row["startFrame"] <= frame < row["endFrame"]:
            import motion_selfclip
            target = region(row["into"])
            if target:
                tone[motion_selfclip.within(row["part"], target, points, row["at"], stage.size)] = DEEP
    corners = tone[data["faces"]]
    # A triangle has the colour of a limb unless two of its corners say otherwise.
    limb = np.where(corners[:, 0] < DEEP, corners[:, 0], np.where(corners[:, 1] < DEEP, corners[:, 1], corners[:, 2]))
    for number in (TOUCH, WITHIN):
        limb = np.where((corners == number).sum(axis=1) > 1, number, limb)
    limb = np.where((limb >= DEEP) & ((corners == TOUCH).sum(axis=1) < 2) & ((corners == WITHIN).sum(axis=1) < 2), WITHIN, limb)
    return np.where((corners == DEEP).any(axis=1), DEEP, limb).astype(np.uint8)


def colour(stage, solid):
    kind = kind_of(solid)
    if kind in KINDS:
        return KINDS[kind]
    row = next((row for row in stage.objects if row["name"] == solid.carrier), None)
    return STILL if row is None else HELD if row.get("held") else MOVES


# ---------------------------------------------------------------- the sheet

def cells_of(stage, views, frames):
    """One cell per view and frame: the camera and what it shows."""
    cameras, cells = Views(stage, sorted(set(frames))), []
    for i, spec in enumerate(views):
        name = spec if isinstance(spec, str) else spec.get("name", "camera")
        eyes = [cameras.eye(spec, frame) for frame in frames]
        aspect = float(np.clip(max(e["high"] for e in eyes)/max(e["wide"] for e in eyes), .72, 1.25))
        whole = (spec in ("front", "side", "back", "follow", "top") if isinstance(spec, str) else
                 not ({"widthMetres", "target", "lookAt", "position"} & spec.keys() or spec.get("cut")))
        if whole:
            # A projected near hand or head can leave the orthographic bounds at
            # steep angles. Solve the perspective inequalities at the final cell
            # aspect and keep one width over the row to avoid camera pumping.
            margin = .09 * stage.size
            wide = max(max(e["wide"], e["high"]/aspect) for e in eyes)
            for f, e in zip(frames, eyes):
                offset = cameras.points[f]-e["target"]
                horizontal = np.abs(offset @ e["right"])+margin
                vertical = (np.abs(offset @ e["up"])+margin)/aspect
                depth = 0. if e["flat"] else (offset @ e["back"]+margin)*math.tan(math.radians(ANGLE)/2)
                wide = max(wide, float(2*np.max(np.maximum(horizontal, vertical)+depth)))
            for eye in eyes:
                eye["wide"] = wide
        cells.extend(dict(row=i, view=name, frame=frame, eye=eye, aspect=aspect) for frame, eye in zip(frames, eyes))
    return cells


def layout(cells, foot=0, width=WIDTH, high=WIDTH):
    """How many cells stand side by side and how wide they are. Every view starts a new line. Readers scale a sheet down whose longer
    side has more than about 1600 pixels, so the cells are as large as fits into that."""
    views, best = {}, None
    for cell in cells:
        views.setdefault(cell["row"], []).append(cell["aspect"])
    minimum = 2 if any(c.get("paired") for c in cells) and max(map(len, views.values())) >= 2 else 1
    for columns in range(minimum, max(map(len, views.values()))+1):
        lines = {row: -(-len(rows)//columns) for row, rows in views.items()}
        wide = min(560, (width-GAP*(columns+1))//columns, int((high-30-sum(lines.values())*(foot+GAP))/sum(lines[row]*rows[0] for row, rows in views.items())))
        if best is None or wide > best[1]+8 or wide >= best[1]-8 and sum(lines.values()) < best[2]:
            best = columns, max(120, wide), sum(lines.values())
    return best[:2]


def draw(stage, cells, folder, widths, wrong=(), engine=None, calm=None, fast=None):
    """Render the cells, each this wide, into the folder and return their pictures, in order. calm are rows of cells that follow each other in a film."""
    import cv2
    frames = sorted({cell["frame"] for cell in cells})
    solids = stage.placed.solids
    arrays, extras = {}, {}
    arrays["body"] = np.stack([stage.skin(f) for f in frames]).astype(np.float32)
    arrays["paint"] = np.stack([paint(stage, f, wrong) for f in frames])
    arrays["faces"] = motion_skin.body()["faces"].astype(np.int32)
    mates = list(stage.partners.values())
    for k, mate in enumerate(mates):
        arrays[f"mate{k}"] = np.stack([mate.skin(f) for f in frames]).astype(np.float32)
    if stage.loose:
        points, triangles, kinds = motion_chains.surface([dict(row, at=row["at"][frames]) for row in stage.loose])
        arrays.update(loose=points.astype(np.float32), looseFaces=triangles.astype(np.int32), looseTones=np.array([list(motion_chains.COLORS).index(kind) for kind in kinds], np.uint8))
    places = np.tile(np.eye(3, 4), (len(frames), max(1, len(solids)), 1, 1))
    rows = []
    for k, solid in enumerate(solids):
        points, faces = solid.mesh()
        _put(arrays, f"solid{k}", points, faces)
        smooth = solid.shape in ("capsule", "ring")
        lines = [] if smooth else creases(points, faces)
        _put(arrays, f"wide{k}", *bars(lines, .004))
        _put(arrays, f"near{k}", *bars(lines, .0015))
        way = stage.placed.way(solid, stage.n)
        if way is not None:
            places[:, k, :, :3], places[:, k, :, 3] = way[0][frames], way[1][frames]
        tone = colour(stage, solid)
        rows.append(dict(name=f"Solid {k}", color=tone, edge=[.35*v for v in tone], smooth=smooth))
    arrays["places"] = places
    plane, grid = grid_of(stage, cells)
    _put(arrays, "floorF", *plane)
    _put(arrays, "floorG", *grid)
    plan = []
    for cell, wide in zip(cells, widths):
        size = [wide, round(wide*cell["aspect"])]
        eye = place(cell["eye"], cell["aspect"])
        alpha, cuts, names = hiding(stage, cell["frame"], eye, size, wrong), [], []
        if cell.get("reveal"):
            alpha = [min(value, .17) if solid.carrier == cell["reveal"] else value
                     for value, solid in zip(alpha, solids)]
        if "palmHull" in cell or "palmFace" in cell:
            # An overhead shelf can obscure the entire hand. This is an
            # isolated measurement view, never a change to the scene views.
            alpha = [.20 if solid.name == cell["palmSolid"] else 0. for solid in solids]
        if cell.get("seatSolid"):
            alpha = [min(value, .30) if solid.name == cell["seatSolid"] else value
                     for value, solid in zip(alpha, solids)]
        if "cut" in cell["eye"]:
            alpha, cuts = _cut(arrays, stage, cell["frame"], cell["eye"]["cut"], alpha)
        if cell["view"] == "top" and "sweep" not in extras and (mesh := sweep(stage)):
            _put(arrays, "extrasweep", *mesh)
            extras["sweep"] = dict(color=(.95, .80, .30), alpha=.45)
        if cell["view"] == "top" and "sweep" in extras:
            names.append("sweep")
        if cell["view"] in CLOSE and "at" not in cell and (mesh := trail(stage, cell["view"], cell["frame"])):
            name = f"{cell['view']}{cell['frame']}"
            _put(arrays, "extra"+name, *mesh)
            extras[name] = dict(color=(.15, .15, .2), alpha=.8)
            names.append(name)
        cell.update(size=size, shot=eye)
        plan.append(dict(size=size, pose=frames.index(cell["frame"]), mates=[seen_past(stage, mate, cell) for mate in mates], eye=eye, alpha=alpha, cuts=cuts, extras=names, near=int(eye["wide"] < 1.3),
                         floor=eye["back"][1] > -.02))
    for row in (calm or {}).values():
        ids = [k for k, cell in enumerate(cells) if any(cell is other for other in row)]
        for k, alpha in zip(ids, steady([plan[k]["alpha"] for k in ids]) if solids else ()):
            plan[k]["alpha"] = alpha.tolist()
    folder = Path(folder)
    np.savez(folder / "picture.npz", **arrays)
    scene = dict(cells=plan, solids=rows, extras=extras, background=BACKGROUND, floorColor=FLOOR, gridColor=GRID,
                 bodyColors=BODY, mateColor=MATE, looseColors=list(motion_chains.COLORS.values()))
    (folder / "picture.json").write_text(json.dumps(scene), encoding="utf-8")
    if fast is not None:
        import motion_picture_fast
        return motion_picture_fast.render(folder, arrays, scene, fast, stream=bool(calm))
    if calm:
        return unrolled(folder, plan, engine)
    run(folder, len(cells), engine)
    pictures = [cv2.imread(str(folder / f"cell-{n}.png")) for n in range(len(cells))]
    if any(picture is None for picture in pictures):
        raise RuntimeError("Blender drew no pictures")
    return pictures


def seen_past(stage, mate, cell):
    """How solid a partner is drawn: like a shadow where this person would be hidden behind, not at all in front of a cut."""
    eye, frame = cell["eye"], cell["frame"]
    way = mate.joint("Hips")[frame]-stage.joint("Hips")[frame]
    if "cut" in eye and way @ -np.array(eye["cut"][0]) > 0.:
        return 0.
    back = np.array(eye["back"])
    return .25 if way @ back > .15 and np.linalg.norm((way-back*(way @ back))*[1., .3, 1.]) < .6 else 1.


def unrolled(folder, plan, engine):
    """The pictures of a film, drawn into one file in the order of their poses, so that the body is posed once for both sides."""
    import cv2
    order = sorted(range(len(plan)), key=lambda k: plan[k]["pose"])
    file = folder / "picture.json"
    file.write_text(json.dumps(dict(json.loads(file.read_text(encoding="utf-8")), movie=True, cells=[plan[k] for k in order])), encoding="utf-8")
    run(folder, len(plan), engine, "cells.mp4")
    reader, pictures = cv2.VideoCapture(str(folder / "cells.mp4"), cv2.CAP_FFMPEG), [None]*len(plan)
    for k in order:
        good, picture = reader.read()
        if not good:
            raise RuntimeError("Blender drew too few pictures")
        pictures[k] = picture
    reader.release()
    return pictures


def _put(arrays, name, points, faces):
    arrays[name+"_points"] = np.asarray(points, np.float32).reshape(-1, 3)
    arrays.update({f"{name}_{key}": value for key, value in flat_faces(faces).items()})


def _cut(arrays, stage, frame, plane, alpha):
    """Solids without what lies on the camera's side of a plane, and what is left of the others."""
    normal, offset, cuts = np.array(plane[0]), plane[1], []
    for k, solid in enumerate(stage.placed.solids):
        way = stage.placed.way(solid, stage.n)
        turned, at = (np.eye(3), np.zeros(3)) if way is None else (way[0][frame], way[1][frame])
        # The plane as the solid sees it.
        local, shift = turned.T @ -normal, offset-normal @ at
        height = solid.corners @ local+shift
        if (height > -1e-6).all():
            alpha[k] = 0.
        elif (height > 1e-3).any() and solid.shape != "ring":
            rest = cut_off(solid.mesh()[0], local, shift)
            if rest is not None:
                name = f"{k}f{frame}"
                points, faces = Solid(dict(shape="convex", points=rest)).mesh()
                _put(arrays, "cut"+name, points, faces)
                _put(arrays, "line"+name, *bars(creases(points, faces), .004))
                cuts.append([k, name])
                alpha[k] = max(alpha[k], .999)
        if alpha[k] and alpha[k] < 1. and k not in [c[0] for c in cuts] and alpha[k] == GHOST:
            alpha[k] = .3
    return alpha, cuts


def run(folder, count, engine=None, name=None, script="motion_picture_blender.py", timeout=600):
    """Blender in a process of its own. Without a graphics card, or when its driver gives up, the CPU draws."""
    script = Path(__file__).with_name(script)
    said, last = "", folder / (name or f"cell-{count-1}.png")
    for kind in ([engine] if engine else ["workbench", "cycles"]):
        proc = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(script), kind], cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if (folder / "drawn").is_file() and last.is_file() and (name or not _blank(last)):
            return kind
        said = proc.stderr.decode(errors="replace")[-300:]
    raise RuntimeError("Blender could not draw the pictures. "+said)


def _blank(path):
    import cv2
    picture = cv2.imread(str(path))
    return picture is None or picture.std() < 1.


INK, PAPER, RED = (24, 18, 14), (235, 235, 235), (40, 40, 230)


def text(image, words, at, size=15, color=(255, 255, 255), back=INK, bold=False):
    """Words on a picture in a font that also has Chinese, or in OpenCV's own without one. Returns the width."""
    font = _font(size, bold)
    if font is None:
        import cv2
        words = words.encode("ascii", "replace").decode()
        (w, h), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size/30, 1)
        if back is not None:
            cv2.rectangle(image, (at[0]-3, at[1]-2), (at[0]+w+3, at[1]+h+6), back, -1)
        cv2.putText(image, words, (at[0], at[1]+h+1), cv2.FONT_HERSHEY_SIMPLEX, size/30, color, 1, cv2.LINE_AA)
        return w
    from PIL import Image, ImageDraw
    box = font.getbbox(words)
    w, h = int(box[2])+6, int(size*1.35)
    x, y = max(0, at[0]-3), max(0, at[1]-1)
    part = image[y:y+h, x:x+w]
    if not part.size:
        return w
    if back is not None:
        part[:] = back
    canvas = Image.fromarray(part[:, :, ::-1])
    ImageDraw.Draw(canvas).text((3, -1), words, font=font, fill=tuple(color[::-1]))
    part[:] = np.asarray(canvas)[:, :, ::-1]
    return w


def _font(size, bold, known={}):  # noqa: B006
    if (size, bold) not in known:
        known[size, bold] = None
        try:
            import os
            from PIL import ImageFont
            fonts = Path(os.environ.get("SystemRoot", "C:/Windows")) / "Fonts"
            for name in (("msyhbd.ttc", "msyh.ttc") if bold else ("msyh.ttc",))+("segoeui.ttf", "arial.ttf"):
                if (fonts / name).is_file():
                    known[size, bold] = ImageFont.truetype(str(fonts / name), size)
                    break
        except (ImportError, OSError):
            pass
    return known[size, bold]


def ring(image, at, label=None, size=13):
    import cv2
    x, y = (int(round(float(v))) for v in at)
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return
    cv2.circle(image, (x, y), size, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(image, (x, y), size, RED, 1, cv2.LINE_AA)
    if label:
        wide = _font(13, False).getbbox(label)[2]+8 if _font(13, False) else 8*len(label)
        text(image, label, (max(2, min(image.shape[1]-int(wide), x+size+5)), max(2, min(image.shape[0]-20, y-9))), 13, (255, 255, 255), RED)


def name_solids(image, stage, cell, limit=9):
    """The names of the largest solids at their middle, where they do not lie on each other."""
    taken, rows = [], []
    for solid in stage.placed.solids:
        if solid.ghost and solid.carrier is None:
            continue
        way = stage.placed.way(solid, stage.n)
        corners = solid.corners if way is None else solid.corners @ way[0][cell["frame"]].T+way[1][cell["frame"]]
        spot, front = project(corners, cell["shot"], cell["size"])
        if (front <= 0).any():
            continue
        low, high = spot.min(axis=0), spot.max(axis=0)
        middle = np.clip((np.clip(low, 0, cell["size"])+np.clip(high, 0, cell["size"]))/2, 0, cell["size"])
        if (high < 0).any() or (low > cell["size"]).any():
            continue
        rows.append((float((high-low).prod()), solid.name, middle))
    for _, name, at in sorted(rows, key=lambda row: -row[0])[:limit]:
        wide = _font(11, False).getbbox(name)[2]+6 if _font(11, False) else 7*len(name)
        spot = [int(np.clip(at[0]-wide/2, 2, cell["size"][0]-wide-2)), int(np.clip(at[1]-8, 26, cell["size"][1]-20))]
        if any(spot[0] < x+w+4 and x < spot[0]+wide+4 and abs(spot[1]-y) < 17 for x, y, w in taken):
            continue
        taken.append((*spot, wide))
        text(image, name, spot, 11, (40, 40, 40), (222, 226, 230))


def sheet(stage, cells, pictures, columns, wide, *, title, wrong=(), captions=None, rate=FPS, names=True):
    """All cells under one line that says how to read them. Every view starts on a new line."""
    lines, line = [], []
    for cell, picture in zip(cells, pictures):
        if line and (len(line) == columns or line[-1][0]["row"] != cell["row"]):
            lines.append(line)
            line = []
        line.append((cell, picture))
    lines.append(line)
    head, foot = 30, LINES if captions else 0
    high = head+GAP+sum(line[0][1].shape[0]+foot+GAP for line in lines)
    result = np.full((high, GAP+columns*(wide+GAP), 3), INK, np.uint8)
    if captions and title == TITLE and result.shape[1] < 900:
        title = "Blue left   orange right   red ring marks the area to check"
    text(result, title, (GAP+4, 5), 15, PAPER, None)
    y, seen = head, set()
    for line in lines:
        for k, (cell, picture) in enumerate(line):
            x = GAP+k*(wide+GAP)
            image = picture.copy()
            if cell["row"] not in seen and not captions and names:
                name_solids(image, stage, cell)
            for row in wrong if not captions else ():
                if row["startFrame"] <= cell["frame"] < row["endFrame"] and "at" in row:
                    spot, front = project(np.array(row["at"], float)[None], cell["shot"], cell["size"])
                    if front[0] > 0 and abs(cell["frame"]-row["peakFrame"]) <= 3:
                        ring(image, spot[0], row.get("tag"))
            if captions and "at" in cell:
                spot, _ = project(np.array(cell["at"], float)[None], cell["shot"], cell["size"])
                if cell.get("floorDetail"):
                    import cv2
                    on_floor = np.array(cell["at"], float)
                    on_floor[1] = stage.ground
                    floor, _ = project(on_floor[None], cell["shot"], cell["size"])
                    x0, y0 = np.rint(spot[0]).astype(int).tolist()
                    level = int(round(floor[0, 1]))
                    cv2.line(image, (0, level), (image.shape[1]-1, level), (64, 72, 84), 2, cv2.LINE_AA)
                    cv2.line(image, (x0, y0), (x0, level), RED, 2, cv2.LINE_AA)
                    long = round(image.shape[1]*.05/cell["shot"]["span"])
                    rx, ry = image.shape[1]-12, image.shape[0]-28
                    for a, b in [((rx-long, ry), (rx, ry)), ((rx-long, ry-4), (rx-long, ry+4)), ((rx, ry-4), (rx, ry+4))]:
                        cv2.line(image, a, b, INK, 2, cv2.LINE_AA)
                    text(image, "50 mm", (rx-52, ry+6), 12, PAPER)
                if cell.get("seatTop") is not None or "palmFace" in cell:
                    import cv2
                    level = cell["palmFace"] if "palmFace" in cell else cell["seatTop"]
                    top, _ = project(np.asarray(level)[None], cell["shot"], cell["size"])
                    a, b = np.rint([spot[0], top[0]]).astype(int).tolist()
                    cv2.line(image, a, b, (15, 25, 36), 5, cv2.LINE_AA)
                    cv2.line(image, a, b, (73, 246, 219), 2, cv2.LINE_AA)
                    cv2.circle(image, b, 5, (15, 25, 36), -1, cv2.LINE_AA)
                    cv2.circle(image, b, 3, (73, 246, 219), -1, cv2.LINE_AA)
                if "palmHull" in cell:
                    draw_palm_patch(image, cell, spot[0])
                else:
                    ring(image, spot[0], label=cell.get("label"), size=max(18, image.shape[1]//16))
            label = f"F{cell['frame']}  {cell['frame']/rate:.2f}s"
            text(image, label, (6, 4), 15, bold=True)
            if captions or k == 0 or not names:
                text(image, cell["view"], (6, image.shape[0]-22), 13, PAPER)
            seen.add(cell["row"])
            result[y:y+image.shape[0], x:x+wide] = image
            if captions:
                for n, words in enumerate(_wrapped(captions[next(k for k, other in enumerate(cells) if other is cell)], wide-8)[:3]):
                    text(result, words, (x+4, y+image.shape[0]+3+n*20), 14, PAPER, None)
        y += line[0][1].shape[0]+foot+GAP
    return result


def _wrapped(words, wide):
    font, rows, row = _font(14, False), [], ""
    width = (lambda t: font.getbbox(t)[2]) if font else (lambda t: 8*len(t))
    for word in words.split(" "):
        if row and width(row+" "+word) > wide:
            rows.append(row)
            row = word
        else:
            row = (row+" "+word).strip()
    return rows+[row]


# ---------------------------------------------------------------- one job

TITLE = "Blue left   orange right   red collision   purple inside shape   green near surface   yellow door sweep   F frame"
SHOWN = 12                                     # problems on one sheet
LINES = 66                                     # pixels of three lines below a picture


def usual_frames(stage, args, count):
    """Frames for a sheet that names none: key poses if there are any, else an even spread over the asked part."""
    rate = args.get("sourceFps", FPS)
    a = min(count-1, round(args.get("start", 0)*rate))
    b = min(count-1, a+round(args["seconds"]*rate)) if "seconds" in args else count-1
    poses = [row["frame"] for row in stage.poses if a <= row["frame"] <= b]
    from motion_views import DEFAULT
    some = poses if len(poses) >= DEFAULT else range(a, b+1)
    return sorted({int(some[round(k)]) for k in np.linspace(0, len(some)-1, min(DEFAULT, len(some)))})


def from_the_side(stage, spot, frame, along, close, across=None, middle=None):
    """A camera way that shows this spot free of the rest of the body, and across the way out of it, so that the depth can be seen."""
    limbs, best = _limbs(stage), None
    steps = np.linspace(.12, 1.6, 14)[:, None]
    around = [limbs.radii+np.linalg.norm(limbs.points[frame]-spot, axis=1)]
    far = around[0] > .16
    for yaw in range(0, 360, 20):
        for pitch in (4, 22, 45, 75):
            way = towards(yaw, pitch)
            rays = spot+steps*way
            if rays[:, 1].min() < stage.ground+.05:
                continue
            gap = np.linalg.norm(rays[:, None]-limbs.points[frame][far][None], axis=2)-limbs.radii[far]
            score = -1.2*float((gap.min(axis=1) < .02).any())-.0035*pitch
            score += -.5*abs(float(way @ along)) if across is None else .9*abs(float(way @ unit(across)))
            for solid in stage.placed.solids:
                if not solid.ghost:
                    at = stage.placed.way(solid, stage.n)
                    local = rays if at is None else (rays-at[1][frame]) @ at[0][frame]
                    score -= .12*float((solid.distance(local) < 0).any())
            if best is None or score > best[0]:
                best = score, way
    right, up, back = looking(best[1] if best else towards(35, 15), np.zeros(3))
    return dict(target=np.asarray(spot if middle is None else middle, float), right=right, up=up, back=back, wide=close, high=close*.8, flat=False)


def draw_palm_patch(image, cell, centre):
    """An overhead projection. Keep the reference cross distinct from contact samples."""
    import cv2
    points, _ = project(cell["palmHull"], cell["shot"], cell["size"])
    xy = np.rint(points).astype(np.int32)
    hull = cv2.convexHull(xy)
    mint = (104, 238, 135)
    for color, width in ((INK, 5), (mint, 2)):
        cv2.polylines(image, [hull], True, color, width, cv2.LINE_AA)
    for pt in xy:
        cv2.circle(image, tuple(pt), 2, mint, -1, cv2.LINE_AA)
    at = tuple(np.rint(centre).astype(int))
    for color, width in ((PAPER, 5), (RED, 3)):
        cv2.drawMarker(image, at, color, cv2.MARKER_CROSS, 23, width, cv2.LINE_AA)
    text(image, " + centre ", (image.shape[1]-93, 6), 13, PAPER, RED)
    text(image, " palm ", (image.shape[1]-69, image.shape[0]-22), 13, INK, mint)


def trouble(stage, found):
    """The cells and the lines of a problem sheet. found are rows with frame, at, text and the way out if there is one."""
    cells = []
    for i, row in enumerate(found[:SHOWN]):
        along = unit(row["move"]) if row.get("move") is not None and np.linalg.norm(row["move"]) > 1e-6 else np.array([0., 1., 0.])
        focus = row["middle"] if "cameraFrame" in row else row["at"]
        eye = from_the_side(stage, np.array(focus, float), row.get("cameraFrame", row["frame"]), along,
                            row.get("wide", 1.1)*max(1., stage.size), row.get("across"), row.get("middle"))
        if row.get("seatTop") is not None or "palmFace" in row:
            tangent = eye["back"]-along*(eye["back"] @ along)
            if np.linalg.norm(tangent) > 1e-6:
                right, up, back = looking(unit(tangent), np.zeros(3))
                eye.update(right=right, up=up, back=back, flat=True)
        if row.get("floorDetail"):
            back = eye["back"].copy()
            back[1] = 0.
            if np.linalg.norm(back) < 1.e-6:
                back = towards(35, 0)
            right, up, back = looking(unit(back), np.zeros(3))
            eye.update(right=right, up=up, back=back, flat=True)
        group = (row["part"], row["cameraFrame"]) if "cameraFrame" in row else 0
        cells.append(dict(row=group, paired=bool(group), view=row.get("part", ""), frame=row["frame"], eye=eye, aspect=.8, at=row["at"],
                          floorDetail=row.get("floorDetail"), label=row.get("label"), reveal=row.get("reveal")))
        if row.get("seatTop") is not None:
            cells[-1].update(seatSolid=row["seatSolid"], seatTop=row["seatTop"])
        if "palmFace" in row:
            cells[-1].update(palmSolid=row["palmSolid"], palmFace=row["palmFace"])
        if "palmHull" in row:
            right, up, back = looking(np.array([0., 1., 0.]), np.zeros(3))
            eye.update(right=right, up=up, back=back, flat=True)
            cells[-1]["palmHull"] = row["palmHull"]
            cells[-1]["palmSolid"] = row["palmSolid"]
    return cells, [f"{i+1}. {row['text']}" for i, row in enumerate(found[:SHOWN])]


def found_in(stage):
    """What the checks say about this take: rows for the pictures (red skin, rings) and rows for the problem sheet, worst first."""
    from motion_interaction import look
    return look(stage)


def pictures(job, path, args, film=None, *, publish_to=None):
    """views.png and problems.png in motions/<job>, beside the film if there is one."""
    import tempfile

    import cv2
    from engine import arrays
    from motion_hyperlink import sha256
    from motion_around import of_source
    from motion_views import check_frames
    from plugin import HOME, save
    data = arrays(path)
    if data.get("local_rot_mats") is None or data["local_rot_mats"].shape[1] == 34:
        raise ValueError("views and problems show the skin of a human skeleton with its rotations. This file has none: leave them out for a film of the 15 point body")
    count = len(data["local_rot_mats"])
    notes = []
    check_frames(args, count, notes)
    stage = of_source(args["source"], data)
    frames = args.get("frames") or usual_frames(stage, args, count)
    moments = None
    if args.get("quick"):
        from motion_interaction import look
        from motion_picture_issues import include_peaks, include_seat
        import motion_landings
        # Reuse the same skin measurement for drag markers and swing sampling.
        auto = args.get("views") and not args.get("frames")
        landings = motion_landings.measure(stage) if auto else ...
        wrong, found = look(stage, highlights=True, landings=landings)
        if auto and "keyMoments" in args:
            from motion_moments import select
            frames, moments = select(stage, args, landings)
        elif auto:
            swings = landings.swings if landings else ()
            frames = include_peaks(frames, found, swings)
            frames = include_seat(stage, args, frames, found, swings)
        if args.get("problems"):
            import motion_rules
            from motion_picture_issues import palm_projections, seats
            found = seats(stage)+palm_projections(stage)+found
            if motion_rules.rule() >= 55:
                from motion_picture_issues import opposite_hands, page
                found = page(opposite_hands(stage)+found, SHOWN)
    else:
        wrong, found = found_in(stage)
    target = publish_to if publish_to is not None else HOME / "motions" / job.name
    if not target.resolve().is_relative_to(HOME.resolve()):
        raise ValueError("Invalid motion library")
    names, sheets = [], []
    with tempfile.TemporaryDirectory(prefix="ruyi-picture-", dir=job) as tmp:
        folder = Path(tmp)
        staging = folder / "publish"
        staging.mkdir()
        cells = cells_of(stage, args["views"], frames) if args.get("views") else []
        spots, lines = trouble(stage, found) if args.get("problems") else ([], [])
        columns, wide = layout(cells) if cells else (0, 0)
        across_, broad = layout(spots, LINES) if spots else (0, 0)
        fast = {"fast": {}} if args.get("quick") else {}
        drawn = draw(stage, cells+spots, folder, [wide]*len(cells)+[broad]*len(spots), wrong, **fast) if cells or spots else []
        if cells:
            image = sheet(stage, cells, drawn[:len(cells)], columns, wide, title=TITLE, wrong=wrong, rate=args.get("sourceFps", FPS))
            names.append("views.png")
            sheets.append(dict(file="views.png", views=[c["view"] for c in cells[::len(frames)]], frames=frames, width=image.shape[1], height=image.shape[0]))
            cv2.imwrite(str(staging / "views.png"), image)
        lost = None
        if args.get("problems"):
            try:
                if spots:
                    image = sheet(stage, spots, drawn[len(cells):], across_, broad, title=TITLE, captions=lines, rate=args.get("sourceFps", FPS))
                else:
                    image = np.full((60, 760, 3), INK, np.uint8)
                    text(image, "The checks found nothing to show. That is no proof of a good motion: look at views too.", (10, 20), 15, PAPER, None)
                cv2.imwrite(str(staging / "problems.png"), image)
                names.append("problems.png")
                sheets.append(dict(file="problems.png", frames=[c["frame"] for c in spots], width=image.shape[1], height=image.shape[0]))
            except (ValueError, LookupError, TypeError, ArithmeticError, cv2.error) as error:
                if not names:
                    raise
                # Minutes of finished pictures are not thrown away for the second sheet.
                lost = f"problems.png could not be put together ({type(error).__name__}). problems lists what it would have shown. views.png is complete."
        if film is None:
            first, last = min(frames), max(frames)
            film = dict(source="kimodo", frameCount=len(frames), fps=FPS, start=first/args.get("sourceFps", FPS), sourceSha256=sha256(path), sourceStart=first, sourceEnd=last+1,
                        sourceFps=args.get("sourceFps", FPS), frameAligned=False, files=[*names, "report.json"])
        else:
            if args.get("quick"):
                film["files"] = ["review.mp4", "sheet.png", *names, "report.json"]
            else:
                film["files"] = ["animation.blend", "review.mp4", "sheet.png", "motion.json", *names, "report.json"]
        film["sheets"] = sheets
        if notes:
            film.setdefault("readAs", []).extend(notes)
        if moments is not None:
            film["keyMoments"] = moments
        if fast:
            film["quick"] = dict(film.get("quick", {}), **fast["fast"])
        if lost:
            film["warnings"] = [*film.get("warnings", ()), lost]
        film["problems"] = [dict(frame=row["frame"], text=row["text"]) for row in found[:SHOWN]]
        if (job / "cancel").exists():
            raise InterruptedError()
        if target.exists():
            for name in names:
                (staging / name).replace(target / name)
        else:
            save(staging / "report.json", dict(schema="ruyi.motion.report.v1", summary=film, frames=[]))
            target.parent.mkdir(exist_ok=True)
            staging.rename(target)
    return film


# ---------------------------------------------------------------- the film

SIDE, SHEET_CELLS = 480, 12                    # pixels of a panel, frames on the sheet that goes with a film
OTHER = dict(front="side", side="front", back="side", top="front", follow="side")


def resampled(stage, times):
    """The same stage at other moments, given in source frames: turns on the short arc, places straight."""
    from motion_around import Stage
    times = np.clip(np.asarray(times, float), 0, stage.n-1)
    a = np.floor(times+1e-9).astype(int)
    b, w = np.minimum(a+1, stage.n-1), times-a
    if np.abs(w).max() < 1e-6:
        between = lambda turned: turned[a]  # noqa: E731
    else:
        from compose import mix
        between = lambda turned: mix(turned[a], turned[b], w.reshape(-1, *[1]*(turned.ndim-2)))  # noqa: E731
    straight = lambda track: track[a]+(track[b]-track[a])*w.reshape(-1, *[1]*(track.ndim-1))  # noqa: E731
    when = lambda frame: int(np.searchsorted(times, frame-1e-6))  # noqa: E731
    shown = Stage(dict(posed_joints=straight(stage.xyz)/stage.size, global_rot_mats=between(stage.turned)), stage.sk, size=stage.size, objects=[
        dict(row, held=[dict(hold, startFrame=when(hold["startFrame"]), endFrame=when(hold["endFrame"])) for hold in row["held"]]) if "held" in row else row for row in stage.objects],
        obstacles=stage.obstacles, poses=[dict(row, frame=when(row["frame"])) for row in stage.poses if when(row["frame"]) < len(times)],
        moving={name: (between(turned), straight(at)) for name, (turned, at) in stage.moving.items()}, homes=stage.homes, ground=stage.ground,
        partners={name: resampled(mate, times) for name, mate in stage.partners.items()})
    shown.loose = [dict(row, at=straight(row["at"])) for row in stage.loose]
    return shown


def steady(alpha):
    """See-through solids without flicker: what hides the body for a moment fades out before and in again after."""
    alpha = np.asarray(alpha, float)
    reach = 7
    low = np.min(np.lib.stride_tricks.sliding_window_view(np.pad(alpha, ((reach, reach), (0, 0)), mode="edge"), 2*reach+1, axis=0), axis=-1)
    soft = np.lib.stride_tricks.sliding_window_view(np.pad(low, ((4, 4), (0, 0)), mode="edge"), 9, axis=0).mean(axis=-1)
    return np.where(soft > .995, 1., soft)


def on_film(rows, times):
    """The rows of the checks at the frames of a film. times are the source frames that it shows. What is wrong for a single frame is still seen."""
    found = []
    for row in rows:
        a, b = (int(np.searchsorted(times, row[key]-1e-6)) for key in ("startFrame", "endFrame"))
        if b <= a and len(times) and times[0] <= row["endFrame"] and row["startFrame"] <= times[-1]:
            a = int(np.abs(np.asarray(times, float)-row["startFrame"]).argmin())
            b = a+1
        if b > a:
            found.append(dict(row, startFrame=a, endFrame=b))
    return found


def judged(stage, times):
    """What the checks say about the frames of a film, and the legend that belongs to it."""
    try:
        return on_film(found_in(stage)[0], times), TITLE
    except (ValueError, LookupError, TypeError, ArithmeticError) as error:
        # Never a clean picture where nobody looked.
        return [], f"NOT CHECKED for clipping ({type(error).__name__}): red is only what is deeper than {STUCK*100:.0f} cm   {TITLE}"


def film(folder, stage, options, count, *, fast=None, cancelled=None):
    """review.mp4 and sheet.png of the skin and everything around it, from two sides. Returns the source frame of every picture."""
    import cv2
    import imageio_ffmpeg
    from plugin import check_sheet_frames, review_times
    fps, rate = options["fps"], options["sourceFps"]
    times = review_times(options, count)
    notes = []
    picked = check_sheet_frames(options, count, times=times, notes=notes)
    times = np.asarray(times, float)
    if len(times) < 2:
        raise ValueError("Review starts past the end of the source")
    shown = resampled(stage, times)
    main = options.get("view", "front")
    frames, numbers = list(range(len(times))), [int(round(t)) for t in times]
    cells = cells_of(shown, [OTHER[main], main], frames)
    aspect = 1.
    for cell in cells:
        cell["aspect"] = aspect
    views = {row: [c for c in cells if c["row"] == row] for row in (0, 1)}
    wrong, legend = judged(stage, times)
    if fast is not None:
        # Interleave the two cameras. Stream off disk into the encoder and retain
        # only the requested sheet cells. Never open Blender for this path.
        ordered = [cell for pair in zip(views[0], views[1]) for cell in pair]
        stream = iter(draw(shown, ordered, folder, [SIDE]*len(cells), wrong, calm=views, fast=fast))
        pairs = zip(stream, stream)
    else:
        drawn = draw(shown, cells, folder, [SIDE]*len(cells), wrong, calm=views)
        pairs = zip(drawn[:len(frames)], drawn[len(frames):])
    if picked is None:
        picked = np.unique(np.linspace(0, len(frames)-1, min(SHEET_CELLS, len(frames))).round().astype(int))
    wanted, kept, encoded = set(picked), {}, 0
    writer = imageio_ffmpeg.write_frames(str(Path(folder) / "review.mp4"), (SIDE*2, SIDE), fps=fps, codec="libx264", quality=8,
                                         output_params=["-threads", "2", "-movflags", "+faststart"] if fast is not None else [])
    writer.send(None)
    try:
        for k, pair in enumerate(pairs):
            if cancelled is not None and cancelled():
                raise InterruptedError()
            if k in wanted:
                kept[k] = pair
            image = np.hstack(pair)
            for x, name in ((8, views[0][k]["view"]), (SIDE+8, views[1][k]["view"])):
                text(image, name, (x, SIDE-22), 13, PAPER)
            text(image, f"F{numbers[k]}  {times[k]/rate:.2f}s", (8, 5), 15, bold=True)
            writer.send(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            encoded += 1
    finally:
        writer.close()
    if encoded != len(frames):
        raise RuntimeError("The renderer did not deliver every frame.")
    halves = []
    for k in picked:
        for row in (0, 1):
            cell = dict(views[row][k], row=0, frame=numbers[k])
            halves.append((cell, kept[k][row]))
    columns = 2 if len(picked) == 1 else 6 if len(picked) > 8 or len(picked) % 3 == 0 else 4
    wide = min(SIDE, (WIDTH-GAP*(columns+1))//columns)
    small = [cv2.resize(picture, (wide, wide), interpolation=cv2.INTER_AREA) for _, picture in halves]
    for cell, _ in halves:
        cell.update(size=[wide, wide])
    title = f"{legend}   pairs: {OTHER[main]}, {main}"
    image = sheet(shown, [cell for cell, _ in halves], small, columns, wide, title=title, rate=rate, names=False)
    if not cv2.imwrite(str(Path(folder) / "sheet.png"), image):
        raise OSError("Could not write the frame sheet.")
    return dict(frames=[numbers[k] for k in picked], width=image.shape[1], height=image.shape[0], **({"readAs": notes} if notes else {}))


def _check_mp4(path, count, fps):
    """An encoder can finish without raising after a disk failure. Check the delivered stream."""
    import cv2
    clip = cv2.VideoCapture(str(path))
    try:
        if not clip.isOpened() or abs(clip.get(cv2.CAP_PROP_FPS)-fps) > .01:
            raise RuntimeError("No readable film at the requested frame rate.")
        for _ in range(count):
            ok, img = clip.read()
            if not ok or img.shape[:2] != (SIDE, 2*SIDE):
                raise RuntimeError("The encoded film is incomplete.")
        if clip.grab():
            raise RuntimeError("Unexpected extra frames in the encoded film.")
    finally:
        clip.release()


def quick_film(job, path, args):
    """Publish a source-aligned film and its checked sheets as one directory. No .blend or 15-point retarget."""
    import tempfile
    from engine import arrays
    from motion_hyperlink import sha256
    from motion_around import of_source
    from motion_views import stills
    from plugin import HOME, save, film_fps, review_times
    target = HOME / "motions" / job.name
    if not target.resolve().is_relative_to(HOME.resolve()):
        raise ValueError("Invalid motion library")
    digest = sha256(path)
    data = arrays(path)
    if data.get("local_rot_mats") is None or data["local_rot_mats"].shape[1] not in (22, 30, 77) or "root_positions" not in data:
        raise ValueError("quick film needs a human NPZ with joint rotations and root positions.")
    count = len(data["local_rot_mats"])
    fps, rate = film_fps(args), args.get("sourceFps", FPS)
    options = dict(args, fps=fps, sourceFps=rate)
    times = review_times(options, count)
    if not 2 <= len(times) <= 240:
        raise ValueError("Select between 2 and 240 film frames. Check start (seconds), seconds and fps.")
    first, stop = math.floor(times[0]+1e-8), min(count, math.ceil(times[-1]-1e-8)+1)
    aligned = rate == fps and abs(times[0]-first) < 1e-8 and stop-first == len(times)
    info = {}
    cancel = (job / "cancel").exists
    with tempfile.TemporaryDirectory(prefix="ruyi-film-", dir=job) as tmp:
        scratch = Path(tmp)
        staging = scratch / "publish"
        staging.mkdir()
        shown = of_source(args["source"], data)
        sheet_info = film(scratch, shown, options, count, fast=info, cancelled=cancel)
        _check_mp4(scratch/"review.mp4", len(times), fps)
        for name in ("review.mp4", "sheet.png"):
            (scratch / name).replace(staging / name)
        report = dict(**({"readAs": sheet_info.pop("readAs")} if "readAs" in sheet_info else {}), source="kimodo", frameCount=len(times), fps=fps, start=times[0]/rate,
                      sourceSha256=digest, sourceStart=first, sourceEnd=stop, sourceFps=rate, frameAligned=aligned,
                      sheet=dict(file="sheet.png", **sheet_info), files=["review.mp4", "sheet.png", "report.json"],
                      quick=dict(filmRenderer=info["renderer"], **info))
        if stills(args):
            report = pictures(job, path, args, report, publish_to=staging)
        if sha256(path) != digest:
            raise ValueError("Preview source changed while rendering")
        save(staging / "report.json", dict(schema="ruyi.motion.report.v1", summary=report, frames=times))
        if cancel():
            raise InterruptedError()
        target.parent.mkdir(exist_ok=True)
        staging.rename(target)
    return report
