"""Extra observations on declared surface checks, from rule 13. They never decide whether a check passes."""
from functools import lru_cache

import numpy as np

from motion_interaction import runs
from motion_timeline import FPS

BAND = .005
PATCH = (" Palm patch counts vertices in that band when the whole hand's minimum is also in it, zero otherwise. "
         "Area share weights them by adjacent reference triangles within the palm region. Neither is pressure or actual contact area.")
METHOD = ("Trace is descriptive. A fixed ±5 mm band does not change passed. Palm, finger and tip are skin regions. "
          "High palm means its lowest point is above 0.006 of body height. Path follows the projected centre, "
          "not physical slip. Five-frame smoothing stays inside continuous in-band runs of 3+ frames. "
          "Moving uses speed above 0.025 body heights/s. Reversals count changes along each run's major axis over 0.05 body heights.")


@lru_cache(maxsize=2)
def regions(side):
    """Indices in motion_skin._every order. The palm excludes wrist, hand back and distal fingers."""
    import motion_skin
    body = motion_skin.body()
    ids = np.flatnonzero(body["part"] == motion_skin.PARTS.index(side+"-hand"))
    bone = side.capitalize()+"Hand"
    bind = body["bind"][body["names"].index(bone)]
    length = ((body["points"][ids]-bind[:3, 3]) @ bind[:3, 0])*(1 if side == "left" else -1)
    normal = body["normals"][ids] @ bind[:3, 1]
    names = [body["names"][j] for j in body["owner"][ids]]
    base = np.array([name == bone or name.endswith("1") for name in names])
    palm = base & (length >= .010) & (length <= .098) & (normal < -.35)
    tips = np.array([name.endswith(("4", "End", "Thumb3")) for name in names])
    return tuple(np.flatnonzero(mask) for mask in (palm, ~base, tips))


class Hand:
    """Reduce each batch while its per-vertex signed distances are still available."""
    def __init__(self, side):
        import motion_rules
        self.side = side
        self.rows = []
        self.patch = [] if motion_rules.rule() >= 20 else None

    def record(self, distances):
        self.rows.append([distances[:, ids].min(axis=1) for ids in regions(self.side)])
        if self.patch is not None:
            from motion_grasp import _weights
            palm = regions(self.side)[0]
            area = _weights(self.side+"-hand")[palm]
            near = np.abs(distances[:, palm].round(12)) <= BAND
            self.patch.append(np.column_stack((near.sum(axis=1), near @ (area/area.sum()))))

    def describe(self, known, contact, height, every):
        palm, finger, tip = np.concatenate(self.rows, axis=1).round(12)
        high = .006*height
        result = dict(palmHighMetres=round(high, 8))
        for region, values in (("palm", palm), ("finger", finger), ("tip", tip)):
            valid = known & np.isfinite(values)
            near = valid & (np.abs(values) <= BAND)
            item = dict(withinReferenceFrames=int(near.sum()), withHandFrames=int((near & contact).sum()))
            if valid.any():
                item["medianMetres"] = round(float(np.median(values[valid])), 8)
            if region == "palm" and self.patch is not None:
                patch = dict(vertices=len(regions(self.side)[0]), measuredFrames=int(valid.sum()))
                if valid.any():
                    count, area = (np.concatenate(self.patch)[valid]*contact[valid, None]).T
                    patch.update(minNearVertices=int(count.min()), medianNearVertices=float(np.median(count)),
                                 maxNearVertices=int(count.max()), medianNearAreaShare=round(float(np.median(area)), 8))
                item["patch"] = patch
            if region != "palm":
                item["withHandAndHighPalmFrames"] = int((contact & near & (palm > high)).sum())
            if every:
                item["signedMetres"] = [round(float(x), 8) if ok else None for x, ok in zip(values, valid)]
            result[region] = item
        return result


def _plane(stage, row, solid):
    """Track one anatomical or object centre, not the skin vertex that happens to be lowest."""
    a, b = row["startFrame"], row["endFrame"]
    way = stage.placed.way(solid, b) if solid else None
    if "solid" in row:
        if solid.shape != "box":
            return None
        p = np.broadcast_to(solid.middle, (b-a, 3))
        if way is not None:
            p = way[0][a:b] @ solid.middle+way[1][a:b]
        return "boxCentre", "worldXZ", p[:, [0, 2]], None
    if not row.get("part", "").endswith("-hand") or solid and "face" not in row:
        return None
    p = stage.palms[row["part"].split("-")[0]][0][a:b]
    root = stage.root[a:b]
    if solid is None:
        return "palmCentre", "worldXZ", p[:, [0, 2]], (p-root)[:, [0, 2]]
    if way is not None:
        p, root = (np.einsum("ni,nij->nj", x-way[1][a:b], way[0][a:b]) for x in (p, root))
    return "palmCentre", "boxLocalXZ", ((p-solid.middle) @ solid.turned)[:, [0, 2]], ((p-root) @ solid.turned)[:, [0, 2]]


def _speed(path):
    p = np.pad(path, ((2, 2), (0, 0)), mode="edge")
    smooth = sum(p[i:i+len(path)] for i in range(5))/5.
    return smooth, np.linalg.norm(np.gradient(smooth, axis=0), axis=1)*FPS


def _turns(p, threshold):
    """Hysteresis on the major axis. The number describes a path, not a required stroke count."""
    axis = np.linalg.svd(p-p.mean(axis=0), full_matrices=False)[2][0]
    x = p @ axis
    low = high = x[0]
    direction = count = 0
    for y in x:
        low, high = min(low, y), max(high, y)
        if direction <= 0 and y-low >= threshold:
            count += int(direction < 0)
            direction = 1
            low = high = y
        elif direction >= 0 and high-y >= threshold:
            count += int(direction > 0)
            direction = -1
            low = high = y
    return count


def _travel(plane, spans, height, every):
    point, space, path, relative = plane
    speed, turn = .025*height, .05*height
    distance = 0.
    frames = active = moving = reversals = 0
    for a, b in spans:
        if b-a < 3:
            continue
        p = path[a:b]
        if not np.isfinite(p).all() or relative is not None and not np.isfinite(relative[a:b]).all():
            continue
        smooth, v = _speed(p)
        frames += b-a
        distance += float(np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum())
        moving += int((v > speed).sum())
        if relative is not None:
            _, u = _speed(relative[a:b])
            active += int(((v > speed) & (u > speed)).sum())
        reversals += _turns(smooth, turn)
    result = dict(point=point, space=space, measuredFrames=frames, travelMetres=round(distance, 8),
                  movingFrames=moving, speedMetresPerSecond=round(speed, 8), reversals=reversals, reversalMetres=round(turn, 8))
    if relative is not None:
        result["alsoMovingRelativeToRootFrames"] = active
    if every:
        result["xzMetres"] = [p.round(8).tolist() if np.isfinite(p).all() else None for p in path]
    return result


def describe(stage, row, solid, gap, hand, every):
    """The 5 mm reference is separate from the author's tolerance and from passed."""
    start = row["startFrame"]
    known = np.isfinite(gap)
    contact = known & (np.abs(gap.round(12)) <= BAND)
    spans = runs(contact)
    ranked = sorted(spans, key=lambda pair: pair[0]-pair[1])
    result = dict(referenceMetres=BAND, withinReferenceFrames=int(contact.sum()), intervals=len(spans),
                  longestWithinReferenceFrames=ranked[0][1]-ranked[0][0] if ranked else 0,
                  longest=[dict(startFrame=start+a, endFrame=start+b) for a, b in (ranked if every else ranked[:3])])
    plane = _plane(stage, row, solid)
    if plane is None:
        if row.get("part", "").endswith("-hand"):
            result["unmeasured"] = "Use a box with face top for palm, fingers and motion on a single plane."
        return result
    import motion_skin
    if not motion_skin.can(stage.sk, stage.tracks) or stage.names != motion_skin.body()["names"]:
        return dict(result, unmeasured="Centre path needs a reference human height.")
    height = float(np.ptp(motion_skin.body()["points"][:, 1])*stage.size)
    if not np.isfinite(height) or height <= 0.:
        return dict(result, unmeasured="Centre path needs a positive reference height.")
    if hand:
        result.update(hand.describe(known, contact, height, every))
    if getattr(stage, "fps", FPS) != FPS:
        return dict(result, unmeasured=f"Centre path needs {FPS} fps.")
    result["path"] = _travel(plane, spans, height, every)
    return result
