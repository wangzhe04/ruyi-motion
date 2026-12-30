"""Verify each requested rest, including explicit intermediate supports.

Only observed, non-ghost solids count. Use the actual base and top of each rigid
part and horizontal footprint intersection. A side wall touching a prop cannot
support it. This is geometric evidence, not proof of load capacity or equilibrium.
"""
from dataclasses import dataclass

import numpy as np

import motion_rules

from motion_prop_support import _bounds

DEFAULT = .005
MIN_WIDTH = .001
EPS = 1.e-7
GROUND = "ground"


@dataclass
class Section:
    solid: object
    bottom: np.ndarray
    top: np.ndarray
    centre: np.ndarray
    level: np.ndarray
    axes: np.ndarray = None
    half: np.ndarray = None
    radius: float = None


def section(stage, solid):
    box = _bounds(stage, solid)
    out = Section(solid, box.center[:, 1]-box.half[:, 1], box.center[:, 1]+box.half[:, 1],
                  box.center[:, [0, 2]], np.zeros(stage.n, bool))
    if solid.shape == "box":
        vertical = np.abs(box.axes[:, 1, :]).argmax(axis=1)
        select = (vertical[:, None]+[1, 2]) % 3
        local = box.axes.transpose(0, 2, 1)[np.arange(stage.n)[:, None], select]
        out.half = solid.half[select]
        out.axes = local[:, :, [0, 2]]
        # Require horizontal faces to within a tenth of a millimetre.
        out.level = np.sum(np.abs(local[:, :, 1])*out.half, axis=1) < .0001
    elif solid.shape == "cylinder":
        axis = (solid.b-solid.a)/np.linalg.norm(solid.b-solid.a)
        way = stage.placed.way(solid, stage.n)
        axes = way[0] @ axis if way is not None else np.broadcast_to(axis, (stage.n, 3))
        out.level = np.linalg.norm(axes[:, [0, 2]], axis=1)*solid.radius < .0001
        out.radius = solid.radius
    return out


def _margin(a, b):
    """A positive result means that the horizontal projections overlap."""
    at = a.centre-b.centre
    if not (a.level.any() and b.level.any()):
        return np.zeros(len(at))
    if a.radius is not None and b.radius is not None:
        return a.radius+b.radius-np.linalg.norm(at, axis=1)
    if a.radius is not None or b.radius is not None:
        box, disc = (a, b) if a.radius is None else (b, a)
        face = np.abs(np.einsum("nij,nj->ni", box.axes, at))-box.half
        return disc.radius-np.linalg.norm(np.maximum(face, 0.), axis=1)-np.minimum(face.max(axis=1), 0.)
    def slack(one, two):
        projected = np.abs(one.axes @ two.axes.swapaxes(1, 2)) @ two.half[:, :, None]
        return one.half+projected[:, :, 0]-np.abs(np.einsum("nij,nj->ni", one.axes, at))
    return np.minimum(slack(a, b).min(1), slack(b, a).min(1))


def _edge(a, b):
    """Signed clearance to the nearest rim or edge line of b. Negative means overhang."""
    at = a.centre-b.centre
    if b.radius is not None:
        if a.radius is not None:
            return b.radius-np.linalg.norm(at, axis=1)-a.radius
        # A rectangle reaches farthest from the disc centre at one of its four corners.
        corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])*a.half[:, None]
        return b.radius-np.linalg.norm(at[:, None]+corners @ a.axes, axis=2).max(axis=1)
    offset = np.abs(np.einsum("nij,nj->ni", b.axes, at))
    extent = a.radius if a.radius is not None else (np.abs(b.axes @ a.axes.swapaxes(1, 2)) @ a.half[:, :, None])[:, :, 0]
    return (b.half-offset-extent).min(axis=1)


def _projection(part, on, span):
    """Vertical projection of a single shape's geometric centre, in scene metres.

    A box uses its signed distance to the rectangular top, including outside a
    corner. Return a world-space vector to the nearest point on the top without
    assuming either body is free to move. Tilted frames stay unmeasured.
    """
    offset = part.centre[span]-on.centre[span]
    visible = part.level[span] & on.level[span]
    if not visible.any():
        return None
    if on.radius is not None:
        dist = np.linalg.norm(offset, axis=1)
        margin = on.radius-dist
        delta = offset*(np.minimum(0., margin)/np.maximum(1.e-12, dist))[:, None]
    else:
        axes = on.axes[span]
        at = np.einsum("nij,nj->ni", axes, offset)
        half = on.half[span]
        rim = np.clip(at, -half, half)-at
        margin = np.maximum(0., (half-np.abs(at)).min(1))-np.linalg.norm(rim, axis=1)
        delta = np.einsum("nji,nj->ni", axes, rim)
    index = int(np.argmin(np.where(visible, margin, np.inf)))
    inside = visible & (margin >= -EPS)
    summary = dict(frame=(span.start or 0)+index, measuredFrames=int(visible.sum()),
                   insideFrames=int(inside.sum()), minMarginMetres=round(float(margin[index]), 7))
    if not inside[index]:
        summary["toRimXZMetres"] = delta[index].round(7).tolist()
    return summary, inside, visible


def _missing(label, support, why):
    return dict(item=label, surface=support, passed=None, why=why,
                fix="Specify distinct collision parts. Use one level box or upright cylinder for each support surface.")


class Study:
    def __init__(self, stage):
        self.stage = stage
        self.parts = [x for x in stage.placed.solids[:len(stage.obstacles)] if not x.ghost]
        self.cache = {}

    def _section(self, solid):
        if solid not in self.cache:
            self.cache[solid] = section(self.stage, solid)
        return self.cache[solid]

    def rests(self, thing, window):
        """Short stationary endpoints before pickup and after release.

        Hands may already be close. Multiple levels or unknown shapes do
        not imply a common supporting plane. No equilibrium test.
        """
        first, last = window
        name, n = thing["name"], self.stage.n
        if n < 3 or name not in self.stage.moving or thing.get("flights"):
            return []
        own = [s for s in self.parts if s.carrier == name]
        if len(own) != 1 or own[0].shape not in ("box", "cylinder"):
            return []
        holds = thing.get("held", ())
        turn, pos = self.stage.moving[name]
        if not holds or len(pos) < n or len(turn) < n:
            return []
        result = []
        for a, b in ((0, 3), (n-3, n)):
            if (a < first or b > last or any(h["startFrame"] < b and h["endFrame"] > a for h in holds)
                    or np.linalg.norm(pos[a:b]-pos[a], axis=1).max() > .0002 or np.max(np.abs(turn[a:b]-turn[a])) > .001):
                continue
            section_own = self._section(own[0])
            if not section_own.level[a:b].all():
                continue
            hits = []
            for other in self.parts:
                if other is own[0] or not other.name or other.shape not in ("box", "cylinder"):
                    continue
                if other.carrier and other.carrier not in self.stage.moving:
                    continue
                base = self._section(other)
                if (not base.level[a:b].all() or np.max(abs(section_own.bottom[a:b]-base.top[a:b])) > DEFAULT+EPS
                        or np.min(_margin(section_own, base)[a:b]) < MIN_WIDTH-EPS):
                    continue
                hits.append((other, base))
            if len(hits) == 1:
                other, base = hits[0]
                summary, _, _ = _projection(section_own, base, slice(a, b))
                result.append(dict(item=name, surface=other.name, startFrame=a, endFrame=b, **summary))
            elif motion_rules.rule() >= 51 and 2 <= len(hits) <= 4:
                from motion_support_area import describe
                names = [other.name for other, _ in hits]
                summary = describe(self, name, names, a, b, DEFAULT)
                if summary["measuredFrames"]:
                    summary["item"] = summary.pop("object")
                    result.append(summary)
        return result

    def _link(self, name, support, own, target, start, stop, tol, full, center=False, shared=False):
        if not own or support != GROUND and target is None:
            return _missing(name, support, "missingShape")
        if any(p.carrier and p.carrier not in self.stage.moving for p in own+([target] if target else [])):
            return _missing(name, support, "missingTrack")
        parts = [self._section(s) for s in own]
        first = np.minimum.reduce([x.bottom for x in parts])
        indices = slice(start, stop)
        edge = projection = None
        if target is None:
            top = np.full_like(first, self.stage.ground)
            known = np.ones(len(first), bool)
            overlap = known
        else:
            on = self._section(target)
            top = on.top
            if motion_rules.rule() >= 49 and len(parts) == 1 and not full:
                projection = _projection(parts[0], on, indices)
            # A low ghost, or a detached handle touching only a side face, must not count.
            bottoms = [s.bottom <= first+min(.001, tol)+EPS for s in parts]
            known_parts = [active & s.level & on.level for s, active in zip(parts, bottoms)]
            overlap = np.logical_or.reduce([known & (_margin(s, on) >= MIN_WIDTH-EPS)
                                            & (np.abs(s.bottom-top) <= tol+EPS)
                                            for s, known in zip(parts, known_parts)])
            unknown = np.logical_or.reduce([active & ~known for active, known in zip(bottoms, known_parts)])
            known = ~unknown | overlap
            if full:
                # One foot on a tray is enough for overlap. Containment needs every low part.
                margins = np.full(len(first), np.inf)
                for part, measured in zip(parts, known_parts):
                    if measured.any():
                        np.minimum(margins, _edge(part, on), out=margins, where=measured)
                edge = margins[indices]
                known = (~unknown & np.isfinite(margins)) | (margins < -EPS)
        gap = (first-top)[indices]
        within = np.abs(gap) <= tol+EPS
        ok = within & overlap[indices]
        if edge is not None:
            ok &= known[indices] & (edge >= -EPS)
        unknown = within & ~known[indices]
        if (center or shared) and target is not None:
            # On a sloped or curved top the footprint can be below the highest
            # point but clear of the local surface. A vertical gap above even
            # the highest point, on the other hand, is a definite separation.
            unknown |= ~known[indices] & (gap < -tol-EPS)
        if center and target is not None:
            # Invalid height or no overlap is still a known miss. Never use the
            # origin of a compound object as if it were its geometric centre.
            if projection is None:
                unknown |= ok
                ok[:] = False
            else:
                _, inside, visible = projection
                unknown |= ok & ~visible
                ok &= inside
        off = ~(ok | unknown)
        answer = dict(item=name, surface=support, passed=False if off.any() else (None if unknown.any() else True),
                      nearFrames=int(ok.sum()), unmeasuredFrames=int(unknown.sum()),
                      minGapMetres=round(float(gap.min()), 6), maxGapMetres=round(float(gap.max()), 6))
        if projection is not None:
            answer["centerProjection"] = projection[0]
        if edge is not None and known[indices].any():
            worst = int(np.argmin(np.where(known[indices], edge, np.inf)))
            answer.update(minEdgeMarginMetres=round(float(edge[worst]), 7), edgeFrame=start+worst)
        if not ok.all():
            i = int(np.flatnonzero(off if off.any() else unknown)[0])
            why = ("compoundCenter" if unknown[i] and center and len(parts) > 1 else
                   "tiltedOrCurved" if unknown[i] else "below" if gap[i] < -tol-EPS else
                   "above" if gap[i] > tol+EPS else "noOverlap" if not overlap[start+i] else
                   "centerOutside" if center else "overhang")
            j = int(np.argmax(np.abs(gap))) if not within.all() else i
            fix = {"below": "Lift the item or lower the support. It passes below the top.",
                   "above": "Lower the item to the support before releasing it.",
                   "overhang": "Move the entire bottom footprint inside the support or shorten the path near its edge.",
                   "centerOutside": "The geometric center lies outside this top. Move it inward or check shared support separately.",
                   "compoundCenter": "No unique center for several collision parts. Use full or check the assembly separately.",
                   "noOverlap": "Check the footprint in X and Z. Side contact alone does not support the item.",
                   "tiltedOrCurved": "Use a level box or upright cylinder for this check. Review other surfaces visually."}[why]
            answer.update(frame=start+i, why=why, fix=fix, gapMetres=round(float(gap[i]), 6),
                          peakFrame=start+j, peakGapMetres=round(float(gap[j]), 6))
        return answer

    def check(self, row, *, shared=False):
        if "togetherWith" in row and motion_rules.rule() >= 51:
            from motion_support_area import combined
            return combined(self, row)
        obj, first, stop = row["object"], row["startFrame"], row["endFrame"]
        tol = row.get("toleranceMetres", DEFAULT)
        full = row.get("containment") == "full"
        center = row.get("containment") == "center"
        label, own = obj, [x for x in self.parts if x.carrier == obj]
        links, carriers = [], {obj}
        for surface in (*row.get("via", ()), row["surface"]):
            found = [x for x in self.parts if x.name == surface] if surface != GROUND else []
            target = found[0] if len(found) == 1 else None
            if target is not None and target.carrier in carriers:
                links.append(_missing(label, surface, "selfSupport"))
                break
            if target and target.carrier:
                carriers.add(target.carrier)
            links.append(self._link(label, surface, own, target, first, stop, tol, full, center, shared))
            label, own = surface, [target] if target else []
        failed = [x for x in links if x["passed"] is False]
        missing = [x for x in links if x["passed"] is None]
        out = dict(row, links=links, passed=False if failed else None if missing else True, toleranceMetres=tol)
        if full:
            worst = min((x for x in links if "edgeFrame" in x),
                        key=lambda x: (x["minEdgeMarginMetres"], x["edgeFrame"]), default=None)
            if worst:
                out.update(minEdgeMarginMetres=worst["minEdgeMarginMetres"], edgeFrame=worst["edgeFrame"])
        if failed or missing:
            hit = min(failed or missing, key=lambda x: x.get("frame", first))
            out.update(frame=hit.get("frame", first), why=hit["why"],
                       fix=f"{hit['item']} on {hit['surface']}. "+hit["fix"])
        return out
