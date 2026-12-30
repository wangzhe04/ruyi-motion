"""Geometry-only advice for one level, stationary seat. No change to support verdicts or solver inputs."""
from dataclasses import dataclass
import numpy as np
import motion_seat_support as support


@dataclass(frozen=True)
class Seating:
    solid: object
    top: float
    thickness: float
    first: int
    fixed: int
    touch: int
    still: int
    size: float
    hits: np.ndarray
    gaps: np.ndarray
    row_frames: tuple

    @property
    def soft(self):
        return float(self.solid.soft)

    def intervals(self, start, end, *, pad=0.):
        """Relative body lift that leaves the three lowest vertices touching, no deeper than the soft allowance."""
        low = -self.soft + pad - self.gaps[start:end, 0]
        high = -pad - self.gaps[start:end, 2]
        return float(np.max(low)), float(np.min(high))

    def summary(self, first=None):
        start = self.still if first is None else first
        gap = self.gaps[start:]
        closed = self.hits[start:] >= 3
        holds = (gap[:, 0] >= -self.soft) & (gap[:, 2] <= 0.)
        return dict(first=start, count=len(gap), supported=int(closed.sum()),
                    softContact=int(holds.sum()), through=int((gap[:, 0] < -self.thickness).sum()),
                    minMM=float(1000*gap[:, 0].min()), thirdMaxMM=float(1000*gap[:, 2].max()))


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _place(row):
    return next((part[7:] for part in row.get("support", ()) if part.startswith("pelvis@")), None)


def sample(stage, solid):
    """Signed distances to the actual top plane, within its finite face. Retain original proximity counts."""
    xyz = stage.xyz
    hips = stage.joint("Hips")
    hits = np.zeros(stage.n, dtype=int)
    gaps = np.full((stage.n, 3), np.inf)
    for a in range(0, stage.n, 64):
        part = slice(a, a+64)
        points = support.patch().points_at(stage.turned[part], xyz[part]/stage.size)*stage.size
        up = np.broadcast_to([0., 1., 0.], hips[part].shape)
        d = support._gap(solid, points, up, stage.size)
        under = points[:, :, 1] < hips[part, None, 1]-.06*stage.size
        d[~under] = np.inf
        gaps[part] = np.sort(np.partition(d, 2, axis=1)[:, :3], axis=1)
        hits[part] = ((d >= -.020*stage.size-solid.soft) & (d <= .018*stage.size)).sum(axis=1)
    return hits, gaps


def measure(stage):
    """Return a measured terminal support interval, or a reason not to infer one."""
    import motion_skin
    if not motion_skin.can(stage.sk, stage.tracks) or stage.n < 12:
        return None, "noSkinOrShort"
    rows = stage.poses
    if not rows or not _place(rows[-1]):
        return None, "noSeatSupport"
    name = _place(rows[-1])
    seats = [s for s in stage.placed if s.name == name and s.kind == "seat" and not s.ghost]
    if len(seats) != 1:
        return None, "ambiguousSeat"
    solid = seats[0]
    if solid.carrier or solid.shape != "box":
        return None, "movingOrNonBox"
    axis = int(np.argmax(abs(solid.turned[1])))
    if abs(solid.turned[1, axis]) < 1.-1.e-8:
        return None, "sloped"
    top = float(solid.middle[1]+solid.half[axis])
    thick = float(2.*solid.half[axis])
    i = next(j for j, row in enumerate(rows) if _place(row) == name)
    if any(_place(row) != name for row in rows[i:]) or any(_place(row) for row in rows[:i]):
        return None, "multipleSupports"
    declared = rows[i]["frame"]
    frames = tuple(row["frame"] for row in rows[i:] if "position" in row.get("pelvis", {}))
    hits, gaps = sample(stage, solid)
    periods = [(int(a), int(b)) for a, b in runs(hits >= 3) if b-a >= 6]
    if len(periods) != 1 or periods[0][1] != stage.n:
        return None, "noContinuousSeat"
    touch = periods[0][0]
    root = stage.root
    change = root-np.median(root[-12:], axis=0)
    fixed = (abs(change[:, 1]) <= .005*stage.size) & (np.linalg.norm(change[:, ::2], axis=1) <= .010*stage.size)
    still = max(touch, int(np.max(np.flatnonzero(~fixed), initial=-1))+1)
    if stage.n-still < 12:
        return None, "noQuietTail"
    first = max((r["frame"] for r in rows[:i] if r["frame"] < touch and "position" in r.get("pelvis", {})), default=0)
    return Seating(solid, top, thick, first, declared, touch, still, stage.size, hits, gaps, frames), None


def eligible(stage, seat):
    """Restrict automatic drafts to explicit pelvis keys without competing targets. Never alter checks."""
    q = stage.args or {}
    if any(q.get(k) for k in ("base","draft","partners","objects","ballistic","surfaceFit","graspFit","tempo","sequence","continues")):
        return "baseOrDynamic"
    if any(q.get("layers",{}).get(k) for k in ("bracedSteps","panelReach","passageFit","protectTouches")):
        return "overlappingCorrection"
    if (any(p.carrier for p in stage.placed) or any("hit" in row or "way" in row or
            "source" in row.get("pose",{}) for row in stage.poses)):
        return "movingOrSpecialPlan"
    if any("move" in row for row in stage.poses if row["frame"] >= seat.first):
        return "lateGait"
    if not seat.row_frames or seat.row_frames[0] != seat.fixed:
        return "implicitPelvis"
    if seat.soft <= 0 or seat.soft >= seat.thickness:
        return "rigidOrNoBottomReserve"
    if seat.touch <= seat.first or seat.fixed-seat.first < 3 or seat.fixed < seat.touch:
        return "noIsolatedDescent"
    if not np.isfinite(seat.gaps[seat.touch:]).all() or np.any(stage.root[seat.touch:,1] <= seat.top):
        return "missingSurfaceOrInverted"
    if not np.any(seat.gaps[seat.still:,0] < -seat.soft):
        return "noDeepHold"
    if any(sum(str(v).startswith("pelvis@") for v in row.get("support",()))>1 for row in stage.poses):
        return "ambiguousSupport"
    # Explicit stance or contacts are required for BOTH feet, including a foot
    # whose choreography would otherwise be mistaken for a stable stance.
    for side in ("left","right"):
        foot=side+"-foot"
        for row in stage.poses:
            if row["frame"]<seat.fixed:continue
            if any(name in (foot,foot+"@ground") for name in row.get("support",())):continue
            if any(c["joint"]==foot and not c.get("object") and c["startFrame"] <= row["frame"] < c["endFrame"]
                   for c in stage.contacts):continue
            return "uncertainStance"
    checks = q.get("taskChecks", {})
    if any(row["frame"] > seat.first and row.get("joint") == "pelvis" for row in checks.get("places", ())):
        return "explicitPelvisTarget"
    if any(row.get("frame",row.get("endFrame",stage.n))>seat.first and
           ("hand" in row.get("joint","") or "hand" in row.get("part",""))
           for group in ("bodyTouches","touches","holds","places") for row in checks.get(group,())):
        return "explicitHandTask"
    if any(c["endFrame"] > seat.first and c.get("joint", "").endswith("-hand") for c in stage.contacts):
        return "anchoredHand"
    for row in stage.poses:
        if row["frame"] < seat.first:
            continue
        if any("-hand" in item for item in row.get("support", ())):
            return "bracedHand"
        for name in ("leftHand", "rightHand"):
            h = row.get(name, {})
            if h.get("space", "world") not in ("world", "pelvis", "chest") or "anchor" in h:
                return "anchoredHand"
    return None


def initial_lift(seat):
    """Maintain movement by applying one shift to all seated points. Refine after actual leg IK."""
    low, high = seat.intervals(seat.still, len(seat.hits))
    if low <= 0:
        return 0., "alreadyInsideSoftRange"
    if high <= low:
        return 0., "noSoftInterval"
    # Shift toward the upper half: with the foot held, the proximal thigh follows only partway.
    rise = .25*low+.75*high
    if rise > .14*seat.size:
        return 0., "outsideLocalRange"
    return rise, None
