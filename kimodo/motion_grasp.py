"""Evidence at the skin of a hand, distinct from the binding that moves a prop.

Distances are to the actual non-ghost collision parts. Negative values measure depth in one
part. Overlapping parts can hide a deeper penetration into their union. No mesh is inferred
from an object's origin. Close skin samples cannot establish friction, force or grip strength.
"""
from functools import lru_cache

import numpy as np

import motion_rules
import motion_skin
from motion_surface_check import _binding


BAND, REVIEW = .005, .010                  # world metres, descriptive bands only
NEIGHBOURS = 4
_REASON = ("Use the object's named collision parts and a 77-joint skin. An origin or an attachment "
           "is not enough to measure hand contact.")


@lru_cache(maxsize=2)
def _weights(part):
    """Barycentric vertex areas on the reference hand, normalized across this patch."""
    body = motion_skin.body()
    ids = np.flatnonzero(body["part"] == motion_skin.PARTS.index(part))
    faces = body["faces"]
    a, b, c = body["points"][faces].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    weights = np.bincount(faces.ravel(), weights=np.repeat(areas, 3), minlength=len(body["points"]))[ids]
    return weights/weights.sum()


def _points(stage, part, frames):
    joints, weights = _binding(part)
    turned = stage.turned[frames][:, joints]*stage.size
    xyz = stage.xyz[frames][:, joints]
    mats = np.concatenate((turned, xyz[..., None]), axis=3).transpose(0, 2, 1, 3)
    return (mats.reshape(-1, len(weights)) @ weights).reshape(len(xyz), 3, -1).swapaxes(1, 2)


def _distances(points, solid):
    # A hull's planes bound distance from outside. Refine the 5 mm band and every
    # candidate that could be the nearest one, including beyond a corner.
    if solid.shape != "convex":
        return solid.distance(points)
    d = solid.distance(points, within=BAND+1e-9)
    i = np.arange(len(d))
    k = d.argmin(axis=1)
    far = d[i, k] > BAND
    if far.any():
        here = points[i, k]
        delta = here-solid.surface(here)
        best = np.linalg.norm(delta, axis=1)
        try_more = (far[:, None] & (d < best[:, None]) &
                    (np.einsum("nmi,ni->nm", points-here[:, None], delta) < 0.))
        d[far] = np.inf
        d[i[far], k[far]] = best[far]
        if try_more.any():
            d[try_more] = solid.distance(points[try_more], within=np.inf)
    return d


def _series(stage, name, part, a, b, solids, collect=False, *, on=None, band_limit=BAND, patches=None, projections=None, pairs=None):
    """Reduce each skin batch before the next one. Keep only per-frame summaries."""
    turn, shift = stage.placed.way(solids[0], b)
    weights, owners = _weights(part), motion_skin.owners(part)
    if len(turn) < b or len(shift) < b:
        return None
    step = 8 if any(s.shape == "convex" for s in solids) else 32
    pieces, contacts = [], []
    for f in range(a, b, step):
        span = slice(f, min(f+step, b))
        points = _points(stage, part, span)
        local = (points-shift[span, None]) @ turn[span]
        gap = np.full(points.shape[:2], np.inf)
        which = np.zeros(len(points), np.int32)
        if collect:
            nearest = np.zeros(gap.shape, np.int32)
        for i, solid in enumerate(solids):
            d = _distances(local, solid)
            if collect and i:
                nearest[d < gap] = i
            which[d.min(axis=1) < gap.min(axis=1)] = i
            np.minimum(gap, d, out=gap)
        k = gap.argmin(axis=1)
        j = np.arange(len(points))
        if collect and contacts is not None:
            try:
                import motion_grasp_contact
                contacts.append(motion_grasp_contact.collect(stage, part, span, solids, turn[span],
                                                              local, gap, nearest, gap[j, k] >= -REVIEW,
                                                              on=on, band_limit=band_limit,
                                                              projection=(projections or {}).get((on, band_limit))))
            except (ImportError, FileNotFoundError, ValueError, ArithmeticError):
                contacts = None  # Patch evidence cannot invalidate the distance series.
        if collect and patches:
            # A named patch must still use the nearest part of the entire object.
            # Reduce all requested bands now, without rebuilding the skin or distances.
            for (target, limit), out in patches.items():
                if out is None:
                    continue
                try:
                    import motion_grasp_contact
                    out[f-a:f-a+len(points)] = motion_grasp_contact.collect(
                        stage, part, span, solids, turn[span], local, gap, nearest, gap[j, k] >= -REVIEW,
                        on=target, band_limit=limit, projection=(projections or {}).get((target, limit)),
                        pairs=(pairs or {}).get((target, limit)))
                except (ImportError, FileNotFoundError, ValueError, ArithmeticError):
                    patches[target, limit] = None
        pieces.append((gap[j, k], points[j, k], which, owners[k],
                       (np.abs(gap) <= BAND) @ weights, (gap < -REVIEW) @ weights))
    if not pieces:
        return None
    d, at, which, owner, near, deep = (np.concatenate(block) for block in zip(*pieces))
    if not np.isfinite(d).all():
        return None
    result = dict(first=a, gap=d, point=at, solid=which, owner=owner, near=near, deep=deep, parts=solids)
    if collect:
        result["contact"] = None if contacts is None else np.concatenate(contacts)
    return result


def _rounded(values):
    return round(float(values), 6)


def _peak(series, a, b):
    start, end = a-series["first"], b-series["first"]
    gap = series["gap"][start:end]
    k = start+int(np.abs(gap).argmax())
    g = series["gap"][k]
    return dict(frame=series["first"]+k, signedMetres=_rounded(g), solid=series["parts"][series["solid"][k]].name,
                bone=motion_skin.body()["names"][series["owner"][k]], at=series["point"][k].round(6).tolist())


def _hint(point, hand):
    control = hand.split("-")[0]+"Hand"
    if point["signedMetres"] > 0:
        return (f"At frame {point['frame']} bring {control} to {point['solid']} before the pickup. "
                "Check that the grip origin is on a real part.")
    return (f"At frame {point['frame']} check {point['bone']} inside {point['solid']}. "
            f"Try a looser {control}.fingers shape or offset the grip before binding. "
            "Moving a bound hand can move the prop with it.")


def both_hands(stage, a, b, *, name=None, share=.9):
    """The name of a thing that goes along with both hands, their skin at its skin or inside it in nearly all frames from a up to b. Else None.
    It goes by the skin and the visible parts alone, whether the thing is bound to a hand, the hips or its own keys."""
    b = min(b, stage.n)
    names = {solid.carrier for solid in stage.placed.solids[:len(stage.obstacles)] if not solid.ghost} & set(stage.moving)
    for name in sorted(names if name is None else names & {name}):
        if a >= b or not _goes_along(stage, name, a, b, share):
            continue
        # Only these frames: the whole hold may be a hundred times as long.
        study = Study(stage, [dict(object=name, joint=hand, startFrame=a, endFrame=b) for hand in ("left-hand", "right-hand")], window=(a, b))
        gaps = [study.measure(name, hand) for hand in ("left-hand", "right-hand")]
        if all(row is not None for row in gaps):
            near = np.logical_and(*(row["gap"][a-row["first"]:b-row["first"]] <= REVIEW for row in gaps))
            if len(near) and near.mean() >= share:
                return name
    return None


def _goes_along(stage, name, a, b, share):
    """Both palms keep their spot on a thing that travels, and it is not worn. Hands that slide along a rail or hang beside a skirt carry nothing."""
    turned, at = (track[a:b] for track in stage.moving[name])
    palms = [stage.palms[side][0][a:b] for side in ("left", "right")]
    for palm in palms:
        local = np.einsum("nji,nj->ni", turned, palm-at)
        spot = np.median(local, axis=0)
        slip = np.quantile(np.linalg.norm(local-spot, axis=1), share)
        travel = np.linalg.norm(np.ptp(turned @ spot+at, axis=0))
        if slip > .05*stage.size or slip > travel/2 or travel < .01*stage.size:
            return False
    # Arms that just hang have the middle of the palms .19 m below the hips and .11 m in front of them. A thing that open hands touch there is worn.
    # Fists hold it: the handles of a barrow.
    import motion_interaction
    if all(np.median(motion_interaction.finger_curl(stage, side)[a:b]) >= motion_interaction.FIST for side in ("left", "right")):
        return True
    off = (palms[0]+palms[1])/2-stage.joint("Hips")[a:b]
    return np.median(np.linalg.norm(off[:, [0, 2]], axis=1)) > .15*stage.size or np.median(off[:, 1]) > .05*stage.size


class Study:
    """One distance series per (object, hand), shared by holds, transfers and requested tests."""

    def __init__(self, stage, goals=(), window=None, collect=False):
        self.stage = stage
        self.patches = {}
        self.pairs = {}  # Optional per-take named-patch capture for opt-in grip trials.
        self.projections = {}
        self.requested = {}
        self.collect = collect and motion_rules.rule() >= 19
        self.touches = []
        self.anchors = []
        lo, hi = window or (0, stage.n)
        self.holds, self.switches, self.bounds, self.cache = [], [], {}, {}
        def include(name, hand, a, b):
            old = self.bounds.get((name, hand), (a, b))
            self.bounds[name, hand] = min(a, old[0]), max(b, old[1])
        for row in goals:
            include(row["object"], row["joint"], row["startFrame"], row["endFrame"])
            if self.collect and motion_rules.rule() >= 22 and ("onSolid" in row or "evidence" in row):
                on, limit = row.get("onSolid"), min(row.get("toleranceMetres", BAND), BAND)
                if row.get("evidence") == "palmBelow" and motion_rules.rule() >= 41:
                    self.projections.setdefault((row["object"], row["joint"]), {})[on, limit] = None
                if on is not None or limit != BAND:
                    self.requested.setdefault((row["object"], row["joint"]), {})[on, limit] = None
            a, b = max(lo, row["startFrame"]), min(hi, row["endFrame"])
            if self.collect and a < b:
                self.touches.append((row["object"], row["joint"], a, b))
        for thing in stage.objects:
            if thing.get("foreign"):
                continue
            name, previous = thing["name"], None
            for hold in thing.get("held", ()):
                hand = hold["joint"]
                if hand not in ("left-hand", "right-hand"):
                    previous = None
                    continue
                a, b = max(lo, hold["startFrame"]), min(hi, hold["endFrame"])
                if a < b:
                    self.holds.append((name, hand, a, b))
                    include(name, hand, a, b)
                f = hold["startFrame"]
                if (previous and previous["joint"] != hand and previous["endFrame"] == f
                        and lo <= f < hi and not hold.get("passed") and not previous.get("passed")):
                    first, last = max(lo, f-NEIGHBOURS), min(hi, f+NEIGHBOURS+1)
                    self.switches.append((name, previous["joint"], hand, f, first, last))
                    include(name, previous["joint"], first, last)
                    include(name, hand, first, last)
                previous = hold
        # A moving part can be animated directly with a hand locked to it. This is
        # not a held binding. Keep that distinction in both the receipt and the checks.
        if motion_rules.rule() >= 33:
            own = {v.get("name") for v in stage.objects if not v.get("foreign")}
            seen = set(self.holds)
            for row in getattr(stage, "contacts", ()):
                hand, name = row.get("joint"), row.get("object")
                if hand not in ("left-hand", "right-hand") or not name or name not in own or row.get("strike"):
                    continue
                a, b = max(lo, row["startFrame"]), min(hi, row["endFrame"])
                item = name, hand, a, b
                if a < b and item not in seen:
                    seen.add(item)
                    include(*item)
                    self.anchors.append(item)

    def measure(self, name, hand):
        key = name, hand
        if key not in self.cache:
            s = self.stage
            self.cache[key] = None
            pieces = [solid for solid in s.placed.solids[:len(s.obstacles)] if solid.carrier == name and not solid.ghost]
            if pieces and name in s.moving and motion_skin.can(s.sk, s.tracks):
                try:
                    if s.names == motion_skin.body()["names"]:
                        a, b = self.bounds[key]
                        patches = None
                        if key in self.requested:
                            # Counts 0..4. At most 16 checks × 1500 frames × 6 bytes, kept inside this Study.
                            patches = {(on, limit): np.empty((b-a, 5+int(on is not None)), dtype=np.uint8)
                                       for on, limit in self.requested[key]
                                       if on is None or any(part.name == on for part in pieces)}
                        projections = self.projections.get(key)
                        if projections:
                            from motion_grasp_contact import Projection
                            for target in projections:
                                projections[target] = Projection(pieces, target[0], a, b)
                        self.cache[key] = _series(s, name, hand, a, b, pieces, collect=self.collect,
                                                  patches=patches, projections=projections, pairs=self.pairs.get(key))
                        if patches and self.cache[key] is not None:
                            for (on, limit), out in patches.items():
                                self.patches[name, hand, on, limit] = out
                except (ImportError, FileNotFoundError, ValueError, ArithmeticError):
                    pass
        return self.cache[key]

    def _evidence(self, row, series, result):
        """Check named, exposed patches without discarding penetration into other parts."""
        name, joint = row["object"], row["joint"]
        a, b = row["startFrame"], row["endFrame"]
        on, mode = row.get("onSolid"), row.get("evidence")
        limit = min(result["toleranceMetres"], BAND)
        result.update(distanceFrames=result["withinFrames"], evidenceBandMetres=limit)
        if on and not any(s.name == on for s in series["parts"]):
            result.update(passed=False, withinFrames=0, evidenceFrames=0, missingFrame=a, missingEndFrame=b,
                          why=f"No visible collision part {on!r} belongs to {name!r}.",
                          fix="Check the obstacle name, its object and whether it is a ghost.")
            return result
        index = {None: 5, "handle": 0, "opposed120": 2, "opposed150": 3, "palmBelow": 4}[mode]
        if on is None and limit == BAND and "contact" in series:
            observed = series["contact"]
        else:
            key = (name, joint, on, limit)
            if key not in self.patches:
                observed = None
                try:
                    v = _series(self.stage, name, joint, *self.bounds[name, joint], series["parts"],
                                collect=True, on=on, band_limit=limit)
                    if v is not None:
                        observed = v["contact"]
                except (ImportError, FileNotFoundError, ValueError, ArithmeticError):
                    pass
                self.patches[key] = observed
            observed = self.patches[key]
        if observed is None:
            result.pop("withinFrames")
            if result["passed"]:
                result.update(passed=None, why="Finger or palm patch evidence could not be measured.")
            else:
                result["unmeasured"] = "Patch evidence is missing. The whole-hand distance already failed."
            return result
        span = slice(a-series["first"], b-series["first"])
        found = observed[span, index] > 0
        inside = np.abs(series["gap"][span]) <= result["toleranceMetres"]
        count = int((found & inside).sum())
        result.update(evidenceFrames=int(found.sum()), withinFrames=count, passed=count == b-a)
        if mode == "palmBelow" and motion_rules.rule() >= 41:
            views = self.projections.setdefault((name, joint), {})
            coverage = views.get((on, limit))
            if coverage is None:
                # An independent evaluator can ask about a patch not declared
                # when this study was built. Do not consume another part's data.
                from motion_grasp_contact import Projection
                bounds = self.bounds[name, joint]
                coverage = Projection(series["parts"], on, *bounds)
                if coverage.box is not None:
                    _series(self.stage, name, joint, *bounds, series["parts"], collect=True,
                            on=on, band_limit=limit, projections={(on, limit): coverage})
                views[on, limit] = coverage
            result["palmProjection"] = coverage.summary(a, b, found & (np.abs(series["gap"][span]) <= limit))
        if not found.all():
            first = int((~found).argmax())
            resume = np.flatnonzero(found[first:])
            stop = first+int(resume[0]) if len(resume) else b-a
            result.update(missingFrame=a+first, missingEndFrame=a+stop)
            reason = f"Frames {a+first} to {a+stop-1} lack {mode or 'contact'} evidence on {on or name}."
            advice = {"opposed120": "Seat the thumb and a fingertip on opposite sides of one convex part.",
                      "opposed150": "Align the thumb and another fingertip more directly across one convex part.",
                      "palmBelow": "Place an upward-facing palm under the object.",
                      "handle": "Check the exposed handle and palm offset.",
                      None: "Move the hand to the named surface and check the approach."}[mode]
            result.update(why=" ".join(filter(None, [result.get("why"), reason])),
                          fix=" ".join(filter(None, [result.get("fix"), advice])))
            if mode == "palmBelow" and motion_rules.rule() >= 48:
                from motion_underhand import explain
                if info := explain(self, result):
                    result.update(palmSection=info, fix=info["fix"])
        return result

    def test(self, row):
        """A two-sided maximum error across all frames. Do not rely on a binding to pass."""
        hand, name = row["joint"], row["object"]
        a, b = row["startFrame"], row["endFrame"]
        v = self.measure(name, hand)
        if v is None:
            return dict(row, passed=None, why=_REASON)
        gap = v["gap"][a-v["first"]:b-v["first"]]
        tol = row.get("toleranceMetres", BAND)
        count = int((np.abs(gap) <= tol).sum())
        result = dict(row, toleranceMetres=tol, passed=count == b-a, withinFrames=count, **_peak(v, a, b))
        if count < b-a:
            result.update(why=f"{count} of {b-a} frames within ±{1000*tol:g} mm of the collision shape.",
                          fix=_hint(result, hand))
        if motion_rules.rule() >= 22 and ("evidence" in row or "onSolid" in row):
            return self._evidence(row, v, result)
        return result

    def hold(self, name, hand, a, b):
        row = dict(object=name, joint=hand, startFrame=a, endFrame=b)
        v = self.measure(name, hand)
        if v is None:
            return dict(row, unmeasured=_REASON)
        i = slice(a-v["first"], b-v["first"])
        d = v["gap"][i]
        peak = _peak(v, a, b)
        row.update(peak=peak, closestMetres=_rounded(d.min()), farthestMetres=_rounded(d.max()),
                   nearFrames=int((v["near"][i] > 0).sum()), withinFrames=int((np.abs(d) <= BAND).sum()),
                   separatedFrames=int((d > REVIEW).sum()), deepFrames=int((d < -REVIEW).sum()),
                   maxDeepShare=_rounded(v["deep"][i].max()), maxNearShare=_rounded(v["near"][i].max()))
        if row["separatedFrames"] or row["deepFrames"]:
            row["fix"] = _hint(peak, hand)
        return row

    def transfer(self, name, give, take, f, a, b):
        row = dict(object=name, giving=give, receiving=take, frame=f, startFrame=a, endFrame=b)
        left, right = self.measure(name, give), self.measure(name, take)
        if left is None or right is None:
            return dict(row, unmeasured=_REASON)
        old, new = [s["gap"][a-s["first"]:b-s["first"]] for s in (left, right)]
        row.update(simultaneousFrames=int(((np.abs(old) <= REVIEW) & (np.abs(new) <= REVIEW)).sum()),
                   bothAwayFrames=int(((old > REVIEW) & (new > REVIEW)).sum()),
                   receivingMetres=_rounded(new[f-a]), givingMetres=_rounded(old[f-a]))
        if a < f:
            row["beforeReleaseMetres"] = _rounded(old[f-a-1])
        if new[f-a] > REVIEW or a < f and old[f-a-1] > REVIEW:
            row["fix"] = f"Check the handoff at frame {f}. Reach the grip with the receiving hand before releasing the other."
        return row

    def report(self):
        if not self.holds and not self.switches and not self.touches and not self.anchors:
            return None
        result = dict(schema="ruyi.motion.grasp.v1", nearMetres=BAND, reviewMetres=REVIEW,
                    method="Minimum skin distance per frame to any explicit non-ghost part. Negative is inside one part. "
                           "nearFrames counts any sample in band, withinFrames the deepest sample. Share is weighted by bind area. "
                           "Transfers use the review band. These are geometry observations, not proof of support.",
                    holds=[self.hold(*row) for row in self.holds], transfers=[self.transfer(*row) for row in self.switches])
        if self.anchors:
            result["anchors"] = []
            for obj, hand, a, b in self.anchors:
                row = self.hold(obj, hand, a, b)
                if "fix" in row:
                    peak = row["peak"]
                    cue = "bring the palm closer to" if peak["signedMetres"] > 0 else "move the hand clear of"
                    row["fix"] = (f"At frame {peak['frame']}, {cue} {peak['solid']}. Check the {hand} target "
                                  f"in {obj} space and its contact interval [{a}, {b}).")
                result["anchors"].append(row)
        if self.collect:
            import motion_grasp_contact
            result["contacts"] = motion_grasp_contact.observe(self)
        return result
