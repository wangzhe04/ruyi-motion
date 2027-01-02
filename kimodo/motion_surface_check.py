"""Explicit checks on a delivered take. Sliding is allowed, and a check never pins or moves anything.

Use a motion_around.Stage in scene metres. A body part contributes its skin vertices, a solid its lowest
point. Positive is a gap, negative is penetration. Windows are [startFrame, endFrame) at 30 fps.
"""
from functools import lru_cache

from motion_timeline import FPS, MAX_FRAMES

PARTS = ("left-hand", "right-hand", "left-foot", "right-foot", "left-knee", "right-knee", "either-knee")
TOLERANCE = .005
KNEE = .14                                   # radius about the knee joint in metres of the reference body
_NAME = dict(type="string", minLength=1, maxLength=40)
SCHEMA = dict(type="array", minItems=1, maxItems=24,
              description="Check sustained contact on every frame of [startFrame,endFrame), allowing sliding. Use part or solid. "
                          "Measures the delivered take, without changing the motion or adding a lock.",
              items=dict(type="object", additionalProperties=False, required=["surface", "startFrame", "endFrame"],
                         oneOf=[dict(required=["part"]), dict(required=["solid"])], properties=dict(
                  part=dict(type="string", enum=list(PARTS), description="Skin, including fingers and toes. either-knee uses the lower signed distance each frame."),
                  solid=dict(_NAME, description="Lowest point of this named obstacle against ground. Include its object in obstacles if it moves."),
                  surface=dict(_NAME, description="ground at groundMetres, or an obstacle name (even a ghost). Default for an obstacle is its nearest surface."),
                  face=dict(type="string", enum=["top"], description="Only the finite local +Y face of a box. Follows its rotation."),
                  support=dict(type="boolean", const=True, description="Include this hand, knee or foot on ground in a support estimate alongside both feet. Name the side. No lock or score change."),
                  startFrame=dict(type="integer", minimum=0, maximum=MAX_FRAMES-1),
                  endFrame=dict(type="integer", minimum=1, maximum=MAX_FRAMES),
                  toleranceMetres=dict(type="number", minimum=.001, maximum=.1, description="Allowed gap and penetration in scene metres, default 0.005."))))


def _check(row, i, frames):
    where = f"surfaceChecks[{i}]"
    if not isinstance(row, dict) or row.keys()-SCHEMA["items"]["properties"].keys():
        raise ValueError(f"{where} needs a surface check with only the listed fields.")
    if ("part" in row) == ("solid" in row) or "part" in row and row["part"] not in PARTS:
        raise ValueError(f"{where} needs one part ({', '.join(PARTS)}) or one solid.")
    for key in ("surface", "solid") if "solid" in row else ("surface",):
        if not isinstance(row.get(key), str) or not 1 <= len(row[key]) <= 40:
            raise ValueError(f"{where}.{key} needs a name.")
    if "solid" in row and row["surface"] != "ground":
        raise ValueError(f"{where}.solid measures the bottom of an obstacle against ground only.")
    if "face" in row and (row["face"] != "top" or row["surface"] == "ground"):
        raise ValueError(f"{where}.face can only be top on a box.")
    if "support" in row:
        import motion_rules
        if motion_rules.rule() < 20:
            raise ValueError(f"{where}.support needs rule 20 or later.")
        if row["support"] is not True or row["surface"] != "ground" or "solid" in row or row["part"] == "either-knee":
            raise ValueError(f"{where}.support must be true for a left or right knee, foot or hand on ground.")
    a, b = row.get("startFrame"), row.get("endFrame")
    if type(a) is not int or type(b) is not int or not 0 <= a < b or frames is not None and b > frames:
        raise ValueError(f"{where} needs 0 <= startFrame < endFrame" + (f" <= {frames}." if frames is not None else "."))
    tol = row.get("toleranceMetres", TOLERANCE)
    if type(tol) not in (int, float) or not .001 <= tol <= .1:
        raise ValueError(f"{where}.toleranceMetres must be between 0.001 and 0.1.")


def _obstacle(row, obstacles):
    name = row.get("solid", row["surface"])
    if name == "ground" and "solid" not in row:
        return None
    matches = [i for i, obs in enumerate(obstacles) if obs["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"{name!r} must name one explicit obstacle. Use obstacles[].name, not the name of its carrier.")
    k = matches[0]
    if "face" in row and obstacles[k].get("shape", "box") != "box":
        raise ValueError("face top needs a box.")
    return k


def validate(args, frames=None):
    """Admission, after kits expand and before numerical imports."""
    if "surfaceChecks" not in args:
        return
    rows = args["surfaceChecks"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= SCHEMA["maxItems"]:
        raise ValueError("surfaceChecks needs 1 to 24 checks.")
    faults = []
    for i, row in enumerate(rows):
        try:
            _check(row, i, MAX_FRAMES if frames is None else min(MAX_FRAMES, frames))
        except ValueError as exc:
            faults.append(str(exc))
            continue
        try:
            _obstacle(row, args.get("obstacles", ()))
        except ValueError as exc:
            faults.append(f"surfaceChecks[{i}] {exc}")
    if faults:
        raise ValueError("\n".join(faults))


def _bottom(solid, way, a, b, ground):
    """Signed height of the true bottom. A sampled rim can miss the floor after a turn."""
    import numpy as np
    if way is None:
        up, shift = np.tile([0., 1., 0.], (b-a, 1)), -ground
    else:
        up, shift = way[0][a:b, 1], way[1][a:b, 1]-ground
    if solid.shape in ("box", "convex"):
        return (up @ solid.corners.T).min(axis=1)+shift
    if solid.shape == "ring":
        low, axis = up @ solid.middle-solid.rim, solid.axis
    else:
        low = np.minimum(up @ solid.a, up @ solid.b)
        if solid.shape == "capsule":
            return low-solid.radius+shift
        axis = (solid.b-solid.a)/np.linalg.norm(solid.b-solid.a)
    return low-solid.radius*np.linalg.norm(np.cross(up, axis), axis=1)+shift


def _nearest(solid, points, top, near, hand=None):
    """Signed distances to the obstacle and the translation of the worst vertex to the measured surface."""
    import numpy as np
    rows = np.arange(len(points))
    if top:
        # Below the face counts as depth only within its footprint. Overhanging fingers can miss the edge.
        local = (points-solid.middle) @ solid.turned
        held = np.clip(local, -solid.half, solid.half)
        held[:, :, 1] = solid.half[1]
        move = held-local
        inside = (move[:, :, 0] == 0.) & (move[:, :, 2] == 0.)
        gap = np.where(inside, -move[:, :, 1], np.linalg.norm(move, axis=2))
        if hand is not None:
            hand.record(gap)
        if near is not None:
            gap[~near] = np.inf
        k = gap.argmin(axis=1)
        return gap[rows, k], move[rows, k] @ solid.turned.T
    gap = solid.distance(points, within=0.)
    if near is not None:
        gap[~near] = np.inf
    if solid.shape == "convex":
        # Outside a hull the planes only bound the distance. Refine every vertex that can beat the
        # first candidate, including at an edge or corner. Its own supporting plane prunes far points.
        k = gap.argmin(axis=1)
        here = points[rows, k]
        out = here-solid.surface(here)
        far = np.isfinite(gap[rows, k]) & (gap[rows, k] > 0.)
        best = np.linalg.norm(out, axis=1)
        closer = far[:, None] & (gap < best[:, None]) & (np.einsum("nmi,ni->nm", points-here[:, None], out) < 0.)
        gap[far] = np.inf
        gap[far, k[far]] = best[far]
        if closer.any():
            gap[closer] = solid.distance(points[closer], within=np.inf)
    k = gap.argmin(axis=1)
    here = points[rows, k]
    return gap[rows, k], solid.surface(here)-here


@lru_cache(maxsize=6)
def _binding(region):
    """Pack the skin patch's four weighted offsets once. One matrix product then gives all its vertices."""
    import numpy as np
    import motion_skin
    patch = motion_skin._every(region)
    joints, ids = np.unique(patch.joints, return_inverse=True)
    weights = np.zeros((patch.count, len(joints), 4))
    offsets = np.concatenate((patch.points, np.ones(patch.share.shape+(1,))), axis=2)
    np.add.at(weights, (np.arange(patch.count)[:, None], ids.reshape(patch.joints.shape)), offsets*patch.share[:, :, None])
    return joints, weights.reshape(patch.count, -1).T.copy()


def _skin(stage, part, solid, way, row, hand=None):
    """Small batches keep memory independent of take length. Use every vertex, including the fingertips."""
    import numpy as np
    side, limb = part.split("-")
    knee = limb == "knee"
    joints, weights = _binding(side+"-leg" if knee else part)
    axes = slice(1, 2) if solid is None and not knee else slice(None)
    a, b = row["startFrame"], row["endFrame"]
    gap, move = np.empty(b-a), np.zeros((b-a, 3))
    batch = 12 if solid and solid.shape == "convex" else 48
    for f in range(a, b, batch):
        s, out = slice(f, min(b, f+batch)), slice(f-a, f-a+batch)
        turned, xyz = stage.turned[s][:, joints], stage.xyz[s][:, joints]
        valid = np.isfinite(turned).all(axis=(1, 2, 3)) & np.isfinite(xyz).all(axis=(1, 2))
        turned, xyz = turned[:, :, axes], xyz[:, :, axes]
        matrices = np.concatenate((turned*stage.size, xyz[..., None]), axis=3).transpose(0, 2, 1, 3)
        points = (matrices.reshape(-1, len(weights)) @ weights).reshape(*matrices.shape[:2], -1).swapaxes(1, 2)
        near = None
        if knee:
            centre = stage.joint(side.capitalize()+"Shin")[s, None]
            near = np.linalg.norm(points-centre, axis=2) < KNEE*stage.size
        if solid is None:
            heights = np.where(near, points[:, :, 1], np.inf) if knee else points[:, :, 0]
            if hand is not None:
                hand.record(heights-stage.ground)
            gap[out] = np.where(valid, heights.min(axis=1)-stage.ground, np.nan)
            move[out, 1] = -gap[out]
            continue
        if way is not None:
            points = (points-way[1][s, None]) @ way[0][s]
        distances, step = _nearest(solid, points, "face" in row, near, hand)
        gap[out] = np.where(valid, distances, np.nan)
        move[out] = np.einsum("nij,nj->ni", way[0][s], step) if way is not None else step
    return gap, move


def _measure(stage, row, solid, hand=None):
    import numpy as np
    a, b = row["startFrame"], row["endFrame"]
    way = stage.placed.way(solid, b) if solid is not None else None
    if solid is not None and solid.carrier and (way is None or len(way[0]) < b or len(way[1]) < b):
        raise ValueError(f"Missing motion of {solid.carrier!r} through frame {b-1}.")
    if "solid" in row:
        gap = _bottom(solid, way, a, b, stage.ground)
        move = np.zeros((len(gap), 3))
        move[:, 1] = -gap
        return gap, move, {}
    import motion_skin
    if not motion_skin.can(stage.sk, stage.tracks) or stage.names != motion_skin.body()["names"]:
        raise ValueError("Skin measurements need somaskel77 and global rotations.")
    if (stage.turned.shape != (stage.n, 77, 3, 3) or stage.xyz.shape != (stage.n, 77, 3)
            or not np.isfinite(stage.size) or stage.size <= 0.):
        raise ValueError("Skin measurements need complete 77-joint tracks and a positive character scale.")
    if row["part"] != "either-knee":
        gap, move = _skin(stage, row["part"], solid, way, row, hand)
        return gap, move, {}
    left, lm = _skin(stage, "left-knee", solid, way, row)
    right, rm = _skin(stage, "right-knee", solid, way, row)
    # A touching knee may not hide the other knee going through the surface.
    return np.minimum(left, right), np.where((left <= right)[:, None], lm, rm), {"left-knee": left, "right-knee": right}


def _fix(stage, row, solid, part, frame, move):
    """Local displacement at the peak, expressed as a trial world key where one can be written."""
    import numpy as np
    if "solid" in row:
        if not solid.carrier:
            return f"Shift obstacle {solid.name!r} by moveMetres. For a moving obstacle, key its object.", None
        part = next((joint for name, joint, a, b, _ in stage.holds() if name == solid.carrier and a <= frame < b), None)
        if part is None:
            return f"Add moveMetres to the position key of {solid.carrier!r} at frame {frame}.", None
    elif solid and any(name == solid.carrier and joint == part and a <= frame < b for name, joint, a, b, _ in stage.holds()):
        return f"At pickup, adjust the grip on {solid.name!r}. The held object will follow later hand edits.", None
    if part.endswith(("-hand", "-foot")):
        from motion_keys_solve import points
        s = slice(frame, frame+1)
        tracks = dict(posed_joints=stage.xyz[s]/stage.size, global_rot_mats=stage.turned[s])
        place = points(tracks, stage.sk, part)[0]*stage.size
        side, limb = part.split("-")
        field = side+limb.capitalize()
    else:
        field, place = "pelvis", stage.root[frame]
    target = place+move
    if field == "pelvis" and target[1] <= stage.ground:
        return "Adjust pelvis height and the foot keys together. Keep the pelvis above ground.", None
    pose = {"frame": frame, field: dict(position=np.round(target, 6).tolist())}
    return f"Try {field}.position in world space at frame {frame}, blend the nearby keys and recheck.", pose


def _stats(gap, tol):
    import numpy as np
    from motion_interaction import runs
    good = np.isfinite(gap)
    valid = gap[good]
    near = np.abs(gap) <= tol
    result = dict(measuredFrames=len(valid), withinToleranceFrames=int(near.sum()),
                  longestWithinToleranceFrames=max((b-a for a, b in runs(near)), default=0), passed=bool(near.all()))
    if len(valid):
        result.update(medianMetres=round(float(np.median(valid)), 8), maxGapMetres=round(float(valid.max(initial=0.)), 8),
                      maxPenetrationMetres=round(float((-valid).max(initial=0.)), 8), maxDeviationMetres=round(float(abs(valid).max()), 8))
    return result


def _describe(stage, row, solid, gap, move, sides, every):
    import numpy as np
    from motion_interaction import runs
    start, tol = row["startFrame"], row["toleranceMetres"]
    gap = gap.round(12)                          # a key exactly at the limit survives a world transform
    sides = {part: values.round(12) for part, values in sides.items()}
    row.update(_stats(gap, tol))
    if sides:
        row["sides"] = {part: _stats(values, tol) for part, values in sides.items()}
        left, right = (np.abs(values) <= tol for values in sides.values())
        row["bothWithinToleranceFrames"] = int((left & right).sum())
        row["sideSwitches"] = int(np.count_nonzero(np.diff(left[left ^ right])))
    if every:
        row["signedMetres"] = [round(float(v), 8) if np.isfinite(v) else None for v in gap]
        row["movesMetres"] = [v.round(8).tolist() if ok else None for v, ok in zip(move, np.isfinite(gap))]
    known = np.isfinite(gap)
    if not known.all():
        row["unmeasured"] = "No finite skin or object distance in part of the window."
        row["missing"] = [dict(startFrame=start+a, endFrame=start+b) for a, b in runs(~known)]
    bad = []
    for kind, values in (("gap", gap), ("penetration", -gap)):
        for a, b in runs(known & (values > tol)):
            k = a+int(values[a:b].argmax())
            bad.append((float(values[k]), a, b, k, kind))
    row["intervals"] = len(bad)
    for value, a, b, k, kind in sorted(bad, key=lambda r: (-r[0], r[1]))[:len(bad) if every else 3]:
        part = min(sides, key=lambda side: sides[side][k]) if sides else row.get("part")
        problem = dict(startFrame=start+a, endFrame=start+b, frame=start+k, kind=kind, valueMetres=round(value, 8))
        if part:
            problem["part"] = part
        if np.isclose(np.linalg.norm(move[k]), value, rtol=1e-5, atol=1e-8):
            problem["moveMetres"] = np.round(move[k], 8).tolist()
            problem["fix"], pose = _fix(stage, row, solid, part, start+k, move[k])
            if pose:
                problem["tryPose"] = pose
        else:
            problem["fix"] = "Choose a point on the intended side of this obstacle and move the key there."
        row["worst"].append(problem)


def report(stage, checks, *, every=False):
    """Return declared evidence only. every adds signed metre samples and all failing intervals."""
    import motion_rules
    trace = motion_rules.rule() >= 13
    if trace:
        import motion_surface_trace
    rows = []
    for i, check in enumerate(checks):
        _check(check, i, stage.n)
        row = dict(check, toleranceMetres=check.get("toleranceMetres", TOLERANCE), measuredFrames=0, withinToleranceFrames=0, passed=False, worst=[])
        rows.append(row)
        try:
            index = _obstacle(check, stage.obstacles)
            solid = stage.placed.solids[index] if index is not None else None
            if solid and solid.ghost:
                row["ghost"] = True
            hand = None
            if trace and row.get("part", "").endswith("-hand") and (solid is None or "face" in row):
                hand = motion_surface_trace.Hand(row["part"].split("-")[0])
            gap, move, sides = _measure(stage, row, solid, hand)
        except (ValueError, FileNotFoundError, ImportError) as exc:
            row["unmeasured"] = str(exc)
            if every:
                row["signedMetres"] = [None]*(row["endFrame"]-row["startFrame"])
                row["movesMetres"] = [None]*(row["endFrame"]-row["startFrame"])
            continue
        _describe(stage, row, solid, gap, move, sides, every)
        if trace:
            try:
                row["trace"] = motion_surface_trace.describe(stage, row, solid, gap, hand, every)
            except (ImportError, FileNotFoundError, ValueError, ArithmeticError) as exc:
                # An optional centre path may be unavailable even when the obstacle bottom is measurable.
                row["trace"] = dict(unmeasured=str(exc))
    extra = {}
    if trace:
        extra["traceMethod"] = motion_surface_trace.METHOD
    if motion_rules.rule() >= 20:
        if any("patch" in row.get("trace", {}).get("palm", {}) for row in rows):
            extra["traceMethod"] += motion_surface_trace.PATCH
        if claims := [row for row in rows if row.get("support")]:
            try:
                import motion_surface_support
                extra["support"] = motion_surface_support.describe(stage, claims, every)
            except (ImportError, FileNotFoundError, ValueError, ArithmeticError, KeyError, IndexError) as exc:
                extra["support"] = dict(unmeasured=str(exc))
    return dict(schema="ruyi.motion.surfaceChecks.v1", passed=bool(rows) and all(row["passed"] for row in rows), checks=rows,
                space="world", up="Y", unit="metres", fps=FPS, endFrameExclusive=True, groundMetres=stage.ground, characterScale=stage.size,
                method="Minimum signed distance each frame: positive gap, negative depth. Skin includes fingers and toes. Knee radius is 0.14 x characterScale metres.",
                notMeasured=["pressure", "contact area", "sliding", "between skin vertices", "between frames", "other parts or surfaces"],
                **extra)
