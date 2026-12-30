"""Optional second pass for steps supported by both hands, after walking and body timing are settled."""
import numpy as np

import motion_fixes
import motion_keys
import motion_keys_solve as solver
import motion_rules
import motion_treads


def _possible(stepped):
    decks = [row for row in stepped.get("obstacles", ()) if row.get("kind") == "floor"
             and not row.get("ghost") and not row.get("object") and "boxMax" in row]
    if not decks:
        return False
    contacts = stepped.get("contacts", ())
    ground, scale = stepped.get("groundMetres", 0.), stepped.get("characterScale", 1.)
    if not motion_treads.bracing(contacts, -1, stepped["poses"][-1]["frame"]+1):
        return False
    for side in solver.SIDES:
        name = side+"Foot"
        poses = [row for row in stepped["poses"] if name in row]
        for first, last in zip(poses, poses[1:]):
            f, g = first["frame"], last["frame"]
            if g-f < 8 or first.get("ease", "smooth") != "smooth" or not motion_treads.bracing(contacts, f, g):
                continue
            if any(row["startFrame"] <= f and g <= row["endFrame"] for row in stepped.get("gait", ())):
                continue
            if any(row["joint"] == side+"-foot" and row["startFrame"] <= f and g < row["endFrame"] for row in contacts):
                continue
            feet = first[name], last[name]
            if any(foot.get("space", "world") != "world" or "position" not in foot
                   or "pivot" in foot or "pitchDegrees" in foot for foot in feet):
                continue
            p, q = (np.asarray(foot["position"]) for foot in feet)
            if (max(p[1], q[1])-ground >= .05 and .10 <= np.linalg.norm((q-p)[[0, 2]]) <= .80
                    and any(abs(deck["boxMax"][1]/scale-max(p[1], q[1])) <= .015 for deck in decks)):
                return True
    return False


def _changes(first, second):
    """At delivery precision only legs may differ, including their toe bends."""
    xyz, next_xyz = (result[1].astype(np.float32) for result in (first, second))
    if not np.array_equal(xyz, next_xyz):
        return None
    pose, other = (result[0].astype(np.float32) for result in (first, second))
    changed = (pose != other).any(axis=(2, 3))
    rows = []
    for side, parts in solver.SIDES.items():
        ids = [*parts["leg"], parts["toe"]]
        frames = np.flatnonzero(changed[:, ids].any(axis=1))
        changed[:, ids] = False
        if len(frames):
            for group in np.split(frames, np.flatnonzero(np.diff(frames) > 1)+1):
                rows.append(dict(joint=side+"-foot", startFrame=int(group[0]), endFrame=int(group[-1])+1))
    return None if changed.any() else rows


def _assess(args, stepped, sk, found):
    """Evaluate the actual candidate. Calling measure here would start the planner again."""
    r, p, _, detours, leans = found
    asked, planned = motion_keys.leaning(args, leans), motion_keys.leaning(stepped, leans)
    turned, _ = motion_keys.motion_face.act(r.copy(), p, asked, sk, motion_keys.seen(asked, r, p, sk))
    data = dict(local_rot_mats=turned.astype(np.float32), root_positions=p.astype(np.float32))
    details = []
    report = motion_keys.assess(asked, planned, [], data, sk, None, {}, detours, details=details)
    return report, details


def _improved(change, before, after):
    """Require an actual clearance or sliding improvement at this foot, in this interval."""
    def total(report, group, who, field):
        return sum(row[field] for row in report.get(group, ()) if row[who] == change["joint"]
                   and row["startFrame"] < change["endFrame"] and change["startFrame"] < row["endFrame"])
    for group, who, field, gain in (("clearance", "part", "depthMetres", .005), ("soleMotion", "joint", "driftMetres", .01)):
        if total(before, group, who, field)-total(after, group, who, field) >= gain:
            return True
    return False


def _preserved(before, after):
    for group, metric in (("targets", "errorMetres"), ("contacts", "maxDriftMetres")):
        old, new = before.get(group, ()), after.get(group, ())
        if len(old) != len(new):
            return False
        for a, b in zip(old, new):
            if (any(a.get(k) != b.get(k) for k in ("joint", "frame", "object", "startFrame", "endFrame"))
                    or b.get(metric, 0.) > a.get(metric, 0.)+.0005):
                return False
    return before["interaction"]["scoreV2"] <= after["interaction"]["scoreV2"]


def select(args, stepped, base, frames, sourced, sk, result):
    """Keep the first solution unless the braced swing alone improves at delivery precision."""
    if motion_rules.rule() < 21 or not args.get("layers", {}).get("bracedSteps"):
        return stepped, result

    def skip(reason):
        return dict(stepped, bracedStepsReport=dict(kept=False, reason=reason)), result

    if (base is not None or sourced or args.get("draft") or args.get("partners")
            or args["layers"].get("phrasing") or motion_keys._grip_offsets(args)):
        return skip("Use a standalone full take without borrowed poses, phrasing or grip offsets for this adjustment.")
    if not _possible(stepped):
        return skip("No eligible step was found. Check the tread height, both hand contacts and any written foot locks or heel angles.")

    # Reuse the original expanded walk and the exact eased intervals chosen for the upper body.
    trial = dict(stepped, _tryBraced=True)
    try:
        alternate = solver.solve(trial, None, frames, {})
        changes = _changes(result, alternate)
        if changes is None:
            return skip("The step would move the pelvis or upper body. Check the stance and hand reach before stepping.")
        if not changes:
            return skip("No alternate swing fits here. Check foot locks, heel angles and clearance around the knee.")
        before, old = _assess(args, stepped, sk, result)
        after, new = _assess(args, trial, sk, alternate)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return skip("The alternate swing could not be verified. Check the contact windows and add an intermediate foot pose.")
    if not _preserved(before, after) or not motion_fixes.safer(before, old, after, new):
        return skip("The alternate swing would worsen another check. Keep the original motion and review the hand and foot targets.")
    if not all(_improved(row, before, after) for row in changes):
        return skip("The alternate swing did not reduce clipping or sliding in every changed interval.")
    return dict(trial, bracedStepsReport=dict(kept=True, reason="Less foot clipping or sliding with the same pelvis and upper body.",
                                             changes=changes)), alternate
