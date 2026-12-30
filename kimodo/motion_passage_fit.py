"""Optional correction for a measured doorway. Keep explicit checks independent of the motion layer."""
import numpy as np

import motion_around
import motion_braced_steps
import motion_fixes
import motion_keys
import motion_keys_solve as solver
import motion_passage
import motion_rules


def _stage(args, sk, found):
    r, p = found[:2]
    turned, _ = motion_keys.motion_face.act(r.copy(), p, args, sk, motion_keys.seen(args, r, p, sk))
    channels = dict(local_rot_mats=turned.astype(np.float32), root_positions=p.astype(np.float32))
    return motion_around.of_request(args, channels, sk)


def _fade(distance, width):
    w = np.clip(1.-distance/width, 0., 1.)
    return w*w*(3.-2.*w)


def _turns(stage, gate, stepped, row):
    """Add to the existing twist, including the interpolation between written angles and generated walk poses."""
    a, b = row["startFrame"], row["endFrame"]
    goal = row.get("minSideDegrees", 0.)
    if row.get("leastSideDegrees", 0.) >= goal:
        return {}
    arm = stage.joint("LeftArm")-stage.joint("RightArm")
    angle = (np.degrees(np.arctan2(-(arm @ gate.normal), arm @ gate.across))+90.) % 180.-90.
    z = stage.root @ gate.normal
    distance = np.maximum(gate.near-z, z-gate.far)/stage.size
    axis = angle[a:b][distance[a:b] <= .16]
    direction = -1. if len(axis) and np.median(axis) < 0. else 1.
    weight = _fade(distance-.165, .18)
    poses = stepped["poses"]
    through = a+np.flatnonzero(distance[a:b] <= .12)
    # Quick automatic walks can cross the slab between two long strides. Start the turn while
    # the preceding foot is still in flight, rather than waiting for the key inside the gap.
    for pose in poses:
        if "auto" in pose and len(through):
            f = pose["frame"]
            weight[f] = max(weight[f], _fade(np.min(abs(through-f))-2., 23.))
    indices = [i for i, item in enumerate(poses) if a < item["frame"] < b-1 and weight[item["frame"]] > 0.]
    if not indices:
        return {}
    body = solver.Solver(stepped, None, stage.n, {})

    def channel(i, pose):
        return pose.get("spine", {}).get("twistDegrees", 0. if body.covers(i, 2) else None)

    track = body.scalar(channel, np.zeros((stage.n, 1)), part="spine")[:, 0]
    result = {}
    for i in range(max(0, indices[0]-1), min(len(poses), indices[-1]+2)):
        f = poses[i]["frame"]
        if not a <= f < b:
            continue
        room = 4. if "auto" in poses[i] else 8.
        delta = direction*max(0., min(90., goal+room)-angle[f]*direction)*weight[f] if a < f < b-1 else 0.
        value = float(np.clip(track[f]+delta, -60., 60.))
        if not delta and "twistDegrees" in poses[i].get("spine", {}):
            continue
        result[f] = round(value, 3)
    return result


def _outward(stage, issue):
    """A small horizontal displacement along the local normal. The new turn can expose a different obstacle."""
    if issue.get("clear") is not False or "at" not in issue:
        return
    solid = next((s for s in stage.placed.solids if s.name == issue["obstacle"]), None)
    if not solid or solid.carrier:
        return
    out = solid.out(np.asarray([issue["at"]]))[0]
    out[1] = 0.
    distance = issue.get("clearanceMetres", 0.)-issue["signedMetres"]+.004*stage.size
    n2 = float(out @ out)
    if n2 >= .25 and distance <= .042*stage.size*np.sqrt(n2):
        return issue["closestFrame"], out*(distance/n2)


def _trial(args, stepped, row, turns, shifts, n):
    """Move only the torso and hip tracks. Replanning a step here could remove a frame of support."""
    a, b = row["startFrame"], row["endFrame"]
    trial, edits = stepped, {}
    size = args.get("characterScale", 1.)
    if shifts:
        times = np.arange(n)
        offset = sum(_fade(np.abs(times-at)-4., 16.)[:, None]*v for at, v in shifts)
        offset[:a+1] = 0.
        offset[b-1:] = 0.
        length = np.linalg.norm(offset, axis=1)
        peak = length.max()
        if peak > .045*size:
            if len(shifts) < 2 or peak > .06*size:
                return None, []
            # Successive nudges can overlap. Keep their direction and soften only the peaks,
            # leaving a shift at the opposite jamb undisturbed.
            high = length > .04*size
            limited = .04*size+.005*size*np.tanh((length[high]-.04*size)/(.005*size))
            offset[high] *= (limited/length[high])[:, None]
        poses = []
        for pose in stepped["poses"]:
            f = pose["frame"]
            if "position" in pose.get("pelvis", {}) and np.linalg.norm(offset[f]) > .00001:
                point = np.asarray(pose["pelvis"]["position"])+offset[f]/size
                edits[f] = dict(frame=f, pelvis=dict(position=(point*size).round(6).tolist()))
                pose = dict(pose, pelvis=dict(pose["pelvis"], position=point.tolist()))
            poses.append(pose)
        trial = dict(stepped, poses=poses)
        if stepped.get("gait"):
            trial["gait"] = []
            for gait in stepped["gait"]:
                f = gait["startFrame"]
                path = np.asarray(gait["pelvis"])
                local = offset[f:f+len(path)]
                if np.linalg.norm(local, axis=1).max(initial=0.) > .00001:
                    changed = path+local/size
                    for j in np.flatnonzero(np.linalg.norm(local, axis=1) > .00001):
                        k = int(f+j)
                        if k not in edits:
                            edits[k] = dict(frame=k, auto=True, pelvis=dict(position=(changed[j]*size).round(6).tolist()))
                    gait = dict(gait, pelvis=changed.tolist())
                trial["gait"].append(gait)
    poses = []
    for pose in trial["poses"]:
        f = pose["frame"]
        if f in turns:
            change = dict(twistDegrees=turns[f])
            edit = edits.setdefault(f, dict(frame=f))
            edit["spine"] = change
            if "auto" in pose:
                edit["auto"] = True
            pose = dict(pose, spine=dict(pose.get("spine", {}), **change))
        poses.append(pose)
    return dict(trial, poses=poses), [edits[k] for k in sorted(edits)]


def _outside(first, second, row):
    a, b = row["startFrame"], row["endFrame"]
    return any(not np.allclose(x[edge], y[edge], atol=1.e-6, rtol=0.)
               for x, y in zip(first[:2], second[:2]) for edge in (slice(0, a), slice(b, None)))


def _kept(before, old, after, new, size):
    """A gained crossing can trade notes but neither new warnings nor materially worse balance."""
    if (not motion_braced_steps._preserved(before, after)
            or not motion_fixes.safer(before, old, after, new, gains=True)
            or after["interaction"]["counts"]["warning"] > before["interaction"]["counts"]["warning"]):
        return False
    for event in new:
        if event["severity"] != "warning":
            continue
        related = [prior for prior in old if prior["severity"] != "note" and motion_fixes.same(event, prior)]
        if any(motion_fixes._no_worse(event, prior) for prior in related):
            continue
        if event["kind"] != "off_balance" or not any(
                motion_fixes.amount(event) <= motion_fixes.amount(prior)+.002*size for prior in related):
            return False
    return True


def select(args, stepped, base, frames, sourced, sk, result):
    """One failed crossing at a time. Bound the number of attempts. Re-check the entire take before keeping a change."""
    if motion_rules.rule() < 27 or not args.get("layers", {}).get("passageFit"):
        return stepped, result

    def skip(why):
        return dict(stepped, passageFitReport=dict(kept=False, why=why)), result

    layers = args["layers"]
    if not args.get("taskChecks", {}).get("passages"):
        return skip("Specify the jambs and the crossing window in taskChecks.passages.")
    if (base is not None or sourced or args.get("draft") or args.get("partners") or args.get("ballistic")
            or any(layers.get(name) for name in ("panelReach", "bracedSteps", "phrasing"))
            or any(o.get("held") or o.get("flights") for o in args.get("objects", ()))):
        return skip("Use a standalone walk without borrowed poses, held props, flights or other body adjustments.")
    try:
        before, old = motion_braced_steps._assess(args, stepped, sk, result)
        rows = before["task"]["checks"]["passages"]
        failed = [i for i, row in enumerate(rows) if row["passed"] is not True]
        if not failed:
            return skip("The requested crossings already pass.")
        if len(failed) != 1:
            return skip("Work on one blocked crossing at a time.")
        index = failed[0]
        issue = rows[index]
        if not issue.get("crosses") or "leastSideDegrees" not in issue:
            return skip("Check the jambs, the path of the spine and the time window before adjusting the turn.")
        row = args["taskChecks"]["passages"][index]
        stage = _stage(args, sk, result)
        by = {s.name: s for s in stage.placed.solids if not s.ghost}
        gate = motion_passage.opening(*(by[name] for name in row["jambs"]))
        turns, shifts = _turns(stage, gate, stepped, issue), []
        # A forearm can pass the leaf before the torso enters the gap, while a trailing
        # hand can approach the other jamb afterwards. Remeasure both after every move.
        for attempt in range(6):
            if attempt or not turns:
                shift = _outward(stage, issue)
                if not shift:
                    break
                shifts.append(shift)
            trial, edits = _trial(args, stepped, row, turns, shifts, frames)
            if not edits:
                break
            alternate = solver.solve(trial, None, frames, {})
            if _outside(result, alternate, row):
                return skip("The adjustment would affect motion outside this crossing. Add poses around the opening.")
            if np.linalg.norm(alternate[1][:, [0, 2]]-result[1][:, [0, 2]], axis=1).max() > .045001:
                return skip("A larger hip shift is needed. Adjust the approach and the foot placements first.")
            stage = _stage(args, sk, alternate)
            issue = motion_passage.check(stage, row)
            if issue["passed"] is not True:
                continue
            after, new = motion_braced_steps._assess(args, trial, sk, alternate)
            if (after["task"]["checks"]["passages"][index]["passed"] is not True
                    or not _kept(before, old, after, new, stage.size)):
                return skip("The adjusted crossing would worsen another check. Review foot support, hand targets and obstacles.")
            report = dict(kept=True, why="The revised turn and clearance pass. See edits for adjusted step keys.", edits=edits)
            return dict(trial, passageFitReport=report), alternate
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return skip("Could not verify a revised crossing. Review approach, support and clearance around the door.")
    return skip("The turn or a small hip shift is insufficient. Add room at the closest frame and check the shoulders on both sides.")
