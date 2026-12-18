"""Footsteps between two key poses that say move=walk or move=turn. The caller plans the journey, not each foot."""
import math

STRIDE, SWIVEL, WIDTH = .6, 65., .095
SWING, DOUBLE, QUICKEST, HEEL = 18, 2, 7, 7
TOES, ROLL = .14, 50.
BOTH = ("left-foot@ground", "right-foot@ground")
SIDES = {"left": 1., "right": -1.}


def _spot(position, yaw, side, ground):
    """Where this foot stands under a pelvis."""
    a = math.radians(yaw)
    return [position[0]+SIDES[side]*WIDTH*math.cos(a), ground, position[2]-SIDES[side]*WIDTH*math.sin(a)]


def _rolled(foot, pitch):
    """Heel up with the toes left where they are, so the point under the ankle comes forward."""
    a, gone = math.radians(foot["yawDegrees"]), TOES*(1-math.cos(math.radians(pitch)))
    x, y, z = foot["position"]
    return dict(foot, position=[x+gone*math.sin(a), y, z+gone*math.cos(a)], pitchDegrees=pitch)


def _foot(pose, side):
    return pose.get(side+"Foot", {}).get("position") if pose.get(side+"Foot", {}).get("space", "world") == "world" else None


def _alone(pose):
    """The only foot that carries, if the pose names exactly one."""
    feet = [s.partition("@")[0][:-5] for s in pose.get("support", ()) if "-foot" in s]
    return feet[0] if len(feet) == 1 else None


def _groups(poses):
    """Stretches of one journey. A pose that places a foot itself ends one and starts the next."""
    start = None
    for i, pose in enumerate(poses):
        if start is not None:
            placed = "leftFoot" in pose or "rightFoot" in pose
            if placed or pose.get("move") != poses[start]["move"] or i == len(poses)-1:
                yield start, i
                start = None
        if start is None and pose.get("move") in ("walk", "turn") and i < len(poses)-1:
            start = i


def _path(rows):
    """Position, yaw and progress 0 to 1 per frame, at rest at both ends."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    frames = np.array([p["frame"] for p in rows], float)
    at = np.array([p["pelvis"]["position"] for p in rows], float)
    yaw = np.array([p["pelvis"].get("yawDegrees", 0.) for p in rows], float)
    # The short way round, as the solver turns.
    step = np.diff(yaw)
    step = np.where(np.abs(step) > 180, np.where(np.abs((step+180) % 360-180) < 1e-6, step, (step+180) % 360-180), step)
    yaw = yaw[0]+np.concatenate(([0.], np.cumsum(step)))
    far = np.hypot(np.diff(at[:, 0]), np.diff(at[:, 2]))
    effort = np.maximum(far/STRIDE, np.abs(np.diff(yaw))/SWIVEL)
    done = np.concatenate(([0.], np.cumsum(np.maximum(effort, 1e-6))))
    t = np.arange(frames[0], frames[-1]+1)
    if len(rows) == 2:
        x = (t-t[0])/(t[-1]-t[0])
        q = x*x*(3-2*x)
        track, heading = at[0]+q[:, None]*(at[1]-at[0]), yaw[0]+q*(yaw[1]-yaw[0])
    else:
        # The body rounds its corners, so the feet have to follow the curve and not the corner points.
        ends = np.concatenate(([frames[0]-1], frames, [frames[-1]+1]))
        smooth = lambda v: PchipInterpolator(ends, np.concatenate((v[:1], v, v[-1:])))(t)  # noqa: E731
        q, track, heading = smooth(done/done[-1]), smooth(at), smooth(yaw)
    here = lambda x: (np.array([np.interp(x, q, track[:, k]) for k in range(3)]), float(np.interp(x, q, heading)))  # noqa: E731
    return t, q, here, float(far.sum()), float(np.abs(step).sum()), float(effort.sum())


def landings(poses, asked):
    """Every placed footfall, with those that coincide with a pose of the caller."""
    import numpy as np
    written, rows, last = {p["frame"]: p for p in asked}, [], {}
    for pose in poses:
        for side in SIDES:
            foot = pose.get(side+"Foot", {}).get("position")
            if foot is None:
                continue
            moved = side in last and math.dist(np.array(foot)[[0, 2]], np.array(last[side])[[0, 2]]) > .06
            if moved and side+"Foot" not in written.get(pose["frame"], {}):
                rows.append((side, pose))
            last[side] = foot
    return rows


def expand(args):
    """Return the request with its footsteps written out, and notes on what could not be stepped."""
    import numpy as np
    if not any(p.get("move") in ("walk", "turn") for p in args["poses"]):
        return args, []
    poses, ground, notes = [dict(p) for p in args["poses"]], args.get("groundMetres", 0.), []
    extra, stand = {}, {}

    def put(frame, **fields):
        extra.setdefault(frame, {}).update(fields)

    held = [(c["joint"], c["startFrame"], c["endFrame"]) for c in args.get("contacts", ())]
    for start, end in _groups(poses):
        rows = poses[start:end+1]
        if any("position" not in p.get("pelvis", {}) for p in rows):
            notes.append(f"No steps between frames {rows[0]['frame']} and {rows[-1]['frame']}: every pose of a walk or "
                         "turn needs pelvis.position.")
            continue
        t, q, here, distance, turned, effort = _path(rows)
        feet = {}
        for side in SIDES:
            known = _foot(rows[0], side) or (stand.get(side) if start else None)
            feet[side] = known or _spot(rows[0]["pelvis"]["position"], rows[0]["pelvis"].get("yawDegrees", 0.), side, ground)
            if known is None or _foot(rows[0], side) is None:
                rows[0].setdefault(side+"Foot", dict(position=feet[side]))
        final, aim = {}, here(1.)
        for side in SIDES:
            final[side] = _foot(rows[-1], side) or _spot(aim[0], aim[1], side, ground)
        stand.update(final)
        if distance < .1 and turned < 20:
            continue
        n, last = max(1, math.ceil(effort-.15)), _alone(rows[-1])
        free = _alone(rows[0])
        way = aim[0]-here(0.)[0]
        if free:
            first = "right" if free == "left" else "left"
        elif distance >= .1:
            behind = {s: (np.array(feet[s])-here(0.)[0]) @ way for s in SIDES}
            first = min(SIDES, key=lambda s: (round(behind[s], 2), s == "left"))
        else:
            first = "left" if here(1.)[1] > here(0.)[1] else "right"
        order = [first if k % 2 == 0 else ("right" if first == "left" else "left") for k in range(n+3)]
        if last and order[n-1] != last:
            # Arrive on the foot that the next pose stands on.
            if free:
                n += 1
            else:
                order = order[1:]
        falls = n if last else n+1
        lands = [int(t[np.searchsorted(q, (k+.5)/n)]) if k < n else rows[-1]["frame"] for k in range(falls)]
        if last:
            lands[-1] = rows[-1]["frame"]
        gaps = np.diff([rows[0]["frame"]+2, *lands])
        if gaps.min() < QUICKEST:
            need = int(math.ceil((rows[-1]["frame"]-rows[0]["frame"])*QUICKEST*1.3/max(1, gaps.min())))
            notes.append(f"{falls} steps do not fit between frames {rows[0]['frame']} and {rows[-1]['frame']} "
                         f"({distance:.1f} m, {turned:.0f} degrees). Give it about {min(need, falls*16+8)} frames.")
        for row in rows[1:-1]:
            row.pop("support", None)
        free_hands = [s for s in SIDES if not any(s+"Hand" in p for p in poses[:end+1])
                      and not any(j == s+"-hand" and a <= rows[-1]["frame"] and rows[0]["frame"] < b for j, a, b in held)]
        swing_size = min(1., distance/n/.6)
        before = rows[0]["frame"]+2
        facing = {s: rows[0].get(s+"Foot", {}).get("yawDegrees", here(0.)[1]) for s in SIDES}
        since = dict.fromkeys(SIDES, rows[0]["frame"])
        merged_frames = {p["frame"] for p in poses}
        for k, land in enumerate(lands):
            side, other = order[k], "right" if order[k] == "left" else "left"
            # Both feet are down for about a tenth of a cycle, then the trailing foot has to go.
            lift = max(before+min(DOUBLE, (land-before)//4), land-SWING)
            target = final[side] if k >= n-1 else _spot(*here((k+1)/n), side, ground)
            heading = here(min(1., (k+1)/n))[1]
            if lift < land:
                planted = dict(position=feet[side], yawDegrees=facing[side])
                behind = math.dist(np.array(feet[side])[[0, 2]], here(float(np.interp(lift, t, q)))[0][[0, 2]])
                if behind > .25:
                    # The trailing foot rolls onto its toes before it leaves. Flat, the leg could not reach it.
                    flat = lift-HEEL
                    if flat > since[side]+1 and flat not in merged_frames:
                        put(flat, **{side+"Foot": planted})
                        extra[flat].setdefault("support", list(BOTH))
                        extra[flat].setdefault("name", f"auto: {side} heel rises")
                    planted = _rolled(planted, round(min(ROLL, 1.6*ROLL*behind), 1))
                put(lift, **{side+"Foot": planted}, support=[other+"-foot@ground"], name=f"auto: {side} foot lifts")
            put(land, **{side+"Foot": dict(position=target, yawDegrees=heading)},
                support=[side+"-foot@ground", other+"-foot@ground"], name=f"auto: {side} foot lands")
            feet[side], facing[side], since[side], before = target, heading, land, land
            if k < n and distance > .3:
                for hand in free_hands:
                    forward = .19 if hand != side else -.13
                    put(land, **{hand+"Hand": dict(position=[SIDES[hand]*.25, -.15, round(forward*swing_size, 3)], space="pelvis")})
        if distance > .3:
            for hand in free_hands:
                put(rows[-1]["frame"], **{hand+"Hand": dict(relax=True)})
        for side in SIDES:
            if side+"Foot" not in rows[-1] and not (last and side != last):
                rows[-1][side+"Foot"] = dict(position=final[side], yawDegrees=aim[1])
    merged = {p["frame"]: p for p in poses}
    for frame, fields in extra.items():
        if frame in merged:
            # What the caller wrote always wins.
            merged[frame].update({k: v for k, v in fields.items() if k not in merged[frame] and k not in ("name", "support")})
        else:
            merged[frame] = dict(fields, frame=frame, auto=True)
    return dict(args, poses=[{k: v for k, v in merged[f].items() if k != "move"} for f in sorted(merged)]), notes
