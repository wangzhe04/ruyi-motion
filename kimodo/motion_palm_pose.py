"""Optional terminal underhand carry. World-space palm targets, kinematic constraints only.

A rotating elbow plane leaves three independent wrist degrees for orientation.
The approach instead solves to the palm, prescribing the two wrist bends, forearm
roll and elbow direction about the shoulder-to-palm chord. Both descriptions
coincide at the first controlled pose. No bone translations or scene tracks change.
"""
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def validate(args, frames):
    holds = [h for obj in args.get("objects", ()) for h in obj.get("held", ())]
    guided = [h for h in holds if "palmPose" in h]
    if not guided:
        return
    if len(guided) != 1:
        raise ValueError("Use palmPose on one carried object.")
    hold = guided[0]
    joint = hold["joint"]
    if (joint not in ("left-hand", "right-hand") or hold["endFrame"] != frames
            or not hold.get("hangs") or not hold.get("level") or hold.get("snap")):
        raise ValueError("palmPose needs a hand, hangs and level on a hold through the final frame, without snap.")
    if any(sum(row.get("joint") == joint for row in rows) > maximum
           for rows, maximum in ((holds, 1), (args.get("contacts", ()), 0))):
        raise ValueError("palmPose needs one hold on its hand, without separate contacts on that hand.")
    if ("base" in args or args.get("draft") or any("gripOffsetMetres" in h for h in holds)
            or args.get("layers", {}).get("phrasing")):
        raise ValueError("Use palmPose on a full standalone action without gripOffsetMetres or phrasing. Remove draft.")
    setting = hold["palmPose"]
    if not isinstance(setting, dict) or not {"readyFrame", "heading"} <= setting.keys():
        raise ValueError("palmPose needs readyFrame and heading.")
    ready = setting["readyFrame"]
    if type(ready) is not int or not 2 <= ready <= min(hold["startFrame"], frames-2):
        raise ValueError("palmPose.readyFrame must leave two approach frames and come by the start of the hold.")
    keys = setting["heading"]
    if not isinstance(keys, list) or not keys or any(not isinstance(k, dict) or
            type(k.get("frame")) is not int or not 0 <= k["frame"] < frames or
            type(k.get("degrees")) not in (int, float) or not -720 <= k["degrees"] <= 720 for k in keys):
        raise ValueError("palmPose.heading needs frame and degrees for each direction.")
    if any(b["frame"] <= a["frame"] for a, b in zip(keys, keys[1:])):
        raise ValueError("Write palmPose.heading in strictly increasing frame order.")
    if any(type(setting.get(k, 0)) not in (int, float) or not -35 <= setting.get(k, 0) <= 35
           for k in ("pitchDegrees", "rollDegrees")):
        raise ValueError("Use a palmPose pitch and roll between -35 and 35 degrees.")
    key = joint[:-5]+"Hand"
    authored = [(p["frame"], p[key]) for p in args["poses"] if key in p]
    if not authored or authored[0][0] != 0 or not authored[0][1].get("relax"):
        raise ValueError(f"Start with {key}.relax at frame 0 to approach palmPose.")
    if (len(authored) < 2 or authored[1][0] > ready or
            any("position" not in h or h.get("space", "world") != "world" for _, h in authored[1:])):
        raise ValueError(f"palmPose needs {key}.position in world space by readyFrame and through the carry.")
    for f, h in authored:
        if ({"swivelDegrees", "wristDegrees", "wristSideDegrees", "thumb"} & h.keys()
                or h.get("palm", "up") != "up" or f < ready and "palm" in h):
            raise ValueError(f"palmPose steers {key}. Use position and fingers, optionally palm up from readyFrame.")


def _rot(axis, degrees):
    x = np.asarray(degrees, float)
    return Rotation.from_euler(axis, x.reshape(-1, 1), degrees=True).as_matrix().reshape(*x.shape, 3, 3)


def orientation(heading, pitch=0., roll=0.):
    """Canonical left hand. +X follows the long fingers, -Y the palm, +Z the thumb."""
    return _rot("y", -np.asarray(heading)) @ _rot("z", pitch) @ _rot("x", 180.+roll)


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _act(r, x):
    return np.einsum("...ij,...j->...i", r, x)


def _inv(r):
    return r.swapaxes(-1, -2)


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _unit(x):
    return x/np.maximum(1.e-12, _norm(x))[..., None]


def _frame(axis, pole):
    return np.stack([axis, pole, np.cross(axis, pole)], axis=-1)


def _project(x, axis):
    return x-axis*_dot(x, axis)[..., None]


def _twist(r):
    q = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat()
    x = 2.*np.degrees(np.arctan2(q[:, 0], q[:, 3]))
    return ((x+180.) % 360.-180.).reshape(r.shape[:-2])


def _pole(chest, axis, swivel):
    import motion_keys_solve as solve
    # Same minimum swing as the ordinary arm solver. The antipode needs a fallback.
    rest, bend = [_act(chest, q) for q in solve.ARM_BEND]
    c = np.cross(rest, axis)
    x = np.cross(c, bend)
    k = 1.+_dot(rest, axis)
    normal = bend+x+np.cross(c, x)/np.maximum(k[..., None], 1.e-10)
    normal = _unit(_project(np.where((k < 1.e-8)[..., None], bend, normal), axis))
    theta = np.radians(swivel)[..., None]
    return normal*np.cos(theta)+np.cross(axis, normal)*np.sin(theta)


def _pose(shoulder, chest, palm, turn, swivel, lengths, offset):
    a, b = lengths
    vec = palm-_act(turn, offset)-shoulder
    axis = _unit(vec)
    distance = _norm(vec)
    if (distance < 1.e-7).any():
        raise ValueError("The palmPose wrist target coincides with the shoulder.")
    pole = _pole(chest, axis, swivel)
    short = np.sqrt(a*a+b*b-2*a*b*np.cos(np.radians(28.)))
    d = np.clip(distance, short, (a+b)*.99999)
    along = (a*a-b*b+d*d)/(2*d)
    upper = axis*along[..., None]+pole*np.sqrt(np.maximum(0., a*a-along*along))[..., None]
    lower = axis*d[..., None]-upper
    hinge = _unit(-np.cross(upper, lower))
    top = _frame(upper/a, hinge)
    plain = _frame(lower/b, hinge)
    twist = _twist(_inv(plain) @ turn)
    mid = plain @ _rot("x", twist)
    fore = _act(_inv(turn), lower/b)
    flex = np.degrees(np.arctan2(fore[..., 1], fore[..., 0]))
    side = -np.degrees(np.arcsin(np.clip(fore[..., 2], -1., 1.)))
    up = _act(_inv(chest), upper/a)
    back = np.where(up[..., 1] < .5, np.degrees(np.arcsin(np.clip(-up[..., 2], 0., 1.))), 0.)
    across = np.where(up[..., 1] < .7, np.degrees(np.arcsin(np.clip(-up[..., 0], 0., 1.))), 0.)
    high = np.degrees(np.arccos(np.clip(-up[..., 1], -1., 1.)))
    bend = np.degrees(np.arccos(np.clip(_dot(upper/a, lower/b), -1., 1.)))
    return SimpleNamespace(top=top, mid=mid, hand=turn, wrist=shoulder+axis*d[..., None],
                           elbow=shoulder+upper, error=distance-d, twist=twist, flex=flex, side=side,
                           high=high, back=back, across=across, bend=bend, swivel=swivel)


def _cost(q, shoulder, chest, neck, head):
    # The accepted shape is still measured against the whole skin and original checks.
    measures = [q.flex, q.side, q.twist, q.high, q.back, q.across, q.bend]
    limits = [(-68, 75), (-40, 30), (-94, 94), (0, 170), (0, 55), (0, 53), (2, 149)]
    cost = ((q.flex/55.)**2+(q.side/27.)**2+(q.twist/80.)**2+((q.bend-83.)/100.)**2+
            (q.swivel/130.)**2+(q.error/.001)**2)
    for x, (lo, hi) in zip(measures, limits):
        cost += 2.*np.maximum(0., np.maximum(lo-x, x-hi))**2
    for a, b in ((shoulder, q.elbow), (q.elbow, q.wrist)):
        for centre, radius in ((head+[0., .067, .035], .17), (neck+[0., .05, .01], .122)):
            u = np.clip(_dot(centre-a, b-a)/_dot(b-a, b-a), 0., 1.)
            cost += (np.maximum(0., radius-_norm(a+(b-a)*u[..., None]-centre))/.004)**2
    for a, b in ((shoulder+.25*(q.elbow-shoulder), q.elbow), (q.elbow, q.wrist)):
        for y, radius in ((.097, .179), (0., .184), (-.098, .182)):
            centre = chest+[0., y, 0.]
            u = np.clip(_dot(centre-a, b-a)/_dot(b-a, b-a), 0., 1.)
            cost += (np.maximum(0., radius-_norm(a+(b-a)*u[..., None]-centre))/.005)**2
    cost += (np.maximum(0., .12-(q.elbow-chest)[..., 0])/.03)**2
    cost += (np.maximum(0., np.abs(q.twist)-83.)/11.)**2
    return cost


def _choose(cost, angles):
    speed = (angles[:, None]-angles[None, :])/4.
    penalty = 1.5*speed**2+.05*speed**4
    source = np.zeros_like(cost, dtype=np.int32)
    distance = cost[0]
    for i in range(1, len(cost)):
        path = penalty+distance[:, None]
        source[i] = path.argmin(0)
        distance = cost[i]+path.min(0)
    index = np.zeros(len(cost), int)
    index[-1] = distance.argmin()
    for i in range(len(cost)-1, 0, -1):
        index[i-1] = source[i, index[i]]
    return gaussian_filter1d(angles[index], 1.35)


def _approach(shoulder, chest, palm, ready, q, lengths, offset, start):
    """Solve the shoulder-to-palm chain while the wrist opens into the carry."""
    axis = _unit(palm-shoulder)
    normal = _pole(chest, axis, np.zeros(len(axis)))
    bent = _unit(_project(q.top[:, :, 0], axis))
    swivel = np.degrees(np.arctan2(_dot(axis, np.cross(normal, bent)), _dot(normal, bent)))
    wrist = Rotation.from_matrix(_inv(q.mid) @ q.hand).as_rotvec(degrees=True)
    desired = np.column_stack([swivel, q.twist, wrist])
    first = _unit(_project(start[0][:, 0], axis[0]))
    initial = np.r_[np.degrees(np.arctan2(axis[0] @ np.cross(normal[0], first), normal[0] @ first)),
                    _twist(start[1]), Rotation.from_matrix(start[2]).as_rotvec(degrees=True)]
    end = desired[ready].copy()
    end[:2] = initial[:2]+((end[:2]-initial[:2]+180.) % 360.-180.)
    velocity = .5*(desired[ready+1]-desired[ready-1])
    velocity[:2] = ((2*velocity[:2]+180.) % 360.-180.)*.5
    sweep = CubicHermiteSpline([0, ready], [initial, end], [np.zeros(5), velocity])(np.arange(ready))
    wrist = Rotation.from_rotvec(sweep[:, 2:], degrees=True).as_matrix()
    roll = _rot("x", sweep[:, 1])
    a, b = lengths
    # cos(k)*tip.x - sin(k)*tip.z = (reach^2-a^2-|tip|^2)/(2a).
    tip = _act(roll @ wrist, offset)+[b, 0., 0.]
    short = _norm(tip[:, [0, 2]])
    chord = palm[:ready]-shoulder[:ready]
    x = (_norm(chord)**2-a*a-_norm(tip)**2)/(2*a*short)
    bend = np.arccos(np.clip(x, -1., 1.))-np.arctan2(tip[:, 2], tip[:, 0])
    joint = _rot("y", -np.clip(np.degrees(bend), 0., 152.))
    dst = _act(joint, tip)+[a, 0., 0.]
    local = _unit(dst)
    base = _unit(_project(np.array([1., 0., 0.]), local))
    pole = _pole(chest[:ready], axis[:ready], sweep[:, 0])
    top = _frame(axis[:ready], pole) @ _inv(_frame(local, base))
    q.top[:ready] = top
    q.mid[:ready] = top @ joint @ roll
    q.hand[:ready] = q.mid[:ready] @ wrist


def _blocked(args, hold, local, root, sk, axes):
    """Locate genuine arm intrusions into solid parts of the load on the solved carry."""
    import motion_around
    import motion_skin
    owner = next(row["name"] for row in args["objects"] if any(h is hold for h in row.get("held", ())))
    if not any(s.get("object") == owner and "boxMin" in s and not s.get("ghost") for s in args.get("obstacles", ())):
        return []
    # motion_keys.fit already put object origins and tracks in skeleton metres.
    # Obstacle dimensions and home coordinates remained in scene metres.
    size = args.get("characterScale", 1.)
    stage = motion_around.of_request(dict(args, characterScale=1.), dict(local_rot_mats=local, root_positions=root), sk)
    arm = hold["joint"].replace("-hand", "-arm")
    first, end = hold["startFrame"], hold["endFrame"]
    boxes = []
    for s in stage.placed:
        if s.ghost or s.carrier != owner or s.shape != "box":
            continue
        spin, shift = stage.placed.way(s, stage.n)
        centres = (spin @ (s.middle/size)+shift-root[0]) @ axes.T
        boxes.append((centres, axes @ spin @ s.turned, s.half/size))
    for begin in range(first, end, 48):
        rows = slice(begin, min(begin+48, end))
        points = motion_skin.all_of(arm, stage.turned[rows], stage.xyz[rows], stage.size)
        canonical = (points-root[0]) @ axes.T
        for centres, turns, half in boxes:
            at = (canonical-centres[rows, None]) @ turns[rows]
            if np.any(np.all(np.abs(at) < half-1.e-5, axis=-1)):
                return boxes
    return []


def _arm_penalty(q, shoulder, boxes, rows):
    """Price arm segments against actual carried OBBs. Only an all-skin recheck can keep the retry."""
    risk = np.zeros_like(q.flex)
    for centres, turns, half in boxes:
        def local(point):
            return _act(_inv(turns[rows, None]), point-centres[rows, None])

        wrist, elbow, top = map(local, (q.wrist, q.elbow, shoulder))
        for a, b, r0, r1 in ((wrist, elbow, .032, .054), (elbow, top, .054, .061)):
            for u in np.linspace(0., 1., 9):
                d = np.abs(a+(b-a)*u)-half
                gap = _norm(np.maximum(d, 0.))+np.minimum(d.max(axis=-1), 0.)
                risk = np.maximum(risk, r0+(r1-r0)*u-gap)
    return (risk/.0025)**2


def adjust(args, base, frames, sourced, sk, result):
    """Apply to normal keyframe output. Keep the solver's exact hand path, fingers and shoulder."""
    import motion_keys_solve as solve
    hold = next(h for obj in args["objects"] for h in obj.get("held", ()) if "palmPose" in h)
    side, spec = hold["joint"][:-5], hold["palmPose"]
    bone = solve.SIDES[side]
    clavicle, arm, fore, hand = bone["arm"]
    local, root = result[:2]
    data = solve.replay(dict(local_rot_mats=local, root_positions=root), sk)
    trace = solve.trace(args, base, frames, sourced, data, result[3])
    if hold["joint"] not in trace["astray"]:
        raise ValueError("palmPose needs an explicit hand position.")
    target = solve.points(data, sk, hold["joint"])+trace["astray"][hold["joint"]]
    xyz, world = data["posed_joints"], data["global_rot_mats"]
    # Reflect right-handed input into canonical left-arm coordinates and follow the initial body heading.
    flip = np.diag([bone["sign"], 1., 1.])
    theta = np.arctan2(world[0, 0, 0, 2], world[0, 0, 2, 2])
    axes = flip @ _rot("y", -np.degrees(theta))
    positions = (xyz-root[0]) @ axes.T
    palm = (target-root[0]) @ axes.T
    joint = {name:i for i, name in enumerate(sk.bone_order_names)}
    chest, neck, head = (positions[:, joint[k]] for k in ("Chest", "Neck1", "Head"))
    shoulder = positions[:, arm]
    torso = axes @ world[:, joint["Chest"]] @ flip
    offset = flip @ bone["palm"]
    rest = sk.neutral_joints.numpy().astype(float)
    lengths = _norm(np.diff(rest[[arm, fore, hand]], axis=0))
    heading = np.array([[k["frame"], k["degrees"]] for k in spec["heading"]], float)
    times = np.clip(np.arange(frames), heading[0, 0], heading[-1, 0])
    angle = PchipInterpolator(*heading.T)(times) if len(heading) > 1 else np.full(frames, heading[0, 1])
    turn = orientation(angle, spec.get("pitchDegrees", 0.), spec.get("rollDegrees", 0.))
    candidates = np.arange(-174., 151., 2.)
    costs = np.empty((frames, len(candidates)))
    for start in range(0, frames, 48):
        rows = slice(start, start+48)
        q = _pose(shoulder[rows, None], torso[rows, None], palm[rows, None], turn[rows, None],
                  candidates[None, :], lengths, offset)
        costs[rows] = _cost(q, shoulder[rows, None], chest[rows, None], neck[rows, None], head[rows, None])
    initial = (axes @ world[0, arm] @ flip, flip @ local[0, fore] @ flip, flip @ local[0, hand] @ flip)

    def solve_arm():
        path = _choose(costs, candidates)
        pose = _pose(shoulder, torso, palm, turn, path, lengths, offset)
        _approach(shoulder, torso, palm, spec["readyFrame"], pose, lengths, offset, initial)
        top, mid, last = (axes.T @ x @ flip for x in (pose.top, pose.mid, pose.hand))
        if any(not np.isfinite(x).all() or np.min(np.linalg.det(x)) < .99999 for x in (top, mid, last)):
            raise ValueError("palmPose has a singular arm target. Move the hand away from the shoulder.")
        out = local.copy()
        out[:, arm] = _inv(world[:, clavicle]) @ top
        out[:, fore] = _inv(top) @ mid
        out[:, hand] = _inv(mid) @ last
        return out

    out = solve_arm()
    import motion_rules
    if motion_rules.rule() >= 47:
        boxes = _blocked(args, hold, out, root, sk, axes)
        if boxes:
            for start in range(hold["startFrame"], hold["endFrame"], 48):
                rows = slice(start, min(start+48, hold["endFrame"]))
                q = _pose(shoulder[rows, None], torso[rows, None], palm[rows, None], turn[rows, None],
                          candidates[None, :], lengths, offset)
                costs[rows] += _arm_penalty(q, shoulder[rows, None], boxes, rows)
            trial = solve_arm()
            if not _blocked(args, hold, trial, root, sk, axes):
                out = trial
    return (out, *result[1:])
