"""Editable ground-level sweeps. This builds public key poses only, without loading a solver or a clip."""
import math

import motion_fit
import motion_rules
from motion_timeline import MAX_FRAMES

DOWN = 84
UP = 90


def _pose(frame, root, pitch, spine, hand, other, *, heel=75, yaw=0., roll=-1., forward=20., raised=-8.):
    # Turn over the ball of the rear foot. Place it before lowering the knee.
    swivel = max(-1.15, min(1.15, -53.*(root[0]+.016)))
    return dict(frame=frame,
                pelvis=dict(position=list(root), pitchDegrees=pitch, yawDegrees=yaw, rollDegrees=roll),
                spine=dict(leanDegrees=spine[0], sideDegrees=spine[1], twistDegrees=spine[2]),
                shoulders=dict(right=dict(forwardDegrees=forward, raiseDegrees=raised), left=dict(forwardDegrees=3.)),
                leftFoot=dict(position=[.182, 0., .326], yawDegrees=14., pitchDegrees=.8),
                rightFoot=dict(position=[-.156, 0., -.497], yawDegrees=-45., pitchDegrees=heel, swivelDegrees=swivel),
                leftHand=other, rightHand=hand, support=["left-foot@ground", "right-foot@ground"])


def _palm():
    # A normal towards the thumb side puts the outer palm on the same plane as the ball of the thumb.
    # Bend each proximal joint by its own amount so the fingers also reach without digging in.
    return dict(shape="open", spread=.24, thumb=-.05, index=[.27, 0., 0.], middle=[.25, 0., 0.],
                ring=[.21, 0., 0.], pinky=[.08, 0., 0.])


def _sweep(t, period, amplitude, brace=False):
    # The hand draws two arcs. Load shifts lead the hand, and the torso turns with it.
    tide = math.tau*t/(8*period)  # a slower shift across several strokes
    phase = math.tau*t/period+.27*math.sin(2*tide)-.15*math.sin(3*tide)
    width = amplitude/.145
    reach = math.cos(phase)*width
    body = math.cos(phase+.49)*width
    push = math.sin(phase+.15)*width
    x = -.235+.145*reach*(1.+.05*math.sin(tide))-.008*math.sin(tide)
    z = .678+.036*reach+.012*math.sin(phase)*width+.014*math.sin(tide-.3)
    az = math.radians(15.-18.*reach+5.*push)
    hand = dict(position=[x, .016, z], palm=[.155*math.cos(az), -1., .155*math.sin(az)],
                swivelDegrees=-43.+4.*reach, fingers=_palm())
    other = dict(position=[.288-.006*body, .333-.009*body, .374+.016*body],
                 palm="inward", swivelDegrees=-9.-4.*body, wristDegrees=12., fingers="relaxed")
    root = (-.016+.017*body, .5435, .011*push+.015*body+.007*math.sin(tide+.2))
    spine = (59.5+.3*push-.6*body, -20.+7.*body, 35.+4.*body)
    row = _pose(DOWN+t, root, 34.+.3*push, spine, hand, other, yaw=1.-2.*body, roll=-.9-.5*body,
                forward=27.+push, raised=-9.-1.5*body)
    if brace:
        import motion_kneel_brace
        motion_kneel_brace.sweep(row, body, push)
    return row


def _approach(boundary, rising, brace=False):
    # Shift, release, step back, plant, descend, settle and reach. Lead the rise with the palm.
    edge = boundary["rightHand"]["position"]
    guide = (  # time, pelvis, pitch, heel, spine, reaching hand, balancing hand
        (0, (0., 1.003, .308), 0, 0, (1, 0, 0), (-.304, .795, .379), (.321, .814, .401)),
        (10, (.130, .987, .310), 6, 10, (5, 2, -2), (-.229, .794, .490), (.387, .800, .471)),
        (20, (.143, .922, .294), 11, 33, (8, 1, -6), (-.250, .749, .519), (.365, .711, .515)),
        (32, (.071, .763 if brace else .808, .163), 14, 54, (13, 0, -7), (-.330, .694, .434), (.337, .641, .455)),
        (46, (.022, .645, .079), 20, 69, (21, -2, -2), (-.368, .508, .382), (.289, .563, .408)),
        (59, (.001, .545, .028), 23, 75, (32, -4, 7), (-.294, .312, .521), (.282, .441, .39)),
        (71, (-.002, .544, .016), 29, 75, (48, -11, 26), (-.167, .136, .657), (.283, .349, .387)),
        (79, (-.004, .5435, .013), 33, 75, (57, -14, 36), (-.112, .041, .699), (.284, .327, .385)))
    rows = []
    for t, root, pitch, heel, spine, point, free in guide:
        u = t/DOWN
        mix = max(0., (t-59)/23.)
        x, y, z = point
        lift = math.sin(math.pi*u) if rising else 0.
        point = [x+mix*(edge[0]+.09)-.024*lift, y+.032*lift, z+mix*(edge[2]-.71)-.025*lift]
        hand = dict(position=point, palm="inward" if t < 46 else "down", swivelDegrees=4. if t < 46 else -14.*u,
                    wristDegrees=0. if t < 46 else -44.*u*u, fingers="relaxed" if t < 59 else _palm())
        other = dict(position=list(free), palm="inward", swivelDegrees=12. if t < 59 else -5.-8.*mix,
                     wristDegrees=0. if t < 59 else 3.+10.*mix, fingers="relaxed")
        frame = boundary["frame"]+round(UP*(1.-u)) if rising else t
        row = _pose(frame, root, pitch, spine, hand, other, heel=heel, yaw=-3.*math.sin(math.pi*u), roll=-u,
                    forward=4.+16.*u+6.*max(0., (t-46)/33.), raised=-u*3.-6.*max(0., (t-46)/33.))
        if t < 20:
            row["rightFoot"].update(position=[-.135, 0., .29], yawDegrees=-4., swivelDegrees=0.)
            row["head"] = dict(pitchDegrees=16.*t/10., yawDegrees=-7.*u)
        if t == 20:
            row["rightFoot"].update(position=[-.119, .102, -.028], yawDegrees=-22., swivelDegrees=0.)
            row["support"].pop()
        if 20 <= t <= 46:
            row["head"] = dict(lookAt=[-.19, 0., .76+(46-t)*.021])
        rows.append(row)
    return rows[::-1] if rising else rows


def kneel_slide(side="right", *, yaw=0., amplitude=None, period=30, frames=240, scale=1., origin=(0., 0., 0.),
                brace=False, tool=None):
    """An editable motion_keyframe request. The same side kneels and slides a hand on the ground.

    At 30 fps, frames is the time on the ground between the 84-frame lead and the 90-frame recovery.
    period is frames per round trip. amplitude is its nominal lateral half-width in scene metres, by default
    0.145 times characterScale. origin is the ground under the initial root. yaw is in degrees from +Z.
    brace rests the free hand against the planted knee. tool="pad" adds a rigid pad held level on the floor.
    Check the measured take after changing the path, proportions or timing.
    """
    if side not in ("left", "right"):
        raise ValueError("Choose left or right.")
    if type(brace) is not bool or tool not in (None, "pad"):
        raise ValueError("Use a boolean brace and the optional tool 'pad'.")
    if (brace or tool) and motion_rules.rule() < 23:
        raise ValueError("A knee brace or sliding pad needs rules 23 or later.")
    if type(frames) is not int or type(period) is not int or not 24 <= period <= 90 or not period <= frames <= 24*period:
        raise ValueError("Use a period of 24 to 90 frames and a span of 1 to 24 round trips.")
    if frames+DOWN+UP+1 > MAX_FRAMES:
        raise ValueError(f"Use at most {MAX_FRAMES-DOWN-UP-1} frames on the ground to leave time for the approach and rise.")
    if (not isinstance(origin, (list, tuple)) or len(origin) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in (*origin, yaw, scale)) or not .4 <= scale <= 2.5):
        raise ValueError("Use character scale 0.4 to 2.5, a finite yaw and a ground point [x,y,z].")
    if amplitude is not None and type(amplitude) not in (int, float):
        raise ValueError("Use a half-width in scene metres.")
    width = .145 if amplitude is None else amplitude/scale
    if not .065 <= width <= .17:
        raise ValueError("Choose a half-width of 0.065 to 0.17 times character scale in metres.")
    # Keep the between-key arcs close to the floor. The descent, recovery and first key use 17 of 160 poses.
    intervals = min(142 if tool else 143, math.ceil(8*frames/period))
    sweep = [_sweep(round(frames*i/intervals), period, width, brace) for i in range(intervals+1)]
    poses = _approach(sweep[0], False, brace)+sweep+_approach(sweep[-1], True, brace)
    for i, p in enumerate(poses):
        if "head" not in p:
            x, _, z = poses[i+1]["rightHand"]["position"]
            p["head"] = dict(lookAt=[-.225+.44*(x+.225), .02, .677+.48*(z-.677)])
    if brace:
        import motion_kneel_brace
        motion_kneel_brace.follow(poses, DOWN, DOWN+frames)
    for p in poses:
        for key in ("leftHand", "rightHand", "leftFoot", "rightFoot", "pelvis", "head"):
            part = p[key]
            name = "lookAt" if key == "head" else "position"
            if name in part:
                x, y, z = part[name]
                part[name] = [x*scale, y*scale, (z-.308)*scale]
    # Body follow-through and weight shifts are already keyed. Additional procedural sway can lift a planted knee.
    args = dict(poses=poses, frames=poses[-1]["frame"]+1, characterScale=scale, layers=dict(alive=0.), face=True)
    claim = dict(support=True) if motion_rules.rule() >= 20 else {}
    working = "right" if tool else side
    checks = [dict(part=working+"-"+limb, surface="ground", startFrame=DOWN, endFrame=DOWN+frames, **claim)
              for limb in ("hand", "knee")]
    if tool:
        import motion_kneel_brace
        args["surfaceChecks"] = checks
        motion_kneel_brace.pad(args, DOWN, DOWN+frames)
    if brace and motion_rules.rule() >= 24:
        # Measure the free palm independently of the floor checks, including when it changes sides.
        args.setdefault("taskChecks", {})["bodyTouches"] = [
            dict(joint="left-hand", part="left-knee", evidence="palm", startFrame=DOWN, endFrame=DOWN+frames)]
    if side == "left":
        args = motion_fit.mirror(args)
    args = motion_fit.moved(args, list(origin), yaw % 360.)
    args["groundMetres"] = round(origin[1], 6)  # The same scene precision as the moved feet, also under older rules.
    if not tool:
        args["surfaceChecks"] = checks
    return args
