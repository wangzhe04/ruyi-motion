"""Expand trusted, editable public examples before planning, admission and solving."""
import math

import motion_rules
from motion_timeline import MAX_FRAMES

_STRETCH_TRAVEL = 129                         # 62 frames to reach the ankle and 67 to lower it.
_STRETCHES = ("ankle-stretch", "ankle-wrap")

SCHEMA = dict(type="object", required=["example"], additionalProperties=False,
    description='motion_guide {"example":"list"}, then {"example":"<id>"}. '
                "Adapt its shortRequest or request for a keyframe example with explicit frame numbers, using a single pose with just frame 0 to keep it unchanged. "
                "Each supplied pose replaces whole named fields at an existing frame. "
                "Other top-level values replace complete fields. grip-lift, ground-slide, ankle-stretch and ankle-wrap can move, scale and change sides. "
                "Use stroke settings with ground-slide and holdFrames with either ankle grip.",
    properties=dict(
        example=dict(type="string", minLength=1, maxLength=80),
        side=dict(type="string", enum=["left", "right"], description="Working hand and the kneeling or lifted leg. Default left for ankle grips, right otherwise."),
        holdFrames=dict(type="integer", minimum=1, maximum=MAX_FRAMES-_STRETCH_TRAVEL,
                        description="Ankle hold from frame 62 at 30 fps. Default 90 frames (3 seconds). Total frames = holdFrames + 129."),
        strokeFrames=dict(type="integer", minimum=24, maximum=1325,
                          description="Time sliding at 30 fps. Default 72 or one period if longer. From 1 to 24 periods. Total frames = strokeFrames + 175."),
        period=dict(type="integer", minimum=24, maximum=90, description="Frames for one round trip. Default 36."),
        brace=dict(type="boolean", description="Rest the free palm on the planted knee during ground-slide."),
        tool=dict(type="string", enum=["pad"], description="Slide a rigid cleaning pad held level. Check hand and floor contact."),
        halfWidthMetres=dict(type="number", minimum=.026, maximum=.425,
                             description="Nominal half stroke in metres. 0.065 to 0.17 times characterScale. Default 0.145 times scale."),
        yawDegrees=dict(type="number", minimum=-720, maximum=720, description="Facing from +Z towards +X."),
        origin=dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-995, maximum=995),
                    description="Ground below the initial pelvis [x,y,z] in metres. Default [0,0,0].")))


def sweep(options, scale=1.):
    from motion_kneeling import kneel_slide, DOWN
    if "holdFrames" in options:
        raise ValueError("Use holdFrames only with ankle-stretch or ankle-wrap. For ground-slide use strokeFrames.")
    if ("brace" in options or "tool" in options) and motion_rules.rule() < 23:
        raise ValueError("ground-slide brace and tool options need rules 23 or later.")
    period = options.get("period", 36)
    span = options.get("strokeFrames", max(72, period))
    generated = kneel_slide(options.get("side", "right"), frames=span, period=period,
                            amplitude=options.get("halfWidthMetres"), yaw=options.get("yawDegrees", 0.),
                            scale=scale, origin=options.get("origin", (0., 0., 0.)),
                            brace=options.get("brace", False), tool=options.get("tool"))
    for row in generated["poses"]:
        t = row["frame"]
        name = ("Stand" if t == 0 else "Shift and kneel" if t < DOWN else
                "Sweep" if t <= DOWN+span else "Stand again" if t == generated["frames"]-1 else "Recover")
        row["name"] = f"{name} {t}"
    return generated


def _resize(base, scale):
    """Resize authored positions, including local offsets. Angles and world contact tolerances stay the same."""
    if type(scale) not in (int, float) or not .4 <= scale <= 2.5:
        raise ValueError("Use a characterScale between 0.4 and 2.5.")
    if scale != 1.:
        def resize(record, names):
            for key in names:
                if key in record:
                    record[key] = [scale*x for x in record[key]]
        for key in base["poses"]:
            for part in ("leftFoot", "rightFoot", "pelvis", "leftHand", "rightHand", "head"):
                if part in key:
                    resize(key[part], ("position", "lookAt"))
        for obj in base.get("objects", ()):
            resize(obj, ("origin",))
        for part in base.get("obstacles", ()):
            resize(part, ("from", "to"))
            part["radius"] *= scale
        base["characterScale"] = scale


def _place(base, options, scale, source):
    import motion_fit
    _resize(base, scale)
    if options.get("side", source) != source:
        base = motion_fit.mirror(base)
    if "origin" in options or "yawDegrees" in options:
        yaw = options.get("yawDegrees", 0.)
        # A scene heading of ±720° must still leave room for each foot to point outwards.
        if motion_rules.rule() >= 32 and abs(yaw) > 360.:
            yaw = math.fmod(yaw, 360.)
        base = motion_fit.moved(base, options.get("origin", [0., 0., 0.]), yaw)
    return base


def lift(base, options, scale):
    """The body and the cup share one scale. The contact band stays in world metres."""
    if set(options)-{"example", "side", "origin", "yawDegrees"}:
        raise ValueError("grip-lift takes side, origin and yawDegrees. Use stroke settings only with ground-slide.")
    return _place(base, options, scale, "right")


def stretch(base, options, scale):
    """Retain the approach and return. Only the held interval and its evidence windows change duration."""
    name = options.get("example", "ankle-stretch")
    if motion_rules.rule() < 32:
        raise ValueError(f"{name} needs rules 32 or later.")
    if set(options)-{"example", "side", "origin", "yawDegrees", "holdFrames"}:
        raise ValueError(f"{name} takes side, origin, yawDegrees and holdFrames.")
    origin, yaw = options.get("origin", (0., 0., 0.)), options.get("yawDegrees", 0.)
    if (options.get("side", "left") not in ("left", "right") or not isinstance(origin, (tuple, list)) or len(origin) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in (*origin, yaw))):
        raise ValueError("Choose left or right, a finite yawDegrees and a ground point [x,y,z].")
    rows = base["taskChecks"]["bodyTouches"]
    start, end = rows[0]["startFrame"], rows[0]["endFrame"]
    duration = options.get("holdFrames", end-start)
    if type(duration) is not int or not 1 <= duration <= MAX_FRAMES-_STRETCH_TRAVEL:
        raise ValueError(f"Use 1 to {MAX_FRAMES-_STRETCH_TRAVEL} holdFrames with {name}.")
    if duration != end-start:
        poses = {}
        for p in base["poses"]:
            f = p["frame"]
            if start <= f < end:
                f = start+round((f-start)*(duration-1)/(end-start-1))
                # Do not rush the balancing arm or the glance through a brief hold.
                if duration < 30 and f > start:
                    weight = (duration-1)/29.
                    for key, v in poses[start]["head"].items():
                        p["head"][key] = v+(p["head"][key]-v)*weight
                    p["rightHand"]["position"] = [x+(y-x)*weight for x, y in zip(poses[start]["rightHand"]["position"], p["rightHand"]["position"])]
            elif f >= end:
                f += duration-(end-start)
            p.update(frame=f, name=p["name"].rsplit(" ", 1)[0]+f" {f}")
            poses.setdefault(f, p)
        base["poses"] = list(poses.values())
        base["frames"] = duration+_STRETCH_TRAVEL
        for r in rows:
            r["endFrame"] = start+duration
        base["surfaceChecks"][0]["endFrame"] = base["frames"]
    return _place(base, options, scale, "left")


def expand(args):
    if "sequence" not in args:
        return args
    if motion_rules.rule() < 20:
        raise ValueError("sequence needs rules 20 or later.")
    from motion_recipes import example
    spec = args["sequence"]
    key = spec["example"]
    if "continues" in args or "base" in args:
        raise ValueError("Use sequence for a new take. Omit base and continues.")
    if key == "ground-slide":
        base = sweep(spec, args.get("characterScale", 1.))
        for name in ("frames", "groundMetres"):
            if name in args and args[name] != base[name]:
                field = "strokeFrames" if name == "frames" else "origin"
                raise ValueError(f"{name} conflicts with ground-slide. Omit it or change sequence.{field}.")
    else:
        if key not in ("grip-lift", *_STRETCHES) and set(spec) != {"example"}:
            raise ValueError("Only ground-slide, grip-lift, ankle-stretch and ankle-wrap take settings besides sequence.example.")
        entry = example(key)
        base = entry["request"]
        if (entry.get("tool", "motion_keyframe") != "motion_keyframe" or not base.get("poses")
                or any("frame" not in row for row in base["poses"])):
            raise ValueError(f"{key} is not a motion_keyframe example with explicit frames. Use its whole request.")
        if base.keys() & {"sequence", "base", "continues", "wait", "expectedSources", "priority", "idempotencyKey"}:
            raise ValueError(f"Use the whole request for {key}.")
        if key == "grip-lift":
            if motion_rules.rule() < 22:
                raise ValueError("grip-lift needs rules 22 or later.")
            base = lift(base, spec, args.get("characterScale", 1.))
            if "groundMetres" in args and args["groundMetres"] != base.get("groundMetres", 0.):
                raise ValueError("groundMetres conflicts with grip-lift. Change sequence.origin.")
        elif key in _STRETCHES:
            base = stretch(base, spec, args.get("characterScale", 1.))
            if "groundMetres" in args and args["groundMetres"] != base.get("groundMetres", 0.):
                raise ValueError(f"groundMetres conflicts with {key}. Change sequence.origin.")
            if "frames" in args and args["frames"] != base["frames"]:
                raise ValueError(f"frames conflicts with {key}. Change sequence.holdFrames.")
    lookup = {p["frame"]: p for p in base["poses"]}
    last = -1
    for i, override in enumerate(args["poses"]):
        t = override.get("frame")
        if t not in lookup or t <= last:
            frames = ", ".join(str(f) for f in lookup)
            raise ValueError(f"poses[{i}].frame must select an existing frame in ascending order, once. {key} has {frames}.")
        if override.keys() & {"like", "mirror", "beat", "word", "count", "holdFrames"}:
            raise ValueError(f"poses[{i}] must edit the existing key by frame. For timing or repeats use the whole request.")
        lookup[t].update(override)
        last = t
    return {**base, **{k: v for k, v in args.items() if k not in ("sequence", "poses")}}
