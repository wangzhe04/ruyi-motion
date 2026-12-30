"""Left and right change places: the one description of what that means, for a pose, for things and for a whole request. Standard library only.

x points to the left of somebody who faces +Z, so the mirror stands in the plane x = 0. A place [x, y, z] goes to [-x, y, z], what
turned or leaned to the left does so to the right, and every limb takes over from its twin. Angles that count outwards from the
own body (swivelDegrees), towards the thumb (wristSideDegrees) or up and down keep their sign.
"""
import copy

import motion_rules

SWAP = {"left": "right", "right": "left"}
LIMBS = dict(leftHand="rightHand", rightHand="leftHand", leftFoot="rightFoot", rightFoot="leftFoot")
TURNS = "yawDegrees", "rollDegrees", "sideDegrees", "twistDegrees"
VECTORS = "position", "by", "thumb", "palm", "lookAt"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def words(value):
    """Does this place name something of a kit?"""
    return isinstance(value, (list, tuple)) and any(isinstance(v, str) for v in value)


def flip(value, plane=0.):
    """A place or a direction. Words of a kit count in its own axes, which go away from the used side, so they stay."""
    return [plane-value[0]+0., *value[1:]] if isinstance(value, (list, tuple)) and not words(value) else value


def other(name):
    """left-hand for right-hand, and wheel-left for wheel-right. Names without a side stay."""
    parts = name.split("-")
    return "-".join(SWAP.get(part, part) for part in parts)


def twin(name):
    """The same limb or part on the other side: left-arm for right-arm. Only the side in front counts, the rest is a name."""
    head, dash, rest = name.partition("-")
    return SWAP[head]+dash+rest if head in SWAP else name


def pose(row, plane=0., kit=False):
    """A key pose of somebody who does the same with the other side. plane is twice the x of the mirror, for a body that has moved on.

    kit: the caller turns the kit round as well, so its names mean the other side by themselves. Without it a name has to have a
    left and a right one, as wheel-left has."""
    result = {}
    for key, value in row.items():
        if key in ("support", "contacts") and isinstance(value, list):
            value = [twin(text) if isinstance(text, str) else text for text in value]
        elif key == "shoulders":
            value = {SWAP.get(side, side): part for side, part in value.items()}
        elif key == "hit" and isinstance(value, dict) and "part" in value:
            value = dict(value, part=twin(value["part"]))
        elif key == "pose":
            _require("source" not in value, f"mirror: the pose takes its joints from {value.get('source')}, and those have no other side. Write this pose out, or stay on this side.")
            value = dict(value, **({"bodyPart": twin(value["bodyPart"])} if "bodyPart" in value else {}))
        elif isinstance(value, dict) and (key in LIMBS or key in ("pelvis", "spine", "head")):
            value = _part(key, value, plane, kit)
        result[LIMBS.get(key, key)] = value
    return result


def _part(key, row, plane, kit):
    row = dict(row)
    if not kit:
        for name in ("position", "lookAt"):
            _require(not words(row.get(name)), f"mirror: {key}.{name} names places of a kit, which has no other side. Write this pose out.")
        if "anchor" in row:
            _require(other(row["anchor"]) != row["anchor"], f"mirror: {key}.anchor {row['anchor']!r} is a place of a kit that has no other side. Write this pose out.")
            row.update(anchor=other(row["anchor"]), **({"offset": flip(row["offset"])} if "offset" in row else {}))
    for name in VECTORS:
        if name in row:
            # Beside a body or a thing the middle of that is the mirror. Only places of the world know the plane.
            world = name in ("position", "lookAt") and row.get("space", "world") in ("world", "scene")
            row[name] = flip(row[name], plane if world else 0.)
    for name in TURNS:
        if name in row and (key not in LIMBS or name == "yawDegrees"):
            row[name] = -row[name] or 0
    return row


def thing(row):
    """An object of a request: where it is, how it turns or slides, who holds it and how it flies."""
    row = copy.deepcopy(row)
    slides = (row.get("mechanism") or {}).get("kind") == "slider"
    for key in ("origin", "points"):
        if key in row:
            row[key] = flip(row[key])
    if "axis" in row or any("degrees" in key for key in row.get("keys", ())) or "drive" in row:
        from motion_drive import axis_of
        x, y, z = axis_of(row)
        # A turn the same number of degrees about this axis is the turn seen in the mirror.
        row["axis"] = [-x+0., y, z] if slides else [x, -y+0., -z+0.]
    for key in row.get("keys", ()):
        if "position" in key:
            key["position"] = flip(key["position"])
    for hold in row.get("held", ()):
        hold["joint"] = "+".join(".".join([*text.split(".")[:-1], twin(text.split(".")[-1])]) for text in hold["joint"].split("+"))
        if motion_rules.rule() >= 20 and "gripOffsetMetres" in hold:
            hold["gripOffsetMetres"] = flip(hold["gripOffsetMetres"])
    for flight in row.get("flights", ()):
        for key in ("to", "velocity"):
            if key in flight:
                flight[key] = flip(flight[key])
        if "spinDegreesPerSecond" in flight:
            x, y, z = flight.get("spinAxis", (1., 0., 0.))
            flight["spinAxis"] = [x, -y+0., -z+0.]
    if "path" in (row.get("mechanism") or {}):
        row["mechanism"]["path"] = [flip(point) for point in row["mechanism"]["path"]]
    return row


def solid(row):
    """A row of obstacles."""
    row = copy.deepcopy(row)
    for key in ("from", "to", "center", "axis"):
        if key in row:
            row[key] = flip(row[key])
    if "points" in row:
        row["points"] = [flip(point) for point in row["points"]]
    if "boxMin" in row:
        low, high = row["boxMin"], row["boxMax"]
        row["boxMin"], row["boxMax"] = [-high[0]+0., *low[1:]], [-low[0]+0., *high[1:]]
    if "turn" in row:
        row["turn"] = [row["turn"][0], -row["turn"][1]+0., -row["turn"][2]+0.]
    return row


def chain(row):
    """Hair, a bag strap, a rope: where it hangs and which way it points."""
    row = copy.deepcopy(row)
    for part in (row, row.get("end", {})):
        if "joint" in part:
            part["joint"] = twin(part["joint"])
        if "at" in part:
            part["at"] = flip(part["at"])
    for key in ("direction", "wind"):
        if key in row:
            row[key] = flip(row[key])
    return row


def kit(spec, vehicle):
    """A kit of the scene. Its own places and solids are written from the side that is used, so only that side changes."""
    row = dict(spec, side=SWAP[spec.get("side", "left")])
    if "position" in row:
        row["position"] = flip(row["position"])
    if "yawDegrees" in row:
        row["yawDegrees"] = -row["yawDegrees"]+0.
    if vehicle:
        row["steering"] = SWAP[spec.get("steering", "left")]
    return row


def request(args, own=(), kits=None):
    """A whole request of motion_keyframe seen in a mirror. own are the names of things that belong to a kit, which says itself where
    they are and how they open. kits are the ones of the result: the caller knows which of them stays and which one turns round."""
    result = dict(args, poses=[pose(row, kit=True) for row in args["poses"]])
    if motion_rules.rule() >= 54 and "lapFit" in args.get("layers", {}):
        side = args["layers"]["lapFit"]
        result["layers"] = dict(args["layers"], lapFit=SWAP.get(side, side))
    for key, name in (("contacts", "joint"), ("offsets", "part")):
        if key in args:
            result[key] = [dict(row, **{name: twin(row[name])}) for row in args[key]]
    if "objects" in args:
        result["objects"] = [copy.deepcopy(row) if row["name"] in own else thing(row) for row in args["objects"]]
    if "obstacles" in args:
        result["obstacles"] = [solid(row) for row in args["obstacles"]]
    if "chains" in args:
        result["chains"] = [chain(row) for row in args["chains"]]
    if motion_rules.rule() >= 20:
        # Names belong to the mirrored solids and props themselves, even if they contain "left" or "right".
        if "surfaceChecks" in args:
            result["surfaceChecks"] = [dict(row, part=twin(row["part"])) if "part" in row else dict(row)
                                       for row in args["surfaceChecks"]]
        if "taskChecks" in args:
            checks = result["taskChecks"] = copy.deepcopy(args["taskChecks"])
            for field in ("holds", "touches", "places", "relative"):
                for row in checks.get(field, ()):
                    if "joint" in row:
                        row["joint"] = twin(row["joint"])
            for row in checks.get("relative", ()):
                row["direction"] = twin(row["direction"])
            for row in checks.get("bodyTouches", ()):
                row["joint"], row["part"] = twin(row["joint"]), twin(row["part"])
            for row in checks.get("places", ()):
                row["position"] = flip(row["position"])
            for row in checks.get("facing", ()):
                row["yawDegrees"] = -row["yawDegrees"]+0.
    if kits is not None:
        result["kits"] = kits
    return result
