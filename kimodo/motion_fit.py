"""One performance on other things: the same poses for the next car, door or chair. Admission needs only the standard library.

What a pose says by name follows the new kit by itself. Raw numbers are taken along by what is near them, by the hands that hold
something and by the feet that stand. Then every take is solved, measured like any other and repaired in a few rounds: the body
dips, shifts, lifts a foot or turns an elbow by as little as it takes. What stays wrong is said, not hidden.
"""
import copy
import math

import motion_kit
import motion_kits
import motion_rules

LIMBS = {"leftHand": "left-hand", "rightHand": "right-hand", "leftFoot": "left-foot", "rightFoot": "right-foot"}
ROUNDS, TAKES = 10, 12
SCHEMA_ID = "ruyi.motion.fit.v1"
DESCRIPTION = ("Fit one key-pose performance to other cars, doors, chairs or any kit, on CPU. Give the source (motion.npz of a motion_keyframe job, a shipped example, or "
               "a request) and 1 to 12 kits. Contacts land on the new places, the way in between, the timing and the doors follow, then every take is solved, checked "
               "and repaired by itself: dip more, lift a foot, shift the stance. result.takes says for every kit passed, what was changed and by how much, or why it "
               "cannot work. passed covers reach, contacts and clearance only. How natural it looks is score (0 to 100), counts and worst in the same row: with a score below about 80 "
               "or an error in counts, change what worst names and fit again before you hand it over. The other side of a car mirrors the whole performance. Poll kimodo_status, then look at the takes with kimodo_review.")

READ = ("passed means that hands and feet reach their places and nothing runs into anything. It is no verdict on how the take looks: that is score, scoreV2, counts and worst "
        "of the same row. score compares with takes of older engines, scoreV2 also counts what newer checks find, such as hands that sink into a surface and feet that slide. Write what worst says into the request, "
        "fit again, and look at every take.")


def properties(file):
    # The whole form of a kit is written once, in motion_keyframe. Admission holds these to it.
    one = dict(type="object", required=["preset"], properties=dict(preset=motion_kit.KITS["items"]["properties"]["preset"]))
    kits = dict(type="array", minItems=1, maxItems=TAKES, items=one, description="The things to fit it to, one take each: [{\"preset\":\"suv\"}, {\"preset\":\"sports\",\"side\":\"right\"}, "
                "{\"preset\":\"sedan\",\"measures\":{\"sillHeight\":0.42}}]. Fields as kits of motion_keyframe.")
    return dict(
        source=dict(file, description="jobs/<id>/motion.npz of a motion_keyframe job. Its request is read, not only its pictures."),
        example=dict(type="string", minLength=1, maxLength=80, description="Instead of source: a shipped performance, for example enter-driver-seat-car, "
                     "exit-driver-seat-car or car-full-cycle. motion_guide {\"example\":\"list\"} names them."),
        request=dict(type="object", description="A motion_keyframe request without wait. If available, set wait on the outer motion_fit call."),
        **{"from": dict(one, description="The kit that the source was made on. Only needed when its request has raw numbers and no kits.")},
        kits=kits,
        rounds=dict(type="integer", minimum=0, maximum=16, description=f"Most rounds of repair per take. Default {ROUNDS}. 0 only fits and measures."),
        draft=dict(type="boolean", description="Default false. true moves the performance to every kit, gives it its time and solves it once: a look within seconds, with nothing repaired or "
                   "measured, and never passed. Send the same request without draft for the takes."),
        retime=dict(type="boolean", description="Default true: intervals get longer or shorter where the way does by more than a tenth."),
        variants=dict(type="boolean", description="Default true: if a shipped example cannot work on a kit, the variant that it names for this is tried."))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(args, schema, check):
    """schema is that of motion_keyframe, check validates one such request."""
    given = [key for key in ("source", "example", "request") if key in args]
    _require(len(given) == 1, f"Give exactly one of source, example and request, got {', '.join(given) or 'none'}.")
    _require("kits" in args, "kits is missing: the things to fit it to, for example [{\"preset\": \"suv\"}].")
    if "request" in args:
        from jsonschema import Draft202012Validator
        from motion_keys import explain
        _require("wait" not in args["request"], "request.wait is invalid. Move wait to the outer motion_fit call.")
        errors = list(Draft202012Validator(schema).iter_errors(args["request"]))
        if errors:
            raise ValueError("\n".join(dict.fromkeys("request."+explain(e) for e in errors))) from errors[0]
        check(args["request"])
    if "example" in args:
        from motion_recipes import example
        example(args["example"])
    for where, spec in [*((f"kits[{i}]", spec) for i, spec in enumerate(args["kits"])), *([("from", args["from"])] if "from" in args else [])]:
        _sound(where, spec)


def _sound(where, spec):
    """A kit as motion_keyframe takes it."""
    from jsonschema import ValidationError, validate as valid
    from motion_keys import explain
    try:
        valid(spec, motion_kit.KITS["items"])
        motion_kit.Kit(spec)
    except ValidationError as error:
        raise ValueError(f"{where}: {explain(error)}") from None
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None


def told(args, read, home):
    """Performances to choose from, as (name, request, sizes of a kit that it suits). The first one is what was asked for, the
    others are the variants that a shipped example names for kits on which it cannot work."""
    if "example" in args:
        from motion_recipes import example
        rows = [example(args["example"])]
        if args.get("variants", True):
            rows += [example(name) for name in rows[0].get("variants", ())]
        return [(row["id"], copy.deepcopy(row["request"]), row.get("suits", {})) for row in rows]
    if "request" in args:
        from motion_keys import meant, timed
        return [(None, _whole(meant(timed(copy.deepcopy(args["request"])))), {})]
    file = (home/args["source"]).parent/"request.json"
    _require(file.is_file(), f"{args['source']} does not come from motion_keyframe: there is no request beside it. Give request, or fit the job that it was composed from.")
    saved = read(file)
    _require(saved.get("name") == "motion_keyframe", f"{args['source']} comes from {saved.get('name')}. motion_fit reads the poses of a motion_keyframe job.")
    from motion_keys import meant
    return [(None, _whole(meant(copy.deepcopy(saved.get("authored") or saved["args"]), saved["args"])), {})]


def _whole(request):
    """Whether the takes are drafts is asked of motion_fit. A performance that was looked at as a draft is fitted like any other.
    What was drawn between the poses belongs to the old place. The fitted poses are solved without it, and their own request can ask for it again."""
    return {key: value for key, value in request.items() if key not in ("draft", "between")}


def by_size(choices, spec):
    """The performances in the order in which they suit this kit, the one that was asked for first if several do."""
    sizes = motion_kit.Kit(canonical(spec)).measures

    def off(suits):
        return sum(max(0., low-sizes[name], sizes[name]-high)/max(.05, abs(high-low)) for name, (low, high) in suits.items() if name in sizes)
    return sorted(choices, key=lambda row: off(row[2]))


# ---------------------------------------------------------------- the same place for every kit

def canonical(spec):
    """The kit as the performance knows it: used on its left side, at the origin. Which side the wheel is on is seen from there."""
    side = spec.get("side", "left")
    row = {k: v for k, v in spec.items() if k not in ("position", "yawDegrees", "side")}
    if side == "right":
        row["steering"] = {"left": "right", "right": "left"}[spec.get("steering", "left")]
    return row


def homeward(request, spec):
    """The whole scene as it is seen from its first kit: that one at the origin, facing +Z and used on its left side, everything else around it."""
    place, yaw = spec.get("position", (0., 0., 0.)), spec.get("yawDegrees", 0.)
    if any(place) or yaw:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        x, y, z = place
        request = moved(request, [-(c*x-s*z), -y, -(s*x+c*z)], -yaw)
    return mirror(request) if spec.get("side", "left") == "right" else request


def settled(spec, source):
    """The new kit where the old one stood, if it does not say where it stands itself."""
    if "position" in spec or "yawDegrees" in spec:
        return spec
    return {**spec, **{key: source[key] for key in ("position", "yawDegrees") if key in source}}


SWAP = {"left": "right", "right": "left"}
_MIRRORED = {"twistDegrees", "sideDegrees", "rollDegrees", "yawDegrees"}


def _flip(v):
    return [-v[0]+0., *v[1:]] if isinstance(v, (list, tuple)) and not any(isinstance(x, str) for x in v) else v


def _other(text):
    head = text.split("-")[0]
    return SWAP[head]+text[len(head):] if head in SWAP else text


def _parts(args):
    """Names of the things that belong to a kit, which says itself where they are."""
    return {kit.called(name) for kit in motion_kit.Scene(args).kits for name in kit.parts} if args.get("kits") else set()


def mirror(args):
    """The whole request seen in a mirror: left is right, and what turned to the left turns to the right. The first kit is left to the caller."""
    if motion_rules.rule() >= 20:
        import motion_mirror
        kits = args.get("kits", ())
        rest = [kits[0], *(_mirrored_kit(row) for row in kits[1:])] if len(kits) > 1 else None
        return motion_mirror.request(args, _parts(args) if "objects" in args else (), rest)
    result, poses = dict(args), []
    for pose in args["poses"]:
        row = {}
        for key, value in pose.items():
            if key in LIMBS:
                key = {"leftHand": "rightHand", "rightHand": "leftHand", "leftFoot": "rightFoot", "rightFoot": "leftFoot"}[key]
                value = {k: _flip(v) if k in ("position", "thumb") or k == "palm" and isinstance(v, list) else -v+0. if k == "yawDegrees" else v for k, v in value.items()}
            elif key in ("pelvis", "spine", "head"):
                value = {k: _flip(v) if k in ("position", "lookAt") else -v+0. if k in _MIRRORED else v for k, v in value.items()}
            elif key in ("support", "contacts"):
                value = [_other(text) for text in value]
            elif key == "shoulders":
                value = {_other(side): v for side, v in value.items()}
            elif key == "hit" and isinstance(value, dict) and "part" in value:
                value = dict(value, part=_other(value["part"]))
            elif key == "pose":
                _require("source" not in value, f"The pose at frame {pose['frame']} takes its joints from {value.get('source')}, and those have no other side. Write it out, or stay on this side.")
                value = dict(value, **({"bodyPart": _other(value["bodyPart"])} if "bodyPart" in value else {}))
            row[key] = value
        poses.append(row)
    result["poses"] = poses
    for key, part in (("contacts", "joint"), ("offsets", "part")):
        if key in args:
            result[key] = [dict(row, **{part: _other(row[part])}) for row in args[key]]
    if "objects" in args:
        own = _parts(args)
        result["objects"] = [_mirrored_thing(row, row["name"] in own) for row in args["objects"]]
    if "obstacles" in args:
        result["obstacles"] = [_mirrored_solid(row) for row in args["obstacles"]]
    if "chains" in args:
        result["chains"] = [_mirrored_chain(row) for row in args["chains"]]
    if len(args.get("kits", ())) > 1:
        result["kits"] = [args["kits"][0], *(_mirrored_kit(row) for row in args["kits"][1:])]
    return result


def _mirrored_kit(spec):
    """Another kit of the scene. Its own places and solids are written from the side that is used, so only that side changes."""
    row = dict(spec, side=SWAP[spec.get("side", "left")])
    if "position" in row:
        row["position"] = _flip(row["position"])
    if "yawDegrees" in row:
        row["yawDegrees"] = -row["yawDegrees"]+0.
    if motion_kits.PRESETS[spec["preset"]]["kind"] == "vehicle":
        row["steering"] = SWAP[spec.get("steering", "left")]
    return row


def _mirrored_thing(row, own):
    from motion_mirror import thing
    return copy.deepcopy(row) if own else thing(row)


def _mirrored_solid(row):
    row = copy.deepcopy(row)
    for key in ("from", "to", "center", "axis"):
        if key in row:
            row[key] = _flip(row[key])
    if "points" in row:
        row["points"] = [_flip(p) for p in row["points"]]
    if "boxMin" in row:
        low, high = row["boxMin"], row["boxMax"]
        row["boxMin"], row["boxMax"] = [-high[0]+0., *low[1:]], [-low[0]+0., *high[1:]]
    if "turn" in row:
        row["turn"] = [row["turn"][0], -row["turn"][1]+0., -row["turn"][2]+0.]
    return row


def _mirrored_chain(row):
    row = copy.deepcopy(row)
    for part in (row, row.get("end", {})):
        if "joint" in part:
            part["joint"] = _other(part["joint"])
        if "at" in part:
            part["at"] = _flip(part["at"])
    for key in ("direction", "wind"):
        if key in row:
            row[key] = _flip(row[key])
    return row


def moved(args, position, yaw):
    """The same scene somewhere else, facing another way: the person, loose things, solids and the kits after the first one, which is left to the caller."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    way = lambda v: v if any(isinstance(x, str) for x in v) else [round(c*v[0]+s*v[2], 6)+0., v[1], round(c*v[2]-s*v[0], 6)+0.]  # noqa: E731
    place = lambda v: v if any(isinstance(x, str) for x in v) else [round(a+b, 6)+0. for a, b in zip(position, way(v))]  # noqa: E731
    poses = []
    for i, pose in enumerate(args["poses"]):
        row = copy.deepcopy(pose)
        _require(not row.get("pose", {}).get("place"), f"The pose at frame {pose['frame']} stands where another take left the body. It cannot be taken to another place: fit that take first and go on from the new one.")
        if not i:
            # Who stands at the origin and looks ahead without a word has to be told now.
            body = row.setdefault("pelvis", {})
            if "anchor" not in body and not (motion_rules.rule() >= 20 and "by" in body):
                if "position" not in body:
                    from motion_keys_solve import initial_height
                    body["position"] = [0., initial_height(args, args.get("groundMetres", 0.)), 0.]
                body.setdefault("yawDegrees", 0.)
        for key in (*LIMBS, "pelvis"):
            part = row.get(key)
            if not part:
                continue
            space = part.get("space", "world")
            if "position" in part and space not in ("pelvis", "chest"):
                part["position"] = place(part["position"]) if space == "world" else way(part["position"])
            if motion_rules.rule() >= 20 and "by" in part:
                part["by"] = way(part["by"])
            for direction in ("thumb", "palm"):
                if isinstance(part.get(direction), list) and space not in ("pelvis", "chest"):
                    part[direction] = way(part[direction])
            if "yawDegrees" in part:
                part["yawDegrees"] += yaw
        if isinstance(row.get("head", {}).get("lookAt"), list):
            row["head"]["lookAt"] = place(row["head"]["lookAt"])
        poses.append(row)
    result = dict(args, poses=poses)
    if "objects" in args:
        own = _parts(args)
        result["objects"] = [row if row["name"] in own else _moved_thing(row, place, way) for row in args["objects"]]
        if motion_rules.rule() >= 20 and yaw:
            for row in result["objects"]:
                if row["name"] not in own:
                    for hold in row.get("held", ()):
                        if "gripOffsetMetres" in hold:
                            # Prop turns are relative to the initial coordinates, which rotate with the whole scene.
                            # Keep the full precision of a displacement right on the 2 cm limit.
                            x, y, z = hold["gripOffsetMetres"]
                            hold["gripOffsetMetres"] = [c*x+s*z, y, c*z-s*x]
    if motion_rules.rule() >= 20:
        if position[1]:
            result["groundMetres"] = round(args.get("groundMetres", 0.)+position[1], 6)+0.
        if "taskChecks" in args:
            # The task follows a rigid change of scene. Changing the dimensions of a kit alone leaves world goals fixed.
            checks = result["taskChecks"] = copy.deepcopy(args["taskChecks"])
            for row in checks.get("places", ()):
                row["position"] = place(row["position"])
            for row in checks.get("facing", ()):
                angle = row["yawDegrees"]+yaw
                row["yawDegrees"] = angle if abs(angle) <= 3600. else angle % 360.
    if "obstacles" in args:
        import motion_solids
        result["obstacles"] = [motion_solids.moved(row, position, yaw) for row in args["obstacles"]]
    if any("wind" in row for row in args.get("chains", ())):
        result["chains"] = [dict(row, wind=way(row["wind"])) if "wind" in row else row for row in args["chains"]]
    if len(args.get("kits", ())) > 1:
        result["kits"] = [args["kits"][0], *(dict(row, position=place(row.get("position", [0., 0., 0.])), yawDegrees=row.get("yawDegrees", 0.)+yaw) for row in args["kits"][1:])]
    return result


def _moved_thing(row, place, way):
    row = copy.deepcopy(row)
    if (row.get("mechanism") or {}).get("kind") == "slider" and "path" not in row["mechanism"] and "axis" not in row:
        from motion_drive import axis_of
        row["axis"] = axis_of(row)
    first = min((h["startFrame"] for h in row.get("held", ())), default=math.inf)
    if "origin" in row or not any("position" in k and k["frame"] <= first for k in row.get("keys", ())):
        row["origin"] = place(row.get("origin", [0., 0., 0.]))
    for key in ("axis", "points"):
        if key in row:
            row[key] = way(row[key])
    for key in row.get("keys", ()):
        if "position" in key:
            key["position"] = place(key["position"])
    for flight in row.get("flights", ()):
        for key, turn in (("to", place), ("velocity", way), ("spinAxis", way)):
            if key in flight:
                flight[key] = turn(flight[key])
    if "path" in (row.get("mechanism") or {}):
        row["mechanism"]["path"] = [way(p) for p in row["mechanism"]["path"]]
    return row


# ---------------------------------------------------------------- numbers instead of words, but handles keep their names

def numbered(request, scene):
    """Words in places become numbers of this scene. Gives the request and which numbers came from words."""
    request, named = copy.deepcopy(request), set()
    for i, pose in enumerate(request["poses"]):
        for key in ("pelvis", *LIMBS):
            part = pose.get(key)
            if not part or "position" not in part:
                continue
            for axis, value in enumerate(part["position"]):
                if isinstance(value, str):
                    named.add((i, key, axis))
            part["position"] = scene.point(part["position"], f"poses[{i}].{key}.position")
        look = pose.get("head", {}).get("lookAt")
        if isinstance(look, list) and any(isinstance(v, str) for v in look):
            pose["head"]["lookAt"] = scene.point(look, f"poses[{i}].head.lookAt")
            named.add((i, "head", 0))
    return request, named


def reachable(request, scene):
    """A door of this kit may open less far than the one that the numbers were written for."""
    parts = {kit.called(name): kit.parts[name].get("mechanism") or {} for kit in scene.kits for name in kit.parts}
    for row in request.get("objects", ()):
        most = parts.get(row["name"], {}).get("limit")
        for stroke in (row.get("drive") or {}).get("strokes", ()) if most is not None else ():
            if not isinstance(stroke["to"], str) and abs(stroke["to"]) > most:
                stroke["to"] = "open"
    return request


def without_missing(request, scene, notes):
    """A passenger seat has no steering wheel and no pedals. The kit says what the hands and feet do there instead."""
    from motion_kits import STAND_INS
    for pose in request["poses"]:
        for key in LIMBS:
            part = pose.get(key) or {}
            name = part.get("anchor")
            if name is None or name in scene.anchors:
                continue
            other = STAND_INS.get(name.split("-", 1)[1] if name not in STAND_INS and "-" in name else name)
            _require(other is not None, f"This kit has no place {name!r}, which the {LIMBS[key].replace('-', ' ')} needs in the pose at frame {pose['frame']}. {scene.hint(name)}")
            settled = any(text.startswith("pelvis@") for text in pose.get("support", ())) and pose.get("spine", {}).get("leanDegrees", 0.) < 28.
            # A hand lies on the lap once the legs are in. Until then the thighs still come up, and it holds on to what is ahead.
            settled = settled and sum("-foot@" in text for text in pose.get("support", ())) > 0 or pose is request["poses"][-1]
            other = other["any"] if not settled else other[key] if key in other else other.get("seated", other["any"])
            notes[f"{name} does not exist here"] = f"the {LIMBS[key].replace('-', ' ')} " + ("rests on the lap" if "space" in other else f"uses {other['anchor']}")
            keep = {k: v for k, v in part.items() if k in (() if "space" in other else ("hover",))}
            pose[key] = copy.deepcopy({**other, **keep})
        look = pose.get("head", {}).get("lookAt")
        if isinstance(look, str) and look not in scene.anchors:
            pose["head"]["lookAt"] = "dash" if "dash" in scene.anchors else next(iter(scene.anchors))
    return request


# ---------------------------------------------------------------- how far things moved from one kit to the other

class Field:
    """Where a point goes when the thing beside it changes its shape. Near a solid it keeps its place against its faces, on a moving
    part it goes with the part, and far from everything it stays."""

    def __init__(self, old, new, before, after, frames):
        import numpy as np
        from motion_keys_solve import home_of, object_tracks
        self.parts = {}
        for row, other in ((a, b) for a in before.get("objects", ()) for b in after.get("objects", ()) if a["name"] == b["name"]):
            one, two = (object_tracks([r], frames)[r["name"]] for r in (row, other))
            self.parts[row["name"]] = (*one, home_of(row), *two, home_of(other))
        self.boxes, self.spots = [], {}
        for kit, twin in zip(old.kits, new.kits):
            solids = {row["name"]: row for row in twin.solids}
            for row in kit.solids:
                if row["name"] in solids and not row.get("ghost"):
                    (low, high), (low2, high2) = _bounds(row), _bounds(solids[row["name"]])
                    self.boxes.append((np.array(low), np.array(high), np.array(low2), np.array(high2), row.get("object"), row.get("kind") in ("seat", "back")))
            for name, row in kit.anchors.items():
                if name in twin.anchors:
                    self.spots[kit.called(name)] = np.array(row["position"], float), np.array(twin.anchors[name]["position"], float), row.get("part")

    def carried(self, part, point, frame, shift):
        """The world shift of a point that keeps its place on a part, plus a shift in the axes of the closed part."""
        if part is None:
            return shift(point)
        turned, at, home, turned2, at2, home2 = self.parts[part]
        local = turned[frame].T @ (point-at[frame])+home
        return turned2[frame] @ (local+shift(local)-home2)+at2[frame]-point

    def near(self, point, frame, reach, seats=None):
        """The shift that solids around a point ask for, and how much they have to say, 0 to 1. seats asks only seats, or everything else."""
        import numpy as np
        total, weight = np.zeros(3), 0.
        for low, high, low2, high2, part, seat in self.boxes:
            if seats is not None and seats != seat:
                continue
            local = point if part is None else self.parts[part][0][frame].T @ (point-self.parts[part][1][frame])+self.parts[part][2]
            away = np.linalg.norm(np.maximum(np.maximum(low-local, local-high), 0.))
            share = math.exp(-(away/reach)**2)
            if share < .02:
                continue

            def shift(p, low=low, high=high, low2=low2, high2=high2):
                x = np.clip((p-low)/np.maximum(high-low, 1e-6), 0., 1.)
                return (low2-low)*(1.-x)+(high2-high)*x
            total += share*self.carried(part, point, frame, shift)
            weight += share
        return total/max(weight, 1e-9), min(1., weight)

    def spot(self, name, frame):
        """How far a named place has gone in the scene."""
        one, two, part = self.spots[name]
        if part is None:
            return two-one
        turned, at, home, turned2, at2, home2 = self.parts[part]
        return (turned2[frame] @ (two-home2)+at2[frame])-(turned[frame] @ (one-home)+at[frame])


def _bounds(row):
    if "boxMin" in row:
        return row["boxMin"], row["boxMax"]
    grow = row.get("radius", 0.) if "from" in row else row.get("radius", 0.)+row.get("thickness", 0.)/2 if "center" in row else 0.
    points = [row["from"], row["to"]] if "from" in row else [row["center"]] if "center" in row else row["points"]
    return [min(p[k] for p in points)-grow for k in range(3)], [max(p[k] for p in points)+grow for k in range(3)]


SEATED = ("pelvis",)


class Net:
    """Shifts of pelvis, feet and hands in all poses at once. What is known is fixed, the rest gives way as little as it can."""

    def __init__(self, request, wide):
        self.request, self.index, self.rows = request, {}, []
        self.wide = wide

    def var(self, i, key):
        return self.index.setdefault((i, key), len(self.index))

    def ask(self, terms, value, weight):
        """terms are (variable, factor). weight and value are per axis."""
        self.rows.append((terms, value, weight))

    def solve(self):
        import numpy as np
        n = len(self.index)
        result = np.zeros((n, 3))
        for axis in range(3):
            a, b = np.zeros((len(self.rows), n)), np.zeros(len(self.rows))
            for k, (terms, value, weight) in enumerate(self.rows):
                w = math.sqrt(weight[axis])
                for variable, factor in terms:
                    a[k, variable] += w*factor
                b[k] = w*value[axis]
            result[:, axis] = np.linalg.lstsq(a, b, rcond=None)[0]
        return result


def carry(request, named, old, new, before, after, frames, ground=0.):
    """The request of the old kit with its raw numbers moved to the new one."""
    import numpy as np
    field, poses = Field(old, new, before, after, frames), request["poses"]
    net, fresh = Net(request, None), copy.deepcopy(request)
    whole = np.ones(3)
    last = {}
    for i, pose in enumerate(poses):
        f, body = min(pose["frame"], frames-1), pose.get("pelvis", {})
        sits = [text.partition("@")[2] for text in pose.get("support", ()) if text.startswith("pelvis@")]
        keyed = "position" in body or "anchor" in body
        if keyed:
            p = net.var(i, "pelvis")
            net.ask([(p, 1.)], np.zeros(3), .02*whole)
            if "anchor" in body or all((i, "pelvis", axis) in named for axis in range(3)):
                net.ask([(p, 1.)], field.spot(body["anchor"], f) if "anchor" in body else np.zeros(3), 400.*whole)
            else:
                at = np.array(body["position"], float)
                shift, share = field.near(at-[0., .1, 0.], f, .22, True)
                if sits and (seat := next((name for name in field.spots if name.split("-")[-1] == "seat"), None)):
                    shift, share = field.spot(seat, f), 8.
                net.ask([(p, 1.)], shift, share*whole)
                # A door or a wall beside the hips says how far off they are, not how high.
                shift, share = field.near(at-[0., .1, 0.], f, .22, False)
                net.ask([(p, 1.)], shift, share*np.array([.6, 0., .6]))
                for axis in range(3):
                    if (i, "pelvis", axis) in named:
                        net.ask([(p, 1.)], np.zeros(3), 400.*np.eye(3)[axis])
            if not sits and "position" in body and body["position"][1]-ground > .94 and sum(text.endswith("-foot@ground") for text in pose.get("support", ())) == 2:
                # Who stands outside on both feet stands upright beside every car, however low its handle is. Reaching down is what the trunk is for.
                net.ask([(p, 1.)], np.zeros(3), 60.*np.eye(3)[1])
            if "pelvis" in last:
                j, g = last["pelvis"]
                net.ask([(p, 1.), (net.var(j, "pelvis"), -1.)], np.zeros(3), 5./max(4, f-g)*whole)
            last["pelvis"] = i, f
        for key in LIMBS:
            part = pose.get(key)
            if not part or not ({"position", "anchor"} & part.keys()) or part.get("space") in ("pelvis", "chest"):
                continue
            hand, v = key.endswith("Hand"), net.var(i, key)
            fixed = [axis for axis in range(3) if (i, key, axis) in named]
            if "anchor" in part:
                net.ask([(v, 1.)], field.spot(part["anchor"], f), 400.*whole)
            else:
                space = part.get("space", "world")
                at = np.array(part["position"], float)
                if space in field.parts:
                    turned, there, *_ = field.parts[space]
                    at = turned[f] @ at+there[f]
                shift, share = field.near(at, f, .16 if hand else .20)
                stands = not hand and space == "world" and at[1]-ground < .045
                net.ask([(v, 1.)], shift, share*np.array([1., 0. if stands else 2., 1.])*(6. if space in field.parts else 1.))
                net.ask([(v, 1.)], np.zeros(3), np.array([.01, 400. if stands else .05, .01]))
                for axis in fixed:
                    net.ask([(v, 1.)], np.zeros(3), 400.*np.eye(3)[axis])
                held = last.get(key)
                if held is not None:
                    j, g = held
                    same = "position" in poses[j][key] and np.linalg.norm(np.array(poses[j][key]["position"], float)-part["position"]) < .012 and not hand
                    net.ask([(v, 1.), (net.var(j, key), -1.)], np.zeros(3), (200. if same else 1.5/max(4, f-g))*whole)
            if keyed:
                # Who holds something keeps his distance to it, who stands keeps his feet below him.
                net.ask([(net.var(i, "pelvis"), 1.), (v, -1.)], np.zeros(3), np.array([.5, .06, .5]) if hand and part.get("hover") is None else np.array([.35, 0., .35]) if not hand else 0.*whole)
            last[key] = i, f
    shifts = net.solve() if net.index else np.zeros((0, 3))
    for _ in range(3):
        if not _nearer(net, shifts, poses, old, request.get("characterScale", 1.)):
            break
        shifts = net.solve()
    for (i, key), k in net.index.items():
        pose = fresh["poses"][i]
        if "anchor" in pose[key]:
            continue
        shift = shifts[k]
        if pose[key].get("space", "world") in field.parts:
            part = pose[key]["space"]
            shift = field.parts[part][3][min(pose["frame"], frames-1)].T @ _in_part(field, part, min(pose["frame"], frames-1), pose[key]["position"], shift)
        pose[key]["position"] = [round(float(v), 4) if (i, key, axis) in named else round(float(v+d), 4) for axis, (v, d) in enumerate(zip(pose[key]["position"], shift))]
    _within_reach(fresh, request, named, ground)
    _reclined(fresh, old, new)
    for i, pose in enumerate(fresh["poses"]):
        look = pose.get("head", {}).get("lookAt")
        if isinstance(look, list) and (i, "head", 0) not in named:
            shift, share = field.near(np.array(look, float), min(pose["frame"], frames-1), .3)
            pose["head"]["lookAt"] = [round(float(v+share*d), 4) for v, d in zip(look, shift)]
    return fresh


def _nearer(net, shifts, poses, old, size):
    """Who sits down on a higher seat stands closer to it, or the leg that carries him comes to its end. Asks for that and says if it did."""
    import numpy as np

    def place(i, key):
        part = poses[i][key]
        if "position" in part:
            return np.array(part["position"], float)
        return np.array(old.anchors[part["anchor"]][1]["position"], float)+part.get("offset", (0., 0., 0.))
    asked, stance = False, {}
    for i, pose in enumerate(poses):
        for key in ("leftFoot", "rightFoot"):
            part = pose.get(key, {})
            if "position" in part and part.get("space", "world") == "world":
                stance[key] = i
            if key not in stance or (i, "pelvis") not in net.index or not any(text.startswith(LIMBS[key]+"@ground") for text in pose.get("support", ())):
                continue
            j = stance[key]
            foot, body = place(j, key), place(i, "pelvis")
            foot2, body2 = foot+shifts[net.index[j, key]], body+shifts[net.index[i, "pelvis"]]
            drop = np.array([0., size*(HIP-ANKLE), 0.])
            was, now = np.linalg.norm(body-drop-foot), np.linalg.norm(body2-drop-foot2)
            most = max(was, size*.80)
            flat = (body2-foot2)*[1., 0., 1.]
            wide = np.linalg.norm(flat)
            if now < most+.012 or wide < .05:
                continue
            high = (body2-drop-foot2)[1]
            goal = math.sqrt(max(.01, most**2-high**2))
            net.ask([(net.index[j, key], 1.)], shifts[net.index[j, key]]+flat/wide*(wide-goal), np.array([60., 0., 60.]))
            asked = True
    return asked


def _reclined(fresh, old, new):
    """A back rest that leans farther takes the body along, as far as it already leans against it."""
    seats = [(old.anchors[name][1], new.anchors[name][1]) for name in old.anchors if name.split("-")[-1] == "seat" and name in new.anchors]
    if not seats or "pitchDegrees" not in seats[0][0]:
        return
    was, now = (row.get("pitchDegrees", 0.) for row in seats[0])
    for pose in fresh["poses"]:
        body = pose.get("pelvis", {})
        if was < -1. and body.get("pitchDegrees", 0.) < 0 and any(text.startswith("pelvis@") for text in pose.get("support", ())):
            body["pitchDegrees"] = round(body["pitchDegrees"]+(now-was)*min(1., body["pitchDegrees"]/was), 2)


HIP, LEG, ANKLE = .084, .84, .071              # metres: hip joints below the pelvis, a leg that is almost straight, the ankle above the sole


def _within_reach(fresh, request, named, ground):
    """Nobody stands higher than the legs are long. A pelvis that a high handle or seat has pulled up comes down again."""
    size, soles = request.get("characterScale", 1.), {}
    for i, (pose, before) in enumerate(zip(fresh["poses"], request["poses"])):
        carrying = {text.partition("@")[0] for text in pose.get("support", ())}
        for key in ("leftFoot", "rightFoot"):
            part = pose.get(key, {})
            if LIMBS[key] not in carrying or part.get("space", "world") != "world":
                soles.pop(key, None)
            elif "position" in part:
                soles[key] = part["position"]
        body = pose.get("pelvis", {})
        if "position" not in body or "pelvis" in carrying or (i, "pelvis", 1) in named:
            continue
        x, y, z = body["position"]
        tops = [sole[1]+size*(ANKLE+HIP+math.sqrt(max(.01, LEG**2-(math.hypot(x-sole[0], z-sole[2])/size)**2))) for sole in soles.values()]
        was = before["pelvis"]["position"][1] if "position" in before.get("pelvis", {}) else y
        if tops:
            body["position"][1] = round(min(y, max(min(tops), min(was, y))), 4) if y > was else y


def _in_part(field, part, frame, local, shift):
    """World shift of a point of a part that is left once the part itself has carried the point along."""
    import numpy as np
    turned, at, _, turned2, at2, _ = field.parts[part]
    local = np.array(local, float)
    return turned[frame] @ local+at[frame]+shift-(turned2[frame] @ local+at2[frame])
