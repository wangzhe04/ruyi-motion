"""Several performers in one scene: what a request may say, and refusals that say what to write instead. Standard library only.

Everybody is written with the poses of motion_keyframe. What is new is that a place may belong to somebody else: `b.right-hand`,
`b.head`, `b.left-shoulder`. Workers load motion_cast_solve for the rest.
"""
from copy import deepcopy
import math
import re

import motion_cast_kit
import motion_keys as keys
import motion_kit
from motion_library import npz
import motion_rules

SCHEMA_ID = "ruyi.motion.scene.v1"
MOST = 6                                       # performers
SIDED = ("hand", "wrist", "forearm", "elbow", "upper-arm", "shoulder", "chest", "ribs", "waist", "foot", "shin", "knee", "thigh", "cheek", "jaw")
PLACES = ("head", "forehead", "chin", "neck", "back-of-head", "chest", "breastbone", "upper-back", "belly", "lower-back", "pelvis",
          *(f"{side}-{part}" for part in SIDED for side in ("left", "right")))
KINDS = dict(shake="hands", clap="hands", hold="hands", clasp="hands", rest="body", grip="limb", strike="body", take="thing")
TIPS = "knuckles", "palm", "fingertips", "sole", "instep", "heel", "toes"
BLOWS = "hit", "push", "pull", "bump"
NAME = "^[a-z][a-z0-9_]{0,15}$"
_WHERE = re.compile(r"([a-z][a-z0-9_]{0,15})\.([a-z][a-z-]*)")
_XYZ, _FRAME, _number, _object, _list = keys.XYZ, keys.FRAME, keys._number, keys._object, keys._list
MAX_FRAMES = 1500                             # of a scene. One person alone can go on for longer
_PART = dict(type="string", maxLength=40)


def _pose():
    """A pose of motion_keyframe whose places may belong to a partner."""
    pose = deepcopy(keys.POSE)
    rows = pose["properties"]
    rows.pop("way")                                            # Who chooses for one body knows nothing of the other.
    for limb in (*keys.LIMBS, "pelvis"):
        rows[limb]["properties"].pop("by", None)
        rows[limb]["properties"]["space"] = dict(_PART)
    rows["head"]["properties"]["lookAt"] = dict(anyOf=[motion_kit.PLACE, dict(_PART)])
    rows["support"]["items"]["pattern"] = "^(left-foot|right-foot|left-hand|right-hand|pelvis)(@[^@]{1,40})?$"
    return pose


PLACE = _object(position=_XYZ, yawDegrees=_number(-720, 720), description="Where this performer's own origin stands in the scene and which way it faces. Then write "
                "each one as if alone at the origin, facing +Z: every place in the world in its poses, lookAt points and headings count from here. Things, "
                "obstacles, places on partners and space \"scene\" stay in the metres of the scene.")
_OWN = ("contacts", "ballistic", "offsets", "layers", "surface", "characterScale", "style", "tempo", "speech", "chains", "face")


def _own():
    rows = {name: deepcopy(keys.PROPERTIES[name]) for name in _OWN}
    rows["contacts"]["items"]["properties"]["object"] = dict(_PART)
    return rows


# What a tool list shows. The poses are written out once, in motion_keyframe. Requests are checked against FULL.
_POSES = dict(type="array", minItems=1, maxItems=keys.MAX_POSES, items=dict(type="object"), description="As in motion_keyframe except by and way. Give pelvis, spine and feet explicitly. "
              "Hand or foot space can be b.left-shoulder or scene. lookAt accepts b.head (between eyes) or cup. "
              "For a carry use pelvis space b.chest and foot space pelvis.")
_PERFORMER = dict(
    place=PLACE, poses=_POSES,
    kit=dict(type="string", pattern=motion_kit.NAME, description="Kit name instead of place. For a car with both sides use left or right. "
             "Write poses with the kit at the origin and unprefixed places. A source made there by motion_keyframe or motion_fit brings its door."),
    mirror=dict(type="boolean", description="With a kit on its right side: the poses are written for the left side, like those of the shipped car examples. Left and right change places."),
    source=dict(keys.SOURCE, description="A finished motion.npz instead of poses. It plays as it is, at `place`. With poses beside it these edit it, and touches bend only the arm that they name."),
    startFrame=dict(_FRAME, description="With source: the scene frame in which its first frame plays. Before it the first pose waits, after its end the last one stays."),
    degrees=dict(type="string", enum=list(keys.DEGREES), description="With source, angles work as in motion_keyframe base.degrees."),
    sourceStart=_number(0, 9599, "integer"), sourceEnd=_number(3, 9600, "integer"),
    contacts=dict(type="array", items=dict(type="object"), maxItems=24, description="As in motion_keyframe. object may be a place on a partner."),
    **{name: dict(type=["boolean", "object"] if name == "face" else keys.PROPERTIES[name]["type"],
                  description="As in motion_keyframe.") for name in _OWN if name != "contacts"})
STRENGTH = _number(.05, 1, description="0.2 is a nudge, 0.5 a solid hit, 1 throws the body off its feet's place.")
STEP = dict(anyOf=[dict(type="boolean"), _number(0, 1.5)], description="Balance step. Default true: from a strength of about 0.4 the feet catch the body. false keeps them "
            "planted. A number is how many metres the body is carried off.")
REACTION = _object(
    strength=STRENGTH, step=STEP,
    kind=dict(type="string", enum=list(BLOWS), description="hit (default) is short, the part that is hit goes first. push is longer and carries the whole body off. pull draws it towards the "
              "partner. bump turns it out of the way."),
    direction=dict(_XYZ, description="Way of the force in the scene. Left out, it is the way of the hand or foot that strikes."))
TOUCH = _object(
    ["who", "on", "startFrame", "endFrame"],
    who=dict(_PART, description="The hand or foot that goes there, e.g. a.right-hand."), on=dict(_PART, description="A place on another performer, e.g. b.left-shoulder, b.right-jaw, b.right-hand. "
             "Or a thing that a partner holds, e.g. cup: then the hand takes it from the free side."),
    startFrame=_FRAME, endFrame=_number(1, MAX_FRAMES, "integer"),
    **{"as": dict(type="string", enum=list(KINDS), description="shake: two right or two left hands clasp and pump. clap: high five. hold: hand in hand. clasp: each hand closes round the other's forearm, to pull somebody up. In these four both hands meet in the middle. "
                  "rest: palm on the skin. grip: the hand closes round an arm or a leg. strike: the fist arrives with full speed at startFrame. "
                  "take: a thing goes from hand to hand. The hand is on it from startFrame, its hold in objects begins a few frames later, and the hand of the giver stays on it until endFrame. "
                  "Default: shake for the same hand of both, hold for a left and a right one, grip on a limb, take for a thing, else rest.")},
    meetAt=dict(_XYZ, description="Scene metres where hands meet at startFrame. Left out, halfway between both, at the height that suits both. Hands that hold each other in finished takes meet halfway between where the takes have them, turned as there as far as palm on palm allows."),
    offset=dict(_XYZ, description="Metres to move the place along the partner's own left, up and forward. It stays on the skin."),
    pumps=_number(0, 6, "integer", description="Only shake: default 2."),
    swivelDegrees=_number(-120, 120, description="Turn the elbow or knee outwards (+) while it is there. A hook has about 60."),
    tip=dict(type="string", enum=list(TIPS), description="What of the hand or foot touches. strike: default knuckles, for a foot instep."),
    reaction=dict(anyOf=[STRENGTH, REACTION], description="How the body that is struck answers: a strength, or more. Its poses go on underneath and move along with the place it ends up in."),
    toleranceMetres=_number(.001, .1))
BLOW = _object(["performer", "frame", "part"], performer=dict(type="string", pattern=NAME), frame=_FRAME, part=dict(_PART, description="Where it hits, e.g. head, chest, belly, left-shoulder."),
               **REACTION["properties"], by=dict(_PART, description="Instead of direction: the way this hand or foot has, e.g. a.right-hand."))
_THINGS = deepcopy(keys.PROPERTIES["objects"])
_THINGS["items"]["properties"]["held"]["items"]["properties"]["joint"] = dict(
    _PART, description="Whose hand, chest or pelvis: a.right-hand. Two that carry it between them: \"a.shoulders+b.shoulders\", it then hangs between both like on straight arms, and the hands go on it with space.")
PROPERTIES = dict(
    performers=dict(type="object", minProperties=1, maxProperties=MOST, propertyNames=dict(pattern=NAME), additionalProperties=_object(**_PERFORMER),
                    description="A short name for each, e.g. a and b. Places on them: "+", ".join(p for p in PLACES if not p.startswith("right-"))+", and the same on the right. "
                    "hand is the middle of the palm, chest and pelvis are the joints, with axes left, up and forward of that body."),
    frames=dict(keys.PROPERTIES["frames"], maximum=MAX_FRAMES, description="Length at 30 fps for everybody. Default ends with the last pose."),
    tempo=dict(type="object", description="As in motion_keyframe, for everybody who has no tempo of its own. touches and objects count in frames."),
    objects=dict(type="array", minItems=1, maxItems=8, items=dict(type="object", required=["name"]), description="As in motion_keyframe, in the metres of the scene. held.joint says whose hand: "
                 "{joint: \"a.left-hand\", startFrame: 0, endFrame: 70}, {joint: \"b.left-hand\", startFrame: 70, endFrame: 160} passes a cup, with the touch {who: \"b.left-hand\", on: \"cup\", "
                 "startFrame: 62, endFrame: 77}. Two people carry a box with joint \"a.shoulders+b.shoulders\", and all four hands get space \"box\" and a contact on it."),
    obstacles=keys.PROPERTIES["obstacles"], kits=dict(type="array", minItems=1, maxItems=4, items=dict(type="object", required=["preset"]), description="As in motion_keyframe, for everybody: a car, a door, a bench by kind instead of by boxes. "
              "[{\"preset\": \"sedan\", \"sides\": \"both\"}] is one car for a driver and a passenger. Then every performer says with kit which one it uses, and the doors move with drive in objects "
              "(names left-door and right-door)."),
    touches=_list(TOUCH, 24, "Contacts between performers. The engine places the hand, palm and fingers in these frames, so poses need no position for that hand there "
                             "(fingers may stay). Each is measured on the skin."),
    reactions=_list(BLOW, 12, "Answers to a blow that no touch describes, for example a bullet or a car. Everything else is easier with touches[].reaction."),
    **{name: keys.PROPERTIES[name] for name in ("groundMetres", "unreal", "glb", "rootMotion") if name in keys.PROPERTIES},
    blender=dict(type="boolean", description="Default false. true adds scene.blend and scene.fbx with one armature per performer and the things, and full.blend and source.fbx for each performer alone."))
DESCRIPTION = ("Several people in one scene, solved together on CPU: handshake, passing a thing, a fight, helping someone up, carrying a box together. Each performer has key poses as in "
               "motion_keyframe, or a finished motion.npz with a place and a start frame. Hands meet exactly, looks follow the partner, a blow moves the one who is hit. "
               "Gives one motion.npz per performer with a common clock and origin, and scene.json, which kimodo_review, motion_compose and motion_loop take as a source for all "
               "of them together. Poll kimodo_status, read result.touches, result.between and the warnings, then look at kimodo_review. motion_guide topic multi has the craft and examples.")


def _full():
    """The whole contract. A chat model sees PROPERTIES, which leaves out what motion_keyframe lists already."""
    rows = dict(PROPERTIES)
    one = dict(_PERFORMER, poses=dict(_POSES, items=_pose()), **_own())
    rows["performers"] = dict(PROPERTIES["performers"], additionalProperties=_object(**one))
    rows["objects"], rows["tempo"], rows["kits"] = _THINGS, keys.PROPERTIES["tempo"], motion_cast_kit.schema()
    return dict(type="object", required=["performers"], additionalProperties=False, properties=rows)


FULL = _full()
_require = keys._require


def _own_path(text, name):
    """An error of one performer names it. The rest of the request is shared."""
    return f"performers.{name}.{text}" if text.startswith(("poses", "contacts", "ballistic", "offsets", "speech", "tempo", "chains")) else text


def busy(args, name):
    """When the hands of this performer are on a partner or a thing. Words do not pull them out of a handshake."""
    rows = [(part, row) for row in args.get("touches", ()) if isinstance(row, dict) for part in (row.get("who"), row.get("on"))]
    rows += [(part, hold) for thing in args.get("objects", ()) for hold in thing.get("held", ()) for part in str(hold.get("joint", "")).split("+")]
    return [dict(joint=part.partition(".")[2], startFrame=row.get("startFrame", 0), endFrame=row.get("endFrame", keys.motion_speech.FOREVER))
            for part, row in rows if isinstance(part, str) and part.partition(".")[0] == name and part.endswith("-hand")]


def prepared(args, notes=None):
    """Every performer with what motion_keyframe writes out for one: beats and words as frames, places of kits as numbers, gestures, and the life of a new clip."""
    pinned = args.get("expectedSources")

    def written(work, name, spec):
        nonlocal pinned
        if "poses" not in spec:
            if "source" in spec and spec.get("contacts") and "degrees" not in spec:
                return dict(spec, degrees="written")
            return spec
        # A finished take keeps the life that it has.
        asked = {k: args[k] for k in ("frames", "tempo") if k in args}
        if pinned is not None:
            asked["expectedSources"] = pinned
        asked.update({k: spec[k] for k in ("poses", *_OWN) if k in spec})
        if "source" in spec:
            asked["base"] = {k: spec[k] for k in ("source", "degrees") if k in spec}
        asked["busy"] = busy(args, name)
        try:
            asked = work(asked)
        except ValueError as exc:
            raise ValueError(_own_path(str(exc), name)) from None
        pinned = asked.get("expectedSources", pinned)
        result = dict(spec, **{k: asked[k] for k in ("poses", *_OWN) if k in asked})
        if "degrees" in asked.get("base", {}):
            result["degrees"] = asked["base"]["degrees"]
        return result
    people, faults = {}, []
    for name, spec in args["performers"].items():
        try:
            people[name] = written(keys.timed, name, spec)
        except ValueError as exc:
            faults.append(str(exc))
    if faults:
        raise ValueError("\n".join(faults))
    args = motion_cast_kit.expand(dict(args, performers=people))
    if notes is not None and args.get("touches"):
        args = deepcopy(args)
        _touches(args, args.get("frames"), [item["name"] for item in args.get("objects", ())],
                 lambda ok, message: None, notes)
    people = {name: written(keys.acted, name, spec) for name, spec in args["performers"].items()}
    return dict(args, performers=people, **({"expectedSources": pinned} if pinned is not None else {}))


def split(text, args, where, *, own=None):
    """(performer, place) of `b.right-hand`, or a refusal with what can be written."""
    found, people = _WHERE.fullmatch(text), ", ".join(args["performers"])
    _require(found, f"{where} is {text!r}. Write whose part it is, for example {next((n for n in args['performers'] if n != own), 'b')}.right-hand. Performers: {people}.")
    name, part = found.groups()
    _require(name in args["performers"], f"{where} is {text!r}, and there is no performer {name!r}. Performers: {people}.")
    if part not in PLACES:
        near = [place for place in PLACES if part.replace("-", "") in place.replace("-", "") or place.split("-")[-1] in part.split("-")]
        raise ValueError(f"{where} is {text!r}. A body has these places: {', '.join(near) or ', '.join(p for p in PLACES if not p.startswith('right-'))+'. The same with right-'}.")
    _require(name != own, f"{where} is {text!r}, which is this performer itself. Write {part!r} for the own chest or pelvis, or name the partner.")
    return name, part


def kind_of(touch):
    """What a touch is when the request does not say it."""
    who, on = touch["who"].partition(".")[2], touch["on"].partition(".")[2]
    if "as" in touch:
        return touch["as"]
    if "." not in touch["on"]:
        return "take"
    if who.endswith("hand") and on.endswith("hand"):
        return "shake" if who == on else "hold"
    limb = on.partition("-")[2]
    return "grip" if who.endswith("hand") and limb in ("wrist", "forearm", "elbow", "upper-arm", "shin") else "rest"


def giver(touch, args):
    """The hold that ends when the hand of this touch takes the thing over, and the hold that begins then, or None for what is not there."""
    held = next((row.get("held", ()) for row in args.get("objects", ()) if row["name"] == touch["on"]), ())
    new = next((hold for hold in held if hold["joint"] == touch["who"] and touch["startFrame"] < hold["startFrame"] <= touch["endFrame"]), None)
    old = next((hold for hold in held if hold["joint"] != touch["who"] and hold["startFrame"] <= touch["startFrame"] < hold["endFrame"]), None)
    return old, new


def reaction_of(touch):
    """The reaction of a touch written out, or None."""
    row = touch.get("reaction")
    if row is None:
        return None
    return dict(row) if isinstance(row, dict) else dict(strength=row)


def _places(args, name, spec):
    """Every place on a partner that this performer's request names, with where it stands in the request."""
    for i, pose in enumerate(spec.get("poses", ())):
        for limb in keys.LIMBS:
            if "space" in pose.get(limb, {}):
                yield pose[limb]["space"], f"performers.{name}.poses[{i}].{limb}.space"
        look = pose.get("head", {}).get("lookAt")
        if isinstance(look, str):
            yield look, f"performers.{name}.poses[{i}].head.lookAt"
        if "space" in pose.get("pelvis", {}):
            yield pose["pelvis"]["space"], f"performers.{name}.poses[{i}].pelvis.space"
        for text in pose.get("support", ()):
            if "." in text:
                yield text.partition("@")[2], f"performers.{name}.poses[{i}].support"
    for i, row in enumerate(spec.get("contacts", ())):
        if "object" in row:
            yield row["object"], f"performers.{name}.contacts[{i}].object"


def holders(joint):
    return joint.split("+")


def own_things(args, name):
    """The things of the scene as one performer has them: only its own holds, the rest moves by itself."""
    rows = []
    for row in args.get("objects", ()):
        held = row.get("held", [])
        mine = [dict(hold, joint=hold["joint"].partition(".")[2], **({"passed": True} if any(
            other["startFrame"] == hold["endFrame"] for other in held if other is not hold) else {}))
            for hold in held if hold["joint"].partition(".")[0] == name and "+" not in hold["joint"]]
        rows.append(dict({k: row[k] for k in ("name", "points", "axis") if k in row}, origin=[0., 0., 0.], **({"held": mine} if mine else {"keys": [dict(frame=0, position=[0., 0., 0.])]})))
    return rows


# Twelve frames in common and a blend as long: with one shared frame the joined scene loses frames and ends somewhere else.
# Every part begins and ends at rest, and a part without frames ends with its last pose: the joined scene is short then, and nobody says so but expectedFrames.
LONGER = ("For a longer scene, make parts that show its frames 0 to 1500, 1488 to 2988 and 2976 to the end. Each counts from its own frame 0, names its frames, and has the same names, places and "
          "objects. In the 12 frames that two parts share everybody stands calm, no touch begins or ends, and things are where they were. Join the parts with motion_compose, blendFrames 12 and "
          "expectedFrames, the length you planned, at most 3600.")


def longer(error):
    """What to add to a refusal by the contract: nothing, unless a frame lies beyond the end of the longest scene."""
    path = list(error.absolute_path)
    beyond = error.validator == "maximum" and error.validator_value in (MAX_FRAMES-1, MAX_FRAMES) and path and str(path[-1]).lower().endswith(("frame", "frames"))
    return f". {LONGER}" if beyond else ""


def other_faults(args, errors):
    """Check independent fields of a refused scene. Never submit this partial copy."""
    from jsonschema import Draft202012Validator
    from plugin import typed_arguments
    if not isinstance(args, dict) or not isinstance(args.get("performers"), dict):
        return []
    partial = deepcopy({k: v for k, v in args.items() if k in FULL["properties"]})
    for error in errors:
        path = list(error.absolute_path)
        owner = partial
        for key in path[:-1]:
            if isinstance(owner, dict):
                owner = owner.get(key)
            elif isinstance(owner, list) and isinstance(key, int):
                owner = owner[key]
            else:
                owner = None
        if error.validator == "additionalProperties":
            target = owner
            if path and isinstance(owner, dict):
                target = owner.get(path[-1])
            elif path and isinstance(owner, list):
                target = owner[path[-1]]
            if isinstance(target, dict):
                for key in target.keys()-error.schema.get("properties", {}).keys():
                    target.pop(key)
        elif path and isinstance(owner, dict):
            owner.pop(path[-1], None)
    if not Draft202012Validator(FULL).is_valid(partial):
        return []
    # What was taken out is missing now. A sentence about what leans on it would send the caller the wrong way.
    gone = []
    for error in errors:
        path = list(error.absolute_path)
        if error.validator == "additionalProperties" or not path:
            continue
        if len(path) < 3 and path[0] in ("performers", "objects"):
            return []
        gone += ["touches["] if path[0] == "objects" else ["begins in the same place"] if path[0] == "performers" else []
        if path[1:]:
            gone.append("".join(f"[{key}]" if isinstance(key, int) else "."*bool(i)+str(key) for i, key in enumerate(path[:-1])))
    try:
        validate(prepared(typed_arguments(partial, FULL), []))
    except ValueError as exc:
        return [line for line in str(exc).splitlines() if not any(place in line for place in gone)]
    return []


def validate(args):
    """Collect independent contradictions before a job exists."""
    faults = []

    def _require(ok, message):
        if not ok:
            faults.extend(message.splitlines())

    def check(function, *values, **options):
        try:
            function(*values, **options)
        except ValueError as exc:
            _require(False, str(exc))

    people = args["performers"]
    things = [row["name"] for row in args.get("objects", ())]
    ends = [pose["frame"]+1 for spec in people.values() for pose in spec.get("poses", ())]
    frames = args.get("frames") or (max(ends) if ends and not any("source" in spec for spec in people.values()) else None)
    _require(len(people) > 1 or args.get("reactions"), "One performer alone needs motion_keyframe. For a scene add a partner under performers with poses or source, or write reactions.")
    missing = set()
    for name, spec in people.items():
        where = f"performers.{name}"
        _require("poses" in spec or "source" in spec, f"{where} needs poses, or source with a finished motion.npz.")
        _require("source" in spec or not {"startFrame", "sourceStart", "sourceEnd", "degrees"} & spec.keys(), f"{where}.startFrame, sourceStart, sourceEnd and degrees belong to source.")
        _require("source" not in spec or npz(spec["source"]), f"{where}.source must be a motion.npz.")
        _require(spec.get("sourceStart", 0) < spec.get("sourceEnd", 9600), f"{where}.sourceEnd must be after sourceStart.")
        _require("source" not in spec or "ballistic" not in spec, f"{where}.ballistic needs new poses. Remove source to make the jump or remove ballistic to keep the recorded path.")
        unresolved = False
        for i, pose in enumerate(spec.get("poses", ())):
            named = [key for key in (*keys.LIMBS, "pelvis") if {"anchor", "offset", "hover"} & pose.get(key, {}).keys() or any(isinstance(v, str) for v in pose.get(key, {}).get("position", ()))]
            unresolved |= bool(named)
            _require(not named, f"{where}.poses[{i}].{', '.join(named)} names a place of a kit. Add kits to the scene, for example [{{\"preset\": \"sedan\", \"sides\": \"both\"}}], and write kit for this performer.")
        for text, place in _places(args, name, spec):
            if "." in text:
                partner = text.partition(".")[0]
                if place.endswith(".lookAt") and partner not in people:
                    if partner not in missing:
                        faults.append(f"{place} names {text!r}. Add performers.{partner} or use an existing performer ({', '.join(people)}) or [x,y,z].")
                        missing.add(partner)
                    continue
                check(split, text, args, place, own=name)
            elif place.endswith((".lookAt", ".pelvis.space")):
                known = [*things, *(() if place.endswith("space") else ())]
                _require(text in known, f"{place} is {text!r}. Name a place on a partner (b.head) or a thing ({', '.join(things) or 'none'}).")
        if not unresolved:
            check(_alone, args, name, spec, frames, _require)
    _require(max(ends, default=0) <= MAX_FRAMES, f"A scene has at most {MAX_FRAMES} frames, the last pose is at {max(ends, default=0)-1}. {LONGER}")
    _starts({name: spec for name, spec in people.items() if "source" in spec or spec.get("poses")
             and not any(isinstance(x, str) for x in spec["poses"][0].get("pelvis", {}).get("position", ()))}, _require)
    _things(args, frames, _require)
    _touches(args, frames, things, _require)
    for i, row in enumerate(args.get("reactions", ())):
        where = f"reactions[{i}]"
        _require(row["performer"] in people, f"{where}.performer is {row['performer']!r}. Performers: {', '.join(people)}.")
        _require(row["part"] in PLACES, f"{where}.part is {row['part']!r}. Places: {', '.join(p for p in PLACES if not p.startswith('right-'))}.")
        _require(("by" in row) != ("direction" in row), f"{where} needs either direction, the way of the force in the scene, or by, the hand or foot of a partner.")
        _require("direction" not in row or math.hypot(*row["direction"]) > 1e-6, f"{where}.direction must not be zero.")
        _require(frames is None or row["frame"] < frames, f"{where}.frame is {row['frame']}, but the scene has {frames} frames.")
        if "by" in row:
            check(split, row["by"], args, where+".by", own=row["performer"])
    if faults:
        raise ValueError("\n".join(dict.fromkeys(faults)))


def _starts(people, _require):
    """Two bodies cannot begin in one place, which is what happens when nobody writes where they stand."""
    known = {}
    for name, spec in people.items():
        if "source" in spec:
            here = (spec["source"], spec.get("sourceStart", 0), spec.get("startFrame", 0), str(spec.get("place", {})))
        else:
            first = {k: spec["poses"][0][k] for k in ("frame", "pelvis") if k in spec["poses"][0]}
            first = placed(dict({k: spec[k] for k in ("place",) if k in spec}, poses=[first]))["poses"][0].get("pelvis", {})
            if "space" in first:
                continue
            here = first.get("position", [0., 1., 0.])
        for other, there in known.items():
            same = here == there if isinstance(here, tuple) or isinstance(there, tuple) else math.hypot(here[0]-there[0], here[2]-there[2]) < .1 and abs(here[1]-there[1]) < .4
            _require(not same, f"{name} begins in the same place as {other}. Give one of them a place, for example performers.{name}.place {{position: [0, 0, 0.9], yawDegrees: 180}} to stand face to face.")
        known[name] = here


def _alone(args, name, spec, frames, _require):
    """Everything that motion_keyframe checks, with stand-ins for what belongs to others."""
    if "poses" not in spec:
        return
    poses, names = deepcopy(spec["poses"]), {text for text, _ in _places(args, name, spec) if "." in text}
    for i, pose in enumerate(poses):
        look, body = pose.get("head", {}).get("lookAt"), pose.get("pelvis", {})
        if isinstance(look, str):
            pose["head"]["lookAt"] = [0., 1., 1.]
        if "space" in body:
            _require("position" in body, f"performers.{name}.poses[{i}].pelvis.space needs position, the place of the pelvis joint seen from there.")
            body.pop("space")
            body["position"] = [0., 1.+args.get("groundMetres", 0.), 0.]
        for limb in keys.LIMBS:
            if pose.get(limb, {}).get("space") == "scene":
                pose[limb].pop("space")
    request = dict({k: spec[k] for k in _OWN if k in spec}, poses=poses, objects=[*own_things(args, name), *(
        dict(name=text, keys=[dict(frame=0, position=[0., 0., 0.])]) for text in sorted(names))])
    if "groundMetres" in args:
        request["groundMetres"] = args["groundMetres"]
    if "source" in spec:
        request["base"] = dict(source=spec["source"])
    if not request["objects"]:
        request.pop("objects")
    try:
        # A finished take decides how long the scene is, and only the worker reads it.
        keys.validate(request, frames if frames or "source" in spec else 9600)
    except ValueError as exc:
        for line in str(exc).splitlines():
            _require(False, _own_path(line, name))


def _things(args, frames, _require):
    """The rows of the scene itself: whose hands hold what, and when."""
    names = [row["name"] for row in args.get("objects", ())]
    for i, row in enumerate(args.get("objects", ())):
        where = f"objects[{i}]"
        _require(row["name"] not in (*keys.SPACES, "scene") and names.count(row["name"]) == 1, f"{where}.name {row['name']!r} is reserved or used twice.")
        _require(math.hypot(*row.get("axis", (0, 1, 0))) > 1e-6, f"{where}.axis must not be zero.")
        keys._ordered(row.get("keys", ()), f"{where}.keys", frames, _require=_require)
        for j, key in enumerate(row.get("keys", ())):
            _require("degrees" in key or "position" in key, f"{where}.keys[{j}] needs degrees or position.")
        for j, hold in enumerate(row.get("held", ())):
            parts = holders(hold["joint"])
            for part in parts:
                if len(parts) == 2 and part.endswith(".shoulders") and part[:-10] in args["performers"]:
                    continue
                try:
                    _, place = split(part, args, f"{where}.held[{j}].joint")
                except ValueError as exc:
                    _require(False, str(exc))
                    continue
                _require(place in keys.HOLDERS, f"{where}.held[{j}].joint is {hold['joint']!r}. A thing is held by left-hand, right-hand, chest or pelvis, or by two people with a.shoulders+b.shoulders.")
            _require(len(parts) == 1 or len(parts) == 2 and parts[0].partition(".")[0] != parts[1].partition(".")[0] and not {"snap", "hangs", "leanDegrees"} & hold.keys(),
                     f"{where}.held[{j}].joint {hold['joint']!r}: a thing between two performers names one part of each, a.shoulders+b.shoulders, without snap, hangs or leanDegrees.")
        keys._grip(dict(poses=[]), i, row, frames, _require=_require)
    import motion_readback
    try:
        motion_readback.validate(args.get("obstacles", ()), names)
    except ValueError as exc:
        _require(False, str(exc))


def _touches(args, frames, things, _require, notes=None):
    busy = {}
    for i, row in enumerate(args.get("touches", ())):
        where, kind = f"touches[{i}]", kind_of(row)
        def read_part(key, own=None):
            try:
                return split(row[key], args, where+"."+key, own=own)
            except ValueError as exc:
                _require(False, str(exc))
                return None, ""

        who, hand = read_part("who")
        unknown = who is None
        if kind == "take":
            _take(row, args, where, things, frames, _require, notes)
            if who is not None:
                busy.setdefault((who, hand), []).append((row["startFrame"], row["endFrame"], i))
            continue
        _require("." in row["on"] or row["on"] not in things, f"{where} is on {row['on']!r}, a thing. A hand takes it from a partner with as: take. To lay a hand on it write space {row['on']!r} in a pose.")
        on, place = read_part("on", who)
        unknown = unknown or on is None
        a, b = row["startFrame"], row["endFrame"]
        _require(unknown or hand.endswith(("-hand", "-foot")), f"{where}.who is {row['who']!r}. A hand or a foot goes to the partner, e.g. {who}.right-hand.")
        _require(b >= a+2, f"{where} needs endFrame at least 2 after startFrame, got {a} to {b}." + (" A blow stays on for about 3 frames." if kind == "strike" else ""))
        _require(frames is None or b <= frames, f"{where}.endFrame is {b}, the largest allowed value is {frames}.")
        if unknown:
            continue                                            # The rest depends on who touches what.
        if KINDS[kind] == "hands":
            _require(place.endswith("hand") and hand.endswith("hand"), f"{where} is a {kind}, which two hands do. on is {row['on']!r}.")
            _require(kind != "shake" or hand == place, f"{where} is a shake between a {hand} and a {place}. People shake the same hand. For hand in hand write as: hold.")
        elif KINDS[kind] == "limb":
            _require(place.partition("-")[2] in ("wrist", "forearm", "elbow", "upper-arm", "shin", "thigh", "knee"), f"{where} grips {row['on']!r}. A hand closes round a wrist, forearm, elbow, "
                     "upper-arm, knee, shin or thigh. For the rest of the body write as: rest.")
        if kind == "grip":
            for j, other in enumerate(args["touches"][:i]):
                _require(kind_of(other) != "grip" or other["who"].partition(".")[0] != on or other["on"].partition(".")[0] != who or other["who"].split("-")[0] != row["on"].split("-")[0]
                         or row["who"].split("-")[0] != other["on"].split("-")[0] or b <= other["startFrame"] or other["endFrame"] <= a,
                         f"touches[{j}] and {where} put two hands on each other's arm, so neither of them can lead. Write one touch instead: {{who: {other['who']}, on: {row['who']}, as: clasp}}.")
        _require("meetAt" not in row or KINDS[kind] == "hands", f"{where}.meetAt is for hands that meet. A {kind} goes to where {row['on']} is.")
        _require("pumps" not in row or kind == "shake", f"{where}.pumps belongs to as: shake.")
        _require("tip" not in row or hand.endswith("hand") == (row["tip"] in ("knuckles", "palm", "fingertips")), f"{where}.tip {row.get('tip')!r} is not part of a {hand[-4:]}.")
        reaction = reaction_of(row)
        _require(reaction is None or "direction" not in reaction or math.hypot(*reaction["direction"]) > 1e-6, f"{where}.reaction.direction must not be zero.")
        for side in ((who, hand), (on, place)) if KINDS[kind] == "hands" else ((who, hand),):
            for c, d, other in busy.get(side, ()):
                _require(a >= d or c >= b, f"{where} and touches[{other}] both place {'.'.join(side)} between frames {max(a, c)} and {min(b, d)}.")
            busy.setdefault(side, []).append((a, b, i))
            _free(args, side, (a, b), where, _require, notes)


def _take(row, args, where, things, frames, _require, notes):
    """A thing goes from the hand of one performer into that of another."""
    _require(row["on"] in things, f"{where}.on is {row['on']!r}. Things: {', '.join(things) or 'none'}. A place on a partner is written b.left-shoulder.")
    if row["on"] not in things:
        return
    _require(row["who"].endswith("-hand"), f"{where}.who is {row['who']!r}. A hand takes a thing.")
    extra = sorted({"meetAt", "pumps", "tip", "reaction", "offset"} & row.keys())
    for field in extra:
        _require(False, f"{where}.{field} does not belong to as: take.")
    a, b = row["startFrame"], row["endFrame"]
    _require(b >= a+4, f"{where} needs endFrame at least 4 after startFrame, got {a} to {b}. Two hands share a thing for 8 to 20 frames.")
    _require(frames is None or b <= frames, f"{where}.endFrame is {b}, the largest allowed value is {frames}.")
    old, new = giver(row, args)
    _require(old, f"{where}: nobody else holds {row['on']!r} at frame {a}. Give the object a hold of the giver in held that covers it, or put the hand on it with space {row['on']!r} in a pose.")
    _require(new, f"{where}: {row['who']} is on {row['on']!r} but never holds it. Add {{joint: {row['who']}, startFrame: {(a+b)//2}, endFrame: ...}} to its held, and end the hold of {old['joint'] if old else 'the giver'} at {(a+b)//2}.")
    if not old or not new:
        return
    _require(old["joint"].endswith("-hand"), f"{where}: {row['on']!r} is held by {old['joint']}. as: take is for a thing that a hand gives. Put the hand on it with space {row['on']!r} in a pose.")
    _require(old["endFrame"] == new["startFrame"], f"{where}: the hold of {old['joint']} ends at {old['endFrame']} and that of {row['who']} begins at {new['startFrame']}. Write the same frame.")
    who, _, hand = row["who"].partition(".")
    _free(args, (who, hand), (a, new["startFrame"]), where, _require, notes)
    giver_name, _, giver_hand = old["joint"].partition(".")
    _free(args, (giver_name, giver_hand), (new["startFrame"], b), where, _require, notes)


def _free(args, side, span, where, _require, notes):
    """The engine places this hand here, so nothing else in the request may."""
    (name, limb), (a, b) = side, span
    if name not in args["performers"] or limb not in keys.LIMBS.values():
        return
    spec, key = args["performers"][name], limb.split("-")[0]+limb.split("-")[1].capitalize()
    for i, pose in enumerate(spec.get("poses", ())):
        if a <= pose["frame"] < b:
            if notes is not None and key.endswith("Hand") and "position" in pose.get(key, {}):
                hand = pose.pop(key)
                if "fingers" in hand:
                    pose[key] = dict(fingers=hand["fingers"])
                removed = ", ".join(sorted(hand.keys()-{"fingers"}))
                notes.append(f"Used {where} at frame {pose['frame']} and left out {removed} for performers.{name}.poses[{i}].{key}.")
            _require("position" not in pose.get(key, {}) and "relax" not in pose.get(key, {}), f"performers.{name}.poses[{i}].{key} has a place at frame {pose['frame']}, but {where} puts that hand "
                     f"on the partner in frames {a} to {b-1}. Leave position out there, fingers may stay, or move the pose out of that window.")
    for i, row in enumerate(spec.get("contacts", ())):
        _require(row["joint"] != limb or row["endFrame"] <= a or b <= row["startFrame"], f"performers.{name}.contacts[{i}] and {where} both hold {name}.{limb} between frames {max(a, row['startFrame'])} "
                 f"and {min(b, row['endFrame'])-1}.")
    for row in args.get("objects", ()):
        for hold in row.get("held", ()):
            _require(hold["joint"] != f"{name}.{limb}" or hold["endFrame"] <= a or b <= hold["startFrame"] or hold["startFrame"] == a, f"{where} needs {name}.{limb}, which holds {row['name']!r} in frames "
                     f"{hold['startFrame']} to {hold['endFrame']-1}. Use the other hand, or let go before.")


def sources(args):
    """Every declared file, in receipt order. Called before validation on untrusted arguments."""
    names, people = [], args.get("performers")
    for spec in people.values() if isinstance(people, dict) else ():
        if isinstance(spec, dict):
            if isinstance(spec.get("source"), str):
                names.append(spec["source"])
            if isinstance(spec.get("poses"), list):
                names += keys.sources(dict(poses=spec["poses"]))
    return names


def turned(point, yaw):
    """A place or a direction turned about the vertical, + towards the left."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [c*point[0]+s*point[2], point[1], c*point[2]-s*point[0]]


def placed(spec, stand=1., ground=0.):
    """The poses of one performer in the metres and headings of the scene. stand is the height of the pelvis above the ground that a first pose without one has."""
    # A Python caller may reuse the same stance in several poses. Copy each pose
    # separately so placing one cannot translate or turn the next one as well.
    if motion_rules.rule() >= 6 and "poses" in spec:
        poses = spec["poses"]
        spec = deepcopy({k: v for k, v in spec.items() if k != "poses"})
        spec["poses"] = [deepcopy(pose) for pose in poses]
    else:
        spec = deepcopy(spec)
    place = spec.pop("place", {})
    at, yaw = place.get("position", [0., 0., 0.]), place.get("yawDegrees", 0.)
    there = lambda point: [round(a+b, 9) for a, b in zip(turned(point, yaw), at)]  # noqa: E731
    for i, pose in enumerate(spec.get("poses", ())):
        body = pose.get("pelvis", {})
        if place and not i and "source" not in spec:
            # What a first pose leaves out is a stand at the own origin.
            body = pose.setdefault("pelvis", {})
            body.setdefault("position", [0., stand+ground, 0.])
            body.setdefault("yawDegrees", 0.)
        if "space" not in body:
            if "position" in body:
                body["position"] = there(body["position"])
            if "yawDegrees" in body:
                body["yawDegrees"] += yaw
        if isinstance(pose.get("head", {}).get("lookAt"), list):
            pose["head"]["lookAt"] = there(pose["head"]["lookAt"])
        for key in keys.LIMBS:
            limb = pose.get(key, {})
            space = limb.get("space", "world")
            if space == "world":
                if "position" in limb:
                    limb["position"] = there(limb["position"])
                if "thumb" in limb:
                    limb["thumb"] = turned(limb["thumb"], yaw)
                if isinstance(limb.get("palm"), list):
                    limb["palm"] = turned(limb["palm"], yaw)
            if space == "scene":
                limb.pop("space")
            if "yawDegrees" in limb and space in ("world", "pelvis", "chest"):
                limb["yawDegrees"] += yaw
    return spec
