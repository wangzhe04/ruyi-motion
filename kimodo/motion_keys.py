"""Author a motion from key poses. Admission uses only the standard library, workers load the solver."""
import inspect
import json
import math
import re

import motion_readback
import motion_steps

SCHEMA_ID = "ruyi.motion.keys.v1"
MAX_FRAMES = 900
PRESETS = ("stand", "relaxed", "seated", "crouch")
EASES = ("smooth", "hold", "linear", "accelerate", "decelerate")
PARTS = ("fullbody", "upper-body", "lower-body", "head", "left-arm", "right-arm", "left-leg", "right-leg",
         "left-hand", "right-hand")
PALMS = ("down", "up", "inward", "outward", "forward", "backward")
FINGERS = ("relaxed", "open", "grip", "point")
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
OFFSETS = ("spine", "head", "left-arm", "right-arm")
HOLDERS = "left-hand", "right-hand", "chest", "pelvis"
LIMBS = {"leftHand": "left-hand", "rightHand": "right-hand", "leftFoot": "left-foot", "rightFoot": "right-foot"}
SPACES = ("world", "pelvis", "chest")
# Measured tolerances of the delivered file. A target is the palm centre or the sole under the ankle.
TARGET, PIN = .02, .01
FACE = .3                                     # metres. A wrist this close to the head belongs to it, as in a salute.


def _number(low, high, kind="number", **more):
    return dict(type=kind, minimum=low, maximum=high, **more)


def _object(required=(), description=None, **properties):
    row = dict(type="object", additionalProperties=False, properties=properties)
    if required:
        row["required"] = list(required)
    if description:
        row["description"] = description
    return row


def _list(item, count, description):
    return dict(type="array", items=item, minItems=1, maxItems=count, description=description)


XYZ = dict(type="array", minItems=3, maxItems=3, items=_number(-1000, 1000), description="[x,y,z] metres")
FRAME = _number(0, MAX_FRAMES-1, "integer")
SOURCE = dict(type="string", minLength=1, maxLength=512)
NAME = dict(type="string", pattern="^[A-Za-z][A-Za-z0-9_-]{0,31}$")
SPACE = dict(type="string", maxLength=32, description="world (default), pelvis, chest or an object name. The "
             "point follows that space. pelvis and chest measure [left, up, forward] from the joint. The chest joint is 1.20 "
             "high in a stand. From it the lips are at [0, 0.39, 0.13], so a mug at the mouth has the right palm at [-0.06, 0.36, 0.20]. "
             "An object measures from its origin at 0 degrees.")
# How far a foot on the ground or on a thing tips. In the space of the body it may go any way round.
TIPS = -60, 75
SWIVEL = _number(-120, 120, description="Turn the elbow or knee outwards (+) or inwards (-). Default 0 is natural, "
                 "also after a key with another value: repeat it to keep the turn.")
KNEE = dict(SWIVEL, description="Turn the knee outwards (+) or inwards (-). A written number, 0 too, is kept, also on the way to a next "
                                "key that has one. Left out, the knee points as with 0 and goes along by up to 40 degrees with a foot turned far out.")
# One number bends a whole finger. Three are its knuckle, middle and end joint, for the thumb its base, middle and end.
CURL = dict(anyOf=[_number(-.3, 1), dict(type="array", minItems=3, maxItems=3, items=_number(-.3, 1))])
HAND = _object(
    description="position is the centre of the palm, so put it on the handle or rim itself. Not nearer to its own shoulder than 0.2 m, an "
                "elbow folds no further. Standing at the origin, a phone at the right ear is [-0.13, 1.60, 0.05] with palm inward.",
    position=XYZ, space=SPACE, swivelDegrees=SWIVEL, palm=dict(type="string", enum=list(PALMS),
                                                             description="Where the palm faces, seen from the pelvis."),
    thumb=dict(XYZ, description="Instead of palm and wristDegrees. Direction in which the thumb side of the fist points, the way a held blade or torch points, in "
                                "the axes of `space`: [0,1,0] holds a sword upright, [0,0,1] points it ahead. The engine finds palm, elbow and "
                                "wrist for it. palm and swivelDegrees beside it are only wishes."),
    fingers=dict(anyOf=[dict(type="string", enum=list(FINGERS)), _object(
        shape=dict(type="string", enum=list(FINGERS), description="For the fingers left out. Default relaxed."),
        **{name: CURL for name in DIGITS},
        spread=_number(0, 1, description="Fans the fingers out, about 45 degrees from index to pinky. Bent ones less."))],
        description="A shape, or a curl per finger: 0 straight, 1 closed, down to -0.3 bent back. Or a list [knuckle, "
                    "middle, end] of such curls. 1 is 80, 100 and 50 degrees. The thumb goes from stretched away (0) to "
                    "across the fist (1). Fist: all five 1. Pinch: thumb and index 0.6, they touch."),
    wristDegrees=_number(-70, 80, description="+ bends the hand towards its palm, so it droops when the palm faces down. "
                                              "- bends it back, as in a stop sign. Default 0 is straight."),
    wristSideDegrees=_number(-35, 25, description="+ towards the thumb, - towards the little finger."),
    relax=dict(type="boolean", const=True, description="Let go. The arm returns to the body."))
FOOT = _object(
    description="position is the sole under the ankle. On the ground its y equals groundMetres.",
    position=XYZ, space=SPACE, swivelDegrees=KNEE,
    yawDegrees=_number(-720, 720, description="Toe direction. 0 is +Z, 90 is +X. Default follows the pelvis."),
    pitchDegrees=_number(-180, 180, description="+ raises the heel, - raises the toes, -60 to 75. A held "
                         "foot turns over its ball or heel, which stays in place. In pelvis or chest space any angle: 0 is the foot of a standing body, -90 the toes up along straight legs held "
                         "forward. Such a foot turns with a pelvis that tips over, but yawDegrees stays a direction in the world there."))
POSE = _object(
    ["frame"],
    frame=FRAME,
    name=dict(type="string", minLength=1, maxLength=160, description="What this pose shows. Echoed in the report."),
    **{k: dict(type="string", maxLength=400, description="Belongs to motion_plan. Ignored here.") for k in ("role", "purpose")},
    support=dict(type="array", maxItems=5, uniqueItems=True, items=dict(
        type="string", pattern="^(left-foot|right-foot|left-hand|right-hand|pelvis)(@[^@]{1,40})?$"),
        description="Parts that carry weight here, e.g. left-foot@ground, pelvis@seat. [] in the air. A part that two "
                    "consecutive poses list with the same place does not slide between them, if their positions agree too. contacts go first."),
    move=dict(type="string", enum=["walk", "turn", "run", "jump", "slide", "fall", "ride"],
              description="How the body gets to the next pose. walk and turn: the engine places the footsteps and swings "
                          "free arms, give only the pelvis at both ends. Turn with turn, about 30 frames for 90 degrees, or planted feet twist. The others are notes."),
    steps=_number(1, 24, "integer", description="With move walk or turn, on the pose where the way starts: exactly this many footfalls until it ends, the one that "
                                                "closes the feet included. Left out, the engine takes as many as the way needs."),
    pose=_object(description="Sets every body part at this key, other fields then override it. Use a preset, or "
                             "the joint angles of one frame of an approved NPZ.",
                 preset=dict(type="string", enum=list(PRESETS)), source=SOURCE, frame=_number(0, 3599, "integer"),
                 bodyPart=dict(type="string", enum=list(PARTS))),
    pelvis=_object(description="People stand at 1.0 with the knees bent 18 degrees. 0.99 bends them 25, 0.975 33, 0.96 40, which looks like a crouch. "
                               "Seated is about 0.55. Yaw 0 faces +Z, 90 faces +X. 0 to 360 is a full turn, 350 to 10 "
                               "is 20 degrees. pitch + tips forward, roll + to the left, both count on like yaw: a forward "
                               "roll is 0, 90, 180, 270, 360, a backward one goes down to -360. Degrees turn as written, "
                               "95 to -90 goes back through upright.",
                   position=XYZ, yawDegrees=_number(-720, 720), pitchDegrees=_number(-720, 720),
                   rollDegrees=_number(-720, 720)),
    spine=_object(description="Whole torso relative to the pelvis. + is forward, to the left, turned left.",
                  leanDegrees=_number(-40, 80), sideDegrees=_number(-45, 45), twistDegrees=_number(-60, 60)),
    head=_object(description="Either lookAt a world point or angles relative to the chest. + is left, down, left.",
                 lookAt=XYZ, yawDegrees=_number(-80, 80), pitchDegrees=_number(-60, 60),
                 rollDegrees=_number(-45, 45)),
    leftHand=HAND, rightHand=HAND, leftFoot=FOOT, rightFoot=FOOT,
    ease=dict(type="string", enum=list(EASES), description="Way from this pose to the next. smooth passes through "
              "keys without stopping. hold waits here for 60 percent of the interval. accelerate starts from rest, so it belongs after a stop, "
              "decelerate ends at rest. In the middle of one swing both stall it."))
PROPERTIES = dict(
    frames=_number(2, MAX_FRAMES, "integer", description="Length at 30 fps. Default ends at the last pose or base."),
    base=_object(["source"], description="Existing clip to edit. Frames and body parts without keys stay unchanged. Leave startFrame and endFrame out "
                 "to keep the whole clip. With them only that part is delivered, and frame 0 is its first.",
                 source=SOURCE, startFrame=_number(0, 9599, "integer"), endFrame=_number(3, 9600, "integer"),
                 sourceFps=_number(1, 240),
                 blendFrames=_number(1, 60, "integer", description="Ease in and out of the edit. Default 10.")),
    objects=_list(_object(
        ["name"], name=NAME, origin=XYZ,
        points=dict(XYZ, description="Where its long side points at 0 degrees, from the handle (the origin) to the tip, in metres. The preview draws it that long. The origin is where the hand closes, in the middle of a staff too: points is then the part above the hand, and a box in obstacles with object = its name shows the rest. "
                                "Only for what a fist closes around. Leave it out for a tray, a box or a ball: held then keeps it as it lay when it was taken, at any side of the hand."),
        held=_list(_object(["joint", "startFrame", "endFrame"], joint=dict(type="string", enum=list(HOLDERS)), startFrame=FRAME,
                           endFrame=_number(1, MAX_FRAMES, "integer"),
                           snap=dict(type="boolean", const=True, description="Put the origin into the palm and `points` along the thumb side. For a "
                                     "thing that is already in the hand when the clip starts. Without it the thing stays as it lies when taken."),
                           leanDegrees=_number(-10, 100, description="How `points` lies in the fist: 0 straight out at the thumb side, 90 on along the "
                                               "fingers as the barrel of a pistol does. Leave it out for a handle, which then leans 0 to 50 as the arm needs."),
                           hangs=dict(type="boolean", const=True, description="It hangs down from the hand by its own weight: a bag, a bucket, a lantern, a "
                                      "suitcase. It stays upright whatever the wrist does and only turns with the hand. Put its origin at the handle and "
                                      "its body below that with a box in obstacles. No points and no thumb are needed. With snap its +Z side lies along the thumb.")),
                   8, "endFrame is the first frame without the hold, so end it one frame after the pose in which it still has to be there. The object follows this hand, the chest (worn on the back) or the pelvis (at the belt), turning freely with it. Sorted. One "
                      "hold may follow another: from the back into the hand. Between and after them it stays where it was let go. Steer the hand with "
                      "position and thumb, and put the other hand on it with space = this object. No contact is needed for the holding hand."),
        axis=dict(XYZ, description="Turning axis for degrees. Default [0,1,0]."),
        keys=_list(_object(["frame"], frame=FRAME, degrees=_number(-3600, 3600), position=XYZ,
                           ease=dict(type="string", enum=list(EASES))), 64,
                   "Sorted. With held these keys may move the thing before the first hold and after the last one. degrees turns about origin, position moves the origin there. + turns from +Z "
                   "to +X: a door in front whose leaf runs from its hinge to the character's right (-X) opens towards the character with -, one that "
                   "runs to the left with +.")),
        8, "Rigid things: a door or a box that moves by its keys, a sword or a cup that a hand holds. Needs keys or held. The preview marks their origin."),
    poses=_list(POSE, 64, "Sorted key poses. Give only what this pose decides. Everything else moves on between "
                          "its neighbouring keys: a pelvis angle that is left out keeps going between the keys around it and is not 0. Without a base, what the first pose leaves out is a stand at the "
                          "origin. World is Y up, metres, character faces +Z, +X is its left, so things at its right have a negative x. After a turn to "
                          "180 degrees that is the other way round: its left is -X. To keep a "
                          "hand at rest, write it again in the next pose, or it already sets out for its next place."),
    obstacles=motion_readback.OBSTACLES,
    contacts=_list(_object(
        ["joint", "startFrame", "endFrame"], joint=dict(type="string", enum=list(LIMBS.values())),
        startFrame=FRAME, endFrame=_number(1, MAX_FRAMES, "integer"), object=NAME,
        toleranceMetres=_number(.001, .1)),
        24, "Keep a hand or foot fixed to the world or to a moving object in [startFrame,endFrame). Windows of one joint do not overlap. No foot on a thing that the body carries."),
    ballistic=_list(_object(["startFrame", "endFrame"], startFrame=FRAME, endFrame=FRAME), 8,
                    "Free flight. startFrame is the last frame on the ground, endFrame the landing."),
    offsets=_list(_object(["part", "frames"], part=dict(type="string", enum=list(OFFSETS)),
                          frames=_number(1, 4, "integer")), 4,
                  "Let a part arrive 1 to 4 frames later. Contacts and hand targets keep their timing."),
    layers=_object(
        breath=_object(amplitudeDegrees=_number(0, 5), periodSeconds=_number(1, 12)),
        settle=dict(type="boolean", description="Small damped follow-through where a movement stops.")),
    surface=dict(type="boolean", description="Default true: a hand placed in pelvis or chest space that would end inside the "
                                             "trunk is put on its skin, and the elbow turns the forearm out of it. result.keys.surface says "
                                             "by how much. false takes every place as written. Places in the world or on an object always count."),
    characterScale=_number(.4, 2.5, description="Leg length of the target character relative to the reference, from "
                                                "motion_editor_inspect or an import result. Default 1. Every position "
                                                "here stays in real metres of the scene, so hands and feet meet objects "
                                                "of fixed size on that character."),
    groundMetres=_number(-1000, 1000, description="Height of the floor. Default 0."),
    blender=dict(type="boolean", description="Default false. true adds full.blend and source.fbx, which Blender "
                                             "and Godot imports need."),
    unreal=dict(type="boolean", description="Default false. true adds the UE bundle."),
    rootMotion=dict(type="string", enum=["travel", "inPlace", "pelvis"], description="UE only."))
DESCRIPTION = ("Author motion from key poses on CPU: key poses, contacts and moving objects become a full skeleton "
               "master at 30 fps. Use it when text generation misses an action, e.g. getting into a car. Unnamed "
               "parts interpolate. Poll kimodo_status, read result.keys.warnings and effector_targets, then check "
               "kimodo_review. result.keys.body says in words where the body is at each pose. result.keys.pins can be passed to kimodo_generate for natural in-betweens.")


def explain(error):
    """One line a chat model can act on, instead of a schema dump."""
    while error.context:
        # Of several allowed forms, the one that was meant: an object does not want to be one of the names.
        others = {e.relative_schema_path[0] for e in error.context if e.validator == "type" and not e.relative_path}
        meant = [e for e in error.context if e.relative_schema_path[0] not in others]
        if not meant:
            break
        error = meant[0]
    path = ""
    for part in error.absolute_path:
        path += f"[{part}]" if isinstance(part, int) else ("." if path else "") + str(part)
    message, size = error.message, error.validator_value
    if error.validator == "required":
        gone = ", ".join(name for name in size if name not in error.instance)
        message = f"{gone} is missing." + (
            ' Write the key poses you plan, {"poses": [{"frame": 0, "name": "stands"}, ...]}. motion_guide has recipes to start from.'
            if gone == "poses" else "")
    if error.validator == "anyOf" and all("type" in form for form in size):
        message = f"{error.instance!r} is not {' or '.join(form['type'] for form in size)}"
    if error.validator in ("maxItems", "minItems", "maxLength", "minLength"):
        message = (f"has {len(error.instance)} {'items' if 'Items' in error.validator else 'characters'}, "
                   f"{'at most' if error.validator.startswith('max') else 'at least'} {size}")
    if error.validator == "additionalProperties" and isinstance(error.instance, dict):
        allowed = error.schema.get("properties", {})
        extra = set(error.instance)-set(allowed)
        message = (f"Unknown field {', '.join(sorted(extra))}. " + (
            "Contacts of a pose are for motion_plan. Here they are windows beside poses: contacts: [{joint, object, startFrame, endFrame}]. "
            if "contacts" in extra and path.startswith("poses[") else "") + f"Allowed: {', '.join(allowed)}")
    return f"{path or 'request'}: {message[:300]}"


def sources(args):
    """Every declared file, in receipt order. Called before validation on untrusted arguments."""
    names = []
    if isinstance(args.get("base"), dict) and "source" in args["base"]:
        names.append(args["base"]["source"])
    for row in args.get("poses", ()):
        pose = row.get("pose") if isinstance(row, dict) else None
        if isinstance(pose, dict) and "source" in pose:
            names.append(pose["source"])
    return names


def supports(row):
    """Part to place of one pose. A missing place counts as the same unnamed one."""
    return dict((*item.split("@", 1), "")[:2] for item in row.get("support", ()))


def shared(poses, i):
    """Supports that pose i and the next one keep in the same place."""
    here, there = supports(poses[i]), supports(poses[i+1])
    return {part: place for part, place in here.items() if there.get(part) == place}


def implied(args):
    """Pose pairs whose shared support asks a hand or foot to stay. An explicit contact always decides instead."""
    poses, objects = args["poses"], [row["name"] for row in args.get("objects", ())]
    gaits = list(args.get("gait", ()))
    for i in range(len(poses)-1):
        a, b = poses[i]["frame"], poses[i+1]["frame"]
        if gaits and gaits[0]["startFrame"] <= a < gaits[0]["endFrame"]:
            # A planned journey knows to the frame how long each foot lies flat.
            if a == gaits[0]["startFrame"]:
                yield from (dict(row, object="world") for row in gaits[0]["holds"] if not any(
                    c["joint"] == row["joint"] and c["startFrame"] < row["endFrame"] and row["startFrame"] < c["endFrame"]
                    for c in args.get("contacts", ())))
            if b >= gaits[0]["endFrame"]:
                gaits.pop(0)
            continue
        for part, place in shared(poses, i).items():
            foot = part.endswith("foot")
            if part == "pelvis" or any(c["joint"] == part and c["startFrame"] <= b and a < c["endFrame"]
                                       for c in args.get("contacts", ())):
                continue
            if not foot or not any(f["startFrame"] < b and a < f["endFrame"] for f in args.get("ballistic", ())):
                yield dict(joint=part, startFrame=a, endFrame=b+1, object=place if place in objects else "world")


def sound(targets, contacts, reach):
    """Every asked place is met, and no limb gave up more than the tolerance anywhere, asked or not."""
    return (all(row["passed"] for row in (*targets, *contacts))
            and all(row["maxShortfallMetres"] <= TARGET for row in reach))


def fit(args):
    """The same scene seen by the reference skeleton. Importing multiplies the motion by the character's scale."""
    size = args.get("characterScale", 1.)
    if size == 1:
        return args

    def small(value):
        return [v/size for v in value]

    def limb(row):
        return dict(row, position=small(row["position"])) if "position" in row else row
    poses = []
    for pose in args["poses"]:
        pose = {k: limb(v) if k in LIMBS or k == "pelvis" else v for k, v in pose.items()}
        if "lookAt" in pose.get("head", {}):
            pose["head"] = dict(pose["head"], lookAt=small(pose["head"]["lookAt"]))
        poses.append(pose)
    args = dict(args, poses=poses)
    if "objects" in args:
        args["objects"] = [dict(row, keys=[limb(key) for key in row.get("keys", ())], **(
            {"origin": small(row["origin"])} if "origin" in row else {})) for row in args["objects"]]
    if "groundMetres" in args:
        args["groundMetres"] = args["groundMetres"]/size
    return args


def length(args):
    """Output frames, or None while only the base clip knows."""
    if "frames" in args:
        return args["frames"]
    return None if "base" in args else args["poses"][-1]["frame"]+1


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _ordered(rows, where, frames):
    last = -1
    for i, row in enumerate(rows):
        frame = row["frame"]
        _require(frame > last, f"{where}[{i}].frame is {frame}. Frames must increase, the previous one is {last}.")
        _require(frames is None or frame < frames, f"{where}[{i}].frame is {frame} but the clip has {frames} frames "
                 f"(0 to {(frames or 1)-1}). Lower it or raise frames.")
        last = frame


def _windows(rows, where, frames, *, exclusive):
    for i, row in enumerate(rows):
        a, b = row["startFrame"], row["endFrame"]
        _require(b >= a+2, f"{where}[{i}] needs endFrame at least 2 after startFrame, got {a} to {b}.")
        limit = None if frames is None else frames if exclusive else frames-1
        _require(limit is None or b <= limit, f"{where}[{i}].endFrame is {b}, the largest allowed value is {limit}.")


def _grip(args, i, row, frames):
    """Who holds an object when, and that nothing else says where it is meanwhile."""
    where, held = f"objects[{i}]", row.get("held", [])
    _require(held or row.get("keys"), f"{where} needs keys that place it, or held.")
    _require(math.hypot(*row.get("points", (0, 1, 0))) > 1e-6, f"{where}.points must not be zero.")
    _windows(held, where+".held", frames, exclusive=True)
    for a, b in zip(held, held[1:]):
        _require(a["startFrame"] < b["startFrame"], f"{where}.held must be in the order of its frames, got {a['startFrame']} before {b['startFrame']}.")
        _require(a["endFrame"] <= b["startFrame"], f"{where}.held: frame {b['startFrame']} belongs to two holds. One part holds it at a time, the "
                 f"other hand goes onto it with space {row['name']!r}.")
    for hold in held:
        _require("snap" not in hold or ("points" in row or "hangs" in hold) and hold["joint"].endswith("hand"),
                 f"{where}.held with snap needs a hand and {where}.points, the way from the handle to the tip.")
        _require("hangs" not in hold or hold["joint"].endswith("hand") and "leanDegrees" not in hold,
                 f"{where}.held with hangs needs a hand, and no leanDegrees: its weight says how it points.")
    if not held:
        return
    _require("keys" in row or "origin" in row or held[0].get("snap"), f"{where} says nowhere where {row['name']!r} is before it is held. Give it keys or "
             "origin, or snap when a hand holds it.")
    first = held[0]["startFrame"]
    last = held[-1]["endFrame"]
    late = next((key["frame"] for key in row.get("keys", ()) if first < key["frame"] < last), None)
    _require(late is None, f"{where}.keys has frame {late}, but {held[0]['joint']} holds {row['name']!r} from frame {first} on. Until the last hold ends at {last} "
             "the body moves it. Keys from there on lead it further.")
    for j, pose in enumerate(args["poses"]):
        for hold in held:
            side = hold["joint"][:-5]
            if hold["joint"].endswith("hand") and hold["startFrame"] < pose["frame"] < hold["endFrame"]:
                _require(pose.get(side+"Hand", {}).get("space") != row["name"],
                         f"poses[{j}].{side}Hand.space is {row['name']!r}, which that hand holds from frame {hold['startFrame']} to {hold['endFrame']}. "
                         "Place the hand in world, chest or pelvis and give thumb. The object follows.")
        for side in ("left", "right"):
            _require(pose["frame"] <= first or pose.get(side+"Foot", {}).get("space") != row["name"],
                     f"poses[{j}].{side}Foot.space is {row['name']!r}, which the body carries from frame {first} on. Feet are placed before that is known. "
                     "Write the world position.")
    for j, touch in enumerate(args.get("contacts", ())):
        _require(touch.get("object") != row["name"] or all(
            touch["joint"] != hold["joint"] or touch["endFrame"] <= hold["startFrame"]+1 or touch["startFrame"] >= hold["endFrame"] for hold in held),
            f"contacts[{j}] pins {touch['joint']} to {row['name']!r}, which it holds in those frames. Leave the contact out, the object follows the hand.")
        _require(touch.get("object") != row["name"] or not touch["joint"].endswith("foot") or touch["endFrame"] <= first+1,
                 f"contacts[{j}] pins {touch['joint']} to {row['name']!r}, which the body carries from frame {first} on. Feet are placed before that is known.")


def _boxed(args):
    """A box of a thing in a hand is written around the place of the thing. One in the axes of the scene swings far off."""
    import numpy as np
    from motion_keys_solve import home_of
    rows = {row["name"]: row for row in args.get("objects", ()) if any(hold["joint"].endswith("hand") for hold in row.get("held", ()))}
    for i, box in enumerate(args.get("obstacles", ())):
        if box.get("object") not in rows:
            continue
        row = rows[box["object"]]
        home = home_of(row)
        line = home+np.linspace(0., 1., 41)[:, None]*np.array(row.get("points", (0., 0., 0.)), float)
        gap = float(np.linalg.norm(np.maximum(np.maximum(np.array(box["boxMin"], float)-line, line-np.array(box["boxMax"], float)), 0.), axis=1).min())
        _require(gap <= .3*args.get("characterScale", 1.), f"obstacles[{i}] {box['name']!r} moves with {row['name']!r} but lies {gap:.2f} m beside it, and would swing around "
                 f"at that distance. Write it where the thing stands at 0 degrees in its first place: the handle is at {home.round(2).tolist()}" +
                 (f" and the tip at {line[-1].round(2).tolist()}." if "points" in row else ". If it hangs from the hand, write hangs in its hold and the box below the handle. On a long chain also give points from the handle to it."))


def _crossed_hands(args):
    """Each hand cannot wait for the place of the other."""
    from motion_keys_solve import waits
    # One after the other is a hand-over. Only both at the same time has no beginning.
    lives = {side: [(a, b) for a, b, _, frame in waits(args, side, other) if frame < b] for side, other in (("left", "right"), ("right", "left"))}
    _require(not any(a < d and c < b for a, b in lives["left"] for c, d in lives["right"]),
             "The left hand is placed on what the right one holds and the right hand on what the left one holds. Give one of them its place in world or chest.")


def validate(args, frames=None):
    """Refuse contradictions before a job exists. Reach problems are measured and reported later."""
    frames = length(args) if frames is None else frames
    ground = args.get("groundMetres", 0.)
    _require(frames is None or frames >= 2, "frames must be at least 2. Add a later pose or set frames.")
    objects = args.get("objects", [])
    names = [row["name"] for row in objects]
    for i, row in enumerate(objects):
        _require(row["name"] not in SPACES and names.count(row["name"]) == 1,
                 f"objects[{i}].name {row['name']!r} is reserved or used twice.")
        _require(math.hypot(*row.get("axis", (0, 1, 0))) > 1e-6, f"objects[{i}].axis must not be zero.")
        _ordered(row.get("keys", ()), f"objects[{i}].keys", frames)
        for j, key in enumerate(row.get("keys", ())):
            _require("degrees" in key or "position" in key, f"objects[{i}].keys[{j}] needs degrees or position.")
        _grip(args, i, row, frames)
    known = ", ".join(names) or "none"
    poses = args["poses"]
    _ordered(poses, "poses", frames)
    for i, row in enumerate(poses):
        where = f"poses[{i}]"
        _require("steps" not in row or row.get("move") in ("walk", "turn"), f"{where}.steps counts footfalls and needs move walk or turn on the same pose.")
        pose, head, pelvis = row.get("pose"), row.get("head", {}), row.get("pelvis", {})
        if pose is not None:
            _require(("preset" in pose) != ("source" in pose), f"{where}.pose needs either preset or source.")
            _require("source" in pose or not {"frame", "bodyPart"} & pose.keys(),
                     f"{where}.pose.frame and bodyPart belong to source, not to a preset.")
            _require("source" not in pose or pose["source"].lower().endswith(".npz"),
                     f"{where}.pose.source must be a Kimodo NPZ.")
        _require("lookAt" not in head or len(head) == 1, f"{where}.head takes lookAt or angles, not both.")
        _require("position" not in pelvis or pelvis["position"][1] > ground,
                 f"{where}.pelvis.position y is {pelvis.get('position', [0, 0])[1]}, at or below the floor. "
                 "Y is up, standing height is about 1.0.")
        for key in LIMBS:
            limb = row.get(key)
            if limb is None:
                continue
            _require(limb, f"{where}.{key} is empty. Give position, or leave it out.")
            extra = sorted({"space", "swivelDegrees", "palm", "thumb", "yawDegrees", "pitchDegrees", "wristDegrees", "wristSideDegrees"} & limb.keys())
            _require("position" in limb or not extra, f"{where}.{key}.{(extra or [''])[0]} needs position.")
            _require("relax" not in limb or "position" not in limb, f"{where}.{key} takes relax or position, not both.")
            _require("thumb" not in limb or math.hypot(*limb["thumb"]) > 1e-6, f"{where}.{key}.thumb must not be zero.")
            _require("thumb" not in limb or not {"wristDegrees", "wristSideDegrees"} & limb.keys(),
                     f"{where}.{key} takes thumb or wrist degrees, not both. thumb works the wrist itself.")
            space = limb.get("space", "world")
            _require(space in SPACES or space in names,
                     f"{where}.{key}.space is {space!r}. Use world, pelvis, chest or an object name ({known}).")
            _require(not key.endswith("Foot") or space in SPACES[1:] or TIPS[0] <= limb.get("pitchDegrees", 0) <= TIPS[1],
                     f"{where}.{key}.pitchDegrees is {limb.get('pitchDegrees')}, allowed are {TIPS[0]} to {TIPS[1]}. "
                     "For a foot in the air of a body that rolls over, use space pelvis.")
    _crossed_hands(args)
    contacts = args.get("contacts", [])
    _windows(contacts, "contacts", frames, exclusive=True)
    _windows(args.get("ballistic", []), "ballistic", frames, exclusive=False)
    flights = sorted((row["startFrame"], row["endFrame"]) for row in args.get("ballistic", []))
    _require(all(a[1] < b[0]+1 for a, b in zip(flights, flights[1:])), "ballistic windows overlap.")
    for i, row in enumerate(contacts):
        _require("object" not in row or row["object"] in names,
                 f"contacts[{i}].object is {row.get('object')!r}. Known objects: {known}.")
        for j, other in enumerate(contacts[:i]):
            _require(row["joint"] != other["joint"] or row["startFrame"] >= other["endFrame"]
                     or other["startFrame"] >= row["endFrame"],
                     f"contacts[{i}] overlaps contacts[{j}] on {row['joint']}.")
        if row["joint"].endswith("foot") and "object" not in row:
            for a, b in flights:
                _require(row["endFrame"] <= a+1 or row["startFrame"] >= b,
                         f"contacts[{i}] holds {row['joint']} on the ground during the flight {a} to {b}. "
                         f"End it at {a+1} or start it at {b}.")
    motion_readback.validate(args.get("obstacles", ()), names)
    _boxed(args)
    parts = [row["part"] for row in args.get("offsets", [])]
    _require(len(parts) == len(set(parts)), "offsets names the same part twice.")
    base = args.get("base", {})
    _require(base.get("startFrame", 0) < base.get("endFrame", 9600), "base.endFrame must be after startFrame.")


def pins(name, args, frames):
    """Fullbody pins at the key frames, with segment lengths that cover exactly this clip."""
    if frames < 30:
        return [], []
    count = math.ceil(frames/300)
    share = [frames//count + (i < frames % count) for i in range(count)]
    seconds = [math.ceil(n/30*1e4)/1e4 for n in share]
    return ([dict(source=f"jobs/{name}/motion.npz", type="fullbody", frames=[row["frame"] for row in args["poses"]])],
            [dict(text="", seconds=s) for s in seconds])


def walked(args, base, frames):
    """The request in reference size with its footsteps, the notes on them, and the poses it takes from clips."""
    import motion_keys_solve as solver
    args = fit(args)
    sourced = solver.read_poses(args)
    stepped, notes = motion_steps.expand(args, lambda: solver.scene(args, base, frames, sourced))
    at = {row["frame"]: i for i, row in enumerate(stepped["poses"])}
    return stepped, notes, {at[args["poses"][i]["frame"]]: pose for i, pose in sourced.items()}


def leaning(args, leans):
    """The same request with how far each held thing leans in the fist, as the solver found it."""
    if not leans:
        return args
    known = {(row["object"], row["startFrame"]): row["lean"] for row in leans}
    return dict(args, objects=[dict(row, held=[
        dict(hold, lean=known[row["name"], hold["startFrame"]]) if (row["name"], hold["startFrame"]) in known else hold
        for hold in row["held"]]) if "held" in row else row for row in args["objects"]])


def known_leans(args, stated, tracks, sk):
    """The leans a report claims, if a fist can do them where the request asks for a direction. Targets measure what came of them."""
    import motion_keys_solve as solver
    known = [(thing["name"], hold["startFrame"]) for thing in args.get("objects", ()) if "points" in thing for hold in thing.get("held", ())]
    rows = stated.get("leans", [])
    _require(all((row["object"], row["startFrame"]) in known for row in rows), "Leans does not match the delivered motion")
    # A lean follows from how the hand is turned, so the file tells it. Where things are given in the space of one that is carried,
    # the last round of the solver leaves a little.
    claimed = leaning(args, rows)
    spaces = solver.object_tracks(claimed.get("objects", ()), len(tracks["root_positions"]), solver.carried_by(tracks, sk))
    spaces["pelvis"], spaces["chest"] = (tracks["global_rot_mats"][:, 0],), (tracks["global_rot_mats"][:, 3],)
    carried = {row["name"] for row in args.get("objects", ()) if "held" in row}
    loose = {p["frame"] for p in args["poses"] for hand in ("leftHand", "rightHand") if p.get(hand, {}).get("space") in carried}
    for side in solver.SIDES:
        turned = tracks["global_rot_mats"][:, solver.SIDES[side]["arm"][3]]
        for hold, lean in solver.leans_at(claimed, side, turned, spaces.get):
            # None at all is said of a thing that lies across the hand, and then it is rebuilt and measured like that.
            _require("lean" in hold and (not hold["lean"] or len(hold["lean"]) == len(lean) and all(
                a[0] == b[0] and abs(a[1]-b[1]) < (5. if a[0] in loose else .5) for a, b in zip(hold["lean"], lean))), "Leans does not match the delivered motion")
    return rows


def keyframe(job, args, progress):
    """Solve, measure the saved channels, then publish the same layout as motion_compose."""
    import numpy as np
    import torch
    from compose import FPS, ROOT_DROPPED, derive, export, skeleton
    from engine import arrays, timed
    from kimodo.exports.motion_io import save_kimodo_npz
    from motion_quality import evidence, motion_profile
    from plugin import save
    import motion_keys_solve as solver
    progress("reading key poses")
    native = {}
    base, clip = solver.read_base(args, native)
    frames = length(args) if base is None else args.get("frames", len(base[1]))
    _require(base is None or frames <= len(base[1]),
             f"base has {clip and clip['frames']} frames, frames asks for {frames}. A base is edited, not made longer. To go on after "
             "its end, key a new clip whose first pose is pose:{source, frame: its last one}, then join both with motion_compose. "
             "To use a part of it, give base.startFrame and base.endFrame.")
    cut = args.get("base", {}).get("startFrame", 0)
    if base is not None and args["poses"][-1]["frame"] >= frames and ("startFrame" in args["base"] or "endFrame" in args["base"]):
        raise ValueError(f"poses frame {args['poses'][-1]['frame']} lies outside the {frames} frames that base.startFrame and base.endFrame cut out. "
                         f"Frame 0 is frame {cut} of the source. To edit a detail and keep the whole clip, leave startFrame and endFrame out of base.")
    validate(args, frames)
    stepped, notes, sourced = walked(args, base, frames)
    sk, ground = skeleton(77), stepped.get("groundMetres", 0.)
    progress("solving bodies, hands and contacts")
    r, p, contacts, detours, leans = solver.solve(stepped, base, frames, sourced)
    args, stepped = leaning(args, leans), leaning(stepped, leans)
    progress("rebuilding joint and contact tracks")
    motion = derive(r, p, sk, ground, torch.float32)
    labels = solver.contact_labels(stepped, {k: v.numpy() for k, v in motion.items()}, sk, contacts)
    if clip:
        labels = solver.kept_labels(labels, motion["posed_joints"].numpy(), clip)
    motion["foot_contacts"] = torch.as_tensor(labels, dtype=motion["foot_contacts"].dtype)
    kept = native and frames == len(base[1]) and np.allclose(p, base[1], rtol=0., atol=1e-6)
    if kept:
        motion.update({key: torch.from_numpy(track) for key, track in native.items()})
    with timed(progress, "exportMs"):
        save_kimodo_npz(str(job / "motion.npz"), motion)
    values = arrays(job / "motion.npz")
    keys = assess(args, stepped, notes, values, sk, base, sourced, detours)
    if leans:
        keys["leans"] = leans
    keys["pins"], keys["segments"] = pins(job.name, args, frames)
    unreal = args.get("unreal", False)
    inputs = sorted({kind for _, _, kind in sourced.values()} | ({clip["input"]} if clip else set()))
    report = dict(skeleton=sk.name, joints=77, fps=FPS, frames=frames, clips=[clip] if clip else [], seams=[],
                  inputs=inputs,
                  rootMotion=args.get("rootMotion", "travel"), unreal=unreal,
                  metrics=evidence(values, sk, ground=ground, contact_source="authored_and_measured"),
                  profile=motion_profile(values, sk, FPS), keys=keys)
    if hands := hand_windows(stepped, keys["contacts"], values, sk):
        report["hands"] = hands
    inherited, things = things_of_base(args, clip, values, sk, job)
    keys["warnings"] = inherited+keys["warnings"]
    if native and not kept:
        keys["warnings"].append(ROOT_DROPPED)
    if things:
        report["objects"] = things
    if "objects" in args:
        save(job / "objects.json", solver.object_report(args["objects"], frames, solver.carried_by(solver.replay(values, sk), sk, args.get("characterScale", 1.))))
    export(job, motion, sk, report, progress, unreal=unreal, blender=args.get("blender", False))
    return report


def things_of_base(args, clip, values, sk, job):
    """Keep what the hands of the base hold, as joining does. Returns what to say about it and what was kept."""
    from compose import source_job
    if not clip or not source_job(clip):
        return [], None
    if "objects" not in args:
        from compose_objects import carry
        notes = []
        try:
            return notes, carry([clip], [], values, sk, notes, job)
        except (OSError, ValueError, LookupError, TypeError) as exc:
            return notes+[f"What the hands of the base hold was left out: {exc}"], None
    from plugin import read
    named = {row["name"] for row in args["objects"]}
    try:
        had = [row["name"] for row in read(source_job(clip) / "objects.json")["objects"]]
    except (OSError, ValueError, LookupError, TypeError):
        return [], None
    again, gone = [name for name in had if name in named], [name for name in had if name not in named]
    return [f"The base already holds {', '.join(map(repr, again))}. Written here again it is placed anew and may lie differently in the hand. "
            "Leave objects out to keep it as it is."]*bool(again)+[
            f"The base also has {', '.join(map(repr, gone))}, which this job leaves out because it has objects of its own. Add it here, or leave objects out."]*bool(gone), None


def hand_windows(args, contacts, data, sk):
    """Frames in which a hand has a place: in the scene, or with `body` on the own body, whatever size that has.

    An arm that the engine swings along by itself has none."""
    import numpy as np
    rows = [{k: row[k] for k in ("joint", "startFrame", "endFrame")} for row in contacts if row["joint"].endswith("hand")]
    xyz, names = data["posed_joints"], sk.bone_order_names
    for key, joint in LIMBS.items():
        if not joint.endswith("hand"):
            continue
        last = None
        for row in args["poses"]:
            frame, spec = row["frame"], row.get(key, {})
            if not spec and "pose" not in row:
                continue
            kind = None
            if "position" in spec and not spec.get("swings"):
                space = spec.get("space", "world")
                head, hand = (xyz[frame, names.index(name)] for name in ("Head", key[:-4].capitalize()+"Hand"))
                kind = "body" if space in ("pelvis", "chest") or space == "world" and np.linalg.norm(head-hand) < FACE else "scene"
            if last and last["kind"] == kind and "base" not in args:
                last["endFrame"] = frame+1                              # The hand travels from one place to the next.
            elif kind:
                last = dict(joint=joint, startFrame=frame, endFrame=frame+1, kind=kind)
                rows.append(last)
            else:
                last = None
        if last and "base" not in args:
            last["endFrame"] = len(xyz)                                 # Nothing calls it back.
    return [dict({k: row[k] for k in ("joint", "startFrame", "endFrame")}, **({"body": True} if row.get("kind") == "body" else {}))
            for row in rows]


def assess(asked, args, notes, data, sk, base, sourced, detours):
    """The whole report, from the request and the delivered file alone. verify builds it again and compares."""
    import motion_keys_solve as solver
    from motion_edit import placement
    tracks = solver.replay(data, sk)
    trace = solver.trace(args, base, len(data["root_positions"]), sourced, tracks, detours)
    keys = solver.report(args, data, sk, trace)
    read_back(keys, asked, args, notes, tracks, sk, base)
    if spot := placement(data["root_positions"], args.get("characterScale", 1.)):
        keys["placement"] = spot
    if trace["detours"]:
        # Here an arm swings over directly, because the straight way of its hand would whirl it around.
        keys["detours"] = trace["detours"]
    return keys


def sized(function, args):
    """The character's size, for a readback that asks for it."""
    return dict(scale=args.get("characterScale", 1.)) if "scale" in inspect.signature(function).parameters else {}


def overlaps(args, tracks, sk):
    import motion_keys_solve as solver
    if "obstacles" not in args:
        return []
    objects = args.get("objects", ())
    moving = solver.object_tracks(objects, len(tracks["root_positions"]), solver.carried_by(tracks, sk, args.get("characterScale", 1.)))
    rows = motion_readback.clearance(real(args, tracks), sk, args["obstacles"], args["poses"], moving,
                                     homes={row["name"]: solver.home_of(row) for row in objects},
                                     fists=[(row["name"], hold["joint"].split("-")[0], hold["startFrame"], hold["endFrame"])
                                            for row in objects for hold in row.get("held", ()) if hold["joint"].endswith("hand")],
                                     **sized(motion_readback.clearance, args))
    return rows[:24]


def long_things(args, tracks, sk):
    """(name, side, handle, tip, startFrame, endFrame) of every long thing in a hand, its two ends in every frame."""
    import motion_keys_solve as solver
    n, rows = len(tracks["root_positions"]), []
    held = [row for row in args.get("objects", ()) if "points" in row and any(hold["joint"].endswith("hand") for hold in row.get("held", ()))]
    moving = solver.object_tracks(held, n, solver.carried_by(tracks, sk, args.get("characterScale", 1.))) if held else {}
    for row in held:
        turned, at = moving[row["name"]]
        rows.extend((row["name"], hold["joint"][:-5], at, at+turned @ row["points"], hold["startFrame"], min(n, hold["endFrame"]))
                    for hold in row["held"] if hold["joint"].endswith("hand"))
    return rows


def stalled(args, tracks, sk):
    """Swings that stop on the way, because an ease in their middle starts or ends at rest."""
    import numpy as np
    notes = []
    for name, _, _, tip, a, b in long_things(args, tracks, sk):
        way = np.gradient(tip, axis=0)*30
        speed = np.linalg.norm(way, axis=1)
        for before, row, after in zip(args["poses"], args["poses"][1:], args["poses"][2:]):
            f = row["frame"]
            if not (a < f < b-1) or not (before.get("ease") == "decelerate" or row.get("ease") in ("accelerate", "hold")):
                continue
            one, two = (lo+int(speed[lo:hi].argmax()) for lo, hi in ((max(a, f-10, before["frame"]), f), (f+1, min(b, f+11, after["frame"]+1))))
            slow = float(speed[f-1:f+2].min())
            if min(speed[one], speed[two]) > 3. and slow < .6*min(speed[one], speed[two]) and way[one] @ way[two] > .5*speed[one]*speed[two]:
                ease = row["ease"] if row.get("ease") in ("accelerate", "hold") else "decelerate"
                notes.append(f"The tip of {name!r} loses its speed at frame {f} in the middle of its swing: {speed[one]:.1f} m/s at frame {one}, {slow:.1f} there, "
                             f"{speed[two]:.1f} at frame {two}. " + (f"The pose at frame {before['frame']} has ease decelerate, which comes to rest at frame {f}" if ease == "decelerate" else
                                                                 f"The pose at frame {f} has ease {ease}, which starts from rest") +
                             ". Write smooth there, so that the swing goes through.")
    return notes[:2]


def real(args, tracks):
    """Joint positions as the character has them in the scene."""
    size = args.get("characterScale", 1.)
    return tracks if size == 1 else dict(tracks, posed_joints=tracks["posed_joints"]*size)


def let_go(asked, tracks, sk):
    """Things that a hand lets go while it still moves, or puts back beside the place where they stood."""
    import numpy as np
    import motion_keys_solve as solver
    n, notes = len(tracks["root_positions"]), []
    moving = solver.object_tracks(asked.get("objects", ()), n, solver.carried_by(tracks, sk, asked.get("characterScale", 1.)))
    for row in asked.get("objects", ()):
        holds, (turned, at) = row.get("held", ()), moving[row["name"]]
        for k, hold in enumerate(holds):
            end, side = hold["endFrame"], hold["joint"].split("-")[0]+"Hand"
            if end >= n or not hold["joint"].endswith("hand") or k+1 < len(holds) and holds[k+1]["startFrame"] == end:
                continue
            late = [key["frame"] for key in row.get("keys", ()) if key["frame"] >= end and "position" in key]
            if any(key["frame"] >= end for key in row.get("keys", ())):
                # The keys say where it goes from here. Nothing but a jump can be wrong.
                way = np.diff(at[max(0, end-3):late[0]+1], axis=0)*30 if late else np.zeros((0, 3))
                push = np.linalg.norm(np.diff(way, axis=0), axis=1)
                if len(push) and push.max() > 3.:
                    notes.append(f"{row['name']!r} jumps when it is let go: its hold ends at frame {end} and its next key is at frame {late[0]}, "
                                 f"{np.linalg.norm(at[late[0]]-at[end-1]):.2f} m away. Give that key a later frame, or a position nearer to where the {side} lets it go, "
                                 f"{at[end-1].round(2).tolist()}.")
                continue
            speed = float(np.linalg.norm(at[end-1]-at[max(0, end-3)]))*30/max(1, end-1-max(0, end-3))
            # As it was when it was taken. How far it rolled about its own length is nothing that a pose could ask for.
            first = max(0, holds[0]["startFrame"]-bool(holds[0].get("snap")))
            long = np.array(row.get("points", [0., 1., 0.]), float) if "points" in row else turned[first].T @ [0., 1., 0.]
            ways = [turned[f] @ long/np.linalg.norm(long) for f in (first, end)]
            far, tilt = float(np.linalg.norm(at[end]-at[first])), float(np.degrees(np.arccos(np.clip(ways[0] @ ways[1], -1., 1.))))
            low = min(at[end][1], (at[end]+turned[end] @ np.array(row.get("points", [0., 0., 0.]), float))[1])-asked.get("groundMetres", 0.)
            if speed > .25:
                notes.append(f"{row['name']!r} is let go at frame {end} while the {side} still moves {speed:.1f} m/s, {'so it stops dead at' if low < .06 else 'so it stays in the air at'} "
                             f"{at[end].round(2).tolist()}. Keep the hand there for a pose with ease hold, end the hold in it, and move the hand away after that. If it is "
                             "thrown, this is right: the game flies it on from here.")
            elif holds[0]["startFrame"] and far < .25 and (far > .02 or tilt > 15):
                palm = solver.points(tracks, sk, hold["joint"])[end]*asked.get("characterScale", 1.)
                home = at[first]+turned[first] @ (turned[end].T @ (palm-at[end]))
                notes.append(f"{row['name']!r} is put down at frame {end} {far:.2f} m beside where it was taken, tilted by {tilt:.0f} degrees. To bring it back, give "
                             f"the {side} position {home.round(2).tolist()}" + (f" and thumb {ways[0].round(2).tolist()}" if "points" in row else "") +
                             f" in space world in the pose at frame {end}.")
    return notes


def read_back(keys, asked, args, notes, tracks, sk, base=None):
    """Say where the body is, where it runs into things and which steps it takes."""
    import motion_keys_solve as solver
    rows, size = asked["poses"], asked.get("characterScale", 1.)
    both = lambda limb: {s: solver.points(tracks, sk, f"{s}-{limb}")*size for s in ("left", "right")}  # noqa: E731
    keys["body"] = motion_readback.describe(
        real(asked, tracks), sk, [row["frame"] for row in rows], ground=asked.get("groundMetres", 0.), soles=both("foot"),
        palms=both("hand"), supports=[row.get("support") for row in rows])
    keys["steps"] = [dict(foot=side, frame=frame) for side, frame in motion_steps.landings(args)]
    warnings = notes+let_go(asked, tracks, sk)
    if "obstacles" in args:
        keys["clearance"] = overlaps(asked, tracks, sk)
        warnings = warnings+motion_readback.warn(keys["clearance"])
        keys["passed"] = keys["passed"] and not keys["clearance"]
        keys["reviewFrames"] = sorted({*keys["reviewFrames"], *(row["peakFrame"] for row in keys["clearance"][:4])})
    old = None if base is None else solver.replay(dict(local_rot_mats=base[0], root_positions=base[1]), sk)
    tangles, peaks = motion_readback.tangled(
        tracks, sk, planned=[(g["startFrame"], g["endFrame"]) for g in args.get("gait", ())],
        before=None if old is None else old["posed_joints"], **sized(motion_readback.tangled, args))
    planned = [(g["startFrame"], g["endFrame"]) for g in args.get("gait", ())]
    bodily, odd = motion_readback.bodily(tracks, sk, planned=planned, before=old, **sized(motion_readback.bodily, args))
    crossed = motion_readback.crossed(tracks, sk, planned=planned, before=old)
    # The same crossing is told once.
    tangles = [text for text, peak in zip(tangles, peaks) if not (
        text.count(" thigh")+text.count(" shin")+text.count(" foot") > 1 and any(row["startFrame"] <= peak < row["endFrame"] for row in crossed))]
    deep, spots = motion_readback.pressed(tracks, sk, scale=size, before=old)
    sunk, low = motion_readback.grounded(tracks, sk, before=old, ground=asked.get("groundMetres", 0.),
                                         **sized(motion_readback.grounded, args))
    # What the skin itself says about a hand or forearm replaces the estimate.
    warnings = warnings+deep+[text for text in tangles if not any(text.split(" is ")[0] == more.split(" is ")[0] and "the torso" in text for more in deep)]
    warnings = warnings+sunk+bodily
    stuck, pierced = motion_readback.skewered(real(asked, tracks), sk, long_things(asked, tracks, sk), **sized(motion_readback.skewered, args))
    # A box of the thing has told it already.
    warnings = warnings+[text for text, peak in zip(stuck, pierced) if not any(
        row["startFrame"] <= peak < row["endFrame"] and row["part"].replace("-", " ") in text for row in keys.get("clearance", ()))]
    odd = [*odd, *pierced]
    grave = [text for text in warnings if text.endswith(motion_readback.FAILS)]
    if grave:
        keys["passed"], warnings = False, grave+[text for text in warnings if text not in grave]
    if base is not None and len(tracks["root_positions"]) < len(base[1]):
        warnings = warnings+[f"frames {len(tracks['root_positions'])} leaves out the last {len(base[1])-len(tracks['root_positions'])} frames of base. "
                             "Leave frames out to keep the whole clip."]
    warnings = warnings+stalled(asked, tracks, sk)
    keys["reviewFrames"] = sorted({*keys["reviewFrames"], *peaks, *spots, *low, *odd})
    notes, beat = motion_readback.acting(tracks, sk, **sized(motion_readback.acting, args))
    if base is None:
        notes = motion_readback.by_hand(tracks, sk, planned=planned, **sized(motion_readback.by_hand, args))+notes
    if not any("never stands up" in text for text in notes):
        notes = notes+motion_readback.crouched(tracks, sk, planned=planned, ground=asked.get("groundMetres", 0.),
                                               **sized(motion_readback.crouched, args))
    notes = notes+motion_readback.jumps(tracks, sk, asked, **sized(motion_readback.jumps, asked))
    if beat:
        keys["rhythm"] = beat
    if 2*sum(g["endFrame"]-g["startFrame"] for g in args.get("gait", ())) > len(tracks["root_positions"]):
        # Steps are even by nature. Nobody should hurry some of them.
        notes = [text for text in notes if "rhythm" not in text]
    told = warnings+notes+keys["warnings"]
    keys["warnings"] = told if len(told) <= 12 else told[:11]+[f"{len(told)-11} more warnings are left out, the next ones show when these are solved. targets has every place and direction."]


_NUMBERS = re.compile(r"(-?\d+\.\d+)")


def alike(a, b):
    """Equal, apart from the last digit of a rounded number, also inside a sentence."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(alike(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(alike, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return all(type(v) in (int, float) for v in (a, b)) and abs(a-b) <= 1.1e-4
    if isinstance(a, str) and isinstance(b, str) and a != b:
        a, b = _NUMBERS.split(a), _NUMBERS.split(b)
        return len(a) == len(b) and a[::2] == b[::2] and all(
            len(x.partition(".")[2]) == len(y.partition(".")[2]) and
            abs(float(x)-float(y)) < 1.1*10**-len(x.partition(".")[2]) for x, y in zip(a[1::2], b[1::2]))
    return type(a) is type(b) and a == b


def verify(data, args, result):
    """Build the report again from the published file and the request. A receipt cannot claim what the NPZ misses."""
    import motion_keys_solve as solver
    from compose import skeleton
    stated, frames, sk = json.loads(json.dumps(result["keys"])), len(data["root_positions"]), skeleton(77)
    base, _ = solver.read_base(args)
    stepped, notes, sourced = walked(args, base, frames)
    leans = known_leans(args, stated, solver.replay(data, sk), sk)
    args, stepped = leaning(args, leans), leaning(stepped, leans)
    keys = assess(args, stepped, notes, data, sk, base, sourced, stated.get("detours", []))
    if leans:
        keys["leans"] = leans
    for row in stated.get("pins", ()):
        # The job is not known here, the rest of a pin is.
        _require(re.fullmatch(r"jobs/[^/]+/motion\.npz", row.pop("source", "")), "pins do not name the delivered motion")
    keys["pins"], keys["segments"] = pins("", args, frames)
    for row in keys["pins"]:
        row.pop("source")
    keys = json.loads(json.dumps(keys))
    # `passed` comes last, so that an edited report names the edited part.
    for name in sorted({*keys, *stated}, key=lambda name: (name == "passed", name != "clearance", name)):
        if name not in keys or name not in stated or not alike(keys[name], stated[name]):
            raise ValueError("Key pose summary disagrees with its measurements" if name == "passed" else
                             f"{name.capitalize()} does not match the delivered motion")
    targets, contacts = keys["targets"], keys["contacts"]
    return dict(schema=SCHEMA_ID, passed=keys["passed"], poses=len(args["poses"]), overlaps=len(keys.get("clearance", ())),
                targets=len(targets), failedTargets=sum(not row["passed"] for row in targets), contacts=len(contacts),
                failedContacts=sum(not row["passed"] for row in contacts),
                outOfReach=sum(row["maxShortfallMetres"] > TARGET for row in keys["reach"]),
                maxTargetErrorMetres=max((row["errorMetres"] for row in targets), default=None),
                maxContactDriftMetres=max((row["maxDriftMetres"] for row in contacts), default=None))
