"""Check a list of key poses before any motion is authored or generated. Read-only, no job."""
import json
import math
import re
from pathlib import Path

from motion_kit import PLACE, positions
import motion_pins
import motion_sequence
import motion_timeline

VERSION = "ruyi.motion.plan.v1"
FPS = 30
PARTS = ("left-foot", "right-foot", "left-hand", "right-hand", "pelvis")
TYPES = ("functional", "everyday", "burst", "locomotion", "loop", "interaction", "additive", "transition", "multi")
MOVES = ("walk", "run", "jump", "turn", "slide", "fall", "ride")
ROLES = ("start", "anticipation", "breakdown", "contact", "peak", "release", "settle", "hold", "end")
GUIDE = Path(__file__).with_name("guide")
TOPICS = ("common-sense", "objects", "body-facts", "durations", "game-style", "home-sense", "load-sense",
          "impact-sense", "social-sense", "terrain-sense", "method", "performance", "pose-design", "keyframing",
          "timing", "music", "speech", "contact", "joints", "natural", "style", "character", "everyday", "props", "burst", "vehicle", "kits", "multi", "together",
          "acceptance", "review", "video", "video-people", "engine", "assets", "delivery")
_SIDE_STEP = re.compile(r"侧步|横移|横步|侧移|侧身|strafe|side[- ]?step|shuffle", re.I)
_STRADDLE = re.compile(r"horse|saddle|stirrup|bike|bicycle|motor|scooter|pony|donkey|camel")
_VEHICLE = {"car", "car-door", "car-floor", "car-seat", "driver-seat", "sill", "steering-wheel", "vehicle", "pedal"}
_PLACE = re.compile(r"(left-foot|right-foot|left-hand|right-hand|pelvis)(@[a-z0-9][a-z0-9_-]{0,31})?")
# Generous ceilings in metres per second, only to catch impossible plans.
SPEED = dict(walk=2.5, run=10., jump=10., turn=3., slide=10., fall=15., ride=60.)
# Starting values for one adult between two consecutive key poses.
TRAVEL_METRES, HEIGHT_METRES, TURN_DEGREES = .6, .45, 75.
LIMB_METRES, SHORT_SHARE, REGRIP_FRAMES = .9, .6, 10
ROLL_METRES = .08                              # height of a foot that is still landing or already leaving
CHANGE_MIN_FRAMES, CONTACT_LEAD_FRAMES, GAP_FRAMES = 6, 4, 60
REACH_SPEED = 5.                               # metres per second of a hand that reaches fast
_NUMBER = dict(type="number", minimum=-1000, maximum=1000)
_POINT = dict(type="array", minItems=3, maxItems=3, items=_NUMBER)
_TEXT = dict(type="string", minLength=1, maxLength=160)
_YAW = dict(type="number", minimum=-720, maximum=720)
# One pose list serves both tools. The planner reads the body, the rest passes through.
_REQUEST = ("base", "objects", "obstacles", "contacts", "ballistic", "offsets", "layers", "groundMetres", "blender", "unreal", "glb",
            "rootMotion", "characterScale", "flow", "style", "tempo", "speech", "chains", "face", "draft", "continues", "surface",
            "surfaceChecks", "surfaceFit", "graspFit", "taskChecks", "between", "versions")
_MUSIC = re.compile(r"danc|music|beat|rhythm|\bbpm\b|choreo|舞|音乐|节拍|踩拍|卡点", re.I)
_VOICE = re.compile(r"speech|speak|\btalk|present(s|er|ing)?\b|lecture|narrat|says? |演讲|说话|讲解|主持|台词|口播", re.I)
_AUTHORED = ("pose", "spine", "head", "shoulders", "leftHand", "rightHand", "leftFoot", "rightFoot")
# Only the outer shapes here. A plan can leave export undecided.
_SHAPES = {key: dict(type="array", items=dict(type="object")) for key in
           ("objects", "obstacles", "contacts", "ballistic", "offsets", "chains", "surfaceChecks")}
_SHAPES.update({key: dict(type=kind) for kind, keys in (
    ("number", ("groundMetres", "characterScale")), ("boolean", ("draft", "surface")),
    (["boolean", "null"], ("blender", "unreal", "glb")), ("string", ("rootMotion", "surfaceFit", "graspFit")),
    (["boolean", "object"], ("face",))) for key in keys})
SCHEMA = dict(
    sequence=motion_sequence.SCHEMA,
    action=dict(type="string", minLength=1, maxLength=600, description="The action in one sentence. For timing, give an exact recipe or example id, title or alias. See motion_guide for the index."),
    frames=dict(type="integer", minimum=2, maximum=motion_timeline.MAX_FRAMES, description="Total length at 30 fps."),
    **{k: _SHAPES.get(k, dict(type="object")) for k in _REQUEST},
    kits=dict(type="array", items=dict(type="object"), description='Presets, e.g. [{"preset":"chair"}].'),
    types=dict(type="array", minItems=1, maxItems=4, uniqueItems=True, items=dict(type="string", enum=list(TYPES)),
               description="Every kind this action has. Their acceptance checks are merged."),
    poses=dict(type="array", minItems=1, maxItems=160, description="Up to 160 poses including intermediate ones. Give frame and support "
               'on manual poses, e.g. ["left-foot@ground","right-foot@ground"]. Name optional.',
               items=dict(type="object", additionalProperties=False, properties=dict(
                   frame=dict(type="integer", minimum=0, maximum=motion_timeline.MAX_FRAMES-1, description="From 0 to frames-1. Or beat, count or word, as in motion_keyframe."), name=dict(_TEXT),
                   **{key: {k: v for k, v in row.items() if k != "description"} for key, row in motion_timeline.PLACE.items()},
                   support=dict(type="array", maxItems=5, uniqueItems=True,
                                items=dict(type="string", pattern="^"+_PLACE.pattern+"$"),
                                description="What carries the body, with the place: left-foot@ground, pelvis@seat, "
                                            "right-foot@car. [] only while airborne."),
                   contacts=dict(type="array", maxItems=2, uniqueItems=True,
                                 items=dict(type="string", pattern="^(left|right)-(hand|foot)@[a-z0-9][a-z0-9_-]{0,31}$"),
                                 description="Holding, touching or hitting without carrying the body: "
                                             "left-hand@door, right-foot@door for a kick."),
                   pelvis=dict(anyOf=[_POINT, dict(type="object", properties=dict(position=PLACE, yawDegrees=_YAW))],
                               description="World metres, Y up: [x,y,z], or the pelvis object of motion_keyframe."),
                   **{k: dict(type="object", description="As in motion_keyframe.") for k in _AUTHORED if not k.endswith(("Hand", "Foot"))},
                   **{k: dict(anyOf=[_POINT, dict(type="object")], description="World xyz or object as in motion_keyframe.")
                      for k in _AUTHORED if k.endswith(("Hand", "Foot"))},
                   hit=dict(type=["string", "object"]), way=dict(type="string"),
                   ease=dict(type="string", maxLength=20),
                   yawDegrees=_YAW,
                   move=dict(type="string", enum=list(MOVES),
                             description="How the body gets from this pose to the next, when it travels by steps, in the air, "
                                         "or carried by something (ride)."),
                   steps=dict(type="integer", minimum=1, maximum=24, description="As in motion_keyframe: this many footfalls. Returned unchanged."),
                   role=dict(type="string", description="Optional. "+", ".join(ROLES)+"."), purpose=dict(_TEXT, maxLength=400)))))
GUIDE_SCHEMA = dict(contract=dict(type="string", minLength=1, maxLength=64, description="Name of a tool of this engine: every field with its range, default and rules. Large ones answer with an overview."),
                    fields=dict(type="array", minItems=1, maxItems=24, items=dict(type="string", minLength=1, maxLength=200),
                                description="With contract: only these, with dots for what is inside, e.g. [\"poses.leftHand\", \"objects.drive\"]."),
                    example=dict(type="string", minLength=1, maxLength=80, description="Name in a recipe's `example`: a "
                                 "complete motion_keyframe request to adapt, or one of motion_scene where its `tool` says so. \"list\" names them all."),
                    actions=dict(type="array", minItems=1, maxItems=12, uniqueItems=True,
                                 items=dict(type="string", minLength=1, maxLength=600),
                                 description="First two actions. Exact ids, titles and aliases select poses. Other text gives the index. Use a recipe's example field or an id in exampleRefs for a whole request."),
                    kit=dict(type="string", minLength=1, maxLength=64,
                             description="Preset or kind, e.g. suv or door. Lists places, uses, axes and defaults. 按预设或类别查点位、用途、坐标轴和默认尺寸。"),
                    kits=dict(type="array", items=dict(type="object"), description="Optional scene presets for tips."),
                    objects=dict(type="array", items=dict(type="object"), description="Optional named things with held or kind for tips."),
                    contacts=dict(type="array", items=dict(type="object"), description="Optional contacts with object names for tips."),
                    support=SCHEMA["poses"]["items"]["properties"]["support"], frames=SCHEMA["frames"],
                    topics=dict(type="array", minItems=1, maxItems=len(TOPICS), uniqueItems=True,
                                items=dict(type="string", enum=list(TOPICS)), description="Returns the first 3, the most important first. Omit to list all topics."))
ACCEPT = dict(
    functional="Readable at game distance, the exact function is shown, time from cue to the first readable pose.",
    everyday="Uneven weight, small changes, no frozen hold, still fine after several repeats.",
    burst="Wind-up, force from the ground through pelvis, chest and arm, a sharp peak, then absorption. Keep the abrupt stop.",
    locomotion="Centre of mass, gait, planted support foot, root motion.",
    loop="First and last pose, speed across the join, no accent that repeats too obviously.",
    interaction="Contact is made, held without sliding, released, and stays in step with the moving target.",
    additive="The real base pose, the blend weight, the result in other states.",
    transition="Entry and exit pose, speed continuity for the whole body, a natural join.",
    multi="Who acts and who reacts, relative position, timing of both.")


def _sets(pose):
    """Map each supporting or touching body part to its place."""
    rows = {}
    for text in list(pose["support"])+list(pose.get("contacts", [])):
        if not _PLACE.fullmatch(text):
            raise ValueError(f"Pose '{pose['name']}': {text!r} is not part@place, for example left-foot@ground")
        part, _, place = text.partition("@")
        if rows.setdefault(part, place or "ground") != (place or "ground"):
            raise ValueError(f"Pose '{pose['name']}' puts {part} in two places")
    return rows


def validate(args):
    poses, frames = args["poses"], args.get("frames")
    at = [p["frame"] for p in poses]
    faults = []
    if at != sorted(set(at)):
        faults.append("poses must be in time order with different frames")
    for i, pose in enumerate(poses):
        if frames is not None and pose["frame"] >= frames:
            faults.append(f"poses[{i}].frame must be below frames ({frames})")
        try:
            _sets(pose)
        except ValueError as exc:
            faults.append(str(exc))
    if faults:
        raise ValueError("\n".join(faults))


def _plain(pose):
    """Read the pelvis object of motion_keyframe like the short form."""
    pelvis = pose.get("pelvis")
    if not isinstance(pelvis, dict):
        return pose
    if "position" not in pelvis:
        return {k: v for k, v in pose.items() if k != "pelvis"}
    return dict(pose, pelvis=pelvis["position"], **(
        {"yawDegrees": pelvis["yawDegrees"]} if "yawDegrees" in pelvis and "yawDegrees" not in pose else {}))


def _authored(pose):
    """The same pose as motion_keyframe takes it."""
    row = {k: pose[k] for k in ("frame", "name", "support", *_AUTHORED, "hit", "way", "ease", "accent", "move", "steps", "role", "purpose") if k in pose}
    if "pelvis" in pose:
        body = pose["pelvis"] if isinstance(pose["pelvis"], dict) else {"position": pose["pelvis"]}
        row["pelvis"] = dict(body, **({"yawDegrees": pose["yawDegrees"]} if "yawDegrees" in pose else {}))
    return row


def _windows(poses):
    """Hands that stay on one object over several poses, as contact windows for motion_keyframe."""
    rows, open_ = [], {}
    for pose in poses:
        now = dict(t.split("@") for t in pose.get("contacts", ()))
        now.update({p: q for p, _, q in (t.partition("@") for t in pose["support"]) if p.endswith("hand") and q})
        for part in ("left-hand", "right-hand"):
            held = open_.get(part)
            if held and now.get(part) == held["object"]:
                held["endFrame"] = pose["frame"]+1
            else:
                if held:
                    rows.append(open_.pop(part))
                if part in now:
                    open_[part] = dict(joint=part, object=now[part], startFrame=pose["frame"], endFrame=pose["frame"]+1)
    rows += open_.values()
    return sorted((r for r in rows if r["endFrame"]-r["startFrame"] > 1), key=lambda r: r["startFrame"])


def _between(a, b, share=.5):
    return min(b["frame"]-1, max(a["frame"]+1, round(a["frame"]+(b["frame"]-a["frame"])*share)))


def _supports(pose):
    return {t.partition("@")[0] for t in pose["support"]}


def _flights(args):
    """The ballistic windows of motion_keyframe, as far as they can be read. Its own check names what is wrong in them."""
    rows = args.get("ballistic")
    return [f for f in rows if isinstance(f, dict) and all(type(f.get(k)) is int for k in ("startFrame", "endFrame"))] if isinstance(rows, list) else []


def _onward(b, c):
    """Does the body travel or turn after pose b as well?"""
    way = math.dist(b["pelvis"][::2], c["pelvis"][::2]) if "pelvis" in b and "pelvis" in c else 0.
    return way >= .1 or abs(c.get("yawDegrees", 0)-b.get("yawDegrees", c.get("yawDegrees", 0))) >= 20


def _rolls(a, b, part, before, after):
    """Is this only the heel that lands before the sole, or that leaves before the toes? Then the foot is just above the floor in one of the two."""
    if not part.endswith("foot") or (part in before) == (part in after):
        return False
    spec = (b if part in before else a).get(part.split("-")[0]+"Foot")
    return isinstance(spec, dict) and isinstance(spec.get("position"), list) and spec["position"][1] <= ROLL_METRES


def _numbers(place):
    return place if isinstance(place, list) and len(place) == 3 and all(isinstance(v, (int, float)) for v in place) else None


def _lead(poses, i, part):
    """Frames that a limb has had to come to pose i: a foot since it last stood somewhere, a hand also since a pose last said where it is.
    A pose that has the hand on its way there already, at a speed that people reach with, is part of the reach."""
    limb = part.split("-")[0]+"Hand" if part.endswith("hand") else None
    goal = poses[i].get(limb) or {}
    for pose in reversed(poses[:i]):
        span, spec = poses[i]["frame"]-pose["frame"], pose.get(limb) or {}
        if part in _sets(pose):
            return span
        if spec:
            one, two = (_numbers(row.get("position")) for row in (spec, goal))
            under_way = spec.get("hover") and spec.get("anchor") == goal.get("anchor") or one and two and (
                spec.get("space", "world") == goal.get("space", "world") and math.dist(one, two)*FPS/span <= REACH_SPEED)
            if not under_way:
                return span
    return poses[i]["frame"]-poses[0]["frame"]


def _pair(a, b, onward=False, flies=False, based=False, lead=None):
    """Missing poses between two consecutive key poses. onward tells whether the body travels on after the second, flies
    whether a ballistic window lies between them, based whether they edit a clip that may walk by itself, lead how many frames
    a hand or foot has had to come to the second."""
    before, after, span, found = _sets(a), _sets(b), b["frame"]-a["frame"], []
    move = a.get("move")
    travels = move in ("walk", "run", "slide", "ride")
    # A flight that the request names itself needs no second word for it.
    airborne = move in ("jump", "fall") or not a["support"] or not b["support"] or flies
    held, next_held = _supports(a), _supports(b)
    changed = [p for p in PARTS if (p in held or p in next_held) and before.get(p) != after.get(p)]

    def add(kind, why, do, *, must=True, share=.5):
        found.append(dict(kind=kind, between=[a["name"], b["name"]], frames=[a["frame"], b["frame"]], must=must,
                          why=why, do=do, suggestedFrame=_between(a, b, share) if span > 1 else None))

    # A seat carries the body, so the second leg may leave as the first one lands.
    seated = "pelvis" in held & next_held and before["pelvis"] == after["pelvis"] != "ground"
    # Both hands may take a tray together while the feet, the knees or a seat carry the body.
    carried = all(p.endswith("hand") for p in changed) and any(
        before[p] == after.get(p) for p in held & next_held if not p.endswith("hand"))
    if len(changed) > 1+seated and not travels and not airborne and not carried:
        names = ", ".join(changed)
        add("support_jump", f"{len(changed)} supports change at once ({names}). A person moves one at a time.",
            f"Add {len(changed)-1-seated} pose(s) in between, each changing one support. Say what still carries the weight.")
    elif changed and not travels and not airborne and not (
            {p for p in held if before[p] == after.get(p)} & next_held):
        add("no_support_left", "Nothing carries the body while this support moves.",
            "Add a pose where the weight is already on the support that stays.")
    lead = lead or (lambda part: span)
    # Lifting off or being let go takes no time of its own, and what comes down may have set out poses ago. A step takes its time from place to place.
    quick = [(lead(p) if p.endswith("foot") and p not in before else span, p) for p in changed if p in after and p != "pelvis" and (p in before or p.endswith("foot")) and not _rolls(a, b, p, before, after)]
    if quick and min(quick)[0] < CHANGE_MIN_FRAMES and not airborne:
        add("too_fast", f"{min(quick)[1]} goes to its next place within {min(quick)[0]} frames.",
            f"Leave at least {CHANGE_MIN_FRAMES} frames, or mark it as a jump or fall.", must=False)
    if a.get("pelvis") and b.get("pelvis"):
        d = [y-x for x, y in zip(a["pelvis"], b["pelvis"])]
        flat = math.hypot(d[0], d[2])
        if flat > TRAVEL_METRES and not move:
            late = b.get("move") in ("walk", "run", "slide", "jump")
            add("long_travel", f"The pelvis moves {flat:.2f} m with no steps planned.",
                f"The body is in the air here. Set move=jump or move=fall on '{a['name']}'." if airborne or flies else
                "If the base clip walks here by itself, nothing is missing. Otherwise set move=walk on the first pose." if based else
                f"move says how the body leaves a pose. Put move={b['move']} on '{a['name']}' too. '{b['name']}' keeps its "
                "own for the way that follows." if late and onward else
                f"move says how the body leaves a pose. Put move={b['move']} on '{a['name']}', not on '{b['name']}'." if late else
                "Set move (walk, run, slide, jump) on the first pose, or add the stepping poses.", must=not based)
        if move == "walk" and flat > TRAVEL_METRES and "yawDegrees" in a and "yawDegrees" in b:
            heading = math.degrees(math.atan2(d[0], d[2]))
            off = min(abs((heading-y+180) % 360-180) for y in (a["yawDegrees"], b["yawDegrees"]))
            if 50 < off < 130 and not _SIDE_STEP.search(a["name"]+" "+b["name"]):
                add("crab_walk", f"The body goes towards {heading:.0f} degrees but faces {a['yawDegrees']:.0f} to "
                    f"{b['yawDegrees']:.0f}.", f"Turn first: yawDegrees about {heading:.0f} while walking, then turn again "
                    "at the end. If a side step is meant, say so in the pose name.")
        speed, limit = math.dist(a["pelvis"], b["pelvis"])*FPS/span, SPEED.get(move, 4.)
        if speed > limit:
            add("too_fast_body", f"The body moves at {speed:.1f} m/s. {move or 'Without a run or fall'} allows about {limit:.0f}.",
                "Give it more frames, shorten the distance, or name the move.")
        if abs(d[1]) > HEIGHT_METRES and not airborne:
            add("height_jump", f"The pelvis changes height by {d[1]:+.2f} m in one go.",
                "Add the pose half way: where the hips are, which way the chest leans, what bears the weight.")
    turn = abs(b.get("yawDegrees", 0)-a.get("yawDegrees", b.get("yawDegrees", 0))) if "yawDegrees" in b else 0
    if turn > 180:
        # 350 to 10 is a small turn. Full turns need a pose in between to say which way round.
        short = abs((turn+180) % 360-180)
        if short < 1:
            add("full_turn", f"The body turns {turn:.0f} degrees and ends as it began.",
                "Add the poses in between, each less than half a turn further.")
        turn = short
    if turn > TURN_DEGREES and not move:
        add("big_turn", f"The body turns {turn:.0f} degrees in one go.",
            "Add the pose where head and chest have turned and the feet have not. Or set move=turn, which places small steps: "
            "for a spin on one foot add the pose half way instead.", must=turn > 120)
    touched = [p for p in ("left-hand", "right-hand") if p in after and before.get(p) != after[p]]
    for part in touched:
        if part in before:
            add("contact_switch", f"{part} goes from {before[part]} straight to {after[part]}.",
                f"Add a pose where {part} has let go and is on its way.", must=span < REGRIP_FRAMES)
        elif lead(part) < CONTACT_LEAD_FRAMES:
            add("contact_lead", f"{part} reaches {after[part]} in {lead(part)} frames.",
                f"Plan the reach at least {CONTACT_LEAD_FRAMES} frames earlier.", must=False)
    if span > GAP_FRAMES and not travels and (changed or touched):
        add("long_gap", f"{span/FPS:.1f} s without a key pose although contacts change.",
            "Add the pose that decides the path of the body in between.", must=False)
    return found


def _stuck(poses, scale=1., ground=0.):
    """A part that carries the body at one place while the body has long moved on."""
    found = []
    for part in PARTS[:4]:
        start = None
        for i, pose in enumerate(poses):
            place = _sets(pose).get(part) if part in _supports(pose) else None
            moving = pose.get("move") == "ride" or part.endswith("foot") and pose.get("move") in (
                "walk", "run", "slide", "jump", "fall")
            if place is None or moving or "pelvis" not in pose or start and start[0] != place:
                start = None
            if place is None or moving or "pelvis" not in pose:
                continue
            if start is None:
                start = (place, i)
                continue
            first = poses[start[1]]
            x, y, z = (b-a for a, b in zip(first["pelvis"], pose["pelvis"]))
            # Rising from the floor onto a planted foot lifts the pelvis by almost a metre and leaves nothing behind.
            planted = place[:6] == "ground" and part.endswith("foot") and pose["pelvis"][1]-ground < 1.1*scale
            gone = math.hypot(x, z) if planted else math.hypot(x, y, z)
            if gone > LIMB_METRES*scale+1.e-10:
                found.append(dict(kind="limb_left_behind", between=[first["name"], pose["name"]],
                                  frames=[first["frame"], pose["frame"]], must=True,
                                  suggestedFrame=_between(first, pose),
                                  why=f"{part} stays on {place} while the pelvis moves {gone:.2f} m.",
                                  do=f"Add the pose where {part} lets go and takes its next place. Number the places, "
                                     "for example rung1, rung2, when they differ."))
                start = None
    return found


_LIMBS = (("left-foot", r"左脚|左腿|双脚|两脚|left (?:foot|leg)|both feet"),
          ("right-foot", r"右脚|右腿|双脚|两脚|right (?:foot|leg)|both feet"),
          ("left-hand", r"左手|双手|两手|left hand|both hands"), ("right-hand", r"右手|双手|两手|right hand|both hands"))
_STEPS = re.compile(r"迈|跨|抬起|离地|后退|退[一半]|撤|收[到回进]|落地|lifts?\b|steps?\b|swings?\b|leaves?\b")
_LETS_GO = re.compile(r"松开|放开|松手|离开|撒开|lets? go|releases?\b")
_STILL = re.compile(r"不|没|仍|还|未|准备|脚跟|脚尖|踮|之前|等|not\b|still\b|before\b|heel|toe")


def _said_not_done(poses):
    """The name tells of a limb moving or letting go while the data keeps it where it was."""
    found = []
    for a, b in zip(poses, poses[1:]):
        before, after = _sets(a), _sets(b)
        for part, words in _LIMBS:
            if part not in after or before.get(part) != after[part] or b.get("move") or a.get("move"):
                continue
            verb = _LETS_GO if part.endswith("hand") else _STEPS
            for clause in re.split(r"[，,。；;、]", b["name"]):
                told = re.search(words, clause, re.I)
                # Only the words up to the next limb belong to this one.
                rest = re.split(r"[左右双两](?:脚|手|腿)", clause[told.end():])[0] if told else ""
                if verb.search(rest) and not _STILL.search(clause):
                    found.append(dict(kind="said_not_done", between=[a["name"], b["name"]],
                                      frames=[a["frame"], b["frame"]], must=True, suggestedFrame=None,
                                      why=f"'{clause.strip()}' says {part} moves, but it is on {after[part]} before and here.",
                                      do=f"Take {part} out of this pose, or give it its new place. Or correct the name."))
                    break
    return found


_TURN = {1: re.compile(r"(?:身体|全身|骨盆|胯|髋|转身)[^，,。；;、]{0,4}(?:向|往|朝)?左[后前]?[侧回拧]?(?:转|拧)|(?:向|往|朝)左[后前]?[侧回拧]?(?:转|拧)|turns? (?:to the )?left"),
         -1: re.compile(r"(?:身体|全身|骨盆|胯|髋|转身)[^，,。；;、]{0,4}(?:向|往|朝)?右[后前]?[侧回拧]?(?:转|拧)|(?:向|往|朝)右[后前]?[侧回拧]?(?:转|拧)|turns? (?:to the )?right")}
_SHIFT = {1: re.compile(r"(?:重量|重心|体重)[^，,。；;、]{0,4}(?:移|压|落|放|换|交|转)[到向给在回]?(?:到|向)?左(?:脚|腿)|weight (?:on)?to (?:the )?left"),
          -1: re.compile(r"(?:重量|重心|体重)[^，,。；;、]{0,4}(?:移|压|落|放|换|交|转)[到向给在回]?(?:到|向)?右(?:脚|腿)|weight (?:on)?to (?:the )?right")}
_OTHER = re.compile(r"头|眼|脸|看|视线|肩|胸|上身|躯干|手|臂|腕|转回|回正|head|look|chest|shoulder|hand|arm")


def _wrong_side(poses):
    """Left and right in the name against the numbers. +yaw turns left, and at yaw 0 the left side is +X."""
    found, side = [], {1: "left", -1: "right"}

    def add(a, b, why, do):
        found.append(dict(kind="wrong_side", between=[a["name"], b["name"]], frames=[a["frame"], b["frame"]], must=True,
                          suggestedFrame=None, why=why, do=do))
    for a, b in zip(poses, poses[1:]):
        for clause in re.split(r"[，,。；;、]", b["name"]):
            if "yawDegrees" in a and "yawDegrees" in b and not _OTHER.search(clause):
                turn = (b["yawDegrees"]-a["yawDegrees"]+180) % 360-180
                for sign in (1, -1):
                    if _TURN[sign].search(clause) and -170 < turn*sign < -5:
                        add(a, b, f"'{clause.strip()}' turns {side[sign]}, but yaw goes {turn:+.0f} degrees, which is {side[-sign]}.",
                            "Positive yaw turns to the character's left. Correct the sign or the name.")
            if "pelvis" in a and "pelvis" in b:
                yaw = math.radians(b.get("yawDegrees", 0))
                moved = (b["pelvis"][0]-a["pelvis"][0])*math.cos(yaw)-(b["pelvis"][2]-a["pelvis"][2])*math.sin(yaw)
                for sign in (1, -1):
                    if _SHIFT[sign].search(clause) and moved*sign < -.015 and not a.get("move") and not b.get("move"):
                        add(a, b, f"'{clause.strip()}' puts the weight {side[sign]}, but the pelvis moves {abs(moved):.2f} m "
                                  f"to the {side[-sign]}.", "The pelvis goes over the foot that carries. Correct x or the name.")
    return found


_OUTSIDE = "ground", "step"             # the running board of a car is not in it yet


def _seat_legs(poses):
    """In or out of a seat sideways, the leg on the side the body goes to moves first. The other would have to cross."""
    found, rows = [], []
    for pose in poses:
        where = _sets(pose)
        inside = {f: where.get(f+"-foot") not in (None, *_OUTSIDE) for f in ("left", "right")}
        outside = {f: where.get(f+"-foot") in _OUTSIDE for f in ("left", "right")}
        rows.append((pose, "pelvis" in where and where["pelvis"] != "ground", inside, outside))
    for i, (pose, seated, inside, _) in enumerate(rows):
        if not (seated and all(inside.values()) and "pelvis" in pose):
            continue
        high = pose["pelvis"][1] > .8 and not all("floor" in str(_sets(pose).get(f+"-foot")) for f in ("left", "right"))
        if high or _STRADDLE.search(" ".join(str(v) for v in _sets(pose).values())):
            continue  # A leg swings over a saddle, so the far one is free first.
        for way in (-1, 1):
            # Walk away from the fully seated pose, back in time for getting in and forward for getting out.
            track = rows[i+way::way]
            if not track or track[0][1] and all(track[0][2].values()):
                continue
            # Both feet can be down while the hips still sit. The side shows once the body stands clear of the seat.
            end = next((r for r in track if not r[1] and all(r[3].values()) and "pelvis" in r[0]
                        and math.dist(r[0]["pelvis"][::2], pose["pelvis"][::2]) >= .3), None)
            if end is None:
                continue
            yaw = math.radians(pose.get("yawDegrees", 0))
            dx, dz = end[0]["pelvis"][0]-pose["pelvis"][0], end[0]["pelvis"][2]-pose["pelvis"][2]
            left, front = dx*math.cos(yaw)-dz*math.sin(yaw), dx*math.sin(yaw)+dz*math.cos(yaw)
            if abs(left) < .3 or abs(left) < abs(front):
                continue
            door = "left" if left > 0 else "right"
            other = "right" if door == "left" else "left"
            # Going out the door-side foot is down first. Coming in it is the last one still on the ground.
            lone = next((r for r in track[:track.index(end)] if r[3][door] != r[3][other]), None)
            if lone and lone[3][other]:
                found.append(dict(
                    kind="wrong_leg_first", between=[lone[0]["name"], pose["name"]], frames=[lone[0]["frame"], pose["frame"]],
                    must=True, suggestedFrame=None,
                    why=f"The seat is {'left' if way > 0 else 'entered'} over the {door} side, but the {other} leg goes "
                        f"{'out first' if way > 0 else 'in last'}. It would cross the {door} one.",
                    do=f"{'Out: the '+door+' foot first, then the '+other if way > 0 else 'In: the '+other+' foot first, then the '+door}."))
    return found


_LOW = re.compile(r"蹲|屈|弯|沉|低|蓄|俯|马步|弓步|刹|缓冲|后坐|潜行|前倾|跨步|crouch|squat|bend|bent|low|lunge|duck|brake|brac|crawl|sneak", re.I)


def _half_squat(poses, scale=1., ground=0.):
    """Upright poses a few centimetres low. 0.95 m bends both knees by 43 degrees, a relaxed stand by 5 to 18."""
    feet = {"left-foot@ground", "right-foot@ground", "left-foot", "right-foot"}
    rows = [p for p in poses if p["support"] and set(p["support"]) <= feet and len(p["support"]) == 2 and "pelvis" in p
            and .9 <= round((p["pelvis"][1]-ground)/scale, 9) < .965
            and p.get("move") not in ("walk", "run") and not _LOW.search(p["name"])]
    if len(rows) < 2:
        return []
    return [dict(kind="half_squat", between=None, frames=[p["frame"] for p in rows][:8], must=False, suggestedFrame=None,
                 why=f"{len(rows)} upright poses have the pelvis at {min(p['pelvis'][1] for p in rows)-ground:.2f} to "
                     f"{max(p['pelvis'][1] for p in rows)-ground:.2f} m above ground. At {scale*.95:.2f} m the knees bend by 43 degrees, so the person never "
                     "stands up.",
                 do="Use 1.008 times the body size for a stand, 0.97 at the widest point of a step. Lower only "
                    "where the knees are meant to bend, and say so in the pose name.")]


def _footsteps(args, poses):
    """A walk planned one footstep per pose. Agents then place every foot by hand and leave `move` out."""
    found, i, size = [], 0, args.get("characterScale", 1.)
    while i < len(poses):
        j = i
        while j+1 < len(poses) and poses[j].get("move") == "walk" and poses[j+1]["frame"]-poses[j]["frame"] <= 20:
            j += 1
        a, b = poses[i], poses[j]
        # Poses on both feet are places on the way, not steps. Stairs and marching on the spot need their poses.
        feet = [t for p in poses[i:j+1] for t in p["support"] if "-foot" in t]
        goes = ("pelvis" in a and "pelvis" in b and math.dist(a["pelvis"][::2], b["pelvis"][::2]) > .8*size
                and abs(a["pelvis"][1]-b["pelvis"][1]) < .1*size)
        if (j-i >= 4 and goes and all(t.partition("@")[2] in ("", "ground") for t in feet)
                and 2*sum(len(_supports(p) & {"left-foot", "right-foot"}) == 1 for p in poses[i:j+1]) >= j-i):
            found.append(dict(
                kind="walk_by_pose", between=[a["name"], b["name"]], frames=[a["frame"], b["frame"]], must=False, suggestedFrame=None,
                why=f"The {j-i+1} poses in frames {a['frame']} to {b['frame']} go through one walk step by step. move=walk places the steps, lifts the "
                    "heels and swings the free arms by itself.",
                do=f"Keep '{a['name']}' with move=walk and '{b['name']}', drop the poses between them unless the path bends, the body "
                   "stops or a hand does something there. In motion_keyframe keep move=walk and give no feet for it."))
        i = max(j, i+1)
    return found


_PUSH = re.compile(r"蹬|伸直|伸展|踮|push|extend|straighten|tiptoe", re.I)
_SINK = re.compile(r"缓冲|下沉|吸收|蹲|absorb|sink|crouch", re.I)


def _jumps(args, poses):
    """Jumps off both feet without the poses that make them spring: a crouch, a straight take-off, sinking after the landing."""
    found, size, done, feet = [], args.get("characterScale", 1.), -1, {"left-foot", "right-foot"}
    if "base" in args:
        return found
    high = lambda p: p["pelvis"][1]-args.get("groundMetres", 0.) if "pelvis" in p else None  # noqa: E731
    for i, pose in enumerate(poses):
        window = next((f for f in _flights(args) if pose["frame"] <= f["startFrame"]
                       and (i+1 == len(poses) or f["startFrame"] < poses[i+1]["frame"])), None)
        if i < done or _supports(pose) != feet or not (window or pose.get("move") == "jump"):
            continue
        # The landing is the first pose that something carries again. Nobody lands on the hands or the back from a jump.
        j = next((k for k in range(i+1, len(poses)) if poses[k]["support"]), None)
        if j is None or not _supports(poses[j]) <= feet:
            continue
        done, land = j, poses[j]
        air = window["endFrame"]-window["startFrame"] if window else land["frame"]-pose["frame"]
        # Eight frames rise 0.09 m. Shorter ones are hops, a small body needs less time. A run-up or a push from outside does what the crouch would do.
        if air < 8*max(size, 0)**.5 or any(p.get("move") in ("run", "slide", "fall", "ride") for p in poses[max(0, i-1):i+1]):
            continue
        before = [p for p in poses[:i+1] if pose["frame"]-p["frame"] <= 45]
        while any(not p["support"] for p in before):
            before.pop(0)
        after = [p for p in poses[j+1:] if p["frame"]-land["frame"] <= 20 and p["support"]]
        missing, top = [], high(pose)
        heights = [y for y in map(high, before) if y is not None]
        told = lambda rows, role, words: any(p.get("role") == role or words.search(p["name"]) for p in rows)  # noqa: E731
        low = min(heights, default=None)
        if not (told(before, "anticipation", _LOW) or heights and (max(heights)-low >= .1*size or low <= .85*size)):
            missing.append("a crouch before it")
        if not ((top >= .95*size or top-low >= .12*size) if top is not None else not _LOW.search(pose["name"]) or _PUSH.search(pose["name"])):
            missing.append("a take-off with straight legs")
        sinks = told(after, "settle", _SINK) or high(land) is not None and any(
            high(p) is not None and high(p) <= high(land)-.04*size for p in after)
        if not sinks and land.get("move") != "run":
            missing.append("sinking into the knees after the landing")
        if missing:
            free = not any("-hand@" in text for p in (*before, land) for text in p.get("contacts", ()))
            found.append(dict(
                kind="stiff_jump", between=[pose["name"], land["name"]], frames=[pose["frame"], land["frame"]], must=False,
                suggestedFrame=None, why=f"This jump has no pose for {', '.join(missing)}. It will pass and look stiff.",
                do=f"Plan a crouch about 7 frames before the take-off (pelvis {.7*size:.2f} m above the floor, torso "
                   f"forward{', hands behind' if free else ''}), the "
                   f"take-off on the toes (pelvis {1.05*size:.2f} m{', hands up in front' if free else ''}) and the deepest bend 6 frames after the "
                   f"landing ({.73*size:.2f} m). See recipe jump-vertical-land and guide topic burst."))
    return found


EVEN_SPREAD = .25  # of the gaps between poses; recipes acted out for real have .26 or more


def _even(args, poses):
    """Poses at equal distances play like a demonstration of steps. Walking and loops are even by nature."""
    gaps = [b["frame"]-a["frame"] for a, b in zip(poses, poses[1:])]
    if len(gaps) < 5 or {"loop", "locomotion"} & set(args.get("types", ())):
        return []
    if sum(p.get("move") in ("walk", "run") for p in poses)*2 > len(gaps):
        return []
    mean = sum(gaps)/len(gaps)
    if math.sqrt(sum((g-mean)**2 for g in gaps)/len(gaps))/mean >= EVEN_SPREAD:
        return []
    return [dict(kind="even_timing", between=None, frames=None, must=False, suggestedFrame=None,
                 why=f"The poses are almost equally far apart ({min(gaps)} to {max(gaps)} frames), so every part takes as long "
                     "as the next.",
                 do="Keep the total. Give the decisive moves 5 to 9 frames (pull, push off, drop, hit, let go), and looking, "
                    "gathering and settling 14 to 24.")]


def _types(args, poses):
    """Beats that a type cannot do without."""
    roles, found = {p.get("role") for p in poses}, []

    def need(kind, role, words, do):
        if role not in roles and not any(re.search(words, p["name"], re.I) for p in poses):
            found.append(dict(kind=kind, between=None, frames=None, must=True, suggestedFrame=None,
                              why=f"No pose has role={role}.", do=do+f" If one of the poses already does this, write role={role} on it."))
    types = args.get("types", ())
    if "burst" in types:
        need("missing_anticipation", "anticipation", r"\bwind(s|ing)?\b|\bwind-?up|anticip|\bcoil(s|ed|ing)?\b|\bload(s|ed|ing)?\b|蓄|预备|后摆|举起", "Add the wind-up, opposite to the strike.")
        need("missing_peak", "peak", r"peak|impact|\bhit|strike|\bcut|thrust|extend|击中|命中|最远|砸|刺|劈|打到", "Add the pose of greatest extension or impact.")
        need("missing_settle", "settle", r"settl|absorb|recover|\bfollow(s|ing)?[- ]?through|收[势住力稳回招刀剑拳腿脚尾拢]|回收|缓冲|站稳|落定", "Add where the force is absorbed.")
    rows = [row for key in ("contacts", "objects") for row in (args.get(key) if isinstance(args.get(key), list) else ()) if isinstance(row, dict)]
    things = {row.get("name") for row in rows if row.get("name")}
    touched = any(isinstance(p.get(hand), dict) and p[hand].get("space") in things for p in poses for hand in ("leftHand", "rightHand"))
    if "interaction" in types and not touched and not any(row.get("object") or row.get("held") for row in rows) and not any(
            p.get("contacts") or any("@" in s and not s.endswith("@ground") for s in p["support"]) for p in poses):
        found.append(dict(kind="missing_contact", between=None, frames=None, must=True, suggestedFrame=None,
                          why="An interaction has no contact with an object.",
                          do="Name it in support, for example right-hand@door or pelvis@seat. In motion_keyframe a hand on a thing "
                             "that moves by itself, such as a door, also gets a window in contacts. A thing that the hand carries gets "
                             "held in objects instead."))
    if "loop" in types and len(poses) > 1 and _sets(poses[0]) != _sets(poses[-1]):
        found.append(dict(kind="open_loop", between=[poses[-1]["name"], poses[0]["name"]], frames=None, must=True,
                          suggestedFrame=None, why="First and last pose do not stand on the same supports.",
                          do="Make the last pose lead into the first one."))
    return found


def _method(args, poses, gaps, models=True):
    """Which tools. A clip that serves as base moves by itself, and between does not go with it."""
    made = _tools(args, poses, gaps, models)
    return dict(made, steps=[step for step in made["steps"] if step is not DRAWN]) if "base" in args else made


def _tools(args, poses, gaps, models=True):
    """models: is a text model there at all?"""
    objects = sorted({place for p in poses for place in _sets(p).values() if place != "ground"})
    steps = {p.get("move") for p in poses} & {"walk", "run", "turn", "jump"}
    if "kits" in args or not models:
        why = "The places of a kit are exact, and a text model would take the hands and feet off them." if "kits" in args else (
              ("Exact places matter: " + ", ".join(objects) + ". " if objects else "") + "No text model is installed here, so key poses make the whole motion.")
        return dict(use="keys", objects=objects, why=why,
                    steps=["motion_keyframe with these poses", "after a pass, edits in result.keys.interaction are optional", "kimodo_review with views or problems"]
                    + (["motion_fit takes the finished performance to other kits"] if "kits" in args else []))
    if objects:
        return dict(use="hybrid", objects=objects, why="Exact places matter: " + ", ".join(objects) + ".", **_pinned(args, poses),
                    steps=["motion_keyframe with these poses: first with draft true for a look, then the take, until it passes",
                           DRAWN,
                           "kimodo_review with views or problems of that last take",
                           f"optional manual alternative to between: kimodo_generate with result.keys.fewerPins and one short sentence per part. {motion_pins.SAY} "
                           "Then motion_keyframe again with the chosen clip as base: key hands, feet and the trunk where they left their places"])
    if len(poses) <= 2 and not gaps or steps and len(poses) <= 3:
        return dict(use="text", objects=[], why="An ordinary whole-body action. Text generation does this well.",
                    steps=["search the library first", "kimodo_generate, one short sentence per part"])
    return dict(use="keys", objects=[], why="The order of several poses matters.", **_pinned(args, poses),
                steps=["motion_keyframe with these poses: first with draft true for a look, then the take, until it passes", DRAWN, "kimodo_review with views or problems of that last take"])


DRAWN = ("optional after passing, repeat with between {\"text\":\"what the person does, in English\"}: a model draws the way between the poses, "
         "which alone looks stiff, and hands, feet and things keep their places")


def _pinned(args, poses):
    """Which of these poses to pin if a model fills in the rest. Where the action is fast nobody has measured yet, so it is guessed from the plan: a blow, a flight,
    a run, or a hand or foot that goes far or hips that turn far in little time."""
    frames = [p["frame"] for p in poses]
    if len(frames) < 3 or frames[-1]-frames[0] < 30:
        return {}
    fast = [(f["startFrame"], f["endFrame"]) for f in _flights(args)]
    for i, (a, b) in enumerate(zip(poses, poses[1:])):
        span, limbs = b["frame"]-a["frame"], ("leftHand", "rightHand", "leftFoot", "rightFoot")
        places = [(_numbers(x.get("position") if isinstance(x, dict) else x), _numbers(y.get("position") if isinstance(y, dict) else y)) for x, y in (
            (a.get(key), b.get(key)) for key in limbs) if (x or {}).get("space", "world") == (y or {}).get("space", "world")] if span else []
        way = [pose.get("yawDegrees") for pose in (a, b)]
        quick = any(x and y and math.dist(x, y)*FPS/span > motion_pins.PACE for x, y in places) or span and None not in way and abs(way[1]-way[0])*FPS/span > motion_pins.SPIN
        if quick or not a["support"] or a.get("move") in ("jump", "fall", "run") or "hit" in b:
            fast.append((a["frame"], b["frame"]))
    keep = [b["frame"] for a, b in zip(poses, poses[1:]) if _sets(a) != _sets(b)]
    chosen = motion_pins.spread(frames, fast, keep)
    return dict(pins=dict(frames=chosen, of=len(frames), everyFrames=dict(ordinary=list(motion_pins.ORDINARY), fast=list(motion_pins.FAST)),
                          note="An estimate from this plan. result.keys.fewerPins of the solved take is measured."))


def _scene(args):
    """Physical facts shared by short tips and the planner's reading list."""
    def rows(key):
        return [row for row in args[key] if isinstance(row, dict)] if isinstance(args.get(key), list) else []

    props = rows("objects")
    places = {str(o.get("name", "")) for o in props} | {str(c.get("object", "")) for c in rows("contacts")}
    places.update(t.partition("@")[2] for t in args.get("support", ()))
    if args.get("kits"):
        import motion_kits
        places.update(motion_kits.PRESETS.get(str(k.get("preset")), {}).get("kind") for k in rows("kits"))
    if any(o.get("kind") == "slider" for o in props):
        places.add("slider")
    return places - {"", None, "ground"}, any(o.get("held") for o in props)


def _read(args, poses, method, gaps=()):
    """At most three guide topics. Scene facts take priority over words in the action."""
    types = args.get("types", ())
    places, held = _scene(args)
    places.update(method["objects"])
    wanted = ["vehicle"] if places & _VEHICLE else []
    wanted += [t for k, t in (("tempo", "music"), ("speech", "speech")) if k in args]
    if "kits" in args:
        wanted.append("kits")
    if places & {"drawer", "slider"}:
        wanted.append("props")
    if places & {"chair", "bed", "cabinet", "stool", "sofa"} or ("door" in places and not places & _VEHICLE):
        wanted.append("home-sense")
    if (places & {"ladder", "stairs", "motorbike"} or any(re.fullmatch(r"(?:rung|step|tread)-?\d*", name) for name in places)
            or any(g["kind"] == "height_jump" for g in gaps)):
        wanted.append("terrain-sense")
    if held or places & {"tray", "box", "crate"}:
        wanted.append("load-sense")
    wanted += [t for t in ("burst", "multi") if t in types or t == "burst" and any(g["kind"] == "stiff_jump" for g in gaps)]
    if any("hit" in p for p in poses):
        wanted.append("impact-sense")
    if "multi" in types:
        wanted.append("social-sense")
    if method["use"] != "text":
        wanted.append("keyframing")
    if method["objects"] or args.get("contacts"):
        wanted.append("contact")
    wanted += [t for pattern, t in ((_MUSIC, "music"), (_VOICE, "speech")) if pattern.search(args.get("action", ""))]
    wanted += ["everyday"] if "everyday" in types or method["use"] == "text" else []
    return list(dict.fromkeys(wanted + ["common-sense", "natural", "timing"]))[:3]


def _advice(args):
    places, held = _scene(args)
    tips = [("common-sense", "end-first")]
    if places & {"drawer", "slider"}:
        tips.append(("props", "material-feedback"))
    if "ladder" in places:
        tips.append(("terrain-sense", "number-the-places"))
    if places & _VEHICLE:
        tips.append(("vehicle", "plan-car-and-side"))
    if held:
        tips.append(("common-sense", "held-follows-hand"))
    if args.get("contacts") or args.get("support"):
        tips.append(("contact", "pin-then-move-body"))
    if "frames" in args:
        tips.append(("keyframing", "keys-on-events"))
    result = []
    for topic, name in tips[:3]:
        entries = guide(dict(topics=[topic]))["topics"][0]["entries"]
        result.append(dict(topic=topic, id=name, do=next(e["do"] for e in entries if e["id"] == name)))
    return result


def _fit_actions(result):
    """Keep action replies within the 24,000 characters shown to the caller."""
    def too_long():
        return len(json.dumps(result, ensure_ascii=False)) > 24000

    if "examples" in result and too_long():
        shortcuts = {k: v["shortRequest"] for k, v in result["examples"].items() if "shortRequest" in v}
        if shortcuts:
            result["shortRequests"] = shortcuts
        result["exampleRefs"] = list(result.pop("examples"))
        result["use"] += " Pass each ID in exampleRefs separately as motion_guide's `example`."
    while result.get("topics") and too_long():
        result.setdefault("notAnsweredTopics", []).insert(0, result["topics"].pop()["topic"])
    if "notAnswered" in result and too_long():
        result["notAnsweredCount"] = len(result.pop("notAnswered"))
        result["use"] += " Ask again for actions after the first two."
    return result


def guide(args):
    """Short craft knowledge shipped with the engine. Starting points, not rules that override the request."""
    result = dict(schema="ruyi.motion.guide.v1", readOnly=True)
    if "kit" in args:
        import motion_kit
        result.update(motion_kit.guide(args["kit"]))
        if not args.keys() & {"topics", "actions", "example"}:
            return result
    if "example" in args:
        from motion_recipes import example, examples
        if args["example"] == "list":
            return dict(result, examples=examples())
        return dict(result, example=example(args["example"]))
    if "actions" in args:
        from motion_recipes import find, index, nearest
        found = [find(text) for text in args["actions"][:2]]
        rows = [row for matches in found for row in matches]
        tips = []
        if not all(found):
            result["available"] = index()
            tips.append("Match in/out, up/down, push/pull. Poses via actions=[id], * via example=id. Else see motion_plan.read.")
        result["recipes"] = list({r["id"]: r for r in rows if "poses" in r}.values())
        if result["recipes"]:
            tips.append("Pass the `example` field to motion_guide or adapt the poses.")
            if near := {r["id"]: nearest(r["id"]) for r in result["recipes"] if nearest(r["id"])}:
                result["nearestExample"] = near
                tips.append("nearestExample is another action, for how its request is built.")
        if rows:
            tips.append("Check poses and timing with motion_plan.")
        result["use"] = " ".join(tips)
        if whole := {r["id"]: r for r in rows if "request" in r}:
            result["examples"] = whole
        result["advice"] = _advice(args)
        if args["actions"][2:]:
            result["notAnswered"] = args["actions"][2:]
        if "topics" in args:
            more = guide(dict(topics=args["topics"]))
            result["topics"] = more["topics"]
            if "notAnswered" in more:
                result["notAnsweredTopics"] = more["notAnswered"]
        return _fit_actions(result)
    try:
        rows = {t: json.loads((GUIDE / (t+".json")).read_text("utf8")) for t in args.get("topics", TOPICS)[:3 if "topics" in args else None]}
    except OSError:
        raise ValueError("A guide file is missing from this installation. Reinstall the engine.") from None
    if "topics" in args:
        rest = args["topics"][3:]
        return dict(result, topics=list(rows.values()),
                    **(dict(notAnswered=rest, use="Read these first. Ask again for the rest if you still need them.") if rest else {}))
    return dict(result, topics=[dict(topic=t, title=d["title"], when=d["when"]) for t, d in rows.items()])


def _placed(args):
    """The poses with numbers where they name places of a kit. The answer still gives them back as they were written."""
    if "kits" not in args:
        return args["poses"]
    import motion_kit
    # The planner resolves kit places too. Check the full contract here without publishing it twice.
    motion_kit._held_to(motion_kit.KITS, args["kits"], "kits")
    plain = {row["frame"]: row for row in motion_kit.poses(args, motion_kit.Scene(args))[0]}
    return [dict(row, **{key: plain[row["frame"]][key] for key in ("pelvis", "leftFoot", "rightFoot") if key in row and key in plain[row["frame"]]})
            for row in args["poses"]]


def needs_support(poses):
    """Whether the planner requires an explicit support list for each input pose."""
    automatic = False
    for pose in poses:
        automatic = automatic or pose.get("way") == "auto"
        yield not automatic and "way" not in pose


def _standing(pose, ground):
    feet = []
    for side in ("left", "right"):
        foot = pose.get(side+"Foot", {})
        if not isinstance(foot, dict) or foot.get("space", "world") != "world" or not _numbers(foot.get("position")):
            return
        y = foot["position"][1]
        if y < ground or foot.get("pitchDegrees"):
            return
        if y == ground:
            feet.append(side+"-foot@ground")
    if feet:
        return feet


def plan(args, models=True):
    """Deterministic advice. An empty list means complete enough to block out, never that it will look good. models: is a text model installed?"""
    args = positions(args)
    given, asked = [], list(args["poses"])
    automatic = any(pose.get("way") == "auto" for pose in asked)
    missing, inferred = [], []
    for i, (pose, manual) in enumerate(zip(asked, needs_support(asked))):
        defaults = {"name": f"pose {i+1}"}
        if not manual:
            # The engine finds the body for it, so the plan asks for no more than what is wanted.
            defaults["support"] = ["left-foot@ground", "right-foot@ground"]
        elif "support" not in pose and type(args.get("groundMetres", 0.)) in (int, float):
            if feet := _standing(pose, args.get("groundMetres", 0.)):
                asked[i] = pose = dict(pose, support=feet)
                inferred.append(i)
        given.append({**defaults, **pose})
        for key in ("frame", "support"):
            if key not in given[-1]:
                at = f" (frame {pose['frame']})" if "frame" in pose else ""
                missing.append(f"poses[{i}].{key}{at}")
    if missing:
        more = f" and {len(missing)-1} more are" if len(missing) > 1 else " is"
        raise ValueError(f"{missing[0]}{more} missing, so give each manual pose a frame and what carries its weight, "
                         'for example "support":["left-foot@ground","right-foot@ground"] when standing, with "pelvis@seat" when seated, [] only in flight.')
    args = dict(args, poses=given)
    poses = [_plain(p) for p in _placed(args)]
    args = dict(args, poses=poses)
    validate(args)
    scale, ground = args.get("characterScale", 1.), args.get("groundMetres", 0.)
    faults = []
    if type(scale) not in (int, float) or not .4 <= scale <= 2.5:
        faults.append("Use a characterScale between 0.4 and 2.5.")
    if type(ground) not in (int, float) or not -1000 <= ground <= 1000:
        faults.append("Use a groundMetres between -1000 and 1000.")
    if faults:
        raise ValueError("\n".join(faults))
    gaps = [row for i, (a, b) in enumerate(zip(poses, poses[1:])) for row in _pair(
        a, b, i+2 < len(poses) and _onward(b, poses[i+2]), any(
            f["startFrame"] < b["frame"] and a["frame"] < f["endFrame"] for f in _flights(args)), "base" in args, lambda part, i=i: _lead(poses, i+1, part))]
    gaps += _stuck(poses, scale, ground)+_said_not_done(poses)+_wrong_side(poses)+_seat_legs(poses)+_footsteps(args, poses)
    gaps += _types(args, poses)+_jumps(args, poses)+([] if "tempo" in args or "speech" in args else _even(args, poses))
    gaps += _half_squat(poses, scale, ground)
    if len(poses) == 1 and args.get("types") != ["additive"]:
        gaps.append(dict(kind="single_pose", between=None, frames=None, must=True, suggestedFrame=None,
                         why="One pose is not an action.", do="Plan start, the poses in between, and end."))
    from motion_recipes import find
    known = []
    for row in find(args.get("action", "")):
        request = row.get("request", row)
        frames = request.get("frames") or motion_timeline.expand(request)["poses"][-1]["frame"]+1
        known.append(dict(id=row["id"], title=row["title"], frames=frames))
    span = args.get("frames", poses[-1]["frame"]+1)
    if known and span < known[0]["frames"]*SHORT_SHARE:
        gaps.append(dict(kind="short_time", between=None, frames=None, must=False, suggestedFrame=None,
                         why=f"{span/FPS:.1f} s in total. People take about {known[0]['frames']/FPS:.1f} s for: {known[0]['title']}.",
                         do="Give the slow parts their time, or say that it is hurried on purpose."))
    must = sum(row["must"] for row in gaps)
    method, holds = _method(args, poses, gaps, models), _windows(poses)
    from motion_grip_layout import advice
    from motion_scene_layout import advice as structure
    seats = structure(dict(args, poses=asked))
    walks = any(p.get("move") in ("walk", "turn") for p in poses)
    return dict(**({"readAs": [f"Read support from feet on the ground in {len(inferred)} manual poses."]} if inferred else {}),
                schema=VERSION, readOnly=True, ready=not must, missing=must, gaps=gaps[:24], gapCount=len(gaps),
                recipes=known, **({} if known else dict(recipeHint='Timing: no recipe chosen. Browse motion_guide {"example":"list"} for complete requests or {"actions":["index"]} for recipes.')),
                method=method, **advice(args, asked), **({"sceneNotes": seats} if seats else {}),
                read=_read(args, poses, method, gaps), accept={t: ACCEPT[t] for t in args.get("types", ())},
                poses=[_authored(p) for p in asked], **({"contacts": holds} if holds else {}),
                next=("Add the missing poses and call motion_plan again before making anything." if must else
                      "Take `poses` and call motion_keyframe. way auto finds pelvis, spine and feet, so leave them out. " if automatic else
                      ("If one hand reaches, takes or puts down, write way auto in the first pose and leave out pelvis, spine and feet: the engine finds them. Else take "
                       if "base" not in args and any(key in pose for pose in given for key in ("leftHand", "rightHand")) else "Take ")+"`poses`, fill in spine, head, hands and feet where they are missing and call motion_keyframe. "
                      "`contacts` are the windows in which a hand stays on an object: pass those whose object you give "
                      "in `objects`."+(" Keep `move`: motion_keyframe places the footsteps of walk and turn and swings the free arms, "
                                       "so those poses need no feet." if walks else "")))
