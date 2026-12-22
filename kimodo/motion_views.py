"""What kimodo_review may be asked to show in still pictures. Standard library only, for admission."""
NAMES = ("front", "side", "back", "top", "follow", "opening", "inside", "section", "left-hand", "right-hand", "left-foot", "right-foot", "head")
TARGETS = ("left-hand", "right-hand", "left-foot", "right-foot", "pelvis", "head", "chest", "left-knee", "right-knee", "left-elbow", "right-elbow")
MAX_VIEWS, MAX_FRAMES, MAX_CELLS = 6, 16, 36


def _number(low, high, **more):
    return dict(type="number", minimum=low, maximum=high, **more)


_XYZ = dict(type="array", minItems=3, maxItems=3, items=_number(-1000, 1000))
VIEWS = dict(type="array", minItems=1, maxItems=MAX_VIEWS, description=(
    "Still pictures instead of a film: one row per view, one column per frame, all on views.png. For an NPZ of a human skeleton. Asks for up to 36 pictures, "
    "fewer are larger: 2 views of 6 frames read well. front (three quarters), side, back, top (with the floor that a door sweeps, +Z is up, +X left), "
    "follow (goes round with the body), opening (from outside through the door or window), inside (from the room or car towards the opening), section (from the side, "
    "everything nearer than the middle of the body cut off: head and roof, thigh and wheel, seat and back), left-hand, right-hand, left-foot, right-foot, head "
    "(close, with the way of that hand or foot over 12 frames before and after). Or a camera of your own."),
    items=dict(anyOf=[dict(type="string", enum=list(NAMES)), dict(
        type="object", additionalProperties=False, properties=dict(
            name=dict(type="string", minLength=1, maxLength=24),
            target=dict(anyOf=[dict(type="string", enum=list(TARGETS)), _XYZ], description="What it looks at: a body part, which it follows, or a point."),
            position=dict(_XYZ, description="Where the camera stands. Or leave it out and orbit with yawDegrees and pitchDegrees."),
            angleDegrees=_number(5, 120, description="How much a camera with a position sees from side to side. Default 50."),
            yawDegrees=_number(-720, 720, description="0 looks at the front of someone who faces +Z, 90 stands at +X. Default 35."),
            pitchDegrees=_number(-89, 90, description="How high it stands. Default 12."), widthMetres=_number(.1, 50, description="What it sees from side to side. Default 1.2."),
            flat=dict(type="boolean", description="No perspective."), cut=dict(type="boolean", description="Cut off everything nearer than the target.")))]))
PROBLEMS = dict(type="boolean", description="true: problems.png shows the frames that the checks complain about, the worst first, each from the side that shows it best, "
                "with a ring at the place and one line below. Alone or beside views.")
FILM = dict(type="boolean", description="With views or problems: true also makes the film. Without them there is always a film.")


CATEGORIES = ("clearance", "selfClipping", "grip", "parts", "effort", "support", "joints", "flow", "eyes")


def _bare(schema):
    """A schema without its sentences: whoever needs them reads them where the same thing is written first."""
    if isinstance(schema, dict):
        return {key: {name: _bare(row) for name, row in value.items()} if key == "properties" else _bare(value) for key, value in schema.items() if key != "description"}
    return [_bare(row) for row in schema] if isinstance(schema, list) else schema


def _interaction():
    """The option of motion_analyze. Its scene is written like the one of motion_keyframe."""
    from motion_keys import PROPERTIES
    return dict(type="object", additionalProperties=False, description=(
        "Judge the take as an animator would: {} is enough for a key-pose job and for what was joined or looped from some, which bring their things along. Gives a score per category (clearance, "
        "selfClipping, grip, parts, effort, support, joints, flow, eyes), the worst three findings with the numbers and what to write, and the next ones. 30 fps, human skeleton. Never fails a take."),
        properties=dict(all=dict(type="boolean", description="Every finding with its fix instead of the worst."), category=dict(type="string", enum=list(CATEGORIES), description="With all: only these."),
                        scene=dict(type="object", additionalProperties=False, description="What stands around a take that brings no scene, or replaces things of the same name. Written as in motion_keyframe.",
                                   properties=dict({key: _bare(PROPERTIES[key]) for key in ("objects", "obstacles", "contacts", "groundMetres", "characterScale")}, supports=dict(
                                       type="array", minItems=1, maxItems=64, items=dict(type="object", additionalProperties=False, required=["frame", "support"], properties=dict(
                                           frame=dict(type="integer", minimum=0, maximum=9599), support=dict(type="array", maxItems=5, items=dict(type="string", maxLength=52)))),
                                       description="What carries the body from a frame on, e.g. {frame: 40, support: [pelvis@seat]}.")))))


INTERACTION = _interaction()


def check_scene(scene, known=()):
    """Hold interaction.scene to the rules of motion_keyframe. known are the things that the take brings along itself."""
    import motion_keys
    for i, row in enumerate(scene.get("objects", ())):
        if "drive" in row:
            raise ValueError(f"interaction.scene.objects[{i}].drive works out how a hand will move {row['name']!r}. In a finished take it has moved already: write where it was in keys")
    own = {row["name"] for row in scene.get("objects", ())}
    others = [dict(name=name, keys=[dict(frame=0, position=[0., 0., 0.])]) for name in known if name not in own]
    try:
        # The boxes of things that are held are looked at where these things are, which is not known here.
        motion_keys.validate(dict({k: scene[k] for k in ("contacts", "groundMetres", "characterScale") if k in scene}, poses=[dict(frame=0)], objects=[*scene.get("objects", ()), *others],
                                  obstacles=[box for box in scene.get("obstacles", ()) if not any(row["name"] == box.get("object") and "held" in row for row in scene.get("objects", ()))]), 9600)
        import motion_readback
        motion_readback.validate(scene.get("obstacles", ()), own | set(known))
    except ValueError as error:
        raise ValueError(f"interaction.scene.{error}") from None


def stills(args):
    return bool(args.get("views") or args.get("problems"))


def validate(args, suffix):
    if args.get("viewOnly"):
        if extra := sorted(args.keys()-{"source", "sourceFps", "others", "viewOnly"}):
            raise ValueError(f"viewOnly makes view.json and nothing else, so {', '.join(extra)} would have no effect. Leave viewOnly out for pictures or a film")
        return
    if not stills(args):
        if args.get("film") is False:
            raise ValueError("film is false and there are no views or problems, so nothing would be made. Name views, for example [\"opening\", \"left-hand\"]")
        return
    if suffix != ".npz":
        raise ValueError("views and problems need a motion.npz, because they show the skin and the things of a take. For a video leave them out")
    for i, view in enumerate(args.get("views", ())):
        if isinstance(view, dict) and "position" in view and ("target" not in view or {"yawDegrees", "pitchDegrees", "widthMetres"} & view.keys()):
            raise ValueError(f"views[{i}] with a position needs a target, and angleDegrees instead of yawDegrees, pitchDegrees and widthMetres")
    count = len(args.get("views", ()))*len(args.get("frames", range(DEFAULT)))
    if count > MAX_CELLS:
        raise ValueError(f"{len(args['views'])} views of {len(args.get('frames', range(DEFAULT)))} frames are {count} pictures, at most {MAX_CELLS} fit. "
                         "Take fewer frames, or ask twice.")


DEFAULT = 6                                    # frames of a sheet of views when none are named


def check_frames(args, count):
    """Frames of still pictures count in the whole clip. The one after the last is a slip, not a mistake."""
    if count is None or "frames" not in args:
        return
    args["frames"] = sorted({count-1 if count <= n <= count+5 else n for n in args["frames"]})
    if args["frames"][-1] >= count:
        raise ValueError(f"Frame {args['frames'][-1]} is not in the clip, which has frames 0 to {count-1}.")
