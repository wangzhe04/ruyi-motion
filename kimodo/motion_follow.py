"""A filmed person on the engine's own skeleton: readings of a video in, a take, its camera and a list of frames to look at out."""
import json

import motion_film
import motion_rules

SCHEMA_ID = "ruyi.motion.follow.v1"
DRAWN = "ruyi.motion.drawn.v1"                # drawn.npz, read by the pictures command of motion-reference
READINGS = "ruyi.motion.readings.v1"
MAX_FRAMES, MAX_SHOTS, MIN_FRAMES = 3600, 64, 3
MAX_CELLS = 320                               # of the outline along one side
MAX_NUMBERS, MAX_OUTLINE = 25_000_000, 400_000_000  # a file of a few kilobytes can ask for gigabytes
STARTS = ("earlier answer", "usual pose", "limbs first", "another camera")
DRAFT = .4                                    # share of the rounds that a draft takes
MAX_MINUTES = 60                              # of one job, estimated
# What solve does at full effort, as rounds over all frames and searches over all pictures: the first start from nothing or from an
# earlier answer, every further start, and the end with the hands. Then the seconds of a round and of a search on one core, and
# what each frame or picture adds. Measured with 30 to 1200 frames.
COST_FIRST, COST_EARLIER, COST_MORE, COST_END = (3250, 2), (1700, 1), (3370, 3), (3000, .65)
COST_ROUND, COST_SEARCH = (.0125, .00005), (1.5, .185)
LIMBS = ("left-arm", "right-arm", "left-leg", "right-leg")
MORE_ROWS = 6                                 # hints about the film itself, after the 24 places to look at
limit = motion_rules.film
POINTS = ("nose", *(side+name for side in ("left", "right") for name in (
    "Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle", "Heel", "Toe")))
CAMERA = ("focalPixels", "pitch", "roll", "height", "distance")
LEAP, SWING = .5, 30.                         # metres and degrees that a camera moves in a frame at most. Beyond it is a cut
WIDEST = 5, 170                               # degrees of an angle of view. Radians lie below: 170 degrees are 2.97
STEEPEST = 80.                                # degrees up or down. Straight up or down nothing says which way a camera faces


def _number(low, high, description=None, kind="number"):
    return dict(type=kind, minimum=low, maximum=high, **({"description": description} if description else {}))


def _enum(*values, description=None):
    return dict(type="string", enum=list(values), **({"description": description} if description else {}))


FILE = dict(type="string", minLength=1, maxLength=512)
# What each kind of note needs, besides what it says: a window of frames or one frame, and its own values.
WINDOW = ("startFrame", "endFrame")
NOTES = {
    "facing": ("frame", "pelvis", "chest"), "points": ("frame", "points"), "sides": (*WINDOW, "reading"),
    "hand": (*WINDOW, "side", "place"), "depth": (*WINDOW, "limb", "middle", "end"), "air": (*WINDOW, "side", "height"),
    "stand": (*WINDOW, "side"), "sure": (*WINDOW, "joints"), "ignore": (*WINDOW, "limbs")}
EXTRA = {"sides": ("part",), "stand": ("on",), "ignore": ("as",)}
NOTE = dict(type="object", additionalProperties=False, required=["kind"], properties=dict(
    kind=_enum(*NOTES, description=(
        "facing: the way pelvis and chest face at a frame. points: where joints are in the picture at a frame. sides: left and right "
        "were read right or changed. hand: a hand lies behind-back, on the belt, on the body or on the front-of-body. depth: elbow and "
        "wrist, or knee and ankle, stand before (+) or behind (-) the shoulder or hip. air: a foot is at least this high. stand: a foot "
        "stands still; where it turns flat on the floor, end the note and begin another one after it; where it rolls, say on what it stands. sure: the reading of these joints is right, follow it. ignore: do not follow the reading of these limbs.")),
    frame=_number(0, MAX_FRAMES-1, kind="integer"), startFrame=_number(0, MAX_FRAMES-1, kind="integer"),
    endFrame=_number(1, MAX_FRAMES, "Exclusive", kind="integer"),
    side=_enum("left", "right", "both", description="The person's own left or right"),
    pelvis=_number(-360, 360, "Degrees: 0 faces the camera, 90 the right edge of the picture, 180 away, -90 the left edge"),
    chest=_number(-360, 360, "As pelvis"),
    points=dict(type="object", minProperties=1, additionalProperties=False,
                properties={name: dict(type="array", minItems=2, maxItems=2, items=_number(-10000, 20000)) for name in POINTS},
                description="[x, y] pixels of the picture that was read, y down: after --crop, pixels of the part that was cut out"),
    joints=dict(type="array", minItems=1, maxItems=len(POINTS), uniqueItems=True, items=_enum(*POINTS)),
    part=_enum("arms", "legs", "both", description="Default both"), reading=_enum("right", "changed"),
    on=_enum("whole", "toes", "heel", description="What of the foot stays in its place. Default whole. toes: the heel comes down or leaves; heel: the toes do"),
    place=_enum("behind-back", "belt", "body", "front-of-body"), limb=_enum(*LIMBS),
    limbs=dict(type="array", minItems=1, maxItems=5, uniqueItems=True, items=_enum(*LIMBS, "head")),
    middle=_number(-1, 1, "Metres towards the camera, level with the floor: elbow or knee"),
    end=_number(-1.2, 1.2, "Metres towards the camera: wrist or ankle"), height=_number(.005, 2, "Metres off the floor"),
    why=dict(type="string", maxLength=300, description="What you saw. Kept with the note."),
    **{"as": _enum("standing", description="Only with ignore, for legs that the picture cuts off: the person stands, so fill them in straight. Look first: "
                                           "somebody who sits, squats or kneels would be lifted by half a metre")}))
PROPERTIES = dict(
    source=dict(FILE, description="The film itself, e.g. inbox/film.mp4 (mp4, mov, mkv or webm, up to 128 MiB), or its readings: jobs/<id>/readings.npz of an earlier "
                                  "request, or inbox/readings.npz made by python -m ruyi_motion_reference read"),
    read=dict(type="object", additionalProperties=False, description="Only with a film as source: which part of it to read. Left out, all of it.", properties=dict(
        start=_number(0, 86400, "Seconds of the film at which to begin. Default 0. Frame 0 of the take is there"),
        seconds=_number(.1, motion_film.LONGEST, "How much of it. Default up to the end"),
        cuts=dict(type="array", maxItems=1000, items=_number(0, 86400), description="Seconds at which a new shot begins, counted from the beginning of the film and not from "
                  "start. Left out they are found, [] for none"),
        crop=dict(type="array", minItems=4, maxItems=4, items=_number(0, 16384, kind="integer"), description="[x, y, width, height] in pixels, to read only this part of the "
                  "picture, e.g. around the right person. From then on pixels are those of the part, also in points notes"))),
    previous=dict(FILE, description="jobs/<id>/solution.npz of an earlier motion_follow on the same readings. Shots whose notes or camera "
                                    "are new are fitted again from there, and drafts if effort is final now. The others are taken over."),
    shots=dict(type="array", minItems=1, maxItems=MAX_SHOTS, uniqueItems=True, items=_number(0, MAX_SHOTS-1, kind="integer"),
               description="Fit only these shots, counted from 0. With previous the others are taken over as they are, and notFitted names those "
                           "whose notes or camera are new."),
    cameras=dict(type="array", minItems=1, maxItems=MAX_SHOTS, items=dict(type="object", additionalProperties=False, properties=dict(
        shot=_number(0, MAX_SHOTS-1, "Leave out for every shot that has no row of its own", kind="integer"),
        focalPixels=_number(50, 20000, "Focal length in pixels of the picture"), pitch=_number(-60, 80, "Degrees, above 0 looks up"),
        roll=_number(-45, 45), height=_number(-2, 30, "Metres above the floor"), distance=_number(.3, 100, "Metres to the person"))),
        description="Camera values you are sure of. What is missing is found with the pose."),
    cameraPath=dict(FILE, description="The camera of every frame where it moves and you know how: jobs/<id>/lens.json of a motion_follow of the same film, or a file of the same "
                                      "form, a list with one row per frame: {frame, eye [x, y, z], look [x, y, z], roll, fov}. 30 rows per second counted like the readings, metres, Y up, "
                                      "floor at 0, fov in degrees from the top to the bottom of the picture that was read, roll as in cameras. After a crop look goes through the middle of the part that was read, "
                                      "and fov is that of the part. A shot with a path keeps its place in that world, so a second person of the film with the lens.json of the first one stands in the same room."),
    samePersonAs=dict(type="string", pattern="^[a-fA-F0-9]{6,32}$", description="Only with cameraPath: the id of a job in that room that copied this same person from other readings. Without it a "
                      "second copy of a person is refused, because a reader easily takes the wrong one of two people"),
    proportions=dict(type="object", additionalProperties=False, properties={
        **{k: _number(.6, 1.5) for k in ("leg", "arm", "shoulders", "hips", "neck")},
        "whole": _number(.4, 1.5, "With cameraPath, height relative to the first person. For the first with an external path, relative to the engine's body.")},
        description="The person's size against the engine's body, 1 is the same. Left out, every shot finds its own. The take always has "
                    "the engine's body."),
    notes=dict(type="array", maxItems=400, items=NOTE, description="What you saw in the pictures where the reading is "
               "wrong. Always the whole list: with previous too, a note that is left out no longer counts"),
    starts=dict(_number(1, 3, "Fits from different starts, the best is kept. Default 2, with previous or draft 1", kind="integer")),
    effort=_enum("draft", "final", description="draft takes less than half the time, enough to see which notes are missing. Default final"))
DESCRIPTION = ("Copy a filmed person onto the full 77-joint skeleton. source: the film itself (mp4, mov, mkv, webm) or its readings. CPU, minutes per shot. "
               "Get motion.npz, the film camera of every frame (lens.json) and a report that names the frames worth a look and the notes that settle them. "
               "A film is read first and stays as jobs/<id>/readings.npz, the source of every later round. "
               "Work in rounds: fit, read result.look, look at those pictures, add to the notes, fit again with previous and the whole list of "
               "notes. The progress says how long it takes; other CPU jobs wait meanwhile. Read motion_guide "
               "topic video first. One person at a time: for several people of one film in one room read topic video-people. Poll kimodo_status.")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def sources(args):
    return [args[key] for key in ("source", "previous", "cameraPath") if isinstance(args.get(key), str)]


def validate(args, frames=None):
    """What the schema cannot say, in words a chat model can act on. frames: length of the take, once it is known."""
    if "read" in args:
        _require(motion_film.is_film(args.get("source")), "read says which part of a film to read, and source is no film (mp4, mov, mkv, webm). These readings are made already: "
                 "leave read out. For another part of the film name the film itself as source")
        _require(min(args["read"].get("crop", (0, 0, 16, 16))[2:]) >= 16, "read.crop is [x, y, width, height]: width and height are 16 pixels or more")
    for i, note in enumerate(args.get("notes", ())):
        kind, where = note["kind"], f"notes[{i}] ({note['kind']})"
        missing = [key for key in NOTES[kind] if key not in note]
        _require(not missing, f"{where} needs {', '.join(missing)}")
        strange = sorted(set(note)-{"kind", "why", *NOTES[kind], *EXTRA.get(kind, ())})
        _require(not strange, f"{where} does not take {', '.join(strange)}. It takes {', '.join((*NOTES[kind], *EXTRA.get(kind, ())))}")
        if "as" in note:
            strange = sorted(set(note["limbs"])-{"left-leg", "right-leg"})
            _require(not strange, f"{where}: as says how legs stand that the picture cuts off. {', '.join(strange)} needs a note of its own without as")
        if "startFrame" in note:
            _require(note["startFrame"] < note["endFrame"], f"{where}: endFrame is exclusive and has to be greater than startFrame")
        last = note["endFrame"]-1 if "endFrame" in note else note["frame"]
        _require(frames is None or last < frames, f"{where}: frame {last} is outside of the take, which has {frames} frames")
    on = [(i, note, {"left", "right"} if note["side"] == "both" else {note["side"]}) for i, note in enumerate(args.get("notes", ()))
          if note["kind"] in ("stand", "air")]
    for i, a, left in on:
        for j, b, right in on:
            if a["kind"] == "stand" and b["kind"] == "air" and left & right:
                first, last = max(a["startFrame"], b["startFrame"]), min(a["endFrame"], b["endFrame"])
                _require(first >= last, f"notes[{i}] lets the {sorted(left & right)[0]} foot stand and notes[{j}] holds it in the air on the frames {first} to "
                         f"{last-1}. Take these frames out of one of them")
    rows = [row.get("shot") for row in args.get("cameras", ())]
    _require(len(rows) == len(set(rows)), "cameras: two rows for the same shot")
    _require("whole" not in args.get("proportions", ()) or "cameraPath" in args, "proportions.whole says how many times as large as the first person of a room this one is, and there is no room without cameraPath. "
             "Leave it out, or give cameraPath, the lens.json of the motion_follow of the first person")
    _require("samePersonAs" not in args or "cameraPath" in args, "samePersonAs names an earlier copy of this person in a room, and there is no room without cameraPath. Leave it out, or give cameraPath")


# ---- the readings file ------------------------------------------------------------------------------------------------

def _opened(path, say):
    """The arrays of a file that somebody named."""
    from engine import arrays
    try:
        return arrays(path)
    except Exception as error:
        # The text of the error may quote the file. Nothing that stands in a damaged file is passed on.
        raise ValueError(say(f"it cannot be opened as an npz file of at most 128 MiB ({type(error).__name__})")) from None


def _numbers(data, key, shape, say, gaps=False):
    """One array as floats, checked. shape: None for any length. gaps: NaN is allowed."""
    import numpy as np
    value = np.asarray(data[key])
    wanted = " x ".join("any" if n is None else str(n) for n in shape) or "one number"
    _require(value.ndim == len(shape) and all(n in (None, m) for n, m in zip(shape, value.shape)),
             say(f"{key} has the shape {' x '.join(map(str, value.shape)) or 'of one number'}, not {wanted}"))
    _require(value.dtype.kind in "fiub", say(f"{key} has to hold numbers"))
    _require(value.size <= MAX_NUMBERS, say(f"{key} has {value.size} numbers, {MAX_NUMBERS} are possible"))
    value = value.astype(float)
    _require(not np.isinf(value).any() and (gaps or not np.isnan(value).any()), say(f"{key} has numbers that are not finite"))
    return value


def load(path):
    """The readings of a video, checked, on the 30 frames per second of a take.

    npz, schema ruyi.motion.readings.v1:
      schema, fps, count          text; frames per second and number of frames that the numbers below count in
      start                       optional: seconds into the film at frame zero
      size                        width and height of the picture in pixels
      picture                     optional: width and height of the whole picture of the film, of which size may be a part
      crop                        x, y, width, height of that part in the whole picture. Without picture only x and y are looked at
      followed    K               optional: whether the background was followed in each picture. Where not, steady says nothing
      went        K x 2           optional: how many pixels the middle of the picture went, in a shot that goes too far for steady. Else NaN
      frames      K               the moments of the distinct pictures, rising, may lie between two frames
      cuts        any             first frame of every shot but the first
      points      P x K x 33 x 7  P passes of a pose reader: x, y in pixels (y down), z, visibility 0..1, then the body in metres
                                  as the reader guesses it (x right, y down, z away). Left is the person's own left. NaN: not seen
      steady      K x 3 x 3       optional: homography from each picture to the still picture of its shot (camera shake)
      outline     K x h x w/8     optional: the body in the picture, one bit per cell (numpy.packbits), up to 320 cells along a side
      outline_width               width in cells, with outline
      model       text            optional: which pose model read the film, "full" (the one of the package) or "heavy" (a larger file beside it)
      hands       K x 2 x 21 x 4  optional: left and right hand, x, y, z in pixels and how sure, below zero if the reader took
                                  it for the other hand. NaN: not seen
    """
    import numpy as np
    say = lambda text: f"Not a readings file: {text}. Make one with python -m ruyi_motion_reference read"  # noqa: E731
    data = _opened(path, say)
    _require(str(data.get("schema", "")) == READINGS, say(f"schema has to be {READINGS}"))
    missing = [key for key in ("fps", "count", "size", "frames", "cuts", "points") if key not in data]
    _require(not missing, say("missing "+", ".join(missing)))
    fps, count = (_numbers(data, key, (), say) for key in ("fps", "count"))
    size, points = _numbers(data, "size", (2,), say), _numbers(data, "points", (None, None, 33, 7), say, True)
    (passes, k), cuts = points.shape[:2], _numbers(data, "cuts", (None,), say)
    frames = _numbers(data, "frames", (k,), say)
    _require(1 <= fps <= 240 and 16 <= size.min() and size.max() <= 16384, say("fps has to be 1 to 240 and size 16 to 16384 pixels"))
    rate = 30./fps
    count = int(np.ceil(count*rate-1e-6))
    _require(MIN_FRAMES <= count <= MAX_FRAMES, f"The take would have {count} frames, {MIN_FRAMES} to {MAX_FRAMES} are possible. "
             "Read a part of the video with --start and --seconds")
    _require(1 <= passes <= 12 and 1 <= k <= 8*count, say(
        f"{passes} passes and {k} pictures for {count} frames, 1 to 12 passes and 1 to {8*count} pictures are possible"))
    _require((np.diff(frames) > 0).all() and frames[0] >= 0 and frames[-1]*rate <= count+1e-6, say("frames have to rise and lie inside of count"))
    cuts = [int(np.ceil(c*rate-1e-6)) for c in cuts]
    _require(all(0 < c < count for c in cuts), say(f"cuts are frames inside of the take, between 0 and {count}"))
    edges = [0, *sorted(set(cuts)), count]
    _require(len(edges) <= MAX_SHOTS+1, f"The readings have {len(edges)-1} shots, {MAX_SHOTS} are possible. Read a part of the video with --start and --seconds")
    with np.errstate(invalid="ignore"):
        _require(not (np.abs(points[..., :2]) > 10*size.max()).any(), say("points lie far outside of the picture. x and y are pixels"))
        _require(not (np.abs(points[..., 4:7]) > 10).any(), say("the body in points is larger than 10 metres"))
    steady, outline, hands = np.tile(np.eye(3), (k, 1, 1)), None, None
    if "steady" in data:
        steady = _numbers(data, "steady", (k, 3, 3), say)
        # What it does to the four corners of the picture: they stay in front, near their place and in their order.
        w, h = size
        corners = np.einsum("kij,cj->kci", steady, np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1.]]))
        fine = (np.abs(corners[..., 2]) > 1e-6).all() and (np.sign(corners[..., 2]) == np.sign(corners[:, :1, 2])).all()
        if fine:
            corners = corners[..., :2]/corners[..., 2:]
            x, y = np.moveaxis(corners, -1, 0)
            area = .5*(x*np.roll(y, -1, 1)-y*np.roll(x, -1, 1)).sum(1)/(w*h)
            fine = (area > .1).all() and (area < 10).all() and (np.abs(corners) < 4*size.max()).all()
        _require(fine, say("steady has to hold small changes of the picture that can be undone"))
    if "outline" in data:
        bits, width = data["outline"], int(_numbers(data, "outline_width", (), say)) if "outline_width" in data else 0
        _require(bits.ndim == 3 and len(bits) == k and bits.dtype == np.uint8 and bits.shape[1] and 0 < width <= bits.shape[2]*8,
                 say(f"outline has to be {k} x height x width/8 bytes with outline_width"))
        cells = np.array([width, bits.shape[1]])
        _require(max(*cells, bits.shape[2]*8) <= MAX_CELLS, say(f"outline has {width} x {bits.shape[1]} cells, {MAX_CELLS} along a side are possible"))
        _require((np.abs(size/size.max()*cells.max()-cells) <= 1).all(), say("outline has another shape than the picture"))
        _require(bits.size*8 <= MAX_OUTLINE, say(f"outline has {bits.size*8} cells in all pictures, {MAX_OUTLINE} are possible"))
        outline = np.unpackbits(bits, axis=-1)[:, :, :width].view(bool)
    if "hands" in data:
        hands = _numbers(data, "hands", (k, 2, 21, 4), say, True)
        # One point that is missing makes the whole hand useless.
        hands[np.isnan(hands).any((2, 3))] = np.nan
        with np.errstate(invalid="ignore"):
            _require(not (np.abs(hands[..., :2]) > 10*size.max()).any(), say("hands lie far outside of the picture. x and y are pixels"))
    picture = corner = followed = None
    if "picture" in data:
        picture = _numbers(data, "picture", (2,), say)
        corner = _numbers(data, "crop", (4,), say)[:2] if "crop" in data else np.zeros(2)
        _require(picture.max() <= 16384 and (corner >= 0).all() and (corner+size <= picture).all(), say("picture has to hold the part that was read, at most 16384 pixels along a side"))
        picture, corner = tuple(picture.tolist()), tuple(corner.tolist())
    elif np.shape(data.get("crop")) == (4,) and np.asarray(data["crop"]).dtype.kind in "iuf" and np.any(data["crop"][:2] > 0):
        corner = tuple(np.asarray(data["crop"][:2], float).tolist())             # A part of the film, by a reader that did not say of how large a picture.
    if "followed" in data:
        followed = _numbers(data, "followed", (k,), say)
        _require(np.isin(followed, (0, 1)).all(), say("followed has to say true or false"))
        followed = followed > .5
    went = _numbers(data, "went", (k, 2), say, True) if "went" in data else None
    origin = float(_numbers(data, "start", (), say)) if "start" in data else None
    model = str(data["model"]) if "model" in data else None
    return dict(model=model if model in ("full", "heavy") else None, size=tuple(size.tolist()), count=count, frames=frames*rate, shots=list(zip(edges, edges[1:])), points=points, outline=outline, start=origin,
                steady=steady, hands=hands, picture=picture, corner=corner, followed=followed, went=went)


_CAMERA_LIMIT = 500
_WORLD_LIMIT = 2*_CAMERA_LIMIT
_PLACE = dict(type="array", minItems=3, maxItems=3, items=_number(-_CAMERA_LIMIT, _CAMERA_LIMIT))
_LENS = dict(type="array", minItems=1, maxItems=MAX_FRAMES, items=dict(
    type="object", additionalProperties=False, required=["frame", "eye", "look", "roll", "fov"], properties=dict(
        frame=_number(0, MAX_FRAMES-1, kind="integer"), eye=_PLACE, look=_PLACE, roll=_number(-360, 360), fov=_number(*WIDEST))))


def _seen_through(path):
    """What is wrong with the rows of a camera path, or None."""
    import numpy as np
    ahead = path[:, 3:6]-path[:, :3]
    far = np.linalg.norm(ahead, axis=1)
    if (far < .1).any():
        return "look lies on the eye. It has to be at least 0.1 m in front of it"
    if (np.abs(ahead[:, 1]) > far*np.sin(np.radians(STEEPEST))).any():
        return f"a camera looks up or down by more than {STEEPEST:.0f} degrees, and nothing says then which way it faces"
    return None


def path_digest(path):
    """What a shot was asked for with. Numbers and not the name of the file: the same path from another job is the same request."""
    import hashlib
    import numpy as np
    return hashlib.sha256((np.asarray(path, "<f8")+0.).tobytes()).hexdigest()


def path_file(name):
    """What a file of the form of lens.json says by itself, before there are readings: the frames of its rows, rows x 8 (eye, look, roll, fov), and the parts of the film
    that they belong to (first frame, frame after the last, first row), none where the rows count like the readings.

    A lens.json counts the frames of its take. If that job left shots out, these are not the frames of the readings, and the follow.json beside it
    says which ones they are."""
    from jsonschema import Draft202012Validator
    import numpy as np
    from plugin import source
    say = lambda text: (f"cameraPath cannot be used: {text}. Give the lens.json of a finished motion_follow of the same film where it lies, jobs/<id>/lens.json, or a file "  # noqa: E731
                        "of the same form, a list with frame, eye, look, roll and fov for every frame")

    def read(file, what):
        try:
            return _json(file.read_text("utf8"))
        except (OSError, ValueError, RecursionError) as error:
            raise ValueError(say(f"{what} cannot be read as JSON ({type(error).__name__})")) from None
    # The lens is written before the shot map. A cancelled job can leave just the lens.
    if name.startswith("jobs/") and name.endswith("/lens.json"):
        try:
            status = source(name[:-len("lens.json")]+"status.json", {".json"})
        except FileNotFoundError:
            pass
        else:
            from plugin import read as job_status
            _require(job_status(status).get("state") == "done", "Use a finished job's lens.json. Check kimodo_status first.")
    rows = read(source(name, {".json"}), "it")
    for error in Draft202012Validator(_LENS).iter_errors(rows):                  # The first one, by the order of the rows.
        where = list(error.absolute_path)
        raise ValueError(say((f"row {where[0]} is not right"+(f" at {where[1]}" if len(where) > 1 else "")+(", which is in degrees, {} to {}".format(*WIDEST) if where[1:] == ["fov"] else "")) if where else "it is no list of rows"))
    frames = np.array([row["frame"] for row in rows])
    # As fine as lens.json is written, so that the path that comes out is the one that went in.
    values = np.array([[*np.round(row["eye"], 5), *np.round(row["look"], 5), round(row["roll"], 4), round(row["fov"], 4)] for row in rows], float)
    _require((np.diff(frames) > 0).all(), say("its frames have to rise"))
    wrong = _seen_through(values)
    _require(not wrong, say(wrong or ""))
    parts = []
    if name.split("/")[-1] == "lens.json":
        try:
            beside = source(name[:-len("lens.json")]+"follow.json", {".json"})
        except FileNotFoundError:
            beside = None
        if beside is not None:
            report = read(beside, "the follow.json beside it")
            try:
                _require(report["schema"] == SCHEMA_ID, "schema")
                old = "film" not in report
                parts = [(int(row["startFrame"]), int(row["endFrame"]), int(row["takeStart"])) for row in report["shots"]]
                ends = [first+end-start for start, end, first in parts]
                _require([first for *_, first in parts] == [0, *ends[:-1]] and all(0 <= start < end <= MAX_FRAMES for start, end, _ in parts), "shots")
            except (ValueError, LookupError, TypeError, OverflowError):
                raise ValueError(say("the follow.json beside it is damaged")) from None
            # Nothing in the file itself says which engine wrote it. The report has this part since 2.3.
            _require(not old, "cameraPath cannot be used: this lens.json was written by an engine before 2.3, and in it the camera turns only half as far as in the film. Send that "
                     "motion_follow again with previous=jobs/<its id>/solution.npz and without shots: nothing is fitted again, the files are only written anew. Then give the lens.json of the new job")
            _require(np.array_equal(frames, np.arange(ends[-1])), say(f"it has {len(frames)} rows and the follow.json beside it tells of {ends[-1]} frames"))
    return frames, values, parts


def given_path(name, shots, views=None):
    """The camera of every frame from such a file: shot -> frames x 8, and for each other shot why it has none. What does not fit is refused: a camera of
    another moment would only show as a person in the wrong place. views: see seen_from. A shot whose part has one gets it as three more columns."""
    import numpy as np
    (frames, values, parts), count = path_file(name), shots[-1][1]
    _require(views is None or len(views) == max(1, len(parts)), f"cameraPath cannot be used: the drawn.npz beside it tells of {0 if views is None else len(views)} shots and "
             + (f"the follow.json of {len(parts)}" if parts else "there is no follow.json")+". Give the lens.json where it lies, with the files of its job")
    last = max((end for _, end, _ in parts), default=int(frames[-1])+1)
    _require(last <= count, f"cameraPath goes to frame {last-1}, and these readings have {count} frames. Both have to count from the same moment of the film: read it with the same --start "
             "and --seconds, or number the rows like the readings")
    where, part = np.full((count, 8), np.nan), np.full(count, -1)
    if not parts:
        where[frames], part[frames] = values, 0
    for number, (start, end, first) in enumerate(parts):
        where[start:end], part[start:end] = values[first:first+end-start], number
    paths, without = {}, {}
    for k, (start, end) in enumerate(shots):
        mine, name_ = where[start:end], f"shot {k} (frames {start} to {end-1})"
        empty, ahead = np.isnan(mine[:, 0]), mine[:, 3:6]-mine[:, :3]
        ahead = ahead/np.linalg.norm(ahead, axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            jump = (np.linalg.norm(np.diff(mine[:, :3], axis=0), axis=1) > LEAP) | ((ahead[1:]*ahead[:-1]).sum(1) < np.cos(np.radians(SWING))) | (np.diff(part[start:end]) != 0)
        if empty.all():
            without[k] = f"cameraPath has no camera for {name_}"
        elif empty.any():
            without[k] = f"cameraPath has no camera for {int(empty.sum())} of the {end-start} frames of {name_}, the first of them is frame {start+int(empty.argmax())}"
        elif jump.any():
            without[k] = f"cameraPath has a cut before frame {start+int(jump.argmax())+1}, inside of {name_}. Both have to be cut at the same frames"
        else:
            view = np.full(3, np.nan) if views is None else views[part[start]]
            paths[k] = mine.copy() if np.isnan(view).all() else np.concatenate([mine, np.tile(view, (end-start, 1))], 1)
    return paths, without


def view_of(readings, path=None):
    """The part of the picture that the camera of a shot means, as its middle and its height in pixels of the whole picture. path: the camera, if it was given."""
    import numpy as np
    size, corner = np.array(readings["size"], float), np.array(readings["corner"], float)
    x, y, high = (*size/2, size[1]) if path is None or path.shape[1] == 8 else path[0, 8:]
    return np.array([x+corner[0], y+corner[1], high])


def views_of(readings, answers):
    """What the cameras of lens.json mean, for drawn.npz: somebody else of the same film may be copied into this room. size is that of the readings, by which an engine
    that knows no views tells whether a path is meant for them. It is nothing where a camera means another part, so that nobody takes that one for this."""
    import numpy as np
    size = np.array(readings["size"])
    if not readings["picture"]:
        return {"size": size}
    views = np.stack([view_of(readings, answers[k].path) for k in sorted(answers)])
    return {"size": size if np.allclose(views, view_of(readings)) else 0*size, "picture": np.array(readings["picture"]), "views": views}


def same_start(readings, start):
    """Old readings give only relative frames."""
    if start is not None and readings.get("start") is not None and abs(readings["start"]-start) > 1e-6:
        raise ValueError(f"These readings start at {readings['start']} s, the camera at {start} s. Read this person again with read.start={start}.")


def seen_from(name, readings, digest):
    """Which part of the picture a camera path was made for: the middle of the picture and the angle of view are those of that part. With the path of another
    one the person would stand aside, and every row of the report would be content. Gives a sentence for people where nobody can tell, and for each shot of the
    file the middle of its part in pixels of these readings and its height, NaN where it is the part that was read, or None if nothing is known of it.
    digest: of the readings."""
    import numpy as np
    from plugin import source
    size, drawn = readings["size"], None
    if name.split("/")[-1] == "lens.json":
        try:
            beside = source(name[:-len("lens.json")]+"drawn.npz", {".npz"})
        except FileNotFoundError:
            beside = None
        if beside is not None:
            say = lambda text: f"cameraPath cannot be used, the drawn.npz beside it is damaged: {text}"  # noqa: E731
            drawn = _opened(beside, say)
            if "start" in drawn:
                same_start(readings, float(_numbers(drawn, "start", (), say)))
            _require({"size", "readings"} <= drawn.keys(), say("size or readings are missing"))
            wide, high = _numbers(drawn, "size", (2,), say).tolist()
            told = {"picture", "views"} <= drawn.keys()
            if readings["picture"] and told:
                # Both know the whole picture. So two people of one film may be read from a part each and still share a room.
                whole, views = _numbers(drawn, "picture", (2,), say), _numbers(drawn, "views", (None, 3), say)
                _require((views[:, 2] >= 16).all() and (np.abs(views) <= 10*16384).all(), say("views are out of range"))
                _require(tuple(whole.tolist()) == tuple(readings["picture"]), "cameraPath belongs to a film of {:.0f} x {:.0f} pixels, and these readings to one of {:.0f} x {:.0f}. A camera path "
                         "holds for the film that it was made with: read that one".format(*whole, *readings["picture"]))
                other = (np.abs(views-view_of(readings)) > .01).any(1)
                return "", np.where(other[:, None], views-[*readings["corner"], 0.], np.nan)
            unsaid = "These readings do not say how large the whole picture of the film is, and cameraPath is for "
            _require(wide, unsaid+"another part than its own job read. Read the film again, with reader 0.3.6 or later")
            _require((wide, high) == tuple(size), f"cameraPath belongs to a picture of {wide:.0f} x {high:.0f} pixels, and these readings to one of {size[0]:.0f} x {size[1]:.0f}. "
                     + ("Nothing says where that part lies. If its film was read by reader 0.3.6 or later, send that motion_follow again with previous=jobs/<its id>/solution.npz and without "
                        "shots: nothing is fitted again, the files are only written anew. Then give the lens.json of the new job. If not, read that film again and fit it anew, without previous" if readings["picture"] and not told else
                        "A camera path holds for the part of the picture that was read. Read the film with the same --crop as there, or give a path for this part"))
            if told and (wide, high) != tuple(_numbers(drawn, "picture", (2,), say).tolist()) and str(drawn["readings"]) != digest:
                return unsaid+"a part of it. If that is not the same part, the person stands in a wrong place. Reader 0.3.6 or later says which part it read. ", None
    entire = tuple(readings["picture"]) == tuple(size) if readings["picture"] else readings["corner"] is None
    if entire or drawn is not None and str(drawn["readings"]) == digest:
        return "", None
    return ("These readings are only a part of the picture, {:.0f} x {:.0f} pixels from x {:.0f}, y {:.0f} on, and nothing tells whether cameraPath means the same part. It has to: look goes through the "
            "middle of that part, and fov from its top to its bottom. With the path of the whole picture the person stands in a wrong place. ".format(*size, *readings["corner"]), None)


def camera_offset(readings, path):
    """How far the camera centre is from the centre of the film, ignoring small offsets."""
    import numpy as np
    if not readings.get("picture"):
        return 0.
    aside = np.abs(view_of(readings, path)[:2]-np.array(readings["picture"])/2).max()
    return aside if aside > .05*max(readings["picture"]) else 0.


def shared_room(readings, paths, people):
    """Which part of the picture the delivered paths show, including retained shots."""
    if not paths or not readings["picture"]:
        return ""
    aside = max(camera_offset(readings, path) for path in paths)
    return ("The fit accounts for the crop. Render lens.json with the first camera's framing. " if any(path.shape[1] > 8 for path in paths) else "") + (
            f"The camera is {aside:.0f} pixels off centre. Distances may be wrong. Read the first person without crop. " if people and aside else "")


def about(notes, start, end):
    """The notes on some frame of a shot."""
    return [note for note in notes if note.get("startFrame", note.get("frame")) < end and note.get("endFrame", note.get("frame", 0)+1) > start]


def plain(note):
    """A note without the words for people."""
    return {key: value for key, value in note.items() if key != "why"}


def cut_out(readings, number, notes=(), path=None, roll=None):
    """The readings and the notes of one shot. path: its camera in every frame, if somebody gave it. roll: that of its one camera, if somebody gave that."""
    import math
    import numpy as np
    from motion_follow_solve import Shot
    start, end = readings["shots"][number]
    _require(end-start >= MIN_FRAMES, f"Shot {number} (frames {start} to {end-1}) is shorter than {MIN_FRAMES} frames. "
             "Leave it out with shots, or read the video again with --cuts")
    mine = np.flatnonzero((readings["frames"] >= start-1e-6) & (readings["frames"] < end-1e-6))
    points = readings["points"][:, mine]
    part = lambda key: None if readings[key] is None else readings[key][mine]  # noqa: E731
    name = f"Shot {number} (frames {start} to {end-1})"
    _require(len(mine), f"{name} has no picture in the readings. Leave it out with shots")
    # A path has the shake in it. Taking it out of the pictures as well would count it twice.
    shot = Shot(number, start, end, readings["frames"][mine]-start, points, readings["size"], part("steady") if path is None else np.tile(np.eye(3), (len(mine), 1, 1)),
                part("outline"), part("hands"), about(notes, start, end), path, followed=part("followed"), went=part("went"), picture=readings["picture"], corner=readings["corner"], roll=roll)
    seen, least = int(shot.there.sum()), min(len(mine), max(3, math.ceil(len(mine)/3)))
    _require(seen >= least, f"{name} shows a person with shoulders and hips in {seen} of its {len(mine)} pictures, at least {least} are needed "
             "(a third of the shot, and three if it has that many). Leave the shot out with shots, or read the video again with --cuts around the part with the person")
    _require(shot.trunk >= 8, f"{name}: the trunk is {shot.trunk:.0f} pixels long in the picture, at least 8 are needed. Leave it out with shots")
    return shot


# ---- an answer to go on from ------------------------------------------------------------------------------------------

def save_answers(path, digest, answers, asked, discarded=None):
    """Every fitted shot in one file, with what was asked for it."""
    import numpy as np
    rows = sorted(answers)
    hold = lambda a: a.grip if len(a.grip) else np.full((a.end-a.start, 2, 16), np.nan, np.float32)  # noqa: E731
    # Only if there is one: without a path the file is what it always was, and an older engine can read it.
    given = {k: answers[k].path for k in rows if answers[k].path is not None}
    wide = max((path.shape[1] for path in given.values()), default=0)
    filled = lambda k: np.pad(given[k], ((0, 0), (0, wide-given[k].shape[1])), constant_values=np.nan) if k in given else np.full((answers[k].end-answers[k].start, wide), np.nan)  # noqa: E731
    paths = dict(path=np.concatenate([filled(k) for k in rows])) if given else {}
    if discarded is not None and discarded.any():
        paths["discarded"] = discarded
    # Keep the original asked rows readable when rewriting a fit that used just the camera.
    if given:
        paths["people"] = [asked[k].get("people", "") for k in rows]
        paths["cameraJob"] = [answers[k].camera_job or "" for k in rows]
        asked = {k: {name: value for name, value in row.items() if name != "people"} for k, row in asked.items()}
    np.savez(path, **paths, schema=SCHEMA_ID, readings=digest, shots=np.array([[k, answers[k].start, answers[k].end] for k in rows]),
             asked=np.array([json.dumps(asked[k], sort_keys=True) for k in rows]), facts=np.array([json.dumps(answers[k].facts) for k in rows]),
             grip=np.concatenate([hold(answers[k]) for k in rows]),
             **{key: np.stack([getattr(answers[k], key) for k in rows]) for key in ("camera", "proportions")},
             **{key: np.concatenate([getattr(answers[k], key) for k in rows]) for key in ("p", "root", "q", "contact")})


def _facts(count):
    """What an answer may say about a shot of so many frames, in JSON schema. Nothing else gets from a file into a report."""
    row = lambda **keys: dict(type="object", additionalProperties=False, required=list(keys), properties=keys)  # noqa: E731
    rows = lambda most, **keys: dict(type="array", maxItems=most, items=row(**keys))  # noqa: E731
    cost, frame, limb = _number(-1e12, 1e12), _number(0, count, kind="integer"), _number(0, 3, kind="integer")
    deep, yes = dict(type="array", minItems=2, maxItems=2, items=_number(-100, 100)), dict(type="boolean")
    most = 4*count
    shift = _WORLD_LIMIT/.16
    facts = row(effort=_enum("draft", "final"), seconds=_number(0, 1e7), roll=PROPERTIES["cameras"]["items"]["properties"]["roll"],
                starts=rows(4, start=_enum(*STARTS), cost=cost, slidesCm=cost, deepestCrossingCm=cost, chosen=yes),
                doubts=rows(most, limb=limb, startFrame=frame, endFrame=frame, here=deep, there=deep),
                moves=rows(most, limb=limb, startFrame=frame, endFrame=frame, frame=frame, kept=yes, part=_number(0, 1, kind="integer"), peak=deep, between=deep),
                size=_number(.16, 2.25), placedBy=_enum("floor", "size", "given"), moved=dict(deep, items=_number(-shift, shift)), beside=_number(0, 500))
    facts["required"] = ["effort"]
    camera = PROPERTIES["cameras"]["items"]
    camera = dict(camera, properties={key: value for key, value in camera["properties"].items() if key != "shot"})
    asked = row(camera=camera, proportions=PROPERTIES["proportions"], notes=dict(
        PROPERTIES["notes"], items=dict(NOTE, properties={key: value for key, value in NOTE["properties"].items() if key != "why"})))
    asked["properties"]["cameraPath"] = dict(type="string", pattern="^[0-9a-f]{64}$")        # Not in every request, see asked_for.
    asked["properties"]["people"] = asked["properties"]["cameraPath"]
    asked["properties"]["samePersonAs"] = PROPERTIES["samePersonAs"]
    return facts, asked


def _json(text):
    """Plain JSON: whole numbers come back as such, and NaN is none."""
    def whole(word):
        value = float(word)
        return int(value) if value.is_integer() else value

    def no(word):
        raise ValueError(word)
    return json.loads(text, parse_float=whole, parse_constant=no)


def load_answers(path, digest, shots, discarded=None):
    import re
    from jsonschema import ValidationError, validate as check
    import numpy as np
    from motion_follow_solve import ANGLES, HIGH, LOW, PROPORTIONS, Answer
    say = lambda text: f"previous cannot be used: {text}. Give jobs/<id>/solution.npz of a finished motion_follow, or leave previous out"  # noqa: E731
    data = _opened(path, say)
    _require(str(data.get("schema", "")) == SCHEMA_ID, say("it is not the solution of a motion_follow"))
    missing = [key for key in ("readings", "shots", "asked", "facts", "grip", *Answer.KEYS) if key not in data]
    _require(not missing, say("missing "+", ".join(sorted(set(missing)))))
    _require(str(data["readings"]) == digest, "previous was fitted to other readings. Leave it out to start again")
    table = _numbers(data, "shots", (None, 3), say).astype(int).tolist()
    _require(table and len({k for k, *_ in table}) == len(table), say("it has no shots or one of them twice"))
    _require(all(0 <= k < len(shots) and tuple(shots[k]) == (start, end) for k, start, end in table), say("it has other shots than these readings"))
    total, m = sum(b-a for _, a, b in table), len(table)
    if discarded is not None and "discarded" in data:
        mask = data["discarded"]
        _require(mask.shape == discarded.shape and mask.dtype == bool, say("discarded readings are damaged"))
        discarded[:] = mask
    values = {key: _numbers(data, key, shape, say, key == "grip") for key, shape in dict(
        p=(total, 3), root=(total, 3), q=(total, len(ANGLES)), contact=(total, 2, 3), grip=(total, 2, 16), camera=(m, 5),
        proportions=(m, len(PROPORTIONS))).items()}
    paths = _numbers(data, "path", (total, 11 if np.shape(data["path"])[-1:] == (11,) else 8), say, True) if "path" in data else np.full((total, 8), np.nan)
    low, high = LOW.numpy()-90, HIGH.numpy()+90
    camera = values["camera"]
    sound = dict(
        root=np.abs(values["root"]).max() < 1e5, q=((values["q"] > low) & (values["q"] < high)).all(),
        contact=((values["contact"] >= 0) & (values["contact"] <= 1)).all(), grip=not (np.abs(np.nan_to_num(values["grip"])) > 10).any(),
        camera=(camera[:, 0] > 1).all() and (np.abs(camera[:, 1:3]) < 90).all() and (np.abs(camera[:, 3:]) < 1000).all(),
        proportions=((values["proportions"] > .3) & (values["proportions"] < 3)).all())
    wrong = [key for key, good in sound.items() if not good]
    _require(not wrong, say(f"{', '.join(wrong)} out of range"))
    answers, asked, at = {}, {}, 0
    for i, (k, start, end) in enumerate(table):
        try:
            facts, before = (_json(str(data[key][i])) for key in ("facts", "asked"))
            if "people" in data and str(data["people"][i]):
                before["people"] = str(data["people"][i])
            for value, schema in zip((facts, before), _facts(end-start)):
                check(value, schema)
            validate(before, shots[-1][1])
            good = len(about(before["notes"], start, end)) == len(before["notes"]) and all(
                line["startFrame"] < line["endFrame"] for key in ("doubts", "moves") for line in facts.get(key, ()))
        except (ValueError, LookupError, RecursionError, ValidationError):
            good = False
        _require(good, say(f"facts or asked of shot {k} are damaged"))
        path = None if np.isnan(paths[at:at+end-start]).all() else paths[at:at+end-start]
        if path is not None and np.isnan(path[:, 8:]).all():
            path = path[:, :8]
        _require(("cameraPath" in before) == (path is not None) and (path is None or not np.isnan(path).any() and np.abs(path[:, :8]).max() <= _CAMERA_LIMIT and not _seen_through(path)
                                                                    and (path[:, 8:] == path[:1, 8:]).all() and (np.abs(path[:, 8:]) <= 20*16384).all() and (path[:, 10:] >= 16).all()
                                                                    and (path[:, 7] >= WIDEST[0]).all() and (path[:, 7] <= WIDEST[1]).all() and path_digest(path) == before["cameraPath"]),
                 say(f"path of shot {k} is damaged"))
        row = {key: values[key][at:at+end-start] for key in ("p", "root", "q", "contact", "grip")}
        # The fit used eye/size. Moving back to the world can exceed the camera range.
        p, size, moved = row["p"], facts.get("size", 1.), facts.get("moved", [0., 0.])
        shift = _CAMERA_LIMIT + _WORLD_LIMIT*abs(1/size-1)
        _require((path is not None or size == 1 and not any(moved)) and np.abs(moved).max() <= shift
                 and np.abs(p).max() < _WORLD_LIMIT/min(size, 1.) and np.abs(p[:, 1]).max() < _WORLD_LIMIT
                 and np.abs(p[:, [0, 2]]+moved).max() < _WORLD_LIMIT,
                 say(f"p out of range in shot {k}"))
        at += end-start
        if np.isnan(row["grip"]).any():
            row["grip"] = row["grip"][:0]
        answers[k] = Answer(start, end, facts, path, camera=camera[i], proportions=values["proportions"][i], **row)
        if "cameraJob" in data:
            jobs = data["cameraJob"]
            _require(jobs.shape == (m,) and (not str(jobs[i]) or path is not None and re.fullmatch("[a-f0-9]{32}", str(jobs[i]))),
                     say(f"camera job of shot {k} is damaged"))
            answers[k].camera_job = str(jobs[i])
        asked[k] = before
    return answers, asked


def let_go(before, args):
    """Notes of the earlier answer that the new list does not have any more. The list is always the whole list, so they no longer
    count. One about the same thing on the same frames that says something else now was changed, not forgotten."""
    now, old = [plain(note) for note in args.get("notes", ())], []
    for row in before.values():
        old += [note for note in row["notes"] if note not in old]
    fresh = [note for note in now if note not in old]

    def things(note):
        parts = [note.get("part", "both")] if note["kind"] == "sides" else note.get("limbs", note.get("joints", note.get("points", ["all"])))
        return {"arms", "legs"} if parts == ["both"] else set(parts)

    def changed(a, b):
        return (a["kind"] == b["kind"] and all(a.get(key) == b.get(key) for key in ("side", "limb")) and things(a) & things(b)
                and about([b], a.get("startFrame", a.get("frame")), a.get("endFrame", a.get("frame", 0)+1)))
    return [note for note in old if note not in now and not any(changed(note, other) for other in fresh)]


# ---- how long it takes ------------------------------------------------------------------------------------------------

def minutes(frames, pictures, effort, starts, going_on):
    """About how long one shot takes on one quiet core. Counted in solve: rounds over all frames, and searches over every picture."""
    rounds, searches = (first+(starts-1)*more+end for first, more, end in zip(
        COST_EARLIER if going_on else COST_FIRST, COST_MORE, COST_END))
    return effort*(rounds*(COST_ROUND[0]+COST_ROUND[1]*frames)+searches*(COST_SEARCH[0]+COST_SEARCH[1]*pictures))/60


def planned(shots, todo, effort, starts, known):
    """Minutes of every shot, and a refusal with a way to split the work where it would hold up the other CPU jobs too long."""
    rows = {k: minutes(shots[k].count, len(shots[k].at), effort, starts[k], k in known) for k in todo}
    total = sum(rows.values())
    if total > MAX_MINUTES:
        long, parts = [k for k in todo if rows[k] > MAX_MINUTES], []
        for k in todo:
            if k not in long:
                if not parts or sum(rows[j] for j in parts[-1])+rows[k] > MAX_MINUTES:
                    parts.append([])
                parts[-1].append(k)
        ways = []
        if long:
            ways.append(f"Shot {long[0]} alone takes about {rows[long[0]]:.0f}. Read a shorter part of the video with --start and --seconds")
        if parts:
            ways.append(f"Send the same request with shots={parts[0]}"+(
                ", then one after the other, each with previous=jobs/<id of the part before>/solution.npz, "
                + ", ".join(f"shots={part}" for part in parts[1:]) if parts[1:] else ""))
        if effort == 1 and total*DRAFT <= MAX_MINUTES:
            ways.append("effort draft takes less than half")
        raise ValueError(f"This would take about {total:.0f} minutes, and other CPU jobs wait meanwhile. {MAX_MINUTES} are possible in one job. "
                         + ". ".join(ways))
    return rows


# ---- the take ---------------------------------------------------------------------------------------------------------

def joint_turns(answer):
    """Local rotations of all 77 joints and the place of the pelvis."""
    import numpy as np
    import torch
    from compose import skeleton
    import motion_follow_solve as solver
    sk = skeleton(77)
    n, names = len(answer.p), list(sk.bone_order_names)
    full = sk.relaxed_hands_rest_pose.float().repeat(n, 1, 1, 1)
    trunk, limbs = solver.turns(torch.tensor(answer.root), torch.tensor(answer.q))
    for k, name in enumerate(solver.NAMES):
        full[:, names.index(name)] = trunk[:, k] if k < 7 else limbs[:, (k-7)//4, (k-7) % 4]
    for side, first in enumerate(solver.FIRST if len(answer.grip) else ()):
        thumb, others = solver.finger_turns(torch.tensor(answer.grip[:, side]), side)
        full[:, first:first+3] = thumb
        for k in range(4):
            full[:, first+4+5*k] = torch.eye(3)
            full[:, first+5+5*k:first+8+5*k] = others[:, k]
    u, _, v = np.linalg.svd(full.double().numpy())
    return u@v, answer.p.astype(float)


def aims(shot, f, beside=(0., 0.)):
    """Where the middle of every picture, or a place so many pixels beside it, points to: a direction as the still picture of the shot has it."""
    import numpy as np
    there = np.einsum("kij,j->ki", shot.steady, [shot.size[0]/2+beside[0], shot.size[1]/2+beside[1], 1.])
    way = np.concatenate([(there[:, :2]/there[:, 2:]-np.divide(shot.size, 2.))/f, np.ones((len(there), 1))], 1)
    return way/np.linalg.norm(way, axis=1, keepdims=True)


def turns(shot, f):
    """The turn of the camera in every picture, from its still picture. The reader writes how a picture was pushed, turned and enlarged, and not what the
    camera did. The rotation that comes nearest to a push has half its angle, so this asks where the middle of the picture points to, and which way is right."""
    import numpy as np
    ahead, right = aims(shot, f), aims(shot, f, (1., 0.))
    right = right-(right*ahead).sum(1, keepdims=True)*ahead
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return np.stack([right, np.cross(ahead, right), ahead], 1)


def views(shot, camera):
    """The film camera of every frame of a shot, as film.py --lens takes it. The hand shake between two pictures is interpolated."""
    import math
    import numpy as np
    from scipy.spatial.transform import Rotation
    f, pitch, roll, height, distance = (float(v) for v in camera)
    a, b = math.radians(pitch), math.radians(roll)
    shake = Rotation.from_matrix(turns(shot, f)).as_rotvec()
    t = np.arange(shot.count)
    shake = Rotation.from_rotvec(np.stack([np.interp(t, shot.at, shake[:, k]) for k in range(3)], 1)).as_matrix()
    right, down, ahead = np.array([1., 0, 0]), np.array([0, -math.cos(a), -math.sin(a)]), np.array([0, math.sin(a), -math.cos(a)])
    still = np.stack([right*math.cos(b)-down*math.sin(b), right*math.sin(b)+down*math.cos(b), ahead])
    eye, rows = np.array([0, height, distance]), []
    for turn in shake@still:
        flat = np.cross(turn[2], [0, 1., 0])
        flat /= np.linalg.norm(flat)
        level = np.cross(flat, turn[2])
        rows.append(dict(eye=eye, look=eye+turn[2], roll=math.degrees(math.atan2(turn[1]@flat, -turn[1]@level)),
                         fov=math.degrees(2*math.atan(shot.size[1]/2/f))))
    return rows


def joined(answers, shots):
    """The shots as one take that goes on where it was: a cut changes the camera, not the person's place and heading. A shot whose camera
    was given stays where it is: its path says where in the world that is."""
    import math
    import numpy as np
    import motion_follow_room as near
    turned, places, lens = [], [], []
    for number in sorted(answers):
        answer = answers[number]
        r, p = joint_turns(answer)
        if answer.path is not None:
            aside, high = answer.facts.get("moved", (0., 0.)), near.hanging(answer)      # Whoever is larger or smaller than the engine's body.
            lens += [dict(frame=len(lens)+k, eye=row[:3].tolist(), look=row[3:6].tolist(), roll=float(row[6]), fov=float(row[7])) for k, row in enumerate(answer.path)]
            turned.append(r)
            p = p+[aside[0], 0., aside[1]] if any(aside) else p
            places.append(p if high is None else p+high[:, None]*[0., 1., 0.])
            continue
        spin, shift = np.eye(3), np.zeros(3)
        if turned:
            heading = lambda m: math.atan2(m[0, 2], m[2, 2])  # noqa: E731
            a = heading(turned[-1][-1, 0])-heading(r[0, 0])
            spin = np.array([[math.cos(a), 0, math.sin(a)], [0, 1., 0], [-math.sin(a), 0, math.cos(a)]])
            before = places[-1]
            shift = before[-1]+(before[-1]-before[-min(2, len(before))])-spin@p[0]
            shift[1] = 0
        r[:, 0] = spin@r[:, 0]
        for row in views(shots[number], answer.camera):
            lens.append(dict(frame=len(lens), eye=(spin@row["eye"]+shift).round(5).tolist(), look=(spin@row["look"]+shift).round(5).tolist(),
                             roll=round(row["roll"], 4), fov=round(row["fov"], 4)))
        turned.append(r)
        places.append(p@spin.T+shift)
    return np.concatenate(turned), np.concatenate(places), lens


# ---- the report -------------------------------------------------------------------------------------------------------

_JOINTS = dict(nose=0, leftElbow=13, rightElbow=14, leftWrist=15, rightWrist=16, leftKnee=25, rightKnee=26, leftAnkle=27, rightAnkle=28)


def _words(name):
    return "".join(" "+c.lower() if c.isupper() else c for c in name)


def _stretches(mask, at, gap=2.):
    """Pictures in a row, with small holes closed, as positions in the list of pictures."""
    import numpy as np
    rows = []
    for k in np.flatnonzero(mask).tolist():
        if rows and at[k]-at[rows[-1][-1]] <= gap+1e-6:
            rows[-1].append(k)
        else:
            rows.append([k])
    return rows


def _frame(shot, picture):
    """The frame a picture is called by."""
    return min(int(round(shot.at[picture])), shot.count-1)+shot.start


def picture_rows(fit):
    """Joints that are far from where the passes agree to see them."""
    import numpy as np
    shot, off, rows = fit.shot, fit.miss(), []
    weight = fit.weight.numpy().max(0)
    for name, j in _JOINTS.items():
        wide = np.nan_to_num(off[:, j])*(weight[:, j] > 0)*(np.nan_to_num(fit.apart[:, j], nan=9.) < limit("picture.agree"))
        for found in _stretches(wide > limit("picture.off"), shot.at):
            k = max(found, key=lambda i: wide[i])
            frame, xy = _frame(shot, k), np.linalg.inv(shot.steady[k])@[*fit.seen[k, j], 1.]
            spot = [round(float(v)) for v in xy[:2]/xy[2]]
            first, last = int(shot.at[found[0]])+shot.start, min(int(np.ceil(shot.at[found[-1]]))+shot.start+1, shot.end)
            rows.append(dict(
                kind="picture", joint=name, frame=frame, startFrame=first, endFrame=last,
                percentOfTrunk=round(float(wide[k])*100), weight=float(wide[k])*len(found),
                text=f"The {_words(name)} is {wide[k]*100:.0f} % of the trunk's length away from where it was read in the picture, x {spot[0]}, y {spot[1]}. "
                     "The passes agree there. Look at the picture. Either the reading is wrong: give the place you see with a points note, say where "
                     "a covered hand is with a hand or depth note, or leave the limb out with ignore. Or the fit did not follow: confirm the "
                     "reading with a sure note.",
                notes=[dict(kind="points", frame=frame, points={name: spot}),
                       dict(kind="sure", startFrame=first, endFrame=last, joints=[name])]))
    return rows


def depth_rows(fit):
    """Limbs whose ends are nearer or farther than most passes say, both measured level with the floor."""
    import warnings
    import numpy as np
    import torch
    import motion_follow_solve as solver
    shot, rows = fit.shot, []
    with torch.no_grad():
        mine = fit.own(fit.picked(solver.pose(fit.p, fit.root, fit.q, fit.size)[1]))[..., 2].numpy()
    told = fit.picked(fit.told).numpy() > 0
    read = solver.level(fit.reads, float(fit.camera[1]) if fit.rooms is None else fit.rooms.values[:, 1:2])[..., 2]
    chains = [arm[1:] for arm in solver.ARMS]+[leg[:3] for leg in solver.LEGS]
    for limb, name in enumerate(LIMBS):
        marks = [(11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28)][limb]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            there = read[:, :, marks[1:]]-read[:, :, marks[:1]]
            middle, apart = np.nanmedian(there, 0), np.nanstd(there, 0)
        here = mine[:, chains[limb][1:]]-mine[:, chains[limb][:1]]
        wrong = (np.abs(here-middle) > limit("depth.off")) & (apart < limit("depth.agree")) & ~told[:, limb:limb+1]
        far = np.where(wrong, np.abs(here-middle), 0.)           # Of a joint that nobody read, nothing is known.
        for found in _stretches(wrong.any(1), shot.at):
            if len(found) < min(3, len(shot.at)):
                continue
            k = max(found, key=lambda i: far[i].max())
            end = int(far[k].argmax())
            part = (("elbow", "wrist") if limb < 2 else ("knee", "ankle"))[end]
            side = name.split("-")[0]
            words = lambda v: f"{abs(v):.2f} m {'before' if v > 0 else 'behind'}"  # noqa: E731
            first, last = int(shot.at[found[0]])+shot.start, min(int(np.ceil(shot.at[found[-1]]))+shot.start+1, shot.end)
            rows.append(dict(
                kind="depth", limb=name, frame=_frame(shot, k), startFrame=first, endFrame=last, weight=.5*len(found),
                text=f"The {side} {part} is {words(here[k, end])} the {'shoulder' if limb < 2 else 'hip'}, the reader says {words(middle[k, end])}. "
                     "Look which one is nearer to the camera. A depth note settles it.",
                # The note takes both joints. With one of them read, there is none to offer.
                **(dict(notes=[dict(kind="depth", startFrame=first, endFrame=last, limb=name, middle=round(float(middle[k, 0]), 2),
                                    end=round(float(middle[k, 1]), 2))]) if np.isfinite(middle[k]).all() else {})))
    return rows


def passages(found, front, gap=15):
    """Times a hand is in the head, put together where it comes out on the other side and goes back through. found: (start, end) rows,
    front: metres the wrist is before the head, per frame. Gives start, end and the longest stretch on the other side, or None."""
    groups, rows = [], []
    for a, b in found:
        if groups:
            first, last = groups[-1][0][0], groups[-1][-1][1]
            if first and 0 < a-last <= gap and front[last:a].mean()*front[first-1] < 0:
                groups[-1].append((a, b))
                continue
        groups.append([(a, b)])
    for group in groups:
        first, last = group[0][0], group[-1][1]
        if len(group) > 1 and (last == len(front) or front[last]*front[first-1] > 0):
            rows.append((first, last, max(((x[1], y[0]) for x, y in zip(group, group[1:])), key=lambda row: row[1]-row[0])))
        else:
            rows += [(a, b, None) for a, b in group]
    return rows


def body_rows(fit, skin):
    """Feet that slide, limbs in each other, hands in the trunk, and hands that nobody saw."""
    import numpy as np
    import torch
    import motion_follow_solve as solver
    start, rows = fit.shot.start, []
    with torch.no_grad():
        world, xyz = solver.pose(fit.p, fit.root, fit.q, fit.size)
        soles, legs = solver.sole(world, xyz).numpy(), solver.in_legs(world, xyz).flatten(1).amax(1).numpy()
        head = solver.in_head(world, xyz).flatten(2).amax(2).numpy()
        xyz = fit.own_frames(xyz)
    window = lambda a, b: dict(startFrame=start+a, endFrame=start+b)  # noqa: E731
    for k, side in enumerate(("left", "right")):
        for row in solver.slides(soles[:, k]):
            if row["metres"] < limit("slide"):
                continue
            a, b = row["startFrame"], row["endFrame"]
            rows.append(dict(
                kind="slide", side=side, frame=start+(a+b)//2, **window(a, b), metres=round(row["metres"], 3), weight=row["metres"]*40,
                text=f"The {side} foot is on the floor and slides {row['metres']*100:.0f} cm. If it stands there, add a stand note, with on toes or heel if only "
                     "that end of it stays; if it is in the air, an air note.", notes=[dict(kind="stand", side=side, **window(a, b)),
                                                            dict(kind="air", side=side, height=.03, **window(a, b))]))
        front = (xyz[:, solver.ARMS[k][3], 2]-xyz[:, solver.HEAD, 2]).numpy()
        for a, b, other in passages(solver.runs(head[:, k] > limit("inside")), front):
            if other:
                # A note for each of the two moments alone would leave the hand on the wrong side between them, and nothing would say so.
                here, there = ("before", "behind") if front[a-1] > 0 else ("behind", "before")
                way = [dict(kind="depth", limb=side+"-arm", middle=middle, end=end, **window(a, b)) for middle, end in ((.15, .2), (-.15, -.2))]
                rows.append(dict(
                    kind="hand-in-head", side=side, frame=start+(other[0]+other[1])//2, **window(a, b), weight=4., metres=round(float(head[a:b, k].max()), 3),
                    text=f"The {side} hand goes through the head: {here} it at first, {there} it on the frames {start+other[0]} to {start+other[1]-1}, then back. "
                         "Look on which side it is in the picture and hold it there with one depth note over all these frames.",
                    notes=way if here == "before" else way[::-1]))
                continue
            rows.append(dict(kind="hand-in-head", side=side, frame=start+a+int(head[a:b, k].argmax()), **window(a, b), weight=3.,
                             metres=round(float(head[a:b, k].max()), 3), text=f"The {side} hand is {head[a:b, k].max()*100:.0f} cm inside the head or neck. "
                             "Say with a depth note how far in front of the shoulder it is.",
                             notes=[dict(kind="depth", limb=side+"-arm", middle=.15, end=.2, **window(a, b))]))
        for part in ("hand", "forearm"):
            deep = skin[side, part]
            for a, b in solver.runs(deep > limit("inside")):
                if b-a >= 3:
                    rows.append(dict(kind="hand-in-body", side=side, part=part, frame=start+a+int(deep[a:b].argmax()), **window(a, b), weight=2.,
                                     metres=round(float(deep[a:b].max()), 3), text=f"The {side} {part} is {deep[a:b].max()*100:.0f} cm inside the trunk. "
                                     "If the hand rests on the body, say so with a hand note; if not, a depth note keeps it away.",
                                     notes=[dict(kind="hand", side=side, place="body", **window(a, b))]))
        guess = (fit.hidden[:, k] > .5).numpy() & (fit.back[:, k] == 0).numpy()
        for a, b in solver.runs(guess):
            if b-a >= 3:
                rows.append(dict(kind="hidden-hand", side=side, frame=start+(a+b)//2, **window(a, b), weight=1.5,
                                 text=f"Nobody saw the {side} hand here, so it went behind the body. Say where it is: behind-back, on the belt, on the "
                                      "body, or away from it with a depth note.", notes=[
                                     dict(kind="hand", side=side, place=place, **window(a, b)) for place in ("behind-back", "belt", "body")]))
    for a, b in solver.runs(legs > limit("inside")):
        rows.append(dict(kind="leg-in-leg", frame=start+a+int(legs[a:b].argmax()), **window(a, b), metres=round(float(legs[a:b].max()), 3), weight=3.,
                         text=f"One leg is {legs[a:b].max()*100:.0f} cm inside the other. Look which one is nearer to the camera and say it with a depth note.",
                         notes=[dict(kind="depth", limb="left-leg", middle=.1, end=.1, **window(a, b))]))
    changed = np.nan_to_num(fit.changed.mean(1)).max(0) >= limit("sides.changed")
    for found in _stretches(changed, fit.shot.at):
        a, b = int(fit.shot.at[found[0]]), int(np.ceil(fit.shot.at[found[-1]]))+1
        k = (a+b)//2 if (a+b)//2 < fit.n else a
        way = [round(float((v+180) % 360-180)) for v in fit.way[k]-float(fit.frame_yaw[k])]
        rows.append(dict(kind="sides", frame=start+min((a+b)//2, fit.n-1), **window(a, min(b, fit.n)), weight=1.+.1*len(found),
                         text=f"Left and right were read the other way round here and were changed back: the pelvis faces {way[0]} degrees, the chest "
                              f"{way[1]} (0 to the camera, 90 to the right edge, 180 away). If the person faces another way, give a facing note.",
                         notes=[dict(kind="facing", frame=start+min((a+b)//2, fit.n-1), pelvis=way[0], chest=way[1])]))
    return rows


def turn_rows(fit):
    """Stretches in which the person may as well face another way: a back is often read as a front, by every pass."""
    import numpy as np
    start, at, rows = fit.shot.start, fit.shot.at, []
    for found in _stretches(fit.surer.min(1) < limit("turn.sure"), at):
        if len(found) < 3:
            continue
        near = np.round(at[found]).astype(int).clip(0, fit.n-1)
        # Told as seen from the camera, like the notes.
        way, others = fit.way.numpy()[near]-fit.frame_yaw[near, None], fit.other[found]-fit.yaw[found, None]
        k = int(np.abs((others-way+180) % 360-180).sum(1).argmax())
        taken, other = ([round(float((v+180) % 360-180)) for v in row] for row in (way[k], others[k]))
        frame = _frame(fit.shot, found[k])
        rows.append(dict(
            kind="turn", frame=frame, startFrame=int(at[found[0]])+start,
            endFrame=min(int(np.ceil(at[found[-1]]))+start+1, fit.shot.end), weight=5.+.1*len(found),
            text=f"The reading allows two ways to face here. Taken: pelvis {taken[0]} and chest {taken[1]} degrees (0 to the camera, 90 to the right edge, 180 "
                 f"away). The other: about {other[0]} and {other[1]}. Look whether the picture shows the chest or the back. If it is the other way, say with a "
                 "facing note how the person stands, and with more of them at the start and the end of the turn. Do this before any note on arms or legs.",
            notes=[dict(kind="facing", frame=frame, pelvis=other[0], chest=other[1])]))
    return rows


def unmet_rows(shot, seen):
    """Notes that the answer does not follow. seen: the answer in the pictures, see drawn."""
    import numpy as np
    from motion_follow_solve import POINTS as MARK
    rows = []

    def add(note, frame, text, weight, **more):
        a, b = max(note.get("startFrame", frame), shot.start), min(note.get("endFrame", frame+1), shot.end)
        rows.append(dict(
            kind="unmet-note", frame=min(max(frame, a), b-1), startFrame=a, endFrame=b, weight=weight, note=plain(note), **more,
            text=text+" Look whether the note is right, also against the other notes near it. If it is, say the same on the pictures before and after it."))
    for note in shot.noted("facing"):
        way = seen["faces"][shot.nearest(note["frame"])]
        off = [abs((float(v)-note[part]+180) % 360-180) for v, part in zip(way, ("pelvis", "chest"))]
        if max(off) > limit("note.facing"):
            add(note, note["frame"], "The facing note is not met: asked for pelvis {:.0f} and chest {:.0f} degrees, the answer has {:.0f} and {:.0f}.".format(
                note["pelvis"], note["chest"], *way), 4.+max(off)/60)
    for note in shot.noted("points"):
        k = shot.nearest(note["frame"])
        for name, xy in note["points"].items():
            off = float(np.linalg.norm(seen["marks"][k, MARK[name]]-xy))/shot.trunk
            if off > limit("note.points"):
                add(note, note["frame"], f"The {_words(name)} is {off*100:.0f} % of the trunk's length away from the place in the points note.", 3.+off, joint=name)
    for note in shot.noted("depth"):
        inside = np.flatnonzero(shot.shown(note))
        near = seen["nearer"][inside, LIMBS.index(note["limb"])]
        off = np.abs(near-[note["middle"], note["end"]]).max(1)
        if off.mean() > limit("note.depth"):
            k = int(off.argmax())
            add(note, _frame(shot, inside[k]), "The depth note for the {} is not met: asked for {:+.2f} and {:+.2f} m, the answer has "
                "{:+.2f} and {:+.2f} there.".format(note["limb"].replace("-", " "), note["middle"], note["end"], *near[k]), 3.+float(off.mean()), limb=note["limb"])
    return rows


def camera_rows(shot, before, after, given=()):
    """A camera that went elsewhere when a shot was fitted again. The earlier answer is as good a witness as the new one,
    except where somebody has said since what is right."""
    moved = dict(focalPixels=abs(after[0]/before[0]-1) >= limit("camera.focal"), pitch=abs(after[1]-before[1]) >= limit("camera.turn"),
                 roll=abs(after[2]-before[2]) >= limit("camera.turn"))
    if not any(moved.values()) or any(moved.get(name) for name in given):
        return []
    return [dict(kind="camera", shot=shot.number, frame=shot.start, startFrame=shot.start, endFrame=shot.end, weight=4.5,
                 text=f"The camera of this shot was focalPixels {before[0]:.0f}, pitch {before[1]:.1f}, roll {before[2]:.1f} before and is {after[0]:.0f}, {after[1]:.1f}, {after[2]:.1f} now. Only one can be "
                      "right. Compare upright edges and the floor in the picture, or the size of the person at both ends of a walk, and give the right one in cameras.")]


def flip_rows(fit):
    """Wrists, elbows, ankles and knees that change their distance from the camera in one frame and hardly move in the picture."""
    import torch
    import motion_follow_solve as solver
    start, rows = fit.shot.start, []
    with torch.no_grad():
        z = fit.own_frames(solver.pose(fit.p, fit.root, fit.q, fit.size)[1])[..., 2].numpy()
    for row in fit.flips():
        name, t, (base, *chain) = LIMBS[row["limb"]], row["frame"], (solver.ARMS[row["limb"]][1:] if row["limb"] < 2 else solver.LEGS[row["limb"]-2][:3])
        part = f"{name.split('-')[0]} {(('elbow', 'wrist') if row['limb'] < 2 else ('knee', 'ankle'))[row['part']]}"
        before = [round(float(v), 2) for v in z[t-1, chain]-z[t-1, base]]
        rows.append(dict(
            kind="flip", limb=name, frame=start+t, startFrame=start+t-1, endFrame=start+t+1, weight=2.+5*abs(row["depth"]),
            depthCm=round(row["depth"]*100), pictureCm=round(row["picture"]*100),
            text=f"The {part} comes {abs(row['depth'])*100:.0f} cm {'nearer to' if row['depth'] > 0 else 'farther from'} the camera in one frame and moves only "
                 f"{row['picture']*100:.0f} cm in the picture. One side of this jump is probably the wrong one of two mirrored answers. Look whether the limb "
                 "points to the camera before and after it. A depth note for the wrong side settles it.",
            notes=[dict(kind="depth", startFrame=start+t, endFrame=start+t+1, limb=name, middle=before[0], end=before[1])]))
    return rows


def spin_rows(fit):
    """Upper arms that turn about themselves in one frame. Elbow and wrist are where they should be, a stick figure looks right, and a skin flickers."""
    import torch
    import motion_follow_solve as solver
    start, rows = fit.shot.start, []
    with torch.no_grad():
        turned = solver.spins(solver.pose(fit.p, fit.root, fit.q, fit.size)[0]).numpy()
    for k, side in enumerate(("left", "right")):
        for a, b in solver.runs(near_any(abs(turned[:, k]) > limit("spin.told"), 5)):
            t = a+int(abs(turned[a:b, k]).argmax())
            rows.append(dict(kind="spin", side=side, frame=start+t+1, startFrame=start+a, endFrame=start+b+1, degrees=round(float(turned[t, k])), weight=1.+abs(float(turned[t, k]))/60,
                             text=f"The {side} upper arm turns about itself by {abs(turned[t, k]):.0f} degrees in one frame. The forearm does not come along, so elbow and wrist are in "
                                  "place and only a skin shows it. Key this hand over these frames with motion_keyframe and this take as base."))
    return rows, {side: int((abs(turned[:, k]) > limit("spin.counted")).sum()) for k, side in enumerate(("left", "right"))}


def near_any(mask, near):
    """True wherever something is true within so many frames."""
    import numpy as np
    return np.convolve(mask, np.ones(2*near+1))[near:near+len(mask)] > .5


def unseen_rows(shot):
    """Pictures in which no pass found a person with shoulders and hips. The movement there is only a guess."""
    import numpy as np
    import motion_follow_solve as solver
    rows, empty = [], ~shot.there
    if shot.others is not None:
        empty[shot.others] = False                               # A reading that lies on somebody else has a row of its own.
    # Places that somebody gave settle a picture.
    empty[[shot.nearest(note["frame"]) for note in shot.noted("points")]] = False
    for a, b in solver.runs(empty):
        first = shot.start+min(int(np.floor(shot.at[a-1]))+1 if a else 0, shot.count-1)
        last = max(first+1, shot.start+(int(np.ceil(shot.at[b])) if b < len(shot.at) else shot.count))
        rows.append(dict(
            kind="unseen", frame=(first+last-1)//2, startFrame=first, endFrame=last, pictures=b-a, weight=4.+.5*(b-a),
            text=f"Nobody was read in {b-a} picture{'s' if b-a > 1 else ''} here, so the movement is made up from the pictures around. If the person is visible, "
                 "give some joints with points notes, one for every picture that counts. If nobody is there, end the shot before with --cuts.", notes=[]))
    return rows


def seconds(shot, first, last):
    """Seconds of the film from picture to picture, both included, as a player shows them."""
    a, b = shot.at[first]+shot.start, min(shot.at[last]+1, shot.count)+shot.start
    return f"{a/30:.1f} to {b/30:.1f} s", float(b-a)/30


def travel_rows(shot, f):
    """A camera that moves. The fit takes it as still, so its way becomes a way of the person. A shake is averaged out before. (rows, degrees),
    degrees None where the background was lost too often to tell, and the rest of the shot shows no movement either. With a path the fit goes along with
    the camera, and there is nothing to warn of."""
    import numpy as np
    # A shot that goes over more than a picture has its way in went, and steady is empty.
    far = shot.path is None and shot.went is not None and np.isfinite(shot.went).all()
    way, half = shot.went/f if far else aims(shot, f), min(limit("camera.calm")*30, shot.count/2)/2
    if shot.path is not None:
        way = np.stack([np.interp(shot.at, np.arange(shot.count), v) for v in (shot.path[:, 3:6]-shot.path[:, :3]).T], 1)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
    calm = np.stack([way[abs(shot.at-t) <= half+1e-6].mean(0) for t in shot.at])
    if far:
        apart = np.degrees(np.linalg.norm(calm[:, None]-calm[None], axis=-1))
    else:
        calm /= np.linalg.norm(calm, axis=1, keepdims=True)
        apart = np.degrees(2*np.arcsin(np.clip(np.linalg.norm(calm[:, None]-calm[None], axis=-1)/2, 0, 1)))
    most = float(apart.max())
    if shot.path is not None or most <= limit("camera.moves" if shot.count >= 30*limit("camera.short") else "camera.movesInShort"):
        if shot.path is not None or shot.followed is None or (~shot.followed).mean() <= limit("background.lost"):
            return [], most
        lost = np.flatnonzero(~shot.followed)
        return [dict(kind="camera", frame=_frame(shot, int(lost[0])), startFrame=shot.start, endFrame=shot.end, weight=3.,
                     text=f"Nobody could see whether the camera of this shot moved: in {len(lost)} of its {len(shot.followed)} pictures the background was lost, because it is plain or "
                          "covered. If the camera stood still, nothing is wrong. If it moved, places and steps of this take are not to be trusted.")], None
    a, b = sorted(np.unravel_index(int(apart.argmax()), apart.shape))
    return [dict(kind="camera", frame=_frame(shot, b), startFrame=shot.start, endFrame=shot.end, weight=3.+most/10,
                 text=f"The camera of this shot moves: from {shot.at[a]+shot.start:.0f} to {shot.at[b]+shot.start:.0f} the middle of the picture goes over the background by about {most:.0f} "
                      "degrees. The fit takes the camera as still, so places and steps of the person may be wrong. Use the take for its poses, or a part of the film in "
                      "which the camera rests.")], most


def legs_rows(shot):
    """Legs that are outside the picture. The reader gives them all the same, too short, and is not sure. (rows, seconds of each leg)"""
    import warnings
    import numpy as np
    from motion_follow_solve import stood
    raw = np.einsum("kij,akpj->akpi", np.linalg.inv(shot.steady), np.concatenate([shot.points[..., :2], np.ones((*shot.points.shape[:3], 1))], -1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        places, sure = np.nanmedian(raw[..., :2]/raw[..., 2:], 0), np.nanmedian(shot.points[..., 3], 0)
        beyond = ((places < 0) | (places > np.asarray(shot.size, float))).any(-1)
        out = beyond & (sure < limit("legs.unsure"))
    missing, long, words = {}, dict(left=0., right=0.), []
    for side, marks in (("left", (27, 29, 31)), ("right", (28, 30, 32))):
        # A reader that wavers for a few pictures has not seen the foot, as long as the foot stays outside. Two notes with a gap would make the hips bob.
        stretches = []
        for found in _stretches(out[:, marks].all(1) & shot.there, shot.at):
            if stretches and beyond[stretches[-1][-1]:found[0]+1, :][:, marks].all():
                stretches[-1] = [*stretches[-1], *found]
            else:
                stretches.append(found)
        for found in stretches:
            text, length = seconds(shot, found[0], found[-1])
            long[side] += length
            missing.setdefault(side, []).append((text, found))
    if not missing:
        return [], long
    for side, parts in missing.items():
        words.append(f"the {side} leg from "+", ".join(text for text, _ in parts))
    found = [k for parts in missing.values() for _, pictures in parts for k in pictures]
    span = lambda pictures: (int(shot.at[min(pictures)])+shot.start, min(int(np.ceil(shot.at[max(pictures)]))+shot.start+1, shot.end))  # noqa: E731
    first, last = span(found)
    row = dict(kind="unseen", frame=(first+last-1)//2, startFrame=first, endFrame=last, weight=3.+max(long.values())/10)
    ankle, known = dict(left=27, right=28), stood(shot)
    if all(known[pictures, ankle[side]].all() for side, parts in missing.items() for _, pictures in parts):
        return [dict(row, text=f"The feet are outside the picture: {' and '.join(words)}. The legs are filled in standing there, as your notes say. What they really do nobody saw.",
                     notes=[])], long
    # The same frames of both legs make one note.
    windows, half = {}, ""
    beside = {side: np.isin(np.arange(len(out)), [k for _, pictures in parts for k in range(pictures[0], pictures[-1]+1)]) for side, parts in missing.items()}
    for side, parts in missing.items():
        for _, pictures in parts:
            if not known[pictures, ankle[side]].all():
                windows.setdefault(span(pictures), []).append(side+"-leg")
    if len(beside) > 1:
        for side, other in (("right", "left"), ("left", "right")):
            # A few pictures more in one note than in the other do no harm.
            for found in _stretches(beside[side] & beside[other] & known[:, ankle[other]] & ~known[:, ankle[side]], np.arange(len(out)), 1.):
                if len(found) > 2:
                    half += (f" Your notes let the {other} leg stand, but not the {side} leg, which is outside too from {seconds(shot, found[0], found[-1])[0]}. Its reading still counts there. It is "
                             "too short, and with it the person comes out too near to the camera.")
    notes = [{"kind": "ignore", "startFrame": a, "endFrame": b, "limbs": limbs, "as": "standing"} for (a, b), limbs in windows.items()]
    return [dict(row, text=f"The feet are outside the picture: {' and '.join(words)}. What the legs do there is made up, and the height of the hips with them. Does the person sit or stand? "
                           "Look at the picture. Only for somebody who stands take these notes, all of them together, and give the feet stand notes."+half, notes=notes[:12])], long


def other_rows(shot):
    """A reading that lies on somebody else: the trunk goes faster than a body can, or the passes are on two people. (rows, frames)"""
    import warnings
    import numpy as np
    from motion_follow_solve import Rooms
    # Where the camera turns, everybody goes through the picture.
    places = shot.points[..., :2] if shot.path is None else Rooms(shot.path, shot.at, shot.size).still(shot.points[..., :2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        trunks = places[:, :, [11, 12, 23, 24]].mean(2)/shot.trunk
        one = np.nanmedian(trunks, 0)
        apart = np.nanmax(np.linalg.norm(trunks[:, None]-trunks[None], axis=-1), (0, 1))
    there = np.flatnonzero(shot.there & np.isfinite(one).all(1))
    wrong = shot.there & (np.nan_to_num(apart) > limit("other.apart"))
    if len(there) > 2:
        speed = np.diff(one[there], axis=0)/np.maximum(np.diff(shot.at[there]), 1.)[:, None]
        wrong[there[1:-1][np.linalg.norm(np.diff(speed, axis=0), axis=1) > limit("other.jump")]] = True
    frames = sorted({_frame(shot, int(k)) for k in np.flatnonzero(wrong)})
    if not frames:
        return [], []
    return [dict(kind="unseen", frame=frames[0], startFrame=frames[0], endFrame=frames[-1]+1, pictures=len(frames), weight=6.,
                 text=f"The reading probably lies on somebody else, or jumps to another place, at the frames {', '.join(map(str, frames[:8]))}{' and more' if len(frames) > 8 else ''}: the trunk "
                      "goes faster there than a body can, or the passes of the reader do not agree on a person. Look at the pictures before and after. Read the film again "
                      "with another cut or with --crop around the right person, or leave these frames out. A note does not help here.", notes=[])], frames


def film_rows(shot, camera):
    """What only shows from the readings and not from the answer. These rows are newer than the others and come after them."""
    moving, degrees = travel_rows(shot, float(camera[0]))
    legs, long = legs_rows(shot)
    other, frames = other_rows(shot)
    rows = moving+legs+other
    for row in rows:
        row["shot"] = shot.number
    camera = dict(cameraDegrees=None, backgroundLost=True) if degrees is None else dict(cameraDegrees=round(degrees, 1))
    return rows, dict(shot=shot.number, **camera, legsOutsideSeconds={side: round(value, 1) for side, value in long.items()}, otherPersonFrames=frames[:20],
                      **({} if shot.path is None else {"cameraPath": True}))


def end_rows(edges, short):
    """A film that ends before its time, as motion_film.shortness tells it. It stands where the take ends, before the other rows about the film."""
    end = edges[-1][1]
    return [dict(kind="unseen", shot=len(edges)-1, frame=end-1, startFrame=end-1, endFrame=end, weight=99., priority=True, text=short, notes=[])] if short else []


def listed(look, newer):
    """The rows of the answer and those of follow.json, the heaviest first. What is said about the film itself comes after the others and pushes none of
    them out: programs that are older than these rows read some of the 24."""
    look, newer = (sorted(rows, key=lambda row: (not row.get("priority"), -row["weight"])) for rows in (look, newer))
    look, newer = ([{key: value for key, value in row.items() if key not in ("weight", "priority")} for row in rows] for rows in (look, newer))
    return look[:24]+newer[:MORE_ROWS], look[:200]+newer


def idle_rows(shot, camera):
    """Notes that changed nothing."""
    import motion_follow_solve as solver
    rows = []
    for note in solver.idle(shot, camera):
        first = note.get("startFrame", note.get("frame"))
        rows.append(dict(
            kind="note-without-effect", frame=first, startFrame=first, endFrame=note.get("endFrame", first+1), weight=1.2,
            text=f"Without this {note['kind']} note the fit of this shot would be asked for the same. Either it is taken that way anyway, or another note "
                 "decides here, or nothing was read that the note could confirm: then give places with points notes. Correct it or leave it out.",
            note=note, notes=[]))
    return rows


def move_rows(shot, moves):
    """Limbs that went nearer to the camera or farther away and back within a few frames: kept, or taken for a mistake."""
    rows = []
    for row in moves:
        name, first, last = LIMBS[row["limb"]], shot.start+row["startFrame"], shot.start+row["endFrame"]
        part = f"{name.split('-')[0]} {(('elbow', 'wrist') if row['limb'] < 2 else ('knee', 'ankle'))[row['part']]}"
        far = row["peak"][row["part"]]-row["between"][row["part"]]
        values = row["between" if row["kept"] else "peak"]
        rows.append(dict(
            kind="fast-depth", limb=name, frame=shot.start+row["frame"], startFrame=first, endFrame=last, kept=row["kept"],
            depthCm=round(far*100), weight=2.5+5*abs(far),
            text=f"The {part} went {abs(far)*100:.0f} cm {'nearer to' if far > 0 else 'farther from'} the camera and back within {last-first} "
                 f"frame{'s' if last-first > 1 else ''}. "
                 + ("The reading shows it too, so it was kept. If the limb does not do that, add this depth note." if row["kept"] else
                    "Neither the depth reading nor the size of the palm shows it, so it was smoothed away. If it is a real movement, like a punch at "
                    "the camera, add this depth note for the frames in which the limb is there."),
            notes=[dict(kind="depth", startFrame=shot.start+row["frame"] if not row["kept"] else first,
                        endFrame=shot.start+row["frame"]+1 if not row["kept"] else last, limb=name, middle=values[0], end=values[1])]))
    return rows


def doubt_rows(shot, doubts):
    """Limbs that two starts put in different places at about the same cost."""
    rows = []
    for row in doubts:
        name, first, last = LIMBS[row["limb"]], shot.start+row["startFrame"], shot.start+row["endFrame"]
        side, part, base = name.split("-")[0], *(("elbow", "shoulder") if row["limb"] < 2 else ("knee", "hip"))
        end = "wrist" if row["limb"] < 2 else "ankle"
        rows.append(dict(
            kind="either-way", limb=name, frame=(first+last)//2, startFrame=first, endFrame=last, weight=.4*(last-first),
            text=f"The picture allows two answers for the {name.replace('-', ' ')}. Taken: {part} {row['here'][0]:+.2f} m and {end} {row['here'][1]:+.2f} m "
                 f"from the {base} towards the camera. The other: {row['there'][0]:+.2f} and {row['there'][1]:+.2f}. If the other looks right, add its depth note.",
            notes=[dict(kind="depth", startFrame=first, endFrame=last, limb=name, middle=row["there"][0], end=row["there"][1])]))
    return rows


def drawn(fit):
    """The answer as every picture would show it: the places of the 33 marks in pixels, how far elbow and wrist or knee and
    ankle are from the shoulder or hip towards the camera, and the way pelvis and chest face. Both in the terms of the notes."""
    import numpy as np
    import torch
    import motion_follow_solve as solver
    with torch.no_grad():
        world, xyz = solver.pose(fit.p, fit.root, fit.q, fit.size)
        marks = solver.project(fit.own(fit.picked(solver.SPOTS(world, xyz))), fit.camera, fit.middle).numpy()
        xyz = fit.own(fit.picked(xyz)).numpy()
    back = np.einsum("kij,kmj->kmi", np.linalg.inv(fit.shot.steady), np.concatenate([marks, np.ones_like(marks[..., :1])], -1))
    chains = [arm[1:] for arm in solver.ARMS]+[leg[:3] for leg in solver.LEGS]
    nearer = np.stack([xyz[:, chain[1:], 2]-xyz[:, chain[:1], 2] for chain in chains], 1)
    across = np.stack([xyz[:, a]-xyz[:, b] for a, b in ((solver.LEGS[0][0], solver.LEGS[1][0]), (solver.ARMS[0][1], solver.ARMS[1][1]))], 1)
    return dict(frames=fit.shot.at+fit.shot.start, marks=back[..., :2]/back[..., 2:], nearer=nearer,
                faces=np.degrees(np.arctan2(-across[..., 2], across[..., 0])))


def examine(shot, answer, skin):
    """Everything the report says about one shot, from its answer alone, and where the answer is in the pictures."""
    import numpy as np
    import torch
    import motion_follow_solve as solver
    fit = solver.Fit(shot, answer.camera, (1e6,)*5)
    fit.p, fit.root, fit.q, fit.contact = (torch.tensor(getattr(answer, key)) for key in ("p", "root", "q", "contact"))
    with torch.no_grad():
        parts = {k: round(float(v), 1) for k, v in fit.terms(fit.p, fit.root, fit.q, fit.camera, fit.size)[0].items()}
    slid, deep = solver.faults(fit)
    off = fit.miss()[shot.there, 11:33]
    facts = {key: value for key, value in answer.facts.items() if key not in ("roll", "size", "placedBy", "moved", "beside")}
    moves = move_rows(shot, facts.pop("moves", ()))
    flips = [row for row in flip_rows(fit) if not any(
        move["limb"] == row["limb"] and move["startFrame"] <= row["frame"] <= move["endFrame"] for move in moves)]
    spun, facts["framesWithSpinningArm"] = spin_rows(fit)
    rows = (unseen_rows(shot)+picture_rows(fit)+depth_rows(fit)+body_rows(fit, skin)+turn_rows(fit)+moves+flips+spun+idle_rows(shot, answer.camera)
            + doubt_rows(shot, facts.pop("doubts", ())))
    seen = drawn(fit)
    unmet = unmet_rows(shot, seen)
    given = {(row["joint"], shot.nearest(row["frame"])) for row in unmet if "joint" in row}
    rows = [row for row in rows if row["kind"] != "picture" or (row["joint"], shot.nearest(row["frame"])) not in given]+unmet
    for row in rows:
        row["shot"] = shot.number
    total = sum(parts.values())
    return dict(shot=shot.number, startFrame=shot.start, endFrame=shot.end, pictures=len(shot.at),
                picturesWithPerson=int(shot.there.sum()), cost=round(total, 1),
                costPerFrame=round(total/shot.count, 2), parts=parts, offPicturePercentOfTrunk=round(float(np.nanmedian(off))*100, 1),
                slidesCm=round(slid, 1), deepestCrossingCm=round(deep, 1), notes=len(shot.notes),
                camera=dict(zip(CAMERA, (round(float(v), 3) for v in answer.camera))),
                proportions=dict(zip(solver.PROPORTIONS, (round(float(v), 3) for v in answer.proportions))), **facts), rows, seen


def asked_for(args, number, shot, path=None, room=None):
    """What the answer of a shot depends on, besides the readings. shot: its first frame and the one after its last. path: its camera, if it was given.
    A path is named only where there is one: this is compared with what an earlier answer was asked for, and with one more name every old answer would be fitted again."""
    cameras = {row.get("shot"): {k: v for k, v in row.items() if k != "shot"} for row in args.get("cameras", ())}
    return dict(camera=cameras.get(number, cameras.get(None, {})) if path is None else {}, proportions={k: v for k, v in args.get("proportions", {}).items() if k != "whole" or path is not None},
                notes=[plain(note) for note in about(args.get("notes", ()), *shot)], **({} if path is None else {"cameraPath": path_digest(path)}),
                **({"samePersonAs": args["samePersonAs"]} if path is not None and "samePersonAs" in args else {}),
                **({"people": room.signature(number)} if room and path is not None else {}))


def remember(answer, roll):
    """The roll that somebody gave goes into the file of the answer. A later round starts from the camera that has it, also if the request no longer names it, and
    has to read the pictures as tilted as this one did."""
    if roll:
        answer.facts["roll"] = roll


def given_before(answer, before):
    """That roll, or the one that an older engine was asked for."""
    return answer.facts.get("roll", before["camera"].get("roll"))


def follow(job, args, progress):
    """Fit, join, measure the saved take, publish."""
    import time
    import numpy as np
    import torch
    from compose import FPS, derive, skeleton
    from engine import arrays, timed
    from kimodo.exports.motion_io import save_kimodo_npz
    import motion_follow_solve as solver
    import motion_follow_room as near
    from motion_hyperlink import sha256
    from motion_quality import evidence, motion_profile
    import motion_surface
    from plugin import save, source
    film = motion_film.is_film(args["source"])
    path, short = motion_film.read(job, args, progress) if film else (None, "")
    progress("reading the pictures' readings")
    path = path or source(args["source"], {".npz"})
    readings, digest = load(path), sha256(path)
    validate(args, readings["count"])
    edges = readings["shots"]
    discarded = np.zeros(readings["points"].shape[:2], bool)
    answers, before = load_answers(source(args["previous"], {".npz"}), digest, edges, discarded) if "previous" in args else ({}, {})
    if "previous" in args:
        missing_source = [k for k, answer in answers.items() if answer.path is not None and answer.camera_job is None]
        for k, original in near.previous_requests(args["previous"], missing_source).items():
            answers[k].camera_job = near.camera_job(original.get("cameraPath", ""))
    for name, numbers in (("shots", args.get("shots", ())), ("cameras", [row["shot"] for row in args.get("cameras", ()) if "shot" in row])):
        _require(all(k < len(edges) for k in numbers), f"{name}: the readings have the shots 0 to {len(edges)-1}")
    draft = args.get("effort", "final") == "draft"
    part, views = seen_from(args["cameraPath"], readings, digest) if "cameraPath" in args else ("", None)
    paths, without = given_path(args["cameraPath"], edges, views) if "cameraPath" in args else ({}, {})
    for row in args.get("cameras", ()) if paths else ():
        _require(row["shot"] not in paths if "shot" in row else without, f"cameraPath gives the whole camera of {'shot '+str(row['shot']) if 'shot' in row else 'every shot'}, and "
                 "cameras gives values for it too. Leave one of them out")
    # Somebody else of the film may be in this room already. With a sentence in part nobody knows which part of the picture the path means.
    room = near.Room(args["cameraPath"] if not part else "", readings, digest, paths, args.get("proportions", {}).get("whole"),
                     args.get("samePersonAs"), args.get("notes", ())) if paths else None
    asked = {k: asked_for(args, k, shot, paths.get(k), room) for k, shot in enumerate(edges)}
    # A fit that knew only the camera can be rewritten without fitting it again.
    for k, answer in answers.items():
        if "placedBy" not in answer.facts and "cameraPath" in before[k] and "people" in asked[k] and "people" not in before[k]:
            before[k]["people"] = asked[k]["people"]
    # A draft does not stand for the final answer that is asked for now.
    new = [k for k in sorted(answers) if asked[k] != before[k] or not draft and answers[k].facts["effort"] == "draft"]
    todo = sorted(args.get("shots", new if answers else range(len(edges))))
    # A shot that had an answer without a path goes on without one. Any other has to have its camera there: beside shots that stand in a given world, one
    # that does not would be in a wrong place and look like the rest.
    missing = [k for k in todo if k in without and (k not in before or "cameraPath" in before[k])] or ([] if paths else list(without))
    _require(not missing, f"{without[missing[0]]}. A shot that is fitted needs its whole camera there. Leave the shot out with shots, or give its camera too" if missing else "")
    # What is taken over stays what it was asked for, and is told apart from what is asked now.
    left_over = [k for k in new if k not in todo]
    changed_room = {k for k in left_over if any(asked[k].get(key) != before[k].get(key) for key in ("people", "samePersonAs", "cameraPath", "proportions"))}
    asked = {k: asked[k] if k in todo else before[k] for k in sorted({*todo, *answers})}
    # Nothing else would tell: these shots are fitted with one still camera, minutes long, and look like an answer to the same question.
    forgotten = [k for k in todo if "cameraPath" in before.get(k, {}) and "cameraPath" not in asked[k]]
    # An answer that stands in the world of another camera is no start for this one.
    goes_on = {k for k in answers if asked[k].get("cameraPath") == before[k].get("cameraPath") and (not room or room.goes_on(k, answers[k]))}
    rolls = {k: row["camera"].get("roll", given_before(answers[k], before[k]) if k in goes_on else None) for k, row in asked.items()}
    for k in todo if room else ():
        room.refuse(k)
    # A retained shot was fitted with its own readings, even when the new identity would reject them all.
    retained = near.without(readings, discarded) if changed_room or not room else readings
    shots = {}
    for k, row in asked.items():
        start, end = edges[k]
        found = room.seen.get(k) if room else None
        if k in todo:
            mine = (readings["frames"] >= start-1e-6) & (readings["frames"] < end-1e-6)
            discarded[:, mine] = found.taken if found else False
        elif found and "placedBy" not in answers[k].facts and found.taken.any():
            changed_room.add(k)
        use = room.readings if room else readings
        if k not in todo and (not found or k in changed_room):
            use = retained
        shot = shots[k] = cut_out(use, k, row["notes"], paths.get(k) if k in todo else answers[k].path, rolls[k])
        if room:
            if found:
                found.changed = k in changed_room
            room.prepare(k, shot, None if k in todo else answers[k])
        elif shot.path is not None:
            shot.path = near.smaller(shot.path, answers[k].facts.get("size", 1.))
    used = [note for row in asked.values() for note in row["notes"]]
    unused = [note for note in map(plain, args.get("notes", ())) if note not in used]
    effort = DRAFT if draft else 1.
    starts = {k: args.get("starts", 1 if draft or k in goes_on else 2) for k in todo}
    gone = let_go({k: before[k] for k in todo if k in before}, dict(args, notes=[note for note in args.get("notes", ()) if plain(note) in used]))
    plan = planned(shots, todo, effort, starts, goes_on)
    left = lambda turn: f"about {max(1, round(sum(list(plan.values())[turn-1:])))} min left"  # noqa: E731
    if todo:
        progress(f"{len(todo)} shot{'s' if len(todo) > 1 else ''} to fit, {left(1)}. Other CPU jobs wait meanwhile")
    cameras = []
    for turn, k in enumerate(todo, 1):
        say = lambda text: progress(f"shot {k} ({turn} of {len(todo)}, {left(turn)}): {text}")  # noqa: B023, E731
        began, earlier = time.monotonic(), answers[k] if k in goes_on else None
        _, answers[k] = solver.solve(shots[k], asked[k]["camera"], starts=starts[k], effort=effort, before=earlier,
                                     proportions={name: v for name, v in asked[k]["proportions"].items() if name != "whole"}, say=say, tick=getattr(progress, "check_cancel", lambda: None))
        answers[k].facts.update(effort="draft" if draft else "final", seconds=round(time.monotonic()-began, 1))
        remember(answers[k], rolls[k])
        if room and k in paths:
            answers[k].path = paths[k]
            answers[k].camera_job = near.camera_job(args["cameraPath"])
            room.settle(k, shots[k], answers[k])
        if earlier and earlier.path is None:
            cameras += camera_rows(shots[k], earlier.camera, answers[k].camera, asked[k]["camera"])
    progress("joining the shots")
    turned, places, lens = joined(answers, shots)
    sk = skeleton(77)
    motion = derive(turned, places, sk, 0., torch.float32)
    with timed(progress, "exportMs"):
        save_kimodo_npz(str(job/"motion.npz"), motion)
        save(job/"lens.json", lens)
        save_answers(job/"solution.npz", digest, answers, asked, discarded)
    values = arrays(job/"motion.npz")
    progress("looking for frames worth a look")
    skin = {key: depth for key, (depth, _) in motion_surface.depths(values["global_rot_mats"], values["posed_joints"]).items()}
    rows, look, places_seen, at, films, newer = [], cameras, [], 0, [], []
    observed, warnings = [], []
    for k in sorted(answers):
        count = shots[k].count
        row, found, seen = examine(shots[k], answers[k], {key: depth[at:at+count] for key, depth in skin.items()})
        rows.append(dict(row, takeStart=at, fitted=k in todo))
        before, at = places[at-1] if k-1 in answers and answers[k-1].path is not None else None, at+count
        look += found
        places_seen.append(seen)
        observed.append(shots[k].observed)
        more, told = film_rows(shots[k], answers[k].camera)
        warnings.append(any(row["kind"] == "camera" for row in more))
        if room:
            more, told = room.add(k, answers[k], places[at-count:at], before, more, told)
        films.append(told)
        newer += more
    pictures = near.nearest(readings["frames"], np.concatenate([row["frames"] for row in places_seen]))
    np.savez_compressed(job/"drawn.npz", schema=DRAWN, readings=digest, **views_of(readings, answers),
                        **({} if readings["start"] is None else dict(start=readings["start"])),
                        fixed=[[key in asked[k]["camera"] for key in ("focalPixels", "pitch")] for k in sorted(answers)],
                        whole=[asked[k]["proportions"].get("whole", np.nan) for k in sorted(answers)],
                        cameraJob=[answers[k].camera_job or "" for k in sorted(answers)],
                        samePersonAs=[asked[k].get("samePersonAs", "") for k in sorted(answers)],
                        floorNotes=json.dumps([[note for note in asked[k]["notes"] if note["kind"] in ("points", "ignore")] for k in sorted(answers)]),
                        observed=np.concatenate(observed), discarded=discarded.T[pictures], cameraWarning=warnings,
                        **{key: np.concatenate([row[key] for row in places_seen]).astype(np.float32) for key in places_seen[0]})
    newer += end_rows(edges, short)
    motion_film.reworded(args["source"], (*look, *newer))
    shown, written = listed(look, newer)
    placed = [k for k in sorted(answers) if answers[k].path is not None]
    shared = shared_room(readings, [] if part else [answers[k].path for k in placed], bool(room and room.people))
    extra = dict(minutesEstimated=round(sum(plan.values()), 1), **{key: value for key, value in dict(
        notesNoLongerGiven=gone, notFitted=left_over, notesNotUsed=unused).items() if value})
    report = dict(schema=SCHEMA_ID, fps=FPS, frames=len(places), shots=rows, look=written, lookCount=len(look)+len(newer), **extra, film=dict(rules=motion_rules.TABLE["film"]["version"], shots=films,
                                                                                                                    **({"readerModel": readings["model"]} if readings["model"] else {})))
    save(job/"follow.json", report)
    evidence_row = evidence(values, sk, ground=0., contact_source="fitted_to_video")
    return dict(skeleton=sk.name, joints=77, fps=FPS, frames=len(places), clips=[], seams=[], inputs=["video"], unreal=False,
                metrics=evidence_row, profile=motion_profile(values, sk, FPS), shots=rows, look=shown, lookCount=len(look)+len(newer), **extra,
                note=(short+" " if short else "")+(f"The shots {forgotten} had a camera path in previous, and this request has no cameraPath: they were fitted anew with one camera that stands. If "
                      "that was not meant, send the request again with previous as it was and with cameraPath. " if forgotten else "")
                + part+near.sentence(films)+shared+(f"Shots {left_over} kept their earlier fits. Omit shots to apply all changes. " if left_over and room and room.people else
                      f"The shots {left_over} were taken over from previous as they are, though their notes, camera or proportions are new or they are drafts. Name them in shots, or leave shots out. " if left_over else "")
                + (f"{len(unused)} of the notes belong to shots that were not fitted now: see notesNotUsed. " if unused else "")
                + (f"{len(gone)} note{'s' if len(gone) > 1 else ''} of previous are not in this list, so they no longer count: see notesNoLongerGiven. "
                      "notes is always the whole list. " if gone else "")
                + (f"The shots {placed} have the camera of cameraPath and stand where it puts them: no cut moves or turns them. " if placed else "")
                + "The notes of a row are possible answers, take the one that the picture shows; those about legs outside the picture belong together. Frames in look are numbered like the readings"+("." if np.all([row["takeStart"] == row["startFrame"] for row in rows])
                     else ", which is not the take's own count because shots were left out. takeStart says where a shot begins in motion.npz.")
                + " Look at those pictures, add notes and fit again with previous=jobs/<id>/solution.npz"
                + (f" and {'cameraPath='+args['cameraPath'] if 'cameraPath' in args else 'the cameraPath of the earlier request'}" if placed else "")
                + (". See follow.json for more. " if len(look) > 200 else ". All rows are in follow.json. ")
                + motion_film.looking(args, job, shown[0]["frame"] if shown else 0)
                + (f" The film is read already: from now on give source=jobs/{job.name}/{motion_film.NAME} instead of it, without read." if film else ""))
