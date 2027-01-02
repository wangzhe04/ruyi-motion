"""A take that goes on where another one stands: the body, what hands and feet are on, open doors and the things around, from one frame of a job.

The answer is an ordinary first pose with the numbers and the names of that moment, so the stored request says everything itself.
Admission code, standard library only.
"""
import ast
import copy
import json
import math
from pathlib import PurePosixPath
import struct
import zipfile

import motion_library

SCHEMA = dict(type="object", additionalProperties=False, required=["source"], description="Go on from a frame of another job: frame 0 of this take is that moment. "
              "The body stands there, hands and feet keep what they are on, doors stay as far open, and kits, obstacles and objects are taken over unless this "
              "request names its own. Write poses from frame 1 on. Join both afterwards with motion_compose and a short blend, blendFrames 8.", properties=dict(
    source=dict(type="string", minLength=1, maxLength=400, description="real/<id>, jobs/<id>/motion.npz or a take jobs/<id>/02/motion.npz of motion_fit."),
    frame=dict(type="integer", minimum=0, maximum=9599, description="Default its last frame.")))
LIMBS = dict(leftHand="left-hand", rightHand="right-hand", leftFoot="left-foot", rightFoot="right-foot")
TAKEN = "groundMetres", "characterScale"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def frames_of(path):
    """How many frames an NPZ has, from the header alone."""
    with zipfile.ZipFile(path) as file:
        name = next((n for n in ("posed_joints.npy", "local_rot_mats.npy") if n in file.namelist()), None)
        _require(name, f"{path.name} holds no motion.")
        with file.open(name) as data:
            head = data.read(12)
            wide = head[6] > 1
            size = struct.unpack("<I", head[8:12])[0] if wide else struct.unpack("<H", head[8:10])[0]
            text = (b"" if wide else head[10:12])+data.read(size-(0 if wide else 2))
    return int(ast.literal_eval(text.decode("latin1").strip())["shape"][0])


def expand(args, home):
    """The request with `continues` written out as its first pose. Others come back as they are."""
    if "continues" not in args:
        return args
    args = copy.deepcopy(args)
    spec = args.pop("continues")
    _require("base" not in args, "continues starts a new take, base edits an old one. Give one of them.")
    path = PurePosixPath(spec["source"].replace("\\", "/"))
    motion_library.meant(spec["source"])
    if motion_library.real(spec["source"]):
        folder, count = None, motion_library.lookup(spec["source"][5:])["frames"]
    else:
        _require(path.parts[:1] == ("jobs",) and len(path.parts) in (3, 4) and path.name == "motion.npz" and ".." not in path.parts,
                 "continues.source is jobs/<id>/motion.npz of a finished job, from its status files.")
        folder = home/path.parent
        _require((folder/"motion.npz").is_file(), f"continues.source: {path} is not there. Wait until that job is done.")
        count = frames_of(folder/"motion.npz")
    frame = spec.get("frame", count-1)
    _require(frame < count, f"continues.frame is {frame}, that take has the frames 0 to {count-1}.")
    saved = json.loads((folder/"request.json").read_text("utf8")) if folder and (folder/"request.json").is_file() else {}
    plain = saved.get("args", {}) if isinstance(saved.get("args", {}).get("poses"), list) else {}
    named = saved.get("authored") or plain
    if plain and (folder/"edit.json").is_file():
        from motion_hand_arrival import as_solved
        keys = json.loads((folder/"edit.json").read_text("utf8")).get("keys") or {}
        plain, named = as_solved(plain, keys), as_solved(named, keys)
    first = dict(frame=0, name="goes on", pose=dict(source=str(path), frame=frame, place=True))
    if plain:
        first.update(_carried(named, frame))
        args = _things(_holding(args, named, plain, frame), named, plain, folder, frame)
    poses = args.get("poses", [])
    if poses and poses[0].get("frame") == 0:
        given = sorted({"pose", "pelvis", "spine"} & poses[0].keys())
        _require(not given, f"poses[0] gives {' and '.join(given)}, but continues says how frame 0 is. Start your own poses later, at frame 8 for example.")
        first.update(poses.pop(0))
    args["poses"] = [first, *poses]
    return args


def _between(poses, frame):
    """The last pose up to this frame and the first one from it on."""
    return ([row for row in poses if row["frame"] <= frame] or poses[:1])[-1], next((row for row in poses if row["frame"] >= frame), None)


def _carried(named, frame):
    """What carries the body in that frame."""
    before, after = _between(named["poses"], frame)
    return dict(support=[text for text in before["support"] if after is None or text in after.get("support", ())]) if "support" in before else {}


def _holding(args, named, plain, frame):
    """Hands and feet that keep their place on into the poses of this take. Where they are is in the first pose already, so only the hold is said."""
    contacts = list(args.get("contacts", ()))
    for key, joint in LIMBS.items():
        hold = next((c for c in plain.get("contacts", ()) if c["joint"] == joint and c["startFrame"] <= frame < c["endFrame"]), None)
        last = next((row[key] for row in reversed(named["poses"]) if key in row and row["frame"] <= frame), None)
        if hold is None or last is None:
            continue
        until = None
        for row in (row for row in args.get("poses", ()) if key in row):
            if not _same(last, row[key]):
                break
            until = row["frame"]
        if until and not any(c["joint"] == joint and c["startFrame"] <= until for c in contacts):
            contacts.append(dict({k: v for k, v in hold.items() if k in ("joint", "object", "toleranceMetres")}, startFrame=0, endFrame=until+1))
    return dict(args, contacts=contacts) if contacts else args


def _same(a, b):
    """Is this the same place, by name or by numbers?"""
    keys = ("anchor", "offset") if "anchor" in a or "anchor" in b else ("position", "space")
    return all(a.get(k) == b.get(k) for k in keys) and not a.get("hover") and not b.get("hover")


def _things(args, named, plain, folder, frame):
    """The things of that take, as they stand in that frame."""
    own = {row["name"] for row in args.get("objects", ())}
    for key in ("kits", "obstacles", *TAKEN):
        if key in named and key not in args:
            args[key] = copy.deepcopy(named[key])
    where = {}
    if (folder/"objects.json").is_file():
        where = {row["name"]: row for row in json.loads((folder/"objects.json").read_text("utf8"))["objects"]}
    rows, known = args.setdefault("objects", []), {row["name"]: row for row in named.get("objects", ())}
    from motion_kit import Scene
    parts = {kit.called(name) for kit in Scene(named).kits for name in kit.parts}
    for row in plain.get("objects", ()):
        name, state = row["name"], where.get(row["name"])
        if state is None:
            continue
        part = name in parts
        mine = next((r for r in rows if r["name"] == name), None)
        if part or "drive" in known.get(name, {}):
            if mine is None:
                rows.append({**({} if part else {k: copy.deepcopy(v) for k, v in row.items() if k not in ("keys", "held")}), "name": name,
                             "drive": dict(at=_opening(row, state, frame))})
            elif "keys" not in mine:
                mine.setdefault("drive", {}).setdefault("at", _opening(row, state, frame))
        elif name not in own:
            rows.append(_still(row, state, frame, args))
    if not rows:
        args.pop("objects")
    return args


def _opening(row, state, frame):
    """Degrees or metres that a part is open, from where it was."""
    m, turned, place = row.get("mechanism") or {}, state["quaternions"][frame], state["positions"][frame]
    home = row.get("origin", (0., 0., 0.))
    if m.get("kind") == "slider":
        from motion_drive import rail_distance
        moved = [a-b for a, b in zip(place, home)]
        return min(round(rail_distance(row, moved), 5), m.get("limit", math.inf))
    axis = row.get("axis", (0., 1., 0.))
    size = math.hypot(*axis)
    angle = math.degrees(2*math.atan2(sum(a*b for a, b in zip(turned, axis))/size, turned[3]))
    # Expanded drives keep every change and omit identical intermediate keys. A sparse authored
    # hinge can be between keys, so only trust a turn count that matches the saved orientation.
    key = next((k for k in reversed(row.get("keys", ())) if k["frame"] <= frame and "degrees" in k), None)
    if key is not None and "opens" in m and abs((key["degrees"]-angle+180.) % 360.-180.) < 1e-5:
        return min(abs(key["degrees"]), m.get("limit", math.inf))
    return round(abs((angle+180.) % 360.-180.), 3)


def _still(row, state, frame, args):
    """Another thing of the scene. It stays where it is, and in the hand that has it."""
    row = {k: copy.deepcopy(v) for k, v in row.items() if k not in ("keys", "flights")}
    held = [h for h in row.pop("held", ()) if h["startFrame"] <= frame < h["endFrame"]]
    if held:
        end = args.get("frames") or (args["poses"][-1]["frame"]+1 if args.get("poses") else 2)
        row["held"] = [dict(h, startFrame=0, endFrame=end) for h in held]
        # Continue the binding. The earlier approach and palm headings belong to the original time line.
        for hold in row["held"]:
            hold.pop("palmPose", None)
    x, y, z, w = state["quaternions"][frame]
    size = math.sqrt(x*x+y*y+z*z)
    row["keys"] = [dict(frame=0, position=[round(v, 5) for v in state["positions"][frame]], degrees=round(math.degrees(2*math.atan2(size, w)), 4))]
    if size > 1e-6:
        row["axis"] = [round(v/size, 6) for v in (x, y, z)]
    return row
