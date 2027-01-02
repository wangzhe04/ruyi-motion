"""A finished take for the files that leave the engine: bodies, the things around them, cameras and the frames worth knowing.

numpy only. A viewer file or a GLB of an existing take needs a moment, not the start of the model runtime.
Everything is in metres of the scene: a take that was solved for a character of another size gets that size here.
"""
from functools import lru_cache
import re

import numpy as np

import motion_face

FPS = 30
LONGEST = 9600                                 # frames, the most that the page and a review take
MARKS, LABEL = 400, 200                        # marks in one file, letters in one label
SIDES = ("left", "right")
HOLDERS = {"left-hand": "LeftHand", "right-hand": "RightHand", "chest": "Chest", "pelvis": "Hips",
           "left-foot": "LeftFoot", "right-foot": "RightFoot"}
HANGS = dict(HOLDERS, head="Head", neck="Neck1", **{f"{side}-{part}": side.capitalize()+joint for side in SIDES
                                                    for part, joint in (("upper-arm", "Arm"), ("forearm", "ForeArm"), ("thigh", "Leg"))})


@lru_cache(maxsize=1)
def rigs():
    """The four skeletons of the engine by their number of joints."""
    from motion_rigs import RIGS
    return {count: dict(row, rest=np.array(row["rest"], float)) for count, row in RIGS.items()}


def fk(turned, root, rig):
    """World rotations and places of all joints in double precision, as Kimodo computes them."""
    out, at = np.empty(turned.shape), np.empty((*turned.shape[:2], 3))
    for j, parent in enumerate(rig["parents"]):
        if parent < 0:
            out[:, j], at[:, j] = turned[:, j], root
        else:
            out[:, j] = out[:, parent] @ turned[:, j]
            at[:, j] = at[:, parent]+out[:, parent] @ (rig["rest"][j]-rig["rest"][parent])
    return out, at


def quaternions(turned):
    """Unit xyzw per frame on the short arc, so that a player never spins the long way round. Any number of tracks at once.

    scipy would mend every matrix with an SVD first, which takes most of the time of a file. These were checked already.
    """
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = (np.moveaxis(turned[..., k, :], -1, 0) for k in range(3))
    # Every row is the quaternion times one of its own numbers. The row of the largest one is the exact one.
    rows = np.stack([np.stack(row, -1) for row in ((1+xx-yy-zz, xy+yx, xz+zx, zy-yz), (xy+yx, 1+yy-xx-zz, yz+zy, xz-zx),
                                                   (xz+zx, yz+zy, 1+zz-xx-yy, yx-xy), (zy-yz, xz-zx, yx-xy, 1+xx+yy+zz))], -2)
    best = np.argmax(np.einsum("...kk->...k", rows), -1)
    quat = np.take_along_axis(rows, best[..., None, None], -2)[..., 0, :]
    quat = quat/np.linalg.norm(quat, axis=-1, keepdims=True)
    quat[0] *= np.where(quat[0, ..., 3:] < 0, -1., 1.)
    flips = np.where((quat[1:]*quat[:-1]).sum(-1, keepdims=True) < 0, -1., 1.)
    quat[1:] *= np.cumprod(flips, axis=0)
    return quat


def body(data, size=1., name="Character"):
    """One character from the channels of a master. The rotations decide, never an auxiliary track."""
    turned, root = data.get("local_rot_mats"), data.get("root_positions")
    if turned is None or root is None:
        raise ValueError("This NPZ has no local_rot_mats and root_positions. Convert it to Kimodo NPZ with kimodo_convert first.")
    if (turned.ndim != 4 or turned.shape[1] not in rigs() or turned.shape[2:] != (3, 3) or root.shape != (len(turned), 3)
            or not len(turned) or turned.dtype.kind != "f" or root.dtype.kind != "f"):
        raise ValueError("Invalid rotation or root shape")
    turned, root = turned.astype(float), root.astype(float)
    if not np.isfinite(turned).all() or not np.isfinite(root).all() or np.abs(root).max() > 1e4 or np.abs(turned).max() > 1.01:
        raise ValueError("Invalid motion values")
    if np.abs(turned.swapaxes(-1, -2) @ turned-np.eye(3)).max() > .002 or np.linalg.det(turned).min() < .998:
        raise ValueError("Expected proper joint rotations")
    rig = rigs()[turned.shape[1]]
    rig = dict(rig, rest=rig["rest"]*size)
    world, xyz = fk(turned, root*size, rig)
    return dict(name=name, rig=rig, size=size, local=turned, root=root*size, world=world, xyz=xyz, contacts=contacts(data), chains=[], face={}, sha256=None)


def contacts(data):
    """Heel and toe of both feet that touch the ground, or None. Some SOMA files also store the tips of the toes."""
    labels = data.get("foot_contacts")
    if labels is None or labels.shape not in ((len(data["root_positions"]), 4), (len(data["root_positions"]), 6)):
        return None
    mask = labels > .5
    return mask[:, [0, 1, 3, 4]] if mask.shape[1] == 6 else mask


def loose_parts(file, person):
    """Hair, capes, scarves and ropes that somebody computed for this body: chains.json beside the motion. A place of every point, a turn of every piece."""
    import base64
    from plugin import read
    saved, frames = read(file), len(person["root"])
    names, rows, points = person["rig"].get("alias", person["rig"]["names"]), [], 0
    if saved["schema"] != "ruyi.motion.chains.v1" or saved["frames"] != frames:
        raise ValueError("chains.json belongs to another motion")
    for row in saved["chains"]:
        count, joint = row["points"], HANGS[row["joint"]]
        points += count
        if type(count) is not int or not 2 <= count <= 64 or points > 2048 or joint not in names or not 0 < row["radius"] <= 1:
            raise ValueError("A chain has no usable measures")
        numbers = lambda key, *shape: np.frombuffer(base64.b64decode(row[key]), "<f4").reshape(frames, *shape).astype(float)  # noqa: E731,B023
        at, quat = numbers("positions", count, 3), numbers("quaternions", count-1, 4)
        if not np.isfinite(at).all() or np.abs(at).max() > 1e5 or not (np.abs(np.linalg.norm(quat, axis=-1)-1) < .01).all():
            raise ValueError(f"The chain {row['name']!r} has no usable places")
        rows.append(dict(name=row["name"], kind=row["kind"], joint=joint, radius=float(row["radius"]), at=at, turned=turns_of(quat),
                         **({"cloth": row["cloth"], "column": row["column"]} if "cloth" in row else {})))
    return rows


def turns_of(quat):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(*quat.shape[:-1], 3, 3)


# ---- the things around the body ---------------------------------------------------------------------------------------

def upright(way):
    """A rotation that puts the y axis along a direction."""
    y = way/np.linalg.norm(way)
    x = np.cross(y, np.eye(3)[np.abs(y).argmin()])
    x /= np.linalg.norm(x)
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def box(name, low, high, home=0.):
    low, high = np.array(low, float), np.array(high, float)
    return dict(name=name, type="box", size=(high-low).tolist(), at=(low+high)/2-home, turn=np.eye(3))


def solid(row, home=0.):
    """One row of obstacles in the space of the thing that carries it. The long side of the round ones lies along their own y."""
    from motion_solids import Solid
    found = Solid(row)
    part = dict(name=found.name, type=found.shape, at=found.middle-home, turn=np.eye(3), **({"kind": found.kind} if found.kind else {}))
    if found.shape == "box":
        return dict(part, size=(2*found.half).tolist(), turn=found.turned)
    if found.shape == "convex":
        points, faces = found.mesh()
        return dict(part, size=np.ptp(points, axis=0).tolist(), points=points-found.middle, faces=faces)
    if found.shape == "ring":
        return dict(part, size=[found.radius, 2*found.rim], turn=upright(found.axis))
    way = found.b-found.a
    long = float(np.linalg.norm(way))
    if long < 1e-6:
        return dict(part, type="sphere", size=[found.radius])
    return dict(part, size=[found.radius, long], turn=upright(way))


def rod(name, way, start, end):
    """The part of a long thing that no box shows: from one distance along it to another."""
    long = way/np.linalg.norm(way)
    return dict(name=name, type="cylinder", size=[.0125, float(end-start)], at=long*(start+end)/2, turn=upright(way))


def extent(part, way):
    """How far down a direction a part begins, roughly for the round ones."""
    size = part["size"]
    whole = size if len(size) == 3 else [2*size[0], size[1] if len(size) == 2 else 2*size[0], 2*size[0]]
    return float(part["at"] @ way-np.abs(part["turn"].T @ way) @ np.array(whole)/2)


def parts(row, boxes):
    """What a thing looks like in its own space. The origin of a long one is where a fist closes round it."""
    from motion_throw import home_of
    found = [solid(b, home_of(row)) for b in boxes]
    way = np.array(row.get("points", (0., 0., 0.)), float)
    long = float(np.linalg.norm(way))
    if long > 1e-3:
        # A blade often starts above the hand. Its grip closes the gap.
        begins = min((extent(part, way/long) for part in found), default=long)
        if begins > .01:
            found.append(rod("grip" if found else "shaft", way, -.05 if found else 0., min(begins, long)))
    return found or [dict(name="origin", type="sphere", size=[.04], at=np.zeros(3), turn=np.eye(3))]


def things(args, file, frames):
    """The rigid things of a job and the boxes that stand in its world."""
    boxes, saved = list(args.get("obstacles", ())), None
    if file.is_file():
        from compose_objects import tracks
        saved, places = tracks(file, frames)
        if "objects" not in args:
            # A composed job wrote down itself what it has. Its boxes are part of that.
            args, boxes = saved, saved.get("obstacles", [])+boxes
    rows = []
    for row in args.get("objects", ()) if saved else ():
        turned, at = places[row["name"]]
        still = np.ptp(at, axis=0).max() < 1e-6 and np.abs(turned-turned[:1]).max() < 1e-6
        rows.append(dict(name=row["name"], turned=turned, at=at, fixed=bool(still), held=list(row.get("held", ())),
                         parts=parts(row, [b for b in boxes if b.get("object") == row["name"]])))
    for b in boxes:
        if "object" not in b:
            part = solid(b)
            rows.append(dict(name=b["name"], turned=part["turn"][None], at=part["at"][None], fixed=True, held=[],
                             parts=[dict(part, at=np.zeros(3), turn=np.eye(3))]))
    for row in rows:
        if row["fixed"]:
            row.update(turned=row["turned"][:1], at=row["at"][:1])
        if not np.isfinite(row["at"]).all() or np.abs(row["at"]).max() > 1e5 or not np.isfinite([p["size"][0] for p in row["parts"]]).all():
            raise ValueError(f"The thing {row['name']!r} has no usable place")
    return rows


def ground_of(args):
    """The height of the floor that a job was given."""
    ground = args.get("groundMetres", 0.)
    return float(ground) if type(ground) in (int, float) and abs(ground) <= 1e4 else 0.


def scale_of(args, file, result=None):
    """How large the character of a job is against the reference body."""
    if "characterScale" not in args and result and "characterScale" in result:
        args = result
    if "characterScale" not in args:
        from plugin import read
        report = file.with_name("edit.json")
        if file.is_file():
            args = read(file)
        elif report.is_file():
            args = read(report)
    size = args.get("characterScale", 1.)
    if type(size) not in (int, float) or not .1 <= size <= 10:
        raise ValueError("Invalid characterScale")
    return float(size)


# ---- cameras ----------------------------------------------------------------------------------------------------------

def _shots(file, frames):
    """Where the shots of a followed video begin, if somebody gave the path of its camera, or None. A lens that changes from frame to frame is no cut then."""
    from plugin import read
    try:
        report = read(file)
        if not any(row.get("cameraPath") for row in report["film"]["shots"]):
            return None
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return None                                          # No path, or a job from before there were any.
    starts = [row["takeStart"] for row in report["shots"]]
    if starts[:1] != [0] or not all(type(k) is int for k in starts) or not all(a < b for a, b in zip(starts, [*starts[1:], frames])):
        raise ValueError("Invalid follow.json")
    return starts[1:]


def cameras(file, frames):
    """The film camera of a followed video, one row per shot: a cut and another lens start a new one. With a given path the shots themselves tell it."""
    if not file.is_file():
        return []
    from plugin import read
    rows = read(file)
    eye, look = (np.array([row[key] for row in rows], float) for key in ("eye", "look"))
    roll, fov = (np.array([row[key] for row in rows], float) for key in ("roll", "fov"))
    if eye.shape != (frames, 3) or look.shape != (frames, 3) or not all(np.isfinite(v).all() for v in (eye, look, roll, fov)) or not (
            (fov > 1) & (fov < 179)).all() or np.linalg.norm(look-eye, axis=1).min() < 1e-6:
        raise ValueError("Invalid lens.json")
    cuts = _shots(file.with_name("follow.json"), frames)
    if cuts is None:
        cuts = (np.flatnonzero((np.linalg.norm(np.diff(eye, axis=0), axis=1) > .5) | (np.abs(np.diff(fov)) > .01))+1).tolist()
    edges = [0, *cuts, frames]
    return [dict(name=f"film-{k+1}" if len(edges) > 2 else "film", start=a, eye=eye[a:b], look=look[a:b], roll=roll[a:b], fov=fov[a:b])
            for k, (a, b) in enumerate(zip(edges, edges[1:]))]


def camera_turns(row):
    """The axes of a camera that looks along -Z with +Y up, as glTF has them. Roll as follow() measures it."""
    ahead = row["look"]-row["eye"]
    ahead = ahead/np.linalg.norm(ahead, axis=1, keepdims=True)
    right = np.cross(ahead, [0., 1., 0.])
    steep = np.linalg.norm(right, axis=1) < 1e-6
    right[steep] = [1., 0., 0.]
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    up, a = np.cross(right, ahead), np.radians(row["roll"])[:, None]
    return np.stack((right*np.cos(a)+up*np.sin(a), up*np.cos(a)-right*np.sin(a), -ahead), axis=-1)


# ---- the frames worth knowing -----------------------------------------------------------------------------------------

def runs(mask, least=1):
    """[start, end) of every stretch that lasts long enough."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in edges if b-a >= least]


def mark(frame, kind, label, end=None, joint=None):
    label = " ".join(str(label).split())
    row = dict(frame=int(frame), kind=kind, label=label if len(label) <= LABEL else label[:LABEL-3].rstrip()+"...")
    if end is not None and end > frame+1:
        row["endFrame"] = int(end)
    if joint in HOLDERS:
        row["joint"] = HOLDERS[joint]
    return row


def told(warnings):
    """Sentences that name a frame, at that frame. The rest stays in the report."""
    rows = []
    for text in warnings:
        found = re.search(r"\bat frame (\d+)", text) or re.search(r"\bframes? (\d+)(?: (?:to|and) (\d+))?", text)
        if found:
            end = found.group(2) if found.re.groups > 1 else None
            rows.append(mark(int(found.group(1)), "warning", text, int(end)+1 if end else None))
    return rows


def judged(report):
    """The worst findings of the interaction report, each at its worst frame."""
    return [mark(row["frame"], "warning", f"{row['text']} {row.get('fix', '')}", joint=row.get("part")) for row in report.get("findings") or [*report.get("worst", ()), *report.get("next", ())]
            if row.get("severity") in ("error", "warning")][:24]


def footfalls(mask):
    """When a foot comes down and when it leaves. What flickers for a frame or two is no step."""
    rows = []
    for side, name in enumerate(SIDES):
        down = mask[:, 2*side:2*side+2].any(axis=1)
        for a, b in runs(~down, 1):
            if b-a < 3 and a and b < len(down):
                down[a:b] = True
        for a, b in runs(down, 3):
            rows += [mark(a, "contact", f"{name.capitalize()} foot comes down", joint=name+"-foot")]*(a > 0)
            rows += [mark(b, "contact", f"{name.capitalize()} foot leaves the ground", joint=name+"-foot")]*(b < len(down))
    return rows


def flights(person, fps):
    """Stretches in which no foot touches anything and the pelvis falls as a thrown body does."""
    if person["contacts"] is None:
        return []
    found = []
    for a, b in runs(~person["contacts"].any(axis=1), 6):
        a, b = max(0, a-1), min(len(person["root"])-1, b)
        curve = np.polyfit(np.arange(b-a+1)/fps, person["root"][a:b+1, 1], 2)
        if -13. < 2*curve[0] < -6.5:
            found.append((a, b, float(person["root"][a:b+1, 1].max()-person["root"][a, 1])))
    return found


def key_marks(keys):
    """What a key-pose job reports: its poses, the frames that it wants to be looked at, hands on things, flights."""
    rows = [mark(row["frame"], "key", row.get("name") or "Key pose") for row in keys.get("poses", ())]
    known = {row["frame"] for row in rows}
    rows += [mark(frame, "review", "Worth a look") for frame in keys.get("reviewFrames", ()) if frame not in known]
    for row in keys.get("contacts", ()):
        if row["joint"].endswith("hand"):
            place = f"on {row['object']}" if row.get("object") not in (None, "world") else "in its place"
            rows.append(mark(row["startFrame"], "contact", f"{row['joint'].replace('-', ' ').capitalize()} stays {place}", row["endFrame"], row["joint"]))
    return rows


def segment_marks(args, candidate):
    """The sentences that a text-made clip follows, each where it begins."""
    rows, at = [], 0
    for k, segment in enumerate(args.get("segments", ())):
        if "promptBatch" in args:
            if k+1 == candidate:
                rows.append(mark(0, "segment", segment["text"] or "No text"))
            continue
        rows.append(mark(at, "segment", segment["text"] or "No text"))
        at += int(segment["seconds"]*FPS+1e-8)
    return rows


def follow_marks(result):
    """Places to compare with the pictures. Their frames count in the readings, which may have more shots than the take."""
    rows = []
    for row in result.get("look", ()):
        shot = next((s for s in result.get("shots", ()) if s["startFrame"] <= row.get("frame", -1) < s["endFrame"]), None)
        if shot:
            rows.append(mark(row["frame"]-shot["startFrame"]+shot["takeStart"], "review", row.get("text") or row.get("kind", "Worth a look")))
    return rows


def marks(take, args, result, candidate=None):
    """Everything the engine knows about moments of this take, in their order."""
    person, rows = take["bodies"][0], []
    keys = result.get("keys", {})
    rows += key_marks(keys)
    rows += judged(keys.get("interaction") or {})+told([*keys.get("warnings", ()), *result.get("warnings", ())])
    rows += [mark(row["startFrame"], "seam", f"Clip {k+2} joins", row["startFrame"]+row["frames"]) for k, row in enumerate(result.get("seams", ()))]
    rows += segment_marks(args, candidate)
    if "shots" in result:
        rows += follow_marks(result)
    jumps = [(row["startFrame"], row["endFrame"], row.get("riseMetres", 0.)) for row in keys.get("ballistic", ())] or flights(person, take["fps"])
    for a, b, rise in jumps:
        rows += [mark(a, "takeoff", f"Take-off, rises {max(0., rise):.2f} m"), mark(b, "landing", "Landing")]
    for thing in take["things"]:
        ends = {hold["endFrame"] for hold in thing["held"]}
        for hold in thing["held"]:
            if hold["startFrame"] > 0:
                rows.append(mark(hold["startFrame"], "event", f"{thing['name']} goes to the {hold['joint'].replace('-', ' ')}", joint=hold["joint"]))
        for end in sorted(ends-{hold["startFrame"] for hold in thing["held"]}):
            if end < take["frames"]:
                rows.append(mark(end, "event", f"{thing['name']} is let go"))
    steps = footfalls(person["contacts"].copy()) if person["contacts"] is not None else []
    rows = [row for row in rows+steps[:max(0, MARKS-len(rows))] if 0 <= row["frame"] < take["frames"]]
    for row in rows:
        if row.get("endFrame", 0) > take["frames"]:
            row["endFrame"] = take["frames"]
    return sorted(rows[:MARKS], key=lambda row: row["frame"])


# ---- a whole take -----------------------------------------------------------------------------------------------------

def load(path, *, name=None, sha256=None, folder=None, args=None, result=None, candidate=None, fps=FPS, beside=None):
    """One master with what its job knows. Without a job it is the body alone. beside is the folder that the motion lies in, if path is a copy.

    What stands around the body never spoils a take: a damaged file leaves it out and notes says so.
    """
    from engine import arrays
    data, notes, args, result = arrays(path), [], args or {}, result or {}
    if args.get("poses") and isinstance(result.get("keys"), dict):
        from motion_hand_arrival import as_solved
        args = as_solved(args, result["keys"])
    frames, size, around, films = len(data.get("root_positions", ())), 1., [], []
    if frames > LONGEST:
        raise ValueError(f"This take has {frames} frames. A viewer file and a GLB hold up to {LONGEST}. Cut it with motion_compose first.")
    if folder is not None:
        try:
            size = scale_of(args, folder/"objects.json", result)
            around = things(args, folder/"objects.json", frames)
        except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
            notes.append(f"The things of this take were left out: {exc}")
        try:
            films = cameras(folder/"lens.json", frames)
        except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
            notes.append(f"The camera of this take was left out: {exc}")
    person = dict(body(data, size), sha256=sha256)
    file = (beside or path.parent)/"chains.json"
    if folder is not None and file.is_file():
        try:
            person["chains"] = loose_parts(file, person)
        except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
            notes.append(f"Hair and cloth of this take were left out: {exc}")
    file = file.with_name("face.json")
    if folder is not None and file.is_file():
        try:
            person["face"] = motion_face.opened(file, frames)
        except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
            notes.append(f"The face of this take was left out: {exc}")
    take = dict(fps=fps, frames=frames, bodies=[person], things=around, cameras=films, notes=notes, name=name, sha256=sha256,
                loop="loop" in result, ground=ground_of(args))
    try:
        take["marks"] = marks(take, args, result, candidate)
    except (ValueError, LookupError, TypeError, AttributeError) as exc:
        take["marks"] = []
        notes.append(f"The marks of this take were left out: {exc}")
    return take


def told_beside(folder, job, args, result):
    """folder, args and result of one master. A job with several may put a request.json and an edit.json next to each."""
    from plugin import read
    if folder == job or not (folder/"request.json").is_file():
        return dict(folder=job, args=args, result=result)
    report = folder/"edit.json"
    return dict(folder=folder, args=read(folder/"request.json")["args"], result=read(report) if report.is_file() else {})


def recorded(name, digest):
    """What the job of a master in the studio knows, if it still vouches for exactly these bytes."""
    from motion_hyperlink import source_artifact
    from plugin import HOME, read
    item = source_artifact(HOME, name, digest)
    if not item or item.get("role") != "master":
        return {}
    job = HOME/"jobs"/name.split("/")[1]
    try:
        known = told_beside((HOME/name).parent, job, read(job/"request.json")["args"], read(job/"status.json")["result"])
        return dict(known, candidate=item.get("candidate"), beside=(HOME/name).parent)
    except (OSError, ValueError, LookupError, TypeError):
        return {}


def existing(name, fps=FPS):
    """The take of a finished job or of any motion in the studio."""
    from motion_hyperlink import sha256
    from plugin import source
    path = source(name, {".npz"}, 128)
    digest = sha256(path)
    return load(path, name=name, sha256=digest, fps=fps, **recorded(name, digest))


def asked(args):
    """The motion in source, and those in others as more characters of the same scene."""
    takes = [existing(name, args.get("sourceFps", FPS)) for name in (args["source"], *args.get("others", ()))]
    return takes[0] if len(takes) == 1 else together(takes)


def together(takes):
    """Several takes at the same time in the same world. A shorter one stays in its last frame. What all of them have stands there once."""
    frames = max(take["frames"] for take in takes)
    scene = dict(takes[0], frames=frames, bodies=[], things=[], cameras=[], marks=[], notes=[], loop=False)
    stand = set()

    def longer(track):
        return np.concatenate((track, np.repeat(track[-1:], frames-len(track), axis=0))) if len(track) < frames else track

    def geometry(part):
        # The extreme vertices determine a convex solid, independent of their numbering.
        hull = tuple(sorted(map(tuple, np.round(part["points"], 6)))) if part["type"] == "convex" else ()
        return (part["name"], part["type"], tuple(part["size"]), tuple(np.round(part["at"], 4)),
                tuple(np.round(part["turn"], 6).ravel()), hull)

    for k, take in enumerate(takes):
        for person in take["bodies"]:
            tracks = {key: longer(person[key]) for key in ("local", "root", "world", "xyz")}
            tracks["face"] = {key: longer(track) for key, track in person["face"].items()}
            tracks["chains"] = [dict(row, at=longer(row["at"]), turned=longer(row["turned"])) for row in person["chains"]]
            scene["bodies"].append(dict(person, name=f"Character {k+1}", contacts=None if person["contacts"] is None else longer(person["contacts"]), **tracks))
        for row in take["things"]:
            if row["fixed"]:
                key = (row["name"], tuple(map(geometry, row["parts"])), tuple(np.round(row["at"][0], 4)),
                       tuple(np.round(row["turned"][0], 6).ravel()))
                if key in stand:
                    continue
                stand.add(key)
            scene["things"].append(row if row["fixed"] else dict(row, turned=longer(row["turned"]), at=longer(row["at"])))
        for film in take["cameras"]:
            scene["cameras"].append(film if k == 0 else dict(film, name=f"{film['name']} {k+1}"))
        scene["marks"] += [dict(row, character=k) for row in take["marks"]]
        scene["notes"] += take["notes"]
        if take["frames"] < frames:
            scene["notes"].append(f"Character {k+1} has {take['frames']} of {frames} frames and stays in its last one.")
    scene["marks"] = sorted(scene["marks"], key=lambda row: row["frame"])[:MARKS]
    return scene
