"""The small file that a browser plays at once: joints, things, cameras and marks of a take, without a Blender render."""
import base64
import json
import math
import os
import traceback

SCHEMA = "ruyi.motion.view.v1"
LIMIT = 8*1024**2                              # bytes of one file. A longer take is thinned until it fits.
THINGS, KEYS = 64, 400                         # shapes that the page draws, keys of its camera


def _packed(values, kind):
    import numpy as np
    return base64.b64encode(np.ascontiguousarray(values, dtype=kind).tobytes()).decode()


def _step(take, shapes):
    """How many frames of the take one frame of the file stands for."""
    row = sum(6*(body["xyz"].shape[1]+sum(chain["at"].shape[1] for chain in body["chains"]))+13 for body in take["bodies"])+28*shapes
    room = LIMIT-65536-200*KEYS
    return max(1, math.ceil(take["frames"]*row*4/3/max(room, 1)))


def _character(body, take, step):
    import numpy as np
    origins = body["xyz"][::step, 0].astype(np.float32)

    def near(points):
        """Millimetres from the hips."""
        away = np.rint((points[::step]-origins[:, None].astype(float))*1000)
        if np.abs(away).max(initial=0.) > 32767:
            raise ValueError("A point is more than 32 m away from its body")
        return _packed(away, "<i2")
    rig = body["rig"]
    row = dict(name=body["name"], skeleton=rig["name"], **({"sourceSha256": body["sha256"]} if body["sha256"] else {}),
               joints=rig["names"], parents=rig["parents"], rest=(rig["rest"]-rig["rest"][0]).round(4).tolist(),
               positions=near(body["xyz"]), origins=_packed(origins, "<f4"))
    if body["chains"]:
        row["chains"] = [dict({key: chain[key] for key in ("name", "kind", "joint", "radius", "cloth", "column") if key in chain},
                              points=chain["at"].shape[1], positions=near(chain["at"])) for chain in body["chains"]]
    if body["face"]:
        row["face"] = _face(body["face"], take["frames"], step)
    if body["contacts"] is not None:
        # A thinned file still shows every touch that began and ended between two of its frames.
        mask = np.stack([body["contacts"][k:k+step].any(axis=0) for k in range(0, take["frames"], step)])
        row["contacts"] = _packed((mask*[1, 2, 4, 8]).sum(axis=1), "u1")
    return row


def _face(channels, frames, step):
    """Lids, look and mouth for the page, a byte each. A thinned file keeps every blink and every lip that closes."""
    import numpy as np
    from motion_face import brief
    found = brief(channels, frames)
    row = {name: _packed(np.rint(np.stack([track[k:k+step].max(axis=0) for k in range(0, frames, step)])*255), "u1") for name, track in found.items() if name != "look"}
    if "look" in found:
        row["look"] = _packed(np.rint(found["look"][::step]), "i1")
    return row


def _object(thing, part, take, step):
    """One shape with its own place in every frame. The page knows no hierarchy."""
    import numpy as np
    from motion_take import quaternions
    count = len(range(0, take["frames"], step))
    turned, at = (np.repeat(thing[key], count, axis=0) if thing["fixed"] else thing[key][::step] for key in ("turned", "at"))
    alone = len(thing["parts"]) == 1
    row = dict(name=thing["name"] if alone or thing["name"] == part["name"] else f"{thing['name']} {part['name']}", part=thing["name"], shape=_shape(part),
               positions=_packed(at+turned @ part["at"], "<f4"), rotations=_packed(quaternions(turned @ part["turn"]), "<f4"))
    if "kind" in part:
        row["kind"] = part["kind"]
    if thing["fixed"]:
        row["static"] = True
    if thing["held"]:
        row["held"] = [_thin(dict(joint=hold["joint"], startFrame=hold["startFrame"], endFrame=min(hold["endFrame"], take["frames"])), step)
                       for hold in thing["held"]]
    return row


def _thin(row, step):
    """Frames of the take as frames of the file. An end is exclusive in both."""
    return {key: value//step if key in ("frame", "startFrame") else -(-value//step) if key == "endFrame" else value for key, value in row.items()}


def _shape(part):
    """The page draws boxes, balls and cylinders by itself. Anything else comes as points with the triangles between them."""
    import numpy as np
    from motion_glb import solid
    size = np.round(part["size"], 5).tolist()
    if part["type"] in ("box", "sphere", "cylinder"):
        return dict(type=part["type"], size=size)
    if part["type"] == "capsule":
        return dict(type="cylinder", size=[size[0], round(size[1]+1.4*size[0], 5)])
    mesh = solid(part)
    return dict(type="points", size=size, points=np.round(mesh["points"], 4).ravel().tolist(), faces=mesh["indices"].tolist())


def _film(films, step):
    """All shots as one camera. It keeps both frames of every cut, so that nothing pans from one shot to the next."""
    import numpy as np
    # The first frame of the file that shows a shot, and the last one.
    edges = [k for film in films for k in (-(-film["start"]//step)*step, (film["start"]+len(film["eye"])-1)//step*step)]
    # Uniform sampling can miss an entire shake. Keep sharp bends and their neighbours, within the same budget.
    wanted = set(edges)
    if (edges[-1]-edges[0])//step >= KEYS:
        bends = []
        for film in films:
            start = film["start"]
            at = np.arange(-start % step, len(film["eye"]), step)
            values = np.column_stack([film["eye"], film["look"], film["roll"], film["fov"]])[at]
            change = np.abs(np.diff(values, n=2, axis=0))*.5
            score = np.maximum(change[:, :6].max(1)/.01, change[:, 6:].max(1)/.1)
            bends.extend((score[i], start+at[i+1]) for i in np.flatnonzero(score > 1))
        for _, k in sorted(bends, reverse=True):
            if len(wanted) >= KEYS:
                break
            wanted.add(k)
    budget = KEYS-len(edges)-len(wanted.difference(edges))
    wanted.update(k//step*step for k in np.linspace(edges[0], edges[-1], max(2, budget), dtype=int).tolist())
    keys = []
    for film in films:
        for k in range(len(film["eye"])):
            if film["start"]+k in wanted:
                roll = round(float(film["roll"][k]), 3)
                keys.append(dict(frame=(film["start"]+k)//step, position=np.round(film["eye"][k], 4).tolist(), lookAt=np.round(film["look"][k], 4).tolist(),
                                 fov=round(float(film["fov"][k]), 3), **({"roll": roll} if abs(roll) > .01 else {})))
    return dict(name="film", keys=keys[:KEYS])


def describe(take):
    """The document. Its first fields say what it belongs to."""
    shapes = [(thing, part) for thing in take["things"] for part in thing["parts"]]
    notes = list(take["notes"])
    if len(shapes) > THINGS:
        notes.append(f"{len(shapes)-THINGS} of {len(shapes)} shapes are left out.")
        shapes = shapes[:THINGS]
    step = _step(take, len(shapes))
    frames = len(range(0, take["frames"], step))
    view = dict(schema=SCHEMA, source={key: value for key, value in (("path", take["name"]), ("sha256", take["sha256"])) if value}, fps=take["fps"]/step if step > 1 else take["fps"], frames=frames)
    if step > 1:
        view.update(step=step, sourceFps=take["fps"], sourceFrames=take["frames"])
        notes.append(f"The file has one frame in {step} of {take['frames']}. The master has them all.")
    size = take["bodies"][0]["size"]
    if size != 1.:
        view["characterScale"] = size
    if take["loop"]:
        view["loop"] = True
    if take["ground"]:
        view["groundMetres"] = take["ground"]
    view["characters"] = [_character(body, take, step) for body in take["bodies"]]
    view["objects"] = [_object(thing, part, take, step) for thing, part in shapes]
    if take["cameras"]:
        view["cameras"] = [_film(take["cameras"], step)]
    view["marks"] = [dict(_thin(row, step), sourceFrame=row["frame"]) for row in take["marks"]]
    if notes:
        view["notes"] = notes[:8]
    return view


def write(path, take):
    """Write the file in one move and return what a receipt or a reply says about it."""
    view = describe(take)
    text = json.dumps(view, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(text) > 2*LIMIT:
        raise ValueError("The viewer file is too large")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(text)
    tmp.replace(path)
    return dict(frames=view["frames"], fps=view["fps"], **{key: view[key] for key in ("step", "sourceFrames") if key in view}, joints=len(view["characters"][0]["joints"]),
                characters=len(view["characters"]), objects=len(view["objects"]), cameras=len(view.get("cameras", ())), marks=len(view["marks"]),
                bytes=len(text), **({"notes": view["notes"]} if "notes" in view else {}))


def about(path, digest):
    """Facts for the receipt from a file next to a master, or None if it is not the file of these bytes."""
    try:
        view = json.loads(path.read_text("utf8"))
        body = view["characters"][0]
        if view["schema"] != SCHEMA or body["sourceSha256"] != digest:
            return None
        return dict(frames=view["frames"], fps=view["fps"], joints=len(body["joints"]), skeleton=body["skeleton"], sourceSha256=digest)
    except (OSError, ValueError, LookupError, TypeError):
        return None


def masters(job, operation, args, result):
    """The motion files that a job publishes, each with its candidate number."""
    from motion_hyperlink import outputs
    if operation == "kimodo_convert" and args["to"] != "kimodo":
        return
    for name in outputs(operation, args, result):
        if name.split("/")[-1] == "motion.npz":
            yield job/name, int(name.split("/")[0]) if "/" in name else None


def publish(job, operation, args, result, progress=lambda stage: None):
    """Put a viewer file next to every master of a job. It is a service: whatever goes wrong here, the motion stays delivered."""
    from motion_hyperlink import sha256
    from motion_take import load, told_beside
    for path, candidate in masters(job, operation, args, result):
        progress("writing the viewer file")
        try:
            name = "/".join(("jobs", job.name, *path.relative_to(job).parts))
            take = load(path, name=name, sha256=sha256(path), candidate=candidate, **told_beside(path.parent, job, args, result))
            write(path.with_name("view.json"), take)
        except InterruptedError:
            raise
        except Exception:                                       # noqa: BLE001
            traceback.print_exc()


def only(job, args, progress=lambda stage: None):
    """kimodo_review with viewOnly: the viewer file of any motion in the studio, in a job of its own."""
    from motion_take import asked
    progress("writing the viewer file")
    return dict(viewOnly=True, view=write(job/"view.json", asked(args)))
