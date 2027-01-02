"""What a scene delivers: one motion per performer, the things, the report of the whole, and the way back from these files into the tools."""
from pathlib import Path
import re

import numpy as np

import motion_credits

KINDS = {"scene.json": ("motion.scene", "metadata"), "view.json": ("motion.view", "view"), "scene.glb": ("glb", "export"), "scene.blend": ("blender", "export"), "scene.fbx": ("motion.export", "export")}
MASTER = re.compile(r"jobs/([^/]+)/([0-9]{2})/motion\.npz")
SCENE = re.compile(r"jobs/([^/]+)/scene\.json")


def _read(path):
    from plugin import read
    return read(path)


def _job(name):
    """The folder of the job that a master in the studio came from, and the number of the performer in a scene or None."""
    from plugin import HOME
    parts = Path(name).parts
    if len(parts) < 3 or parts[0] != "jobs" or parts[-1] != "motion.npz":
        return None, None
    folder = HOME/"jobs"/parts[1]
    if len(parts) == 3:
        return folder, None
    if len(parts) == 4 and parts[2].isdigit():
        if (folder/parts[2]/"request.json").is_file():
            return folder/parts[2], None                      # A take of motion_fit is a job in itself.
        if (folder/"scene.json").is_file():
            return folder, int(parts[2])
    return None, None


def context(name):
    """The size of the character of a finished take, if its job knows it."""
    folder, number = _job(name)
    try:
        if folder is None:
            return {}
        if number is not None:
            return dict(characterScale=_read(folder/"scene.json")["performers"][number-1]["characterScale"])
        if (folder/"objects.json").is_file() and "characterScale" in (saved := _read(folder/"objects.json")):
            return dict(characterScale=saved["characterScale"])
        args = _read(folder/"request.json")["args"]
        if "characterScale" not in args and (folder/"edit.json").is_file():
            args = _read(folder/"edit.json")
        return dict(characterScale=args["characterScale"]) if "characterScale" in args else {}
    except (OSError, ValueError, LookupError, TypeError):
        return {}


def things_of(name):
    """The things of a finished take: tracks, who holds them, and their boxes. What stands in its world stays behind, the stage has its own."""
    from scipy.spatial.transform import Rotation
    import motion_keys_solve as solver
    folder, number = _job(name)
    if folder is None or not (folder/"objects.json").is_file():
        return []
    try:
        saved = _read(folder/"objects.json")
        if number is None:
            args = _read(folder/"request.json")["args"]
            known = {row["name"]: row for row in (args if "objects" in args else saved)["objects"]}
            boxes = [*args.get("obstacles", ()), *saved.get("obstacles", ())]
            whose = {row: 0 for row in known}
        else:
            scene = _read(folder/"scene.json")
            me = scene["performers"][number-1]["name"]
            known, boxes, whose = {}, scene.get("obstacles", []), {}
            for row in scene["objects"]:
                held = [dict(hold, joint=hold["joint"].split(".")[1]) for hold in row.get("held", ()) if hold["joint"].split(".")[0] == me and "+" not in hold["joint"]]
                known[row["name"]] = dict(row, held=held)
                # A thing that goes from hand to hand comes along with the one who has it first.
                whose[row["name"]] = 0 if held and row["held"][0]["joint"].split(".")[0] == me else 1
        rows = []
        for row in saved["objects"]:
            thing = known.get(row["name"], {})
            if whose.get(row["name"]) or number is not None and not thing.get("held"):
                continue
            home = np.array(row["origin"], float) if "origin" in row else solver.home_of(thing)
            rows.append(dict(name=row["name"], positions=np.array(row["positions"], float), turned=Rotation.from_quat(row["quaternions"]).as_matrix(), origin=home.tolist(),
                             held=list(row.get("held", thing.get("held", ()))) if number is None else thing["held"], **({"points": thing["points"]} if thing.get("points") else {}),
                             boxes=[box for box in boxes if box.get("object") == row["name"]]))
        return rows
    except (OSError, ValueError, LookupError, TypeError):
        return []                                   # The person can be shown without them.


def masters(count):
    return [f"{k:02d}" for k in range(1, count+1)]


def compose(job, operation, args, progress):
    import motion_cast_join
    return motion_cast_join.run(job, operation, args, progress)


def perform(job, args, progress):
    """Solve everybody, save one motion each, and measure the saved files together."""
    import motion_cast_solve as solve
    stage = solve.Stage(args, progress)
    left = stage.play()
    # The notes of the stage grow while it is written out.
    stage.notes[:0] = [] if left < solve.SETTLED else [
        f"The performers still move by {left*1000:.1f} mm from round to round. Two of them wait for each other: let one of the two lead with a place in the scene."]
    return deliver(job, args, stage, progress, notes=stage.notes)


def rescued(notes, said, work, instead=None):
    """What a solved scene does not depend on. If it breaks, the motions are delivered all the same and it is said."""
    try:
        return work()
    except InterruptedError:
        raise
    except Exception as exc:                                    # noqa: BLE001
        import traceback
        traceback.print_exc()
        notes.append(f"{said} ({type(exc).__name__}: {str(exc)[:200]}). The motions are delivered without that. The job's log.txt has the details.")
        return instead() if callable(instead) else instead


def write(folder, actor, stage):
    """motion.npz of one performer. A finished take that nobody touched keeps its own support, and its rotations to the bit."""
    import torch
    from compose import derive, skeleton
    from kimodo.exports.motion_io import save_kimodo_npz
    import motion_keys_solve as solver
    import motion_face
    from motion_keys import extras
    sk = skeleton(77)
    turned, face = rescued(stage.notes, f"The eyes and mouth of {actor.name} could not be made", lambda: motion_face.act(actor.r, actor.p, {
        k: v for k, v in actor.asked.items() if k in ("face", "speech", "style", "characterScale", "poses")}, sk, seen(stage, actor)), (actor.r, None))
    motion = derive(turned, actor.p, sk, stage.ground/actor.size, torch.float32)
    values, labels = {key: value.numpy() for key, value in motion.items()}, None
    if stage.edits[actor.name]:
        labels = solver.contact_labels(actor.stepped, values, sk, actor.holds)
    if actor.labels is not None and actor.labels.shape == values["foot_contacts"].shape:
        same = np.ones(len(actor.r), bool)
        if labels is not None:
            still = solver.forward(*actor.base, sk, solver_offsets())[1]
            same = np.abs(still-values["posed_joints"]).max(axis=(1, 2)) < 1e-4
        labels = np.where(same[:, None], actor.labels, values["foot_contacts"] if labels is None else labels)
    if labels is not None:
        motion["foot_contacts"] = torch.as_tensor(np.asarray(labels), dtype=motion["foot_contacts"].dtype)
    folder.mkdir(exist_ok=True)
    save_kimodo_npz(str(folder/"motion.npz"), motion)
    values = {key: value.numpy() for key, value in motion.items()}
    actor.told = rescued(stage.notes, f"The face and the loose parts of {actor.name} could not be saved", lambda: extras(folder, dict(
        {k: actor.asked[k] for k in ("chains",) if k in actor.asked}, characterScale=actor.size, groundMetres=stage.ground), values, sk, face), dict)
    if actor.name in (beside := getattr(stage, "beside", {})):
        import motion_carry
        actor.told.update(motion_carry.along(folder, values=values, sk=sk, notes=stage.notes, **beside[actor.name]))
    return motion


def seen(stage, actor):
    """Where the partners and things are that this performer looks at by name."""
    looks = (pose.get("head", {}).get("lookAt") for pose in actor.asked.get("poses", ()))
    return {name: stage.space_of(name)[1] for name in {look for look in looks if isinstance(look, str)}}


def solver_offsets():
    from motion_cast_solve import offsets
    return offsets()


def judge(stage, actor, values, touches, impulse):
    """What motion_keyframe would report about this performer, without what the scene measures itself."""
    from compose import skeleton
    import motion_keys as keys
    from motion_readback import FAILS
    if not stage.edits[actor.name]:
        return dict(dict(passed=True, warnings=[]), **verdict(actor.asked.get("source")), poses=[], targets=[], contacts=[], reach=[], reviewFrames=[])
    asked = stage.request(actor, touches, impulse, solved=True)
    stepped, notes, sourced = stage.walked(actor, asked)
    row = keys.assess(asked, stepped, notes, values, skeleton(77), actor.base, sourced, actor.detours)
    spans = {}
    for touch in stage.touches:
        for text in (touch["who"], touch["on"] if touch["kind"] != "take" else stage.giver(touch)[0]["joint"]):
            name, part = text.split(".")
            if name == actor.name:
                spans.setdefault(part, []).append((touch["startFrame"]-2, touch["endFrame"]+2))
    here = lambda part, frame: any(a <= frame < b for a, b in spans.get(part, ()))  # noqa: E731
    row["contacts"] = [c for c in row["contacts"] if not c["object"].startswith("touches[")]
    row["reach"] = [r for r in row["reach"] if not here(r["joint"], r["peakFrame"])]
    told, shares = [], any("+" in hold["joint"] and f"{actor.name}." in hold["joint"] for thing in [*stage.things, *stage.props] for hold in thing.get("held", ()))
    for text in row["warnings"]:
        if shares and text.startswith(("The body walks sideways", "Both arms hang still", "The person never stands up")):
            continue                                # So does everybody who carries something heavy with a partner.
        found = re.match(r"(left|right)(Hand|Foot) is .* at frame (\d+)", text)
        if "touches[" not in text and not (found and here(f"{found[1]}-{found[2].lower()}", int(found[3]))):
            told.append(text)
    doors, notes = keys.moving_parts(dict(asked, objects=[row for row in stage.things if "mechanism" in row and any(c.get("object") == row["name"] for c in asked.get("contacts", ()))]),
                                     values, skeleton(77), asked.get("contacts", ()))
    if doors:
        row["parts"] = doors
        told += [text for text in notes if text not in told]
    row["warnings"] = told
    row["passed"] = bool(keys.sound(row["targets"], row["contacts"], row["reach"]) and not row.get("clearance") and not any(text.endswith(FAILS) for text in told))
    for name in ("schema", "pins", "segments"):
        row.pop(name, None)
    return row


def verdict(name):
    """What was said about a finished take when it was made. It is no better on a stage."""
    folder, number = _job(name) if name else (None, None)
    try:
        if folder is None:
            return {}
        if number is not None:
            keys = _read(folder/"scene.json")["performers"][number-1]["keys"]
        else:
            keys = _read(folder/("keys.json" if (folder/"keys.json").is_file() else "edit.json"))["keys"]
        return dict(passed=bool(keys["passed"]), warnings=[f"Take {name}: {text}" for text in keys["warnings"][:3]])
    except (OSError, ValueError, LookupError, TypeError):
        return {}


def as_poses(stage, blow):
    """The answer to a blow as key poses in the performer's own metres, for somebody who wants to change it by hand."""
    actor, f = stage.actors[blow["performer"]], blow["frame"]
    if not stage.edits[actor.name]:
        return []
    place = stage.args["performers"][actor.name].get("place", {})
    from motion_cast import turned
    from motion_cast_solve import spun_front
    yaw, at = place.get("yawDegrees", 0.), place.get("position", [0., 0., 0.])
    own = lambda point: [round(float(v), 3) for v in turned([a-b for a, b in zip(point, at)], -yaw)]  # noqa: E731
    ends = [row["endFrame"] for row in blow["told"]["steps"]]
    rows = []
    for frame in sorted({f, f+3, f+7, *(row["startFrame"] for row in blow["told"]["steps"]), *ends, (max(ends) if ends else f+14)+10}):
        if frame >= stage.n:
            continue
        angles, bent, nod = actor.angles[frame], actor.bent[frame], actor.nodded[frame]
        row = dict(frame=int(frame), pelvis=dict(position=own(actor.p[frame]*actor.size), yawDegrees=round(float(angles[0])-yaw, 1), pitchDegrees=round(float(angles[1]), 1), rollDegrees=round(float(angles[2]), 1)),
                   spine=dict(leanDegrees=round(float(bent[0]), 1), sideDegrees=round(float(bent[1]), 1), twistDegrees=round(float(bent[2]), 1)),
                   head=dict(yawDegrees=round(float(nod[0]), 1), pitchDegrees=round(float(nod[1]), 1), rollDegrees=round(float(nod[2]), 1)))
        for side in ("left", "right"):
            turn, spot = (track[frame] for track in actor.frame(side+"-foot"))
            ahead = spun_front(turn)[:, 2]
            row[side+"Foot"] = dict(position=own(spot), yawDegrees=round(float(np.degrees(np.arctan2(ahead[0], ahead[2])))-yaw, 1))
        rows.append(row)
    return rows


def started(actor):
    """Where this performer stands in frame 0. Unreal and Godot character assets start at the actor, so this is where the actor goes."""
    x, y, z = (float(v)*actor.size for v in actor.p[0])
    return dict(xMetres=round(x, 4), zMetres=round(z, 4), unrealLocationCm=[round(x*100, 2), round(z*100, 2), 0.])


def deliver(job, args, stage, progress, notes=(), more=None):
    """Save, read back, measure and export. `more` are facts of a joined scene."""
    from compose import FPS, export, skeleton
    from engine import arrays
    import motion_cast as cast
    import motion_cast_check as check
    from motion_hyperlink import sha256
    from motion_keys import hand_windows
    from motion_quality import evidence, motion_profile
    from plugin import save
    from scipy.spatial.transform import Rotation
    sk, names, motions, values = skeleton(77), masters(len(stage.actors)), {}, {}
    progress("saving one motion per performer")
    for number, actor in zip(names, stage.actors.values()):
        motions[actor.name] = write(job/number, actor, stage)
        values[actor.name] = arrays(job/number/"motion.npz")
        actor.pose(values[actor.name]["local_rot_mats"].astype(float), values[actor.name]["root_positions"].astype(float))
    progress("measuring the saved motions together")
    stage.now = stage.tracks_of_things()
    touches, impulses = stage.rows(), stage.impulses()
    unknown = dict(touches=[], between=[], looks=[], warnings=[], reviewFrames=[], passed=False)
    problems = []
    found, performers = rescued(problems, "Touches and bodies in each other could not be measured, so nobody knows whether they are right", lambda: check.measure(stage), unknown), []
    for number, actor in zip(names, stage.actors.values()):
        data = values[actor.name]
        said = []
        keys = rescued(said, f"The motion of {actor.name} could not be judged, so it does not count as passed", lambda: judge(stage, actor, data, touches[actor.name], impulses[actor.name]),  # noqa: B023
                       lambda: dict(passed=False, warnings=[], poses=[], targets=[], contacts=[], reach=[], reviewFrames=[]))
        keys["warnings"] = [*said, *keys["warnings"]]
        spec = stage.args["performers"][actor.name]
        row = dict(name=actor.name, number=int(number), path=f"jobs/{job.name}/{number}/motion.npz", sha256=sha256(job/number/"motion.npz"), characterScale=actor.size, start=started(actor),
                   **({"source": spec["source"], "edited": stage.edits[actor.name]} if "source" in spec else {}), fidelity=fidelity_of(actor), keys=keys)
        performers.append(row)
        unreal, inputs = args.get("unreal", False), sorted({kind for _, _, kind in actor.sourced.values()} | ({actor.clip["input"]} if actor.clip else set()))
        report = dict(actor.told, skeleton=sk.name, joints=77, fps=FPS, frames=stage.n, clips=[], seams=[], inputs=inputs, rootMotion=args.get("rootMotion", "travel"), unreal=unreal, performer=actor.name,
                      start=row["start"], metrics=evidence(data, sk, ground=stage.ground/actor.size, contact_source="authored_and_measured"), profile=motion_profile(data, sk, FPS))
        if hands := hand_windows(getattr(actor, "stepped", dict(poses=[], base=True)), keys["contacts"]+touch_windows(stage, actor), data, sk):
            report["hands"] = hands
        rescued(problems, f"The files of {actor.name} for Unreal or Blender could not be made", lambda: export(  # noqa: B023
            job/number, motions[actor.name], sk, report, progress, unreal=unreal, blender=args.get("blender", False)), lambda: export(  # noqa: B023
                job/number, motions[actor.name], sk, dict(report, unreal=False), progress, unreal=False, blender=False))  # noqa: B023
        row.update(metrics=report["metrics"], profile=report["profile"], inputs=inputs, meets=check.met_by(actor, stage.actors), **actor.told)
    things = [dict({k: row[k] for k in ("name", "points", "axis", "held", "mechanism") if row.get(k)}, origin=np.round(home, 6).tolist()) for row, home in homes(stage)]
    save(job/"objects.json", dict(schema="ruyi.motion.objects.v1", fps=FPS, frames=stage.n, unit="m", up="Y", quaternionOrder="xyzw", objects=[
        dict(row, positions=stage.now[row["name"]][1].round(6).tolist(), quaternions=Rotation.from_matrix(stage.now[row["name"]][0]).as_quat().round(8).tolist()) for row in things],
        obstacles=stage.boxes))
    reactions = [dict({k: blow[k] for k in ("performer", "frame", "part", "strength", "touch") if k in blow}, kind=blow.get("kind", "hit"), **blow["told"], poses=as_poses(stage, blow)) for blow in stage.blows]
    scene = dict(schema=cast.SCHEMA_ID, fps=FPS, frames=stage.n, groundMetres=stage.ground, performers=performers, touches=found["touches"], between=found["between"], looks=found["looks"],
                 reactions=reactions, objects=things, obstacles=stage.boxes, rounds=len(stage.rounds), **(more or {}))
    if "loop" in scene:
        from motion_quality import cycle_evidence
        mode = scene["loop"]["mode"]
        cycles = [(cycle_evidence(values[actor.name], sk, FPS, mode), actor.size) for actor in stage.actors.values()]
        worst = {field: max(row[field]*size for row, size in cycles)
                 for field in ("poseGapMetres", "rootGapMetres", "footGapMetres")}
        drift = [row["sidewaysDriftMetres"]*size for row, size in cycles if row["sidewaysDriftMetres"] is not None]
        scene["loop"]["after"] = dict(worst, mode=mode, rotationGapDegrees=max(row["rotationGapDegrees"] for row, _ in cycles),
                                      sidewaysDriftMetres=max(drift) if len(drift) == len(cycles) else None)
    warnings = [*notes, *problems, *found["warnings"]]
    scene["warnings"], scene["reviewFrames"] = warnings, sorted({*found["reviewFrames"], *(blow["frame"]+7 for blow in stage.blows if blow["frame"]+7 < stage.n)})
    scene["passed"] = bool(found["passed"] and all(row["keys"]["passed"] for row in performers))
    if owed := motion_credits.now():
        scene["credits"] = owed
    save(job/"scene.json", scene)
    result = summary(scene, args)
    before = len(warnings)
    rescued(warnings, "Not all files beside the motions could be made", lambda: companions(job, args, stage, scene, result, progress))
    if len(warnings) > before:
        save(job/"scene.json", scene)
    return result


def homes(stage):
    import motion_keys_solve as solver
    return [*((row, solver.home_of(row)) for row in stage.things), *((row, row["origin"]) for row in stage.props)]


def fidelity_of(actor):
    """How true a finished take is that a performer came from, if its receipt says so."""
    from motion_hyperlink import sha256, source_fidelity
    from plugin import HOME, source
    if actor.base is None:
        return "native_skeleton"
    name = actor.asked["source"]
    return source_fidelity(HOME, name, sha256(source(name, {".npz"})))


def touch_windows(stage, actor):
    """The frames in which a touch gives a hand its place, for an importer with other proportions."""
    return [dict(joint=text.split(".")[1], startFrame=touch["startFrame"], endFrame=touch["endFrame"]) for touch in stage.touches
            for text in ((touch["who"], touch["on"]) if touch["kind"] in ("shake", "clap", "hold", "clasp") else (touch["who"],)) if text.split(".")[0] == actor.name]


def summary(scene, args):
    """What the caller reads. scene.json has every target of everybody."""
    people, whole = [], scene["performers"][0]["path"].rsplit("/", 2)[0]+"/scene.json"
    for row in scene["performers"]:
        keys = row["keys"]
        missed = [t for t in keys["targets"] if not t["passed"]]
        people.append(dict({k: row[k] for k in ("name", "path", "characterScale", "start", "source", "edited", "face", "chains") if k in row}, passed=keys["passed"], warnings=keys["warnings"][:6],
                           **({"moreWarnings": len(keys["warnings"])-6} if len(keys["warnings"]) > 6 else {}), targets=len(keys["targets"]), **({"missedTargets": missed[:8]} if missed else {}),
                           **({"clearance": keys["clearance"][:6]} if keys.get("clearance") else {}), **({"held": keys["held"]} if keys.get("held") else {}), **{k: keys[k] for k in ("parts", "accents", "hits", "flights", "eased") if keys.get(k)},
                           **({"interaction": {k: keys["interaction"][k] for k in ("score", "scores", "worst", "heldTilt") if k in keys["interaction"]}} if keys.get("interaction") else {}), body=keys.get("body", [])[:20]))
    return dict(schema=scene["schema"], passed=scene["passed"], fps=scene["fps"], frames=scene["frames"], joints=77, skeleton="somaskel77", scene=whole, performers=people, touches=[{k: v for k, v in row.items() if k != "asked"} for row in scene["touches"]],
                between=scene["between"], looks=scene["looks"], **({"reactions": scene["reactions"]} if scene["reactions"] else {}), warnings=scene["warnings"], reviewFrames=scene["reviewFrames"],
                rounds=scene["rounds"], rootMotion=args.get("rootMotion", "travel"), unreal=args.get("unreal", False), **{k: scene[k] for k in ("clips", "seams", "loop") if k in scene},
                next=f"Look at it: kimodo_review with source {whole} shows everybody, with close-ups of the touches. Read performers[].interaction: a score and the worst three things with what to write. "
                     "A performer's own path goes into every other tool: kimodo_review with views or problems, motion_analyze with interaction {}.")


def companions(job, args, stage, scene, result, progress):
    """Files of the whole scene for a player, for Blender and for engines, as far as this installation can write them."""
    import sys
    import traceback
    import motion_child
    files, take = [], None
    if all(Path(__file__).with_name(f"motion_{name}.py").is_file() for name in ("take", "view", "glb")):
        try:
            import motion_view
            progress("writing the viewer file")
            take = take_of(job, scene)
            motion_view.write(job/"view.json", take)
            files.append("view.json")
        except InterruptedError:
            raise
        except Exception:                                       # noqa: BLE001
            traceback.print_exc()                               # It is a service. The motions stay delivered without it.
        if args.get("glb"):
            import motion_glb
            progress("writing the GLB")
            rescued(scene["warnings"], "scene.glb could not be made", lambda: (motion_glb.write(job/"scene.glb", take or take_of(job, scene), name="Scene"), files.append("scene.glb")))
    if args.get("blender"):
        from motion_solids import Solid
        from plugin import save
        progress("putting everybody into one Blender file")
        things = _read(job/"objects.json")
        for box in things.get("obstacles", ()):
            if box.get("shape", "box") != "box" or "turn" in box:
                points, faces = Solid(box).mesh()
                box["mesh"] = dict(points=np.asarray(points, float).tolist(), faces=[list(map(int, face)) for face in faces])
        save(job/"blend-things.json", things)
        motion_child.run([sys.executable, "-I", "-X", "utf8", Path(__file__).with_name("motion_cast_blend.py")], cwd=job, timeout=900, progress=progress)
        result["blendReadback"] = _read(job/"blend-readback.json")
        for name in ("blend-readback.json", "blend-things.json"):
            (job/name).unlink()
        files += ["scene.blend", "scene.fbx"]
    if files:
        result["files"] = files


def take_of(job, scene):
    """The whole scene as motion_take describes one take: several bodies, the things between them, and the moments worth knowing."""
    from engine import arrays
    import motion_face
    import motion_take
    bodies, marks = [], []
    for k, row in enumerate(scene["performers"]):
        folder = job/f"{row['number']:02d}"
        bodies.append(dict(motion_take.body(arrays(folder/"motion.npz"), row["characterScale"], row["name"]), sha256=row["sha256"]))
        if "chains" in row:
            bodies[-1]["chains"] = motion_take.loose_parts(folder/"chains.json", bodies[-1])
        if "face" in row:
            bodies[-1]["face"] = motion_face.opened(folder/"face.json", scene["frames"])
        marks += [dict(motion_take.mark(pose["frame"], "key", f"{row['name']}: {pose.get('name') or 'key pose'}"), character=k) for pose in row["keys"].get("poses", ())]
    number = {row["name"]: k for k, row in enumerate(scene["performers"])}
    for row in scene["touches"]:
        who, part = row["who"].split(".")
        marks.append(dict(motion_take.mark(row["startFrame"], "event" if row["as"] == "strike" else "contact", f"{row['who']} on {row['on']} ({row['as']})", row["endFrame"], part), character=number[who]))
    for row in scene["between"]:
        marks.append(dict(motion_take.mark(row["peakFrame"], "warning", f"{row['parts'][0]} is {row['metres']:.2f} m inside {row['parts'][1]}"), character=number[row["parts"][0].split(".")[0]]))
    things = motion_take.things(dict(objects=scene["objects"], obstacles=scene["obstacles"]), job/"objects.json", scene["frames"])
    first = scene["performers"][0]
    return dict(fps=scene["fps"], frames=scene["frames"], bodies=bodies, things=things, cameras=[], notes=[], name=first["path"], sha256=first["sha256"], loop="loop" in scene, ground=scene["groundMetres"],
                marks=sorted((row for row in marks if 0 <= row["frame"] < scene["frames"]), key=lambda row: row["frame"])[:motion_take.MARKS])


def outputs(result, args):
    """Relative paths that a scene publishes."""
    for number in masters(len(result["performers"])):
        yield from (f"{number}/motion.npz", f"{number}/edit.json")
        yield from (f"{number}/{name}.json" for name in ("face", "chains") if name in result["performers"][int(number)-1])
        if result["unreal"]:
            yield from (f"{number}/motion.ue.json", f"{number}/Import_Ruyi.py")
        if args.get("blender"):
            yield from (f"{number}/skeleton.json", f"{number}/source.fbx", f"{number}/full.blend")
    yield from ("scene.json", "objects.json")
    yield from result.get("files", ())


def describe(job, operation, args, result, hashes):
    """The receipt of a scene: one master per performer, the scene file that belongs to them, and what was checked."""
    import motion_hyperlink as rlink
    from engine import arrays
    from motion_keys import TARGET
    home = job.parent.parent
    scene = _read(job/"scene.json")
    listed = summary(scene, args)
    if any(result.get(key) != value for key, value in listed.items()):
        raise ValueError("The scene file does not say what the result says")
    items = []
    for name in sorted(outputs(result, args)):
        relative = (job/name).relative_to(home).as_posix()
        typ, role = KINDS.get(name) or rlink.kind(Path(name).name, args)
        item = dict(path=relative, type=typ, role=role, **rlink.fingerprint(job, relative))
        number = int(name.split("/")[0]) if "/" in name else None
        if number:
            item["performer"] = scene["performers"][number-1]["name"]
        if typ == "motion.clip":
            row, data = scene["performers"][number-1], arrays(job/name)
            turned, root = data["local_rot_mats"], data["root_positions"]
            if row["sha256"] != item["sha256"] or turned.shape != (scene["frames"], 77, 3, 3) or root.shape != (scene["frames"], 3) or not (np.isfinite(turned).all() and np.isfinite(root).all()):
                raise ValueError("A performer's motion changed after it was measured")
            item.update(skeleton="somaskel77", joints=77, frames=scene["frames"], fps=scene["fps"], unit="m", up="Y", representation="local_rotation_matrices", start=row["start"],
                        metrics=row["metrics"], profile=row["profile"], characterScale=row["characterScale"],
                        fidelity="retargeted" if row["fidelity"] == "native_skeleton" and "smplx22" in row["inputs"] else row["fidelity"])
        if name == "view.json":
            import motion_view
            item.update(motion_view.about(job/name, scene["performers"][0]["sha256"]) or {}, characters=len(scene["performers"]))
        if name in ("scene.blend", "scene.fbx") and result["blendReadback"][name]["sha256"] != item["sha256"]:
            raise ValueError(f"{name} changed after it was read back")
        items.append(item)
    checks, people = [], [row["keys"] for row in scene["performers"]]
    targets, contacts = ([t for keys in people for t in keys[name]] for name in ("targets", "contacts"))
    if targets or contacts or scene["touches"]:
        checks.append(dict(name="effector_targets", status="passed" if all(row["passed"] for row in (*targets, *contacts, *scene["touches"])) else "failed"))
    checks.append(dict(name="limb_reach", status="failed" if any(row["maxShortfallMetres"] > TARGET for keys in people for row in keys["reach"]) else "passed"))
    checks.append(dict(name="body_clearance", status="failed" if scene["between"] or any(keys.get("clearance") for keys in people) else "passed"))
    checks.append(dict(name="artifact_integrity", status="passed"))
    if result["unreal"]:
        checks.append(dict(name="ue_asset_reload", status="not_verified"))
    return dict(schema=rlink.SCHEMA, profile="motion", operation=operation, sources=list(hashes), sourceHashes=hashes, artifacts=items, checks=checks, seams=[],
                performers=[{k: row[k] for k in ("name", "path", "sha256", "start", "characterScale")} for row in scene["performers"]],
                timeline=dict(fps=scene["fps"], frameBase=0, endExclusive=True, blend="smoothstep", ranges=[]), settings={k: args[k] for k in ("rootMotion", "blender", "unreal", "groundMetres") if k in args})


def opened(name):
    """Folder and report of a finished scene, if its receipt still vouches for every file."""
    from motion_hyperlink import checked_status
    from plugin import HOME
    found = SCENE.fullmatch(name)
    if not found:
        raise ValueError(f"{name!r} is not the scene file of a job. Write jobs/<id of a motion_scene job>/scene.json.")
    folder = HOME/"jobs"/found[1]
    status = checked_status(folder, _read(folder/"status.json"))
    if status.get("state") != "done":
        raise ValueError(f"jobs/{found[1]} is no finished scene. " + (status.get("error") or "Wait for it with kimodo_status."))
    return folder, _read(folder/"scene.json")


def admit(name, args):
    """Whole scenes in a tool for single clips: what works, and what has to be written differently."""
    from plugin import film_fps, source
    names = [args["source"]] if "source" in args else [clip["source"] for clip in args["clips"]]
    for path in names:
        if not SCENE.fullmatch(path):
            raise ValueError(f"{path!r} is a single motion among whole scenes. Take only scene.json files, or only motion.npz files.")
        source(path, {".json"})
        _, scene = opened(path)
    if name == "kimodo_review":
        used = ("source", "seconds", "start", "fps", "view", "frames", "film", "description", "views")
        if any(v not in ("front", "side", "back", "top", "follow") for v in args.get("views", ())):
            raise ValueError("A close-up in views is for one person. Use 01/motion.npz with views or problems.")
        if extra := sorted(args.keys()-set(used)):
            more = f" jobs/{Path(names[0]).parts[1]}/view.json is there already for the 3D player." if "viewOnly" in extra else ""
            raise ValueError(f"{', '.join(extra)} is for one person. The review of a whole scene takes {', '.join(used)} and always gives closeups.png of every touch, "
                             f"in a film as long as `seconds`. For stills from any side take one performer: source jobs/{Path(names[0]).parts[1]}/01/motion.npz with views or problems.{more}")
        if round(args.get("seconds", 2)*film_fps(args)) > 240:
            raise ValueError("At most 240 frames: leave fps out, or film the rest with start.")
        if "frames" in args:
            from motion_cast_picture import wanted
            wanted(args, scene)
        return
    allowed = {"motion_compose": ("clips", "blendFrames", "alignHeading", "blender", "unreal", "glb", "rootMotion", "loopMode", "loopBlendFrames", "expectedFrames", "groundMetres"),
               "motion_loop": ("source", "startFrame", "endFrame", "loopMode", "blendFrames", "expectedFrames", "blender", "unreal", "glb", "rootMotion", "groundMetres")}[name]
    extra = sorted(args.keys()-set(allowed))
    if extra:
        verb = "works" if len(extra) == 1 else "work"
        raise ValueError(f"{', '.join(extra)} {verb} on one performer. Leave those options out for the whole scene or edit one performer's motion.npz first.")


def describe_review(job, operation, args, result, hashes):
    """The receipt of a film of a whole scene."""
    import motion_hyperlink as rlink
    from motion_cast_picture import published
    home, items = job.parent.parent, []
    if hashes[args["source"]] != result["sourceSha256"]:
        raise ValueError("The scene changed while it was drawn")
    for name in published(result):
        relative = f"motions/{job.name}/{name}"
        typ, role = ("image", "preview") if name == "closeups.png" else rlink.kind(name, args)
        items.append(dict(path=relative, type=typ, role=role, **rlink.fingerprint(job, relative), **(dict(
            {k: result[k] for k in ("fps", "sourceSha256", "sourceStart", "sourceEnd", "sourceFps", "frameAligned")}, frames=result["frameCount"], skeleton="ruyi.motion.scene.v1", joints=77, fidelity="proxy") if role == "preview" else {})))
    return dict(schema=rlink.SCHEMA, profile="motion", operation=operation, sources=list(hashes), sourceHashes=hashes, artifacts=items, checks=[dict(name="artifact_integrity", status="passed")], seams=[])
