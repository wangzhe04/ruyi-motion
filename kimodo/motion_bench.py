"""Measure an engine on the same performances again and again, and write one snapshot. For developers, not part of the package.

  python motion_bench.py run out.json [--group quick|examples|cycles|full|current|current-quick] [--engine FOLDER] [--jobs 4] [--only TEXT ...] [--part 1/3]
  python motion_bench.py film take.npz request.json [--engine FOLDER]
  python motion_bench.py rescore FOLDER out.json [--engine FOLDER]     what a kept run (--keep) is worth to another engine
  python motion_bench.py merge out.json part.json part.json ...
  python motion_bench.py compare before.json after.json

A score belongs to the way in which the take was made. Every row names it:
  once       the request is solved a single time. Life and style do not give way where the body has no room.
  delivered  what a job of motion_keyframe, motion_fit or motion_scene writes, with all of its rounds.
  film       nothing is solved. The score is read from a finished motion.npz and its request.
Two ways may differ by some points on the same request, so only rows of the same way are compared.

Everything but the score is measured here, on the delivered tracks and without any allowance, so an engine cannot pass by being
lenient with itself. --engine measures another checkout with the same ruler.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
SCHEMA, JOB = "ruyi.motion.benchmark.v1", "jobs/"+"0"*31+"1"
WAYS = "once", "delivered", "film"
CYCLES = "car-full-cycle", "car-full-cycle-low", "car-full-cycle-high"
CARS = "sedan", "compact", "suv", "pickup", "sports", "supercar", "van"
MOST = 4                                       # solvers side by side. More of them wait for each other
SUNK = .022                                    # metres that the skin of a hand may be in a door
WRIST, WRIST_SIDE = (-72., 85.), (-50., 40.)   # degrees that people reach: back and to the palm, to the little finger and to the thumb
FPS = 30
DOWN, UP = .005, .015                          # metres over the floor up to which a sole counts as down, and from which on it is up
SLID, MORE = 2., 1.2                           # a sole slides farther than before if it is so many centimetres and so many times as much


def cases(engine, group):
    """[(name, way)] of a group, what takes longest first."""
    # Use the published common corpus for cross-version comparisons. Keep all new examples
    # (including those requiring newer request fields) in their own explicitly named groups.
    examples = [f"example/{path.stem}" for path in sorted((engine/"guide/examples").glob("*.json"))]
    cycles = [f"cycle/{name}/{car}" for car in reversed(CARS) for name in CYCLES]
    examples.sort(key=lambda name: "cycle" not in name and "ride" not in name)
    if group == "current":
        return [(name, "delivered") for name in cycles+examples]
    if group == "current-quick":
        return [(name, "once") for name in examples]
    shared = json.loads((HERE/"benchmark/2.4.0.json").read_text("utf8"))["cases"]
    examples = [name for name in examples if f"{name}@once" in shared and f"{name}@delivered" in shared]
    return {"quick": [(name, "once") for name in examples], "examples": [(name, "delivered") for name in examples], "cycles": [(name, "delivered") for name in cycles],
            "full": [(name, "delivered") for name in cycles+examples]}[group]


# ---------------------------------------------------------------- the ruler

def runs(mask):
    import numpy as np
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2).tolist()


def in_things(stage):
    """How deep the skin of each hand is in the leaf of a door or drawer, and in anything else it may touch. No allowance.
    What fingers close around is as deep in the hand as it is thick, so only flat things count as sunk in. The depth goes to the nearest side, so it is
    at most half of a thin leaf: a hand right through one is told by `through` in the clearance of the engine."""
    import numpy as np
    import motion_skin
    held, result = {name for name, *_ in stage.holds()}, {}
    doors, things = [], []
    for side in ("left", "right"):
        skin = motion_skin.all_of(f"{side}-hand", stage.turned, stage.xyz, stage.size)
        for solid in stage.placed.solids:
            if solid.ghost or solid.kind in ("handle", "wheel") or solid.carrier in held or solid.soft:
                continue
            low, high = solid.bounds
            local = stage.placed.local(solid, skin)
            near = ((local > low) & (local < high)).all(axis=2)
            if not near.any():
                continue
            deep, flat = np.zeros(stage.n), np.sort(high-low)[1] >= .08*stage.size
            frames = np.flatnonzero(near.any(axis=1))
            deep[frames] = np.maximum(0., -solid.distance(local[frames])).max(axis=1)
            door = flat and solid.carrier is not None and solid.kind in ("panel", "glass")
            (doors if door else things).append((float(deep.max()), side, solid.name, int(deep.argmax()), deep if flat else 0.*deep))
    for name, rows in (("handInDoor", doors), ("handInThings", things)):
        if rows:
            deep, side, solid, f, _ = max(rows, key=lambda row: row[0])
            over = np.max([row[4] for row in rows], axis=0) > SUNK
            result[name] = dict(metres=round(deep, 4), hand=side, thing=solid, frame=f, framesOver=int(over.sum()), over=runs(over)[:6])
    return result


def wrists(stage):
    """Frames in which a wrist is bent farther than people can, and how far at worst."""
    import numpy as np
    from motion_interaction import angles
    tracks, sides, result = angles(stage), np.zeros((2, stage.n), bool), dict(degreesBeyond=0., frame=None)
    for k, side in enumerate(("left", "right")):
        for name, (low, high) in (("wrist", WRIST), ("wristSide", WRIST_SIDE)):
            track = tracks[name, side]
            beyond = np.maximum(low-track, track-high)
            sides[k] |= beyond > 0
            if beyond.max() > result["degreesBeyond"]:
                f = int(beyond.argmax())
                result.update(degreesBeyond=round(float(beyond[f]), 1), frame=f, hand=side, bend=name, degrees=round(float(track[f]), 1))
    return dict(framesBeyond=int(sides.sum()), left=int(sides[0].sum()), right=int(sides[1].sum()), **result)


def feet(stage):
    """Centimetres that a foot travels while it is as low as it stands. slid counts what shows as a slide, crept every bit of it."""
    import numpy as np
    import motion_join as join
    names, slid, crept, worst = stage.names, 0., 0., None
    tracks = np.stack([stage.xyz[:, [names.index(side+"Foot"), names.index(side+"ToeBase")]] for side in ("Left", "Right")], axis=1)/stage.size
    rests, floor = join.stances(tracks), join.lowest(tracks)
    if all(rest is None for rest in rests):
        return None
    for side in (0, 1):
        if rests[side] is None:
            continue
        for a, b, way in join.drags(tracks[:, side], rests[side], floor):
            slid += way
            if worst is None or way > worst[0]:
                worst = way, a, b, ("left", "right")[side]
        foot = tracks[:, side]
        down = (foot[..., 1] < rests[side]+[.02, .015]).all(axis=1)
        step = np.linalg.norm(np.diff(foot[..., [0, 2]], axis=0), axis=2).min(axis=1)
        crept += float(step[down[1:] & down[:-1] & (step > .001)].sum())
    return dict(slidCentimetres=round(100*slid*stage.size, 1), creptCentimetres=round(100*crept*stage.size, 1),
                **(dict(worstCentimetres=round(100*worst[0]*stage.size, 1), frames=[worst[1], worst[2]], foot=worst[3]) if worst else {}))


def soles(stage):
    """Centimetres that each sole slides on what is under it, for people who sit as well: {side: {floor: cm}}. feet() goes by the lowest place where a foot
    ever stood, so a foot that rubs over the floor of a car does not show there. Only what carries the sole counts, not the seat beside it, and on
    a thing that moves its own space. A foot that turns on its ball does not slide: the point that moves least says how far it went."""
    import numpy as np
    from motion_interaction import Scene
    from motion_solids import kind_of
    scene, size, result = Scene(stage), stage.size, {}
    beside = "handle", "wheel", "panel", "glass", "seat", "back"
    floors = [solid for solid in stage.placed.solids if not solid.ghost and solid.kind not in beside]
    for side in ("left", "right"):
        points, rows = scene.feet()[side]["points"], {}
        carried = np.zeros(points.shape[:2])
        for solid in (*floors, None):
            if solid is None:
                # What lies on the ground carries the foot there, and not the ground a centimetre below it.
                here, gap, under = points, points[..., 1]-stage.ground, 1.-carried
            else:
                here = scene.local(solid, points)
                gap, above = (solid.distance(scene.local(solid, points+[0., up, 0.])) for up in (0., .035*size))
                under = above-gap > .0175*size
                if kind_of(solid) in beside:
                    # Only its name says so, and a doorstep, a step stool and a railway platform sound like that as well. Then a whole foot has to be on it.
                    under &= ((gap < UP*size) & under)[:, :2].all(axis=1, keepdims=True)
            down = np.clip((UP*size-gap)/((UP-DOWN)*size), 0., 1.)*under
            carried = np.maximum(carried, down)
            both, step = np.minimum(down[1:], down[:-1]), 100*np.linalg.norm(np.diff(here, axis=0)[..., [0, 2]], axis=-1)
            # Points come down and leave little by little. One that is hardly down hardly has a say.
            most, far = both.max(axis=1), np.where(both > 0, step, 0.).max(axis=1)
            way = float(np.min(both*step+(most[:, None]-both)*far[:, None], axis=1).sum())
            if way >= .05:
                name = solid.name if solid else "ground"
                rows[name] = max(rows.get(name, 0.), round(way, 1))      # Parts of one name lie side by side or in each other.
        result[side] = rows
    return result


def without_soles(before, after):
    """Cases of the newer snapshot that cannot be compared, because one of the two does not have them or their soles."""
    whole = lambda found, key: bool(rows := found["cases"].get(key, {}).get("takes")) and all("soles" in take for take in rows)  # noqa: E731
    return [key for key, row in after["cases"].items() if row["takes"] and not (whole(before, key) and whole(after, key))]


def slid_farther(before, after):
    """[(case, side, floor, centimetres before, and now)] where a sole slides clearly farther than in the older snapshot."""
    rows = []
    for key, new in after["cases"].items():
        for one, two in zip(before["cases"].get(key, {}).get("takes", ()), new["takes"]):
            for side in ("left", "right") if "soles" in one and "soles" in two else ():
                for floor, way in two["soles"][side].items():
                    was = one["soles"][side].get(floor, 0.)
                    if way > was+SLID and way > MORE*was:
                        rows.append((key, side, floor, was, way))
    return rows


def torso(stage):
    """Seconds in which the spine stands still like wood while an arm, a leg or the pelvis works."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    def pace(*joints):
        local = stage.local[:, [stage.names.index(name) for name in joints]]
        step = np.einsum("fjki,fjkl->fjil", local[:-1], local[1:])
        turn = np.degrees(Rotation.from_matrix(step.reshape(-1, 3, 3)).magnitude()).reshape(len(step), -1)*FPS
        return np.convolve(np.pad(np.sqrt((turn**2).mean(axis=1)), 1, mode="edge"), np.ones(3)/3, "valid")
    if stage.n < 4:
        return None
    spine = pace("Spine1", "Spine2", "Chest")
    rest = np.max([pace(*names) for names in (("LeftArm", "LeftForeArm"), ("RightArm", "RightForeArm"), ("LeftLeg", "LeftShin", "RightLeg", "RightShin"), ("Hips",))], axis=0)
    still = (spine < 2.) & (rest > 25.)
    return dict(seconds=round(float(still.sum())/FPS, 2), longest=round(max((b-a for a, b in runs(still)), default=0)/FPS, 2))


def grips(stage, keys):
    """What the hands do at their places: metres beside them, metres they drift, degrees they turn on what they hold, and the fastest wrist."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    targets = [row["errorMetres"] for row in keys.get("targets", ()) if "hand" in str(row.get("joint", "")).lower() and row.get("errorMetres") is not None]
    drift = [row["maxDriftMetres"] for row in keys.get("contacts", ()) if str(row.get("joint", "")).endswith("hand")]
    most, where = 0., None
    for row in stage.contacts:
        if not row["joint"].endswith("hand"):
            continue
        a, b, turned = row["startFrame"], min(row["endFrame"], stage.n), stage.turn(row["joint"][:-5].capitalize()+"Hand")
        if row.get("object") in stage.moving:
            turned = np.einsum("nji,njk->nik", stage.moving[row["object"]][0], turned)
        if b-a > 1:
            way = np.degrees(Rotation.from_matrix(turned[a].T @ turned[a:b]).magnitude())
            if way.max() > most:
                most, where = float(way.max()), dict(joint=row["joint"], frames=[a, b], object=row.get("object"))
    bend = [stage.local[:, stage.names.index(side+"Hand")] for side in ("Left", "Right")]
    speed = max(float(np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", way[:-1], way[1:])).magnitude()).max()) for way in bend) if stage.n > 1 else 0.
    return dict(errorMetres=round(max(targets, default=0.), 4), driftMetres=round(max(drift, default=0.), 4), turnsDegrees=round(most, 1), **({"turnsIn": where} if where else {}),
                wristDegreesPerFrame=round(speed, 1))


def take(stage, keys, told=None):
    """One performer: the verdict of the engine, then the ruler."""
    told = told or keys.get("interaction") or {}
    row = dict(passed=keys.get("passed"), score=told.get("score"), **{key: told[key] for key in ("scoreV2", "scores", "scoresV2", "counts", "per10Seconds") if key in told})
    row["clearance"] = [{k: r[k] for k in ("part", "obstacle", "depthMetres", "startFrame", "endFrame")} for r in keys.get("clearance", ())][:6]
    row["worst"] = [f"{r['severity']} {r['kind']} {r['frame']}" for r in told.get("worst", ())]
    row.update(in_things(stage), wrist=wrists(stage), feet=feet(stage), soles=soles(stage), stiffTorso=torso(stage), grip=grips(stage, keys))
    return row


# ---------------------------------------------------------------- making a take

def made(name, way, folder):
    """Solve one case in this process and leave its files in the folder: frames, processor seconds, more to say."""
    import engine
    import plugin
    import motion_keys
    from motion_recipes import example
    for sub in ("jobs", "inbox", "motions"):
        (folder/sub).mkdir(parents=True, exist_ok=True)
    plugin.HOME = engine.HOME = folder
    if way == "once":
        motion_keys.YIELDS = ()
    kind, source, *car = name.split("/")
    recipe, job = example(source), folder/JOB
    if job.exists():
        shutil.rmtree(job)                         # Left by a run that was stopped in the middle of this case.
    job.mkdir()
    tool, begun, still = "motion_fit" if kind == "cycle" else recipe.get("tool", "motion_keyframe"), time.process_time(), lambda text: None
    if tool == "motion_fit":
        import motion_fit_solve
        try:
            row = motion_fit_solve.fit(job, dict(example=source, variants=False, kits=[dict(preset=car[0])]), still)["takes"][0]
        except ValueError as error:
            # This performance needs something that the car has not, a running board for example. An answer, not a fault.
            return 0, time.process_time()-begun, dict(verdict="cannot", reason=str(error))
        return row["frames"], time.process_time()-begun, dict(verdict=row["verdict"], rounds=row["rounds"], **{k: row[k] for k in ("changes", "reason", "retimed") if k in row})
    if tool == "motion_scene":
        import motion_cast
        import motion_cast_files
        args = motion_cast.prepared(plugin.typed_arguments(recipe["request"], motion_cast.FULL))
        motion_cast.validate(args)
        plugin.save(job/"request.json", dict(name=tool, args=args))
        frames = motion_cast_files.perform(job, args, still)["frames"]
        return frames, time.process_time()-begun, {}
    args = motion_keys.prepared(plugin.typed_arguments(recipe["request"], plugin.TOOLS["motion_keyframe"]["inputSchema"]))
    motion_keys.validate(args)
    plugin.save(job/"request.json", dict(name=tool, args=args))
    result = motion_keys.keyframe(job, args, still)
    spent = time.process_time()-begun
    plugin.save(job/"keys.json", dict(keys=result["keys"]))
    return result["frames"], spent, {}


def takes(folder, judged=False):
    """The ruler on the files of a case: a row for every performer, and whether what they do together is right. judged asks this engine for the verdict,
    else it is the one that was written with the files."""
    import engine
    import plugin
    import motion_around
    import motion_interaction
    plugin.HOME = engine.HOME = folder
    job, read = folder/JOB, lambda path: json.loads(path.read_text("utf8"))  # noqa: E731
    if (job/"scene.json").is_file():
        scene, rows = read(job/"scene.json"), []
        for person in scene["performers"]:
            stage = motion_around.of_source(person["path"].replace(person["path"].split("/")[1], job.name), engine.arrays(folder/"jobs"/job.name/person["path"].split("/", 2)[2]))
            told = motion_interaction.report(stage) if judged else None
            rows.append(dict(performer=person["name"], **take(stage, person["keys"], told)))
        return rows, scene["passed"]
    job = job/"01" if (job/"01").is_dir() else job
    if not (job/"keys.json").is_file():
        return [], False
    args = read(job/"request.json")["args"]
    return [film(job/"motion.npz", args)[0] if judged else take(stage_of(job/"motion.npz", args)[0], read(job/"keys.json")["keys"])], True


def stage_of(path, args):
    """The stage of a finished take of one person."""
    import engine
    import motion_around
    import motion_keys
    import motion_keys_solve as solver
    from compose import skeleton
    args = motion_keys.motion_kit.expand(args)
    # How far a handle leans in the fist stands in the report beside the take. An old engine knows of no leaning.
    report = next((path.with_name(name) for name in ("keys.json", "edit.json") if path.with_name(name).is_file()), None)
    if report and "objects" in args and hasattr(motion_keys, "leaning"):
        args = motion_keys.leaning(args, (json.loads(report.read_text("utf8")).get("keys") or {}).get("leans"))
    sk = skeleton(77)
    return motion_around.of_request(args, solver.replay(engine.arrays(path), sk), sk), args


def film(path, args):
    """A finished take and its request, judged by this engine without solving anything."""
    import motion_interaction
    stage, plain = stage_of(path, args)
    rows = motion_interaction.measure(stage)
    told = motion_interaction.report(stage, overlaps=rows)
    return take(stage, dict(passed=None, clearance=rows), told), stage.n


def one(engine, name, way, out, keep):
    """The child process: one case into one file."""
    sys.path.insert(0, str(engine))
    begun = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="bench-", ignore_cleanup_errors=True) as tmp:
        folder = (Path(keep)/name.replace("/", "~") if keep else Path(tmp)).resolve()
        frames, spent, more = made(name, way, folder)
        rows, together = takes(folder)
    result = dict(row_of(name, way, rows, together, frames), cpuSeconds=round(spent, 1), cpuSecondsPerSecond=round(spent/(frames/FPS), 2) if frames else None,
                  wallSeconds=round(time.monotonic()-begun, 1), **more)
    Path(out).write_text(json.dumps(result, ensure_ascii=False), "utf8")


def row_of(name, way, rows, together, frames):
    lowest = lambda key: min((row[key] for row in rows if row.get(key) is not None), default=None)  # noqa: E731
    return dict(case=name, way=way, passed=bool(rows) and together and all(row["passed"] for row in rows), score=lowest("score"),
                **({"scoreV2": lowest("scoreV2")} if lowest("scoreV2") is not None else {}), frames=frames, takes=rows)


# ---------------------------------------------------------------- the snapshot

def version(engine):
    sys.path.insert(0, str(engine))
    try:
        import runtime_payload
        return runtime_payload.version()
    finally:
        sys.path.remove(str(engine))


def commit(engine):
    found = subprocess.run(["git", "-C", str(engine), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True)
    return found.stdout.strip() or None


LOADED = "measured under load, not comparable"


def snapshot(engine, rows, *, label=None, loaded=False):
    """loaded: other work ran on this computer. The takes and their scores are the same then, the seconds are not worth anything."""
    rows = {f"{row['case']}@{row['way']}": row for row in rows}
    return dict(schema=SCHEMA, engine=label or version(engine), commit=commit(engine), **({"times": LOADED} if loaded else {}), ways={way: text for way, text in dict(
        once="solved a single time, nothing gives way", delivered="the whole job with its rounds", film="read from a finished file").items() if any(row["way"] == way for row in rows.values())},
        summary=summed(rows.values()), cases=dict(sorted(rows.items())))


def summed(rows):
    """The few numbers of a release note, per group and way."""
    import statistics
    result = {}
    for group in ("example", "cycle"):
        for way in WAYS:
            mine = [row for row in rows if row["case"].startswith(group+"/") and row["way"] == way and row["takes"]]
            if not mine:
                continue
            takes = [t for row in mine for t in row["takes"]]
            scores = [row["score"] for row in mine if row["score"] is not None]
            later = [row["scoreV2"] for row in mine if row.get("scoreV2") is not None]
            result[f"{group}@{way}"] = dict(
                cases=len(mine), passed=sum(bool(row["passed"]) for row in mine), score=dict(least=min(scores), median=statistics.median(scores)),
                **({"scoreV2": dict(least=min(later), median=statistics.median(later))} if later else {}),
                handInDoorMetres=max((t["handInDoor"]["metres"] for t in takes if "handInDoor" in t), default=0.),
                handInDoorFramesOver=sum(t["handInDoor"]["framesOver"] for t in takes if "handInDoor" in t),
                wristFramesBeyond=sum(t["wrist"]["framesBeyond"] for t in takes), footSlideCentimetres=round(sum(t["feet"]["slidCentimetres"] for t in takes if t["feet"]), 1),
                stiffTorsoSeconds=round(sum(t["stiffTorso"]["seconds"] for t in takes if t["stiffTorso"]), 1),
                **({"cpuSecondsPerSecond": round(statistics.median(row["cpuSecondsPerSecond"] for row in mine), 1)} if way != "film" else {}))
    return result


def environment():
    """What a job without a model sees, and nothing of the person's own registry."""
    return dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", RUYI_TOOLBOX_HOME=str(Path(tempfile.gettempdir())/"motion-bench-registry"))


def solve(engine, name, way, parts, keep):
    """One case in a process of its own. A part that is there already is not made again."""
    out = parts/f"{name.replace('/', '~')}@{way}.json"
    if not out.is_file():
        command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "one", str(engine), name, way, str(out), str(keep or "")]
        done = subprocess.run(command, env=environment(), capture_output=True, text=True, encoding="utf8", errors="replace")
        if done.returncode or not out.is_file():
            return dict(case=name, way=way, error=(done.stderr or done.stdout)[-1200:], score=None, passed=False, takes=[])
    return json.loads(out.read_text("utf8"))


def run(args):
    engine, chosen = args.engine.resolve(), cases(args.engine.resolve(), args.group)
    chosen = [row for row in chosen if not args.only or any(text in row[0] for text in args.only)]
    if args.part:
        k, n = map(int, args.part.split("/"))
        chosen = chosen[k-1::n]
    parts = args.parts or args.out.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    rows, begun = [], time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max(1, min(MOST, args.jobs))) as pool:
        for done in concurrent.futures.as_completed([pool.submit(solve, engine, *row, parts, args.keep and args.keep.resolve()) for row in chosen]):
            rows.append(row := done.result())
            print(f"{len(rows)}/{len(chosen)} {time.monotonic()-begun:5.0f} s  {line(row)}", flush=True)
    write(args.out, snapshot(engine, rows, label=args.label, loaded=args.loaded))
    if failed := [row["case"] for row in rows if "error" in row]:
        raise SystemExit("Not solved: "+", ".join(failed))


def rescore(args):
    """Every kept take of a run, judged by this engine: a stricter ruler and a better motion are two different things."""
    sys.path.insert(0, str(args.engine.resolve()))
    rows = []
    for folder in sorted(args.folder.resolve().iterdir()):
        found, together = takes(folder, judged=True)
        if found:
            rows.append(row_of(folder.name.replace("~", "/"), "film", [dict(row, passed=not row["clearance"]) for row in found], together, None))
            print(line(rows[-1]), flush=True)
    write(args.out, snapshot(args.engine.resolve(), rows, label=args.label))


def write(path, found):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(found, ensure_ascii=False, indent=1)+"\n", "utf8", newline="\n")
    print(json.dumps(found["summary"], indent=1))


def line(row):
    if "error" in row:
        return f"{row['case']:44} {row['way']:10} FAILED {row['error'].strip().splitlines()[-1][:160]}"
    if not row["takes"]:
        return f"{row['case']:44} {row['way']:10} cannot {row['reason'][:160]}"
    worst = lambda key, part: max((t[key][part] for t in row["takes"] if t.get(key)), default=0)  # noqa: E731
    return (f"{row['case']:44} {row['way']:10} {'passed' if row['passed'] else 'FAILS ':6} score {row['score']}{'' if row.get('scoreV2') is None else ' v2 '+str(row['scoreV2'])}  door {100*worst('handInDoor', 'metres'):.1f} cm"
            f" ({worst('handInDoor', 'framesOver')} f)  wrist {sum(t['wrist']['framesBeyond'] for t in row['takes'])} f  slid {worst('feet', 'slidCentimetres')} cm  "
            f"stiff {worst('stiffTorso', 'seconds')} s"+(f"  cpu {row['cpuSecondsPerSecond']} s/s" if "cpuSecondsPerSecond" in row else ""))


def compare(args):
    """Two snapshots side by side as a table for release notes. Only rows of the same way are compared."""
    before, after = (json.loads(path.read_text("utf8")) for path in (args.before, args.after))
    most = lambda name, part, scale=1: lambda row: round(scale*max((t[name][part] for t in row["takes"] if t.get(name)), default=0), 1)  # noqa: E731
    columns = {"score": lambda row: row["score"], "scoreV2": lambda row: row.get("scoreV2", "-"), "passed": lambda row: "yes" if row["passed"] else "no",
               "hand in door, cm": most("handInDoor", "metres", 100), "wrist frames beyond": lambda row: sum(t["wrist"]["framesBeyond"] for t in row["takes"]),
               "feet slid, cm": most("feet", "slidCentimetres"), "stiff torso, s": most("stiffTorso", "seconds"), "CPU s per s": lambda row: row.get("cpuSecondsPerSecond", "-")}
    if loaded := [found["engine"] for found in (before, after) if "times" in found]:
        columns.pop("CPU s per s")
        print(f"No CPU times: those of {' and '.join(loaded)} were {LOADED}.\n")
    print(f"{before['engine']} -> {after['engine']}\n\n| case | way | "+" | ".join(columns)+" |\n"+"|---"*(len(columns)+2)+"|")
    for key, new in after["cases"].items():
        old = before["cases"].get(key)
        cells = []
        for read in columns.values():
            a, b = (("-" if row is None else "error" if "error" in row else read(row) if row["takes"] else "cannot") for row in (old, new))
            cells.append(str(b) if a == b else f"{a} -> **{b}**")
        print(f"| {new['case']} | {new['way']} | "+" | ".join(cells)+" |")
    # The right foot of the sedan cycle in the two low cars. 2.2 repaired it for one of them, and the other got worse by that.
    named = [f"cycle/car-full-cycle/{car}@delivered" for car in ("sports", "supercar")]
    known = lambda key, found: [take["soles"]["right"] for take in found["cases"].get(key, {}).get("takes", ()) if "soles" in take]  # noqa: E731
    if any(known(key, found) for key in named for found in (before, after)):
        print("\nSoles, centimetres on each floor. "+"  ".join(f"{key.split('/')[-1].split('@')[0]}, right: {known(key, before)} -> {known(key, after)}." for key in named))
        farther, open_ = slid_farther(before, after), without_soles(before, after)
        if len(open_) < sum(bool(row["takes"]) for row in after["cases"].values()):
            print("No sole slides farther than before." if not farther else "Farther than before: "+"; ".join(f"{key} {side} on {floor} {was} -> {way}" for key, side, floor, was, way in farther))
        if open_:
            print(f"Not compared, because their soles were not measured: {len(open_)} cases, {', '.join(open_[:4])}{' ...' if len(open_) > 4 else ''}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["one"]:
        return one(Path(argv[1]), *argv[2:6])
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command", required=True)
    job = sub.add_parser("run")
    job.add_argument("out", type=Path)
    job.add_argument("--group", choices=("quick", "examples", "cycles", "full", "current", "current-quick"), default="quick")
    job.add_argument("--jobs", type=int, default=MOST)
    job.add_argument("--only", nargs="+", help="only cases with one of these texts in their name")
    job.add_argument("--part", help="1/3: the first of three parts, for machines side by side")
    job.add_argument("--parts", type=Path, help="folder for the finished cases, so that a stopped run goes on")
    job.add_argument("--keep", type=Path, help="keep every take in this folder")
    job.add_argument("--loaded", action="store_true", help="other work runs on this computer: the scores count, the times are marked as not comparable")
    again = sub.add_parser("rescore")
    again.add_argument("folder", type=Path)
    again.add_argument("out", type=Path)
    shown = sub.add_parser("film")
    shown.add_argument("take", type=Path)
    shown.add_argument("request", type=Path)
    for one_of in (job, again, shown):
        one_of.add_argument("--engine", type=Path, default=HERE)
        one_of.add_argument("--label")
    joined = sub.add_parser("merge")
    joined.add_argument("out", type=Path)
    joined.add_argument("more", nargs="+", type=Path)
    both = sub.add_parser("compare")
    both.add_argument("before", type=Path)
    both.add_argument("after", type=Path)
    args = cli.parse_args(argv)
    if args.command == "film":
        sys.path.insert(0, str(args.engine.resolve()))
        saved = json.loads(args.request.read_text("utf8"))
        print(json.dumps(film(args.take, saved.get("args", saved))[0], ensure_ascii=False, indent=1))
    elif args.command == "merge":
        found = [json.loads(path.read_text("utf8")) for path in args.more]
        if len({(row["engine"], row["commit"]) for row in found}) > 1:
            raise SystemExit("These parts come from different engines")
        cases_ = {key: row for part in found for key, row in part["cases"].items()}
        write(args.out, dict(found[0], **{key: part[key] for part in found for key in ("times",) if key in part}, ways={k: v for part in found for k, v in part["ways"].items()}, summary=summed(cases_.values()), cases=dict(sorted(cases_.items()))))
    else:
        dict(run=run, rescore=rescore, compare=compare)[args.command](args)


if __name__ == "__main__":
    main()
