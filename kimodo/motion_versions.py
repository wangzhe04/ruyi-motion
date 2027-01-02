"""Several independent performances of one keyframe request. Admission stays light."""
from copy import deepcopy
import math
import os
import random
import re

KINDS = ("side", "tempo", "pause", "depth", "gaze", "feet", "poses")
MIN_CM = 4.0
HELP = ('Write versions as {"count":4,"seed":1,"loop":true} with count 2 to 8, an optional integer seed, '
        'a boolean loop and optionally vary listing unique choices from '+", ".join(KINDS)+'.')
FIXED = "The request fixes the side, so add another choice to versions.vary."
SCHEMA = dict(type="object", required=["count"], additionalProperties=False,
              description='2 to 8 checked takes, one sheet and with glb one file per take plus all clips together. Default seed 1. Vary all or list kinds. Loop in place.',
              properties=dict(count=dict(type="integer", minimum=2, maximum=8), seed=dict(type="integer"),
                              loop=dict(type="boolean"), vary=dict(type="array", uniqueItems=True, minItems=1,
                                                                  items=dict(type="string", enum=list(KINDS)))))


def validate(args):
    from jsonschema import Draft202012Validator
    import motion_keys
    spec = args["versions"]
    if not Draft202012Validator(SCHEMA).is_valid(spec):
        raise ValueError(HELP)
    if args.get("draft") or "between" in args:
        raise ValueError("For versions use checked CPU poses without draft or between.")
    if spec.get("loop") and ("base" in args or (motion_keys.length(args) or 0) < 6):
        raise ValueError("For looping versions write at least six frames of new poses without a base.")
    if spec.get("vary") == ["side"] and not can_swap(args):
        raise ValueError(FIXED)


def _sided(value):
    if isinstance(value, dict):
        return any(_sided(k) or _sided(v) for k, v in value.items())
    if isinstance(value, list):
        return any(map(_sided, value))
    return isinstance(value, str) and bool(re.search(r"(?<![a-z])(?:left|right)|左|右|惯用|慣用", value, re.I))


def keep_side(args):
    """Read the plan and sequence before expansion removes them."""
    spec = args["versions"]
    if not (_sided(args.get("action")) or _sided(args.get("sequence")) or "kits" in args):
        return args
    from jsonschema import Draft202012Validator
    if not Draft202012Validator(SCHEMA).is_valid(spec):
        raise ValueError(HELP)
    vary = [k for k in spec.get("vary", KINDS) if k != "side"]
    if not vary:
        raise ValueError(FIXED)
    return dict(args, versions=dict(spec, vary=vary))


def can_swap(args):
    """Limb controls are a demonstration. Named sides, fixed scenery and checked directions are instructions."""
    import motion_mirror
    if any(k in args for k in ("base", "kits", "speech")) or _sided(args.get("action")):
        return False
    if any(_sided(solid) or motion_mirror.solid(solid) != solid for solid in args.get("obstacles", ())):
        return False
    if _sided([args.get(k) for k in ("taskChecks", "surfaceChecks", "layers", "style", "chains")]):
        return False
    task = args.get("taskChecks", {})
    if any(row["position"][0] for row in task.get("places", ())) or any(row["yawDegrees"] for row in task.get("facing", ())):
        return False
    for pose in args["poses"]:
        if "source" in pose.get("pose", {}) or _sided([pose.get(k) for k in ("name", "role", "purpose")]):
            return False
        # Where somebody stands, which way the walk and the turn go, and what they look at far off belong to the place, not to the hand.
        pelvis, look = pose.get("pelvis", {}), pose.get("head", {}).get("lookAt")
        if abs(pelvis.get("position", [0])[0]) > .1 or abs(pelvis.get("yawDegrees", 0)) > 30:
            return False
        if isinstance(look, list) and abs(look[0]) > .1 and math.hypot(look[0], look[2]) > 1:
            return False
    for obj in args.get("objects", ()):
        if (_sided(obj["name"]) or obj.get("origin", [0])[0] or obj.get("points", [0])[0]
                or any(k in obj for k in ("drive", "mechanism", "flights"))
                or any(key.get("position", [0])[0] or key.get("degrees") for key in obj.get("keys", ()))
                or any("palmPose" in hold for hold in obj.get("held", ()))):
            return False
    return True


def _pause(a, b):
    """A held pose or two equal body poses, including a waiting head turn."""
    def body(row):
        return {k: v for k, v in row.items() if k not in ("frame", "head", "role", "name", "purpose", "ease")}
    return a.get("ease") == "hold" or body(a) == body(b)


def timing(args, kinds, rng, rank, count, amount, loop, taken):
    """Allocate a whole number of frames to each span. Move exclusive ends with the last held sample."""
    import motion_keys
    from motion_fit_solve import remap
    if "base" in args:
        return args
    last = motion_keys.length(args)-1
    if last < 1:
        return args
    poses = {p["frame"]: p for p in args["poses"]}
    times = sorted({0, last, *poses})
    # Stratify the total tempo, independently of the order of the workers.
    duration = 1.
    if "tempo" in kinds:
        speed = .88+.27*(rank+rng.uniform(.1, .9))/count
        duration = 1/(1+(speed-1)*amount)
    low, high = max(len(times)-1, math.ceil(last/1.15), 5 if loop else 1), min(motion_keys.MAX_FRAMES-1, math.floor(last/.88))
    target = min(high, max(low, round(last*duration)))
    if {"speech", "tempo"} & args.keys() or loop and "tempo" not in kinds:       # Words and music keep their frames.
        # Leave the action alone. Stagger the rest after its last key.
        if loop and last+rank <= high:
            return dict(args, frames=last+rank+1)
        return args
    if loop:
        target = min((n for n in range(low, high+1) if n not in taken),
                     key=lambda n: abs(target-n), default=target)
    spans = []
    # Let pauses absorb most of the difference. Two opposite choices of where to wait
    # shift the action within the cycle even after the total lengths are normalized.
    phase = (1 if rank % 2 else -1)*rng.uniform(.42, .72)*amount
    for a, b in zip(times, times[1:]):
        weight = 1.
        rest = a not in poses or b not in poses or _pause(poses[a], poses[b])
        if rest and "pause" in kinds:
            weight += phase*(1 if a+b < last else -1)
        elif "tempo" in kinds:
            weight += rng.uniform(-.09, .09)*amount
        spans.append((b-a)*weight)
    places = {0: 0}
    for i, (a, b) in enumerate(zip(times, times[1:]), 1):
        at = round(target*sum(spans[:i])/sum(spans))
        places[b] = min(target-(len(times)-1-i), max(places[a]+1, at))

    def move(f):
        from bisect import bisect_left
        if f >= last:
            return target+f-last
        i = bisect_left(times, f)
        if times[i] == f:
            return places[f]
        a, b = times[i-1:i+1]
        return round(places[a]+(f-a)*(places[b]-places[a])/(b-a))

    result, changed = remap(args, places, move)
    return result if changed else args


def _free(args, row):
    if set(row)-{"head", "spine", "name", "frame", "role", "purpose"}:
        return False
    windows = [*args.get("contacts", ()), *args.get("surfaceChecks", ()), *args.get("ballistic", ())]
    for obj in args.get("objects", ()):
        windows.extend(obj.get("held", ()))
    for rows in args.get("taskChecks", {}).values():
        windows.extend(w for w in rows if isinstance(w, dict))
    f = row["frame"]
    return not any(w.get("frame") == f or w.get("startFrame", f+1) <= f <= w.get("endFrame", -1) for w in windows)


def variation(original, index, attempt, amount, taken=()):
    """A separate stream per take and attempt. Never edit a borrowed pose, prop destination or authored check."""
    import motion_mirror
    # Callers of the Python API may reuse a pose dictionary at several keys.
    args = deepcopy({k: v for k, v in original.items() if k != "poses"})
    args["poses"] = [deepcopy(pose) for pose in original["poses"]]
    spec = args.pop("versions")
    seed, count = int(spec.get("seed", 1)), int(spec["count"])
    kinds = set(spec.get("vary", KINDS))
    rng = random.Random(f"{seed}/{index}/{attempt}")
    ranks = list(range(count))
    random.Random(seed).shuffle(ranks)
    rank = ranks[index]
    swap = "side" in kinds and can_swap(args) and bool((index+seed) % 2)
    if swap:
        args = motion_mirror.request(args)
    notes = ["mirrored"] if swap else []
    poses = args["poses"]
    if "poses" in kinds and amount and (rank % 2 or attempt):
        free = [p for p in poses[1:-1] if _free(args, p)]
        if free:
            row = rng.choice(free)
            row["ease"] = "hold"
            notes.append(f"hold pose {poses.index(row)+1}")
    if "tempo" in kinds or "pause" in kinds or spec.get("loop"):
        args = timing(args, kinds, rng, rank, count, amount, spec.get("loop"), taken)
    poses = args["poses"]
    if "gaze" in kinds and amount:
        first = poses[0]
        head = first.get("head", {})
        if "lookAt" not in head and "pose" not in first:
            angle = round(rng.uniform(12, 32)*amount)*(1 if rank % 2 else -1)
            yaw = max(-80, min(80, head.get("yawDegrees", 0)+angle))
            first["head"] = dict(head, yawDegrees=yaw)
            notes.append(f"look {yaw:+g}°")
    if "depth" in kinds and amount:
        change = rng.uniform(.04, .11)*amount*(1 if rank % 2 else -1)
        bent = False
        for pose in poses:
            spine = pose.get("spine", {})
            if abs(spine.get("leanDegrees", 0)) >= 5:
                spine["leanDegrees"] = max(-40, min(80, round(spine["leanDegrees"]*(1+change), 2)))
                bent = True
            pelvis = pose.get("pelvis", {})
            if "position" in pelvis and "anchor" not in pelvis:
                x, y, z = pelvis["position"]
                depth = 1.008*args.get("characterScale", 1.)+args.get("groundMetres", 0.)-y
                if depth > .08 and not any(s.split("@")[0] == "pelvis" for s in pose.get("support", ())):
                    pelvis["position"] = [x, y-min(depth, .22)*change, z]
                    bent = True
        if bent:
            notes.append(f"bend {change:+.0%}")
    if "feet" in kinds and amount and not any(k in args for k in ("base", "ballistic", "surfaceChecks")):
        # Explicit foot targets and pins stay exactly where they are. Only choose an unwritten stance.
        fixed = (any(c["joint"].endswith("-foot") for c in args.get("contacts", ()))
                 or any(not box.get("ghost") for box in args.get("obstacles", ())) or args.get("taskChecks", {}).get("steps"))
        if not fixed and not any(set(row) & {"leftFoot", "rightFoot", "move", "way", "pose", "support"} for row in poses):
            width = round(rng.uniform(-.019, .027)*amount, 3)
            step = round(rng.uniform(-.025, .025)*amount, 3)
            for name, side in (("leftFoot", 1), ("rightFoot", -1)):
                poses[0][name] = dict(position=[side*(.1*args.get("characterScale", 1.)+width), args.get("groundMetres", 0.), side*step])
            notes.append(f"foot x/z {width*100:+.1f}/{step*100:+.1f} cm")
    return args, notes


def close(r, p, face):
    import numpy as np
    from motion_carry import close as fade
    from motion_edit import close_cycle
    blend = min(12, len(r)//2)
    # A small weight shift is not travel. Remove it only inside the two fades,
    # otherwise inPlace would slide every intervening hand off its world target.
    shift = (p[-1]-p[0])*[1., 0., 1.]
    if np.linalg.norm(shift) < .06:
        w = np.clip(1-np.arange(len(p))/(blend-1), 0, 1)
        w = w*w*(3-2*w)
        p = p+.5*(w-w[::-1])[:, None]*shift
    r, p = close_cycle(r, p, "inPlace", blend)
    return r, p, {k: fade(v, blend) for k, v in face.items()} if face else face


def aligned(data, size=1.):
    """101 equal phases, all SOMA joints, one rigid alignment at the first pelvis, retaining the path."""
    import numpy as np
    from motion_take import body
    take = body(data, size)
    xyz = take["xyz"]-take["root"][0]
    front = take["world"][0, 0, :, 2]
    yaw = math.atan2(front[0], front[2])
    s, c = math.sin(yaw), math.cos(yaw)
    xyz = xyz @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    t = np.linspace(0, len(xyz)-1, 101)
    a, b = np.floor(t).astype(int), np.ceil(t).astype(int)
    return xyz[a]+(xyz[b]-xyz[a])*(t-a)[:, None, None]


def distance(a, b):
    import numpy as np
    return float(np.linalg.norm(a-b, axis=-1).mean()*100)


def workers(count):
    import motion_cpu_slots as slots
    if not slots.compute.setting("RUYI_MOTION_CPU_PARALLEL", 1, 1):
        return 1
    try:
        import psutil
        available = slots._available() if os.name == "nt" else psutil.virtual_memory().available
        limit = slots.compute.setting("RUYI_MOTION_CPU_SLOTS", 4, 4)
        return slots._capacity(min(count, limit), slots._cores(), available)
    except (ImportError, OSError, RuntimeError):
        return 1


def fault(report):
    keys = report["keys"]
    task = keys.get("task", {})
    if not keys["passed"]:
        return next(iter(keys["warnings"]), "Missed a target, contact or clearance check")
    if task.get("unmeasured") or task.get("declaredPassed") is False or keys.get("surfaceChecks", {}).get("passed") is False:
        return "An authored task or surface check did not pass"
    if loop := report.get("loop"):
        after = loop["after"]
        if (after["poseGapMetres"] > .001 or after["rotationGapDegrees"] > .1
                or after["rootVelocityGapMetresPerSecond"] > .01 or after["angularVelocityGapDegreesPerSecond"] > 1):
            return "Loop ends differ"
        drift = after["sidewaysDriftMetres"]
        if drift is not None and drift > .03:
            return f"Planted feet drift {drift*100:.1f} cm"
    return ""


def solve(folder, args, loop):
    import motion_geometry_cache
    from compose import skeleton
    from engine import arrays
    from motion_keys import keyframe
    from motion_quality import cycle_evidence
    from plugin import save
    try:
        with motion_geometry_cache.job(enabled="base" not in args and os.getenv("RUYI_MOTION_GEOMETRY_CACHE") != "0"):
            report = keyframe(folder, args, lambda stage: None, close=close if loop else None)
        data = arrays(folder/"motion.npz")
        if loop:
            report["loop"] = dict(periodFrames=report["frames"]-1, terminalClosureKey=True,
                                  after=cycle_evidence(data, skeleton(77), 30, "inPlace"))
        for pin in (*report["keys"].get("pins", ()), *report["keys"].get("fewerPins", ())):
            pin["source"] = f"jobs/{folder.parent.name}/{folder.name}/motion.npz"
        save(folder/"edit.json", report)
        save(folder/"request.json", dict(name="motion_keyframe", args=args))
        return aligned(data, args.get("characterScale", 1.)), fault(report), report["frames"]
    except ValueError as exc:
        return None, str(exc).splitlines()[0], 0


def _draw(job, args, progress, pool):
    """Compare in request order, even if a later worker finishes first."""
    import motion_keys
    spec = args["versions"]
    loop, count = spec.get("loop", False), int(spec["count"])
    pending = list(range(count))
    made, accepted = {}, {}
    amounts = [1.]*count
    for attempt in range(4):
        progress(f"solving {len(pending)} versions, round {attempt+1}")
        batch = {}
        taken = {length-1 for _, length in accepted.values()}
        for i in pending:
            request, notes = variation(args, i, attempt, amounts[i], taken)
            if loop:
                taken.add(motion_keys.length(request)-1)
            folder = job/f"{i+1:02d}"
            if not attempt:
                folder.mkdir()
            task = folder, request, loop
            batch[i] = (pool.submit(solve, *task) if pool else solve(*task)), notes
        pending = []
        for i, (work, notes) in batch.items():
            if pool:
                from concurrent.futures import wait
                while not wait([work], timeout=1).done:
                    if hasattr(progress, "check_cancel"):
                        progress.check_cancel()
                work = work.result()
            points, reason, frames = work
            failed = bool(reason)
            if points is not None:
                for j, (other, length) in accepted.items():
                    cm = distance(points, other)
                    if not reason and cm < MIN_CM:
                        reason = f"only {cm:.2f} cm from version {j+1}"
                    if not reason and loop and frames == length:
                        reason = f"same period as version {j+1}"
            if reason and attempt < 3:
                pending.append(i)
                if failed:
                    amounts[i] *= .55
                continue
            row = dict(take=i+1, rounds=attempt+1, passed=not reason, changes=notes)
            if reason:
                row["reason"] = reason
            if points is not None:
                row.update(path=f"jobs/{job.name}/{i+1:02d}/motion.npz", frames=frames, seconds=(frames-1)/30)
                if (length := motion_keys.length(args)) and frames > 1:
                    row["tempo"] = (length-1)/(frames-1)
                if not reason:
                    accepted[i] = points, frames
            made[i] = row, points
        if not pending:
            break
    return [made[i] for i in range(count)]


def sheet(job, rows):
    """One column per take, photographed at identical phases, using the reviewer's CPU skin and camera."""
    import cv2
    import numpy as np
    import motion_picture as picture
    from compose import skeleton
    from engine import arrays
    from motion_around import of_request
    from motion_hand_arrival import as_solved
    from plugin import read
    width, height = 224, 280
    phases = (0, .2, .35, .55, .7, .9)
    canvas = np.full((34+len(phases)*(height+3), (width+3)*len(rows)), 36, np.uint8)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    for i, row in enumerate(rows):
        x = i*(width+3)
        label = f"Take {i+1:02d}   "+(f'{row["seconds"]:.2f} s' if row["passed"] else "Check")
        picture.text(canvas, label, (x+9, 5), size=17, back=None, bold=True)
        if "path" not in row:
            continue
        folder = job/f"{i+1:02d}"
        data = arrays(folder/"motion.npz")
        stage = of_request(as_solved(read(folder/"request.json")["args"], read(folder/"edit.json")["keys"]), data, skeleton(77))
        frames = [round((stage.n-1)*p) for p in phases]
        cells = picture.cells_of(stage, ["front"], frames)
        scratch = folder/"preview"
        scratch.mkdir()
        try:
            images = picture.draw(stage, cells, scratch, [width]*len(cells), fast=dict(software=True))
        finally:
            for name in ("picture.npz", "picture.json"):
                (scratch/name).unlink(missing_ok=True)
            scratch.rmdir()
        for j, (p, image) in enumerate(zip(phases, images)):
            y = 34+j*(height+3)+(height-len(image))//2
            picture.text(image, f"{p:.0%}", (8, 6))
            canvas[y:y+len(image), x:x+width] = image
    (job/"sheet.png").write_bytes(cv2.imencode(".png", canvas)[1].tobytes())


def line(row):
    start = f'{row["take"]:02d} '
    if "path" not in row:
        return start+"failed: "+row["reason"]
    changes = [*row["changes"]]
    if "tempo" in row:
        changes.insert(0, f'{row["tempo"]:.2f}x')
    path = row.get("glb", row["path"]).split("/", 2)[-1]
    seam = f', gap {row["gapCm"]:.2f} cm' if "gapCm" in row else ""
    state = " — "+row["reason"] if not row["passed"] else ""
    return start+", ".join([*changes, f'{row["seconds"]:.2f} s', path])+seam+state


def make(job, args, progress):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    import motion_glb
    import motion_hyperlink as link
    import motion_kit
    import motion_take
    from plugin import read
    args = motion_kit.positions(args)
    validate(args)
    spec = args["versions"]
    count = int(spec["count"])
    slots = workers(count)
    pool = ThreadPoolExecutor(slots) if slots > 1 else nullcontext()
    with pool as executor:
        made = _draw(job, args, progress, executor)
    rows = [row for row, _ in made]
    pairs = distances([points for _, points in made])
    clips, told = [], None
    for row in rows:
        if "path" not in row:
            continue
        folder = job/f'{row["take"]:02d}'
        report, request = read(folder/"edit.json"), read(folder/"request.json")["args"]
        if row["passed"] and told is None:
            told = [f'Take {row["take"]}: {text}' for text in report.get("measured", ())[:4]]
        row["files"] = ["request.json", *link.outputs("motion_keyframe", request, report)]
        if spec.get("loop"):
            row["gapCm"] = report["loop"]["after"]["poseGapMetres"]*100*request.get("characterScale", 1.)
        if args.get("glb") or link.viewer():
            path = folder/"motion.npz"
            take = motion_take.load(path, folder=folder, sha256=link.sha256(path), args=request, result=report)
            if spec.get("loop"):
                # A shell released into a bag is not back on the ground when the actor starts again.
                row["resetProps"] = [thing["name"] for thing in take["things"] if not thing["fixed"]
                                     and math.dist(thing["at"][0], thing["at"][-1]) > .001]
            if link.viewer():
                import motion_view
                motion_view.write(folder/"view.json", take)
            if args.get("glb"):
                progress(f'writing GLB {row["take"]}')
                clip = take, f'Take {row["take"]:02d}'
                motion_glb.write(folder/"motion.glb", *clip)
                row["glb"] = row["path"][:-3]+"glb"
                clips.append(clip)
    passed = sum(row["passed"] for row in rows)
    verdict = f"{count} versions, "+("the bodies of all are sound" if passed == count else f"{passed} with a sound body")
    result = dict(count=count, seed=spec.get("seed", 1), passed=passed, takes=rows, distances=pairs, minimumCm=MIN_CM,
                  files=["sheet.png"], sheet=f"jobs/{job.name}/sheet.png")
    if spec.get("loop") and all("frames" in row for row in rows):
        period = math.lcm(*(row["frames"]-1 for row in rows))
        result.update(repeatFrames=period, repeatSeconds=period/30)
        verdict += f". Together again after {period/30:.0f} s" if period <= 3600*30 else ". Never in step"
    if clips:
        result["glb"] = motion_glb.write(job/"motion.glb", *clips[0], clips[1:])
        result["files"].append("motion.glb")
        verdict += ". motion.glb and sheet.png"
    else:
        verdict += ". sheet.png"
    resets = sorted({name for row in rows for name in row.get("resetProps", ())})
    if resets:
        verdict += f". At each repeat {', '.join(resets)} jump{'s' if len(resets) == 1 else ''} back to the start"
    verdict += ". Not checked: whether this is what was asked. Compare the sheet with the request"
    progress("drawing the versions together")
    sheet(job, rows)
    result.update(verdict=verdict+".", versions=[line(row) for row in rows], **({"measured": told} if told else {}))
    return result


def distances(points):
    return [dict(a=i+1, b=j+1, cm=round(distance(a, b), 3))
            for i, a in enumerate(points) if a is not None
            for j, b in enumerate(points) if j > i and b is not None]


def describe(job, args, result, hashes):
    """Reread each master with the same verifier and companion checks as a single keyframe job."""
    import motion_glb
    import motion_hyperlink as link
    from compose import skeleton
    from engine import arrays
    from motion_quality import cycle_evidence
    from plugin import read
    items, checks, masters = [], [], []
    rows, count = result["takes"], args["versions"]["count"]
    if (len(rows) != count or result["count"] != count or sum(row["passed"] for row in rows) != result["passed"]
            or result["versions"] != [line(row) for row in rows]):
        raise ValueError("The versions summary disagrees with its takes.")
    points = [None]*len(rows)
    for i, row in enumerate(rows):
        if row["take"] != i+1 or row["passed"] and "path" not in row:
            raise ValueError("Invalid version number or missing master.")
        if "path" not in row:
            continue
        folder = job/f'{row["take"]:02d}'
        request, report = read(folder/"request.json")["args"], read(folder/"edit.json")
        for pin in (*report["keys"].get("pins", ()), *report["keys"].get("fewerPins", ())):
            if pin["source"] != row["path"]:
                raise ValueError("A pin names a different version.")
            pin["source"] = f"jobs/{job.name}/motion.npz"
        receipt = link.describe(job, "motion_keyframe", request, report, hashes, folder=folder)
        master = next(item for item in receipt["artifacts"] if item["role"] == "master")
        if row["path"] != master["path"] or row["frames"] != master["frames"] or row["passed"] and fault(report):
            raise ValueError("The versions table disagrees with the saved take.")
        data = arrays(folder/"motion.npz")
        points[i] = aligned(data, request.get("characterScale", 1.))
        if args["versions"].get("loop"):
            gap = cycle_evidence(data, skeleton(77), 30, "inPlace")
            if gap != report["loop"]["after"] or row["gapCm"] != gap["poseGapMetres"]*100*request.get("characterScale", 1.):
                raise ValueError("Loop measurements disagree with the saved version.")
        masters.append(master["sha256"])
        items.extend(receipt["artifacts"])
        checks.extend(dict(c, candidate=row["take"]) for c in receipt["checks"] if c["name"] != "artifact_integrity")
    pairs = distances(points)
    if result["distances"] != pairs or any(pair["cm"] < MIN_CM and rows[pair["a"]-1]["passed"]
                                           and rows[pair["b"]-1]["passed"] for pair in pairs):
        raise ValueError("The distances disagree with the delivered versions.")
    if args["versions"].get("loop") and len(masters) == count:
        period = math.lcm(*(row["frames"]-1 for row in rows))
        if (result["repeatFrames"] != period or result["repeatSeconds"] != period/30
                or len({row["frames"] for row in rows if row["passed"]}) != result["passed"]):
            raise ValueError("The repeat period disagrees with the loop lengths.")
    for name in ["sheet.png", *(["motion.glb"] if result.get("glb") else [])]:
        path = f"jobs/{job.name}/{name}"
        kind, role = link.kind(name, args)
        if name == "motion.glb":
            doc, _ = motion_glb.read((job/name).read_bytes())
            if [clip.get("sourceSha256") for clip in doc["extras"]["clips"]] != masters:
                raise ValueError("The combined GLB does not match its masters.")
        items.append(dict(path=path, type=kind, role=role, **link.fingerprint(job, path)))
    checks.append(dict(name="versions", status="passed" if result["passed"] == result["count"] else "inconclusive",
                       reason=result["verdict"]))
    checks.append(dict(name="artifact_integrity", status="passed"))
    return dict(schema=link.SCHEMA, profile="motion", operation="motion_keyframe", sources=list(hashes), sourceHashes=hashes,
                artifacts=items, checks=checks, seams=[], versions=args["versions"])

