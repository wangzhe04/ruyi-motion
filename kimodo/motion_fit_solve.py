"""Take a performance to another kit: move it, give it the time it needs, solve, repair and publish it. Only workers load this."""
import copy
import json
import time

import numpy as np

import motion_fit
import motion_keys
import motion_kit
import motion_rules
import motion_throw
from motion_fit import LIMBS
from motion_fit_repair import TASTES, TRIES, Look, Request, one_per_hand, pain, regrip, repair, scenes

# ---------------------------------------------------------------- timing

def retimed(request, old, new):
    """Give an interval more or fewer frames where the way of the body, a hand or a foot in it changed by more than a tenth."""
    poses, frames = request["poses"], [pose["frame"] for pose in request["poses"]]
    if "base" in request or len(poses) < 2:
        return request, {}
    ratio = []
    for a, b in zip(frames, frames[1:]):
        one, two = (_way(look, a, b) for look in (old, new))
        r = two/one if one > .08 else 1.
        ratio.append(1. if abs(r-1.) < .10 else float(np.clip(r**.75, .85, 1.35)))
    # Neighbours share a change of pace, or one step would hurry beside a slow one.
    ratio = np.convolve(np.pad(ratio, 1, mode="edge"), [.25, .5, .25], mode="valid")
    if abs(ratio-1.).max() < .04:
        return request, {}
    at, places = float(frames[0]), {frames[0]: frames[0]}
    for a, b, r in zip(frames, frames[1:], ratio):
        at += (b-a)*r
        places[b] = max(places[a]+min(b-a, 2), round(at))
    order = np.array(sorted(places)), np.array([places[f] for f in sorted(places)])

    def new_frame(f):
        return int(round(float(np.interp(f, *order)))) if f <= order[0][-1] else int(f+order[1][-1]-order[0][-1])

    return remap(request, places, new_frame)


def remap(request, places, new_frame):
    """Move poses, handoffs, contacts and checks together, or keep the original timing."""
    frames = [pose["frame"] for pose in request["poses"]]

    def windows(rows, contacts=False):
        # A handoff is one boundary. An isolated release still includes its last held sample.
        starts = {(row["joint"] if contacts else None, row["startFrame"]): new_frame(row["startFrame"]) for row in rows}
        ends = {}
        for row in rows:
            joint, end = row["joint"] if contacts else None, row["endFrame"]
            row["startFrame"] = starts[joint, row["startFrame"]]
            row["endFrame"] = ends[end] = starts.get((joint, end), new_frame(end-1)+1)
            if row["endFrame"] < row["startFrame"]+2:
                return None
        return ends

    result = copy.deepcopy(request)
    for pose in result["poses"]:
        pose["frame"] = places[pose["frame"]]
    length = new_frame(request.get("frames", frames[-1]+1)-1)+1
    if length > motion_keys.MAX_FRAMES:
        return request, {}
    if "frames" in result:
        result["frames"] = length
    if windows(result.get("contacts", ()), contacts=True) is None:
        return request, {}
    for row in result.get("ballistic", ()):
        row["startFrame"], row["endFrame"] = new_frame(row["startFrame"]), new_frame(row["endFrame"])
        if row["endFrame"] < row["startFrame"]+2:
            return request, {}
    for thing in result.get("objects", ()):
        last = -1
        for row in thing.get("keys", ()):
            row["frame"] = new_frame(row["frame"])
            if row["frame"] <= last:
                return request, {}
            last = row["frame"]
        for row in (thing.get("drive") or {}).get("strokes", ()):
            row["startFrame"] = new_frame(row["startFrame"])
            if "endFrame" in row:
                row["endFrame"] = new_frame(row["endFrame"])
            if row.get("endFrame", length-1) < row["startFrame"]+2:
                return request, {}
        ends = windows(thing.get("held", ()))
        if ends is None:
            return request, {}
        for hold in thing.get("held", ()):
            if "palmPose" in hold:
                pose = hold["palmPose"]
                pose["readyFrame"] = new_frame(pose["readyFrame"])
                for key in pose["heading"]:
                    key["frame"] = new_frame(key["frame"])
        for row in thing.get("flights", ()):
            # It flies from the frame on in which the hand lets go, up to the one in which it is caught or lands.
            row["startFrame"] = ends.get(row["startFrame"], new_frame(row["startFrame"]))
            if "endFrame" in row:
                row["endFrame"] = new_frame(row["endFrame"])
    if motion_rules.rule() >= 20 and not _checks(result, request, new_frame, length):
        return request, {}
    try:
        motion_throw.validate(result, length)
        if motion_keys._palm_pose(result):
            import motion_palm_pose
            # A collapsed heading interval or too little approach time keeps the old timing.
            motion_palm_pose.validate(motion_kit.expand(result), length)
        if motion_rules.rule() >= 20 and motion_keys._grip_offsets(result):
            # The fixed approach and release ramps must still fit between neighbouring locks.
            import motion_grasp_offset
            motion_grasp_offset.validate(motion_kit.expand(result))
    except ValueError:
        return request, {}
    return result, dict(before=request.get("frames", frames[-1]+1), after=length)


def _checks(result, request, new_frame, length):
    """Keep isolated last samples and shared handoff boundaries, including checks that last one frame."""
    samples = {}
    ends = {}
    for source, moved in zip(request.get("contacts", ()), result.get("contacts", ())):
        ends["joint", source["joint"], source["endFrame"]] = moved["endFrame"]
    for source, moved in zip(request.get("objects", ()), result.get("objects", ())):
        for first, second in zip(source.get("held", ()), moved.get("held", ())):
            ends["object", source["name"], first["endFrame"]] = second["endFrame"]
            ends["joint", first["joint"], first["endFrame"]] = second["endFrame"]

    def sample(f):
        at = new_frame(f)
        return 0 <= at < length and samples.setdefault(at, f) == f

    task = result.get("taskChecks", {})
    for field in ("places", "facing"):
        for row in task.get(field, ()):
            if not sample(row["frame"]):
                return False
            row["frame"] = new_frame(row["frame"])
    for field in ("surfaceChecks", "holds", "touches", "supports", "steps", "bodyTouches", "passages", "seats", "relative"):
        rows = result.get(field, ()) if field == "surfaceChecks" else task.get(field, ())
        def subject(row):
            if field == "passages":
                return tuple(sorted(row["jambs"]))
            if field == "relative":
                return row.get("joint"), row.get("object"), row["space"], row["direction"]
            return (row["joint"], row["part"]) if field == "bodyTouches" else row.get("object", row.get("part", row.get("solid")))
        starts = {(subject(row), row["startFrame"]) for row in rows}
        for row in rows:
            a, b = row["startFrame"], row["endFrame"]
            if not sample(a) or not sample(b-1):
                return False
            stop = new_frame(b) if (subject(row), b) in starts else new_frame(b-1)+1
            joint = row["joint"] if field == "bodyTouches" else row.get("part", row.get("joint"))
            stop = ends.get(("object", row.get("object"), b), ends.get(("joint", joint, b), stop))
            if b == a+1:
                stop = new_frame(a)+1
            if not new_frame(b-1) < stop <= length:
                return False
            row["startFrame"], row["endFrame"] = new_frame(a), stop
    return True


def _way(look, a, b):
    joints = [look.names.index(name) for name in ("Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot")]
    return float(np.linalg.norm(np.diff(look.xyz[a:b+1][:, joints], axis=0), axis=2).sum(axis=0).max())


# ---------------------------------------------------------------- one take

LIFTS = 4                                      # rounds to lift hands out of what they sink into, after the others


def whole(request):
    """A pose that leaves its body to the engine has it written out for the old kit. The body then goes along with every other place."""
    if not any("way" in pose for pose in request["poses"]):
        return request
    import motion_ways
    _, rows = motion_keys.chosen(motion_kit.expand(request))
    request = motion_ways.applied(request, [dict(row, write=row["wrote"]) for row in rows or () if "wrote" in row])
    return dict(request, poses=[{key: value for key, value in pose.items() if key != "way"} for pose in request["poses"]])


class Fitted:
    """The best version of the performance for one kit."""

    def __init__(self, request, spec, own, options, progress):
        request = whole(request)
        source = (request.get("kits") or [own])[0]
        self.spec, self.progress, self.notes = motion_fit.settled(spec, source), progress, {}
        self.rounds, self.scores, self.tries = options.get("rounds", motion_fit.ROUNDS), [], 0
        self.request, self.retiming = self.carried(request, own, options)
        self.draft = bool(options.get("draft"))
        if not self.draft:
            self.repair()

    def carried(self, request, own, options):
        """The performance with every place on the new kit, and in the time that it needs there."""
        target = motion_fit.canonical(self.spec)
        source = (request.get("kits") or [own])[0]
        request = motion_fit.homeward(request, source)
        # The first kit is the one that changes. Others, like a second chair, keep their places beside it.
        old_kits = [motion_fit.canonical(source), *(request.get("kits") or [own])[1:]]
        first = dict(request, kits=old_kits)
        old = motion_kit.Scene(first)
        numbers, named = motion_fit.numbered(first, old)
        fresh = dict(request, kits=[{**target, **({"name": old_kits[0]["name"]} if "name" in old_kits[0] else {})}, *old_kits[1:]])
        new = motion_kit.Scene(fresh)
        words = {}
        fresh = motion_fit.without_missing(motion_fit.reachable(copy.deepcopy(fresh), new), new, words)
        self.notes.update(words)
        follow, _ = motion_fit.numbered(fresh, new)
        self.progress("moving the performance")
        before = motion_kit.expand(numbers)
        after = motion_kit.expand(follow)
        frames = motion_keys.length(before)
        moved = motion_fit.carry(follow, named, old, new, before, after, frames, request.get("groundMetres", 0.))
        if not options.get("retime", True):
            return Request(moved), {}
        self.progress("giving it the time that it needs")
        now, told = retimed(moved, *(Look(plain, measured=False) for plain in (before, motion_kit.expand(moved))))
        return Request(now), told

    def look(self, request):
        return Look(motion_kit.expand(request.args))

    def repair(self):
        """Everything at once. If only hands are left over, once more in two steps: first the body gets everywhere, then the hands are lifted out that are a
        little too deep. Who bends down to a handle has the hand in the door for a moment, and all at once that change counts as none for the better."""
        first, settled = self.look(self.request), []
        self.scores.append(round(first.score, 2))
        self.best, kept = self.better(first, copy.deepcopy(self.request), self.rounds, Look.strict, [], self.scores)
        left = [*(row["part"] for row in self.best.overlaps), *(row["limb"] for row in self.best.misses)]
        if left and self.rounds and all(part.endswith("hand") for part in left):
            look, other = self.better(first.patient(), copy.deepcopy(self.request), self.rounds, Look.patient, settled, [])
            look, other = self.better(look.strict(), other, LIFTS, Look.strict, settled, [])
            if look.score < self.best.score-.05:
                self.best, kept = look, other
                self.scores.append(round(look.score, 2))
        left = [*(row["part"] for row in self.best.overlaps), *(row["limb"] for row in self.best.misses)]
        if left and self.rounds and all(part.endswith(("hand", "arm")) for part in left):
            self.best, kept = self.regripped(self.best, kept)
        self.request = kept

    def regripped(self, best, kept):
        """The last thing in the way is the hand or the arm of somebody who holds something. Every moment tries another elbow and a place beside, all moments
        at once, and keeps what helps it most. Each try is one more solve, so this comes last and only for arms."""
        moments = [(found, found[0]["frame"]-14, found[-1]["frame"]+14) for found in scenes(best)]
        chosen, known = [(pain(best, a, b), None) for _, a, b in moments], (None, None)
        for wish in TRIES:
            trial = copy.deepcopy(kept)
            tried = [least > 0. and any([regrip(best, trial, row, *wish) for row in one_per_hand(found, best.plain)]) for (found, _, _), (least, _) in zip(moments, chosen)]
            if not any(tried):
                continue
            self.progress(f"another grip for {sum(tried)} moments")
            now = self.solved(trial)
            if now is None:
                continue
            self.tries, known = self.tries+1, (trial.args, now)
            chosen = [(hurt, wish) if there and (hurt := pain(now, a, b)) < least-.05 else (least, old) for there, (_, a, b), (least, old) in zip(tried, moments, chosen)]
            if not any(least for least, _ in chosen):
                break
        trial = copy.deepcopy(kept)
        for (found, _, _), (_, wish) in zip(moments, chosen):
            for row in one_per_hand(found, best.plain) if wish else ():
                regrip(best, trial, row, *wish)
        now = None if not any(wish for _, wish in chosen) else known[1] if trial.args == known[0] else self.solved(trial)
        # An elbow that goes into the ribs for it fails the take all the same, and nobody would try another variant any more.
        if now is None or now.score >= best.score-.05 or len(now.grave()) > len(best.grave()):
            return best, kept
        self.scores.append(round(now.score, 2))
        return now, trial

    def solved(self, request):
        try:
            return self.look(request)
        except ValueError:
            return None

    def better(self, best, kept, rounds, view, settled, scores):
        """Rounds of repair. Every moment of the take keeps its change only if it got better there, and tries another mix if not. view says what
        of a solved take counts, settled is what earlier rounds have put right."""
        memory, idle = {}, 0
        for k in range(rounds):
            groups = [(found, *memory.get(self.moment(found), (1., 0))) for found in scenes(best)]
            groups = [row for row in groups if row[1] > .2]
            if best.fine or not groups or idle >= len(TASTES):
                break
            self.progress(f"round {k+1}: {len(best.overlaps)} overlaps, {len(best.misses)} places out of reach")
            now, trial = self.tried(best, kept, groups, settled, view)
            if now is None:
                break
            good = []
            for found, gain, taste in groups:
                a, b = found[0]["frame"]-14, found[-1]["frame"]+14
                better = pain(now, a, b) < pain(best, a, b)-.05
                good += [(found, gain, taste)]*better
                memory[self.moment(found)] = (min(1.2, gain*1.1), taste) if better else (gain*.8, taste+1)
            if good and len(good) < len(groups):
                now, trial = self.tried(best, kept, good, settled, view)
            if now is not None and now.score < best.score-.05:
                settled[:] = [*settled, *(row for found, _, _ in good for row in found)][-24:]
                best, kept, idle = now, trial, 0
            else:
                idle += 1
            scores.append(round(best.score, 2))
            self.tries += 1
        return best, kept

    @staticmethod
    def moment(found):
        return round(sum(row["frame"] for row in found)/len(found)/25)

    def tried(self, look, request, groups, settled, view):
        trial = copy.deepcopy(request)
        if not repair(look, trial, groups, settled):
            return None, None
        now = self.solved(trial)
        return (None, None) if now is None else (view(now), trial)

    def finished(self):
        """The plain request of this take where the kit really stands, ready for motion_keyframe."""
        args = self.request.args
        if self.spec.get("side", "left") == "right":
            args = motion_fit.mirror(args)
        place, yaw = self.spec.get("position", (0., 0., 0.)), self.spec.get("yawDegrees", 0.)
        if any(place) or yaw:
            args = motion_fit.moved(args, place, yaw)
        kits = [{**self.spec, **({"name": args["kits"][0]["name"]} if "name" in args["kits"][0] else {})}, *args["kits"][1:]]
        # Files for one engine are asked for with the take that is chosen, not with every car.
        return {k: v for k, v in dict(args, kits=kits).items() if k not in ("unreal", "blender", "glb", "rootMotion")}

    # ---- what to say about it

    def changes(self):
        """What was changed beyond moving with the kit, in words, the largest first."""
        texts = {"low": ("lowers the pelvis", "raises the pelvis"), "lean": ("leans forward", "leans less forward"), "side": ("leans to the left", "leans to the right"),
                 "tilt": ("leans back less", "leans back more"), "nod": ("bows the head", "raises the head"), "elbow": ("turns the {} elbow out", "turns the {} elbow in"), "knee": ("turns the {} knee out", "turns the {} knee in")}
        rows = []
        right = self.spec.get("side", "left") == "right"
        for (channel, _), (frame, size) in request_items(self.request):
            kind, limb = channel[0], channel[1] if len(channel) > 1 and isinstance(channel[1], str) else ""
            name = {"pelvis": "low" if channel[-1] == 1 else "", "spine": "lean" if channel[-1] == "leanDegrees" else "side", "head": "nod"}.get(kind, kind)
            who = LIMBS[limb].split("-") if limb in LIMBS else ["", ""]
            who = [motion_fit.SWAP.get(who[0], "") if right and who[0] else who[0], who[1]]
            if kind in ("limb", "stance", "hold") or kind == "pelvis" and channel[-1] != 1:
                axis = channel[-1]
                way = "farther along it" if axis == "along" else (("away from the kit", "towards the kit"), ("higher", "lower"), ("to the front", "to the back"))[axis][size < 0]
                what = "moves the pelvis" if kind == "pelvis" else f"puts the {who[0]} foot" if kind == "stance" else f"takes hold with the {who[0]} hand" if kind == "hold" else f"takes the {who[0]} {who[1]}"
                rows.append((abs(size)/.03, f"{what} {abs(size):.2f} m {way} at frame {frame}"))
            else:
                if name == "side" and right:
                    size = -size
                small, unit = (f"{abs(size):.2f}", " m") if name == "low" else (f"{abs(size):.0f}", " degrees")
                text = texts[name][(size > 0) if name == "low" else (size < 0)].format(who[0])
                rows.append((abs(size)/(.03 if name == "low" else 6.), f"{text} by {small}{unit} at frame {frame}"))
        return [text for size, text in sorted(rows, reverse=True) if size > .35][:8]

    def reason(self):
        """Why it does not work, from what is left after the last round."""
        look, m = self.best, motion_kit.Kit(motion_fit.canonical(self.spec)).measures
        rows = []
        for row in look.overlaps[:3]:
            if row["part"] == "head" and row["obstacle"].endswith(("roof-edge", "roof", "a-post")) and "roofEdgeHeight" in m:
                rows.append(f"the head still goes {row['depthMetres']:.2f} m into {row['obstacle']!r} at frame {row['peakFrame']}: a roof edge at {m['roofEdgeHeight']:.2f} m, "
                            f"{m['roofEdgeHeight']-m['seatHeight']:.2f} above the seat, is too low for this performance")
            else:
                rows.append(f"the {row['part'].replace('-', ' ')} still goes {row['depthMetres']:.2f} m into {row['obstacle']!r} at frame {row['peakFrame']}")
        for row in look.misses[:2]:
            rows.append(f"the {row['limb'].replace('-', ' ')} stays {row['miss']:.2f} m short of its place at frame {row['frame']}")
        return "; ".join(rows)


def request_items(request):
    return [(place, request.at[place]) for place in request.total if place in request.at and abs(request.total[place]) > 1e-3]


# ---------------------------------------------------------------- the job

def fit(job, args, progress):
    """Fit, repair and publish one take per kit, each with the request that makes it again."""
    from plugin import HOME, read, save
    choices, rows, without = motion_fit.told(args, read, HOME), [], []
    motion_fit._require("kits" in choices[0][1] or "from" in args, "The source has raw numbers and no kits. Say with from which kit they were written for.")
    motion_fit._require("base" not in choices[0][1], "A performance on top of a base clip is not fitted yet. Fit the job without a base, and compose afterwards.")
    begun, count = time.monotonic(), len(args["kits"])
    for k, spec in enumerate(args["kits"], 1):
        # One kit takes about as long as another.
        left = f" About {max(1, round((time.monotonic()-begun)/(k-1)*(count-k+1)/60))} min to go." if k > 1 else ""
        say = lambda text, k=k, spec=spec, left=left: progress(f"kit {k} of {count}, {spec['preset']}: {text}.{left}")  # noqa: E731
        try:
            fitted, used, tried = best(spec, choices, args, say)
        except ValueError as error:
            # A place that this kit does not have at all. The other kits still get their takes.
            without.append(dict(kit=_called(spec), reason=str(error)))
            continue
        rows.append(take(job, len(rows)+1, spec, fitted, used, tried, say, save))
        if hasattr(progress, "ready"):
            # It can be looked at now, whatever becomes of the others.
            progress.ready.append({key: rows[-1][key] for key in ("take", "kit", "passed", "verdict", "path")})
    motion_fit._require(rows, "; ".join(f"{row['kit']}: {row['reason']}" for row in without[:3]))
    done = [row for row in rows if row["passed"]]
    return dict(schema=motion_fit.SCHEMA_ID, takes=rows, passed=len(done), count=len(args["kits"]), fps=30, read=motion_fit.READ, **({"notMade": without} if without else {}),
                **({"source": args.get("source") or args.get("example")} if "request" not in args else {}))


def best(spec, choices, args, say):
    """One kit: the performance itself, or the variant that its example names for such a kit."""
    fitted, used, tried, refused = None, None, [], None
    for name, request, _ in motion_fit.by_size(choices, spec):
        say("moving the performance" if fitted is None else f"something stays in the way, trying {name}")
        try:
            other = Fitted(copy.deepcopy(request), spec, args.get("from"), args, say)
        except ValueError as error:
            # A variant may need something that this kit has not, a running board for example.
            refused = refused or error
            continue
        tried.append(name)
        if other.draft:
            # Nothing is measured, so the one that suits this kit by its sizes is as good as it gets.
            fitted, used = other, name
            break
        if fitted is None or other.best.score < fitted.best.score:
            fitted, used = other, name
        if fitted.best.fine:
            break
    if fitted is None:
        raise refused
    return fitted, None if used == choices[0][0] else used, tried


def take(job, k, spec, fitted, used, tried, say, save):
    """Solve, measure and write one take with the request that makes it again."""
    say("solving the take")
    folder = job/f"{k:02d}"
    folder.mkdir()
    authored = fitted.finished()
    plain = motion_keys.prepared(dict(authored, draft=True) if fitted.draft else authored)
    result = motion_keys.keyframe(folder, plain, lambda stage: None)
    keys = result["keys"]
    for row in (*keys.get("pins", ()), *keys.get("fewerPins", ())):
        row["source"] = f"jobs/{job.name}/{k:02d}/motion.npz"
    save(folder/"request.json", dict(name="motion_keyframe", args=plain, authored=authored))
    save(folder/"keys.json", dict(keys=keys))
    changes = fitted.changes()
    verdict = "draft" if fitted.draft else "passed" if keys["passed"] and not changes else "adjusted" if keys["passed"] else "not possible"
    row = dict(take=k, kit=_called(spec), passed=bool(keys["passed"]), verdict=verdict, path=f"jobs/{job.name}/{k:02d}/motion.npz", frames=result["frames"], rounds=fitted.tries)
    row.update(dict(score=None) if fitted.draft else judged(keys))
    if used:
        row["variant"] = used
    if fitted.retiming and fitted.retiming["before"] != fitted.retiming["after"]:
        row["retimed"] = fitted.retiming
    if changes:
        row["changes"] = changes
    if fitted.notes:
        row["instead"] = [f"{a}: {b}" for a, b in fitted.notes.items()]
    if fitted.draft:
        row["reason"] = motion_keys.DRAFT
    elif not keys["passed"]:
        row["reason"] = fitted.reason() or "; ".join(keys["warnings"][:2])
        if len(tried) > 1:
            row["reason"] += f". Tried {', '.join(tried)}."
    row.update({part: result[part] for part in ("chains", "face") if part in result})
    if plain.get("objects"):
        row["objects"] = [thing["name"] for thing in plain["objects"]]
    if keys.get("parts"):
        row["parts"] = [{k: v for k, v in part.items() if k in ("name", "peakSpeed", "unit", "handMetresPerSecond", "forceNewtons", "shutFrames", "flags")} for part in keys["parts"]]
    row["warnings"] = keys["warnings"][:3]
    return row


def judged(keys):
    """How a take reads to an animator, which `passed` does not say: the score, how many findings of each weight, and the worst three with what to write."""
    told = keys.get("interaction") or {}
    return dict(score=told.get("score"), **({"scoreV2": told["scoreV2"]} if "scoreV2" in told else {}), counts=told.get("counts", {}), worst=[{k: row[k] for k in ("kind", "severity", "frame", "text", "fix", "tried") if k in row} for row in told.get("worst", ())[:3]])


def _called(spec):
    more = [spec[k] for k in ("row",) if k in spec]+([spec["side"]+" side"] if "side" in spec else [])
    sizes = [f"{k} {v:g}" for k, v in list(spec.get("measures", {}).items())[:3]]
    return " ".join([spec.get("name") or spec["preset"], *more])+(f" ({', '.join(sizes)})" if sizes else "")


def verify(folder, stated, *, new=False):
    """Measure a take again from its files, as every key-pose job is."""
    from engine import arrays
    from plugin import read
    request, result = read(folder/"request.json"), read(folder/"keys.json")
    result = json.loads(json.dumps(result))
    for row in (*result["keys"].get("pins", ()), *result["keys"].get("fewerPins", ())):
        row["source"] = f"jobs/{folder.parent.name}/motion.npz"
    outcome = motion_keys.verify(arrays(folder/"motion.npz"), request["args"], result, new=new)
    told = result["keys"].get("interaction") or {}
    _same = outcome["passed"] == stated["passed"] and stated.get("score", outcome.get("score")) == outcome.get("score") and all(
        stated[key] == told.get(key) for key in ("scoreV2", "counts") if key in stated)
    motion_fit._require(_same, "The table of the fit disagrees with its takes")
    return outcome
