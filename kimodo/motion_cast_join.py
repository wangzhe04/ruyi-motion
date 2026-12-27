"""Join, retime and loop whole scenes. Everybody goes through the same cut, the same fade and the same move, so partners stay together."""
import math

import numpy as np

from compose import FPS, MAX_FRAMES, closure, cycles, mix, resample, rotation_delta, skeleton
from motion_edit import close_cycle as close
import motion_cast as cast
import motion_cast_solve as solve
from motion_keys_solve import apply, inv, matrix

SAME = .02, 1.                                 # metres and degrees up to which the next scene already stands where the last one ended
APART, SLID = .12, .05                         # metres that a performer or a standing foot may be moved by a join before it is told
MOMENTS = "errorFrame", "arrivesFrame", "changesHandsFrame"
WHOLE = dict(strike=("startFrame",), take=("changesHandsFrame",))


class Part:
    """One scene as a clip: motions, things and touches, cut and retimed. Metres of the scene."""

    def __init__(self, spec, number):
        from engine import arrays
        from motion_cast_files import opened
        from scipy.spatial.transform import Rotation
        import json
        folder, self.scene = opened(spec["source"])
        self.number, self.name, count = number, spec["source"], self.scene["frames"]
        self.first, last = spec.get("startFrame", 0), spec.get("endFrame", count)
        if not 0 <= self.first < last <= count or last-self.first < 3:
            raise ValueError(f"{self.name} has {count} frames. startFrame {self.first} and endFrame {last} do not choose 3 or more of them.")
        self.last, self.speed, self.repeat = last, spec.get("speed", 1), spec.get("repeat", 1)
        self.people = {row["name"]: row for row in self.scene["performers"]}
        saved = json.loads((folder/"objects.json").read_text("utf8"))
        clips, travel = {}, []
        for name, row in self.people.items():
            data = arrays(folder/f"{row['number']:02d}"/"motion.npz")
            clips[name] = data["local_rot_mats"].astype(float)[self.first:last], data["root_positions"].astype(float)[self.first:last]*row["characterScale"]
            travel.append(clips[name][1][-1]-clips[name][1][0])
        things = {row["name"]: (Rotation.from_quat(row["quaternions"]).as_matrix()[self.first:last], np.array(row["positions"], float)[self.first:last]) for row in saved["objects"]}
        self.rows = {row["name"]: row for row in self.scene["objects"]}
        if self.repeat != 1:
            clips = {name: self.lapped(clip, np.mean(travel, axis=0)) for name, clip in clips.items()}
            things = {name: self.lapped((r[:, None], p), np.mean(travel, axis=0), name) for name, (r, p) in things.items()}
            things = {name: (r[:, 0], p) for name, (r, p) in things.items()}
        if self.speed != 1:
            clips = {name: resample(*clip, FPS, self.speed) for name, clip in clips.items()}
            things = {name: (lambda r, p: (r[:, 0], p))(*resample(r[:, None], p, FPS, self.speed)) for name, (r, p) in things.items()}
        self.clips, self.things = clips, things
        self.n, self.lap = len(next(iter(clips.values()))[1]), last-self.first-1
        self.step = self.lap*self.repeat/(self.n-1)

    def lapped(self, clip, travel, thing=None):
        """A closed scene again and again. All performers travel the same way, or they would drift apart."""
        r, p = clip
        if thing is not None:
            # A thing that ends where it began goes round with them.
            gone = p[-1]-p[0]
            if np.linalg.norm(gone-travel*[1., 0., 1.]) > .03:
                raise ValueError(f"{thing!r} does not end where it began in {self.name}, so this scene cannot be repeated.")
            if closure(r, p)[0] > SAME[1]:
                # Keep saved repeats playable. Fade only the residual turn over at most twelve intervals.
                t = np.linspace(0., 1., min(len(r), 13))[:, None, None]
                r = r.copy()
                r[-len(t):] = r[-len(t):] @ matrix(t*t*(3.-2.*t)*rotation_delta(r[-1:], r[:1]))
        ramp = np.linspace(0., 1., len(p))[:, None]*((travel-(p[-1]-p[0]))*[1., 0., 1.])
        if np.linalg.norm(ramp[-1]) > .1:
            raise ValueError(f"The performers of {self.name} do not travel together, so it cannot be repeated. Make a loop of it with motion_loop first.")
        return cycles(r, p+ramp, self.repeat, self.name) if thing is None else (
            np.concatenate([r[:-1]]*self.repeat+[r[:1]]), np.concatenate([p[:-1]+k*travel*[1., 0., 1.] for k in range(self.repeat)]+[p[:1]+self.repeat*travel*[1., 0., 1.]]))

    def moved(self, turn, shift):
        """The whole scene turned about the vertical and put down somewhere else."""
        for name, (r, p) in self.clips.items():
            r = r.copy()
            r[:, 0] = turn @ r[:, 0]
            self.clips[name] = r, p @ turn.T+shift
        self.things = {name: (turn @ r, p @ turn.T+shift) for name, (r, p) in self.things.items()}

    def now(self, frame, near):
        """The frame of this clip that shows a source frame, in the round closest to a frame of this clip."""
        return min((round((frame-self.first+lap*self.lap)/self.step) for lap in range(self.repeat)), key=lambda x: abs(x-near))

    def frames(self, a, b):
        """Where the source frames [a, b) are in this clip, once for every round."""
        found = []
        for lap in range(self.repeat):
            low, high = ((x-self.first+lap*self.lap)/self.step for x in (a, b-1))
            low, high = max(0, math.ceil(low-1e-6)), min(self.n-1, math.floor(high+1e-6))
            if a < self.last and b > self.first and high >= low:
                found.append((low, high+1))
        return found

    def holds(self, rows):
        """A handoff owns every sample up to the next hand. Each lap starts with the first pose again."""
        times = np.round(np.arange(self.n)*self.step, 9)
        times = self.first+(times % self.lap if self.repeat > 1 else times)
        starts = {h["startFrame"] for h in rows}
        spans = []
        for hold in rows:
            a, b = hold["startFrame"], hold["endFrame"]
            mask = (times >= a) & ((times < b) if b in starts else (times <= b-1))
            edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
            spans.extend((int(x), int(y), hold) for x, y in edges.reshape(-1, 2))
        return sorted(spans, key=lambda span: span[0])


def fit(before, part, overlap, turn_too):
    """The one move that puts everybody of the next scene closest to where the last one left them, and what remains for each."""
    mid = overlap//2
    here, there = [], []
    for name, (r, p) in before.items():
        v, q = part.clips[name]
        for (turned, at), rows in (((r[mid-overlap, 0], p[mid-overlap]), here), ((v[mid, 0], q[mid]), there)):
            ahead = turned[:, 2]*[1., 0., 1.]
            rows += [at*[1., 0., 1.], at*[1., 0., 1.]+.4*ahead/max(np.linalg.norm(ahead), 1e-6)]
    here, there = np.array(here), np.array(there)
    a, b = here-here.mean(axis=0), there-there.mean(axis=0)
    yaw = math.atan2(float((a[:, 0]*b[:, 2]-a[:, 2]*b[:, 0]).sum()), float((a[:, 0]*b[:, 0]+a[:, 2]*b[:, 2]).sum())) if turn_too else 0.
    turn = matrix(np.array([0., yaw, 0.]))
    shift = here.mean(axis=0)-turn @ there.mean(axis=0)
    if np.linalg.norm(there @ turn.T+shift-there, axis=1).max() < SAME[0] and abs(math.degrees(yaw)) < SAME[1]:
        turn, shift, yaw = np.eye(3), np.zeros(3), 0.
    left = {name: float(np.linalg.norm((there[2*k] @ turn.T+shift-here[2*k]))) for k, name in enumerate(before)}
    return turn, shift, math.degrees(yaw), left


def slides(one, other, size):
    """How far a foot that stands in both clips is dragged over the floor by the fade between them."""
    import motion_keys_solve as solver
    worst = {}
    tracks = [dict(zip(("global_rot_mats", "posed_joints"), solver.forward(r, p/size, skeleton(77), solve.offsets()))) for r, p in (one, other)]
    for side in ("left", "right"):
        a, b = (solver.points(t, None, side+"-foot")*size for t in tracks)
        still = np.all([np.linalg.norm(np.gradient(x, axis=0), axis=1)*FPS < .12 for x in (a, b)], axis=0) if len(a) > 2 else np.zeros(len(a), bool)
        far = np.linalg.norm((a-b)[:, [0, 2]], axis=1)
        if still.mean() > .5:
            worst[side] = float(far[still].max())
    return worst


def run(job, operation, args, progress):
    """motion_compose and motion_loop on scene.json files."""
    from motion_cast_files import deliver
    specs = args["clips"] if operation == "motion_compose" else [{k: args[k] for k in ("source", "startFrame", "endFrame") if k in args}]
    parts, warnings, seams = [], [], []
    for i, spec in enumerate(specs):
        progress(f"reading scene {i+1}")
        parts.append(Part(spec, i))
        same = {name: row["characterScale"] for name, row in parts[0].people.items()}
        if {name: row["characterScale"] for name, row in parts[i].people.items()} != same:
            raise ValueError(f"Scene {i+1} has the performers {', '.join(parts[i].people)}, the first one {', '.join(same)}. Joined scenes need the same names and sizes.")
    clips, sizes, starts = dict(parts[0].clips), same, [0]
    fades = []
    for i, part in enumerate(parts[1:], 1):
        n = len(next(iter(clips.values()))[1])
        overlap = specs[i].get("blendFrames", args.get("blendFrames", max(3, min(12, part.n//2, parts[i-1].n//2))))
        if not 3 <= overlap < min(parts[i-1].n, part.n) or fades and overlap+fades[-1][1] > parts[i-1].n:
            raise ValueError(f"blendFrames {overlap} into scene {i+1} is too long for scenes of {parts[i-1].n} and {part.n} frames.")
        turn, shift, yaw, left = fit(clips, part, overlap, args.get("alignHeading", True))
        part.moved(turn, shift)
        part.rigid = turn, shift
        if yaw or np.linalg.norm(shift) > 1e-9:
            warnings.append(f"Scene {i+1} was moved by {np.linalg.norm(shift):.2f} m and turned by {yaw:.0f} degrees, everybody alike, to go on where scene {i} ended.")
        warnings += [f"{name} is {far:.2f} m away from where scene {i} left {name}, and glides there within {overlap} frames. End one scene and begin the next with the same distance "
                     "between the performers." for name, far in left.items() if far > APART]
        t = np.linspace(0., 1., overlap)
        w = (t*t*(3.-2.*t))[:, None]
        for name, (r, p) in clips.items():
            v, q = part.clips[name]
            for side, far in slides((r[-overlap:], p[-overlap:]), (v[:overlap], q[:overlap]), sizes[name]).items():
                if far > SLID:
                    warnings.append(f"{name}'s {side} foot slides {far:.2f} m while it is down at the join at frame {n-overlap}. Let it stand in the same place at the end of one scene and the start of "
                                    "the next, or step there.")
            clips[name] = (np.concatenate((r[:-overlap], mix(r[-overlap:], v[:overlap], w[:, None], continuous=True), v[overlap:])),
                           np.concatenate((p[:-overlap], p[-overlap:]*(1.-w)+q[:overlap]*w, q[overlap:])))
        starts.append(n-overlap)
        fades.append((n-overlap, overlap))
        seams.append(dict(startFrame=n-overlap, frames=overlap, headingDeltaDegrees=round(yaw, 3), restMetres={name: round(far, 3) for name, far in left.items()}))
    n = len(next(iter(clips.values()))[1])
    if n > MAX_FRAMES:
        raise ValueError(f"The joined scenes have {n} frames, at most {MAX_FRAMES} are possible.")
    loop, edges = None, list(fades)
    if args.get("loopMode"):
        progress("closing the loop for everybody")
        blend = args.get("loopBlendFrames", args.get("blendFrames", min(12, n//2)) if operation == "motion_loop" else min(12, n//2))
        ways = {name: (p[-1]-p[0])*[1., 0., 1.]/sizes[name] for name, (_, p) in clips.items()}
        clips, loop = looped(clips, sizes, args["loopMode"], blend, warnings)
        edges += [(0, blend), (n-blend, blend)]
    if "expectedFrames" in args and args["expectedFrames"] != n:
        raise ValueError(f"Expected {args['expectedFrames']} frames, got {n}")
    stage = Joined(args, parts, starts, clips, sizes, edges, loop, progress)
    # The face and the loose parts of everybody go through the same cuts.
    stage.beside = {name: dict(edits=[dict(source=part.people[name]["path"], sourceFps=FPS, startFrame=part.first, endFrame=part.last,
                                         frames=part.n, speed=part.speed, **({"sourceStep": part.step} if part.step != part.speed else {}), **(
        {"repeat": part.repeat} if part.repeat != 1 else {})) for part in parts], seams=seams, blend=loop["blendFrames"] if loop else None,
        away=ways[name] if loop and args["loopMode"] == "inPlace" else None) for name in clips}
    stage.play()
    if loop:
        stage.sealed(loop["travelMetres"])
        warnings += stage.open_things(loop["travelMetres"])
    more = dict(seams=seams, clips=[dict(source=part.name, startFrame=part.first, endFrame=part.last, frames=part.n, **({"speed": part.speed} if part.speed != 1 else {}), **(
        {"repeat": part.repeat} if part.repeat != 1 else {}), fidelity=sorted({row.get("fidelity", "native_skeleton") for row in part.people.values()})) for part in parts], **({"loop": loop} if loop else {}))
    return deliver(job, args, stage, progress, notes=joined_notes(stage, warnings), more=more)


def joined_notes(stage, warnings):
    """What the join has to say, in the list that goes on growing while the scene is written out."""
    stage.notes[:0] = warnings
    return stage.notes


def looped(clips, sizes, mode, blend, warnings):
    """Close every performer over the same frames and the same way travelled."""
    way = {name: (p[-1]-p[0])*[1., 0., 1.] for name, (_, p) in clips.items()}
    mean = np.mean(list(way.values()), axis=0)
    for name, own in way.items():
        if np.linalg.norm(own-mean) > .08:
            warnings.append(f"{name} travels {np.linalg.norm(own-mean):.2f} m more or less than the others within the loop, which is spread over all its frames. Choose a window in which the performers "
                            "keep their distance.")
    result = {}
    for name, (r, p) in clips.items():
        ramp = np.linspace(0., 1., len(p))[:, None]*(mean-way[name])
        r, p = close(r, (p+ramp)/sizes[name], mode, blend)
        result[name] = r, p*sizes[name]
    travel = mean if mode == "travel" else 0.*mean
    n = len(next(iter(clips.values()))[1])
    return result, dict(mode=mode, periodFrames=n-1, terminalClosureKey=True, blendFrames=blend, travelMetres=[round(float(v), 6) for v in travel])


class Joined(solve.Stage):
    """The stage after the cuts. Only touches that a fade has disturbed are solved again."""

    def __init__(self, args, parts, starts, clips, sizes, edges, loop, progress):
        self.args, self.progress, self.ground = dict(args, performers={name: {} for name in clips}), progress, parts[0].scene["groundMetres"]
        self.n, self.parts, self.starts, self.notes = len(next(iter(clips.values()))[1]), parts, starts, []
        self.actors = {}
        for name, (r, p) in clips.items():
            actor = self.actors[name] = solve.Actor(name, dict(characterScale=sizes[name], source=parts[0].people[name]["path"]), self.ground)
            actor.base, actor.clip, actor.meets = (r, p/sizes[name]), dict(input="somaskel77"), []
        # A fade changes hands in its middle.
        self.windows = [(start+fade_of(parts, starts, k)//2, starts[k+1]+fade_of(parts, starts, k+1)//2 if k+1 < len(parts) else self.n) for k, start in enumerate(starts)]
        self.touches, self.blows, self.things, self.props, self.boxes = [], [], [], [], []
        self.ways, self.round, self.rounds, self.lifts = {}, 0, [], {}
        self.passes, self.begun = (1, 1), 0.
        self.carry_touches(edges)
        self.carry_things(loop)
        self.edits = {name: any(not row.get("kept") and name in (row["who"].split(".")[0], row["on"].split(".")[0] if cast.KINDS[row["kind"]] == "hands" else "") for row in self.touches) for name in self.actors}

    def play(self):
        left = super().play()
        for actor in self.actors.values():
            if self.edits[actor.name]:
                self.keep_ways(actor)
        self.now = self.tracks_of_things()
        return left

    def keep_ways(self, actor):
        """The way to a hand and back again stays as the scenes had it. Only what the contact changed at its two ends fades out along it."""
        from scipy.spatial.transform import Rotation
        r = actor.r.copy()
        for side in ("left", "right"):
            part, chain = f"{actor.name}.{side}-hand", list(solve.solver.SIDES[side]["hand"])
            spans = [(row["startFrame"], row["endFrame"]) for row in self.touches if not row.get("kept") and part in (row["who"], row["on"])]
            if not spans:
                continue
            free = np.ones(self.n, bool)
            for a, b in spans:
                free[a:b] = False
            r[np.ix_(free, chain)] = actor.base[0][np.ix_(free, chain)]
            for a, b in spans:
                for edge, way in ((a, -1), (b-1, 1)):
                    turn = Rotation.from_matrix(inv(actor.base[0][edge, chain]) @ actor.r[edge, chain]).as_rotvec()
                    count = min(24, 6+math.ceil(math.degrees(np.linalg.norm(turn, axis=1).max())/4.))
                    for i in range(1, count):
                        t = edge+way*i
                        if not 0 <= t < self.n or not free[t]:
                            break
                        w = 1.-i/count
                        r[t, chain] = r[t, chain] @ Rotation.from_rotvec(turn*w*w*(3.-2.*w)).as_matrix()
        actor.pose(r, actor.p)

    def carry_touches(self, edges):
        rows = []
        for k, part in enumerate(self.parts):
            low, high = self.windows[k]
            for row in part.scene["touches"]:
                for x, y in part.frames(row["startFrame"], row["endFrame"]):
                    a, b = max(low, x+self.starts[k]), min(high, y+self.starts[k])
                    now = {key: part.now(row[key], x)+self.starts[k] for key in MOMENTS if row.get(key) is not None}
                    # A blow without its hit and a cup without the change of hands are no longer that.
                    whole = all(a <= part.now(row[key], x)+self.starts[k] < b for key in WHOLE.get(row["as"], ()) if row.get(key) is not None)
                    if b-a < 2 or not whole:
                        continue
                    asked = dict(row["asked"], startFrame=a, endFrame=b)
                    if "meetAt" in asked and hasattr(part, "rigid"):
                        asked["meetAt"] = (part.rigid[0] @ np.array(asked["meetAt"], float)+part.rigid[1]).tolist()
                    last = next((old for old in rows if old["endFrame"] >= a-1 and all(old.get(key) == asked.get(key) for key in ("who", "on", "as"))), None)
                    if last:
                        # The same hands before and after the cut never let go.
                        last.update(endFrame=b, joined=True)
                    else:
                        rows.append(dict(asked, source=row, now={key: min(max(value, a), b-1) for key, value in now.items()}))
            for actor in self.actors.values():
                for joint, place, a, b, carried in part.people[actor.name].get("meets", ()):
                    actor.meets += [(joint, place, x+self.starts[k], y+self.starts[k], carried) for x, y in part.frames(a, max(a+1, b))]
        for i, row in enumerate(rows):
            kind = cast.kind_of(row)
            near = row.pop("joined", False) or any(row["startFrame"] < start+frames and start < row["endFrame"] for start, frames in edges)
            row.update(index=i, kind=kind)
            if kind in ("strike", "take") or not near:
                row["kept"] = True                  # Two motions that were moved alike still meet.
            self.touches.append(row)

    def carry_things(self, loop):
        """Every thing as its holder has it: the place in the hand is what a cut keeps, and the hand may still move."""
        names = list(dict.fromkeys(name for part in self.parts for name in part.things))
        self.locals = {}
        for name in names:
            rows = [(k, part) for k, part in enumerate(self.parts) if name in part.things]
            turned, at = np.tile(np.eye(3), (self.n, 1, 1)), np.zeros((self.n, 3))
            held = []
            for i, (k, part) in enumerate(rows):
                r, p = part.things[name]
                a = self.starts[k]
                if i == 0:
                    turned[:], at[:] = r[0], p[0]
                    turned[a:a+part.n], at[a:a+part.n] = r, p
                else:
                    o = min(fade_of(self.parts, self.starts, k), part.n)
                    t = np.linspace(0., 1., o)
                    w = (t*t*(3.-2.*t))[:, None]
                    turned[a:a+o] = mix(turned[a:a+o, None], r[:o, None], w[:, None], continuous=True)[:, 0]
                    at[a:a+o] = at[a:a+o]*(1.-w)+p[:o]*w
                    turned[a+o:a+part.n], at[a+o:a+part.n] = r[o:], p[o:]
                turned[a+part.n:], at[a+part.n:] = r[-1], p[-1]
                low, high = self.windows[k]
                for x, y, hold in part.holds(part.rows[name].get("held", ())):
                    x, y = max(low, x+a), min(high, y+a)
                    if y <= x:
                        continue
                    if held and held[-1]["joint"] == hold["joint"] and held[-1]["endFrame"] >= x-1:
                        held[-1]["endFrame"] = y
                    else:
                        held.append(dict(hold, startFrame=x, endFrame=y))
            row = rows[0][1].rows[name]
            self.props.append(dict({key: row[key] for key in ("points",) if key in row}, name=name, origin=row["origin"], track=(turned, at), held=held))
            self.locals[name] = {}
            boxes = [box for box in rows[0][1].scene["obstacles"] if box.get("object") == name]
            self.boxes += [box for box in boxes if box not in self.boxes]
        for k, part in enumerate(self.parts):
            still = not hasattr(part, "rigid") or np.allclose(part.rigid[0], np.eye(3)) and np.allclose(part.rigid[1], 0.)
            boxes = [box for box in part.scene["obstacles"] if "object" not in box]
            if still:
                self.boxes += [box for box in boxes if all(box["name"] != other["name"] for other in self.boxes)]
            elif boxes:
                self.notes.append(f"What stands in the world of scene {k+1} was left out, because that scene was moved: {', '.join(box['name'] for box in boxes[:6])}.")
        for actor in self.actors.values():
            self.rough(actor)
        for row in self.props:
            for hold in row["held"]:
                span = slice(hold["startFrame"], hold["endFrame"])
                r, p = (track[span] for track in self.frame(hold["joint"]))
                self.locals[row["name"]][hold["startFrame"]] = inv(r) @ row["track"][0][span], apply(inv(r), row["track"][1][span]-p)

    def tracks_of_things(self):
        for row in self.props:
            turned, at = (part.copy() for part in row["track"])
            for hold in row["held"]:
                span = slice(hold["startFrame"], hold["endFrame"])
                r, p = (track[span] for track in self.frame(hold["joint"]))
                own, spot = self.locals[row["name"]][hold["startFrame"]]
                turned[span], at[span] = r @ own, p+apply(r, spot)
            row["track"] = turned, at
        return {row["name"]: row["track"] for row in self.props}

    def sealed(self, travel):
        """The last frame of a loop is the first one again, for everybody."""
        for actor in self.actors.values():
            r, p = actor.r.copy(), actor.p.copy()
            r[-1], p[-1] = r[0], p[0]+np.array(travel)/actor.size
            actor.pose(r, p)
            actor.base = (actor.base if self.edits[actor.name] else (r, p))
        self.now = self.tracks_of_things()

    def open_things(self, travel):
        warnings = []
        for row in self.props:
            name, (r, p) = row["name"], row["track"]
            far, gap = float(np.linalg.norm(p[-1]-p[0]-np.array(travel))), closure(r, p)[0]
            if far > .03:
                warnings.append(f"{name!r} ends {far:.2f} m away from where it begins, so it jumps when the loop starts again. Cut the loop where it is in the same place, or bring it back.")
            if gap > SAME[1]:
                warnings.append(f"{name!r} ends {gap:.1f}° from its starting angle. Repeat eases it back. {name!r} 首尾朝向相差 {gap:.1f}°，重复时会逐渐转回。")
        return warnings


def fade_of(parts, starts, k):
    """Frames of the fade into scene k."""
    return starts[k-1]+parts[k-1].n-starts[k] if k else 0
