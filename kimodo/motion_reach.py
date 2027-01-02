"""A hand that falls a little short of its place: the trunk turns on until it is there, as anybody's does.

Agents write a lean of 15 degrees where it takes 23. They then hear how far the hand stays off, send it again, and again. Here the trunk of such a pose turns on by the
least that brings its hands there, about the hips, which stay where they are. Poses right beside it follow in part, or the body would whip over and back. Nobody leans
farther for it than half of the recorded people do for a place like that.

Only a take that fails without it is tried again, and the second one counts only if it has fewer errors. The receipt has the degrees in whole numbers, the way a
pose writes them, so the same take comes of the request with these numbers in it. layers.reachLean false keeps the trunk as written."""
from copy import deepcopy
import math

import numpy as np

import motion_lean
import motion_on_clip
import motion_rules

SWITCH = "reachLean"
TARGET = .02                       # metres that a hand may miss, as in motion_keys
FIELDS = (("pelvis", "pitchDegrees"), ("pelvis", "rollDegrees"), ("spine", "leanDegrees"), ("spine", "sideDegrees"), ("spine", "twistDegrees"))
RANGE = ((-60., 85.), (-45., 45.), (-60., 80.), (-45., 45.), (-60., 60.))      # of what it writes, in the order of FIELDS
LEAST = .75, 2., .75, 2., 2.       # A change of fewer degrees nobody writes.
SHORT, SPARE = .012, .006          # metres of the reference person: more than that is short, and so much farther it aims, for whole degrees
STEP, MOST, ROUNDS = 12., 24., 5   # degrees at once, degrees altogether (whole ones make it 25), and how often it looks again
ASTRAY = 2.5                       # degrees that whole numbers may be beside a turn
LONGEST = 1800                     # frames of a take that is worth another seven solutions
NEAR = .5                          # seconds in which the poses beside it follow
HIPS = .5                          # of the turn. The spine has the rest.
LEVER = .15                        # metres by which a turn has to move the shoulder nearer, or the arm already points along the trunk
FARTHEST = .3                      # metres of the reference person that a turn like that is worth at most
# Degrees that half of the recorded people lean at most with a wrist so high (rows) and so far ahead (columns) of the hips, metres. Who stands, and who has the hips lower.
HIGH, FAR, STANDS = (-.75, -.5, -.3, -.1, .075, .225, .4, .7), (.375, .525, .65, .75, 1.), .8
PEOPLE = (((119, 108, 109, 109, 109), (87, 93, 94, 96, 96), (64, 70, 77, 83, 85), (18, 41, 47, 55, 66), (14, 21, 29, 43, 55), (11, 17, 20, 29, 47), (11, 11, 11, 17, 41), (11, 11, 11, 16, 16)),
          ((115, 117, 111, 111, 111), (90, 90, 91, 93, 104), (65, 68, 73, 77, 91), (36, 50, 58, 62, 76), (25, 34, 43, 49, 65), (24, 26, 29, 31, 55), (18, 16, 13, 29, 40), (12, 11, 21, 29, 29)))
# What makes a second motion of its own out of the first one, or has no trunk of its own.
ALONE = ("base", "partners", "draft", "ballistic")
LAYERS = ("phrasing", "bracedSteps", "panelReach", "passageFit", "seatFit", "lapFit", "protectTouches")


def wanted(args):
    import motion_keys
    return (motion_rules.rule() >= 64 and (motion_keys.length(args) or 0) <= LONGEST and not any(args.get(name) for name in ALONE) and args.get("layers", {}).get(SWITCH) is not False
            and not any(args.get("layers", {}).get(name) for name in LAYERS))


def short(args, keys):
    """Whether this take fails and a hand is out of reach in it."""
    return wanted(args) and not keys["passed"] and any(row["joint"].endswith("hand") and row["maxShortfallMetres"] > TARGET for row in keys["reach"])


def allowed(away, high):
    """Degrees that people lean at most for a wrist that is `away` from hips at this height, metres."""
    table = np.array(PEOPLE[0 if high > STANDS else 1], float)
    row, column = np.interp(away[1], HIGH, range(len(HIGH))), np.interp(math.hypot(away[0], away[2]), FAR, range(len(FAR)))
    i, j = min(int(row), len(HIGH)-2), min(int(column), len(FAR)-2)
    return float(np.array([i+1-row, row-i]) @ table[i:i+2, j:j+2] @ np.array([j+1-column, column-j]))


def leans(turned):
    return float(np.degrees(np.arccos(np.clip(turned[1, 1], -1., 1.))))


def trunk(now):
    """Hips and chest of these degrees, seen from the heading."""
    from motion_keys_solve import body
    hips = body(0., now[0], now[1])
    return hips, hips @ body(now[4], now[2], now[3])


def between(one, other):
    """Degrees from one rotation to another."""
    return float(np.degrees(np.arccos(np.clip((np.trace(one.T @ other)-1.)/2., -1., 1.))))


def turned(now, turn, hips_too=True):
    """The whole degrees of FIELDS of a trunk that has `now`, after this turn about the hips (a rotation vector that sees the body from its heading). None where whole
    degrees within RANGE say something else: a pelvis that lies nearly flat reads as another roll, and would spin for a small turn."""
    from motion_keys_solve import attitude, body, inv, matrix
    hips, chest = trunk(now)
    chest_then, half = matrix(turn) @ chest, matrix(turn*HIPS) @ hips
    if hips_too:
        _, pitch, roll = attitude(half[None])[0][0]
        pitch, roll = (round(float(np.clip(v, *limit))) for v, limit in zip((pitch, roll), RANGE))
    else:
        pitch, roll = now[:2]
    twist, lean, side = motion_on_clip.reading((inv(body(0., pitch, roll)) @ chest_then)[None])[0]
    new = [pitch, roll, *(round(float(np.clip(v, *limit))) for v, limit in zip((lean, side, twist), RANGE[2:]))]
    hips_now, chest_now = trunk(new)
    size = np.degrees(np.linalg.norm(turn))
    return new if between(chest_now, chest_then) < ASTRAY and between(chest_now, chest) < size+1. and between(hips_now, hips) < HIPS*size+ASTRAY else None


def turns(pose):
    """Whether the trunk of this pose has degrees of its own: written ones, or those that the engine found for a `way`."""
    return motion_lean.plain({name: value for name, value in pose.items() if name != "way"})


def merged(args, rows):
    """The request with these degrees in its poses."""
    more = {row["frame"]: row for row in rows}
    return dict(args, poses=[dict(pose, **{part: {**pose.get(part, {}), **more[pose["frame"]][part]} for part in ("pelvis", "spine") if part in more[pose["frame"]]})
                             if pose["frame"] in more and "auto" not in pose else pose for pose in args["poses"]])


def kept(original, args, rows):
    """The request of somebody with these degrees in it, to try repairs on. args: the same one after the engine has found a body for `way`. Where it did and the trunk then
    turned on, that body is written out, or it would be found again without the turn. So is a pose that it has put in between."""
    found, frames = {pose["frame"]: pose for pose in args["poses"] if "auto" not in pose}, {row["frame"] for row in rows}
    same = lambda pose: all(pose.get(part) == found[pose["frame"]].get(part) for part in ("pelvis", "spine"))      # noqa: E731
    own, more = lambda frame: {k: v for k, v in found[frame].items() if k != "way"}, frames-{pose["frame"] for pose in original["poses"]}      # noqa: E731
    poses = [pose if pose["frame"] not in frames or same(pose) else own(pose["frame"]) for pose in original["poses"]]
    return merged(dict(original, poses=sorted(poses+[own(frame) for frame in more], key=lambda pose: pose["frame"])), rows)


class Trunk:
    """The poses of a take whose trunk may turn on, and by how much each does."""

    def __init__(self, args, sk):
        self.args, self.sk = args, sk
        import motion_keys
        self.n = motion_keys.length(args)
        self.own = [i for i, row in enumerate(args["poses"]) if "auto" not in row and row["frame"] < self.n]
        self.free = [turns(args["poses"][i]) for i in self.own]
        # On a walk a pose that says something of the pelvis has to say where it is. In the others only the spine turns there.
        self.hips, walks = [], False
        for i in self.own:
            placed = "position" in args["poses"][i].get("pelvis", {})
            self.hips.append(placed or not walks)
            walks = "move" in args["poses"][i] if placed else walks or "move" in args["poses"][i]
        self.at = np.array([args["poses"][i]["frame"] for i in self.own])
        self.turns = np.zeros((len(self.own), 3))
        self.now, self.peaks, self.strides = None, {}, np.zeros((2, len(self.own)), bool)

    def solver(self, args):
        import motion_keys
        import motion_keys_solve as solver
        stepped, _, sourced = motion_keys.walked(args, None, self.n)
        found = solver.Solver(stepped, None, self.n, sourced)
        return found, found.run(), stepped, sourced

    def written(self):
        """What the poses say of the trunk, in the order of FIELDS: without the breath and the sway, which come on top, and with what goes on between two poses that say it."""
        found, _, stepped, _ = self.solver(dict(self.args, layers=dict(self.args.get("layers", {}), alive=0)))
        # In a walk the chest turns against the hips by itself. A twist written into one would end that.
        for a, b in ((row["startFrame"], row["endFrame"]) for row in stepped.get("gait", ())):
            if any("auto" in row and a < row["frame"] < b and "twistDegrees" in row.get("spine", {}) for row in stepped["poses"]):
                self.strides |= (a < self.at) & (self.at < b), (a <= self.at) & (self.at <= b)
        return np.column_stack((found.goal[:, 1:], found.bent))[self.at]

    def solve(self, rows):
        """(tracks, trace) of the take with these rows."""
        import motion_keys_solve as solver
        found, (r, p), stepped, sourced = self.solver(merged(self.args, rows))
        world, at = solver.forward(r, p, self.sk, solver.offsets_of(self.sk))
        tracks = dict(local_rot_mats=r, root_positions=p, posed_joints=at, global_rot_mats=world)
        return tracks, solver.trace(stepped, None, self.n, sourced, tracks, found.detours)

    def needs(self, tracks, trace):
        """{pose: (frame, [(side, what is missing)])}: where each pose has to get its hands, and the largest miss of it. A hand that is short only between two poses needs both."""
        from motion_keys_solve import ranges
        size, found = self.args.get("characterScale", 1.), {}
        for side in ("left", "right"):
            short = trace["clamps"].get(side+"-hand")
            if short is None or side+"-hand" not in trace["astray"]:
                continue
            for a, b, peak in ranges(short, SHORT):
                if self.peaks and not any(a < d and c < b for c, d in self.peaks.get(side, ())):
                    continue
                inside = [k for k, f in enumerate(self.at) if a <= f < b]
                spots = {k: int(self.at[k]) for k in inside}
                if short[peak]*size > TARGET and not any(self.at[k] == peak for k in inside) and (
                        not inside or short[peak] > 1.25*max(short[self.at[k]] for k in inside)):
                    after = int(np.searchsorted(self.at, peak))
                    for k in (after-1, after):
                        if 0 <= k < len(self.at):
                            spots[k] = peak
                for k, f in spots.items():
                    if self.free[k] and motion_lean.goes_along(self.args, side, int(self.at[k])) is not True:
                        found.setdefault(k, {}).setdefault(f, []).append((side, trace["astray"][side+"-hand"][f]))
        return {k: max(frames.items(), key=lambda item: max(np.linalg.norm(way) for _, way in item[1])) for k, frames in found.items()}

    def rows(self, turns):
        """What the poses write: the trunk of every pose that turns on, and of the ones beside it, so that these keep theirs."""
        share = np.maximum(0., 1.-np.abs(self.at[:, None]-self.at[None])/(NEAR*30.))*np.array(self.free)[:, None]
        wanted = turns[None]*share[..., None]
        most = np.linalg.norm(wanted, axis=-1).argmax(axis=1)
        whole, changed = [], {}
        for k, j in enumerate(most):
            now = self.now[k]
            new = turned(now, wanted[k, j], self.hips[k]) if np.linalg.norm(wanted[k, j]) > 1e-3 else None
            whole.append(new)
            if new is not None:
                changed[k] = {m for m in range(len(FIELDS)) if abs(new[m]-now[m]) >= LEAST[m]}
        result = []
        for k in range(len(self.own)):
            said, mine = self.args["poses"][self.own[k]], {}
            for m, (part, name) in enumerate(FIELDS):
                able = [j for j in range(len(self.own)) if self.free[j] and (part != "pelvis" or self.hips[j])]
                if k not in able:
                    continue
                here, twist = able.index(k), name == "twistDegrees"
                if twist and self.strides[0][k]:
                    continue
                if m in changed.get(k, ()):
                    mine[m] = whole[k][m]
                elif name not in said.get(part, {}) and not (twist and self.strides[1][k]) and any(m in changed.get(j, ()) for j in (*able[max(0, here-1):here], *able[here+1:here+2])):
                    mine[m] = round(float(self.now[k][m]))+0
            if mine:
                row = dict(frame=int(self.at[k]))
                for m, value in mine.items():
                    row.setdefault(FIELDS[m][0], {})[FIELDS[m][1]] = int(value)
                result.append(row)
        return result

    def propose(self):
        """What the receipt says: every pose with the degrees that bring the hands there, and these hands. None where no trunk does."""
        from motion_keys_solve import SIDES, body, inv, matrix, ranges
        size, spans = self.args.get("characterScale", 1.), {}
        if not any(self.free):
            return None
        tracks, trace = self.solve([])
        for side in ("left", "right"):
            short = trace["clamps"].get(side+"-hand")
            if short is not None:
                spans[side] = [(a, b, peak, round(float(short[peak])*size, 4)) for a, b, peak in ranges(short, SHORT) if TARGET < short[peak]*size and short[peak] < FARTHEST]
                self.peaks[side] = [(a, b) for a, b, *_ in spans[side]]
        if not any(self.peaks.values()):
            return None
        self.now = self.written()
        # Who lies, crawls or goes over the head has no trunk that leans on. Nobody writes such a pose anew.
        self.free = [free and all(low <= v <= top for v, (low, top) in zip(now, RANGE)) for free, now in zip(self.free, self.now)]
        high = tracks["posed_joints"][self.at, 0, 1]-self.args.get("groundMetres", 0.)/size
        first, limit, full, rows = {}, {}, set(), []
        for turn in range(ROUNDS+1):
            needs, busy = self.needs(tracks, trace), False
            miss = {k: max(float(np.linalg.norm(way)) for _, way in ways) for k, (_, ways) in needs.items()}
            if turn == ROUNDS:
                break
            for k, (f, ways) in needs.items():
                first.setdefault(k, miss[k])
                hips, now = tracks["posed_joints"][f, 0], self.now[k]
                stands = body(0., now[0], now[1]) @ body(now[4], now[2], now[3])
                if k not in limit:
                    limit[k] = max([leans(stands), *(allowed(tracks["posed_joints"][f, SIDES[side]["arm"][3]]+way-hips, high[k]) for side, way in ways)])
                if miss[k] <= SHORT or k in full or np.linalg.norm(self.turns[k]) >= np.radians(MOST-.1):
                    continue
                face, moves, gaps = body(motion_lean.heading(tracks["global_rot_mats"][f, 0])), [], []
                for side, way in ways:
                    far = float(np.linalg.norm(way))
                    shoulder = tracks["posed_joints"][f, SIDES[side]["arm"][1]]-hips
                    to = tracks["posed_joints"][f, SIDES[side]["arm"][3]]+way-hips-shoulder
                    lever = np.cross(shoulder, to/np.linalg.norm(to))
                    if far > .004 and np.linalg.norm(lever) > LEVER:
                        moves.append(lever)
                        gaps.append(far+SPARE)
                if not moves:
                    continue
                step = inv(face) @ (np.linalg.pinv(np.array(moves), rcond=.2) @ np.array(gaps))
                step = self.turns[k]+step*min(1., np.radians(STEP)/max(np.linalg.norm(step), 1e-9))
                step *= min(1., np.radians(MOST)/max(np.linalg.norm(step), 1e-9))
                if leans(matrix(step) @ stands) > limit[k]:
                    full.add(k)                              # No farther than people do.
                    low, top = 0., 1.
                    for _ in range(20):
                        middle = (low+top)/2
                        low, top = (middle, top) if leans(matrix(step*middle) @ stands) <= limit[k] else (low, middle)
                    step = step*low
                self.turns[k], busy = step, True
            if not busy:
                break
            rows = self.rows(self.turns)
            tracks, trace = self.solve(rows)
        # Where a trunk is not enough, its author keeps it and hears what else it takes.
        lost = [k for k in first if miss.get(k, 0.) > TARGET/size and self.turns[k].any()]
        if lost:
            self.turns[lost] = 0.
            if not (rows := self.rows(self.turns)):
                return None
            _, trace = self.solve(rows)
        hands = [dict(joint=side+"-hand", frame=peak, shortMetres=far) for side, found in spans.items() for a, b, peak, far in found
                 if trace["clamps"][side+"-hand"][a:b].max() <= TARGET/size]
        return dict(poses=rows, hands=hands, note=note(rows, hands)) if rows and hands else None


def propose(args, sk):
    """Poses with the degrees that bring short hands to their places, and these hands, or None where no trunk does."""
    return Trunk(args, sk).propose() if wanted(args) else None


def missed(keys):
    """Every place that a hand or foot misses."""
    return sum(row["maxShortfallMetres"] > TARGET for row in keys["reach"])+sum(not row["passed"] for name in ("targets", "contacts") for row in keys[name])


def errors(take):
    """What an animator would call an error."""
    take.judge()
    return take.keys.get("interaction", {}).get("counts", {}).get("error", 0)


def sunk(before, after, args, sk):
    """Whether a part of the body fails in the floor for it. Fingers that point down at a low place do, when the hand gets there."""
    from motion_readback import sinks
    return sinks(before, after, sk, scale=args.get("characterScale", 1.), ground=args.get("groundMetres", 0.))


def helped(before, after):
    """Whether the take with the other trunk is the better one: fewer places are missed, and no error comes for it. Or a request would change for a matter of taste.
    To judge a take is as long as to solve it, so the first one is only judged where the second has an error."""
    if missed(after.keys) >= missed(before.keys) or after.keys["passed"] < before.keys["passed"]:
        return False
    return not (now := errors(after)) or now <= errors(before)


def note(rows, hands):
    worst = max(hands, key=lambda row: row["shortMetres"])
    row = min(rows, key=lambda row: abs(row["frame"]-worst["frame"]))
    told = ", ".join(f"{part}.{name} {value}" for part in ("pelvis", "spine") for name, value in row.get(part, {}).items())+f" at {row['frame']}"
    return (f"The trunk turns on, because {'leftHand' if worst['joint'] == 'left-hand' else 'rightHand'} was {worst['shortMetres']:.2f} m short at frame {worst['frame']}: {told}"
            f"{f', and {len(rows)-1} more in keys.reachLean.poses' if len(rows) > 1 else ''}. layers.reachLean false keeps your own trunk.")


def check(stated, args, sk):
    """The rows of a receipt, if the request by itself leads to them. The delivered motion is then measured against the request with these rows. Another processor may
    round a degree the other way."""
    def alike(one, other):
        if isinstance(one, dict):
            return isinstance(other, dict) and one.keys() == other.keys() and all(
                isinstance(other[key], str) if key == "note" else one[key] == other[key] if key == "frame" else alike(one[key], other[key]) for key in one)
        if isinstance(one, list):
            return isinstance(other, list) and len(one) == len(other) and all(map(alike, one, other))
        return one == other if isinstance(one, str) else type(one) is type(other) and abs(one-other) <= (1 if isinstance(one, int) else .00205)
    again = propose(args, sk)
    if not again or not alike(again, stated) or stated["note"] != note(stated["poses"], stated["hands"]):
        raise ValueError("reachLean does not match the request")
    return deepcopy(stated["poses"])
