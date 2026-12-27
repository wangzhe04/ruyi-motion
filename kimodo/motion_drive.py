"""Doors, drawers and lids that move because a hand pulls them. Admission code, standard library only.

A stroke says from when to when a part goes how far. The windows in which a hand or foot is on it say when somebody can push.
While that is so the part follows one smooth pull, and the force of it follows from its mass, friction and stops. When nobody is
on it, it coasts, slows down, rests in a stop or falls into its latch. All amounts are how far it is open: degrees or metres.
"""
import math
import re

import motion_rules as rules
from motion_timeline import MAX_FRAMES

FPS, FINE = 30, 8                             # frames per second, steps of the free motion per frame
STYLES = dict(gentle=25., normal=42., brisk=65., slam=80.)         # newtons at the hand that this way of doing it takes
ARM, STAND = rules.at("parts.newtons").values()     # newtons that one arm gives while sitting, and with the weight of a standing body behind it
LATCHES = dict(gentle=.8, normal=1.25, brisk=1.6, slam=2.3)        # metres per second of the edge when it falls into the latch
SHUTS = .8                                    # metres per second of the edge below which hardly any latch closes
WEIGHT = 9.81*75.
STROKES = "gentle", "normal", "brisk", "slam"

MECHANISM = dict(type="object", additionalProperties=False, description="What moves here and how heavy it is, for drive and for the report on forces. A part of a "
                 "kit brings it along.", properties=dict(
    kind=dict(type="string", enum=["hinge", "slider"], description="hinge turns about axis through origin, slider moves along axis. Default hinge."),
    kilograms=dict(type="number", minimum=.1, maximum=5000), lengthMetres=dict(type="number", minimum=.02, maximum=20, description="From the hinge to the far edge."),
    limit=dict(type="number", minimum=.001, maximum=3600, description="Farthest opening, degrees or metres. It bumps there."),
    stops=dict(type="array", maxItems=6, items=dict(type="number", minimum=0, maximum=3600), description="Openings at which it holds by itself, like the check of a car door."),
    friction=dict(type="number", minimum=0, maximum=2000, description="Newtons at the far edge, or along the rail."),
    opens=dict(type="number", enum=[-1, 1], description="Sign of degrees that opens a hinge. Default the sign of the first `to`."),
    powered=dict(type="boolean", description="true: a motor, a spring or its weight moves it, so it may move while nobody is on it."),
    latch=dict(type="boolean", description="It clicks shut at 0 and does not open before somebody is on it. Default false."),
    path=dict(type="array", minItems=2, maxItems=8, items=dict(type="array", minItems=3, maxItems=3, items=dict(type="number")),
              description="Rail of a slider from closed to open, metres beside origin, instead of axis.")))
WORDS = re.compile(r"(open|closed|stop)([+-]\d+(?:\.\d+)?)?")
AMOUNT = dict(anyOf=[dict(type="number", minimum=-3600, maximum=3600), dict(type="string", pattern=f"^{WORDS.pattern}$")])
DRIVE = dict(type="object", additionalProperties=False, description="Let the part move because of the hand instead of by keys. The engine works out every frame from "
             "the contacts on it: pulled while a hand is there, coasting when it lets go, caught by a stop, slamming into its latch.", properties=dict(
    at=dict(AMOUNT, description="How far it is open at frame 0. Default closed."),
    strokes=dict(type="array", minItems=1, maxItems=16, description="Sorted, one movement each.", items=dict(
        type="object", additionalProperties=False, required=["to", "startFrame"], properties=dict(
            to=dict(AMOUNT, description="Degrees or metres open, or open, closed, stop (the first place where it holds by itself), also open-6 or stop+8. "
                    "Numbers count from shut, not from the stroke before, and end at its limit."),
            startFrame=dict(type="integer", minimum=0, maximum=MAX_FRAMES-1, description="First frame in which it may move. A hand has to be on it then."),
            endFrame=dict(type="integer", minimum=1, maximum=MAX_FRAMES-1, description="When it is there. Left out, as long as such a pull takes, see result.keys.parts."),
            style=dict(type="string", enum=list(STROKES), description="How hard. Default normal.")))),
    brace=dict(type="boolean", description="Default true: the pelvis of the poses in a stroke leans against the pull by a few centimetres.")))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def axis_of(row):
    """A slider travels forward by default. A hinge turns about the vertical."""
    return row.get("axis", (0., 0., 1.) if (row.get("mechanism") or {}).get("kind") == "slider" else (0., 1., 0.))


def check(row, where):
    """Refuse a part that has no way to go, or whose weight and sizes nobody could work with."""
    mechanism = row.get("mechanism") or {}
    for key, value in mechanism.items():
        rule = MECHANISM["properties"][key]
        if "minimum" in rule:
            _require(rule["minimum"] <= value <= rule["maximum"], f"{where}.mechanism.{key} is {value:g}, allowed are {rule['minimum']:g} to {rule['maximum']:g}.")
    _require(math.hypot(*axis_of(row)) > 1e-6, f"{where}.axis must not be zero.")
    path = mechanism.get("path")
    if path:
        _require(mechanism.get("kind") == "slider", f"{where}.mechanism.path is the rail of a slider. Write kind slider, or leave it out.")
        _require(all(math.dist(a, b) > 1e-6 for a, b in zip(path, path[1:])), f"{where}.mechanism.path has the same place twice in a row.")


def side(part, drive):
    """The sign of the degrees that open it. Numbers may be negative, as keys have them, but only for a hinge and only where that is its way."""
    numbers = [v for v in (drive.get("at"), *(row["to"] for row in drive.get("strokes", ()))) if isinstance(v, (int, float)) and v]
    back = next((v for v in numbers if v < 0), None)
    _require(back is None or part.hinge, f"objects {part.name!r}: the drive asks for {back or 0:g}. A slider opens along its axis or its path: turn that around, and write how far it is open.")
    _require(back is None or part.opens != 1, f"objects {part.name!r} opens with + degrees, and the drive asks for {back or 0:g}, which is the other side. Write how far it is open.")
    return part.opens or (math.copysign(1, numbers[0]) if numbers else None)


# ---------------------------------------------------------------- the part

class Part:
    """Inertia, friction, stops and the way of one hinge or slider. Hinges count in radians here."""

    def __init__(self, row):
        m = row.get("mechanism") or {}
        self.name, self.hinge = row["name"], m.get("kind", "hinge") == "hinge"
        self.unit = math.degrees(1.) if self.hinge else 1.
        self.length = float(m.get("lengthMetres", 1.)) if self.hinge else 1.
        kilograms = float(m.get("kilograms", 20.))
        # A leaf with some of its weight towards the hinge.
        self.inertia = kilograms*self.length**2*.30 if self.hinge else kilograms
        self.friction = float(m.get("friction", 9.))*self.length
        self.weight = kilograms*self.length
        self.limit = float(m["limit"])/self.unit if "limit" in m else None
        self.stops = sorted(float(v)/self.unit for v in m.get("stops", ()))
        self.latch, self.opens = bool(m.get("latch")), m.get("opens")
        self.known = bool(m.get("kilograms"))
        self.path = m.get("path")
        self.axis, self.origin = axis_of(row), row.get("origin", (0., 0., 0.))

    def near(self, q):
        """How far it is from the middle of the stop that has hold of it, in shares of its width, or None."""
        width = .07 if self.hinge else .02
        return next(((q-stop)/width for stop in self.stops if abs(q-stop) < width), None)

    def hold(self, q):
        """A stop draws the part into its middle. Torque or force, without friction."""
        x = self.near(q)
        return 0. if x is None else -.2*self.weight*math.sin(math.pi*x)

    def drag(self, q):
        """Friction. The spring of a stop rubs much harder than the hinge, which is what catches a door."""
        return self.friction if self.near(q) is None else max(self.friction, .9*self.weight)

    def free(self, q, v, dt):
        """One small step without a hand."""
        pull, drag = self.hold(q)-.35*self.inertia*v, self.drag(q)
        if v == 0. and abs(pull) <= self.friction:
            return q, 0.
        push = pull-math.copysign(drag if v else self.friction, v if v else pull)
        new = v+push/self.inertia*dt
        if v and new*v < 0. and abs(pull) <= drag:
            new = 0.
        q = q+.5*(v+new)*dt
        if self.limit is not None and q > self.limit:
            q, new = self.limit, -.14*new if new > .25 else 0.
        if q <= 0.:
            q, new = 0., 0. if self.latch else -.1*new
        return q, new

    def coast(self, q, v):
        for _ in range(FINE):
            q, v = self.free(q, v, 1./FPS/FINE)
        return q, v

    def before(self, q, v, frames):
        """Where a free part came from that arrives at q with speed v after so many frames."""
        dt, way = 1./FPS/FINE, math.copysign(1., v)
        for _ in range(frames*FINE):
            push = self.hold(q)-.35*self.inertia*v-way*self.drag(q)
            old = v-push/self.inertia*dt
            q, v = q-.5*(v+old)*dt, old
        return q, v

    def load(self, q, v, a):
        """What a hand has to give for this motion, torque or force."""
        drag = self.drag(q)*(math.copysign(1., v) if abs(v) > 1e-4 else math.copysign(min(1., abs(a)*10.), a) if abs(a) > 1e-4 else 0.)
        return self.inertia*a+drag+.35*self.inertia*v-self.hold(q)


# ---------------------------------------------------------------- strokes

SHARP = .6                                    # share of the least effort in a pull, the rest is the smoothest way


def curve(q0, v0, a0, q1, v1, t):
    """Coefficients of a pull between two states in t seconds: it sets in firmly and lets the friction do the braking."""
    d = q1-q0-v0*t-.5*a0*t*t
    w, z = v1-v0-a0*t, -a0
    smooth = (q0, v0, .5*a0, (10*d-4*w*t+.5*z*t*t)/t**3, (-15*d+7*w*t-z*t*t)/t**4, (6*d-3*w*t+.5*z*t*t)/t**5)
    e = q1-q0-v0*t
    firm = (q0, v0, (3*e-(v1-v0)*t)/t**2, (-2*e+(v1-v0)*t)/t**3, 0., 0.)
    return tuple(a+(b-a)*SHARP for a, b in zip(smooth, firm))


def along(c, t):
    q = sum(k*t**n for n, k in enumerate(c))
    v = sum(n*k*t**(n-1) for n, k in enumerate(c) if n)
    a = sum(n*(n-1)*k*t**(n-2) for n, k in enumerate(c) if n > 1)
    return q, v, a


def amount(part, value):
    """Words and degrees as how far it is open."""
    if not isinstance(value, str):
        return float(value)/part.unit
    word, more = WORDS.fullmatch(value).groups()
    _require(word != "open" or part.limit is not None, f"{part.name!r}: to open needs mechanism.limit, or write a number.")
    _require(word != "stop" or part.stops or part.limit is not None, f"{part.name!r} has no stops. Write a number.")
    # A door without a check, or one that a wall stops before that, goes as far as it can.
    base = 0. if word == "closed" else part.limit if word == "open" or not part.stops else part.stops[0]
    result = base+float(more or 0.)/part.unit
    return max(0., result if part.limit is None else min(part.limit, result))


def spans(windows, a, b):
    """Frames of [a, b] in which somebody is on it."""
    return [any(first <= f < end for first, end in windows) for f in range(a, b+1)]


def arrivals(part, q, to, style):
    """Speeds with which it may arrive. A latch needs some, a stop and the end take some, elsewhere it comes to rest."""
    length, way = part.length if part.hinge else 1., 1. if to >= q else -1.
    if to <= 1e-9 and part.latch:
        least = LATCHES[style]
        return [way*v/length for v in sorted({SHUTS, least, least*1.3, least*1.6, least*1.9})]
    if part.limit is not None and to >= part.limit-1e-6:
        return [way*v/length for v in (.1, .3, .5, .75)]
    if any(abs(to-stop) < 1e-3 for stop in part.stops):
        return [way*v/length for v in (.02, .15, .3)]
    return [0.]


def plan(part, state, to, start, end, windows, style):
    """The easiest way there: how fast to arrive, and in which state to let go if nobody is on it at the end.

    Gives its peak load, the last frame of the pull, its curve with the seconds it waits first, its last speed and the frame of arrival.
    """
    touched = spans(windows, start, end)
    lasts = [f for f, on, after in zip(range(start, end+1), touched, [*touched[1:], False]) if on and not after and f >= start+2]
    # One push and then hands off. A hand that comes back later only goes along.
    for last in lasts:
        if way := _way(part, state, to, start, last, end, style):
            return way
    # Nobody pushes, or too short to throw it. It is told in the report.
    c, wait, _ = steady(*state, to, 0., (end-start)/FPS)
    return dict(load=0., last=end, curve=c, wait=wait, speed=0., arrive=end)


def _way(part, state, to, start, last, end, style):
    """The best way to push until `last` and to let it run from there."""
    (q, v, a), best = state, None
    way = 1. if to >= q else -1.
    for speed in arrivals(part, q, to, style):
        for early in ((0,) if last >= end else range(0, end-last, max(1, (end-last)//5))):
            goal, leave = (to, speed) if last >= end else part.before(to, speed or way*1e-3, end-early-last)
            if (goal-q)*way < .12*abs(to-q) and last < end:
                continue
            c, wait, kept = steady(q, v, a, goal, leave, (last-start)/FPS)
            load = max(abs(part.load(*row)) for row in states(dict(curve=c, wait=wait), start, last-start))
            slow = to <= 1e-9 and part.latch and abs(speed)*(part.length if part.hinge else 1.) < LATCHES[style]-1e-6
            cost = load*(1.+.06*early)*(1. if kept > .99 else 2.-kept)*(1.15 if slow else 1.)
            if best is None or cost < best[0]:
                best = cost, dict(load=load, last=last, curve=c, wait=wait, speed=leave, arrive=end-early)
    return best and best[1]


def run(part, strokes, windows, frames, at=0.):
    """Opening per frame, with what the hand gives in every frame."""
    q, v, f = at, 0., 0
    track, loads = [at]*frames, [0.]*frames

    def settle(until):
        nonlocal q, v, f
        while f < until:
            q, v = part.coast(q, v)
            f += 1
            track[f] = q
    for i, row in enumerate(strokes):
        settle(min(row["startFrame"], frames-1))
        to, style, start = amount(part, row["to"]), row.get("style", "normal"), f
        shuts = to <= 1e-9 and part.latch
        end = min(row["endFrame"] if "endFrame" in row else natural(part, q, to, start, windows, style, frames), frames-1)
        _require(end > start+1, f"objects {part.name!r}: drive.strokes[{i}] needs at least 2 frames, got {start} to {end}.")
        a = 0.
        while f < end:
            on = any(first <= f < after for first, after in windows)
            if not on and f > start:
                if not any(spans(windows, f, end)):
                    break
                q, v = part.coast(q, v)
                f, a = f+1, 0.
                track[f] = q
                continue
            way, base = plan(part, (q, v, a), to, f, end, windows, style), f
            until = next((g for g in range(f+1, way["last"]) if any(spans(windows, start, end)) and not any(x <= g < y for x, y in windows)), way["last"])
            for q, v, a in states(way, base, until-base):
                f += 1
                track[f], loads[f] = q, part.load(q, v, a) if v or a else 0.
            if until == way["last"]:
                if until < end:
                    break
                if shuts:
                    # The latch holds it at once. The hand is not what stops it.
                    q, v = 0., 0.
                    track[f] = q
        if f < end:
            settle(end)
        elif not shuts:
            track[f] = q
    settle(frames-1)
    return track, loads


def steady(q, v, a, goal, speed, seconds):
    """A pull that never turns back: its coefficients, the seconds it waits first, and the share of the wished speed that it keeps.

    A short way that has to end fast starts late instead of swinging out to the other side.
    """
    way, still = 1. if goal >= q else -1., abs(v) < 1e-3
    fits = lambda c, t: all(along(c, t*k/24)[1]*way >= -.02 for k in range(25))  # noqa: E731
    for wait in range(int(seconds*FPS*.7)+1) if still else (0,):
        left = seconds-wait/FPS
        c = curve(q, v, 0. if still else a, goal, speed, left)
        if left > .1 and fits(c, left):
            return c, wait/FPS, 1.
    for share in (.85, .7, .55, .4, .25, .1, 0.):
        c = curve(q, v, 0., goal, speed*share, seconds)
        if fits(c, seconds):
            break
    return c, 0., share


def states(way, start, count):
    """Opening, speed and acceleration in the frames of a planned pull."""
    first = way["curve"][0], 0., 0.
    return [along(way["curve"], k/FPS-way["wait"]) if k/FPS >= way["wait"] else first for k in range(1, count+1)]


def natural(part, q, to, start, windows, style, frames):
    """How long this pull takes with the force that belongs to its style and a hand of ordinary speed."""
    reach = .85*part.length if part.hinge else 1.
    fast = dict(gentle=.85, normal=1.2, brisk=1.7, slam=2.2)[style]
    for n in range(8, 90):
        end = start+n
        if end >= frames-1:
            break
        way = plan(part, (q, 0., 0.), to, start, end, windows, style)
        rows = states(way, start, way["last"]-start)
        # What it takes to get out of a stop is the same for every style.
        load = max((abs(part.load(*row)) for row in rows if part.near(row[0]) is None), default=0.)
        if load/reach <= STYLES[style] and max(abs(row[1]) for row in rows)*reach <= max(fast, abs(way["speed"])*reach+.02):
            return end
    return min(frames-1, start+90)


# ---------------------------------------------------------------- the request

def touches(row, poses, contacts):
    """Frames in which some limb is on this part: contacts, supports and poses that keep a hand at the same place of it."""
    name = row["name"]
    windows = [(c["startFrame"], c["endFrame"]) for c in contacts if c.get("object") == name]
    for a, b in zip(poses, poses[1:]):
        for part in {*a.get("support", ())} & {*b.get("support", ())}:
            if part.partition("@")[2] == name:
                windows.append((a["frame"], b["frame"]+1))
        for key in ("leftHand", "rightHand", "leftFoot", "rightFoot"):
            one, two = a.get(key) or {}, b.get(key) or {}
            if one.get("space") == name == two.get("space") and math.dist(one.get("position", (9., 9., 9.)), two.get("position", (0., 0., 0.))) < .03:
                windows.append((a["frame"], b["frame"]+1))
    return sorted(windows)


def expand(objects, poses, contacts, frames):
    """Objects with a key per frame for everything that is driven."""
    rows = []
    for row in objects:
        drive = row.get("drive")
        if drive is not None or "mechanism" in row:
            check(row, f"objects {row['name']!r}")
        row = {k: v for k, v in row.items() if k != "drive"}
        if drive is None:
            if "keys" not in row and "held" not in row and "mechanism" in row:
                row["keys"] = [_key(row, 0, 0.)]
            rows.append(row)
            continue
        _require("keys" not in row, f"objects {row['name']!r} takes drive or keys, not both.")
        _require("held" not in row, f"objects {row['name']!r} is held by the body. drive is for a thing on a hinge or a rail.")
        part, strokes = Part(row), drive.get("strokes", ())
        part.opens = side(part, drive)
        last = -1
        for i, stroke in enumerate(strokes):
            _require(stroke["startFrame"] >= last, f"objects {part.name!r}: drive.strokes[{i}].startFrame is {stroke['startFrame']}, the stroke before ends at {last}.")
            _require(stroke.get("endFrame", frames-1) < frames, f"objects {part.name!r}: drive.strokes[{i}].endFrame is {stroke.get('endFrame')}, the clip has {frames} frames.")
            last = stroke.get("endFrame", stroke["startFrame"])
        numbers = [v for v in (drive.get("at"), *(s["to"] for s in strokes)) if isinstance(v, (int, float)) and v]
        _require(all(v > 0 for v in numbers) or all(v < 0 for v in numbers), f"objects {part.name!r}: `at` and `to` say how far it is open, all of them with one sign. "
                 "A part that swings to the other side too needs keys.")
        most = None if part.limit is None else part.limit*part.unit
        far = next((v for v in numbers if most is not None and abs(v) > most+1e-6), None)
        _require(far is None, f"objects {part.name!r} opens {most or 0:g} {'degrees' if part.hinge else 'metres'} at most, and the drive asks for {abs(far or 0):g}. "
                 "Write open, or a smaller number.")
        sign = part.opens or next((math.copysign(1, s["to"]) for s in strokes if not isinstance(s["to"], str) and s["to"]), 1)
        strokes = [dict(s, to=abs(s["to"]) if not isinstance(s["to"], str) else s["to"]) for s in strokes]
        start = amount(part, abs(drive["at"]) if isinstance(drive.get("at"), (int, float)) else drive.get("at", "closed"))
        track, loads = run(part, strokes, touches(row, poses, contacts), frames, start)
        row["mechanism"] = dict(row.get("mechanism") or {}, opens=int(sign)) if part.hinge else dict(row.get("mechanism") or {})
        row["keys"] = _thinned([_key(row, f, q*part.unit) for f, q in enumerate(track)])
        rows.append(row)
        if drive.get("brace", True):
            _brace(part, row, loads, track, poses, contacts)
    return dict(objects=rows)


def _key(row, frame, opening):
    m = row.get("mechanism") or {}
    if m.get("kind") == "slider":
        return dict(frame=frame, position=[round(a+b, 5) for a, b in zip(row.get("origin", (0., 0., 0.)), _rail(row, opening))])
    return dict(frame=frame, degrees=round(opening*m.get("opens", 1), 4))


def _rail(row, s):
    """Metres beside the origin after s metres along the rail."""
    path = (row.get("mechanism") or {}).get("path")
    if not path:
        axis = axis_of(row)
        size = math.hypot(*axis)
        return [s*v/size for v in axis]
    for a, b in zip(path, path[1:]):
        size = math.dist(a, b)
        if s <= size or b is path[-1]:
            return [x+(y-x)*s/max(size, 1e-9) for x, y in zip(a, b)]
        s -= size


def rail_distance(row, moved):
    """Project a displacement onto the rail. Like _rail, extend the final segment."""
    path = row["mechanism"].get("path") or [(0., 0., 0.), _rail(row, 1.)]
    best, length = (math.inf, 0.), 0.
    for a, b in zip(path, path[1:]):
        span = math.dist(a, b)
        axis = [(y-x)/span for x, y in zip(a, b)]
        along = max(0., sum((v-x)*u for v, x, u in zip(moved, a, axis)))
        if b is not path[-1]:
            along = min(along, span)
        distance = math.dist(moved, [x+along*u for x, u in zip(a, axis)])
        best = min(best, (distance, length+along))
        length += span
    return best[1]


def _thinned(keys):
    """Where it stands still two keys are enough."""
    value = lambda key: key.get("degrees", key.get("position"))  # noqa: E731
    return [key for i, key in enumerate(keys) if i in (0, len(keys)-1) or value(key) != value(keys[i-1]) or value(key) != value(keys[i+1])]


def at(objects, name, frame, local):
    """Where a point of a part is in the scene at a frame."""
    row = next(row for row in objects if row["name"] == name)
    keys, origin = row.get("keys") or [dict(frame=0, degrees=0.)], row.get("origin", (0., 0., 0.))
    before = [key for key in keys if key["frame"] <= frame] or keys[:1]
    after = [key for key in keys if key["frame"] >= frame] or keys[-1:]
    a, b = before[-1], after[0]
    share = (frame-a["frame"])/(b["frame"]-a["frame"]) if b["frame"] > a["frame"] else 0.
    if "position" in a or "position" in b:
        one, two = a.get("position", origin), b.get("position", origin)
        return [x+(y-x)*share+v for x, y, v in zip(one, two, local)]
    turned = turn(row.get("axis", (0., 1., 0.)), a.get("degrees", 0.)+(b.get("degrees", 0.)-a.get("degrees", 0.))*share, local)
    return [x+v for x, v in zip(origin, turned)]


def turn(axis, degrees, v):
    """A vector turned about an axis."""
    size, angle = math.hypot(*axis), math.radians(degrees)
    k, c, s = [x/size for x in axis], math.cos(angle), math.sin(angle)
    dot = sum(a*b for a, b in zip(k, v))
    cross = [k[1]*v[2]-k[2]*v[1], k[2]*v[0]-k[0]*v[2], k[0]*v[1]-k[1]*v[0]]
    return [v[i]*c+cross[i]*s+k[i]*dot*(1-c) for i in range(3)]


def _hand(row, poses, contacts, frame):
    """The place of the limb that is on the part at a frame, beside its origin, or None."""
    for c in contacts:
        if c.get("object") == row["name"] and c["startFrame"] <= frame < c["endFrame"]:
            key = c["joint"].split("-")[0]+c["joint"].split("-")[1].capitalize()
            near = [(abs(pose["frame"]-frame), pose[key]) for pose in poses if key in pose and pose[key].get("space") == row["name"] and "position" in pose[key]]
            if near:
                return min(near, key=lambda item: item[0])[1]["position"], c["joint"]
    return None


def _brace(part, row, loads, track, poses, contacts):
    """The body leans back from a pull and into a push, as far as it takes to keep its balance. Only where a pose places a standing pelvis."""
    for pose in poses:
        body, f = pose.get("pelvis", {}), pose["frame"]
        if "position" not in body or any(text.startswith("pelvis") for text in pose.get("support", ())):
            continue
        near = [k for k in range(max(0, f-3), min(len(loads), f+4)) if loads[k]]
        found = _hand(row, poses, contacts, f)
        if not near or not found or not found[1].endswith("hand"):
            continue
        load = sum(loads[k] for k in near)/7.
        away, push = pull(part, row, found[0], load, track[f]*part.unit)
        size = min(.05, abs(push)*.5/WEIGHT)
        body["position"] = [round(p+math.copysign(size, push)*w, 4) if k != 1 else p for k, (p, w) in enumerate(zip(body["position"], away))]


def pull(part, row, local, load, opening):
    """Unit direction in which the hand moves the part in opening it, and the newtons along it."""
    if not part.hinge:
        a, b = _rail(row, max(0., opening-.01)), _rail(row, opening+.01)
        size = math.dist(a, b)
        return [(y-x)/size for x, y in zip(a, b)], load
    sign = (row.get("mechanism") or {}).get("opens", 1)
    a, b = (turn(part.axis, sign*(opening+d), local) for d in (-.5, .5))
    size = max(1e-9, math.dist(a, b))
    return [(y-x)/size for x, y in zip(a, b)], load/max(.05, math.degrees(size))


# ---------------------------------------------------------------- the report, from the finished clip alone

def opening(row, positions, turned):
    """How far it is open in every frame, in degrees or metres, from its place in the scene."""
    import numpy as np
    m, part = row.get("mechanism") or {}, Part(row)
    if not part.hinge:
        away = positions-np.array(row.get("origin", (0., 0., 0.)), float)
        if not part.path:
            axis = np.array(part.axis, float)
            return away @ (axis/np.linalg.norm(axis))
        return np.array([rail_distance(row, place) for place in away])
    axis = np.array(part.axis, float)/np.linalg.norm(part.axis)
    sine = np.stack((turned[:, 2, 1]-turned[:, 1, 2], turned[:, 0, 2]-turned[:, 2, 0], turned[:, 1, 0]-turned[:, 0, 1]), 1) @ axis/2
    angle = np.degrees(np.unwrap(np.arctan2(sine, (np.trace(turned, axis1=1, axis2=2)-1)/2)))
    # Unwrapping tracks changes, but the first frame can already be several turns from shut.
    first = next((k["degrees"] for k in row.get("keys", ()) if "degrees" in k), angle[0])
    turns = round((first-angle[0])/360.)
    if turns and abs(first-angle[0]-360.*turns) < 1e-5:
        angle += 360.*turns
    return angle*(m.get("opens") or (1. if abs(angle.max()) >= abs(angle.min()) else -1.))


def report(objects, tracks, limbs, contacts, seated=None):
    """What every part does and whether a hand can have done it. tracks: name to (turned, positions), limbs: joint to positions, seated: frames in
    which the body sits, so that an arm pulls without its weight."""
    import numpy as np
    rows, notes = [], []
    for row in objects:
        if "held" in row or "mechanism" not in row or not row.get("keys"):
            continue
        part, (turned, positions) = Part(row), tracks[row["name"]]
        q = opening(row, positions, turned)
        if np.ptp(q) < (.5 if part.hinge else .005):
            continue
        n, unit = len(q), "degrees" if part.hinge else "metres"
        v = np.gradient(q)*FPS
        on = np.zeros(n, bool)
        hands = []
        for c in contacts:
            if c.get("object", None) == row["name"]:
                on[c["startFrame"]:c["endFrame"]] = True
                hands.append(c)
        force, who = _forces(part, row, q, positions, turned, limbs, hands)
        speeds = [float(np.linalg.norm(np.diff(limbs[c["joint"]][c["startFrame"]:c["endFrame"]], axis=0), axis=1).max(initial=0.))*FPS for c in hands]
        peak = int(np.abs(v).argmax())
        found = dict(name=row["name"], kind="hinge" if part.hinge else "slider", openMost=round(float(q.max()), 2 if part.hinge else 3), unit=unit,
                     peakSpeed=round(float(abs(v[peak])), 1 if part.hinge else 2), peakFrame=peak, edgeMetresPerSecond=round(float(abs(v[peak]))*(math.radians(part.length) if part.hinge else 1.), 2),
                     handMetresPerSecond=round(max(speeds, default=0.), 2))
        if part.known and len(force):
            top = int(np.abs(force).argmax())
            found.update(forceNewtons=round(float(abs(force[top]))), forceFrame=top, **({"by": who[top]} if who[top] else {}))
        shut = _shut(part, q)
        if shut:
            found["shutFrames"] = [f for f, _ in shut]
        powered = bool((row.get("mechanism") or {}).get("powered"))
        flags = [*([] if powered else [*_untouched(part, q, v, on), *_dead(part, q, v, on)]), *_hurried(part, found, force, who, speeds, hands, seated), *_unlatched(part, q, shut, v)]
        if flags:
            found["flags"] = flags
            notes += [f"{row['name']!r} {text}" for text in flags]
        rows.append(found)
    return rows, notes


def _smooth(values, size=5):
    import numpy as np
    return np.convolve(np.pad(values, size//2, mode="edge"), np.full(size, 1/size), mode="valid")


def _forces(part, row, q, positions, turned, limbs, hands):
    """Newtons of the limb on the part in every frame, from its motion."""
    import numpy as np
    n = len(q)
    force, who = np.zeros(n), [None]*n
    if not hands or not part.known:
        return force, who
    s = _smooth(q)/part.unit
    v = np.gradient(s)*FPS
    a = np.gradient(v)*FPS
    axis = np.array(part.axis, float)/np.linalg.norm(part.axis)
    shut, end = (1., 1.) if part.hinge else (.01, .01)
    # The blow that the latch or the end takes is not the work of a hand.
    blow = part.latch & (q < shut) | (q > part.limit*part.unit-end if part.limit is not None else False)
    blow = np.convolve(np.pad(blow.astype(float), 3), np.ones(7), mode="valid") > 0
    for c in hands:
        for f in range(c["startFrame"], min(n, c["endFrame"])):
            if abs(v[f]) < .02 and abs(a[f]) < .5 or blow[f] and v[f]*a[f] < 0:
                continue
            arm = 1.
            if part.hinge:
                away = limbs[c["joint"]][f]-positions[f]
                arm = max(.08, float(np.linalg.norm(away-axis*(away @ axis))))
            here = part.load(float(s[f]), float(v[f]), float(a[f]))/arm
            if abs(here) > abs(force[f]):
                force[f], who[f] = here, c["joint"]
    return force, who


def _shut(part, q):
    """(frame, speed) of every time it falls shut."""
    small = .6 if part.hinge else .006
    return [(f, float(q[f-1]-q[f])*FPS) for f in range(1, len(q)) if q[f] < small <= q[f-1]] if part.latch else []


def _untouched(part, q, v, on):
    """It must not start, nor gather speed, while nobody is on it."""
    import numpy as np
    small, slow, fast = (.6, 4., 12.) if part.hinge else (.006, .03, .12)
    runs = np.flatnonzero(np.diff(np.concatenate(([True], on, [True])).astype(int)))
    for a, b in zip(runs[::2], runs[1::2]):
        moving = float(np.abs(v[max(0, a-1):a+2]).max()) if a else float(abs(v[0]))
        away = np.abs(q[a:b]-q[a])
        if moving < slow and away.max(initial=0.) > 1.6*small:
            f = a+int(np.flatnonzero(away > small)[0])
            later = next((g for g in range(f, len(q)) if on[g]), None)
            return [f"moves by itself from frame {f}" + (f", before a hand is on it at frame {later}" if later is not None and later-f < 20 else ": no hand is on it")
                    + ". Start the contact earlier or the movement later. A drive does that by itself."]
        for f in range(a+2, b-1):
            least = max(moving, float(np.abs(v[a:f]).min()))
            if abs(v[f]) > least+fast and abs(v[f]) > abs(v[f-1]) and not _slopes(part, q[f]):
                return [f"gets faster at frame {f} ({least:{'.0f' if part.hinge else '.2f'}} to {abs(v[f]):{'.0f' if part.hinge else '.2f'}} "
                        f"{'degrees' if part.hinge else 'm'} per second) while nobody is on it. Keep the hand on it until it has its speed, or use drive."]
    return []


def _slopes(part, q):
    """Is it running into a stop, which draws it in?"""
    return any(abs(q/part.unit-stop) < (.09 if part.hinge else .03) for stop in part.stops)


def _dead(part, q, v, on):
    """A free part slows down by friction. It does not stand still from one frame to the next."""
    fast = 45. if part.hinge else .5
    for f in range(2, len(q)-2):
        held = on[max(0, f-2):f+3].any()
        end = part.limit is not None and q[f+1]/part.unit > part.limit*.96 or q[f+1]/part.unit < (.03 if part.hinge else .01) or _slopes(part, q[f+1])
        if not held and not end and abs(q[f]-q[f-1])*FPS > fast and abs(q[f+2]-q[f+1])*FPS < .25*abs(q[f]-q[f-1])*FPS:
            return [f"stops dead at frame {f+1}, {q[f+1]:.0f} {'degrees' if part.hinge else 'm'} open, and nothing is there to stop it. Let it run out, name a stop in mechanism, or keep the hand on it."]
    return []


def _hurried(part, found, force, who, speeds, hands, seated):
    rows = []
    for speed, c in zip(speeds, hands):
        if speed > rules.at("parts.handPace"):
            rows.append(f"drags the {c['joint'].replace('-', ' ')} along with {speed:.1f} m/s in frames {c['startFrame']} to {c['endFrame']-1}. Give it more frames, or let go earlier.")
            break
    newtons, f = found.get("forceNewtons", 0), found.get("forceFrame", 0)
    alone = seated is not None and bool(seated[f])
    if newtons > (ARM if alone else STAND):
        more = math.sqrt(newtons/(.8*(ARM if alone else STAND)))
        rows.append(f"takes {newtons} N of the {(who[f] or 'hand').replace('-', ' ')} at frame {f}. "
                    + (f"Somebody who sits gives about {ARM:.0f}" if alone else f"Somebody who stands and leans into it gives about {STAND:.0f}")
                    + f". Give that movement {more:.1f} times the frames.")
    return rows


def _unlatched(part, q, shut, v):
    if part.latch and q[-1] < (4. if part.hinge else .03) and q[-1] > (.6 if part.hinge else .006) and q.max() > 5*q[-1]:
        return [f"ends {q[-1]:.1f} {'degrees' if part.hinge else 'm'} open and is not shut. Close it to 0."]
    if part.hinge:
        for f, speed in shut:
            edge = math.radians(speed)*part.length
            if edge < .3 and q[:f].max() > 10.:
                return [f"comes to its latch at frame {f} with only {edge:.1f} m/s at the edge, and would not click shut. The last part of closing is the fastest."]
    return []
