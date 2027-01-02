"""What a body does without being told: it shifts its weight, breathes, lets loose parts trail and rings after a hit. And how a style bends all of that.

Everything here is an additive track on the pelvis, the spine, the head, the shoulders or a hand that belongs to the body. The caller solves the
legs and the hands on things after that, so whatever stands or holds stays where it is. No randomness: the same request gives the same motion.
"""
from functools import cached_property
import math

import motion_idle
import motion_quiet
import motion_rules
import motion_timeline

FPS = 30
PARTS = ("sway", "breath", "drag", "head", "shoulders")
SHIFT = 8                                     # frames to turn to a new look
BACK = 14.                                    # frames in which a clip that ends as it starts leaves that pose and is back in it
STYLES = ("tired", "heavy", "proud", "nervous", "exaggerated")


def _share(text):
    return dict(type="number", minimum=0, maximum=1, description=text)


ALIVE = dict(anyOf=[dict(type="number", minimum=0, maximum=1), dict(type="object", additionalProperties=False, minProperties=1, properties=dict(
    sway=_share("Weight that wanders between the feet, goes onto a leg before the first step and away from an arm that reaches out."), breath=_share("Chest and shoulders. Faster and deeper after effort."),
    drag=_share("Torso, hanging arms, hands and wrists that trail behind the body and swing on after a stop."), head=_share("Leads turns and reaches outside a written look. Without head keys it also looks around at rest."),
    shoulders=_share("They rise with the breath and with arms that go up.")))],
    description="What a living body does by itself: 0 is a statue, 1 is plain to see. Standing feet, seats, contacts, flights and planned steps keep their places. "
                "A new clip without layers gets .6, write 0 for a dummy. With base it is off. An object switches the parts one by one, those left out are off.")
STYLE = dict(type="object", additionalProperties=False, minProperties=1, properties=dict(
    tired=_share("Hangs: back and head sink, shoulders fall forward, arms are late."), heavy=_share("Works against weight: low, wide, slow to stop."),
    proud=_share("Chest and chin up, shoulders back."), nervous=_share("Shoulders up, elbows in, quick glances, short breath."),
    exaggerated=_share("Every move goes farther, winds up and overshoots, as in a cartoon.")),
    description="How the person does it, 0 to 1 each, may be mixed. Feet, seats and hands on things stay. The timing stays too. Look at the clearance again, a bent back needs room.")
# What full strength adds: metres of the pelvis, degrees of spine and head, degrees of the shoulders (up, ahead), metres of the hands (out, up, ahead),
# degrees of hanging arms (out). Then factors of the life above and of what the poses ask for. push is how far moves overshoot their own middle.
_LOOK = dict(
    tired=dict(down=-.028, lean=13., pitch=4., nod=12., rise=-7., ahead=9., hands=(0., -.03, 0.), out=0., sway=.9, breath=.7, pace=.9, drag=.9, swing=-.25, push=-.18),
    heavy=dict(rock=.9, down=-.035, lean=5., pitch=2., nod=4., rise=2., ahead=-3., hands=(.05, -.01, 0.), out=7., sway=.9, breath=.6, pace=1.05, drag=.6, swing=.1, push=.1, bob=.6),
    proud=dict(rock=.2, down=.004, lean=-8., pitch=-2., nod=-3., rise=1., ahead=-13., hands=(.03, .01, .01), out=4., sway=-.3, breath=.4, pace=.9, drag=0., swing=.15, push=.08),
    nervous=dict(down=-.008, lean=5., pitch=1., nod=3., rise=11., ahead=6., hands=(-.05, .03, -.02), out=-3., sway=.5, breath=.2, pace=1.7, drag=-.3, swing=-.3, push=0., dart=1.),
    exaggerated=dict(rock=.5, down=0., lean=0., pitch=0., nod=0., rise=0., ahead=0., hands=(0., 0., 0.), out=0., sway=.3, breath=.4, pace=1., drag=.8, swing=.5, push=1.15, bob=.5))
_NONE = {key: (0., 0., 0.) if key == "hands" else 0. for key in ("down", "lean", "pitch", "nod", "rise", "ahead", "hands", "out", "sway", "breath", "drag", "swing", "push", "bob", "rock", "dart")}


def spec_of(args):
    """Strength of every part of the life."""
    row = args.get("layers", {}).get("alive", 0.)
    out = {part: float(row.get(part, 0.)) for part in PARTS} if isinstance(row, dict) else dict.fromkeys(PARTS, float(row))
    # Who writes a breath of his own gets that one.
    return dict(out, breath=0.) if "breath" in args.get("layers", {}) else out


def look_of(args):
    """The styles of a request added up."""
    out = dict(_NONE, pace=1.)
    for name, power in args.get("style", {}).items():
        for key, value in _LOOK[name].items():
            if key == "pace":
                out[key] *= value**power
            elif key == "hands":
                out[key] = tuple(a+b*power for a, b in zip(out[key], value))
            else:
                out[key] += value*power
    return out


def wanted(args):
    return (any(spec_of(args).values()) or bool(args.get("style")) or motion_idle.breathing_arms(args)
            or any("shoulders" in p or p.get("accent") for p in args.get("poses", ())))


def idle_arm(args, side, n, *, reference=False):
    """How much of the arm is free to hang, between released and occupied poses and outside holds.

    For the reference arm, leave the blend with a written position to the hand track.
    Its timing can differ from the spacing of the poses.
    """
    import numpy as np
    from motion_readback import _closed
    key, joint, t = side+"Hand", side+"-hand", np.arange(n)
    keys = {}
    poses = args.get("_idlePoses", args["poses"]) if reference else args["poses"]
    for row in poses:
        hand, pose = row.get(key, {}), row.get("pose", {})
        if reference and "position" in hand and not hand.get("swings"):
            keys[row["frame"]] = 1.
            continue
        grip = _closed(hand.get("fingers", "relaxed"))
        borrowed = "source" in pose and pose.get("bodyPart", "fullbody") in ("fullbody", "upper-body", side+"-arm")
        if "position" in hand or "anchor" in hand or grip or borrowed or any(s.partition("@")[0] == joint for s in row.get("support", ())):
            keys[row["frame"]] = 0.
        elif hand.get("relax") or "preset" in pose:
            keys[row["frame"]] = 1.
    free = ease(np.interp(t, list(keys), list(keys.values()))) if keys else np.ones(n)
    for hold in [*args.get("contacts", ()), *(h for obj in args.get("objects", ()) for h in obj.get("held", ()))]:
        if hold["joint"] == joint:
            free *= ease(np.maximum(hold["startFrame"]-t, t-hold["endFrame"])/10.)
    return free


def closed(poses):
    """Does the clip end in the pose in which it starts?"""
    if len(poses) < 3:
        return False

    def plain(pose):
        rows = {}
        for key, value in pose.items():
            if key in ("frame", "name", "role", "purpose", "ease", "accent", "move", "steps", "auto"):
                continue
            rows[key] = {k: v % 360 if k == "yawDegrees" else v for k, v in value.items()} if isinstance(value, dict) else value
        return rows
    first, last = plain(poses[0]), plain(poses[-1])
    # What a pose in between turns stays like that until it is written again: a trunk that nobody straightens ends bent.
    if motion_rules.rule() >= 6:
        def lasting(row):
            written = {}
            for key in ("pelvis", "spine", "head"):
                part = row.get(key)
                if isinstance(part, dict):
                    for field in list(part):
                        if field.endswith("Degrees") or key == "pelvis" and field == "position":
                            written[key, field] = part.pop(field)
                    if not part and key != "pelvis":
                        del row[key]
            return written

        initial = lasting(first)
        state = initial.copy()
        for row in map(plain, poses[1:-1]):
            state.update(lasting(row))
            if not row.keys() <= last.keys() | {"support"}:
                return False
        state.update(lasting(last))
        if any(value != initial.get(field, 0) for field, value in state.items()):
            return False
    return "pelvis" in first and all(first.get(key) == value for key, value in last.items() if key != "support") and first.keys() <= last.keys() | {"support"}


# ---------------------------------------------------------------- tracks: numpy from here on

def ease(x):
    import numpy as np
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def soft(track, frames, wrap=False):
    """A smooth version of a track, over about so many frames."""
    from scipy.ndimage import gaussian_filter1d
    import numpy as np
    track = np.asarray(track, float)
    if wrap:
        # The last frame is the first one again.
        return np.concatenate([gaussian_filter1d(track[:-1], frames/2.5, axis=0, mode="wrap")]*2)[:len(track)]
    return gaussian_filter1d(track, frames/2.5, axis=0, mode="nearest")


def relief(rows, n):
    """1 where life and style may do as they like, less around the frames in which the body has no room for them."""
    import numpy as np
    t, out = np.arange(n), np.ones(n)
    for row in rows:
        out = np.minimum(out, 1.-(1.-row["share"])*ease(1.-np.maximum(np.maximum(row["startFrame"]-t, t-row["endFrame"]+1), 0)/14.))
    return out


def hand_windows(args):
    """Hand intervals explicitly requested for body, prop or surface contact."""
    goals = args.get("taskChecks", {})
    for row in (*goals.get("bodyTouches", ()), *goals.get("touches", ()), *args.get("surfaceChecks", ())):
        part = row.get("joint", row.get("part"))
        if part in ("left-hand", "right-hand"):
            yield part.split("-")[0], row["startFrame"], row["endFrame"]


def crowded(windows, before, share, n, room=6):
    """Rows for `eased`: these windows with some room around them, joined with the ones that were known."""
    rows = [dict(startFrame=max(0, a-room), endFrame=min(n, b+room), share=share) for a, b in windows]+[dict(row) for row in before]
    out = []
    for row in sorted(rows, key=lambda row: (row["startFrame"], row["endFrame"])):
        if out and row["startFrame"] <= out[-1]["endFrame"]:
            out[-1].update(endFrame=max(out[-1]["endFrame"], row["endFrame"]), share=min(out[-1]["share"], row["share"]))
        else:
            out.append(row)
    return out


def _pinned(args):
    """A hand that the scene holds while its poses count from the body: there the body must be exactly where they put it. So it must
    where a take goes on from a frame of another one, which has its life in it already."""
    for pose in args.get("poses", ()):
        if pose.get("pose", {}).get("place"):
            yield dict(startFrame=pose["frame"], endFrame=pose["frame"]+1, share=0.)
    for touch in args.get("contacts", ()):
        key = touch["joint"].split("-")[0]+"Hand"
        if touch["joint"].endswith("hand") and any(touch["startFrame"] <= p["frame"] < touch["endFrame"] and p.get(key, {}).get("space") in ("pelvis", "chest") for p in args.get("poses", ())):
            yield dict(startFrame=touch["startFrame"], endFrame=touch["endFrame"], share=0.)


def reaches(args):
    """Hands that go to a place in the scene: (side, leaves, arrives, stays until, place). A person looks there first and goes along.
    The solver works in metres of the body already, see motion_keys.fit."""
    found = []
    for side in ("left", "right"):
        keys = [(p["frame"], p.get(side+"Hand")) for p in args.get("poses", ())]
        rows = [(f, row["position"] if row.get("space", "world") == "world" and "position" in row else None) for f, row in keys if row is not None]
        start = keys[0][0] if keys else 0
        for k, (frame, place) in enumerate(rows):
            before = rows[k-1] if k else (start, None)
            if place is None or frame <= start or before[1] is not None and math.dist(before[1], place) < .12:
                continue
            # A hand without a key hangs until it is time to go.
            leaves = before[0] if before[1] is not None else max(before[0], frame-28)
            stays = frame
            for f, after in rows[k+1:]:
                if after is None or math.dist(after, place) > .12:
                    break
                stays = f
            found.append((side, leaves, frame, stays, list(place)))
    return found


def spring(push, hertz, damping, wrap=False):
    """What a loose mass does that this acceleration drives, per frame squared. It starts at rest and never blows up."""
    import numpy as np
    push = np.asarray(push, float)
    w = 2*np.pi*hertz/FPS
    # The exact step of a damped oscillator with a constant drive over one frame.
    d = w*math.sqrt(max(1e-6, 1-damping**2))
    fade, c, s = math.exp(-damping*w), math.cos(d), math.sin(d)
    a = np.array([[fade*(c+damping*w/d*s), fade*s/d], [-fade*w*w/d*s, fade*(c-damping*w/d*s)]])
    out, x, v = np.zeros_like(push), np.zeros(push.shape[1:]), np.zeros(push.shape[1:])
    for _ in range(2 if wrap else 1):
        for k in range(len(push)):
            rest = push[k]/(w*w)
            x, v = a[0, 0]*(x-rest)+a[0, 1]*v+rest, a[1, 0]*(x-rest)+a[1, 1]*v
            out[k] = x
    return out


def wander(n, periods, phase, loop):
    """A slow walk around 0 within about -1 to 1, that never repeats within a clip. In a loop it meets itself."""
    import numpy as np
    t, out, last = np.arange(n), np.zeros(n), max(1, n-1)
    for k, seconds in enumerate(periods):
        rounds = max(1, round(last/FPS/seconds)) if loop else last/FPS/seconds
        out += np.sin(2*np.pi*(rounds*t/last)+phase*(k+1.7)*2.399)/(1.+.7*k)
    out /= sum(1./(1.+.7*k) for k in range(len(periods)))
    # An open clip starts and ends as written, so that it joins others.
    return out if loop else out*ease(t/18.)*ease((last-t)/18.)


def darts(n, loop, seed=7):
    """Quick small glances to the side and down: yaw and pitch, at uneven times."""
    import numpy as np
    rng, out, at, last = np.random.default_rng(seed), np.zeros((n, 2)), 12, np.zeros(2)
    while at < n-14:
        goal = np.array([rng.uniform(-1, 1), rng.uniform(-.4, .6)]) if rng.random() < .7 else np.zeros(2)
        go = ease(np.arange(6)/5.)[:, None]
        out[at:at+6] = last+(goal-last)*go
        out[at+6:] = goal
        last, at = goal, at+int(rng.integers(9, 40))
    return out*ease((n-1-np.arange(n))/10.)[:, None]


def glances(n, loop, seed=3):
    """What somebody does who has nothing to do: looks somewhere, stays there for a second or three, looks somewhere else. Yaw and pitch within about -1 to 1."""
    import numpy as np
    rng, out, at, last = np.random.default_rng(seed), np.zeros((n, 2)), 16, np.zeros(2)
    while at < n-24:
        goal = np.array([rng.uniform(.45, 1.)*(-1. if last[0] > 0 or not last.any() and seed % 2 else 1.), rng.uniform(-.5, .8)]) if rng.random() < .75 else np.zeros(2)
        out[at:] = goal
        step = min(SHIFT+1, n-at)
        out[at:at+step] = last+(goal-last)*ease(np.arange(step)/SHIFT)[:, None]
        last, at = goal, at+int(rng.integers(38, 96))
    return out*ease((n-1-np.arange(n))/16.)[:, None]


class Life:
    """All tracks of one clip. The solver asks for them in its own order: pelvis, torso, head, shoulders, hands."""

    def __init__(self, args, n, clock=None):
        """clock are the frames of the request that every delivered frame shows, if something else has changed them already."""
        import numpy as np
        self.args, self.n, self.t, self.poses = args, n, np.arange(n, dtype=float), args.get("poses", ())
        self.spec, self.look = spec_of(args), look_of(args)
        self.on = wanted(args) or bool(args.get("_idlePaths"))
        self.quiet = None
        # The key solver supplies its clock even at normal speed. A finished
        # take being restyled supplies only support marks, without arm keys
        # or the full set of constraints needed to move the seat safely.
        self.authored = clock is not None or any(p.keys()-{"frame", "support"} for p in self.poses)
        self.loop = closed(self.poses)
        flights, planned = ([(row["startFrame"], row["endFrame"]) for row in args.get(key, ())] for key in ("ballistic", "gait"))
        self.still = [*flights, *planned]
        clock = self.t if clock is None else clock
        self.clock = motion_timeline.clock(clock, self.poses, self.still) if self.on else clock
        self.hits = bool(motion_timeline.accents(self.poses))
        self.gain = relief([*args.get("eased", ()), *_pinned(args)], n) if self.on else np.ones(n)
        self.head_gain = self.gain
        self.arm_gain = dict.fromkeys(("left", "right"), self.gain)
        if self.on and motion_rules.rule() >= 31 and args.get("layers", {}).get("protectTouches") is True:
            # A fixed world palm can slide over a knee as the pelvis sways. Ease the whole chain
            # into the authored motion, preserving the head and the independent arm's own layers.
            windows = list(hand_windows(args))
            for side in self.arm_gain:
                rows = [dict(startFrame=a, endFrame=b, share=0.) for hand, a, b in windows if hand == side]
                if rows:
                    self.arm_gain[side] = np.minimum(self.gain, relief(rows, n))
            self.gain = np.minimum(self.arm_gain["left"], self.arm_gain["right"])
        self.phrase = None
        if self.on and motion_rules.rule() >= 18 and args.get("layers", {}).get("phrasing"):
            import motion_phrasing
            self.phrase = motion_phrasing.plan(args, self.clock, self.gain, self.still, self.loop)
        # Moving a resting palm must not cue another reach, look or weight shift.
        original = dict(args, poses=args["_idlePoses"]) if "_idlePoses" in args else args
        self.reaches = reaches(original) if self.on else []
        self.p = np.zeros((n, 3))
        self.clocks = {}                      # the frames in which each hand sets out or arrives, told by the solver
        self.moved = {}                       # how far a hand of the body is from its written place, metres of the scene
        # Outside of flights, and also outside of planned steps, whose pelvis and feet are made for each other.
        self.ground, self.seat = (np.min([np.ones(n), *(ease((np.maximum(a-self.t, self.t-b)+1.)/8.) for a, b in flights)], axis=0)), np.zeros(n)
        # Whoever is carried lies where the arms of the partner are.
        self.carried = np.max([np.zeros(n), *(ease(1.-np.maximum(row["startFrame"]-self.t, self.t-row["endFrame"])/8.) for row in args.get("rides", ()))], axis=0)
        self.free = np.min([self.ground, *(ease((np.maximum(a-self.t, self.t-b)-2.)/10.) for a, b in planned)], axis=0)
        for a, b in zip(self.poses, self.poses[1:]):
            if all(any(s.partition("@")[0] == "pelvis" for s in p.get("support", ())) for p in (a, b)):
                self.seat = np.maximum(self.seat, ease(1.-np.maximum(a["frame"]-self.t, self.t-b["frame"])/8.))
        sits = [any(s.partition("@")[0] == "pelvis" for s in p.get("support", ())) for p in self.poses]
        # Frames in which the body comes down onto a seat, and in which it leaves one.
        self.lands = [b["frame"] for a, b, was, now in zip(self.poses, self.poses[1:], sits, sits[1:]) if now and not was]
        rises = [a["frame"] for a, b, was, now in zip(self.poses, self.poses[1:], sits, sits[1:]) if was and not now]
        self.lowers = np.max([np.zeros(n), *(ease((self.t-f+34.)/12.)*(1.-ease((self.t-f-4.)/14.)) for f in self.lands), *(ease((self.t-f+6.)/8.)*(1.-ease((self.t-f-24.)/12.)) for f in rises)], axis=0)
        # The leg that goes first is free of weight before it leaves the floor.
        self.sets_off = [(row["startFrame"], -1. if row["falls"][0][0] == "left" else 1.) for row in args.get("gait", ()) if row.get("falls") and row["startFrame"] > 3]
        # A hold of a single pose at the end of the clip counts as well.
        if self.poses and any(s.partition("@")[0] == "pelvis" for s in self.poses[-1].get("support", ())):
            self.seat = np.maximum(self.seat, ease(1.-(self.poses[-1]["frame"]-self.t)/8.))

    def attention(self):
        """How much every frame belongs to each reach of a hand: up while the hand goes, a little longer than the hand needs, and down again."""
        import numpy as np
        rows = []
        # A clip that ends in the pose in which it starts has its weight and its look there again, also with a hand that stays where it began.
        home = ease(self.t/BACK)*ease((self.n-1.-self.t)/BACK) if self.loop and motion_rules.rule() >= 64 else 1.
        for side, leaves, arrives, stays, at in self.reaches:
            go, back = max(6., min(14., arrives-leaves)), 16.
            # The eyes are the first, then the head, then the hand.
            look = ease((self.t-leaves+7.)/min(go, 10.))*(1.-ease((self.t-min(stays, arrives+18)-3.)/back))
            # A reach can start on the last steps. The weight and torso still follow after the walk,
            # so the opposite arm keeps the same swing.
            for gait in self.args.get("gait", ()):
                if side in gait.get("reaching", ()) and leaves < gait["endFrame"] < arrives:
                    leaves = gait["endFrame"]
            work = ease((self.t-leaves)/max(6., arrives-leaves))*(1.-ease((self.t-stays)/back))
            rows.append((side, look*home, work*home, np.array(at, float)))
        return rows

    def ring(self, track, cap):
        return motion_timeline.ring(self.n, track, self.poses, cap, self.still) if self.hits else 0.

    @cached_property
    def sink(self):
        """How far a held hit has given way in every frame."""
        return motion_timeline.yields(self.n, self.poses, self.still)*self.gain*self.ground if self.hits else 0.*self.t

    def push(self, track, frames=11):
        """Go farther than asked, away from where the track is on the average: a wind-up before and an overshoot after every move come with it."""
        gain = self.look["push"]
        return gain*(track-soft(track, frames, self.loop)) if gain else 0.

    # ---- pelvis

    def feel(self, p, yaw):
        """How the body travels, and what follows from it."""
        import numpy as np
        path = soft(p, 7, self.loop)
        self.v = np.gradient(path, axis=0)*FPS if self.n > 1 else np.zeros((self.n, 3))
        speed = np.linalg.norm(self.v, axis=1)
        self.calm = ease(1.-soft(speed, 9, self.loop)/.45)*self.free
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        self.left, self.front = np.stack((c, 0*c, -s), axis=1), np.stack((s, 0*s, c), axis=1)
        self.turning = np.gradient(soft(yaw, 5, False)) if self.n > 1 else np.zeros(self.n)
        a = np.gradient(soft(self.v, 7, self.loop), axis=0)*FPS if self.n > 1 else np.zeros((self.n, 3))
        self.a = np.clip(a, -12., 12.)
        # Effort builds up in seconds and leaves slowly.
        effort, now = np.zeros(self.n), 0.
        work = np.clip(speed/3.6, 0., 1.)**1.5
        for _ in range(2 if self.loop else 1):
            for k in range(self.n):
                now += (work[k]-now)/(FPS*(3. if work[k] > now else 8.))
                effort[k] = now
        self.effort = effort

    def pelvis(self, turned, p):
        """turned are degrees of yaw, pitch and roll, p metres. Both come back as the body carries them."""
        import numpy as np
        self.feel(p, turned[:, 0])
        if not self.on:
            return turned, p
        if self.authored and motion_quiet.available(self):
            self.quiet = motion_quiet.Quiet(self, p)
        turned, start, p, look = turned.copy(), p, p.copy(), self.look
        loose = self.free*(1.-self.seat)
        p += self.ring(p, .016)*loose[:, None]
        p[:, 1] -= .012*self.sink*loose
        tilt = turned+self.ring(turned, 4.)*self.free[:, None]
        for k in (1, 2):
            tilt[:, k] += self.push(turned[:, k])*self.ground
        # Deeper where it sinks, also between two steps. A body that rises as asked keeps its legs in reach.
        p[:, 1] += np.minimum(0., (look["bob"]+max(0., look["push"])*.6)*(p[:, 1]-soft(p[:, 1], 21, self.loop)))*self.ground
        across = np.sum((p-soft(p, 25, self.loop))*self.left, axis=1)*look["rock"]
        p += (np.clip(across, -.03, .03)*self.ground*(1.-self.seat))[:, None]*self.left
        # Style leaves the body alone in the air and on a seat.
        p[:, 1] += look["down"]*self.ground*(1.-self.seat)
        tilt[:, 1] += look["pitch"]*(1.-.6*self.seat)*self.ground
        size = self.spec["sway"]*(1.+look["sway"])
        self.shift = np.zeros(self.n)
        if size > 0:
            still = self.calm*(1.-self.seat)
            side = wander(self.n, (6.3, 3.4, 2.1), 1., self.loop)*.032*size*still
            ahead = wander(self.n, (5.1, 2.9), 2.3, self.loop)*.009*size*still
            for who, _, work, at in self.attention():
                # The weight goes onto the leg on the other side of the arm that goes out.
                side = side+(-1. if who == "left" else 1.)*.028*size*work*loose
                ahead = ahead+.02*size*work*loose
            for leaves, way in self.sets_off:
                side = side+way*.05*size*min(1., leaves/12.)*ease((self.t-leaves+13.)/10.)*(1.-ease((self.t-leaves-1.)/9.))*self.ground
            p += side[:, None]*self.left+ahead[:, None]*self.front
            p[:, 1] -= .3*np.abs(side)
            self.shift = side
            # The hip of the standing leg rises.
            tilt[:, 2] -= 95.*side
            tilt[:, 0] += 1.2*size*still*wander(self.n, (7.7, 4.1), 3.1, self.loop)
            if self.quiet and self.quiet.seated.any():
                self.quiet.rock(tilt, p, size)
        self.p = p
        gain = (self.gain*(1.-self.carried))[:, None]
        self.shift = self.shift*gain[:, 0]
        return turned+(tilt-turned)*gain, start+(p-start)*gain

    # ---- torso and head

    def breath(self):
        """Degrees of the chest. In faster than out, with a small rest, quicker and deeper after effort."""
        import numpy as np
        size = self.spec["breath"]*(1.+self.look["breath"])
        if size <= 0:
            return np.zeros(self.n)
        # No two breaths are alike in length or depth, and now and then there is a deep one.
        pace = (1.+1.1*self.effort)*self.look["pace"]/4.1*(1.+.2*wander(self.n, (13.7, 8.9), 4.2, self.loop))
        phase = np.cumsum(pace*np.ones(self.n))/FPS
        phase -= phase[0]
        if self.loop:
            phase *= max(1, round(phase[-1]))/max(phase[-1], 1e-9)
        x, count = phase % 1., np.floor(phase)
        if self.loop:
            count = count % max(1, round(phase[-1]))
        wave = np.where(x < .38, ease(x/.38), 1.-ease((x-.38)/.5))
        return wave*size*(2.1+1.6*self.effort)*(1.+.16*np.sin(2.4*count+1.)+.35*(count % 5 == 2))*(.35+.65*self.ground)*self.gain

    def torso(self, lean, side, twist):
        """Degrees of the spine: forward, to the left, turned left."""
        import numpy as np
        self.inhale = self.breath()
        if self.quiet:
            self.inhale *= 1.+.65*self.quiet.seated
        if not self.on:
            return lean, side, twist
        look, asked = self.look, np.stack((lean, side, twist), axis=1)
        out = asked+self.ring(asked, 6.)+self.push(asked)
        if self.quiet and self.quiet.counter is not None:
            out[:, :2] += self.quiet.counter
        out[:, 0] += 1.8*self.sink
        for leaves, _ in self.sets_off:
            # The body falls into the first step.
            out[:, 0] += 5.*self.spec["sway"]*min(1., leaves/12.)*ease((self.t-leaves+9.)/10.)*(1.-ease((self.t-leaves-8.)/14.))
        idle = self.spec["sway"]*self.calm
        if self.spec["sway"] > 0:
            # Also who sits or stands still leans a little this way and that.
            out += np.stack([a*wander(self.n, times, phase, self.loop) for a, times, phase in ((3.4, (5.9, 3.7), 2.7), (3., (7.3, 4.2), 5.9), (5., (8.1, 4.7), .4))], axis=1)*idle[:, None]
        bow = look["lean"]*(.4+.6*self.ground)
        out[:, 0] += bow
        # Hands with a place beside the pelvis go along with the shoulders above them.
        self.bow = .42*np.sin(np.radians(bow+look["pitch"]))*self.gain
        # The chest stays level over a hip that rises.
        out[:, 1] += 80.*self.shift
        size = self.spec["drag"]*(1.+look["drag"])
        if size > 0:
            if self.quiet:
                self.quiet.settle(out, size)
            along, across = np.sum(self.a*self.front, axis=1), np.sum(self.a*self.left, axis=1)
            late = spring(np.stack((-along, -across), axis=1)*.26*(self.ground*(.4+.6*(1.-self.seat)))[:, None], 1.7, .45, self.loop)*size
            out[:, 0] += np.clip(late[:, 0], -7., 7.)
            for f in self.lands:
                # The seat stops the hips, the back goes on for a moment and comes up again.
                x = np.maximum(self.t-f, 0.)
                out[:, 0] += 12.*size*np.exp(-x/7.)*np.sin(2*np.pi*x/26.)
            out[:, 1] += np.clip(late[:, 1], -4., 4.)
            if not np.abs(twist).max(initial=0.) > 1.:
                out[:, 2] += np.clip(-1.6*self.turning, -9., 9.)*size*self.ground
                for who, _, work, at in self.attention():
                    # The shoulder goes along with a hand that reaches out.
                    far = np.clip((np.sum((at-self.p)*self.front, axis=1)-.32)*50., 0., 13.)
                    out[:, 0] += .18*far*work*size
                    out[:, 2] += (-1. if who == "left" else 1.)*far*work*min(1., 1.5*size)
        out = asked+(out-asked)*self.gain[:, None]
        return out[:, 0], out[:, 1], out[:, 2]

    def head(self, angles, keyed, gazing, chest=None, free=None):
        """Degrees of the neck against the chest: left, down, tilted left. chest is its (rotation, origin)."""
        import numpy as np
        if not self.on:
            return angles
        look, out, size = self.look, angles+self.ring(angles, 5.), self.spec["head"]
        out[:, 1] += 1.5*self.sink
        out[:, :2] += (self.push(angles)*(.4 if gazing else 1.))[:, :2] if look["push"] else 0.
        # Who looks at something still sees it with a bent neck.
        out[:, 1] += look["nod"]*(.45 if gazing else 1.)
        if size:
            if self.quiet and not gazing:
                self.quiet.settle(out, size*(1.+look["drag"]), head=True)
            calm = .3+.7*self.calm
            out[:, 0] += .9*size*calm*wander(self.n, (4.7, 2.6, 1.7), 4.2, self.loop)
            out[:, 1] += .7*size*calm*wander(self.n, (3.9, 2.2), 5.3, self.loop)
            out[:, 2] += .6*size*calm*wander(self.n, (6.1, 3.3), 6.1, self.loop)
            # A landing makes it nod.
            out[:, 1] += np.clip(spring(np.clip(self.a[:, 1], -20., 20.)*.05, 2.4, .5, self.loop), -4., 4.)*size
            if not keyed:
                out[:, :2] += glances(self.n, self.loop)*[27., 10.]*size*(self.calm*(1.-self.lowers))[:, None]*(1.-np.minimum(1., sum((row[1] for row in self.attention()), np.zeros(self.n))))[:, None]
            if not keyed or free is not None:
                # Eyes and head go where the body will be.
                follow = 1. if free is None else ease(free/SHIFT)
                ahead = np.r_[self.turning[4:], np.repeat(self.turning[-1:], min(4, self.n))][:self.n]
                lead = np.clip(6.5*soft(ahead, 7, False), -38., 38.)*size
                if keyed:
                    # A head already turned that way needs only the rest of the lead.
                    lead -= np.clip(angles[:, 0], np.minimum(0., lead), np.maximum(0., lead))
                out[:, 0] += lead*follow
                rows = self.attention() if chest is not None else ()
                total = np.maximum(1., sum((look_ for _, look_, _, _ in rows), np.zeros(self.n)))
                for _, share, _, at in rows:
                    # Before a hand goes somewhere the eyes are there, and the head follows them most of the way.
                    way = np.einsum("nji,nj->ni", chest[0], at-chest[1]-chest[0] @ np.array([0., .42, .03]))
                    left, down = np.degrees(np.arctan2(way[:, 0], way[:, 2])), -np.degrees(np.arctan2(way[:, 1], np.hypot(way[:, 0], way[:, 2])))
                    if np.abs(left[share > .5]).max(initial=0.) < 80.:
                        goal = np.stack((np.clip(.7*left, -40., 40.), np.clip(.45*down, -22., 24.)), axis=1)
                        out[:, :2] += (goal-angles[:, :2])*(share/total*min(1., 1.6*size)*follow)[:, None]
        if look["dart"]:
            out[:, :2] += darts(self.n, self.loop)*[13., 7.]*look["dart"]*(.6 if gazing else 1.)
        return angles+(out-angles)*self.head_gain[:, None]

    # ---- shoulders and arms

    def shoulders(self, side):
        """Degrees that this shoulder goes up and ahead: written ones, the breath and the style."""
        import numpy as np
        keys = [(p["frame"], [p["shoulders"].get(side, {}).get(k, 0.) for k in ("raiseDegrees", "forwardDegrees")]) for p in self.poses if "shoulders" in p]
        out = np.zeros((self.n, 2))
        if keys:
            if keys[0][0] > self.poses[0]["frame"]:
                keys.insert(0, (self.poses[0]["frame"], [0., 0.]))
            from scipy.interpolate import PchipInterpolator
            frames, values = [k for k, _ in keys], np.array([v for _, v in keys], float)
            if len(keys) == 1:
                out += values[0]
            else:
                out += PchipInterpolator(frames, values)(np.clip(self.clock, frames[0], frames[-1]))
            out += self.ring(out, 4.)
        if self.on:
            more = np.tile([self.look["rise"], self.look["ahead"]], (self.n, 1))
            more[:, 0] += self.spec["shoulders"]*(1.5*self.inhale-3.*sum((np.exp(-np.maximum(self.t-f, 0.)/9.)*(self.t >= f)*ease((self.t-f+1.)/4.) for f in self.lands), 0.*self.t))
            if self.look["dart"]:
                more[:, 0] += 1.5*self.look["dart"]*wander(self.n, (.9, .55), 2. if side == "left" else 3., self.loop)
            out += more*self.arm_gain[side][:, None]
        return out

    def hang(self, side, top, chest=None):
        """Degrees that a hanging arm swings forward and out: it hangs down whatever the chest does, and trails when the shoulder (n, 3) above it moves."""
        import numpy as np
        if not self.on or self.n < 3:
            return np.zeros((self.n, 2))
        sign, size = (1. if side == "left" else -1.), self.spec["drag"]*(1.+self.look["drag"])
        # The old reference hangs from the chest. A level reference needs only the swing and style.
        out = np.zeros((self.n, 2))
        if chest is not None:
            up = chest[:, :, 1]
            tilt = np.degrees(np.arctan2(np.stack((np.sum(up*self.front, axis=1), np.sum(up*self.left, axis=1)*sign), axis=1), np.maximum(up[:, 1:2], .3)))
            out = np.clip(tilt, [-15., -4.], [70., 40.])*[.85, .7]*ease((up[:, 1:2]-.2)/.3)*min(1., 2.*max(self.spec["drag"], self.look["lean"]/20.))
            out[:, 0] *= 1.-.85*self.lowers
        out[:, 1] += self.look["out"]
        if motion_idle.breathing_arms(self.args):
            breath = self.args["layers"]["breath"]
            phase = self.t/(FPS*breath.get("periodSeconds", 4.)) % 1.
            out[:, 0] -= np.where(phase < .4, ease(phase/.4), ease((1.-phase)/.6))*min(1.5, breath.get("amplitudeDegrees", 1.))
        if size > 0:
            # Two arms at rest never hang alike: one is a little farther ahead, and both wander on their own.
            lean, away, first, second = (2.5, -2., 1.7, 4.4) if side == "left" else (-1.5, .6, 3.6, .9)
            out += np.stack((lean+3.*wander(self.n, (7.9, 4.6), first, self.loop), away+1.6*wander(self.n, (6.7, 3.9), second, self.loop)), axis=1)*min(1., size)*self.calm[:, None]
            a = np.clip(np.gradient(np.gradient(soft(top, 5, self.loop), axis=0), axis=0)*FPS**2, -25., 25.)
            push = np.stack((-np.sum(a*self.front, axis=1), -np.sum(a*self.left, axis=1)*sign), axis=1)*(.4+.6*self.ground)[:, None]
            # The two arms of a person never swing quite alike.
            swung = spring(push*.1, 1.15 if side == "left" else 1.05, .24, self.loop)*size
            out += np.clip(swung, -20., 20.)*[1., .5]
        out[:, 1] = np.maximum(out[:, 1], -5.)
        out = motion_idle.follow(self, side, out)
        if self.quiet and self.quiet.strength:
            out += self.quiet.hanging(side)
        return out*self.arm_gain[side][:, None]

    def bend(self, side):
        """Degrees that the elbow of a hanging arm is bent: it is never straight at rest, and the two are not alike."""
        import numpy as np
        return (6.5 if side == "left" else 4.5)*min(1., self.spec["drag"]*1.5)*self.calm*self.arm_gain[side] if self.on else 0.*self.t

    def hand(self, side, point, chest, mine, beside, palm=None):
        """Where a hand of the body really is, and how its wrist gives way. chest is (rotation, origin), mine says how much of each frame belongs
        to the body, and beside how much of that is a place that was given beside the pelvis."""
        import numpy as np
        point = motion_idle.guide(self, side, motion_idle.release(self, side, point))
        if not self.on or not (mine > 0).any():
            return self.waiting(side, point, chest, np.zeros(self.n))
        rotation, origin = chest
        local = np.einsum("nji,nj->ni", rotation, point-origin)
        look, sign = self.look, 1. if side == "left" else -1.
        away = mine*self.clear(local)*self.arm_gain[side]
        # Arms that swing along with steps or gestures swing less or more around their own middle.
        extra = self.ring(local, .06)-.022*self.sink[:, None]*rotation[:, 1]+self.push(local, 13)+look["swing"]*(local-soft(local, 27, self.loop))
        extra = extra+np.array(look["hands"])*[sign, 1., 1.]+np.einsum("nji,nj->ni", rotation, self.front)*(self.bow*beside)[:, None]
        size = self.spec["drag"]*(1.+look["drag"])
        if size > 0:
            top = origin+np.einsum("nij,j->ni", rotation, [sign*.165, .232, -.004])
            a = np.clip(np.gradient(np.gradient(soft(top, 5, self.loop), axis=0), axis=0)*FPS**2, -30., 30.)
            late = spring(-a*.0008*(.4+.6*self.ground)[:, None], 2.1, .38, self.loop)*size
            # A pose decides where the hand is on its frame. In between and after a stop it swings.
            frames = np.array([p["frame"] for p in self.poses if "position" in p.get(side+"Hand", {})] or [0], float)
            gap = np.abs(self.t[:, None]-frames).min(axis=1)
            extra = extra+np.einsum("nji,nj->ni", rotation, late)*ease(gap/6.)[:, None]
        room = np.linalg.norm(extra, axis=1, keepdims=True)
        extra = extra*np.minimum(1., .14/np.maximum(room, 1e-9))*away[:, None]
        point = point+np.einsum("nij,nj->ni", rotation, extra)
        self.moved[side+"-hand"] = np.einsum("nij,nj->ni", rotation, extra)
        wrist = np.zeros(self.n)
        if size > 0 and palm is not None and np.abs(palm).max() > 0:
            way = np.gradient(soft(local, 3, self.loop), axis=0)*FPS
            facing = np.einsum("nji,nj->ni", rotation, palm)
            # The hand trails: led by its back it closes, led by its palm it bends back. It flicks on when the arm stops.
            wrist = spring(-np.sum(way*facing, axis=1)*(2*np.pi*2.6/FPS)**2*7., 2.6, .4, self.loop)*size
            wrist = np.clip(wrist, -20., 20.)*away
        return self.waiting(side, point, chest, wrist)

    def waiting(self, side, point, chest, wrist):
        point = motion_idle.breathe(self, side, point, chest)
        if self.quiet:
            return self.quiet.placed(side, point, chest, wrist)
        return point, wrist

    def clear(self, local):
        """0 for a hand that touches its own trunk or head, 1 for one in the air. local is seen from the chest."""
        import numpy as np
        gaps = []
        for a, b, radius in (((0., -.42, -.01), (0., .12, 0.), .15), ((0., .30, .02), (0., .44, .04), .10)):
            a, b = np.array(a), np.array(b)
            u = np.clip((local-a) @ (b-a)/((b-a) @ (b-a)), 0., 1.)[:, None]
            gaps.append(np.linalg.norm(local-a-(b-a)*u, axis=1)-radius)
        # Forward and back the trunk is flatter than it is wide.
        return ease((np.min(gaps, axis=0)-.015)/.06)
