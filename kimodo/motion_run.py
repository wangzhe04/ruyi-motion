"""Running between two key poses that say move=run. The caller plans the way and the time, the engine the steps.

Each foot is on the ground alone, for less time the faster it goes, and between two of them the body flies. The hips are lowest
in the middle of a stand, the free heel is drawn up behind and the knee drives forward. Who starts leans into it and takes
short steps, who stops sits back and puts the foot far ahead.
"""
import math

from motion_steps import OTHER, SIDES, _ankle, _foot, _wrap

GRAVITY, FPS = 9.81, 30
# Metres per second against steps per second and seconds that a foot is down, from a slow jog to a sprint.
SPEEDS = (0., 1.5, 2.5, 3.5, 4.5, 6., 8., 10.)
CADENCE = (2.25, 2.5, 2.65, 2.8, 2.95, 3.5, 4.3, 4.8)
GROUND = (.36, .32, .27, .225, .19, .145, .115, .1)
STARTS, STOPS = 8., 6.5                       # frames per metre per second to get up to speed and to stop, if there is room for them
TURNS = 20.                                   # frames in which it turns into the way or out of it
NARROW = .045                                 # metres of a foot beside the middle line
FASTEST = 9.                                  # metres per second that a trained person sprints
LEG = .994


def groups(poses, args, at):
    """Stretches that the engine runs: move=run from pose to pose, no foot written on the way and no flight of the caller in it.
    Where the caller writes the feet, run stays a note as it always was."""
    start = None
    for i, pose in enumerate(poses):
        if start is not None:
            ends = pose.get("move") != "run" or i == len(poses)-1 or "leftFoot" in pose or "rightFoot" in pose
            if ends:
                rows = poses[start:i+1]
                first, final = rows[0]["frame"], rows[-1]["frame"]
                flown = any(f["startFrame"] < final and first < f["endFrame"] for f in args.get("ballistic", ()))
                written = any(k in row for row in rows[1:-1] for k in ("leftFoot", "rightFoot")) or any(
                    c["joint"].endswith("foot") and c["startFrame"] < final and first+1 < c["endFrame"] for c in args.get("contacts", ()))
                far = sum(math.dist(at[j][::2], at[j+1][::2]) for j in range(start, i)) if None not in at[start:i+1] else 0.
                if not flown and not written and far > .6:
                    yield start, i
                start = None
        if start is None and pose.get("move") == "run" and i < len(poses)-1:
            start = i


SHORTEST = 8                                  # frames of a run that is under way at both ends, for one step to fit in


def hardly(poses, args, start, end):
    """Is this stretch too short for a step? Then run stays a note."""
    return poses[end]["frame"]-poses[start]["frame"] < SHORTEST and all(under_way(poses, args, start, end))


def under_way(poses, args, start, end):
    """Whether the body is running already where this stretch begins, and still where it ends."""
    first, final = poses[start]["frame"], poses[end]["frame"]
    flow, flights = args.get("flow", {}), args.get("ballistic", ())
    alone = lambda pose: "support" in pose and len([s for s in pose["support"] if s.partition("@")[0].endswith("foot")]) < 2  # noqa: E731
    last = max(poses[-1]["frame"], args.get("frames", 0)-1)
    begins = (first == 0 and flow.get("start", False) or alone(poses[start]) or any(f["endFrame"] == first for f in flights)
              or start and poses[start-1].get("move") in ("run", "jump", "fall"))
    goes_on = (final >= last and flow.get("end", False) or alone(poses[end]) or any(f["startFrame"] == final for f in flights)
               or poses[end].get("move") in ("run", "jump", "fall", "slide"))
    return bool(begins), bool(goes_on)


class Way:
    """Where the body is in every frame of the stretch, how fast it goes and where it faces."""

    def __init__(self, rows, yaws, moving):
        import numpy as np
        from scipy.interpolate import PchipInterpolator
        self.frames = np.array([p["frame"] for p in rows])
        self.at, yaws = np.array([p["pelvis"]["position"] for p in rows], float), np.array(yaws, float)
        self.count, self.moving = int(self.frames[-1]-self.frames[0]), moving
        far = np.hypot(*np.diff(self.at[:, [0, 2]], axis=0).T)
        node = np.r_[0., np.cumsum(far)]
        if len(rows) == 2:
            length, line = node, self.at
        else:
            keep = np.r_[True, np.diff(node) > 1e-6]
            fine = np.linspace(0., node[-1], max(20, int(node[-1]/.05)))
            # The corners are rounded over the length of a step or two.
            wide = max(1, int(min(1., .2*node[-1])/.05/2))
            line = np.pad(PchipInterpolator(node[keep], self.at[keep])(fine), ((wide, wide), (0, 0)), mode="reflect", reflect_type="odd")
            line = np.stack([np.convolve(v, np.full(2*wide+1, 1./(2*wide+1)), mode="valid") for v in line.T], axis=1)
            # Metres count on the rounded way, or it would slow down in every corner.
            length = np.r_[0., np.cumsum(np.hypot(*np.diff(line[:, [0, 2]], axis=0).T))]
            node = np.interp(node, fine, length)
        self.distance = float(node[-1])
        self.done = self._clock(self.frames-self.frames[0], node)

        def where(d):
            return np.stack([np.interp(np.clip(d, 0., self.distance), length, v) for v in line.T], axis=-1)
        self.where = where
        self.track = self.where(self.done)
        self.speed = np.gradient(self.done)*FPS if self.count > 1 else np.zeros(len(self.done))
        self.push = np.convolve(np.pad(np.gradient(self.speed)*FPS, 3, mode="edge"), np.full(7, 1/7), mode="valid")
        # It faces the way it goes. Where a pose says otherwise it turns there and back, unless two poses say the same.
        ahead = self.where(self.done+.15)-self.where(self.done-.15)
        way = np.degrees(np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 2])))
        spots = self.frames-self.frames[0]
        said = [k == 0 or "yawDegrees" in row["pelvis"] for k, row in enumerate(rows)]
        off, t = [_wrap(y-way[f]) if known else 0. for y, f, known in zip(yaws, spots, said)], np.arange(self.count+1.)
        self.along = float(np.cos(np.radians(off)).mean())
        aside = np.zeros(self.count+1)
        for k, (a, b) in enumerate(zip(spots, spots[1:])):
            x = t[a:b+1]
            if said[k] and said[k+1] and abs(off[k]-off[k+1]) < 25. and min(abs(off[k]), abs(off[k+1])) > 5.:
                aside[a:b+1] = np.interp(x, [a, b], off[k:k+2])
            else:
                fade = lambda far, wide=min(TURNS, .5*(b-a)): (lambda u: u*u*(3.-2.*u))(np.clip(1.-far/wide, 0., 1.))  # noqa: E731
                aside[a:b+1] = off[k]*fade(x-a)+off[k+1]*fade(b-x)
        faces = way+aside
        # Whole turns are counted from the heading that the body had.
        self.faces = faces+360.*np.round((yaws[0]-faces[0])/360.)
        self.bank = np.degrees(np.arctan(np.gradient(np.radians(way))*FPS*self.speed/GRAVITY))

    def _clock(self, frames, node):
        """Metres done per frame: evenly between the poses, up to speed at the start and down to rest at the end if the body stands there."""
        import numpy as np
        spans, far = np.diff(frames).astype(float), np.diff(node)
        last = len(spans)-1
        quick = far/spans*FPS
        for _ in range(3):
            # Legs need a second and more to get up to 4 m/s, and a little less to stop.
            up = 0. if self.moving[0] else min(max(12., STARTS*quick[0]), .45*spans[0])
            down = 0. if self.moving[1] else min(max(12., STOPS*quick[-1]), .45*spans[-1])
            quick = np.array([d/max(1., h-(.5*up if k == 0 else 0.)-(.5*down if k == last else 0.)) for k, (d, h) in enumerate(zip(far, spans))])*FPS
        pace = np.array([d/max(1., h-(.5*up if k == 0 else 0.)-(.5*down if k == last else 0.)) for k, (d, h) in enumerate(zip(far, spans))])
        ends = [pace[0] if self.moving[0] else 0., *(2*a*b/max(a+b, 1e-9) for a, b in zip(pace, pace[1:])), pace[-1] if self.moving[1] else 0.]
        done = [np.zeros(1)]
        for k, (h, d) in enumerate(zip(spans, far)):
            a, b, t = ends[k], ends[k+1], np.arange(1., h+1)
            ramps = (up if k == 0 and up else min(10., .3*h)), (down if k == last and down else min(10., .3*h))
            cruise = (d-a*ramps[0]/2-b*ramps[1]/2)/(h-sum(ramps)/2)
            if cruise < .3*d/h:
                u, a, b = t/h, min(a*h, 3*d), min(b*h, 3*d)
                part = d*u*u*(3-2*u)+a*u*(1-u)**2-b*u*u*(1-u)
            else:
                # Speed goes from one level to the next in the shape of a smooth step.
                grown = lambda x, w: w*(x**3-x**4/2)  # noqa: E731
                x, y = np.clip(t/ramps[0], 0., 1.), np.clip((h-t)/ramps[1], 0., 1.)
                part = cruise*t+(a-cruise)*(np.minimum(t, ramps[0])-grown(x, ramps[0]))+(b-cruise)*(ramps[1]/2-np.minimum(h-t, ramps[1])+grown(y, ramps[1]))
            done.append(node[k]+part)
        return np.maximum.accumulate(np.clip(np.concatenate(done), 0., node[-1]))


def _landings(way, free, last, wishes, count, first):
    """Frame and side of every footfall, and the wishes that could not be met."""
    import numpy as np
    end = way.count
    # Who gets up to speed or stops makes quicker and shorter steps than at an even pace.
    rate = np.interp(way.speed, SPEEDS, CADENCE)
    rate = np.where(way.push < -1.2, np.maximum(rate, 3.), np.where(way.push > 1.2, np.maximum(rate, 3.3), rate))/FPS
    raw = np.r_[0., np.cumsum(.5*(rate[1:]+rate[:-1]))]
    # A foot that carries at the start has just come down. From a stand the first step takes a moment more.
    since = 0. if way.moving[0] and free else .3 if way.moving[0] else .1
    until = end if way.moving[1] else max(end-2, end//2)
    whole = since+raw[until]
    lead = OTHER[free] if free else first
    side = lambda m: (lead if m % 2 else OTHER[lead])  # noqa: E731
    total = count or max(1, round(whole))
    if last and way.moving[1] and side(total) != last:
        near = [n for n in (total-1, total+1) if n > 0]
        if free or count:
            total = min(near, key=lambda n: abs(n-whole)) if not count else total
        else:
            lead = OTHER[lead]
    nodes, unmet = [(0., since), (raw[until], float(total))], []
    if way.moving[1] and not last:
        nodes[-1] = raw[until], max(1.35, total+.35)
    for frame, wished in wishes:
        x = raw[min(end, frame)]
        guess = np.interp(x, *zip(*nodes))
        best = min((m for m in range(max(1, int(guess)-2), int(guess)+4) if side(m) == wished), key=lambda m: abs(m-guess), default=None)
        rest = sorted([*nodes, (x, float(best))]) if best else nodes
        slopes = [(b[1]-a[1])/max(b[0]-a[0], 1e-6) for a, b in zip(rest, rest[1:])]
        if best and all(.72 < v < 1.4 for v in slopes):
            nodes = rest
        else:
            unmet.append(frame)
    phase = np.interp(raw, *zip(*nodes))
    falls = []
    for m in range(1, int(nodes[-1][1]+1e-6)+1):
        t = int(np.searchsorted(phase, m-1e-6))
        if t <= end:
            falls.append((max(t, falls[-1][0]+4 if falls else 3), side(m)))
    return [(t, s) for t, s in falls if t <= end], unmet


def _strike(speed, push):
    """Degrees of the foot as it comes down: heel first, flat, or on the ball in a sprint and at a start."""
    if push < -1.5:
        return -16.
    return -10. if speed < 4.3 and push < 1.5 else 8. if speed > 6.2 or push > 1.5 else 0.


class Run:
    """One stretch of running on its way: which foot is down when and where, and what that does to the hips."""

    def __init__(self, scene, way, feet, final, free, last, ground, wishes, count):
        import numpy as np
        self.scene, self.way, self.feet, self.final, self.free, self.ground = scene, way, feet, final, free, ground
        self.end, self.first = way.count, int(way.frames[0])
        self.falls, self.unmet = _landings(way, free, last, wishes, count, self._opens())
        self.order = [s for _, s in self.falls]
        # The last two steps of a stop bring the feet to where they stay, if they are near enough by then.
        self.still = [] if way.moving[1] else [f for f in self.falls[-2:] if way.distance-way.done[self.at(f[0])] < .55 or f is self.falls[-1]]
        self.stances = self._stances()
        for side in SIDES:
            self._leave(side)
        self.lifts = sorted((st["lift"], s) for s in SIDES for st in self.stances[s] if "lift" in st)
        self.fast = np.clip(way.speed/2., 0., 1.)

    def at(self, t):
        return min(self.end, max(0, int(round(t))))

    def _opens(self):
        """The foot that leaves a stand first: the one behind, or the right one if they are side by side."""
        way, here = self.way, self.way.track[0]
        a, (left, right) = math.radians(way.faces[0]), (self.feet[s]["place"] for s in ("left", "right"))
        if abs(left[1]-right[1])+abs(left[0]-right[0]) < .25:
            return "right"
        return min(SIDES, key=lambda s: (self.feet[s]["place"][0]-here[0])*math.sin(a)+(self.feet[s]["place"][1]-here[2])*math.cos(a))

    def _down(self, t):
        """Frames that a foot stays down. Who speeds up is faster in the middle of a stand than where it begins."""
        return max(3, round(FPS*_of(GROUND, max(self.way.speed[self.at(t)], self.way.speed[self.at(t+5)]))))

    def _under(self, t, long, side, since=0.):
        """Where a foot comes down: ahead of the hips, to leave behind them. Farther ahead to stop and nearer to speed up.
        since are the frames that it is down already in the first frame."""
        import numpy as np
        way, now = self.way, self.at(t)
        share, a = min(.62, max(.2, .40-.05*way.push[now])), math.radians(way.faces[self.at(t+long/2)])
        over, wide = way.where(way.done[now]+share*long/FPS*way.speed[now]), SIDES[side]*(NARROW if way.speed[now] > 1.5 else .07)
        over = over-since/FPS*way.speed[now]*np.array([math.sin(a), 0., math.cos(a)])
        return _foot((over[0]+wide*math.cos(a), over[2]-wide*math.sin(a)), self.ground, way.faces[self.at(t+long/2)]+4*SIDES[side])

    def _stances(self):
        way, stances = self.way, {s: [] for s in SIDES}
        for s in SIDES:
            if way.moving[0] and self.free == s and not self.feet[s].get("asked"):
                # In full run and nobody wrote where: it has just come down.
                long = max(3, round(FPS*_of(GROUND, way.speed[0])))
                stances[s].append(dict(self._under(0, long, s), land=0, strike=_strike(way.speed[0], way.push[0]), lift=long))
            elif way.moving[0] and not self.free and self.order and s != self.order[0]:
                # The foot that came down before the first step of this stretch may still stand.
                long, since = max(3, round(FPS*_of(GROUND, way.speed[0]))), FPS/_of(CADENCE, way.speed[0])-self.falls[0][0]
                if long-since > 1:
                    stances[s].append(dict(self._under(0, long, s, max(0., since)), land=0, strike=0., lift=round(long-max(0., since))))
            elif not (way.moving[0] and self.free != s):
                stances[s].append(dict(self.feet[s], land=0, strike=self.feet[s]["pitch"], given=True))
        for k, (t, s) in enumerate(self.falls):
            long = self._down(t)
            stays = (t, s) in self.still and (len(self.falls) > 1 or k) or t == self.end and self.final[s].get("asked")
            foot = dict(self.final[s]) if stays else self._under(t, long, s)
            foot.update(land=t, strike=foot["pitch"] or _strike(way.speed[self.at(t)], way.push[self.at(t)]))
            if (t, s) not in self.still:
                foot["lift"] = t+long
            stances[s].append(foot)
        return stances

    def _leave(self, side):
        """When each foot of this side leaves the ground."""
        way, rows = self.way, self.stances[side]
        for one, two in zip(rows, rows[1:]):
            if one.get("given"):
                one["lift"] = self._opening(side)
            one["lift"] = min(one.get("lift", two["land"]-3), two["land"]-3)
        for st in rows:
            # No foot stays down longer than the leg behind the hips is long.
            while "lift" in st and st["lift"] > st["land"]+3:
                x, y, z = way.track[self.at(st["lift"])]
                if math.hypot(x-st["place"][0], z-st["place"][1]) <= math.sqrt(max(.05, .965**2-(y-self.ground-.17)**2)):
                    break
                st["lift"] -= 1
        if rows and rows[-1].get("lift", -1) >= self.end:
            rows[-1].pop("lift")

    def _opening(self, side):
        """From a stand the first foot leaves as the weight is off it, the other one pushes until the first is down."""
        way, land = self.way, self.falls[0][0]
        if side == self.order[0] and not self.free:
            return max(1, land-9)
        if way.moving[0]:
            return max(3, round(FPS*_of(GROUND, way.speed[0])))
        return max(2, land-1 if way.speed[self.at(land)] > 1.6 else land+1)

    def _flights(self):
        """From the moment when no foot is down to the next footfall."""
        rows = []
        for t, side in self.lifts:
            lands = next((v for v, _ in self.falls if v > t), None)
            if lands is not None and not any(st["land"] <= t and st.get("lift", self.end+1) > t for s in SIDES for st in self.stances[s] if s != side):
                rows.append((t, lands))
        return rows

    def bounce(self):
        """The hips are lowest in the middle of a stand and highest in the flight between. Metres per frame."""
        import numpy as np
        height, self.flights = np.zeros(self.end+1), self._flights()
        for a, b in self.flights:
            x = np.arange(a, b+1)
            height[a:b+1] = GRAVITY/2*(x-a)*(b-x)/FPS**2
        for t, s in self.falls:
            off = next((st.get("lift") for st in self.stances[s] if st["land"] == t), None)
            if off is None or off <= t:
                continue
            # The legs give way as long as they need to turn the fall into the next jump.
            speed = GRAVITY*max((b-a for a, b in self.flights if b == t or a == off), default=0.)/FPS/2
            x = np.arange(t, min(self.end, off)+1)
            height[x] -= min(.075, speed*(off-t)/FPS/math.pi+.006)*np.sin(np.pi*(x-t)/(off-t))
        return np.convolve(np.pad(height, 1, mode="edge"), [.2, .6, .2], mode="valid")*self.fast

    def sway(self):
        """Metres that the hips go over the foot that stands, and degrees that they sink on the other side."""
        import numpy as np
        aside, tip = np.zeros(self.end+1), np.zeros(self.end+1)
        for s in SIDES:
            for st in self.stances[s]:
                a, b = st["land"], min(self.end, st.get("lift", self.end))
                if b-a < 2 or st.get("given") and not self.way.moving[0] or "lift" not in st:
                    continue
                bump = SIDES[s]*np.sin(np.pi*np.arange(b-a+1)/(b-a))*self.fast[a:b+1]
                aside[a:b+1] += .012*bump
                tip[a:b+1] -= 3.*bump
        return aside, tip

    def sweep(self):
        """Degrees that the hips turn with the leg that reaches ahead."""
        import numpy as np
        from scipy.interpolate import PchipInterpolator
        beats = [(t, -6.*SIDES[s]*float(self.fast[self.at(t)])) for t, s in self.falls if (t, s) not in self.still[-1:]]
        if not beats:
            return np.zeros(self.end+1)
        goes_on = -.8 if beats[-1][0] < self.end-2 else 1.
        marks = {0: beats[0][1]*-.8*self.way.moving[0], self.end: beats[-1][1]*goes_on*self.way.moving[1], **dict(beats)}
        return PchipInterpolator(sorted(marks), [marks[f] for f in sorted(marks)])(np.arange(self.end+1))

    def pitch(self, side, st, u):
        """Degrees of a foot that stands, u from 0 where it comes down to 1 where it leaves: down flat, and up on the ball."""
        # The foot that opens is only picked up, all others push.
        opens = st.get("given") and not self.way.moving[0] and self.order and side == self.order[0]
        off = 0. if "lift" not in st else 24. if opens else 52.
        if st.get("given") and off:
            return st["pitch"]+(off-st["pitch"])*max(0., (u-.4)/.6)**1.5
        return (st["pitch"] or st["strike"]*max(0., 1.-u/.25)**1.3)+off*max(0., (u-.42)/.58)**1.5

    def stand(self, hips):
        """The feet on the ground in every frame, and how much too far from the hips they are."""
        import numpy as np
        from motion_keys_solve import SIDES as LEGS, body, foot_height
        full = LEG*sum(float(np.linalg.norm(self.scene.rest[j])) for j in LEGS["left"]["leg"][1:])
        tracks, short = {s: np.zeros((self.end+1, 5)) for s in SIDES}, np.zeros(self.end+1)

        def lacks(side, t, st, degrees):
            x, low, z = _ankle(st, degrees)
            return float(np.linalg.norm(hips[side][t]-[x, low+float(foot_height(body(0., degrees)[None], np.array([degrees]))[0]), z]))-full
        for s in SIDES:
            for st in self.stances[s]:
                a, b, least = st["land"], min(self.end, st.get("lift", self.end)), st["strike"]
                for t in range(a, b+1):
                    u = (t-a)/max(1, b-a)
                    degrees = self.pitch(s, st, u)
                    # The heel comes up as far as the leg behind needs it.
                    while u > .4 and "lift" in st and degrees < 72. and lacks(s, t, st, degrees) > 0:
                        degrees += 2.
                    least = degrees = max(least, degrees) if u > .45 else degrees
                    short[t] = max(short[t], lacks(s, t, st, degrees))
                    tracks[s][t] = *_ankle(st, degrees), st["yaw"], degrees
        return tracks, short

    def meet(self, tracks, p):
        """A free foot that the pose at either end puts somewhere is there then."""
        import numpy as np
        way = self.way
        for s in SIDES:
            for edge, spec, going in ((0, self.feet[s], way.moving[0] and self.free != s), (self.end, self.final[s], way.moving[1] and self.falls[-1:] != [(self.end, s)])):
                if not (going and spec.get("asked")):
                    continue
                goal = np.array([*_ankle(spec), spec["yaw"], spec["pitch"]])
                if spec.get("rides"):
                    goal[:3] += p[edge]-self.scene.p[self.first+edge]     # Written from the hips, and these are where the run has them.
                gap = goal-tracks[s][edge]
                gap[3] = _wrap(gap[3])
                for t in range(self.end+1):
                    share = max(0., 1.-abs(t-edge)/9.)
                    if share and not any(st["land"] <= t <= st.get("lift", self.end) for st in self.stances[s]):
                        tracks[s][t] += gap*share*share*(3.-2.*share)


def _of(row, speed):
    import numpy as np
    return float(np.interp(speed, SPEEDS, row))


def plan(scene, rows, yaws, feet, final, free, last, moving, ground, wishes=(), count=None):
    """One stretch of running. The same tracks as planned walking gives, and the wishes that could not be met."""
    import numpy as np
    from motion_keys_solve import SIDES as LEGS, apply, body
    way = Way(rows, yaws, moving)
    run = Run(scene, way, feet, final, free, last, ground, wishes, count)
    height, (aside, tip), sweep, a = run.bounce(), run.sway(), run.sweep(), np.radians(way.faces)
    low = way.track[:, 1]-(.03+.004*way.speed)*run.fast
    p = np.stack((way.track[:, 0]+aside*np.cos(a), low+height, way.track[:, 2]-aside*np.sin(a)), axis=1)
    lean = np.clip(.35*np.minimum(way.speed, 8.)*run.fast+1.5*way.push*way.along, -10., 12.)
    goal, yaw = scene.goal[run.first:run.first+run.end+1], way.faces+sweep
    pitch, roll = goal[:, 1]+lean, goal[:, 2]+tip+np.clip(way.bank, -28., 28.)
    turned = body(yaw, pitch, roll)
    tracks, short = run.stand({s: p+apply(turned, scene.rest[LEGS[s]["leg"][0]]) for s in SIDES})
    drop = np.clip(short, 0., .09)
    drop = np.array([drop[max(0, t-2):t+3].max() for t in range(run.end+1)])
    p[:, 1] -= np.convolve(np.pad(drop, 2, mode="edge"), [.1, .2, .4, .2, .1], mode="valid")
    _swing(way, run.stances, tracks, p, moving, run.end)
    run.meet(tracks, p)
    return dict(pelvis=p, heading=yaw, pitch=pitch, roll=roll, feet=tracks, twist=-1.6*sweep, lowered=np.zeros(run.end+1), deepest=float(short.max()),
                lean=lean, falls=run.falls, lifts=run.lifts, flown=[(run.first+a, run.first+b) for a, b in run.flights], speed=way.speed, push=way.push,
                distance=way.distance, fast=run.fast), run.unmet


def _low(tracks, s, land, lift):
    """How high the foot is where it comes down, or where it left if it does not come down any more."""
    return float(tracks[s][land if land is not None else lift if lift is not None else 0][1])


def _swing(way, stances, tracks, p, moving, end):
    """The free leg: the heel is drawn up behind, passes under the hips and reaches ahead, all seen from the hips."""
    import numpy as np
    from scipy.interpolate import CubicSpline, PchipInterpolator
    a = np.radians(way.faces)
    ahead, left = np.stack((np.sin(a), np.cos(a)), 1), np.stack((np.cos(a), -np.sin(a)), 1)

    def seen(row, t):
        gap = row[[0, 2]]-p[t][[0, 2]]
        return np.array([gap @ ahead[t], row[1], gap @ left[t]])
    for s, rows in stances.items():
        sign = SIDES[s]
        spans = [(one.get("lift"), two["land"], one, two) for one, two in zip(rows, rows[1:])]
        if rows and "lift" in rows[-1] and rows[-1]["lift"] < end:
            spans.append((rows[-1]["lift"], None, rows[-1], None))
        if moving[0] and (not rows or rows[0]["land"] > 0):
            spans.insert(0, (None, rows[0]["land"] if rows else None, None, rows[0] if rows else None))
        for lift, land, one, two in spans:
            # A leg that is on its way at the edge of the stretch has begun before it, or lands after it. In a short one it may do both.
            middle = end//2 if lift is None and land is None else lift if land is None else land if lift is None else (lift+land)//2
            v = float(way.speed[min(end, max(0, middle))])
            step, stand = FPS/np.interp(v, SPEEDS, CADENCE), FPS*np.interp(v, SPEEDS, GROUND)
            whole = max(6., 2*step-stand)
            begin, finish = (middle-whole/2, middle+whole/2) if lift is None and land is None else (
                land-whole if lift is None else float(lift), lift+whole if land is None else float(land))
            s_, m = min(1.2, max(0., (v-2.)/5.)), min(1., max(.4, .25+.2*v))
            # Who comes up from the floor has no room yet to draw the heel up.
            m *= min(1., max(.3, (float(p[min(end, max(0, middle)), 1])-_low(tracks, s, land, lift)-.45)/.45))
            low = tracks[s][land][1] if land is not None else tracks[s][lift][1] if lift is not None else 0.
            start = seen(tracks[s][lift], lift) if lift is not None else np.array([-.6*v*stand/FPS, low+.02, sign*NARROW])
            goal = seen(tracks[s][land], land) if land is not None else np.array([.4*v*stand/FPS, low, sign*NARROW])
            turn = [tracks[s][lift][4] if lift is not None else 60., 84.*m+14.*s_, 74.*m, 16., -8., tracks[s][land][4] if land is not None else -8.]
            u = np.array([0., .24, .5, .78, .93, 1.])
            back, front = min(start[0], -.12)*(1.+.06*m)-.05*m, max(goal[0], .1)
            fore = [start[0], back, -.06, .72*front+.10*m+.05*s_, front+.07*m+.03*s_, goal[0]]
            rise = [start[1], low+(.24+.18*s_)*m, low+(.31+.12*s_)*m, low+(.17+.10*s_)*m, low+(.06+.035*s_)*m, goal[1]]
            rate = v/FPS*(finish-begin)
            wide = [start[2], .5*(start[2]+goal[2])+sign*.02, goal[2]]
            ways = (CubicSpline(u, fore, bc_type=((1, -.9*rate if lift is not None else -.7*rate), (1, -.55*rate))), PchipInterpolator(u, rise), PchipInterpolator([0., .5, 1.], wide), PchipInterpolator(u, turn))
            for t in range(0 if lift is None else lift+1, min(end+1, land if land is not None else end+1)):
                x = min(1., max(0., (t-begin)/(finish-begin)))
                forth, up, aside, degrees = (float(f(x)) for f in ways)
                # No farther than the leg is long, however fast the way is.
                most = math.sqrt(max(.04, .9**2-max(0., float(p[t, 1])-up-.12)**2))
                spot = p[t][[0, 2]]+min(most, max(-most, forth))*ahead[t]+aside*left[t]
                heading = [r["yaw"] for r in (one, two) if r is not None]
                facing = heading[0]+(heading[-1]-heading[0])*x if len(heading) > 1 else way.faces[t]+4*sign
                tracks[s][t] = spot[0], up, spot[1], facing, degrees


def arms(side, share, speed):
    """The hand of a runner, seen from the pelvis: share 1 in front, -1 behind. The elbow keeps its angle and the shoulder swings."""
    size = min(1., .35+speed/6.)
    front, back = (.17-.02*size, .22+.16*size, .22+.12*size), (.25+.02*size, .12+.02*size, .10-.20*size)
    x = .5+.5*share
    return [round(SIDES[side]*(back[0]+(front[0]-back[0])*x), 3), *(round(b+(f-b)*x, 3) for f, b in zip(front[1:], back[1:]))]
