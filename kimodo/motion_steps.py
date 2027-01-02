"""Footsteps between two key poses that say move=walk or move=turn. The caller plans the journey, not each foot.

A journey becomes one gait: pelvis, heading and both feet for every frame, planned together, because the legs only reach
when the body, the heels and the landings agree. The lifts and landings are also written out as poses.
"""
import math

import motion_rules as rules

# Longest step, degrees per step, half the distance between the feet when standing and when walking.
STRIDE, SWIVEL, WIDTH, TRACK = .78, 65., .095, .07
SINGLE = .6                                    # A single step starts and ends at rest.
# Frames: speeding up or slowing down, longest swing, shortest time between two landings, from heel strike to flat.
RAMP, SWING, QUICKEST, FLATTEN = 18, 16, 8, 3
FIRST_ROLL, HEEL_STRIKE, CLOSE = 19., 14., 9.  # degrees at the first lift, ordinary landing and closing landing
LAST_ROLL = 46.                               # a shorter push off when bringing the feet together
SWAY, TRANSFER = .032, .042                  # metres to the loaded side, and before the first step
PULSE = .12                                  # share of forward speed gained and lost between landings
BUILD, BRAKE, SETTLE = 51, 78, 14            # whole ramps, including the slow ends, and rest after the closing step
# Standing to standing, the fifth percentile of time divided by 1.15 + 1.25 seconds per metre
# was 75.955% in 118 recorded clips from 14 sets.
QUICK_WALK = .75955
BEND = 30.                                   # degrees of travel heading between successive heel strikes
# Degrees: toes up at the heel strike, heel up when the toes leave, and the same two for a step backwards.
STRIKE, ROLL, BACK_STRIKE, BACK_ROLL = 18., 54., 26., 16.
LEG, MAX_ROLL = .994, 68.                     # share of the leg a step may use, before the solver starts to bend it
STRAIGHT, STANDS = .998, 12                   # the same for who stands upright before and after the walk, and the frames from the one to the other
# Metres, for a foot that lies flat: the toe joint above the floor and ahead of the ankle, the heel behind it, the ankle.
TOE_UP, TOE_AHEAD, HEEL, ANKLE = .0204, .1323, .055, .071
# Metres the body gives up in steps that need no second thought. Deeper ones are planned again with more steps.
EASY = .06
# Degrees a leg joint may turn in one frame before another plan is worth a look. An ordinary step stays below 25.
WHIP = 32.
# Metres between the middle lines of the two feet below which the shoes would pass through each other, and degrees a
# step on the spot may turn.
APART, PIVOT = .08, 50.
# Who has little time turns on the spot with fewer steps of more degrees.
QUICK_PIVOTS = 70., 95.
# Below this one leg is seen inside the other. Two shins are about this thick.
CROSSED = .035
# Room between two thighs and knees below which the skin of one is seen in the other. They touch in many a step, and then this is a little below 0.
PASSED = -.015
# Frames of a walk that nobody has to hurry for, and of a quick one: some to set off and stop, and some for each metre. The same of a turn on the spot, for each degree.
STROLL, BRISK = (10., 22.), (8., 17.5)
CALM_TURN, QUICK_TURN = (12., .21), (10., .14)
# The body travels, but not on planned steps. Its feet come along.
CARRIED = ("run", "jump", "slide", "fall", "ride")
BOTH = ("left-foot@ground", "right-foot@ground")
SIDES = {"left": 1., "right": -1.}
OTHER = {"left": "right", "right": "left"}


def leaps(args):
    """Frames in which feet are not on their way from step to step: flights, runs, and what the poses call a jump or a slide."""
    poses = args["poses"]
    return [*((row["startFrame"], row["endFrame"]) for row in (*args.get("ballistic", ()), *(g for g in args.get("gait", ()) if g.get("run")))), *args.get("leaps", ()),
            *((a["frame"], b["frame"]) for a, b in zip(poses, poses[1:]) if a.get("move") in ("run", "jump", "fall", "slide", "ride"))]


def _groups(poses, still=(), back=()):
    """Stretches of one journey. A pose that places a foot itself, waits, stands still or turns back ends one and starts the next."""
    start = None
    for i, pose in enumerate(poses):
        if start is not None:
            placed = "leftFoot" in pose or "rightFoot" in pose
            if (placed or pose.get("move") != poses[start]["move"] or i == len(poses)-1 or i in still or i-1 in still
                    or i in back or pose.get("ease") == "hold"):
                yield start, i
                start = None
        if start is None and pose.get("move") in ("walk", "turn") and i < len(poses)-1:
            start = i


def _alone(pose):
    """The only foot that carries, if the pose names exactly one."""
    feet = [s.partition("@")[0][:-5] for s in pose.get("support", ()) if "-foot" in s]
    return feet[0] if len(feet) == 1 else None


def _wrap(degrees):
    return (degrees+180.) % 360.-180.


def _near(foot, yaw):
    """The same foot with its heading counted from the turns the body has made."""
    return dict(foot, yaw=yaw+_wrap(foot["yaw"]-yaw))


def _ahead(way, a, b):
    """1 walking ahead, -1 backwards, about 0 sideways. Turning into the way or out of it still counts as ahead."""
    return max((math.cos(math.radians(way-v)) for v in (a, (a+b)/2, b)), key=lambda c: abs(c)+.05*(c > 0))


def _turns_back(at, yaw, i):
    """Does the body have to stop at pose i? Nobody reverses or changes to side steps in full stride.

    Poses less than a hand's width apart are one place, so a little drift at the turn does not hide it.
    """
    if None in at[i-1:i+2]:
        return False
    far = lambda j: math.dist(at[i][::2], at[j][::2])  # noqa: E731
    if max(far(i-1), far(i+1)) < .1:
        turns = yaw[i]-yaw[i-1], yaw[i+1]-yaw[i]
        if min(map(abs, turns)) > 20 and turns[0]*turns[1] < 0:
            return True

    def other(order):
        """The nearest pose in this direction of time that is another place."""
        for j in order:
            if at[j] is None:
                return None
            if far(j) >= .1:
                return j
    j, k = other(range(i-1, -1, -1)), other(range(i+1, len(at)))
    if j is None or k is None:
        return False
    ways = [(b[0]-a[0], b[2]-a[2]) for a, b in ((at[j], at[i]), (at[i], at[k]))]
    if sum(a*b for a, b in zip(*ways)) < -.5*far(j)*far(k):
        return True
    here, there = (_ahead(math.degrees(math.atan2(*way)), a, b) for way, a, b in zip(ways, (yaw[j], yaw[i]), (yaw[i], yaw[k])))
    return abs(here-there) > .8


def _smooth(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)


def _foot(place, height, yaw, pitch=0., **more):
    """A foot by the point below its ankle when it lies flat. Pitch rolls it over the ball (+) or the heel (-)."""
    return dict(more, place=(float(place[0]), float(place[1])), height=float(height), yaw=float(yaw), pitch=float(pitch))


def _ankle(foot, pitch=None):
    """Where the ankle is on the floor plan and how high the ball is. The toes or the heel stay exactly where they stand."""
    return rolled(foot["place"][0], foot["height"], foot["place"][1], foot["yaw"], foot["pitch"] if pitch is None else pitch)


def rolled(x, height, z, yaw, pitch):
    """The sole under the ankle of a foot that stands flat at x, height, z and then rolls over its ball or heel."""
    roll, turn = math.radians(pitch), math.radians(yaw)
    if roll >= 0:
        ahead, up = TOE_AHEAD*(1-math.cos(roll))+(ANKLE-TOE_UP)*math.sin(roll), TOE_UP*(1-math.cos(roll))
    else:
        ahead, up = ANKLE*math.sin(roll)-HEEL*(1-math.cos(roll)), 0.
    return x+ahead*math.sin(turn), height+up, z+ahead*math.cos(turn)


def _key(foot, pitch=None):
    """The same foot as a key of a pose."""
    pitch = foot["pitch"] if pitch is None else pitch
    key = dict(position=[round(v, 9) for v in _ankle(foot, pitch)], yawDegrees=round(foot["yaw"], 6))
    return dict(key, pitchDegrees=round(pitch, 6)) if pitch else key


def _apart(foot, x, z):
    return math.hypot(foot["place"][0]-x, foot["place"][1]-z)


class _Path:
    """The way of the body: place and heading by progress, and progress by frame, at rest at both ends."""

    def __init__(self, rows, yaws):
        import numpy as np
        self.frames = np.array([p["frame"] for p in rows])
        self.at, self.yaw = np.array([p["pelvis"]["position"] for p in rows], float), np.array(yaws, float)
        # How high the pelvis was written, without what the engine has added for who stands upright.
        self.written = self.at[:, 1]-[p.get("lifted", 0.) for p in rows]
        way = np.diff(self.at[:, [0, 2]], axis=0)
        self.far, self.turned = np.hypot(*way.T), np.abs(np.diff(self.yaw))
        self.distance = float(self.far.sum())
        self.axes = None
        if rules.rule() >= 11 and len(rows) > 2 and self.yaw[0] % 90:
            # Straight travel and quarter turns of the coordinate system can keep the
            # original interpolation, including its rounding at the ends.
            x, z = way[self.far.argmax()]
            if np.max(np.abs(x*way[:, 1]-z*way[:, 0])) > 1e-10:
                yaw = math.radians(self.yaw[0])
                c, s = math.cos(yaw), math.sin(yaw)
                self.axes = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        span, ease = int(self.frames[-1]-self.frames[0]), rows[0].get("ease", "smooth")
        self.wait = int(.6*(self.frames[1]-self.frames[0])) if ease == "hold" else 0
        ramp = min(RAMP, .45*(span-self.wait))
        self.up = min(ramp, 4.) if ease in ("linear", "decelerate") else ramp
        self.down = min(ramp, 4.) if ease in ("linear", "accelerate") else ramp
        self.heading = math.degrees(math.atan2(*(self.at[-1]-self.at[0])[[0, 2]]))
        if self.distance < .1:
            self.along = 0.
        elif len(rows) == 2:
            self.along = _ahead(self.heading, *self.yaw)
        else:
            facing = np.radians((self.yaw[1:]+self.yaw[:-1])/2)
            self.along = float((way[:, 0]*np.sin(facing)+way[:, 1]*np.cos(facing)).sum()/self.distance)
        # Faster walking is done with longer and quicker steps alike. Backwards they are shorter.
        self.forward = self.along > .7 and rows[0].get("move") == "walk" and ease == "smooth"
        self.placed = any(s+"Foot" in row for row in rows for s in SIDES)
        self.changing = np.ptp(self.written) > .04
        self.checked = any(_alone(row) for row in rows[1:-1])
        # A few centimetres of settling still belong to the arrival.
        way = np.r_[0., self.far.cumsum()]
        self.depart = self.frames[max(0, np.searchsorted(way, .06)-1)]
        self.arrive = self.frames[np.searchsorted(way, self.distance-.06)]
        speed = 15*self.distance*(1/max(1., span-self.wait-(self.up+self.down)/2)+1/max(1., span-self.wait))
        if len(rows) > 2 and self.distance >= .1:
            # Every stretch has its own pace.
            spans = np.diff(self.frames)-np.eye(len(rows)-1)[0]*self.wait
            speed = speed*(self.far/spans)/(self.distance/spans.sum())
        self.step = np.clip(.62*np.sqrt(speed), .34, .76)*(.68+.32*max(0., self.along))
        self.effort = self._effort(self.far/self.step, self.turned/SWIVEL)

    @staticmethod
    def _effort(walk, turn):
        import numpy as np
        return np.maximum(walk, turn)+.35*np.minimum(walk, turn)

    def steps(self, n):
        """Fix the number of steps, then lay out the way and the clock."""
        import numpy as np
        from scipy.interpolate import PchipInterpolator
        node = np.concatenate(([0.], np.cumsum(np.maximum(self.effort, 1e-6))))
        node = node/node[-1]
        if len(node) == 2:
            self.where, self.faces = (lambda q: self.at[0]+q*(self.at[1]-self.at[0])), self._facing(n)
            self.height = lambda q: self.written[0]+q*(self.written[1]-self.written[0])
            self.mark, self.longest = (lambda share: share), self.distance/n
        else:
            # The body rounds its corners, so the feet follow the curve and not the corner points.
            # PCHIP limits the slope of each coordinate separately. Interpolate in the
            # initial facing so rotating a route preserves its clearance at corners.
            faces = PchipInterpolator(node, self.yaw)
            if self.axes is not None:
                origin = self.at[0]*[1., 0., 1.]
                local = PchipInterpolator(node, (self.at-origin) @ self.axes)

                def where(q):
                    return local(q) @ self.axes.T+origin
            else:
                where = PchipInterpolator(node, self.at)
            height = PchipInterpolator(node, self.written)
            self.where, self.faces = (lambda q: where(min(1., q))), (lambda q: float(faces(min(1., q))))
            self.height = lambda q: float(height(min(1., q)))
            # Progress does not run evenly along the curve. The steps do, so each takes the same share of the real way.
            q = np.linspace(0., 1., 40*len(node)+1)
            far = np.hypot(*np.diff(where(q)[:, [0, 2]], axis=0).T)
            done = np.r_[0., np.cumsum(self._effort(far/np.interp((q[1:]+q[:-1])/2, (node[1:]+node[:-1])/2, np.broadcast_to(
                self.step, len(node)-1)), np.abs(np.diff(faces(q)))/SWIVEL)+1e-9)]
            self.mark = lambda share: float(np.interp(share*done[-1], done, q))
            way = np.r_[0., np.cumsum(far)]
            self.longest = float(np.diff(np.interp(np.linspace(0., done[-1], n+1), done, way)).max())
        self.q = self._clock(np.diff(self.frames).astype(float), np.diff(node))

    def _facing(self, n):
        """People turn into their way and then walk, or walk and turn at the end. They do not drift sideways."""
        first, change = self.yaw[0], self.yaw[1]-self.yaw[0]
        before, after = _wrap(self.heading-self.yaw[0]), _wrap(self.heading-self.yaw[1])

        def share(degrees):
            return (math.ceil(abs(degrees)/50.)+.5)/n
        if 25 <= abs(change) <= 270 and self.distance >= .8:
            if abs(after) < 35 and share(change) < .85:
                return lambda q: first+change*_smooth(q/share(change))
            if abs(before) < 35 and share(change) < .85:
                return lambda q: first+change*(1-_smooth((1-q)/share(change)))
            if 0 < before/change < 1 and max(abs(before), abs(after)) < 120 and share(before)+share(after) < 1.1:
                fit = max(1., share(before)+share(after))
                return lambda q: (first+before*_smooth(q/share(before)*fit)
                                  + (change-before)*(1-_smooth((1-q)/share(after)*fit)))
        return lambda q: first+change*q

    def _clock(self, spans, shares, ramps=None, *, steady=False):
        """Progress per frame. Every stretch speeds up, keeps its pace and slows down again."""
        import numpy as np
        spans[0] -= self.wait
        last = len(spans)-1
        ends = [(min(self.up, .6*h) if k == 0 else 0., min(self.down, .6*h) if k == last else 0.) if last else
                (self.up, self.down) for k, h in enumerate(spans)]
        if ramps is not None:
            ends[0] = ramps[0], ends[0][1]
            ends[-1] = ends[-1][0], ramps[1]
        pace = np.array([s/max(1., h-(a+b)/2) for s, h, (a, b) in zip(shares, spans, ends)])
        speed = np.concatenate(([0.], np.minimum((pace[1:]+pace[:-1])/2, 1.5*np.minimum(pace[1:], pace[:-1])), [0.]))
        q, done = [np.zeros(self.wait+1)], 0.

        def grown(x, width):
            if steady:
                return width*x*x/2
            return width*(x**3-x**4/2)
        for k, (h, share) in enumerate(zip(spans, shares)):
            up, down, a, b = ends[k][0] or min(10., .3*h), ends[k][1] or min(10., .3*h), speed[k], speed[k+1]
            cruise, t = (share-a*up/2-b*down/2)/(h-(up+down)/2), np.arange(1., h+1)
            if cruise < .2*share/h:
                # Too little way for these speeds: a plain curve between them.
                u, a, b = t/h, min(a*h, 3*share), min(b*h, 3*share)
                part = share*u*u*(3-2*u)+a*u*(1-u)**2-b*u*u*(1-u)
            else:
                x, y = np.clip(t/up, 0., 1.), np.clip((h-t)/down, 0., 1.)
                part = (cruise*t+(a-cruise)*(np.minimum(t, up)-grown(x, up))
                        + (b-cruise)*(down/2-np.minimum(h-t, down)+grown(y, down)))
            q.append(done+part)
            done += share
        q = np.maximum.accumulate(np.clip(np.concatenate(q), 0., 1.))
        q[-1] = 1.
        return q

    def when(self, q):
        """First frame, counted from the start, at which the body has come this far."""
        import numpy as np
        return int(np.searchsorted(self.q, q-1e-9))


def _order(path, feet, free, last, more=0, flip=False, pivot=PIVOT):
    """Number of steps, and every landing as side, progress of its place and progress of the body at that moment.

    more asks for extra steps and flip for the other foot first. None if this journey cannot begin or end that way.
    """
    def ahead(side):
        here, way = path.at[0], path.at[-1]-path.at[0]
        x, z = feet[side]["place"]
        return ((x-here[0])*way[0]+(z-here[2])*way[2])/path.distance
    if path.distance >= .1 and abs(path.along) < .5:
        # Sideways: the near foot opens, the other closes. Legs do not cross.
        if flip:
            return None
        n = max(1, math.ceil(max(path.distance/.45, path.turned.sum()/SWIVEL)-.15)+more)
        path.steps(n)
        lead = "left" if math.sin(math.radians(path.heading-path.yaw.mean())) > 0 else "right"
        order = [lead, OTHER[lead]]*n
        if last and order[-1] != last:
            order.pop()
        if free == lead:
            # It carries the body alone, so the other foot comes down beside it first.
            return n, [(OTHER[lead], 0., path.mark(1/(2*n+1)))]+[
                (s, path.mark((k//2+1)/n), path.mark((k+2)/(2*n+1))) for k, s in enumerate(order)]
        return n, [(s, path.mark((k//2+1)/n), path.mark((k+1)/(2*n))) for k, s in enumerate(order)]
    n = max(1, math.ceil(float(path.effort.sum() if path.distance >= .1 else path.turned.sum()/pivot)-.3))
    path.steps(n)
    while path.longest > (SINGLE if n == 1 else STRIDE):
        n += 1
        path.steps(n)
    n = max(1, n+more)
    path.steps(n)
    if free:
        first = OTHER[free]
    elif path.distance >= .1:
        # The foot behind goes first. From a stand it is the one on the inside of the turn.
        first = "left" if path.faces(1./n)-path.faces(0.) > 12 else "right"
        off, left, change = _wrap(path.heading-path.yaw[0]), _wrap(path.heading-path.yaw[-1]), path.yaw[-1]-path.yaw[0]
        if abs(off) > 45 and abs(change) > 25 and (abs(left) < abs(off)-20 or off*change > 0 and abs(off) < 135):
            # Who turns into a new way opens with the foot on that side. The other one would have to cross over.
            first = "left" if change > 0 else "right"
        elif abs(ahead("left")-ahead("right")) > .03:
            first = min(SIDES, key=ahead)
    else:
        first = "left" if path.yaw[-1] > path.yaw[0] else "right"
    if flip:
        if free or path.distance >= .1 and abs(ahead("left")-ahead("right")) > .12:
            return None
        first = OTHER[first]
    if last and (first if n % 2 else OTHER[first]) != last:
        # Arrive on the foot that the next pose stands on.
        if flip or more:
            return None
        if free or path.distance >= .1 and abs(ahead("left")-ahead("right")) > .12:
            n += 1
        else:
            first = OTHER[first]
    order = [first if k % 2 == 0 else OTHER[first] for k in range(n if last else n+1)]
    return n, [(s, path.mark(min(1., (k+1)/n)), path.mark(min(1., (k+.5)/n))) for k, s in enumerate(order)]


def _leaving(ahead):
    """Degrees a foot has rolled when it leaves: up on its toes, or backwards off its heel."""
    return ROLL*ahead+14.*(1-ahead) if ahead >= 0 else BACK_ROLL*ahead+14.*(1+ahead)


def _spacing(path, falls):
    """Short steps at either end, full steps in between. Distances are in reference body size."""
    span = path.frames[-1]-path.frames[0]
    speed = 30*path.distance/max(span*.65, span-35)
    step = min(.68, max(.45, .61*(speed/1.05)**.3))
    n = max(2, round(path.distance/step+.12), math.ceil(path.distance/.65))
    if n < 3 or n >= len(falls):
        return None
    edge = min(.5, max(.45, (path.distance-(n-2)*.67)/2))
    middle = (path.distance-2*edge)/(n-2)
    if not .36 <= middle <= .7:
        return None
    path.steps(n)
    places = [path.mark((edge+i*middle)/path.distance) for i in range(n-1)]+[1., 1.]
    return n, [(falls[i % 2][0], q, (prev+q)/2) for i, (prev, q) in enumerate(zip([0., *places], places))]


def _checked(path, wishes):
    """Consecutive poses on the same foot can describe a single long support."""
    from itertools import groupby
    groups = [(s, [f for f, _ in rows]) for s, rows in groupby(wishes, key=lambda pair: pair[1])]
    n = len(groups)
    if n < 2 or n == len(wishes) or path.distance/n > STRIDE:
        return None
    path.steps(n)
    falls = []
    for i, (side, frames) in enumerate(groups):
        # Land just after the last check on the other foot.
        place = path.mark((i+1)/n)
        falls.append((OTHER[side], place, path.q[frames[-1]+1]))
    return n, [*falls, (groups[-1][0], 1., 1.)]


def _gait(scene, path, feet, final, free, last, ground, wishes=(), count=None):
    """The plainest plan whose legs reach and that stands on the wished feet. wishes are frames, counted from the start, and sides.
    count is how many footfalls it has to have."""
    import numpy as np
    from motion_keys_solve import MAX_DROP
    best = None
    # "Three steps and stop" means three steps, and then the feet come together. Where the count has room for that too, it stays exact.
    closes = rules.rule() >= 63 and (count or 0) > 1 and not last and path.distance >= .1
    check_holds = rules.rule() >= 6 and any(c["joint"].endswith("-foot") for c in scene.args.get("contacts", ()))
    tries = [(PIVOT, more, flip) for more in (range(3) if count is None else sorted(range(-4, 13), key=abs)) for flip in (False, True)]
    if path.distance < .1:
        tries += [(pivot, 0, flip) for pivot in QUICK_PIVOTS for flip in (False, True)]
    elif rules.rule() >= 6 and count is None and abs(path.along) >= .5:
        tries += [(PIVOT, -1, flip) for flip in (False, True)]
    for pivot, more, flip in tries:
        hurried = best is not None and best[0][1]
        shorter = more < 0 and (count is None or hurried and rules.rule() >= 6)
        if best and hurried != (pivot > PIVOT or shorter):
            continue
        order = _order(path, feet, free, last, more, flip, pivot)
        if order is None or count is not None and best and abs(len(order[1])-count) > max(best[1][5], closes and len(order[1]) == count+1):
            continue
        if shorter and (path.longest > (SINGLE if order[0] == 1 else STRIDE) or path.turned.sum() > order[0]*SWIVEL):
            continue
        tracks, swings, hurry = _plan(scene, path, feet, final, free, last, ground, *order)
        steps = [row for row in swings if "rest" not in row]
        unmet = []
        for frame, side in wishes:
            on = [row["side"] for row in steps if row["land"]["land"] <= frame]
            if (on[-1] if on else OTHER[steps[0]["side"]] if steps else side) != side:
                unmet.append(frame)
        whip, room, tracks["skin"] = _legs(scene, path, tracks)
        deep, whip, tight = max(0., tracks["deepest"]-EASY), max(0., whip-WHIP), max(0., APART-room)
        if shorter and (hurry or deep or whip or tight or unmet or tracks["skin"] < PASSED):
            continue
        if pivot > PIVOT and (hurry or len(steps) < 3 and abs(path.yaw[-1]-path.yaw[0]) > 100):
            # Bigger steps have to help. Two of them turn a quarter, beyond that the legs cross.
            continue
        # A little deeper looks better than a leg that whips around or a foot inside the other.
        off = 0 if count is None else abs(len(steps)-count)
        # The same number with a leg that has to overreach is worse than one more step.
        reaches = off+1.5 if closes and (whip or tracks["deepest"] > 1.5*MAX_DROP or path.longest > STRIDE) else off
        # Try the other foot first if it keeps all the contacts on an equally good set of steps.
        clash = check_holds and any(_held(scene.args, tracks, s, path.frames[0], path.frames[-1]) for s in SIDES)
        if shorter and clash:
            continue
        cost = (reaches, bool(hurry), round(max(0., tracks["deepest"]-MAX_DROP), 2), math.ceil(whip/5)+math.ceil(tight/.015), round(deep, 2),
                len(unmet), more, clash, flip)
        if best is None or cost < best[0]:
            best = cost, (tracks, swings, hurry, unmet, room, off), order
        if not (off or hurry or deep or whip or tight or unmet or clash):
            break
    tracks, swings, hurry, unmet, room, _ = best[1]
    # Keep written footprints and counts. A check may limit a particular
    # landing without ruling out the rhythm of the rest of the walk.
    if (rules.rule() >= 64 and path.forward and not (free or last or hurry)
            and path.distance > SINGLE
            and not (len(path.frames) == 2 and path.turned.sum() >= SWIVEL and tracks["skin"] < PASSED)
            and len(swings) >= 3):
        options = [] if unmet else [best[2]]
        if not (count or path.placed or check_holds) and (wishes or not path.changing):
            extra = _checked(path, wishes) if wishes else _spacing(path, best[2][1])
            if extra:
                options.insert(0, extra)
        for order in options:
            revised, steps, rushed = _plan(scene, path, feet, final, free, last, ground, *order, walking=True)
            if rushed or any(step["land"]["land"]-step["leave"]["lift"] < 6 for step in steps):
                continue
            # Measure the bend at each weight transfer, without the alternating
            # hip twist. The same clock drives the whole stretch between rests.
            headings = [path.yaw[0], *(path.faces(path.q[s["land"]["land"]]) for s in steps), path.yaw[-1]]
            if np.abs(np.diff(headings)).max() > BEND+1e-6:
                continue
            if check_holds and any(_held(scene.args, revised, s, path.frames[0], path.frames[-1]) for s in SIDES):
                continue
            if any(any(row["side"] == side and row["leave"]["lift"] < frame < row["land"]["land"]
                       for row in steps) for frame, side in wishes):
                continue
            whip, gap, revised["skin"] = _legs(scene, path, revised)
            # A planted foot fixes the bend plane more tightly than the
            # leg estimate above. Leave room for the final knee extension.
            clearance = 0. if path.placed else PASSED
            if (whip <= WHIP and gap >= min(room, APART)-1e-6
                    and np.abs(np.diff(revised["pelvis"][:, 1], 2)).max() < .012
                    # Extension fits both ankles exactly. Leave impossible footprints
                    # to the capped solver, which reports the missing reach.
                    and revised["skin"] >= clearance and revised["deepest"] <= min(MAX_DROP, max(EASY, tracks["deepest"]))):
                revised["walking"] = True
                return revised, steps, None, [], gap
    return tracks, swings, hurry, unmet, room


def _lines(track):
    """Twelve points on the middle line of a foot, from heel to toe tip, for every row of x, height, z, yaw and pitch."""
    import numpy as np
    x, low, z, yaw, roll = np.asarray(track, float).T
    along, turn = np.linspace(-HEEL, TOE_AHEAD+.066, 12), np.radians(yaw)
    # A rolling foot stays on its toes or on its heel, so only its other end rises.
    rise = np.maximum(0., np.where(roll[:, None] > 0, TOE_AHEAD-along, along+HEEL)*np.sin(np.radians(np.abs(roll)))[:, None])
    return np.stack((x[:, None]+along*np.sin(turn)[:, None], low[:, None]+rise, z[:, None]+along*np.cos(turn)[:, None]), axis=-1)


def _gap(one, other):
    """Least distance between the middle lines of two feet in every frame."""
    import numpy as np
    return np.linalg.norm(_lines(one)[:, :, None]-_lines(other)[:, None], axis=-1).min(axis=(1, 2))


def _aside(foot, others, facing):
    """A landing that keeps clear of where the other foot stands, as little further out as that takes."""
    import numpy as np
    row = lambda f: [f["place"][0], f["height"], f["place"][1], f["yaw"], 0.]  # noqa: E731
    sign, a, best = SIDES[foot["side"]], math.radians(facing), None
    for out in np.arange(0., .13, .01):
        moved = dict(foot, place=(foot["place"][0]+sign*out*math.cos(a), foot["place"][1]-sign*out*math.sin(a)))
        room = min((float(_gap([row(moved)], [row(o)])[0]) for o in others), default=1.)
        if best is None or room > best[0]+.004:
            best = room, moved
        if room >= APART+.02:
            break
    return best[1]


def _around(swings, feet):
    """A foot that swings past the standing one goes around it, as little as that takes."""
    import numpy as np
    for row in swings:
        side, a, b = row["side"], row["leave"]["lift"], row["land"]["land"]
        if b < a+4:
            continue
        mine, other = feet[side][a:b+1], feet[OTHER[side]][a:b+1]
        room = float(_gap(mine, other).min())
        if room >= APART:
            continue
        way = (mine[-1]-mine[0])[[0, 2]]
        if np.hypot(*way) < .05:
            way = np.array([math.cos(math.radians(mine[0, 3])), -math.sin(math.radians(mine[0, 3]))])[::-1]*[1., -1.]
        out, u = np.array([-way[1], way[0]])/np.hypot(*way), np.linspace(0., 1., b-a+1)
        # The arc may be widest early, in the middle or late in the swing. It starts and ends without a jerk.
        bumps = [np.sin(np.pi*u**skew)**1.5 for skew in (1., .7, 1.4)]
        best = room, 0.*u
        for far in np.arange(.02, .23, .02):
            for bump in bumps:
                for size in (far, -far):
                    tried = mine.copy()
                    tried[:, [0, 2]] += (size*bump)[:, None]*out
                    now = float(_gap(tried, other).min())
                    if now > best[0]+.004:
                        best = now, size*bump
            if best[0] >= APART:
                break
        mine[:, [0, 2]] += best[1][:, None]*out


def _legs(scene, path, tracks):
    """Most degrees that a hip, knee or ankle turns from one frame to the next, the least room between the middle lines of the lower legs, and that between
    the skin of thighs and knees."""
    import numpy as np
    from motion_keys_solve import SIDES as LEGS, angles, apply, body, foot_height, inv
    span = slice(int(path.frames[0]), int(path.frames[0])+len(tracks["pelvis"]))
    pelvis, local, most, shins, limbs = body(tracks["heading"], *scene.goal[span, 1:].T), scene.base_r[span], 0., [], []
    down, thick = np.linspace(.35, 1., 9)[:, None], np.r_[.075-.02*np.linspace(.35, 1., 9), .055-.017*np.linspace(.1, 1., 9)]
    for side, track in tracks["feet"].items():
        foot, target = body(track[:, 3], track[:, 4]), track[:, :3].copy()
        target[:, 1] += foot_height(foot, track[:, 4])
        limb = scene.limb_leg(side, local, pelvis, tracks["pelvis"])
        top, mid, ankle, _ = limb.solve(target, np.zeros(len(track)), 1.)
        most = max(most, *(float(angles(r).max()) for r in (inv(pelvis) @ top, inv(top) @ mid, inv(mid) @ foot)))
        knee = limb.origin+apply(top, scene.rest[LEGS[side]["leg"][1]])
        shins.append(knee[:, None]+(ankle-knee)[:, None]*np.linspace(0., 1., 12)[:, None])
        limbs.append(np.concatenate((limb.origin[:, None]+(knee-limb.origin)[:, None]*down, knee[:, None]+(ankle-knee)[:, None]*np.linspace(.1, 1., 9)[:, None]), axis=1))
    room = float(np.linalg.norm(shins[0][:, :, None]-shins[1][:, None], axis=-1).min())
    skin = np.linalg.norm(limbs[0][:, :, None]-limbs[1][:, None], axis=-1)-thick[:, None]-thick
    return most, min(room, float(_gap(tracks["feet"]["left"], tracks["feet"]["right"]).min())), float(skin.min())


def _plan(scene, path, feet, final, free, last, ground, n, falls, *, walking=False):
    """One journey on these steps: its tracks, its swings, and the number of steps and the frames they need if there are too few."""
    import numpy as np
    path.steps(n)
    end, wait = len(path.q)-1, path.wait
    where = np.array([path.where(q) for q in path.q])
    going = np.gradient(where[:, [0, 2]], axis=0)

    def towards(frame, facing):
        """1 walking ahead, -1 backwards, 0 sideways or on the spot, as a foot with this heading sees it."""
        x, z = going[min(end, frame)]
        size, a = math.hypot(x, z), math.radians(facing)
        return (x*math.sin(a)+z*math.cos(a))/max(size, .006)

    def target(side, q, before):
        (x, _, z), facing = path.where(q), path.faces(q)
        wide = SIDES[side]*(WIDTH-(WIDTH-TRACK)*min(1., abs(towards(path.when(q), facing))))
        if walking and path.placed and path.along < .98:
            # Coming out of a planted stance at an angle, the swinging
            # thigh cuts inside the stance knee. Open the free landings.
            wide += SIDES[side]*.045
        elif walking and not path.placed and path.turned.sum() > 15:
            # Give the inside knee room as the other thigh crosses the bend.
            wide += SIDES[side]*.06*min(1., path.turned.sum()/90.)
        # In a turn the inner foot opens further and the outer one does not come all the way round, or their toes meet.
        turn = facing-path.faces(before)
        facing += math.copysign(min(17., .6*max(0., abs(turn)-20)), turn*SIDES[side])*SIDES[side]
        a = math.radians(facing)
        return _foot((x+wide*math.cos(a), z-wide*math.sin(a)), ground, facing+5*SIDES[side])
    # The distance and number of strides are fixed. Lengthening the ramps
    # unconditionally would squeeze all the middle swings into too few frames.
    clock = path.q
    short = walking and len(path.frames) == 2 and n == 2 and end <= 60
    if walking and len(path.frames) > 2 and not path.changing and not path.checked:
        # A waypoint fixes the time on each side of it. Spend only the
        # spare time of the first and last stretches on starting and stopping.
        spans = np.diff(path.frames).astype(float)
        shares = np.diff(clock[path.frames-path.frames[0]])
        spare = 2*(spans-np.maximum(14.5*n*shares, 21.2*path.far))
        ramps = tuple(min(spans[i]*.6, target, max(8., spare[i])) for i, target in ((0, BUILD), (-1, BRAKE)))
        clock = path._clock(spans, shares, ramps)
    elif walking and len(path.frames) == 2:
        # A ramp uses half its frames at cruising speed. Reserve room for
        # the fastest part of the step, including the pulse over the support.
        # A two-step crossing pulses only between the two advancing heels.
        pulse = PULSE/2 if short else PULSE
        cruise = 30*path.distance*(1+pulse)/1.59
        if not short:
            cruise = max(15.5*n, cruise)
        spare = min(end, max(2*min(8., path.up), 2*(end-cruise)))
        if short:
            # There is no full stride at cruising speed between these two steps.
            # Give equal time to accelerating and braking.
            ramps = (spare/2, spare/2)
        else:
            share = min(1., spare/(BUILD+BRAKE))
            ramps = BUILD*share, BRAKE*share
        clock = path._clock(np.array([end], float), [1.], ramps, steady=short)
    lands, marks = [], []
    for k, (_, place, q) in enumerate(falls):
        if walking and len(path.frames) == 2 and q < .999:
            # The heel meets the floor about 30 cm ahead of the body.
            step = (place-q)*2
            lead = .5*step if short else min(.62*step, max(.48*step, .31/path.distance))
            marks.append(place-lead)
            q = max(0., place-lead-.025*step)
        land = int(np.searchsorted(clock, q-1e-9)) if walking else path.when(q)
        if walking and not k:
            land = max(10, land)
        if q > .999 and k:
            # The closing foot comes down as the body arrives, so that both stand when the next pose begins.
            land = min(end, max(min(end-2, lands[-1]+round(.95*max(12, lands[-1]-(lands[-2] if k > 1 else wait)))),
                                lands[-1]+QUICKEST))
            if walking:
                land = min(end-2, max(end-SETTLE, lands[-1]+15))
        lands.append(min(end, max(land, (lands[-1] if lands else wait+1)+2)))
    tight, hurry = int(np.diff([wait, *lands]).min()), None
    if tight < QUICKEST:
        hurry = max(end+4, min(math.ceil(end*QUICKEST*1.4/max(1, tight)), len(falls)*15+8))
    stances, swings = {s: [dict(feet[s], land=0, flat=0, strike=0.)] for s in SIDES}, []
    if tight < 3 or last and end-lands[-1] < 4:
        # No time to step at all. Both feet come along at once, and the note says how long it would take.
        for s in SIDES:
            leave = stances[s][0]
            leave.update(lift=min(wait+1, end-1), over=0, roll=leave["pitch"])
            stances[s].append(dict(final[s], land=end, flat=0, strike=0.))
            swings.append(dict(side=s, leave=leave, land=stances[s][1], rest=True))
        hurry = hurry or len(falls)*15+8
        return _tracks(scene, path, where, stances, swings, not last), swings, hurry and (len(falls), hurry)
    for k, (side, place, _) in enumerate(falls):
        leave, land, since = stances[side][-1], lands[k], lands[k-1] if k else wait
        # Before the first foot leaves, the weight goes over to the other one.
        pace = land-since if k else min(land-since-5, lands[1]-land+1 if len(lands) > 1 else SWING)
        swing = min(SWING, max(4, round(.8*pace) if k else pace))
        if walking:
            if not k:
                swing = max(7, min(swing, 12))
            else:
                swing = min(18, max(min(13, pace-2), pace-4))
                if pace < 14 and path.turned.sum() > SWIVEL:
                    swing = pace-1
        leave.update(lift=max(since+1, leave["land"]+1, land-swing), over=since)
        if free and not k and leave["height"] > ground+.04:
            leave.update(lift=wait+1, roll=leave["pitch"])           # It is in the air already.
        ends = len(falls)-(1 if last else 2)
        foot = dict(final[side]) if k >= ends else target(side, place, falls[k-1][1] if k else 0.)
        if k < ends:
            others = [stances[OTHER[side]][-1]]+([final[OTHER[side]]] if k+1 >= ends else [])
            foot = _aside(dict(foot, side=side), others, path.faces(place))
        ahead = towards(land, foot["yaw"])
        size = min(1., math.dist(path.where(place)[[0, 2]], path.where(falls[k-1][1] if k else 0.)[[0, 2]])/.5)
        flat = max(0, min(FLATTEN, end-land-1)) if not foot["pitch"] else 0
        strike = HEEL_STRIKE if walking else STRIKE
        if walking and k == len(falls)-1:
            # The two feet arrive at the same progress, but the second still
            # travels a full step. Let it land on its heel too.
            size, strike, ahead = 1., CLOSE, path.along
            if flat == 1 and end-land == 2:
                flat = 2
        foot.update(land=land, flat=flat, strike=-size*(strike if ahead > 0 else BACK_STRIKE)*ahead if flat else 0.)
        way = towards(leave["lift"], leave["yaw"])
        # A foot that waits on its toes goes back from there. It would scrape its heel if it rolled down first.
        leave.setdefault("roll", leave["pitch"] if leave["pitch"] > 5 and way < 0 else _leaving(way))
        if walking and not k and not leave["pitch"]:
            leave["roll"] = min(FIRST_ROLL, leave["roll"])
        if walking and k == len(falls)-1:
            leave["roll"] = min(LAST_ROLL, leave["roll"])
        stances[side].append(foot)
        swings.append(dict(side=side, leave=leave, land=foot))
    if last:
        _rest(path, stances, swings, OTHER[last], final, lands[-1], end, towards, ground)
    if walking:
        path.q = clock
        if len(path.frames) == 2 and not hurry:
            # Rounding alternate landings up by a whole frame can put one
            # hip several centimetres farther over its heel than the other.
            # Correct progress at the contacts, keeping the ends at rest.
            knots = [0, *lands[:-1], end]
            error = np.array([0., *marks, 1.])-clock[knots]
            for i, (a, b) in enumerate(zip(knots, knots[1:])):
                u = (clock[a:b]-clock[a])/(clock[b]-clock[a])
                path.q[a:b] += error[i]+(error[i+1]-error[i])*u*u*(3-2*u)
        # Speed up over the new support, slow down going into the next landing.
        # Integrate the pulse from landing to landing. Leave authored knots fixed.
        for a, b in zip(lands, lands[1:-1]):
            if any(a < f-path.frames[0] < b for f in path.frames) or path.height(path.q[a])-ground < .95:
                continue
            phase = np.arange(1, b-a)/(b-a)
            offset = .22*np.pi
            pulse = (np.cos(offset)-np.cos(2*np.pi*phase+offset))/(2*np.pi)
            amount = PULSE*(path.q[b]-path.q[a])
            slope = np.diff(np.r_[0., pulse, 0.])
            faster = slope > 0
            room = 1.595/(30*path.distance)-np.diff(path.q[a:b+1])
            amount = min(amount, max(0., (room[faster]/slope[faster]).min()))
            path.q[a+1:b] += amount*pulse
        where = np.array([path.where(q) for q in path.q])
    return _tracks(scene, path, where, stances, swings, not last, walking=walking), swings, hurry and (len(falls), hurry)


def _rest(path, stances, swings, side, final, since, end, towards, ground):
    """The free foot of a body that stops on the other one stays behind on its toes, as near as it has to be."""
    foot, (x, _, z), facing = stances[side][-1], path.where(1.), path.faces(1.)
    ahead, gap = towards(since, facing), _apart(foot, x, z)
    pitch, limit = (28., .3) if ahead > .3 else (12., .26)
    if final[side].get("asked"):
        goal, land = dict(final[side]), end
    elif foot["height"] > ground+.04:
        return                                                       # It was in the air all the time.
    else:
        pull = min(1., limit/max(gap, 1e-6))
        goal, land = _foot((x+(foot["place"][0]-x)*pull, z+(foot["place"][1]-z)*pull), ground,
                           facing+5*SIDES[side], pitch), min(end, max(since+7, min(end-2, since+SWING)))
        if gap <= limit+.06:
            goal = dict(foot, pitch=pitch)
    if _apart(goal, *foot["place"]) < .03 and abs(goal["height"]-foot["height"]) < .01:
        foot.update(settle=since, settled=goal["pitch"])
        return
    foot.update(lift=min(land-1, max(foot["land"]+1, since+1+min(3, (land-since)//5))), over=since)
    foot["roll"] = _leaving(towards(foot["lift"], foot["yaw"]))
    goal.update(land=land, flat=0, strike=0.)
    stances[side].append(goal)
    swings.append(dict(side=side, leave=foot, land=goal, rest=True))


def _roll(stance, end, *, walking=False):
    """Degrees the foot is rolled in every frame of its stance."""
    import numpy as np
    t = np.arange(stance["land"], stance.get("lift", end)+1.)
    pitch = np.full(len(t), stance["pitch"])
    if stance["flat"]:
        pitch += stance["strike"]*np.clip(1-(t-stance["land"])/stance["flat"], 0., 1.)**1.4
    goal, done = (stance["roll"], stance["lift"]) if "lift" in stance else (stance.get("settled", stance["pitch"]), end)
    start = stance.get("settle", end)
    if "lift" in stance:
        # The heel starts to rise before the other foot lands.
        early = round((.35 if walking else .28)*(done-stance["land"])) if stance["over"] > stance["land"]+6 else 0
        if walking:
            early = min(early, 8)
        start = max(stance["land"]+stance["flat"]+2, stance["over"]-early) if early else done-5
        start = max(stance["land"], min(done-1, start))
    return pitch+(goal-stance["pitch"])*np.clip((t-start)/max(1, done-start), 0., 1.)**(1.45 if walking else 1.7)


def _tracks(scene, path, where, stances, swings, closing, *, walking=False):
    """Lower the pelvis and raise the heels until every leg reaches in every frame. Nobody walks in a deep squat, so a
    leg that needs more than the limit stays short, and the report says so."""
    import numpy as np
    from motion_keys_solve import MAX_DROP, SIDES as LEGS, apply, body, ease, foot_height
    count, first = len(where), int(path.frames[0])
    end, yaw = count-1, np.array([path.faces(q) for q in path.q])
    sway, sweep, low, high = _rhythm(path, swings, end, closing, walking=walking)
    side = np.radians(yaw)
    reach = .9998 if walking else LEG
    full, spare = (reach*sum(float(np.linalg.norm(scene.rest[j])) for j in LEGS["left"]["leg"][1:]))**2, 0.
    gone = 0.                                        # metres that the walk takes back of what stands added
    if np.any(path.written != path.at[:, 1]):
        # Who stands upright has straighter legs than who walks. What the height of the stand has added goes as the walk begins, and comes back where it ends.
        t = np.arange(count)
        fade = min(STANDS, swings[0]["land"]["land"]-2) if walking else STANDS
        stands, added = ease(1.-np.minimum(t/fade, (end-t)/STANDS)), where[:, 1]-[path.height(q) for q in path.q]
        spare, gone = added*stands, added*(1.-stands)
        where = np.stack((where[:, 0], where[:, 1]-gone, where[:, 2]), axis=1)
        full = full*(1.+(STRAIGHT/reach-1.)*stands)**2
    if walking:
        # Vault over the loaded leg, even where the walk starts from a
        # slightly bent stand. Respect the height of a deliberate crouch.
        rise = np.clip(1.011+scene.ground-where[:, 1], 0., .025)
        rise *= ease((where[:, 1]-scene.ground-.95)/.035)
        # The first and last swings join stationary poses at their written height.
        middle = sorted(high)[1:-1]
        for f in middle:
            high[f] = -rise[f]-.001
        low = {f: v-rise[f] for f, v in low.items()}
    p = np.stack((where[:, 0]+sway*np.cos(side), where[:, 1], where[:, 2]-sway*np.sin(side)), axis=1)
    turned = body(yaw+sweep, *scene.goal[first:first+count, 1:].T)
    hips = {s: p+apply(turned, scene.rest[LEGS[s]["leg"][0]]) for s in SIDES}

    def need(s, t, x, low, z, pitch):
        """How far the pelvis has to come down for this leg to reach."""
        flat = (hips[s][t, 0]-x)**2+(hips[s][t, 2]-z)**2
        return hips[s][t, 1]-low-foot_height(body(0.*pitch, pitch), pitch)-np.sqrt(np.maximum(0., (full if np.ndim(full) == 0 else full[t])-flat))

    def standing(s, stance, pitch):
        return need(s, np.arange(stance["land"], stance["land"]+len(pitch)), *np.array([_ankle(stance, v) for v in pitch]).T, pitch)
    rows = [(s, stance, _roll(stance, end, walking=walking)) for s in SIDES for stance in stances[s]]
    asked = np.full(count, -1.)
    for s, stance, pitch in rows:
        # The leg in front decides how low the body has to go.
        front = len(pitch) if "lift" not in stance else max(stance["flat"]+1, 2*len(pitch)//5)
        span = slice(stance["land"], stance["land"]+front)
        asked[span] = np.maximum(asked[span], standing(s, stance, pitch)[:front])
    drop = np.minimum(_bob(asked, low, high, end, walking=walking), MAX_DROP+spare)
    for s, stance, pitch in rows:
        if stance.get("roll", 0.) <= 0 or stance["pitch"] < 0:
            continue
        # What the pelvis does not give, the trailing heel gives.
        since = max(stance["flat"]+1, 2*len(pitch)//5)
        span, part = np.arange(stance["land"]+since, stance["land"]+len(pitch)), pitch[since:]
        if not len(part):
            continue
        for _ in range(int(MAX_ROLL)):
            short = (need(s, span, *np.array([_ankle(stance, v) for v in part]).T, part) > drop[span]+1e-6) & (part < MAX_ROLL)
            if not short.any():
                break
            part[short] += 1.
        pitch[since:] = np.maximum.accumulate(part)
    feet = {s: _swung(swings, s, [(stance, pitch) for side, stance, pitch in rows if side == s], count,
                      walking=walking) for s in SIDES}
    _around(swings, feet)
    for s, track in feet.items():
        needed = need(s, np.arange(count), *track[:, :3].T, track[:, 4])
        if walking:
            for row in swings[:-1]:
                land = row["land"]["land"]
                if row["side"] == s and land-row["leave"]["lift"] >= 10:
                    # Clearance is fitted to the knee below. Don't let the
                    # heel pull the body down before it touches.
                    needed[land-3:land] -= .012
        asked = np.maximum(asked, needed)
    drop = _bob(asked, low, high, end, walking=walking)
    if walking:
        # Fit the low point to the heel just touching, not to a fixed
        # crouch. As the sole flattens the knee takes the load.
        from scipy.interpolate import PchipInterpolator
        keys = {0: drop[0], end: drop[-1], **high}
        for row, f in zip(swings, sorted(low)):
            land = row["land"]["land"]
            # Even a short stride loads the knee. Keep about 2 cm below the
            # vault (recorded hip excursion 3.3 cm, middle 80% 1.9 to 5.4 cm).
            keys[f] = max(asked[land]+.0025, low[f]-.010, .022-rise[f])
        frames = sorted(keys)
        curve = PchipInterpolator(frames, [keys[f] for f in frames])(np.arange(count))
        for f in low:
            # Give under load, then rise promptly over the planted foot.
            stop = next(k for k in frames if k > f)
            curve[f:stop] -= .004*np.sin(np.pi*np.arange(stop-f)/(stop-f))**2
        drop = np.maximum(asked, np.convolve(np.pad(curve, 2, mode="edge"), [.1, .22, .36, .22, .1], mode="valid"))
        # Spread a tight reach across neighbouring frames, keeping every
        # ankle within reach and limiting vertical acceleration.
        for k in range(1, 8):
            cost = .0018*k*k
            drop[k:] = np.maximum(drop[k:], asked[:-k]-cost)
            drop[:-k] = np.maximum(drop[:-k], asked[k:]-cost)
        for _ in range(24):
            drop[1:-1] = np.maximum(drop[1:-1], .5*(drop[:-2]+drop[2:])-.0018)
        # A steep valley in the height curve may need a gentler approach.
        for _ in range(6):
            if np.max(abs(np.diff(drop, 2))) < .006:
                break
            drop[1:-1] = np.maximum(asked[1:-1], drop[1:-1]+.25*np.diff(drop, 2))
    lowered = np.minimum(drop, MAX_DROP+spare)
    p[:, 1] -= lowered
    if walking:
        # Just before contact the foot is almost at full reach. A few
        # millimetres of clearance here can change the knee by ten degrees.
        for row in swings[:-1]:
            side, land = row["side"], row["land"]["land"]
            if land-row["leave"]["lift"] < 10:
                continue
            span = slice(land-7, land)
            foot = feet[side][span]
            gap = hips[side][span]-foot[:, :3]
            gap[:, 1] -= lowered[span]+foot_height(body(foot[:, 3], foot[:, 4]), foot[:, 4])
            length = sum(np.linalg.norm(scene.rest[j]) for j in LEGS[side]["leg"][1:])
            # Unfold over the remaining seven frames. The heel still
            # descends while the ankle changes its pivot from toe to heel.
            bend = 2*np.arccos(min(1., np.linalg.norm(gap[0])/length))
            angle = np.radians(4.)+(bend-np.radians(4.))*(np.arange(7, 0, -1)/7)**1.12
            reach = length*np.cos(angle/2)
            correction = gap[:, 1]-np.sqrt(np.maximum(0., reach**2-gap[:, 0]**2-gap[:, 2]**2))
            foot[:, 1] = np.maximum(.005+row["land"]["height"], foot[:, 1]+np.clip(correction, -.012, .024))
    return dict(pelvis=p, heading=yaw+sweep, feet=feet, twist=-1.7*sweep, lowered=lowered+np.maximum(gone, 0.), deepest=float((drop-spare).max()))


def _reaching_low(pose, ground):
    """Keep the arm's reach when a hand is aimed below the waist."""
    for side in SIDES:
        hand = pose.get(side+"Hand", {})
        if hand.get("space", "world") == "world" and "position" in hand and hand["position"][1] < ground+1.:
            return True
    return False


def _balance(gait, swings, hands, held, poses, ground):
    """Drop the free hip, lean over the support and nod as it takes the load."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    from motion_keys_solve import ease
    first, end = gait["startFrame"], gait["endFrame"]
    frames = np.arange(first, end+1)
    tilt, nod = {first: 0., end: 0.}, {first: 0., end: 0.}
    for i, row in enumerate(swings):
        mid = first+(row["leave"]["lift"]+row["land"]["land"])//2
        land = first+row["land"]["land"]
        tilt[mid] = SIDES[row["side"]]*(.55 if i in (0, len(swings)-1) else 1.)
        nod[mid] = -1. if i else 0.
        if i < len(swings)-1:
            nod[land+2] = 1.
    # Taper into hand placements and leave all grips in the solved frame.
    free = ease((np.array(gait["pelvis"])[:, 1]-ground-.94)/.035)
    for contact in held:
        if contact["joint"].endswith("-hand") or contact["joint"] == "chest":
            gap = np.maximum(contact["startFrame"]-frames, frames-contact["endFrame"])
            free = np.minimum(free, ease(gap/16.))
    for row in poses:
        if any("position" in row.get(s+"Hand", {}) for s in SIDES) or "spine" in row and first < row["frame"] < end:
            free = np.minimum(free, ease(abs(frames-row["frame"])/8.))
    if not hands and any("position" in row.get(s+"Hand", {}) for s in SIDES for row in poses if first <= row["frame"] <= end):
        free *= .35
    for key, curve in (("tilt", tilt), ("nod", nod)):
        knots = sorted(curve)
        gait[key] = (free*PchipInterpolator(knots, [curve[f] for f in knots])(frames)).tolist()


def _balance_rotations(gait, r):
    """Counter the pelvis at the lower back and keep the solved gaze in world space."""
    import numpy as np
    from motion_keys_solve import body, inv, matrix, vector
    tilt, nod = np.array(gait["tilt"]), np.array(gait["nod"])
    hip = body(roll=2.8*tilt)
    chest = body(pitch=2.4*nod, roll=-2.1*tilt)
    back = vector(inv(hip) @ chest)
    neck = vector(chest)
    r[:, 0] = r[:, 0] @ hip
    # Share the change over the spine and neck. Express each increment
    # in the original parent's axes so the last one exactly cancels it.
    parent = np.broadcast_to(np.eye(3), hip.shape)
    for j, delta in enumerate((back*.5, back*.3, back*.2, -neck*.35, -neck*.35, -neck*.3), 1):
        child = parent @ r[:, j]
        r[:, j] = inv(parent) @ matrix(delta) @ child
        parent = child


def extend(gait, rotations, positions, sk):
    """Open the knees to the planned height without moving the footprints.

    The general limb solver keeps a reserve of length for a fast-moving
    leg. Here both feet and the matching hip height are known every frame.
    Keep its bend plane, the turn of the shin and the world angle of the foot.
    """
    import numpy as np
    from motion_edit import _swing, _unit, solve_limb
    from motion_keys_solve import SIDES as LEGS, apply, ease, foot_height, forward, inv, offsets_of
    start, end = gait["startFrame"], gait["endFrame"]
    walking = end-start+1
    span = slice(start, gait.get("standUntil", end)+1)
    r, p, rest = rotations[span], positions[span], offsets_of(sk)
    t = np.arange(len(p))
    weight = ease(np.minimum(t, walking-1-t)/12.)
    height = p[:, 1].copy()
    height[:walking] += weight[:walking]*(np.array(gait["pelvis"])[:, 1]-height[:walking])
    if "standUntil" in gait:
        # Once both feet have landed, use the remaining reach of the
        # straighter leg. Fade out before the next move or a lower pose.
        stand = ease((t+start-gait["falls"][-1][1])/15.)
        if span.stop < len(positions):
            stand *= ease(t[::-1]/12.)
        stand *= ease((height-gait["pelvis"][-1][1]+.012)/.009)
        height += .012*stand
    if gait.get("carrying"):
        # The arms have already been solved against the moving load. Save
        # both wrists before tipping the trunk or straightening the knees.
        joints = (0, 1, 2, 3, *LEGS["left"]["arm"], *LEGS["right"]["arm"])
        original, grips = forward(r, p, sk, rest, joints)
    root = r[:, 0].copy()
    _balance_rotations(gait, r[:walking])
    legs, limits = [], []
    for side in SIDES:
        hip, knee, ankle = LEGS[side]["leg"]
        top = root @ r[:, hip]
        mid = top @ r[:, knee]
        foot = mid @ r[:, ankle]
        offset = apply(r[:, 0], rest[hip])
        a, b = apply(top, rest[knee]), apply(mid, rest[ankle])
        track = np.array(gait["feet"][side])
        goal = p+apply(root, rest[hip])+a+b
        target = track[:, :3].copy()
        target[:, 1] += foot_height(foot[:walking], track[:, 4])
        goal[:walking] += weight[:walking, None]*(target-goal[:walking])
        l1, l2 = np.linalg.norm(rest[knee]), np.linalg.norm(rest[ankle])
        # Include the actual tilt of the pelvis, also with breathing on.
        flat = np.sum((goal-p-offset)[:, [0, 2]]**2, axis=1)
        limit = goal[:, 1]-offset[:, 1]+np.sqrt(np.maximum(0., (.9998*(l1+l2))**2-flat))
        height = np.minimum(height, limit)
        limits.append(limit)
        legs.append((hip, knee, ankle, top, mid, foot, offset, goal, l1, l2, a, b))
    # A millimetre of lost reach near full extension can close a knee
    # several degrees in a frame. Ease the bend into and out of the vault.
    for _ in range(3):
        for limit in limits:
            bend = np.sqrt(np.maximum(0., limit-height)+.00017)
            near = np.clip(np.maximum(bend[:-2], bend[2:])-.05, 0., .095)
            height[1:-1] -= np.clip(near**2-bend[1:-1]**2, 0., .001)*weight[1:-1]
    for _ in range(36):
        acceleration = np.diff(height, 2)
        height[1:-1] -= .25*np.maximum(0., -acceleration-.0036)*weight[1:-1]
        excess = .25*np.maximum(0., acceleration-.0036)*weight[1:-1]
        # On a slope one neighbour can already be lower than the valley.
        # Lower only the higher neighbours. Each can give up to half the
        # difference here, since the other side can ask for the same frame.
        left = np.minimum(excess, .5*np.maximum(0., height[:-2]-height[1:-1]))
        right = np.minimum(excess, .5*np.maximum(0., height[2:]-height[1:-1]))
        height[:-2] -= left
        height[2:] -= right
    p[:, 1] = height
    if gait.get("carrying"):
        world, xyz = forward(r, p, sk, rest, joints)
        for side in SIDES:
            forearm, wrist = LEGS[side]["arm"][-2:]
            world[:, wrist] = original[:, wrist]
            r[:, wrist] = inv(world[:, forearm]) @ world[:, wrist]
            solve_limb(r, dict(global_rot_mats=world, posed_joints=xyz), sk, side+"-hand", grips[:, wrist]-xyz[:, wrist])
    for hip, knee, ankle, top, mid, foot, offset, goal, l1, l2, a, b in legs:
        delta = goal-p-offset
        d = np.linalg.norm(delta, axis=1, keepdims=True)
        axis = delta/d
        bend = _unit(np.cross(axis, np.cross(a, b)), r[:, 0, :, 2])
        along = (l1*l1-l2*l2+d*d)/(2*d)
        upper = axis*along+bend*np.sqrt(np.maximum(0., l1*l1-along*along))
        top, mid = _swing(a, upper) @ top, _swing(b, delta-upper) @ mid
        r[:, hip], r[:, knee], r[:, ankle] = inv(r[:, 0]) @ top, inv(top) @ mid, inv(mid) @ foot


def _rhythm(path, swings, end, closing, *, walking=False):
    """The body shifts over the standing foot, the hips turn with the leg that swings, and nobody keeps one height."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    steps = [row for row in swings if "rest" not in row]
    size = min(1., path.distance/max(1, len(steps)-closing)/.6) if path.distance >= .1 else 0.
    shift, sweep, low, high = {0: 0., end: 0.}, {0: 0., end: 0.}, {}, {}
    for k, row in enumerate(steps):
        lift, land, sign = row["leave"]["lift"], row["land"]["land"], SIDES[row["side"]]
        if walking:
            # Transfer weight while both feet are still planted. Sink into each
            # new support, then rise as the other foot passes the standing leg.
            mid = (lift+land)//2
            shift[mid] = -SWAY*sign
            if not k:
                shift[1] = 0.
                shift[max(6, lift-1)] = -TRANSFER*sign
            high[mid] = -.012*size if k else 0.
            if k+1 < len(steps):
                interval = steps[k+1]["land"]["land"]-land
                sweep[land] = -4.5*sign*size*path.along
                low[land+round(.16*interval)] = .027*size
            elif end-land >= 5:
                shift[land] = -.016*sign
            continue
        if 0 < (lift+land)//2 < end:
            shift[(lift+land)//2] = -.02*sign
        if land > lift+3:
            # The first and the closing step start or end at rest, so there the body only stays up.
            high[(lift+land)//2+1] = -.006*size if k and not (closing and k == len(steps)-1) else 0.
        if closing and k == len(steps)-1 or land >= end-1:
            continue
        sweep[land] = -4.5*sign*size*path.along
        low[land+1] = .003+.009*size
    if walking:
        for frame in path.frames[1:-1]-path.frames[0]:
            shift[frame] = sweep[frame] = 0.
    return [PchipInterpolator(sorted(keys), [keys[f] for f in sorted(keys)])(np.arange(end+1)) for keys in (shift, sweep)]+[low, high]


def _bob(need, low, high, end, *, walking=False):
    """The body is lowest just after a landing and vaults over the standing leg. Never above what the legs allow."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    # Leave a little knee flexion to absorb the load after the heel touches.
    bend = .005 if walking else 0.
    keys = {0: max(0., need[0]), end: max(0., need[-1]), **high, **{f: max(v, need[max(0, f-3):f+4].max()+bend) for f, v in low.items()}}
    drop, soft = PchipInterpolator(sorted(keys), [keys[f] for f in sorted(keys)])(np.arange(end+1)), [.1, .2, .4, .2, .1]
    if end > 4:
        drop = np.convolve(np.pad(drop, 2, mode="reflect", reflect_type="odd"), soft, mode="valid")
    # What is still missing is added softly: the largest value around each frame, then a moving average as wide.
    wide = np.pad(np.maximum(need-drop, 0.), 4, mode="edge")
    most = np.array([wide[max(0, i-2):i+3].max() for i in range(len(wide))])
    return drop+np.convolve(most, soft, mode="same")[4:-4]


def _swung(swings, side, rows, count, *, walking=False):
    """x, height of the sole, z, yaw and pitch of one foot for every frame."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    track = np.zeros((count, 5))
    for stance, pitch in rows:
        for f, v in enumerate(pitch, stance["land"]):
            track[f] = *_ankle(stance, v), stance["yaw"], v
    for row in swings:
        a, b = row["leave"]["lift"], row["land"]["land"]
        if row["side"] != side or b < a+2:
            continue
        first, last, h, u = track[a].copy(), track[b].copy(), b-a, np.arange(1, b-a)/(b-a)
        # Leave and arrive at the speed that the roll of the foot already has.
        out = track[a]-track[a-1] if a > row["leave"]["land"] else 0*first
        into = track[b+1]-track[b] if row["land"]["flat"] else 0*first
        s, far = u*u*(3-2*u), float(np.hypot(*(last-first)[[0, 2]]))
        way = first+(last-first)*s[:, None]
        for c in (0, 1, 2):
            way[:, c] += h*(out[c]*u*(1-u)**2-into[c]*u*u*(1-u))
        up, down = first[4], last[4]
        way[:, 4] = PchipInterpolator([0., .12, .5, .8, 1.], [up, 1.05*up, .3*up+.1*down, .9*down, down])(u)
        if walking:
            # Most clearance is needed just after toe-off. When the heel comes
            # forward the ankle is already low, with the toe still turning up.
            peak = .033 if row is swings[0] else .054*min(1., far/.9)
            clearance = peak*(1.5-u)**2*np.sin(np.pi*u)**2
            if row is swings[0] and h < 10:
                # On a short first swing, passing through flat in one
                # frame would take the ankle down too quickly.
                clearance += .008*np.exp(-((u-.57)/.12)**2)
            if row is not swings[0]:
                # The ball follows the rising heel. Carry the toes up until
                # the heel touches, without changing the strike angle.
                # Start unfolding the shin gradually, before the ankle
                # reaches the fastest part of its arc.
                clearance *= 1.+.45*np.clip(1.-u/.35, 0., 1.)
                clearance += .012*np.sin(np.pi*u)*(1.-u)
            if row is swings[-1]:
                clearance = .031*np.sin(np.pi*u)**2
            # The heel is still travelling one frame before contact.
            toes = TOE_UP*(1.-np.cos(np.radians(np.maximum(way[:, 4], 0.))))
            way[:, 1] = first[1]+(last[1]-first[1])*s+np.maximum(clearance, .005+toes)
        else:
            way[:, 1] += (.3*abs(last[1]-first[1])+.03*min(1., far/.1)+.03*min(1., far/1.1))*np.sin(np.pi*u)**1.25
        track[a+1:b] = way
    return track


def _next_hand_target(poses, after, key):
    """The next placement this hand can prepare for without a release or a stop in between."""
    for row in poses[after+1:]:
        hand = row.get(key, {})
        if "position" in hand:
            return row
        if hand.get("relax") or "pose" in row or row.get("ease") == "hold":
            break
    return None


def _hangs(poses, start, end, side):
    """A hand swings along unless it has something to do."""
    key, hangs = side+"Hand", True
    for row in poses[:start+1]:
        if key in row and (rules.rule() < 6 or "position" in row[key] or row[key].get("relax")):
            hangs = "position" not in row[key]
        elif "pose" in row:
            hangs = True
    last = poses[end].get(key, {})
    if rules.rule() < 6:
        rest = key not in poses[end] or (last.get("relax", False) and set(last) <= {"relax", "fingers"})
        return hangs and rest and not any(key in row for row in poses[start+1:end])
    if not hangs or "position" in last:
        return False

    # motion_speech.among replaces just the swings near an isolated gesture.
    # Keep a placement on a waypoint or one that leads to another target.
    for i in range(start+1, end):
        row = poses[i]
        hand = row.get(key, {})
        if hand.get("relax"):
            return False
        if "position" in hand and ("pelvis" in row or _next_hand_target(poses, i, key)):
            return False
    return True


def _swing_until(scene, poses, end, side, swings, lean):
    """Keep the last swing that leaves time to reach the next hand target."""
    from motion_keys_solve import FPS, REACH_FRAMES, SIDES as limbs, reach_frames
    finish, key = poses[end]["frame"], side+"Hand"
    if rules.rule() < 6 or poses[end].get(key, {}).get("relax") or "pose" in poses[end] or poses[end].get("ease") == "hold":
        return finish
    row = _next_hand_target(poses, end, key)
    if row is None:
        return finish

    # A contact starts at its first frame even if the pose that places the hand comes later.
    frame, hand = row["frame"], row[key]
    contact = next((c for c in scene.windows(side+"-hand") if c["startFrame"] <= frame < c["endFrame"]), None)
    at = contact["startFrame"] if contact else frame
    if at-finish >= REACH_FRAMES[1]:
        return finish
    arm = scene.arm(side)
    goal = scene.place(hand.get("space", "world"), hand["position"])[frame]
    if contact and at != frame:
        name = contact["object"]
        goal = scene.place(name, scene.local(name, goal, frame))[at]
    # A straight arm may still need the body to come closer after planting.
    if math.dist(arm.origin[finish], goal) > math.dist(arm.origin[at], goal) > arm.full+math.hypot(*limbs[side]["palm"]):
        return finish
    hanging = scene.hand_point(side, arm)[at]
    # Estimate peak speed with a smooth step. Leave an unhurried reach alone.
    if 1.5*math.dist(hanging, goal)*FPS <= (at-finish)*rules.FINDINGS["hand_flies"].warning:
        return finish
    leave = at-reach_frames(hanging, goal)
    if leave >= finish:
        return finish

    def fits(frame, point):
        return frame+reach_frames(scene.p[at]+scene.r[at, 0] @ point, goal) <= at

    for i in reversed(range(len(swings))):
        frame, point = swings[i]
        if frame <= leave:
            if fits(frame, point):
                break
            neutral = _swing(side, 0., lean)
            if fits(frame, neutral):
                swings[i] = frame, neutral
                break
            leave = frame-1
    return leave


def _swing(side, size, lean):
    """The palm of a hanging arm that swings forward (+) or back (-), seen from the pelvis. The elbow stays easy."""
    a, b = math.radians(10+(16 if size > 0 else 24)*size), math.radians(lean)
    shoulder, arm = .43, .636-.018*max(0., size)
    return [SIDES[side]*.215, round(shoulder*math.cos(b)-arm*math.cos(a), 3), round(shoulder*math.sin(b)+arm*math.sin(a)-.013, 3)]


def _holds(first, feet, ground):
    """Stretches in which a foot lies flat on the floor. They are measured like any other contact."""
    import numpy as np
    rows = []
    for side in SIDES:
        track = feet[side]
        same = (np.abs(np.diff(track[:, :4], axis=0)).max(axis=1) < 1e-9) & (np.abs(track[:-1, 4]) < 1e-9)
        edges = np.flatnonzero(np.diff(np.r_[False, same & (np.abs(track[:-1, 1]-ground) < .02), False].astype(int)))
        rows += [dict(joint=side+"-foot", startFrame=first+int(a), endFrame=first+int(b)+1)
                 for a, b in zip(edges[::2], edges[1::2])]
    return rows


def landings(args):
    """Every footfall the engine placed, in order."""
    return sorted(((side, frame) for gait in args.get("gait", ()) for side, frame in gait["falls"]), key=lambda row: row[1])


def _pivot(args, rows, path):
    """Who has to turn far at one end of a straight way walks where the body faces and turns on the spot there. Turning on the way, one knee would go
    through the other. The frame between both parts, or the least number of frames that this takes. None if it is another case."""
    if len(rows) != 2 or rows[0].get("move") != "walk" or {"base", "ballistic"} & {k for k in args if args[k]} or "steps" in rows[0] or path.distance < .8 or path.wait:
        return None
    first, final, change = rows[0]["frame"], rows[1]["frame"], path.yaw[1]-path.yaw[0]
    ends = [abs(_wrap(path.heading-yaw)) < 35 for yaw in path.yaw]
    if abs(change) < 40 or ends[0] == ends[1] or _alone(rows[0]) or _alone(rows[1]):
        return None
    total, metres = final-first, path.distance*args.get("characterScale", 1.)
    (calm, quick), (stroll, brisk) = ([begin+each*far for begin, each in both] for both, far in (((CALM_TURN, QUICK_TURN), abs(change)), ((STROLL, BRISK), metres)))
    if total < quick+brisk:
        return dict(frames=math.ceil(quick+brisk))
    turn = round(min(calm, max(quick, total-stroll)))
    at = final-turn if ends[0] else first+turn
    here, yaw = (rows[1], path.yaw[0]) if ends[0] else (rows[0], path.yaw[1])
    place = [here["pelvis"]["position"][0], (rows[0]["pelvis"]["position"][1]+rows[1]["pelvis"]["position"][1])/2, here["pelvis"]["position"][2]]
    return dict(frame=at, start=first, move="walk" if ends[0] else "turn", pose=dict(
        frame=at, auto=True, name="auto: turns on the spot" if ends[0] else "auto: has turned, walks on", support=list(BOTH), move="turn" if ends[0] else "walk",
        pelvis=dict(position=place, yawDegrees=float(yaw))))


def pivoted(args, pivot):
    """The request with the pose between walking and turning on the spot."""
    poses = [dict(p, move=pivot["move"]) if p["frame"] == pivot["start"] else p for p in args["poses"]]
    return dict(args, poses=sorted([*poses, pivot["pose"]], key=lambda p: p["frame"]))


def _missing(args, scene, i, a, b):
    """The note on a way without steps, if steps are what is missing there."""
    p, q = (row.get("pelvis", {}).get("position") for row in (a, b))
    if b.get("move") not in ("walk", "turn") or a.get("move") or not p or not q:
        return None
    first, final = a["frame"], b["frame"]
    # What flies needs no steps, and a base that walks by itself already has them.
    own = scene.base_p[final]-scene.base_p[first] if scene.based else [0., 0., 0.]
    for f in args.get("ballistic", ()):
        start, end = max(first, f["startFrame"]), min(final, f["endFrame"])
        if start < end and not scene.based:
            own = own+scene.p[end]-scene.p[start]
    if math.hypot(q[0]-p[0]-own[0], q[2]-p[2]-own[2]) <= .5:
        return None
    after = args["poses"][i+2] if i+2 < len(args["poses"]) else {}
    r = after.get("pelvis", {}).get("position")
    goes = r and math.dist(q[::2], r[::2]) >= .1 or after and abs(scene.yaw[after["frame"]]-scene.yaw[final]) >= 20
    return (f"No steps from frame {first} to {final}, although the body travels "
            f"{math.dist(p[::2], q[::2])*args.get('characterScale', 1.):.1f} m. move says how the body leaves a pose. "
            f"Put move=walk on frame {first}, where the way starts"
            + (f", and frame {final} keeps its own." if goes else "."))


def _held(args, gait, side, first, final):
    """Notes on contacts that ask a foot to stay while the planned steps move it."""
    import numpy as np
    track, notes = np.array(gait["feet"][side])[:, :3], []
    for row in args.get("contacts", ()):
        a, b = row["startFrame"], row["endFrame"]
        if row["joint"] != side+"-foot" or a >= final or b <= first+1:
            continue
        inside = track[max(a, first)-first:min(b-1, final)-first+1]
        # What begins under way is meant for the place where the foot arrives.
        stay = track[-1] if a > first and b-1 > final else inside[0]
        away = np.linalg.norm(inside-stay, axis=1)*args.get("characterScale", 1.) > row.get("toleranceMetres", rules.at("reach.contact"))
        if not away.any():
            continue
        leaves = max(a, first)+int(away.argmax())
        told = f"The {side} foot steps between frames {first} and {final}, so it cannot stay in its contact {a} to {b}. "
        if a > first:
            notes.append(told+(f"Start the {side}-foot contact at frame {final}, where it has arrived." if b-1 > final else
                               "Leave the contact out, or let the steps end before it."))
        else:
            notes.append(told+f"End the {side}-foot contact by frame {leaves}" + (
                f" and start a new one at frame {final}." if b-1 > final else "."))
    return notes


def _left(side, stand, done, start, seen, carried, pin):
    """Where the last pose or journey left this foot. It stays there and never jumps under the body."""
    foot, source = stand.get(side), None
    for i in range(done, start+1):
        if i and foot:
            foot = carried(foot, i)
        if placed := seen(i, side):
            foot, source = placed, (i, placed)
    if source and foot is source[1] and start > done:
        pin(source[0], side, foot, start)
    return foot


def _running(args, scene, poses, start, end, stand, seen, standing, put, gaits):
    """Write out one stretch of running: its tracks as a gait, and lifts, landings, arms and chest as poses."""
    import motion_keys_solve as solver
    import motion_run
    rows, ground, notes = poses[start:end+1], args.get("groundMetres", 0.), []
    first, final_frame = rows[0]["frame"], rows[-1]["frame"]
    yaws, size = [float(scene.yaw[p["frame"]]) for p in rows], args.get("characterScale", 1.)
    (x, _, z), yaw = rows[-1]["pelvis"]["position"], yaws[-1]
    a = math.radians(yaw)
    final = {s: _near(seen(end, s) or _foot((x+v*WIDTH*math.cos(a), z-v*WIDTH*math.sin(a)), ground, yaw+5*v), yaw) for s, v in SIDES.items()}
    first_feet = {s: _near(stand[s], yaws[0]) for s in SIDES}
    if not start and "pose" not in rows[0]:
        for s in SIDES:
            if s+"Foot" not in rows[0]:
                first_feet[s].pop("asked", None)         # The stand of a first pose that says nothing about its feet.
    for feet, row in ((first_feet, rows[0]), (final, rows[-1])):
        for s in SIDES:
            if row.get(s+"Foot", {}).get("space") in ("pelvis", "chest"):
                feet[s]["rides"] = True
    for s in SIDES:
        spec, before = rows[0].get(s+"Foot", {}), poses[start-1].get(s+"Foot", {}) if start else {}
        if spec.get("pitchDegrees", 0.) > 5 and "position" in before and before.get("space", "world") == spec.get("space", "world") == "world" and math.dist(
                before["position"], spec["position"]) < .02:
            # It rolls over its ball where it stands, and the pose names the place where it stands flat.
            first_feet[s]["place"], first_feet[s]["height"] = tuple(spec["position"][::2]), spec["position"][1]
    moving, last = motion_run.under_way(poses, args, start, end), _alone(rows[-1])
    wishes = [(row["frame"]-first, _alone(row)) for row in rows[1:-1] if _alone(row)]
    free = _alone(rows[0])
    gait, unmet = motion_run.plan(scene, rows, yaws, first_feet, final, free, last, moving, ground, wishes, rows[0].get("steps"))
    between, falls = f"between frames {first} and {final_frame}", gait["falls"]
    if rows[0].get("steps", len(falls)) != len(falls):
        notes.append(f"{len(falls)} running steps {between}, not {rows[0]['steps']}. Give it more way and frames, or take the number that it has.")
    top = float(gait["speed"].max())
    if top > motion_run.FASTEST:
        notes.append(f"The run {between} reaches {top*size:.1f} m/s. Fast people sprint 7 to 9. Give it about {math.ceil((final_frame-first)*top/7.)} frames.")
    elif top < 1.9:
        notes.append(f"The run {between} has only {top*size:.1f} m/s, the pace of a walk. A jog has 2.2 to 3, a run 3.5 to 5. Use fewer frames or a longer way, or write move=walk.")
    hard = float(abs(gait["push"]).max())
    if hard > 7.5:
        notes.append(f"The run {between} speeds up or slows down by {hard*size:.0f} m/s in a second. Legs give 3 to 5. Give the start or the stop more frames, or say that it is under way: one foot in support there, or flow.")
    for frame in unmet:
        side = dict(wishes)[frame]
        notes.append(f"The running steps {between} do not come down on the {side} foot at frame {first+frame} as asked. A step has {round(30/2.9)} frames here: move that pose by some frames, or name the other foot.")
    for side in SIDES:
        track = gait["feet"][side]
        if seen(start, side) is None:
            rows[0][side+"Foot"] = _key(stand[side]) if not moving[0] or side == free else dict(
                position=[float(v) for v in track[0, :3]], yawDegrees=float(track[0, 3]), pitchDegrees=max(-60., min(75., float(track[0, 4]))))
        foot = _foot((track[-1, 0], track[-1, 2]), track[-1, 1], track[-1, 3])
        stand[side] = standing(track[-1, :3], solver.body(track[-1, 3], track[-1, 4])) if moving[1] else final[side]
        if seen(end, side) is None:
            rows[-1][side+"Foot"] = _key(stand[side]) if not moving[1] else dict(
                position=[float(v) for v in track[-1, :3]], yawDegrees=foot["yaw"], pitchDegrees=max(-60., min(75., float(track[-1, 4]))))
    stands = sorted([(t, 1, s) for t, s in falls]+[(t, 0, s) for t, s in gait["lifts"]])
    on = {s for s in SIDES if not moving[0] or s == free}
    # Arms pump unless they have something to do: a place in the pose where the run starts, a thing in the hand, or a hold.
    hands = [s for s in SIDES if "position" not in rows[0].get(s+"Hand", {}) and not any(s+"Hand" in row for row in rows[1:-1]) and not any(
        c["joint"] == s+"-hand" and c["startFrame"] <= final_frame and first < c["endFrame"] for c in (
            *args.get("contacts", ()), *(h for row in args.get("objects", ()) for h in row.get("held", ()))))]
    chest = "base" not in args and not any(p.get("spine") or "source" in p.get("pose", {}) for p in rows[1:-1])
    lean0, lean1 = (row.get("spine", {}).get("leanDegrees", 0.) for row in (rows[0], rows[-1]))
    done = len(gait["speed"])-1

    def bend(t):
        share = t/max(1, done)
        return round(lean0+(lean1-lean0)*share+float(gait["fast"][t])*(3.+.7*min(8., float(gait["speed"][t])))+.8*float(gait["lean"][t]-.35*min(8., float(gait["speed"][t]))*float(gait["fast"][t])), 2)
    for t, lands, side in stands:
        on = on | {side} if lands else on-{side}
        if not 0 < t < done:
            continue
        speed = float(gait["speed"][t])
        # Arms need a moment to come up, to sink and to get to what the last pose asks of them.
        hanging = lambda hand: not moving[0] and t < 7 or (not moving[1] or "position" in rows[-1].get(hand+"Hand", {})) and t > done-7  # noqa: E731
        fields = dict(support=[s+"-foot@ground" for s in SIDES if s in on], name=f"auto: {side} foot {'lands' if lands else 'leaves'}")
        for hand in (hand for hand in hands if not hanging(hand)):
            # The arm goes against the leg: ahead with the foot that comes down on the other side, and through while it stands.
            share = (1. if hand != side else -1.)*(1. if lands else -.9)*float(gait["fast"][t])
            fields[hand+"Hand"] = dict(space="pelvis", position=motion_run.arms(hand, share, speed))
        if chest:
            fields["spine"] = dict(leanDegrees=bend(t), sideDegrees=0., twistDegrees=round(float(gait["twist"][t]), 2))
        put(first+t, **fields)
    for hand in hands:
        for row, t, on_way in ((rows[0], 0, moving[0]), (rows[-1], done, moving[1])):
            if on_way and "position" not in row.get(hand+"Hand", {}):
                beat = min(falls, key=lambda f: abs(f[0]-t), default=(t, hand))
                share = (1. if hand != beat[1] else -1.)*(1. if abs(beat[0]-t) < 3 else -.7)
                row[hand+"Hand"] = dict(space="pelvis", position=motion_run.arms(hand, share, float(gait["speed"][t])))
            elif not on_way and row is rows[-1]:
                row[hand+"Hand"] = dict(row.get(hand+"Hand", {}), relax=True)
    if chest:
        for row, t, on_way in ((rows[0], 0, moving[0]), (rows[-1], done, moving[1])):
            if on_way and "leanDegrees" not in row.get("spine", {}):
                row["spine"] = dict(row.get("spine", {}), leanDegrees=bend(t), twistDegrees=round(float(gait["twist"][t]), 2))
    gaits.append(dict(startFrame=first, endFrame=final_frame, run=True, pelvis=gait["pelvis"].tolist(), heading=gait["heading"].tolist(),
                      pitch=gait["pitch"].tolist(), roll=gait["roll"].tolist(), feet={s: gait["feet"][s].tolist() for s in SIDES}, lowered=gait["lowered"].tolist(),
                      falls=[[s, first+t] for t, s in falls], flown=[list(v) for v in gait["flown"]], holds=_holds(first, gait["feet"], ground)))
    return notes


def expand(args, scene=None, gestures=()):
    """Return the request with its footsteps written out, and notes on what could not be stepped.

    scene() gives the solver after it placed the pelvis of the request as written. It knows every heading, also those that
    a pose leaves out, and where every placed foot stands.
    """
    if any("presetFeet" in p for p in args["poses"]):
        raise ValueError("presetFeet belongs to the step planner. Place a foot with leftFoot or rightFoot.")
    if not any(p.get("move") in ("walk", "turn", "run") for p in args["poses"]):
        return args, []
    import motion_keys_solve as solver
    import motion_run
    poses, ground, notes = [dict(p) for p in args["poses"]], args.get("groundMetres", 0.), []
    scene, extra, gaits, stand, done = scene() if scene else solver.scene(args), {}, [], {}, 0
    frames, held = [p["frame"] for p in poses], args.get("contacts", ())
    # A gesture does not place the feet, but its hand still belongs to the walk.
    arms = sorted([*poses, *gestures], key=lambda p: p["frame"]) if gestures else poses
    arm_at = {p["frame"]: i for i, p in enumerate(arms)}
    if rules.rule() >= 6:
        held = [*held, *(h for obj in args.get("objects", ()) for h in obj.get("held", ()))]
    at = [p.get("pelvis", {}).get("position") for p in poses]

    def put(frame, **fields):
        extra.setdefault(frame, {}).update(fields)

    def standing(point, rotation):
        yaw, pitch, _ = solver.Rotation.from_matrix(rotation).as_euler("YXZ", degrees=True)
        foot = _foot((0., 0.), 0., yaw, pitch if abs(pitch) > .5 else 0., asked=True)
        x, y, z = _ankle(foot)
        return dict(foot, place=(float(point[0]-x), float(point[2]-z)), height=float(point[1]-y))

    def seen(i, side):
        """Where the request itself puts this foot at this pose."""
        state = scene.foot_state(i, poses[i], side)
        return state and standing(state.point[frames[i]], state.rotation[frames[i]])

    def pin(i, side, foot, start):
        # Planning a first step adds a weight shift before the takeoff. Keep the
        # preset footprint the plan inherited while the pelvis moves over it.
        if rules.rule() < 35 or not scene.life.on or scene.based or i not in scene.presets:
            return
        from motion_keys import PIN, shared
        for j in range(i, done-1, -1):
            if side+"Foot" in poses[j] or j in scene.sourced:
                break
            if j in scene.presets:
                # A repeated stand on the same support is anchored by its first pose.
                # A more distant preset starts a new footprint, as in Solver.states.
                if j < i and math.dist(seen(j, side)["place"], foot["place"])*scene.size > 3*PIN:
                    break
                if j < start:
                    poses[j].setdefault("presetFeet", {})[side] = _key(foot)
            if j == done or shared(poses, j-1).get(side+"-foot") not in ("", "ground", "world"):
                break

    def carried(foot, i):
        """The same foot at pose i, after the way there from the pose before took it along through the air or otherwise."""
        a, b = frames[i-1], frames[i]
        ways = [(max(a, f["startFrame"]), min(b, f["endFrame"])) for f in args.get("ballistic", ())
                if f["startFrame"] < b and a < f["endFrame"]]
        if not ways and poses[i-1].get("move") in CARRIED:
            ways = [(a, b)]
        for a, b in sorted(ways):
            turn = math.radians(scene.yaw[b]-scene.yaw[a])
            x, z = foot["place"][0]-scene.p[a, 0], foot["place"][1]-scene.p[a, 2]
            foot = dict(foot, height=ground, pitch=0., yaw=foot["yaw"]+math.degrees(turn), place=(
                float(scene.p[b, 0]+x*math.cos(turn)+z*math.sin(turn)), float(scene.p[b, 2]-x*math.sin(turn)+z*math.cos(turn))))
        return foot
    notes += [note for i, (a, b) in enumerate(zip(poses, poses[1:])) if (note := _missing(args, scene, i, a, b))]
    if rules.rule() >= 11 and args.get("obstacles"):
        import motion_seat_approach
        notes += motion_seat_approach.advice(args, scene)
    still = {i for i in range(len(poses)-1) if at[i] and at[i+1] and math.dist(at[i][::2], at[i+1][::2]) < 1e-3
             and abs(scene.yaw[frames[i+1]]-scene.yaw[frames[i]]) < 1.}
    # The chest may only turn against the hips if the caller leaves its twist alone.
    twists = "base" not in args and not any(
        p.get("spine", {}).get("twistDegrees") or "source" in p.get("pose", {}) for p in poses)
    back = {i for i in range(1, len(poses)-1) if _turns_back(at, [float(scene.yaw[f]) for f in frames], i)}
    run = set(motion_run.groups(poses, args, at))
    for start, end in sorted(run):
        if motion_run.hardly(poses, args, start, end):
            run.discard((start, end))
            notes.append(f"The run between frames {frames[start]} and {frames[end]} is too short for a step: it is under way at both ends and has {frames[end]-frames[start]} frames. No steps were placed there. "
                         f"Give it {motion_run.SHORTEST} frames or more, or write the feet of these poses.")
    for start, end in sorted({*_groups(poses, still, back), *run}):
        rows, first, final_frame = poses[start:end+1], frames[start], frames[end]
        between = f"between frames {first} and {final_frame}"
        if None in at[start:end+1]:
            notes.append(f"No steps {between}: every pose of a walk or turn needs pelvis.position.")
            continue
        if any(f["startFrame"] < final_frame and first < f["endFrame"] for f in args.get("ballistic", ())):
            notes.append(f"No steps {between}: a flight lies inside.")
            continue
        if (start, end) in run:
            for side in SIDES:
                stand[side] = _left(side, stand, done, start, seen, carried, pin) or standing(*scene.own_foot(side, first))
            done = start+1
            notes += _running(args, scene, poses, start, end, stand, seen, standing, put, gaits)
            continue
        path = _Path(rows, scene.yaw[frames[start:end+1]])
        if path.distance < .1 and path.turned.sum() < 20:
            if "steps" in rows[0]:
                notes.append(f"No steps {between}: the pelvis neither travels nor turns there. Give it the place where the steps lead.")
            continue
        for side in SIDES:
            stand[side] = _left(side, stand, done, start, seen, carried, pin) or standing(*scene.own_foot(side, first))
            if seen(start, side) is None:
                rows[0][side+"Foot"] = _key(stand[side])
        done = start+1
        (x, _, z), yaw, a = path.at[-1], path.yaw[-1], math.radians(path.yaw[-1])
        final = {s: _near(seen(end, s) or _foot((x+v*WIDTH*math.cos(a), z-v*WIDTH*math.sin(a)), ground, yaw+5*v), yaw)
                 for s, v in SIDES.items()}
        last = _alone(rows[-1])
        wishes = [(row["frame"]-first, _alone(row)) for row in rows[1:-1] if _alone(row)]
        gait, swings, hurry, unmet, room = _gait(
            scene, path, {s: _near(stand[s], path.yaw[0]) for s in SIDES}, final, _alone(rows[0]), last, ground, wishes, rows[0].get("steps"))
        pivot = _pivot(args, poses[start:end+1], path) if gait["skin"] < PASSED else None
        if pivot and "pose" in pivot:
            return dict(args, pivot=pivot), notes
        if pivot:
            notes.append(f"One knee passes through the other {between}, because the body turns by {abs(path.yaw[1]-path.yaw[0]):.0f} degrees while it walks and has no time to turn on the spot. "
                         f"Give both about {pivot['frames']} frames.")
        steps = [row for row in swings if "rest" not in row]
        if rows[0].get("steps", len(steps)) != len(steps):
            notes.append(f"{len(steps)} steps {between}, not {rows[0]['steps']}: " + ("after one step a foot still stands behind, and the last pose needs both. Let it stand on one foot there" if rows[0]["steps"] == 1 and not last else "the way is too long for so few. Shorten it" if len(steps) > rows[0]["steps"] else
                         "there is no room for more. Give it more frames") + ", or take the number that it has.")
        if any("steps" in row for row in rows[1:-1]):
            notes.append(f"steps counts the whole way {between}, so it belongs on the pose at frame {first}. To count a part on its own, let the body stand for a moment between.")
        if hurry:
            notes.append(f"{hurry[0]} steps do not fit {between} ({path.distance*args.get('characterScale', 1.):.1f} m, {path.turned.sum():.0f} degrees). "
                         f"Give it about {hurry[1]} frames.")
        level = rules.rule() >= 64 and path.forward and path.turned.sum() < 1. and min(path.written)-ground >= .98-1e-6
        # The time of an approach was found enough by the one who planned it.
        usual = 1.15+1.25*path.distance
        if (level and not hurry and not last and not _alone(rows[0]) and len(steps) >= 3 and first not in args.get("_approaches", {})
                and (final_frame-first)/30. < QUICK_WALK*usual):
            notes.append(f"People usually take {usual:.1f} seconds to walk from rest to rest {between}.")
        if room < CROSSED:
            notes.append(f"One leg passes through the other {between}, because the body turns while it travels another way. "
                         "Turn on the spot first with move=turn, then walk where it faces.")
        for frame in unmet:
            side = dict(wishes)[frame]
            notes.append(f"The steps {between} pass frame {first+frame} on the {OTHER[side]} foot, not on the {side} one as asked. "
                         "Place that foot there, or move the pose by about half a step.")
        for row in rows[1:-1]:
            if not _alone(row) or row["frame"]-first in unmet:
                row.pop("support", None)
        for side in SIDES:
            notes += _held(args, gait, side, first, final_frame)
        for row in swings:
            side, other = row["side"], OTHER[row["side"]]
            put(first+row["leave"]["lift"], **{side+"Foot": _key(row["leave"])}, support=[other+"-foot@ground"],
                name=f"auto: {side} foot lifts")
            if "rest" not in row:
                put(first+row["land"]["land"], **{side+"Foot": _key(row["land"])}, name=f"auto: {side} foot lands",
                    support=[side+"-foot@ground", other+"-foot@ground"])
        size = min(1., path.distance/max(1, len(steps)-(not last))/.62)*(
            1. if path.along > .5 else -.45 if path.along < -.5 else 0.)
        hands = [s for s in SIDES if path.distance > .3 and size and _hangs(arms, arm_at[first], arm_at[final_frame], s) and not any(
            c["joint"] == s+"-hand" and c["startFrame"] <= final_frame and first < c["endFrame"] for c in held)]
        lean = sum(row.get("spine", {}).get("leanDegrees", 0.) for row in (rows[0], rows[-1]))/2
        beats, reaching = steps if last else steps[:-1], []
        for hand in hands:
            # The arms go against the legs.
            reach = .9*size if gait.get("walking") else size
            if gait.get("walking"):
                # Shorter intervals between beats leave less time to swing.
                pace = min(b["land"]["land"]-a["land"]["land"] for a, b in zip(beats, beats[1:]))
                reach *= min(1., max(.95, pace/16.))
            arc = [(first+row["land"]["land"], _swing(hand, reach if hand != row["side"] else -reach, lean)) for row in beats]
            if level or gait.get("walking"):
                # A hand key can lie between two footsteps. Leave at least
                # eight frames for the reach and taper the preceding swing.
                targets = [p["frame"] for p in arms if "position" in p.get(hand+"Hand", {})]
                if targets:
                    faded = []
                    for frame, point in arc:
                        gap = min(abs(frame-f) for f in targets)
                        if gap >= 8:
                            weight = _smooth((gap-8)/8)
                            faded.append((frame, [a+(b-a)*weight for a, b in zip(_swing(hand, 0., lean), point)]))
                    arc = faded
            until = _swing_until(scene, arms, arm_at[final_frame], hand, arc, lean)
            for frame, point in arc:
                if frame <= until:
                    put(frame, **{hand+"Hand": dict(space="pelvis", position=point, swings=True)})
            if until == final_frame:
                key = hand+"Hand"
                if rules.rule() >= 6:
                    # Keep any written fingers and let the next walk see this release.
                    poses[end][key] = dict(poses[end].get(key, {}), relax=True)
                else:
                    put(final_frame, **{key: dict(poses[end].get(key, {}), relax=True)})
            else:
                reaching.append(hand)
        counter = twists
        if rules.rule() >= 64 and path.forward and "base" not in args:
            written = args.get("_writtenTwists")
            counter = not any("source" in p.get("pose", {}) or
                              ("twistDegrees" in p.get("spine", {}) and "auto" not in p and
                               (written is None or p["frame"] in written))
                              for p in arms if path.depart < p["frame"] < path.arrive)
        if counter and path.along > .5:
            for row in beats:
                land = row["land"]["land"]
                put(first+land, spine=dict(twistDegrees=round(float(gait["twist"][land]), 2)))
            for row in (rows[0], rows[-1]):
                if rules.rule() < 64 or "twistDegrees" not in row.get("spine", {}):
                    row["spine"] = dict(row.get("spine", {}), twistDegrees=0.)
        for side in SIDES:
            row = gait["feet"][side][-1]
            # The free foot of a body that stands on the other one has its own place.
            stand[side] = standing(row[:3], solver.body(row[3], row[4])) if last and side != last else final[side]
            if seen(end, side) is None:
                rows[-1][side+"Foot"] = _key(stand[side])
        gaits.append(dict(startFrame=first, endFrame=final_frame, pelvis=gait["pelvis"].tolist(),
                          heading=gait["heading"].tolist(), feet={s: gait["feet"][s].tolist() for s in SIDES},
                          lowered=gait["lowered"].tolist(),
                          falls=[[row["side"], first+row["land"]["land"]] for row in steps],
                          holds=_holds(first, gait["feet"], ground)))
        if reaching:
            gaits[-1]["reaching"] = reaching
        if gait.get("walking"):
            gaits[-1]["walking"] = True
            load = rows[0].get("leftHand", {}).get("space")
            if (load and any(obj["name"] == load for obj in args.get("objects", ()))
                    and all(row.get(s+"Hand", {}).get("space") == load for row in (rows[0], rows[-1]) for s in SIDES)):
                gaits[-1]["carrying"] = True
            _balance(gaits[-1], steps, hands, held, arms, ground)
            if (rows[-1].get("lifted") and not rows[-1].get("move") and not _reaching_low(rows[-1], ground)
                    and all(abs(final[s]["height"]-ground) < .005 and not final[s]["pitch"] for s in SIDES)):
                until = next((p["frame"] for p in arms[arm_at[final_frame]+1:] if p.get("move") or _reaching_low(p, ground) or
                              "position" in p.get("pelvis", {}) and not p.get("lifted") or
                              any(s+"Foot" in p for s in SIDES)), len(scene.p)-1)
                gaits[-1]["standUntil"] = until
    merged = dict(zip(frames, poses))
    for frame, fields in extra.items():
        if frame in merged:
            # What the caller wrote always wins, and the gait itself knows how the feet move.
            if rules.rule() >= 64 and fields.get("spine", {}).keys() == {"twistDegrees"} and "spine" in merged[frame]:
                merged[frame]["spine"] = {**fields["spine"], **merged[frame]["spine"]}
            merged[frame].update({k: v for k, v in fields.items() if k not in merged[frame]
                                  and k not in ("name", "support", "leftFoot", "rightFoot")})
        else:
            merged[frame] = dict(fields, frame=frame, auto=True)
            merged[frame].setdefault("support", list(BOTH))
    result = dict(args, poses=[{k: v for k, v in merged[f].items() if k not in ("move", "steps")} for f in sorted(merged)], leaps=leaps(args))
    if gaits and rules.rule() >= 64:
        # Pasted steps lack the reach intervals of an automatic approach.
        # The other arm swinging on the walk must not turn a written hold
        # on either side of it into an idle hand.
        holds = []
        for a, b in zip(args["poses"], args["poses"][1:]):
            for side, other in OTHER.items():
                key, free = side+"Hand", other+"Hand"
                hand = a.get(key, {})
                if ("position" in hand and hand.get("space", "world") == "world"
                        and b.get(key) == hand and a.get(free, {}).get("relax") and b.get(free, {}).get("relax")):
                    holds.append((side+"-hand", a["frame"], b["frame"]+1))
        if holds:
            result["_planned"] = [*args.get("_planned", ()), *holds]
    return (dict(result, gait=gaits) if gaits else result), notes
