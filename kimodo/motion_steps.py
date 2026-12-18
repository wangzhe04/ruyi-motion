"""Footsteps between two key poses that say move=walk or move=turn. The caller plans the journey, not each foot.

A journey becomes one gait: pelvis, heading and both feet for every frame, planned together, because the legs only reach
when the body, the heels and the landings agree. The lifts and landings are also written out as poses.
"""
import math

# Longest step, degrees per step, half the distance between the feet when standing and when walking.
STRIDE, SWIVEL, WIDTH, TRACK = .78, 65., .095, .07
# Frames: speeding up or slowing down, longest swing, shortest time between two landings, from heel strike to flat.
RAMP, SWING, QUICKEST, FLATTEN = 18, 16, 8, 3
# Degrees: toes up at the heel strike, heel up when the toes leave, and the same two for a step backwards.
STRIKE, ROLL, BACK_STRIKE, BACK_ROLL = 18., 54., 26., 16.
LEG, MAX_ROLL = .994, 68.                     # share of the leg a step may use, before the solver starts to bend it
# Metres, for a foot that lies flat: the toe joint above the floor and ahead of the ankle, the heel behind it, the ankle.
TOE_UP, TOE_AHEAD, HEEL, ANKLE = .0204, .1323, .055, .071
BOTH = ("left-foot@ground", "right-foot@ground")
SIDES = {"left": 1., "right": -1.}
OTHER = {"left": "right", "right": "left"}


def _groups(poses, still=()):
    """Stretches of one journey. A pose that places a foot itself, waits or stands still ends one and starts the next."""
    start = None
    for i, pose in enumerate(poses):
        if start is not None:
            placed = "leftFoot" in pose or "rightFoot" in pose
            if (placed or pose.get("move") != poses[start]["move"] or i == len(poses)-1 or i in still or i-1 in still
                    or pose.get("ease") == "hold"):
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


def _smooth(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)


def _foot(place, height, yaw, pitch=0., **more):
    """A foot by the point below its ankle when it lies flat. Pitch rolls it over the ball (+) or the heel (-)."""
    return dict(more, place=(float(place[0]), float(place[1])), height=float(height), yaw=float(yaw), pitch=float(pitch))


def _ankle(foot, pitch=None):
    """Where the ankle is on the floor plan and how high the ball is. The toes or the heel stay exactly where they stand."""
    roll, turn = math.radians(foot["pitch"] if pitch is None else pitch), math.radians(foot["yaw"])
    if roll >= 0:
        ahead, up = TOE_AHEAD*(1-math.cos(roll))+(ANKLE-TOE_UP)*math.sin(roll), TOE_UP*(1-math.cos(roll))
    else:
        ahead, up = ANKLE*math.sin(roll)-HEEL*(1-math.cos(roll)), 0.
    return foot["place"][0]+ahead*math.sin(turn), foot["height"]+up, foot["place"][1]+ahead*math.cos(turn)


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
        way = np.diff(self.at[:, [0, 2]], axis=0)
        self.far, self.turned = np.hypot(*way.T), np.abs(np.diff(self.yaw))
        self.distance = float(self.far.sum())
        span, ease = int(self.frames[-1]-self.frames[0]), rows[0].get("ease", "smooth")
        self.wait = int(.6*(self.frames[1]-self.frames[0])) if ease == "hold" else 0
        ramp = min(RAMP, .45*(span-self.wait))
        self.up = min(ramp, 4.) if ease in ("linear", "decelerate") else ramp
        self.down = min(ramp, 4.) if ease in ("linear", "accelerate") else ramp
        self.heading = math.degrees(math.atan2(*(self.at[-1]-self.at[0])[[0, 2]]))
        # 1 walking ahead, -1 backwards, about 0 sideways. Turning into the way or out of it still counts as ahead.
        if self.distance < .1:
            self.along = 0.
        elif len(rows) == 2:
            seen = [math.cos(math.radians(self.heading-v)) for v in (self.yaw[0], self.yaw.mean(), self.yaw[1])]
            self.along = max(seen, key=lambda c: abs(c)+.05*(c > 0))
        else:
            facing = np.radians((self.yaw[1:]+self.yaw[:-1])/2)
            self.along = float((way[:, 0]*np.sin(facing)+way[:, 1]*np.cos(facing)).sum()/self.distance)
        # Faster walking is done with longer and quicker steps alike. Backwards they are shorter.
        speed = 15*self.distance*(1/max(1., span-self.wait-(self.up+self.down)/2)+1/max(1., span-self.wait))
        self.step = min(.76, max(.34, .62*math.sqrt(speed)))*(.68+.32*max(0., self.along))
        walk, turn = self.far/self.step, self.turned/SWIVEL
        self.effort = np.maximum(walk, turn)+.35*np.minimum(walk, turn)

    def steps(self, n):
        """Fix the number of steps, then lay out the way and the clock."""
        import numpy as np
        from scipy.interpolate import PchipInterpolator
        node = np.concatenate(([0.], np.cumsum(np.maximum(self.effort, 1e-6))))
        node = node/node[-1]
        if len(node) == 2:
            self.where, self.faces = (lambda q: self.at[0]+q*(self.at[1]-self.at[0])), self._facing(n)
        else:
            # The body rounds its corners, so the feet follow the curve and not the corner points.
            where, faces = PchipInterpolator(node, self.at), PchipInterpolator(node, self.yaw)
            self.where, self.faces = (lambda q: where(min(1., q))), (lambda q: float(faces(min(1., q))))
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

    def _clock(self, spans, shares):
        """Progress per frame. Every stretch speeds up, keeps its pace and slows down again."""
        import numpy as np
        spans[0] -= self.wait
        last = len(spans)-1
        ends = [(min(self.up, .6*h) if k == 0 else 0., min(self.down, .6*h) if k == last else 0.) if last else
                (self.up, self.down) for k, h in enumerate(spans)]
        pace = np.array([s/max(1., h-(a+b)/2) for s, h, (a, b) in zip(shares, spans, ends)])
        speed = np.concatenate(([0.], np.minimum((pace[1:]+pace[:-1])/2, 1.5*np.minimum(pace[1:], pace[:-1])), [0.]))
        q, done = [np.zeros(self.wait+1)], 0.

        def grown(x, width):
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


def _order(path, feet, free, last):
    """Number of steps, and every landing as side, progress of its place and progress of the body at that moment."""
    def ahead(side):
        here, way = path.at[0], path.at[-1]-path.at[0]
        x, z = feet[side]["place"]
        return ((x-here[0])*way[0]+(z-here[2])*way[2])/path.distance
    if path.distance >= .1 and abs(path.along) < .5:
        # Sideways: the near foot opens, the other closes. Legs do not cross.
        n = max(1, math.ceil(max(path.distance/.45, path.turned.sum()/SWIVEL)-.15))
        lead = "left" if math.sin(math.radians(path.heading-path.yaw.mean())) > 0 else "right"
        order = [lead, OTHER[lead]]*n
        if last and order[-1] != last:
            order.pop()
        return n, [(s, (k//2+1)/n, (k+1)/(2*n)) for k, s in enumerate(order)]
    n = max(1, math.ceil(float(path.effort.sum())-.3))
    while path.distance/n > (.6 if n == 1 else STRIDE):          # A single step starts and ends at rest.
        n += 1
    path.steps(n)
    if free:
        first = OTHER[free]
    elif path.distance >= .1:
        # The foot behind goes first. From a stand it is the one on the inside of the turn.
        first = "left" if path.faces(1./n)-path.faces(0.) > 12 else "right"
        if abs(ahead("left")-ahead("right")) > .03:
            first = min(SIDES, key=ahead)
    else:
        first = "left" if path.yaw[-1] > path.yaw[0] else "right"
    if last and (first if n % 2 else OTHER[first]) != last:
        # Arrive on the foot that the next pose stands on.
        if free or path.distance >= .1 and abs(ahead("left")-ahead("right")) > .12:
            n += 1
        else:
            first = OTHER[first]
    order = [first if k % 2 == 0 else OTHER[first] for k in range(n if last else n+1)]
    return n, [(s, min(1., (k+1)/n), min(1., (k+.5)/n)) for k, s in enumerate(order)]


def _leaving(ahead):
    """Degrees a foot has rolled when it leaves: up on its toes, or backwards off its heel."""
    return ROLL*ahead+14.*(1-ahead) if ahead >= 0 else BACK_ROLL*ahead+14.*(1+ahead)


def _gait(scene, path, feet, final, free, last, ground):
    """Plan one journey: its tracks, its swings, and its number of steps and the frames they need if there are too few."""
    import numpy as np
    n, falls = _order(path, feet, free, last)
    path.steps(n)
    end, wait = len(path.q)-1, path.wait
    where = np.array([path.where(q) for q in path.q])
    going = np.gradient(where[:, [0, 2]], axis=0)

    def towards(frame, facing):
        """1 walking ahead, -1 backwards, 0 sideways or on the spot, as a foot with this heading sees it."""
        x, z = going[min(end, frame)]
        size, a = math.hypot(x, z), math.radians(facing)
        return (x*math.sin(a)+z*math.cos(a))/max(size, .006)

    def target(side, q):
        (x, _, z), facing = path.where(q), path.faces(q)
        wide = SIDES[side]*(WIDTH-(WIDTH-TRACK)*min(1., abs(towards(path.when(q), facing))))
        a = math.radians(facing)
        return _foot((x+wide*math.cos(a), z-wide*math.sin(a)), ground, facing+5*SIDES[side])
    lands = []
    for k, (_, _, q) in enumerate(falls):
        land = path.when(q)
        if q > .999 and k:
            # The closing foot comes down as the body arrives, so that both stand when the next pose begins.
            land = min(end, max(min(end-2, lands[-1]+round(.95*max(12, lands[-1]-(lands[-2] if k > 1 else wait)))),
                                lands[-1]+QUICKEST))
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
        leave.update(lift=max(since+1, leave["land"]+1, land-swing), over=since)
        if free and not k and leave["height"] > ground+.04:
            leave.update(lift=wait+1, roll=leave["pitch"])           # It is in the air already.
        foot = dict(final[side]) if k >= len(falls)-(1 if last else 2) else target(side, place)
        ahead = towards(land, foot["yaw"])
        size = min(1., (place-(falls[k-1][1] if k else 0.))*path.distance/.5)
        flat = max(0, min(FLATTEN, end-land-1)) if not foot["pitch"] else 0
        foot.update(land=land, flat=flat, strike=-size*(STRIKE if ahead > 0 else BACK_STRIKE)*ahead if flat else 0.)
        leave.setdefault("roll", _leaving(towards(leave["lift"], leave["yaw"])))
        stances[side].append(foot)
        swings.append(dict(side=side, leave=leave, land=foot))
    if last:
        _rest(path, stances, swings, OTHER[last], final, lands[-1], end, towards, ground)
    return _tracks(scene, path, where, stances, swings, not last), swings, hurry and (len(falls), hurry)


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


def _roll(stance, end):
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
        early = round(.28*(done-stance["land"])) if stance["over"] > stance["land"]+6 else 0
        start = max(stance["land"]+stance["flat"]+2, stance["over"]-early) if early else done-5
        start = max(stance["land"], min(done-1, start))
    return pitch+(goal-stance["pitch"])*np.clip((t-start)/max(1, done-start), 0., 1.)**1.7


def _tracks(scene, path, where, stances, swings, closing):
    """Lower the pelvis and raise the heels until every leg reaches in every frame."""
    import numpy as np
    from motion_keys_solve import SIDES as LEGS, apply, body, foot_height
    count, first = len(where), int(path.frames[0])
    end, yaw = count-1, np.array([path.faces(q) for q in path.q])
    sway, sweep, low, high = _rhythm(path, swings, end, closing)
    side = np.radians(yaw)
    p = np.stack((where[:, 0]+sway*np.cos(side), where[:, 1], where[:, 2]-sway*np.sin(side)), axis=1)
    turned = body(yaw+sweep, *scene.goal[first:first+count, 1:].T)
    hips = {s: p+apply(turned, scene.rest[LEGS[s]["leg"][0]]) for s in SIDES}
    full = LEG*sum(float(np.linalg.norm(scene.rest[j])) for j in LEGS["left"]["leg"][1:])

    def need(s, t, x, low, z, pitch):
        """How far the pelvis has to come down for this leg to reach."""
        flat = (hips[s][t, 0]-x)**2+(hips[s][t, 2]-z)**2
        return hips[s][t, 1]-low-foot_height(body(0.*pitch, pitch), pitch)-np.sqrt(np.maximum(0., full**2-flat))

    def standing(s, stance, pitch):
        return need(s, np.arange(stance["land"], stance["land"]+len(pitch)), *np.array([_ankle(stance, v) for v in pitch]).T, pitch)
    rows = [(s, stance, _roll(stance, end)) for s in SIDES for stance in stances[s]]
    asked = np.full(count, -1.)
    for s, stance, pitch in rows:
        # The leg in front decides how low the body has to go.
        front = len(pitch) if "lift" not in stance else max(stance["flat"]+1, 2*len(pitch)//5)
        span = slice(stance["land"], stance["land"]+front)
        asked[span] = np.maximum(asked[span], standing(s, stance, pitch)[:front])
    drop = _bob(asked, low, high, end)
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
    feet = {s: _swung(swings, s, [(stance, pitch) for side, stance, pitch in rows if side == s], count) for s in SIDES}
    for s, track in feet.items():
        asked = np.maximum(asked, need(s, np.arange(count), *track[:, :3].T, track[:, 4]))
    p[:, 1] -= _bob(asked, low, high, end)
    return dict(pelvis=p, heading=yaw+sweep, feet=feet, twist=-1.7*sweep)


def _rhythm(path, swings, end, closing):
    """The body shifts over the standing foot, the hips turn with the leg that swings, and nobody keeps one height."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    steps = [row for row in swings if "rest" not in row]
    size = min(1., path.distance/max(1, len(steps)-closing)/.6) if path.distance >= .1 else 0.
    shift, sweep, low, high = {0: 0., end: 0.}, {0: 0., end: 0.}, {}, {}
    for k, row in enumerate(steps):
        lift, land, sign = row["leave"]["lift"], row["land"]["land"], SIDES[row["side"]]
        if 0 < (lift+land)//2 < end:
            shift[(lift+land)//2] = -.02*sign
        if land > lift+3:
            # The first and the closing step start or end at rest, so there the body only stays up.
            high[(lift+land)//2+1] = -.006*size if k and not (closing and k == len(steps)-1) else 0.
        if closing and k == len(steps)-1 or land >= end-1:
            continue
        sweep[land] = -4.5*sign*size*path.along
        low[land+1] = .003+.009*size
    return [PchipInterpolator(sorted(keys), [keys[f] for f in sorted(keys)])(np.arange(end+1)) for keys in (shift, sweep)]+[low, high]


def _bob(need, low, high, end):
    """The body is lowest just after a landing and vaults over the standing leg. Never above what the legs allow."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    keys = {0: max(0., need[0]), end: max(0., need[-1]), **high, **{f: max(v, need[max(0, f-3):f+4].max()) for f, v in low.items()}}
    drop, soft = PchipInterpolator(sorted(keys), [keys[f] for f in sorted(keys)])(np.arange(end+1)), [.1, .2, .4, .2, .1]
    if end > 4:
        drop = np.convolve(np.pad(drop, 2, mode="reflect", reflect_type="odd"), soft, mode="valid")
    # What is still missing is added softly: the largest value around each frame, then a moving average as wide.
    wide = np.pad(np.maximum(need-drop, 0.), 4, mode="edge")
    most = np.array([wide[max(0, i-2):i+3].max() for i in range(len(wide))])
    return drop+np.convolve(most, soft, mode="same")[4:-4]


def _swung(swings, side, rows, count):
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
        way[:, 1] += (.3*abs(last[1]-first[1])+.03*min(1., far/.1)+.03*min(1., far/1.1))*np.sin(np.pi*u)**1.25
        up, down = first[4], last[4]
        way[:, 4] = PchipInterpolator([0., .12, .5, .8, 1.], [up, 1.05*up, .3*up+.1*down, .9*down, down])(u)
        track[a+1:b] = way
    return track


def _hangs(poses, start, end, side):
    """A hand swings along unless it has something to do."""
    key, hangs = side+"Hand", True
    for row in poses[:start+1]:
        if key in row:
            hangs = "position" not in row[key]
        elif "pose" in row:
            hangs = True
    return hangs and not any(key in row for row in poses[start+1:end+1])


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


def expand(args, scene=None):
    """Return the request with its footsteps written out, and notes on what could not be stepped.

    scene() gives the solver after it placed the pelvis of the request as written. It knows every heading, also those that
    a pose leaves out, and where every placed foot stands.
    """
    if not any(p.get("move") in ("walk", "turn") for p in args["poses"]):
        return args, []
    import motion_keys_solve as solver
    poses, ground, notes = [dict(p) for p in args["poses"]], args.get("groundMetres", 0.), []
    scene, extra, gaits, stand, done = scene() if scene else solver.scene(args), {}, [], {}, 0
    frames, held = [p["frame"] for p in poses], args.get("contacts", ())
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
    for a, b, p, q in zip(poses, poses[1:], at, at[1:]):
        if b.get("move") in ("walk", "turn") and not a.get("move") and p and q and math.dist(p[::2], q[::2]) > .5:
            notes.append(f"No steps from frame {a['frame']} to {b['frame']}, although the body travels "
                         f"{math.dist(p[::2], q[::2])*args.get('characterScale', 1.):.1f} m. move says how the body leaves a pose. "
                         f"Put move={b['move']} on frame {a['frame']}, where the way starts.")
    still = {i for i in range(len(poses)-1) if at[i] and at[i+1] and math.dist(at[i][::2], at[i+1][::2]) < 1e-3
             and abs(scene.yaw[frames[i+1]]-scene.yaw[frames[i]]) < 1.}
    # The chest may only turn against the hips if the caller leaves its twist alone.
    twists = "base" not in args and not any(
        p.get("spine", {}).get("twistDegrees") or "source" in p.get("pose", {}) for p in poses)
    for start, end in _groups(poses, still):
        rows, first, final_frame = poses[start:end+1], frames[start], frames[end]
        between = f"between frames {first} and {final_frame}"
        if None in at[start:end+1]:
            notes.append(f"No steps {between}: every pose of a walk or turn needs pelvis.position.")
            continue
        if any(f["startFrame"] < final_frame and first < f["endFrame"] for f in args.get("ballistic", ())):
            notes.append(f"No steps {between}: a flight lies inside.")
            continue
        path = _Path(rows, scene.yaw[frames[start:end+1]])
        if path.distance < .1 and path.turned.sum() < 20:
            continue
        for side in SIDES:
            # A foot stays where the last pose or journey left it. It never jumps under the body.
            for i in range(done, start+1):
                stand[side] = seen(i, side) or stand.get(side)
            stand[side] = stand[side] or standing(*scene.own_foot(side, first))
            if seen(start, side) is None:
                rows[0][side+"Foot"] = _key(stand[side])
            if any(c["joint"] == side+"-foot" and c["startFrame"] < final_frame and first < c["endFrame"]-1 for c in held):
                notes.append(f"A contact holds the {side} foot inside the steps {between}. End it before they start.")
        done = start+1
        (x, _, z), yaw, a = path.at[-1], path.yaw[-1], math.radians(path.yaw[-1])
        final = {s: _near(seen(end, s) or _foot((x+v*WIDTH*math.cos(a), z-v*WIDTH*math.sin(a)), ground, yaw+5*v), yaw)
                 for s, v in SIDES.items()}
        last = _alone(rows[-1])
        gait, swings, hurry = _gait(scene, path, {s: _near(stand[s], path.yaw[0]) for s in SIDES}, final, _alone(rows[0]), last, ground)
        steps = [row for row in swings if "rest" not in row]
        if hurry:
            notes.append(f"{hurry[0]} steps do not fit {between} ({path.distance*args.get('characterScale', 1.):.1f} m, {path.turned.sum():.0f} degrees). "
                         f"Give it about {hurry[1]} frames.")
        for row in rows[1:-1]:
            row.pop("support", None)
        for row in swings:
            side, other = row["side"], OTHER[row["side"]]
            put(first+row["leave"]["lift"], **{side+"Foot": _key(row["leave"])}, support=[other+"-foot@ground"],
                name=f"auto: {side} foot lifts")
            if "rest" not in row:
                put(first+row["land"]["land"], **{side+"Foot": _key(row["land"])}, name=f"auto: {side} foot lands",
                    support=[side+"-foot@ground", other+"-foot@ground"])
        size = min(1., path.distance/max(1, len(steps)-(not last))/.62)*(
            1. if path.along > .5 else -.45 if path.along < -.5 else 0.)
        hands = [s for s in SIDES if path.distance > .3 and size and _hangs(poses, start, end, s) and not any(
            c["joint"] == s+"-hand" and c["startFrame"] <= final_frame and first < c["endFrame"] for c in held)]
        lean = sum(row.get("spine", {}).get("leanDegrees", 0.) for row in (rows[0], rows[-1]))/2
        for row in steps if last else steps[:-1]:
            # The arms go against the legs.
            land = row["land"]["land"]
            for hand in hands:
                put(first+land, **{hand+"Hand": dict(
                    space="pelvis", position=_swing(hand, size if hand != row["side"] else -size, lean), swings=True)})
            if twists and path.along > .5:
                put(first+land, spine=dict(twistDegrees=round(float(gait["twist"][land]), 2)))
        if twists and path.along > .5:
            for row in (rows[0], rows[-1]):
                row["spine"] = dict(row.get("spine", {}), twistDegrees=0.)
        for hand in hands:
            put(final_frame, **{hand+"Hand": dict(relax=True)})
        for side in SIDES:
            row = gait["feet"][side][-1]
            # The free foot of a body that stands on the other one has its own place.
            stand[side] = standing(row[:3], solver.body(row[3], row[4])) if last and side != last else final[side]
            if seen(end, side) is None:
                rows[-1][side+"Foot"] = _key(stand[side])
        gaits.append(dict(startFrame=first, endFrame=final_frame, pelvis=gait["pelvis"].tolist(),
                          heading=gait["heading"].tolist(), feet={s: gait["feet"][s].tolist() for s in SIDES},
                          falls=[[row["side"], first+row["land"]["land"]] for row in steps],
                          holds=_holds(first, gait["feet"], ground)))
    merged = dict(zip(frames, poses))
    for frame, fields in extra.items():
        if frame in merged:
            # What the caller wrote always wins, and the gait itself knows how the feet move.
            merged[frame].update({k: v for k, v in fields.items() if k not in merged[frame]
                                  and k not in ("name", "support", "leftFoot", "rightFoot")})
        else:
            merged[frame] = dict(fields, frame=frame, auto=True)
            merged[frame].setdefault("support", list(BOTH))
    result = dict(args, poses=[{k: v for k, v in merged[f].items() if k != "move"} for f in sorted(merged)])
    return (dict(result, gait=gaits) if gaits else result), notes
