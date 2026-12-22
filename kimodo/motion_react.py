"""How a body answers a blow, a push or a pull, on top of the poses it has.

The part that is hit goes first, the rest of the body follows after it, later and softer, and the feet catch what is left.
Nothing here is a simulation. It is what an animator would key: a direction, a strength and an order of body parts.
"""
import math

import numpy as np

from motion_keys_solve import ease

# Frames: one swing to and fro, how fast it dies away, how long the part waits. The heavier, the later and the slower.
HEAD, CHEST, HIPS, ARMS = (22., 8., 0.), (28., 11., 1.), (34., 12., 2.), (32., 12., 1.)
# Degrees of head, spine and pelvis at full strength, metres of the pelvis and of the hands that stay behind, metres it sinks.
BLOWS = dict(head=(50., 24., 9., .07, .24, .04), chest=(20., 28., 10., .10, .28, .04), belly=(24., 34., 9., .13, .22, .07),
             hips=(8., 14., 16., .14, .18, .05))
REGIONS = dict(head=("head", "forehead", "chin", "neck", "back-of-head", "cheek", "jaw"), belly=("belly", "ribs", "lower-back"),
               hips=("pelvis", "thigh", "knee", "shin", "foot"))
# Share of the strength that is used up before the feet have to move, and metres they are carried at full strength beyond it.
CARRIED = dict(hit=(.35, .75), push=(.15, 1.), pull=(.15, .9), bump=(.25, .55))
FIRST, LIFTED, PAUSE = 4, 8, 2                 # frames until a foot leaves, that it is in the air, that both stand between two steps
LONG = .4                                      # metres that two steps can carry. Farther takes a third.


def region(part):
    limb = part.partition("-")[2] if part.startswith(("left-", "right-")) else part
    return next((name for name, parts in REGIONS.items() if limb in parts), "chest")


def swing(t, period, fade):
    """A push that swings back and dies away, 1 at its farthest."""
    way = 2*np.pi/period
    top = math.atan(way*fade)/way
    x = np.maximum(t, 0.)
    return np.exp(-x/fade)*np.sin(way*x)/(math.exp(-top/fade)*math.sin(way*top))


def later(t, spec, start):
    """The same for a part that only follows: it starts softly."""
    period, fade, wait = spec
    x = t-start-wait
    return swing(x, period, fade)*(ease(x/3.) if wait else 1.)


def tipped(arm, force):
    """Pitch, yaw and roll that a force gives to what it meets at the end of this arm, both in the axes of the body. Length 0.6 to 1."""
    turn = np.cross(arm/max(np.linalg.norm(arm), 1e-6), force)
    size = np.linalg.norm(turn)
    if size < 1e-6:
        return np.zeros(3)
    return turn/size*(.6+.4*size)*[1., 1., -1.]


def steps(blow, feet, carried):
    """Which foot goes when and how far. The one that lies farther in the way of the push goes first."""
    if carried < .06:
        return []
    way = blow["way"]*[1., 0., 1.]
    way = way/max(np.linalg.norm(way), 1e-9)
    ahead = {side: float(at @ way) for side, at in feet.items()}
    first = "left" if ahead["left"] >= ahead["right"] else "right"
    order = [first, "right" if first == "left" else "left"]+([first] if carried > LONG else [])
    goals = (.6, 1., 1.) if len(order) == 3 else (1., 1.)
    rows, start, done = [], blow["frame"]+FIRST+(1 if region(blow["part"]) == "head" else 0), dict(left=0., right=0.)
    for side, goal in zip(order, goals):
        far = (goal-done[side])*carried
        end = start+LIFTED+int(round(5*max(0., far-.25)))
        rows.append(dict(foot=side, startFrame=start, endFrame=end, begin=done[side]*carried, reach=goal*carried, way=way))
        start, done[side] = end+PAUSE, goal
    return rows


def answer(blow, body, n):
    """The movement of one blow. `blow` has frame, part, way (unit vector in the scene), strength, kind and step. `body` tells where
    things are when it lands: axes of head, chest and pelvis, the place that is hit, neck, waist, both feet. Metres of the scene."""
    t, at, strength, kind = np.arange(n, dtype=float), blow["frame"], blow["strength"], blow.get("kind", "hit")
    zone = region(blow["part"])
    head, spine, hips, shift, lag, sink = np.array(BLOWS[zone])*strength
    slow = dict(hit=1., push=1.5, pull=1.6, bump=1.15)[kind]
    pace = lambda spec: (spec[0]*slow, spec[1]*slow, spec[2]+(2 if kind in ("push", "pull") else 0))  # noqa: E731
    force = {name: blow["way"] @ body[name] for name in ("head", "chest", "pelvis")}
    arm = {name: (blow["place"]-body[pivot]) @ body[name] for name, pivot in (("head", "neck"), ("chest", "waist"), ("pelvis", "waist"))}
    result = dict(pelvis=np.zeros((n, 3)), turn=np.zeros((n, 3)), spine=np.zeros((n, 3)), head=np.zeros((n, 3)),
                  hands={side: np.zeros((n, 3)) for side in ("left", "right")}, feet={side: np.zeros((n, 4)) for side in ("left", "right")})
    trunk = tipped(arm["chest"], force["chest"])
    if zone == "belly":
        # It folds around the blow: the hips are knocked away under a chest that stays.
        trunk = np.array([force["chest"][2]*-1., force["chest"][0]*.35, -.6*force["chest"][0]])
        trunk = trunk/max(np.linalg.norm(trunk), 1e-6)
    elif zone == "hips":
        trunk = -.8*tipped(np.array([0., 1., 0.]), force["chest"])
    if kind == "bump":
        trunk[1] *= 1.8
    if kind in ("push", "pull"):
        head, spine = .45*head, .9*spine
    chest = later(t, pace(CHEST), at)
    result["spine"] = chest[:, None]*(trunk*spine)[[0, 2, 1]]                                      # forward, to the left, turned left
    if zone == "head":
        whip = tipped(arm["head"], force["head"])
        result["head"] = later(t, pace(HEAD), at)[:, None]*(whip*head)[[1, 0, 2]]                  # turned left, down, to the left
    else:
        # The head stays behind for a moment and then follows more than it should.
        behind = later(t, pace(CHEST), at+4)
        result["head"] = (.55*behind-.35*chest)[:, None]*(trunk*spine)[[1, 0, 2]]
        if zone == "belly":
            result["head"][:, 1] += head*.6*later(t, pace(CHEST), at+2)*max(0., -force["chest"][2])
    way = blow["way"]*[1., 0., 1.]
    follow = later(t, pace(HIPS), at)
    swung = tipped(arm["pelvis"], force["pelvis"])*hips
    result["turn"] = follow[:, None]*(swung*[.3, 1., .3])[[1, 0, 2]]                               # yaw, pitch, roll
    used, most = CARRIED[kind]
    wish = blow.get("step", True)
    carried = 0. if wish is False else float(wish) if not isinstance(wish, bool) else max(0., strength-used)*most
    level = float(np.linalg.norm(way))
    plan = steps(blow, body["feet"], carried*(1. if not isinstance(wish, bool) else level))
    total = plan[-1]["reach"] if plan else 0.
    result["pelvis"] = (follow*(shift if not plan else .5*shift))[:, None]*way
    if plan:
        # The body goes first and the feet follow it, so it is ahead of the middle between them until the last one is down.
        x = np.clip((t-at-pace(HIPS)[2])/(plan[-1]["endFrame"]+2-at-pace(HIPS)[2]), 0., 1.)
        result["pelvis"] += (total*ease(x)**.85)[:, None]*plan[0]["way"]
    down = plan[-1]["endFrame"] if plan else at+8
    soft = lambda a, b: ease((t-a)/max(1, b-a))  # noqa: E731
    result["pelvis"][:, 1] -= (sink+.10*min(total, .5))*soft(at+2, down)*(1.-soft(down, down+20))
    for row in plan:
        x = np.clip((t-row["startFrame"])/(row["endFrame"]-row["startFrame"]), 0., 1.)
        far = row["reach"]-row["begin"]
        part = result["feet"][row["foot"]]
        part[:, :3] += (far*ease(x))[:, None]*row["way"]
        part[:, 1] += (.035+.09*far)*np.sin(np.pi*x)**1.5
        # Backwards the toes come down first, ahead the heel does.
        front = float(row["way"] @ body["pelvis"][:, 2])
        part[:, 3] += (10.+14.*min(far, .5))*np.sin(np.pi*x)*np.where(x < .5, 1., -front)
    slack, near = later(t, pace(ARMS), at), kind in ("push", "pull")             # who pushes stands between the arms
    for side, sign in (("left", 1.), ("right", -1.)):
        out = body["chest"][:, 0]*sign
        result["hands"][side] = (lag*slack)[:, None]*((-.4 if near else -.8)*way+[0., .45, 0.]+(.8 if near else .45)*out)
    result["told"] = dict(carriedMetres=round(total, 3), steps=[dict(foot=row["foot"], startFrame=row["startFrame"], endFrame=row["endFrame"],
                                                                    metres=round(row["reach"]-row["begin"], 3)) for row in plan])
    return result


def together(rows):
    """Several blows on one body add up."""
    if not rows:
        return {}
    total = {key: sum(row[key] for row in rows) for key in ("pelvis", "turn", "spine", "head")}
    return dict(total, **{key: {side: sum(row[key][side] for row in rows) for side in ("left", "right")} for key in ("hands", "feet")})


def shrunk(impulse, size):
    """The same in the metres of the reference body."""
    if size == 1 or not impulse:
        return impulse
    small = lambda feet: np.concatenate((feet[:, :3]/size, feet[:, 3:]), axis=1)  # noqa: E731
    return dict(impulse, pelvis=impulse["pelvis"]/size, hands={side: row/size for side, row in impulse["hands"].items()},
                feet={side: small(row) for side, row in impulse["feet"].items()})


def way_of(place, frame, back=2):
    """Where something moves just before it arrives, as a unit vector, and its speed in metres per second."""
    first = max(0, frame-back)
    step = place[frame]-place[first]
    size = float(np.linalg.norm(step))
    return (step/size if size > 1e-6 else None), size*30/max(1, frame-first)

