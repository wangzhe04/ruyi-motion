"""How a body would do it: stand and stretch, go up on the toes, bend, squat, kneel, step or turn.

A request says where a hand goes or what the eyes look at. Here whole ways of getting there are weighed against each other, one way for a whole stretch of
poses, before any step is planned. Where a pose says `way`, the body that it leaves out is filled in like that. Elsewhere nothing is moved: the answer says
which way a person would take, why, and what to write for it. What the request says about the body itself is never questioned.

Every way has one number, how far it goes. The other joints follow in fixed shares and the arm closes the rest. What a posture costs stands in
motion_prices.json, in steps. Prices only choose from the list of ways and never invent one, so what is not on the list has to be told as not tried.

The body is flat, seen from the side, in the size of the reference skeleton. The way out to a side is worked in as a turn of the trunk. Of obstacles only the feet know: nobody steps
into a table or through it. What the arm and the trunk pass on their way is not looked at yet."""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

import motion_rules

TABLE = json.loads(Path(__file__).with_name("motion_prices.json").read_text("utf8"))
WAYS, JOINTS, GAZE = TABLE["ways"], TABLE["joints"], TABLE["gaze"]
V = {name: row["value"] for name, row in TABLE["values"].items()}
D, G, MASS, NEVER = np.pi/180, 9.81, 72., 1e6
# Metres of the reference skeleton (motion_rigs.py): ankle above the floor, shin, thigh, hip joint to pelvis, upper arm, elbow to the middle of the palm.
ANKLE, SHIN, THIGH, HIP, UPPER, LOWER, KNEE = .071, .4230, .4323, .0843, .2874, .3586, .05
ARM, SHOULDER, STEP, STANDS = UPPER+LOWER, .1643, .7, 1.
DROP = .5                                      # seconds to go down, when the feet have arrived
UPRIGHT_TRUNK = 10                             # degrees: up to here the arm does it and the trunk has no share
# Degrees of these parts are the posture. Shin and thigh from upright, pelvis and back forward, the upper arm from hanging, the elbow from straight.
PARTS = "shin", "thigh", "pelvis", "back", "heel", "collarAhead", "collarUp", "arm", "elbow"
STRAINED = [name for name, row in JOINTS.items() if "carries" in row]
TRIED = "A way with the other hand or both, a hand or a knee to lean on, a seat or something to stand on was not tried."
SAYS = dict(stand="stands and stretches", tiptoe="goes up on the toes", bend="bends down", squat="squats", kneel="kneels on one knee")
NOUN = dict(stand="Standing", tiptoe="Going up on the toes", bend="Bending down", squat="Squatting", kneel="Kneeling")
REFUSED = " Written out here it brought another fault, so no poses are given."
UNVERIFIED = " The proposed poses were not fully checked. Keep the current motion and review this reach separately."


def column(name, rows=JOINTS, other=0.):
    return np.array([row.get(name, other) for row in rows.values()], float)


USUAL, LOW, HIGH, PER = (column(name) for name in ("usual", "low", "high", "perSecond"))
CARRIES, EFFORT = (np.array([JOINTS[name][key] for name in STRAINED], float) for key in ("carries", "effort"))
AT = np.array([list(JOINTS).index(name) for name in STRAINED])
GROWS = np.array([name in ("shoulder", "back", "hip", "knee") for name in STRAINED], float)     # An effort costs more far from the usual angle.


def lasting(seconds):
    return V["moment"]+seconds**V["lasting"]


# The flat body ------------------------------------------------------------------------------------------------------------------------------

def rod(a):
    return np.stack((np.sin(a), np.cos(a)), -1)


def points(q, kneels):
    """Where the joints are, [ahead, up] from the ankles of a stand, or from the knee on the floor."""
    shin, thigh, pelvis, back, heel, ahead, up, arm, elbow = q.T*D
    c, s, ball = np.cos(heel), np.sin(heel), (-.132, ANKLE-.02)
    p = dict(ankle=np.stack((.132+c*ball[0]+s*ball[1], .02-s*ball[0]+c*ball[1]), -1))
    p["knee"] = np.where(kneels, [0., KNEE], p["ankle"]+SHIN*rod(shin))
    p["hip"] = p["knee"]+THIGH*rod(-thigh)
    p["pelvis"] = p["hip"]+HIP*rod(pelvis)
    p["waist"] = p["pelvis"]+.050*rod(pelvis)
    p["chest"] = p["waist"]+.0713*rod(pelvis+.3*back)+.0755*rod(pelvis+.65*back)
    top = pelvis+back
    u, f = rod(top), np.stack((np.cos(top), -np.sin(top)), -1)
    p["yoke"] = p["chest"]+.2324*u
    p["shoulder"] = p["yoke"]+.16*np.sin(ahead)[:, None]*f+.16*np.sin(up)[:, None]*u
    p["neck"] = p["chest"]+.263*u
    p["head"] = p["neck"]+.18*u
    a = arm-top
    p["elbow"] = p["shoulder"]+UPPER*np.stack((np.sin(a), -np.cos(a)), -1)
    p["wrist"] = p["elbow"]+.2713*np.stack((np.sin(a+elbow), -np.cos(a+elbow)), -1)
    p["palm"] = p["elbow"]+LOWER*np.stack((np.sin(a+elbow), -np.cos(a+elbow)), -1)
    return p


def masses(p, hands):
    """Shares of the body and where they are: the arm that reaches, the other one, trunk, thighs, shins, feet."""
    arm = [(.027, p["shoulder"]+.577*(p["elbow"]-p["shoulder"])), (.016, p["elbow"]+.457*(p["wrist"]-p["elbow"])), (.006, p["palm"])]
    other = arm if hands == 2 else [(m, p["yoke"]-[0., .30]) for m, _ in arm]
    trunk = [(.275, p["pelvis"]+.35*(p["chest"]-p["pelvis"])), (.160, p["chest"]+.5*(p["neck"]-p["chest"])), (.069, p["head"])]
    return arm, other, trunk, [(.284, p["hip"]+.41*(p["knee"]-p["hip"]))], [(.086, p["knee"]+.44*(p["ankle"]-p["knee"]))], [(.028, np.broadcast_to([.05, .03], p["palm"].shape))]


def balance(p, force, hands):
    """How far ahead of the ankles the floor has to push so that weight and hand force do not tip the body."""
    held = sum(m*at[:, 0] for part in masses(p, hands) for m, at in part)*MASS*G
    return (held-force[1]*p["palm"][:, 0]+force[0]*p["palm"][:, 1])/(MASS*G-force[1])


def costs(q, kneels, force, hands, tau):
    """What a posture costs, one column for every joint and then one for every effort. force is what pulls at the palm, [ahead, up] in newtons."""
    p, legs = points(q, kneels), float(not kneels)
    arm, other, trunk, thighs, shins, _ = masses(p, hands)

    def turns(at, parts, share=1.):
        weight = G*MASS*sum(m*(x[:, 0]-p[at][:, 0]) for m, x in parts)
        return weight+share*(force[0]*(p["palm"][:, 1]-p[at][:, 1])-force[1]*(p["palm"][:, 0]-p[at][:, 0]))
    knee = q[:, 0]+q[:, 1]
    # Deep down the thighs lie on the calves and carry some of it.
    rests = 1-.6*np.clip((knee-110)/30, 0, 1)*legs
    upper = arm+other+trunk
    loads = np.stack((turns("shoulder", arm, 1/hands), turns("elbow", arm[1:], 1/hands),
                      turns("waist", arm+other+[(.165, p["waist"]+.45*(p["chest"]-p["waist"]))]+trunk[1:])*(1+rests)/2, turns("hip", upper)*(1+rests)/2,
                      -legs*turns("knee", upper+thighs)*rests, .5*legs*turns("ankle", upper+thighs+shins)), -1)
    rise = p["shoulder"]-p["palm"]
    far = np.linalg.norm(rise, axis=1)
    # A bent knee lets the hip and the ankle bend farther.
    bent = np.full(len(q), 90.) if kneels else knee
    over = balance(p, force, hands)
    if kneels:
        over = .045+.5*np.maximum(0, over-.30)+.5*np.minimum(0, over+.10)
    angles = np.stack((far/ARM-.12*(np.maximum(0, rise[:, 1])/far)**2, q[:, 7], q[:, 8], q[:, 5], q[:, 6], q[:, 3], q[:, 1]+q[:, 2]-55*np.clip(bent/110, 0, 1),
                       knee*legs+10*(1-legs), (q[:, 0]-q[:, 4]-10*np.clip(bent/60, 0, 1))*legs+3*(1-legs), q[:, 4], over), -1)
    away = np.abs(angles-USUAL)/np.where(angles >= USUAL, HIGH-USUAL, USUAL-LOW)
    joints = PER*(tau[:, None]*(.1*away**2+.9*away**4)+V["beyond"]*np.maximum(0, away-1)**2)
    used = np.abs(loads)/CARRIES
    far = 1+GROWS*np.abs(angles[:, AT]-USUAL[AT])/(HIGH[AT]-USUAL[AT])
    return np.concatenate((joints, tau[:, None]*EFFORT*far*(used**2+3*(np.maximum(0, used-.6)/.4)**2+30*np.maximum(0, used-1)**2)), -1), p


def arms(q, kneels, ahead, high):
    """The arm closes on the palm. Says how far the target is beyond a nearly straight arm, too."""
    p = points(q, kneels)
    way = np.stack((ahead, high), 1)-p["shoulder"]
    far = np.linalg.norm(way, axis=1)
    r = np.clip(far, .2, .968*ARM)
    elbow = np.pi-np.arccos(np.clip((UPPER**2+LOWER**2-r**2)/(2*UPPER*LOWER), -1, 1))
    q[:, 8] = elbow/D
    q[:, 7] = ((np.arctan2(way[:, 0], -way[:, 1])-np.arctan2(LOWER*np.sin(elbow), UPPER+LOWER*np.cos(elbow)))/D+q[:, 2]+q[:, 3]+180) % 360-180
    return far-.968*ARM, far > .2


def shape(way, people=True):
    """How far a way goes and what its joints share. Since rules 64 a squat is the one of recorded people: deeper knees and a trunk that leans by about 40 degrees, not by 70."""
    row = WAYS[way]
    return {**row, **row["people"]} if people and motion_rules.rule() >= 64 and "people" in row else row


def unfold(way, s, ahead, high, force, hands, trunk=None, people=True):
    """The whole body for one number: fixed shares, the shins tipped until the weight is over the feet, then the arm.
    trunk: degrees of pelvis and back that somebody wrote for a squat, nan where not. What is left open goes on with the number, and so do the knees."""
    row, kneels = shape(way, people), "knee" not in WAYS[way]
    q = np.zeros((len(s), 9))
    for name, (rest, share) in row["shares"].items():
        q[:, PARTS.index(name)] = rest+share*s
    if trunk is not None and way == "squat":
        pelvis, back = trunk.T
        q[:, 2] = np.where(np.isfinite(pelvis), pelvis, np.where(np.isfinite(back), np.clip(s-back, -20, 60), q[:, 2]))
        q[:, 3] = np.where(np.isfinite(back), back, np.where(np.isfinite(pelvis), np.clip(s-pelvis, -20, 60), q[:, 3]))
    q[:, 5:7] = np.clip(q[:, 5:7], [-15, -6], [26, 33])
    if not kneels:
        knee = np.minimum(row["knee"][0]+row["knee"][1]*s, row["knee"][2]) if isinstance(row["knee"], list) else row["knee"]
        q[:, 0] = .33*knee
        for _ in range(4):
            q[:, 1] = knee-q[:, 0]
            arms(q, kneels, ahead, high)
            q[:, 0] -= (balance(points(q, kneels), force, hands)-.06)/.8/D
        q[:, 1] = knee-q[:, 0]
    short, folds = arms(q, kneels, ahead, high)
    return q, short, folds & (kneels | (np.abs(balance(points(q, kneels), force, hands)-.04) < .10))


def cheapest(way, ahead, high, tau, force=(0., 0.), hands=1, top=None, trunk=None, people=True):
    """The cheapest posture of this way for each target: 41 of them, then the gap halved three times. Always the same ones, so the same request gets the same answer."""
    (low, most), n = shape(way, people)["range"], len(ahead)
    top = most if top is None else top

    def tried(s, times):
        many = [np.tile(value, times) for value in (ahead, high, tau)]
        q, short, holds = unfold(way, s, *many[:2], force, hands, None if trunk is None else np.tile(trunk, (times, 1)), people)
        price = costs(q, "knee" not in WAYS[way], force, hands, many[2])[0].sum(1)
        return np.where(holds & (short < 0), price, NEVER), np.where(holds, short, NEVER)
    grid = np.linspace(low, top, 41)
    price, short = (a.reshape(41, n) for a in tried(np.repeat(grid, n), 41))
    first = lambda rows: (rows <= rows.min(0)+1e-9).argmax(0)  # noqa: E731
    k = np.where(price.min(0) < NEVER, first(price), first(short))
    s, best = grid[k], price[k, np.arange(n)]
    for halved in (2, 4, 8):
        near = np.clip(np.stack((s-(top-low)/40/halved, s+(top-low)/40/halved)), low, top)
        for t, c in zip(near, tried(near.ravel(), 2)[0].reshape(2, n)):
            s, best = np.where(c < best-1e-9, t, s), np.minimum(best, c)
    q, short, _ = unfold(way, s, ahead, high, force, hands, trunk, people)
    items, p = costs(q, "knee" not in WAYS[way], force, hands, tau)
    return dict(price=best, posture=q, items=items, pelvis=p["pelvis"], short=short)


def drop(way):
    """Seconds to go down, when the feet have arrived."""
    return WAYS[way].get("seconds", DROP)


def travel(far, spun):
    """Seconds for steps and for a turn of the feet, as quick as motion_steps.py plans them for somebody in a hurry: first one, then the other."""
    return (np.where(far > 1e-9, 8+17.5*far, 0.)+np.where(spun > 1, 10+.14*spun, 0.))/30


# One choice for a whole stretch --------------------------------------------------------------------------------------------------------------

def tables(ahead, high, tau, force, hands, places, trunk=None, people=True):
    """Every moment (rows) under every footing (columns), for every way. The same target is only worked out once."""
    said = [] if trunk is None else np.repeat(np.nan_to_num(trunk, nan=NEVER), ahead.shape[1], axis=0).T
    known, where = np.unique(np.stack((ahead.ravel(), np.repeat(high, ahead.shape[1]), np.repeat(tau, ahead.shape[1]), *said), 1).round(6), axis=0, return_inverse=True)
    own = None if trunk is None else np.where(known[:, 3:] == NEVER, np.nan, known[:, 3:])
    toll = {who: np.stack([np.broadcast_to(place.get(who, 0.), len(high)) for place in places], 1) for who in ("arm", "trunk")}

    def table(way, off=0., top=None):
        found = cheapest(way, known[:, 0]-off, known[:, 1], known[:, 2], force, hands, top, own, people)
        if people and own is None and shape(way) is not WAYS[way]:
            # When somebody squats was fitted to people once, with the squat of that time. How it is done does not change when.
            before = cheapest(way, known[:, 0]-off, known[:, 1], known[:, 2], force, hands, top, people=False)
            # What only a bent back reaches is still reached with one, and then for the whole stay: nobody changes from one squat to the other while being down.
            stoops = (before["price"] < NEVER) & (found["price"] >= NEVER)
            stoops = np.broadcast_to(stoops[where.ravel()].reshape(ahead.shape).any(0), ahead.shape).ravel()
            stoops = (np.bincount(where.ravel(), stoops, len(known)) > 0) & (before["price"] < NEVER)
            found = {key: np.where(stoops.reshape(-1, *[1]*(value.ndim-1)), before[key], value) for key, value in found.items()}
            reached = before["price"] < NEVER
            found["price"], found["hips"] = np.where(reached, before["price"], found["price"]), np.where(reached, before["pelvis"][:, 1], found["pelvis"][:, 1])
        found["pelvis"][:, 0] += off
        found["price"] = np.where(known[:, 0] < .2, NEVER, found["price"]+WAYS[way].get("perSecond", 0.)*known[:, 2])
        found["upright"] = np.full(len(known), top is not None)
        found = {key: value[where.ravel()].reshape(*ahead.shape, *value.shape[1:]) for key, value in found.items()}
        # An arm swings far to the side by itself. A trunk that helps has to face the thing.
        return dict(found, price=found["price"]+toll["trunk" if top is None else "arm"])

    def best(tries):
        pick = np.argmin([one["price"] for one in tries], 0)[None]
        return {key: np.take_along_axis(np.stack([one[key] for one in tries]), pick.reshape(*pick.shape, *[1]*(tries[0][key].ndim-2)), 0)[0] for key in tries[0]}
    # Who goes down on a knee puts it where it suits, 10 cm on either side.
    return {way: best([table(way, off) for off in (0., -.1, .1)] if "knee" not in row else [table(way, top=UPRIGHT_TRUNK), table(way)] if way == "stand" else [table(way)]) for way, row in WAYS.items()}


def route(found, ways, places, gaps, load, last, feet, begin=0):
    """The cheapest way through the stretch. Going down, stepping and every change is paid once, coming up again by the metre."""
    plans = [(way, k) for way in ways for k in range(len(places))]
    price = np.concatenate([found[way]["price"] for way in ways], 1)
    height = np.concatenate([found[way].get("hips", found[way]["pelvis"][..., 1]) for way in ways], 1)
    at, start = np.array([places[k]["shift"] for _, k in plans]), np.array([WAYS[way]["start"] for way, _ in plans])
    stride, crosses = np.array([places[k].get("stride", STEP) for _, k in plans]), np.array([way not in ("stand", "bend") for way, _ in plans])
    down, knee = np.array([drop(way) for way, _ in plans]), np.array(["knee" not in WAYS[way] for way, _ in plans])
    kind, turned = np.array([list(WAYS).index(way) for way, _ in plans]), np.array([places[k]["turn"] for _, k in plans])
    up = V["rise"]*(1+3*load/MASS)*np.where(kind == list(WAYS).index("kneel"), 2., 1.)

    def change(from_at, from_turn, from_kind, gap, foot):
        far, spun = np.abs(at-from_at), np.abs(turned-from_turn)
        # Feet that turn are on their way already, so a turn and a step are not paid twice.
        toll = np.maximum(np.ceil(np.maximum(0, far-1e-9)/stride)*V["step"], np.where(spun > 1, np.where(spun > 90, 1.5, 1.)*V["turn"], 0.))
        moves = (far > 1e-9) | (spun > 1)
        toll = toll+np.where(kind != from_kind, start, 0.)+np.where(moves | (kind != from_kind), V["change"], 0.)
        # Nobody shuffles by less than 15 cm, and steps and turns take their time. Who goes down waits for the feet, and who is down gets up first.
        return np.where((far > 1e-9) & (far < .149) | moves & (travel(far, spun)+np.where(crosses | (spun > 60), down, 0.)+DROP*(from_kind != 0) > gap+1e-6)
                        | knee & (kind != from_kind) & (down > gap+1e-6) | moves & (foot != "") | (foot == "written") & ((at != 0) | (turned != 0)), NEVER, toll)
    total = change(0., 0., begin, gaps[0], feet[0])+price[0]
    # Who has just done the same keeps to that way.
    total = total-np.where((kind == last) & (kind != 0) & (kind != begin), V["change"], 0.)
    back = []
    for k in range(1, len(price)):
        steps = np.stack([total[i]+change(at[i], turned[i], kind[i], gaps[k], feet[k])+up*np.maximum(0, height[k]-height[k-1, i]) for i in range(len(plans))])
        i = (steps <= steps.min(0)+1e-9).argmax(0)
        back.append(i)
        total = steps[i, np.arange(len(plans))]+price[k]
    total = total+up*np.maximum(0, STANDS-height[-1])
    path = [int((total <= total.min()+1e-9).argmax())]
    for i in back[::-1]:
        path.append(int(i[path[-1]]))
    return float(total.min()), [plans[i] for i in path[::-1]]


def choose(ahead, high, seconds, *, load=0., pull=(0., 0.), hands=1, places=None, gaps=None, last=None, shares=None, ways=tuple(WAYS), feet=None, begin=None, trunk=None, people=True):
    """One way for the whole stretch. ahead: metres from the ankles for every moment and footing, high: from the floor, seconds: how long it lasts in all, load: kilograms in the hand,
    pull: newtons at the hand beside the weight, [ahead, up]. gaps: seconds before each moment. last: the way that this body took just before. ways: which ones it may take.
    feet: for every moment "" if they may go, "held" if not on the way there, "written" if they stand where they stood at first.
    begin: the way that the body is in when the stretch begins. trunk: degrees of pelvis and back for every moment of a squat, nan where nobody wrote any.
    people: whether a squat keeps the back as straight as people do."""
    ahead, high = np.atleast_2d(np.asarray(ahead, float)), np.atleast_1d(np.asarray(high, float))
    n = len(high)
    places, gaps, feet = places or [dict(shift=0., turn=0.)], gaps if gaps is not None else [9.]*n, feet or [""]*n
    tau = lasting(seconds)*(np.full(n, 1/n) if shares is None else np.asarray(shares, float))
    force = (pull[0], pull[1]-G*load)
    found, last, begin = tables(ahead, high, tau, force, hands, places, trunk, people), list(WAYS).index(last) if last else None, list(WAYS).index(begin) if begin else 0
    total, path = route(found, ways, places, gaps, load, last, feet, begin)
    hurried = total >= NEVER/2
    if hurried:
        gaps = [99.]*n                                         # Is it only the time?
        total, path = route(found, ways, places, gaps, load, last, feet, begin)
    if total >= NEVER/2:
        # Nothing gets there. How near does the best one come?
        still = [k for k, place in enumerate(places) if not (place["shift"] or place["turn"])]
        goes = [foot != "written" and not all(feet[:k+1]) for k, foot in enumerate(feet)]
        short = np.stack([[found[way]["short"][k, slice(None) if goes[k] else still].min() for k in range(n)] for way in ways])
        hard = int(short.min(0).round(6).argmax())
        return dict(way=None, nearest=ways[int(short[:, hard].round(6).argmin())], hard=hard, short=max(float(short[:, hard].min()), 0.))
    moved = lambda k: places[k]["shift"] or places[k]["turn"]  # noqa: E731
    # The moment to tell about: where the body does something, and there the dearest.
    hard = int(np.argmax([found[way]["price"][k, i]+NEVER*(way != "stand" or bool(moved(i))) for k, (way, i) in enumerate(path)]))
    way, i = path[hard]
    others = []
    for other in ways:
        for still in (True, False):
            some = [k for k in range(len(places)) if bool(moved(k)) != still]
            if some and (other != way or still == bool(moved(i))):
                part = {key: value[:, some] for key, value in found[other].items()}
                price, route_ = route({other: part}, [other], [places[k] for k in some], gaps, load, last, feet, begin)
                if price < NEVER/2:
                    others.append((price, other, not still, np.max([part["items"][k, j] for k, (_, j) in enumerate(route_)], 0)))
    return dict(way=way, price=total, path=path, hard=hard, hurried=hurried, found=found, next=min(others, key=lambda row: row[0], default=None))


# Looking -------------------------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=256)
def spread(degrees, tau, parts):
    """How a turn is shared out so that one more degree costs the same everywhere, and what it costs."""
    rows = [GAZE[name] for name in parts]
    high, per = np.array([row["high"] for row in rows]), np.array([row["perSecond"] for row in rows])
    o = np.linspace(0, 1.6, 1601)
    slope = .2*o+3.6*o**3+2*V["beyond"]/tau*np.maximum(0, o-1)
    low, top = 0., 1e4
    for _ in range(60):
        rate = (low+top)/2
        turned = high*np.interp(rate*high/per, slope, o)
        low, top = (rate, top) if turned.sum() < degrees else (low, rate)
    share = turned/high
    price = float((per*(tau*(.1*share**2+.9*share**4)+V["beyond"]*np.maximum(0, share-1)**2)).sum())+sum(row.get("start", 0.) for row in rows)
    return price, dict(zip(parts, turned.tolist()))


def gaze(degrees, seconds, planted=False):
    """Eyes, neck, back and pelvis share a look to the side, or the feet turn first. Holding a look tires in step with its time, unlike a reach."""
    tau, best = V["moment"]+seconds, []
    for feet in (0, *(() if planted else range(30, 181, 15))):
        if feet <= degrees+1:
            left = max(0., degrees-feet)
            for parts in (("eyes", "neck", "back"), *([tuple(GAZE)] if not feet else [])):
                price, turned = spread(round(left, 3), round(tau, 6), parts)
                best.append((price+(V["turn"]*(1 if feet <= 90 else 1.5) if feet else 0.), feet, turned))
    price, feet, turned = min(best, key=lambda row: row[0])
    return dict(way="turn" if feet else "look", feet=feet, price=price, turned=turned)


# What a request leaves open ------------------------------------------------------------------------------------------------------------------

SIDES = {"right": -1., "left": 1.}
FPS = 30
UPRIGHT = .9                                   # metres of the pelvis from which on somebody stands
ROOM = .24                                     # metres from the middle of the body to a table that one stands at
SIDEWAYS = .4                                  # metres of a step to the side or back
MOST = 24                                      # stretches of one request. Each takes a tenth of a second.
EASY = .3                                      # steps: nobody needs to hear how to do what costs less
HINGE = 20                                     # degrees of a lean from which on the hips take a share when both hands reach
UNEVEN = .25                                   # metres of height between two hands from which on one of them leads
SPAN = .9                                      # metres between two hands that one body serves at once
DEEP = "bend", "squat", "kneel"
WISHED = "pitchDegrees", "leanDegrees"         # what a squat takes from its pose, if it is written there
STOOPS = 45                                    # degrees: for a back that the engine bends farther than this it says what to write instead
SHIFTS = .35                                   # metres: hips written this much further out before a reach, and back after it, are no walk


def turned(v, yaw):
    """[left, ahead] of somebody who faces yaw, in the world, or the other way round for -yaw."""
    c, s = np.cos(yaw*D), np.sin(yaw*D)
    return np.array((v[0]*c+v[1]*s, v[1]*c-v[0]*s))


def alike(hand, other):
    """Whether two poses put a hand at the same place, by the words alone."""
    a, b = hand.get("position"), other.get("position")
    if a is None or b is None:
        return a is b and hand.get("relax") == other.get("relax")
    return hand.get("space", "world") == other.get("space", "world") and np.linalg.norm(np.array(a, float)-b) < .02


def stances(args, *, closed=None, stations=None):
    """For every pose where the feet are and which way they point if the request leaves the body open there, else None. What is left out of a pose stays as it was,
    and between two different places the body is on its way. stations: filled with the poses that write nothing but where an upright body stands. The trunk is open there."""
    poses, ground = args["poses"], args.get("groundMetres", 0.)
    said = [i for i, p in enumerate(poses) if "position" in p.get("pelvis", {}) or "pose" in p]
    stand, tilt, soles, found = dict(at=np.zeros(2), yaw=0., high=STANDS), {}, {}, []
    flights = [(row["startFrame"], row["endFrame"]) for row in args.get("ballistic", ())]
    tilted, at, height, was, down = {}, [], [], None, None

    def placed_by(pose):
        for key in ("anchor", "position"):
            if key in pose.get("pelvis", {}):
                return field(pose, "pelvis."+key)
        return field(pose, "pose.source" if "source" in pose["pose"] else "pose.preset")

    def where(i):
        pelvis, preset = poses[i].get("pelvis", {}), poses[i].get("pose", {}).get("preset")
        spot = pelvis.get("position")
        if spot is None:                                       # A preset stands up where the body is.
            return (*(stand["at"] if stand else (0., 0.)), STANDS) if preset in ("stand", "relaxed") else None
        return spot[0], spot[2], spot[1]-ground
    for i, p in enumerate(poses):
        pelvis = p.get("pelvis", {})
        if i in said:
            spot, was = where(i), stand
            stand = None if spot is None else dict(at=np.array(spot[:2]), yaw=(stand or dict(yaw=0.))["yaw"], high=spot[2])
        if "pose" in p:
            tilt = {}
        # Who names a way down is down from here on for as long as the hands stay.
        if i in said or "way" in p or down and any(key in p and not alike(p[key], down.get(key, {})) for key in ("leftHand", "rightHand")):
            down = p if motion_rules.rule() >= 64 and i not in said and p.get("way") in DEEP else None
        # Who asks for a squat and writes how far the trunk leans wants a squat that leans so far. Nothing of it lasts: the engine brings the body up again.
        wished = WISHED if down and down["way"] == "squat" else ()
        tilt = {**tilt, **{key: abs(row[key]) > 5 and key not in wished for row in (pelvis, p.get("spine", {})) for key in ("pitchDegrees", "rollDegrees", "leanDegrees", "sideDegrees") if key in row}}
        if stand and "yawDegrees" in pelvis:
            stand = dict(stand, yaw=pelvis["yawDegrees"])
        feet = [p[key]["position"] for key in ("leftFoot", "rightFoot") if "position" in p.get(key, {}) and p[key].get("space", "world") == "world"]
        if i in said:
            soles = {}
        soles = {**soles, **{key: p[key]["position"] for key in ("leftFoot", "rightFoot") if "position" in p.get(key, {}) and p[key].get("space", "world") == "world"}}
        if stand and len(feet) == 2:
            stand = dict(stand, at=(np.array(feet[0])+feet[1])[[0, 2]]/2)
        next_pose = next((j for j in said if j > i), None)
        later = where(next_pose) if next_pose is not None else (stand and (*stand["at"], stand["high"]))
        # Hips that sway by less than a hand's length stay over the feet. Since rules 63 a pose that asks for a way still counts as standing there.
        sways = .1 if stations is not None else .02
        gap = np.inf if later is None or not stand else np.abs(np.array(later)-(*stand["at"], stand["high"])).max()
        moves = bool(stand) and gap > sways
        if stations is not None and moves and i not in said and gap <= SHIFTS and min(later[2], stand["high"]) >= UPRIGHT and was and np.abs(np.array(later)-(*was["at"], was["high"])).max() <= sways:
            # Somebody wrote the hips a little further out before the reach, and back after it. That is no walk. The feet are where the body stands next.
            stand, moves = dict(stand, at=np.array(later[:2]), high=later[2]), False
        # A later pose that writes where the hips are then does not keep them from going down here.
        if down and moves and stations is not None and later and np.hypot(*(np.array(later[:2])-stand["at"])) <= SHIFTS and stand["high"] >= UPRIGHT:
            moves = False
        mine = {"position", "pitchDegrees", "rollDegrees", "anchor"} & pelvis.keys()-set(wished) or {"leanDegrees", "sideDegrees"} & p.get("spine", {}).keys()-set(wished)
        rests = any(part.startswith("pelvis") for part in p.get("support", ()))
        open_ = stand and not (mine or any(tilt.values()) or "pose" in p and p["pose"].get("preset") not in ("stand", "relaxed") or moves or rests or stand["high"] < UPRIGHT
                               or any(a <= p["frame"] <= b for a, b in flights))
        if stations is not None and stand and "position" in pelvis and not (mine-{"position"} or any(tilt.values()) or "pose" in p or feet or rests or stand["high"] < UPRIGHT
                                                                            or any(a <= p["frame"] <= b for a, b in flights)):
            stations[i] = dict(stand, planted="written", feet=soles, faces=True)
        if closed is not None:
            # Keep the source of an inherited lean, low pelvis or moving stance. A zero angle closes just its own pose.
            if "pose" in p:
                tilted.clear()
            if i in said:
                at = height = [placed_by(p)]
            if stand and len(feet) == 2:
                at = [field(p, side+"Foot.position") for side in SIDES]
            here = []
            for part, names in (("pelvis", ("pitchDegrees", "rollDegrees")), ("spine", ("leanDegrees", "sideDegrees"))):
                for key in names:
                    if key in p.get(part, {}) and key not in wished:
                        tilted.pop(key, None)
                        here.append(field(p, part+"."+key))
                        if tilt[key]:
                            tilted[key] = here[-1]
            if not open_:
                if {"position", "anchor"} & pelvis.keys():
                    here.append(placed_by(p))
                if not stand or stand["high"] < UPRIGHT:
                    here += height
                if "pose" in p and p["pose"].get("preset") not in ("stand", "relaxed"):
                    here.append(field(p, "pose.source" if "source" in p["pose"] else "pose.preset"))
                if moves and i not in said:
                    here += at + [placed_by(poses[next_pose])]
                here += list(tilted.values())
                if rests:
                    here.append(field(p, "support", joint="pelvis"))
                here += [dict(frame=a, endFrame=b+1, field="ballistic") for a, b in flights if a <= p["frame"] <= b]
                closed[i] = unique(here)
        found.append(dict(stand, planted="written" if feet else "held" if stays(args, i) else "", feet=soles, faces="yawDegrees" in pelvis) if open_ else None)
    return found


def stays(args, i):
    """Whether a foot is held where it is on the way to this pose."""
    frame, before = args["poses"][i]["frame"], args["poses"][max(0, i-1)]["frame"]
    return any(row["joint"].endswith("foot") and row["startFrame"] <= frame and before+1 < row["endFrame"] for row in args.get("contacts", ()))


def reaches(args, stands, things, n, asked, *, both=None, stations=None):
    """Stretches in which one hand has places in the world, the body is open and the other hand has nothing of the kind to do. A hand is only where a pose says so:
    between two such poses it is on its way, and only after the last one it stays. asked: the way of every pose. A stretch ends where that changes."""
    poses = args["poses"]
    windows = [*args.get("contacts", ()), *(h for obj in args.get("objects", ()) for h in obj.get("held", ()))]

    def ends(side, i, pose):
        """A bare stand ends a reach like relax, unless the hand still has to stay there."""
        hand, joint = side+"Hand", side+"-hand"
        if "pose" in pose or {"position", "relax"} & pose.get(hand, {}).keys():
            return True
        return (pose.get("way") == "stand" and (stands[i] or motion_rules.rule() >= 64 and "position" in pose.get("pelvis", {})) and hand not in pose and not any(part.split("@")[0] == joint for part in pose.get("support", ()))
                and not any(h["joint"] == joint and h["startFrame"] <= pose["frame"] < h["endFrame"] for h in windows))

    told = {side: [(i, p.get(side+"Hand", {})) for i, p in enumerate(poses) if ends(side, i, p)] for side in SIDES}

    def spot(row, i):
        at, space = row.get("position"), row.get("space", "world")
        frame = poses[i]["frame"]
        if at is None or space != "world" and (space not in things or frame >= len(things[space][1])):
            return None
        return np.array(at, float) if space == "world" else things[space][1][frame]+things[space][0][frame] @ np.array(at, float)

    def fixed(hold):
        """The body may travel with a moving handle. Only a stationary contact delays departure."""
        name, a, b = hold.get("object", "world"), hold["startFrame"], hold["endFrame"]
        return name == "world" or name in things and all(b <= len(track) and np.allclose(track[a:b], track[a], rtol=0, atol=1e-6) for track in things[name])

    def of(side, i):
        """What the poses say about this hand here. Between two places it is on its way, so it only counts where it was just told, stays the same or is held."""
        j, row = next(((j, row) for j, row in reversed(told[side]) if j <= i), (i, {}))
        then = next((row for j, row in told[side] if j > i), None)
        same = then is None or all(then.get(key) == row.get(key) for key in ("space", "position"))
        frame = poses[i]["frame"]
        return row if j == i or same or any(h["joint"] == side+"-hand" and h["startFrame"] <= frame < h["endFrame"] for h in windows) else {}

    if both is not None:
        # As in free(), the other hand can still be at a target from an earlier pose.
        held = {}
        for i in range(len(poses)):
            for side in SIDES:
                if ends(side, i, poses[i]):
                    if spot(poses[i].get(side+"Hand", {}), i) is None:
                        held.pop(side, None)
                    else:
                        held[side] = field(poses[i], side+"Hand.position")
            if len(held) == 2:
                both[i] = [held[side] for side in SIDES]

    def fixed_until(side, frame, limit):
        """Last fixed frame of this hand before its next target, including adjoining support windows."""
        for a, b in sorted((h["startFrame"], h["endFrame"]) for h in args.get("contacts", ()) if h["joint"] == side+"-hand" and fixed(h)):
            if a < limit and a <= frame+1 < b:
                frame = min(b-1, limit)
        return frame
    # Poses that only say how the trunk leans while the body is down for a hand. They count as a moment of that stretch.
    leans = {i for i, p in enumerate(poses) if motion_rules.rule() >= 64 and stands[i] and "way" not in p and ("pitchDegrees" in p.get("pelvis", {}) or "leanDegrees" in p.get("spine", {}))}
    joint = [] if stations is None else list(together(args, stands, stations, told, of, spot, asked, n, fixed_until, leans))
    joined = {run["keys"][0]: run for run in joint}

    for side in SIDES:
        # A hand that stays when the other one lets go has nothing new to say there, but the body goes on for it alone.
        rows = sorted([*told[side], *((run["later"], of(side, run["later"])) for run in joint if side in run["stays"]),
                       *((i, of(side, i)) for i in leans if side+"Hand" not in poses[i] and "position" in of(side, i))], key=lambda row: row[0])
        others, k = told["left" if side == "right" else "right"], -1

        def held_until(frame, limit, side=side):
            return fixed_until(side, frame, limit)

        def free(first, last):
            if stations is not None:                           # A hand that has left its place is no reason to give up the reach of the other one.
                other = "left" if side == "right" else "right"
                return all(stands[i] and spot(of(other, i), i) is None for i in range(first, last+1))
            return all(stands[i] and not any(spot(row, i) is not None for _, row in [one for one in others if one[0] <= i][-1:]) for i in range(first, last+1))
        while (k := k+1) < len(rows):
            i, row = rows[k]
            if spot(row, i) is None or not free(i, i):
                continue
            keys, wish = [i], asked[i]
            while k+1 < len(rows) and (there := spot(rows[k+1][1], rows[k+1][0])) is not None and free(i+1, rows[k+1][0]):
                stays = "way" not in poses[rows[k+1][0]] and np.linalg.norm(there-spot(row, i)) < .02
                if not stays and asked[rows[k+1][0]] != wish:
                    break                                      # A named way is for its pose, and for as long as the hand stays there.
                if (motion_rules.rule() >= 64 and wish == "auto" and not stands[i]["feet"] and
                        row.get("space", "world") == rows[k+1][1].get("space", "world") == "world" and
                        (np.linalg.norm((there-spot(row, i))[[0, 2]]) > 1.5 or
                         abs(turned((there-spot(row, i))[[0, 2]], -stands[i]["yaw"])[0]) > .8) and not any(
                            p.keys() & {"pelvis", "steps", "move", "leftFoot", "rightFoot"} for p in poses[i:rows[k+1][0]+1])):
                    break                                      # Distinct work sites need independent approach directions.
                k += 1
                i, row = rows[k]
                keys.append(i)
            end, later = poses[i]["frame"], rows[k+1][0] if k+1 < len(rows) else None
            release = None
            if later is None:
                stop = next((j for j in range(i+1, len(poses)) if not free(j, j)), len(poses))
                end = poses[stop]["frame"] if stop < len(poses) else n-1
                # On a thing that moves the place goes along.
                if row.get("space", "world") != "world":
                    keys += [j for j in range(i+1, stop) if spot(row, j) is not None]
            else:
                if poses[i].get("ease") == "hold":
                    end += int(.6*(poses[i+1]["frame"]-end))
                until = held_until(end, poses[later]["frame"])
                if until > end:
                    end = release = until
            meets = min((j for j in joined if j > i and (later is None or j <= later)), default=None)
            if meets is not None and np.linalg.norm(joined[meets]["spots"][0][side]-spot(row, i)) < .02:
                # The other hand comes to it. This one stays, and the body goes from the one stretch into the other.
                end, later, release = poses[keys[-1]]["frame"], meets, None
            held = [held_until(poses[a]["frame"], poses[b]["frame"]) for a, b in zip(keys, keys[1:])]
            at = dict(rows)
            points = [spot(rows[k][1] if j > i else at[j], j) for j in keys]
            yield dict(side=side, wish=wish, keys=keys, points=points, held=held, end=end, later=later, release=release)
    yield from joint


def together(args, stands, stations, told, of, spot, asked, n, fixed_until, leans):
    """Stretches in which both hands have places near each other: a box, a rail, a bar. One body has to serve both, so it goes to the middle between them.
    Only where a pose asks for a way. A stretch goes on with what the hands are at, also while it moves, until one of them lets go or the request writes the body.
    Where a pose writes the place of the body and nothing else about it, as before and after a walk, the feet stay there and only the trunk helps."""
    poses = args["poses"]

    def at(i, kept=False):
        """Where both hands are at this pose, or None."""
        if not asked[i] and not kept or not stands[i] and not (asked[i] == "auto" and i in stations):
            return None
        rows = {side: of(side, i) for side in SIDES}
        spots = {side: spot(row, i) for side, row in rows.items()}
        if any(p is None for p in spots.values()):
            return None
        span = spots["left"]-spots["right"]
        if np.linalg.norm(span) > SPAN:
            if (motion_rules.rule() < 64 or asked[i] != "auto" or not stands[i] or stands[i]["planted"]
                    or not i or abs(span[1]) > UNEVEN or np.linalg.norm(span) > 1.10
                    or turned(span[[0, 2]], -stands[i]["yaw"])[0] < .8
                    or not any((prev := spot(of(side, i-1), i-1)) is not None and
                               np.linalg.norm(prev-spots[side]) < .02 for side in SIDES)):
                return None
        return spots

    def goes_on(stop, i, before):
        """Where both hands are if the stretch goes on with this pose. A named way is for its pose, and since rules 64 for as long as both hands stay there, as with one hand."""
        if asked[stop] == asked[i]:
            return at(stop)
        now = at(stop, True) if motion_rules.rule() >= 64 and asked[i] in DEEP and "way" not in poses[stop] else None
        return now if now and max(np.linalg.norm(now[side]-before[side]) for side in SIDES) < .02 else None
    i, news = 0, {j for side in SIDES for j, _ in told[side]} | leans
    while i < len(poses):
        first = at(i)
        if first is None:
            i += 1
            continue
        keys, spots, stop, before = [i], [first], i+1, first
        while stands[i] and stop < len(poses) and stands[stop] and (now := goes_on(stop, i, before)) is not None:
            if stop in news or max(np.linalg.norm(now[side]-before[side]) for side in SIDES) > .02:
                keys.append(stop)
                spots.append(now)
                before = now
            stop += 1
        end = poses[stop]["frame"] if stop < len(poses) else n-1
        # While a hand stays where it is, the body stays too: up to the last pose that still has both, and as long as a contact or an ease keeps them there.
        last, release, stays, rests = poses[stop-1]["frame"], None, [], [*(poses[b-1]["frame"] for b in keys[1:]), poses[stop-1]["frame"]]
        if stop < len(poses):
            there = {side: spot(of(side, stop), stop) for side in SIDES}
            stays = [side for side in SIDES if stands[stop] and asked[stop] and there[side] is not None and stop not in {j for j, _ in told[side]}]
            stays = stays if len(stays) == 1 and any(p is None for p in there.values()) else []
            if poses[stop-1].get("ease") == "hold":
                last += int(.6*(poses[stop]["frame"]-last))
            until = max((fixed_until(side, last, poses[stop]["frame"]) for side in SIDES if stop in {j for j, _ in told[side]}), default=last)
            if until > last:
                last = release = until
        # One hand at the floor and one on the own knee: the body goes for the one that asks more of it, the other arm does the rest alone.
        lows = {side: min(s[side][1] for s in spots) for side in SIDES}
        lead = min(lows, key=lows.get) if max(abs(s["left"][1]-s["right"][1]) for s in spots) > UNEVEN else None
        yield dict(side=lead or "right", both=True, wish=asked[i], keys=keys, points=[s[lead] if lead else (s["left"]+s["right"])/2 for s in spots],
                   apart=None if lead else [float(np.linalg.norm((s["left"]-s["right"])[[0, 2]])) for s in spots],
                   held=[max([poses[b-1]["frame"], *(fixed_until(side, poses[b-1]["frame"], poses[b]["frame"]) for side in SIDES if np.linalg.norm(then[side]-now[side]) > .02)])
                         for b, now, then in zip(keys[1:], spots, spots[1:])],
                   end=last if stop < len(poses) else end, later=stop if stop < len(poses) else None, release=release, stays=stays, spots=spots, rests=rests,
                   **({} if stands[i] else dict(station=True)))
        i = stop


def solids(args, size):
    """What stands in the way of legs and belly, seen from above: [x, z] of two corners in the size of the reference. What moves is left out."""
    from motion_solids import Solid
    found = []
    for row in args.get("obstacles", ()):
        if "object" not in row and not row.get("ghost"):
            corners = np.asarray(Solid(row).corners)/size-[0., args.get("groundMetres", 0.), 0.]
            if corners[:, 1].min() < 1.4 and corners[:, 1].max() > .15:
                found.append((corners[:, [0, 2]].min(0), corners[:, [0, 2]].max(0), corners[:, 1].max()))
    return found


def blocked(boxes, start, end):
    """Whether somebody who goes there comes too near to a solid, nearer than where they started."""
    way = start+np.linspace(0, 1, 9)[:, None]*(end-start)
    far = [np.linalg.norm(np.maximum(np.maximum(low-way, way-high), 0), axis=1) for low, high, _ in boxes]
    # Who stands too near already may go along it or away, and out of a solid only for good.
    return any(row.min() < min(ROOM, row[0])-1e-6 or row[0] == 0 and row[-1] < ROOM for row in far)


def footings(points, high, stand, side, seconds, fixed, boxes=(), apart=None):
    """Where the feet can go for these targets: stay, step towards them, turn. How far from the shoulder each target is then, and what it costs to face it."""
    sign, local = SIDES[side], np.array([turned(p[[0, 2]]-stand["at"], -stand["yaw"]) for p in points])
    # apart: metres between two hands with their middle at the point. Then the chest faces the middle, and each arm goes out by what the hands are wider than the shoulders.
    shoulder, wide = (SHOULDER, 0.) if apart is None else (0., np.maximum(0., np.asarray(apart)/2-SHOULDER))
    bearing = np.degrees(np.arctan2(*local[np.linalg.norm(local, axis=1).round(6).argmax()]))
    turns = [0.] if fixed or stand["faces"] or abs(bearing) <= (60 if apart is None else 30) else [0., bearing]+[float(np.copysign(90, bearing))]*int(abs(bearing) > 100)
    found = []

    def faced(degrees):
        """Back and pelvis turn by as much as the arm or the trunk still needs."""
        return [spread(round(float(a), 1), round(lasting(seconds), 6), ("back", "pelvis")) if a > .05 else (0., {}) for a in degrees]
    for turn in turns:
        body = np.array([turned(p, -turn) for p in local])
        out = body-[sign*shoulder, 0.]
        far = np.linalg.norm(out, axis=1)
        way = out[far.round(6).argmax()]/max(far.max(), 1e-9)
        shifts = (np.arange(-8, int(20*far.max())+1)*.05).round(2)
        for shift in (0., *shifts):
            at = stand["at"]+turned(way*shift, stand["yaw"]+turn)
            if shift and blocked(boxes, stand["at"], at):
                continue
            left = out-way*shift
            reach = np.hypot(np.linalg.norm(left, axis=1), wide)
            if shift and (fixed or abs(shift) < .149 or reach.min() > 1.1 or shift < 0 and far.min() > .35):
                continue
            # Nothing lies inside the body, but a hand goes to the own ear, mouth or belt: the arm does that alone, wherever the feet are for it.
            inside = (np.abs(body[:, 0]-way[0]*shift) < .25) & (np.abs(left[:, 1]) < .2) & (high < 1.8)
            # An arm swings out to its own side by 80 degrees and across the chest by 35, and a trunk that leans leads by 25.
            own = inside & (high > .65) & (sign*left[:, 0] > -(shoulder+.12)) & (left[:, 1] > -.06)
            if not found:
                mine = own                                     # Seen from where one stands: the ear, and not a place in the room that one could go round.
            own, inside = own & mine, inside | mine            # And nobody steps so close to a far thing that it counts as their own ear.
            swing =np.degrees(np.arctan2(sign*left[:, 0], left[:, 1]))
            # Of two arms one always has to go across.
            across = np.maximum(np.maximum(0, swing-80), -35-swing) if apart is None else np.maximum(0, np.abs(swing)-35)
            aside = {who: np.where(own, 0., degrees) for who, degrees in dict(arm=across, trunk=np.maximum(0, np.abs(swing)-25)).items()}
            most = dict(arm=75, trunk=40)
            turned_ = {who: faced(degrees) for who, degrees in aside.items()}
            found.append(dict(shift=float(shift), turn=abs(turn), high=stand["high"], feet={} if shift or turn else stand["feet"], stride=STEP if way[1]*np.sign(shift) > .7 else SIDEWAYS, yaw=stand["yaw"]+turn, ahead=np.where(own, .3, np.where(inside, 0., np.maximum(reach, .2))), at=at,
                              twist={who: [{part: float(sign*np.sign(w))*a for part, a in parts.items()} for w, (_, parts) in zip(swing, rows)] for who, rows in turned_.items()},
                              **{who: np.array([price/len(points) if a <= most[who] else NEVER for a, (price, _) in zip(aside[who], rows)]) for who, rows in turned_.items()}))
    return found


def load_of(args, side, first, end):
    """Kilograms in this hand, and whether somebody has to guess them."""
    rows = [row for row in args.get("objects", ()) for hold in row.get("held", ()) if hold["joint"] == side+"-hand" and hold["startFrame"] <= end and first < hold["endFrame"]]
    known = [row["mechanism"]["kilograms"] for row in rows if "kilograms" in row.get("mechanism", {})]
    return (max(known), False) if known else (0., bool(rows))


def placed(place, ahead, high, left=0.):
    """A point of the scene, from the middle between the feet."""
    x, z = place["at"]+turned((left, ahead), place["yaw"])
    return [float(x), float(high), float(z)]


def posed(way, q, pelvis, place, side, ground, twist, eased):
    """What this posture changes in a pose of somebody who stands. twist: how far back and pelvis turn to it. eased: so easy that the arm may as well do it alone."""
    heading, spin = round(place["yaw"]+twist.get("pelvis", 0.)), round(twist.get("back", 0.))
    heading, spin = dict(yawDegrees=float(heading)) if heading else {}, dict(twistDegrees=float(spin)) if abs(spin) >= 5 else {}
    if way == "stand":
        moved = dict(pelvis=dict(position=placed(place, 0., ground+place["high"]), **heading)) if place["shift"] or place["turn"] else dict(pelvis=heading) if heading and spin else {}
        lean = dict(leanDegrees=float(q[3])) if abs(q[3]) >= UPRIGHT_TRUNK and not eased else {}
        return dict(moved, **({"spine": {**lean, **spin}} if lean or spin else {}))
    # The knee of the skeleton lies 2 cm higher than the flat one.
    body = dict(pelvis=dict(position=placed(place, float(pelvis[0]), ground+float(pelvis[1])+(.02 if way == "kneel" else 0.)), pitchDegrees=float(q[2]), **heading), spine=dict(leanDegrees=float(q[3]), **spin))
    for foot, (ahead, tip, high) in zip(("left", "right") if side == "right" else ("right", "left"), KNEELS if way == "kneel" else ((0., q[4], 0.),)*2 if q[4] else ()):
        body[foot+"Foot"] = dict(position=place["feet"].get(foot+"Foot") or placed(place, ahead, ground+high, SIDES[foot]*.10), pitchDegrees=float(tip))
    return body


# The front and the back foot of somebody on one knee: metres ahead, degrees, metres above the floor. And how one gets there and up again: the share of the time,
# metres of the pelvis to the side of the front foot, ahead and up, its pitch, the lean, and where the two feet are.
KNEELS = (.36, 0., 0.), (-.40, 70., .01)
DOWN = (.31, -.05, .05, .96, 6., 6., ((.36, 0., 0.), (0., 0., 0.))), (.62, .05, .14, .76, 32., 6., ((.36, 0., 0.), (-.40, 60., .01)))
# Back to where one stood, or a foot would come down on the thing that was picked up.
UP = (.36, .06, .24, .82, 28., 8., ((.36, 0., 0.), (-.40, 65., .01))), (.70, -.03, .08, .96, 8., 6., ((.36, 0., 0.), (0., 0., 0.)))


def between(stages, start, end, place, side, ground):
    """The poses on the way down to a knee or up from it, if there is time for them."""
    front, back = ("left", "right") if side == "right" else ("right", "left")
    for share, aside, ahead, high, pitch, lean, feet in stages if end-start >= 24 else ():
        heading = dict(yawDegrees=float(place["yaw"])) if place["yaw"] else {}
        yield start+round(share*(end-start)), dict(
            pelvis=dict(position=placed(place, ahead, ground+high, SIDES[front]*aside), pitchDegrees=pitch, **heading), spine=dict(leanDegrees=lean),
            **{foot+"Foot": dict(position=placed(place, z, ground+y, SIDES[foot]*.10), pitchDegrees=tip) for foot, (z, tip, y) in zip((front, back), feet)})


def rounded(value, size):
    """Numbers to paste: metres of the scene to the centimetre, whole degrees."""
    return {key: rounded(v, size) if isinstance(v, dict) else [round(x, 1)+0. for x in v] if key == "palm" else [round(x*size, 2)+0. for x in v] if isinstance(v, list) else round(v)+0 if isinstance(v, float) else v for key, v in value.items()}


def upright(body, place, here, ground):
    """What brings somebody who did this back to a stand."""
    up = {"spine": {key: 0. for key in body["spine"]}} if "spine" in body else {}
    heading = dict(yawDegrees=float(here["yaw"]))
    if "pitchDegrees" in body.get("pelvis", {}):
        there = dict(position=placed(here, 0., ground+here["high"])) if "position" in body["pelvis"] else {}
        # Hips that turned for a reach turn back with it.
        turns = motion_rules.rule() >= 63 and body["pelvis"].get("yawDegrees", here["yaw"]) != here["yaw"]
        up["pelvis"] = dict(there, pitchDegrees=0., **(heading if here["yaw"] and there or turns else {}))
    elif body.get("pelvis", {}).get("yawDegrees", here["yaw"]) != here["yaw"]:
        up["pelvis"] = heading
    return dict(up, **{foot+"Foot": dict(position=place["feet"].get(foot+"Foot") or placed(here, 0., ground, SIDES[foot]*.10), pitchDegrees=0.) for foot in SIDES if foot+"Foot" in body})


def occupied(args, side, i):
    """Whether a hand has something to do at this pose: a place, a thing, a hold."""
    rows, frame = [p.get(side+"Hand", {}) for p in args["poses"][:i+1]], args["poses"][i]["frame"]
    last = next((row for row in rows[::-1] if row), {})
    windows = [*args.get("contacts", ()), *(hold for thing in args.get("objects", ()) for hold in thing.get("held", ()))]
    return bool(last) and "relax" not in last or any(row["joint"] == side+"-hand" and row["startFrame"] <= frame < row["endFrame"] for row in windows)


def at_table(boxes, place):
    """Whether something of the height of a table stands so near that a hanging arm would swing into it."""
    return any(.5 < top < 1.4 and np.linalg.norm(np.maximum(np.maximum(low-place["at"], place["at"]-high), 0)) < .45 for low, high, top in boxes)


def over(boxes, spot, ground, place):
    """Above the edge of what a thing lies on, a little nearer to the body: from there a hand comes down to it, and that way it leaves again. None where nothing is below."""
    for low, high, top in boxes:
        if .4 < top <= spot[1]-ground+.02 and spot[1]-ground < top+.3 and (spot[[0, 2]] > low-.02).all() and (spot[[0, 2]] < high+.02).all():
            back = place["at"]-spot[[0, 2]]
            x, z = spot[[0, 2]]+back/max(np.hypot(*back), 1e-9)*.06
            return [float(x), float(spot[1])+.12, float(z)]
    return None


def written(args, run, path, bodies, places, stand, size, left, starts, boxes=()):
    """Poses to paste, only with what the way changes. A part that a pose leaves out is on its way to the next pose that has it, so the body is written where it
    starts, wherever the hand has a place, and where it is upright again. left: the body, footing, way and last held frame of the preceding stretch."""
    poses, ground, side, rows, here = args["poses"], args.get("groundMetres", 0.), run["side"], {}, stand

    def put(frame, more):
        known = rows.setdefault(frame, {})
        for key, value in rounded(more, size).items():
            if key.endswith("Hand") and ("position" in value or "relax" in value) and any(
                    h["joint"] == key[:-4]+"-hand" and h["startFrame"] <= frame < h["endFrame"] for h in args.get("contacts", ())):
                continue                                        # Never introduce a competing anchor inside a contact.
            known[key] = {**known.get(key, {}), **value} if isinstance(value, dict) else value

    def standing(place):
        return dict(pelvis=dict(position=placed(place, 0., ground+here["high"]), **(dict(yawDegrees=float(place["yaw"])) if place["yaw"] or here["yaw"] else {})))
    (before, last, low), idle = left[:3] if left else ({}, stand, ""), "left" if side == "right" else "right"
    for i, (way, k), body, spot, start, held in zip(run["keys"], path, bodies, run["points"], starts, [*run["held"], run["end"]]):
        place, frame, since = places[k], poses[i]["frame"], int(start) if i else 0
        above = None if run.get("both") else over(boxes, spot, ground, place)
        if above and i and i == run["keys"][0] and frame-since >= 24 and not occupied(args, side, i-1):
            put(frame-9, {side+"Hand": dict(position=above)})  # From below it would go through the edge.
        far, spun = float(np.hypot(*(place["at"]-here["at"]))), abs(place["yaw"]-here["yaw"])
        goes = i > 0 and (far > .1 or spun > 1)
        if i > 1 and body and not before:
            put(since, dict(standing(here), **({"spine": dict(leanDegrees=0.)} if "spine" in body else {})))
        if low and way == "stand" and frame-since >= 24 and not run.get("both") and "route" not in place:
            # Who gets up brings the hand close to the body. On a wide way round the arm would not follow.
            put(since+round(DROP*FPS), {side+"Hand": dict(position=[SIDES[side]*.18, -.12, .30], space="chest")})
        if goes and i == run["keys"][0] and "route" in place:
            from motion_way_walk import corners, low_hands, PROFILE
            route = place["route"]

            def walking(at, facing, move=None):
                # An omitted zero would interpolate the next lean or inherit
                # the last heading, including at a straight-ahead destination.
                patch = standing(facing)
                patch["pelvis"].update(yawDegrees=float(facing["yaw"]), pitchDegrees=0.)
                patch["spine"] = dict(leanDegrees=0.)
                if place["wide"]:
                    # The first hand stays on its mark through the side step.
                    # Straightening up here would pull it off the surface.
                    patch["spine"] = before.get("spine", {}) if move else body.get("spine", {})
                    if not move:
                        patch["pelvis"].update(pitchDegrees=body.get("pelvis", {}).get("pitchDegrees", 0.))
                if move:
                    patch["move"] = move
                put(at, patch)

            arrival = frame-place["approach"]
            since += place["release"]
            if place["release"]:
                put(since, upright(before, last, here, ground))
                put(since, {side+"Hand": dict(relax=True)})
            if route.before:
                walking(since, here, "turn")
                put(since, dict(steps=int(np.ceil(abs(route.pivot)/38))))
                since += route.before
            run["walk"] = since
            walking(since, dict(here, yaw=place["startYaw"]), "walk" if far > .1 else "turn")
            for at, corner in corners(place, since, arrival-route.after):
                walking(at, corner, "walk")
            if route.after:
                across = arrival-route.after
                walking(across, dict(place, yaw=place["startYaw"]), "turn")
                put(across, dict(steps=3 if route.room == PROFILE else 2))
            if route.room == PROFILE:
                put(since, dict(steps=min(24, 2*int(np.ceil(route.distance/.36-.15)))))
                for arm, sign in SIDES.items():
                    if not occupied(args, arm, i-1):
                        for t in (since, across):
                            put(t, {arm+"Hand": dict(position=[sign*.25, -.19, -.02], swivelDegrees=25., space="pelvis")})
                        put(arrival, {arm+"Hand": dict(relax=True)})
            since = arrival
            walking(since, place)
            if place["approach"]+place.get("overlap", 0) >= 32:
                low_hands(args, run, place, ground, put)
        elif goes:
            if low:
                since += round(DROP*FPS)                       # First up, then away.
                put(since, upright(before, last, here, ground))
            put(since, dict(standing(here), move="walk" if far > .1 else "turn"))
            if way != "stand" and (way != "bend" or spun > 60):
                # Nobody goes down with the legs still crossing. The feet arrive first.
                on_foot = travel(far, spun)
                since += round(float(on_foot/(on_foot+drop(way)))*(frame-since))
                put(since, standing(place))
        if way == "kneel" and i and low != way:
            for at, stage in between(DOWN, since, frame, place, side, ground):
                put(at, stage)
        if not i and way == "bend":
            # The clip starts down there: the feet are not under a pelvis that has gone back.
            body = {**body, **{foot+"Foot": dict(position=placed(place, 0., ground, SIDES[foot]*.10)) for foot in SIDES}}
        if before and not goes:
            # Merge joint fields separately: turning for a new reach still needs the old height and pitch restored.
            put(frame, upright(before, last, here, ground))
        if (way != "stand" or at_table(boxes, place)) and not run.get("both") and not occupied(args, idle, i):
            # Bent down it hangs, at a table it stays at the hip. On the front knee there is no room for it: the chest lies there.
            rest = dict(position=[SIDES[idle]*.27, -.10, .03], space="pelvis") if way in ("stand", "bend") and at_table(boxes, place) else dict(relax=True)
            put(frame, {idle+"Hand": rest})
            put(frame, body)
        else:
            put(frame, body)
        if body and held > frame and (i != run["keys"][-1] or run["later"] is not None or run.get("both")):
            put(held, body)                                     # A contact keeps the hand there, and the body with it.
            # A new window with no hand key would take its anchor from the path to the next target.
            # Repeat the same point, unrounded, so the hand cannot jump between adjoining contacts.
            windows = {hand: sorted((h["startFrame"], h["endFrame"]) for h in args.get("contacts", ()) if h["joint"] == hand+"-hand" and h.get("object", "world") == "world") for hand in SIDES}
            if not run.get("both"):
                if any(frame < a <= held < b for a, b in windows[side]):
                    rows[held][side+"Hand"] = dict(position=(spot*size).tolist())
            else:
                # Each hand at its own place, in every window that takes over from the last one, also where the other hand stays longer.
                at = run["keys"].index(i)
                for hand, place_of in run["spots"][at].items():
                    stays = max(frame, run["rests"][at])
                    for a, b in windows[hand]:
                        if a <= stays+1 and a <= held and b > frame:
                            if a > frame:
                                rows.setdefault(min(held, b-1), {})[hand+"Hand"] = dict(position=(place_of*size).tolist())
                            stays = max(stays, min(held, b-1))
        if way in ("bend", "kneel") and not run.get("both") and poses[i].get(side+"Hand", {}).get("position", [0, 1, 0])[1]-ground < .08 and "space" not in poses[i][side+"Hand"]:
            # Down at the floor the fingers would hang into it.
            put(frame, {side+"Hand": dict(palm=[0., -1., 0.] if way == "kneel" else placed(dict(at=np.zeros(2), yaw=place["yaw"]), .7, -.7))})
        here, before, last, low = dict(at=place["at"], yaw=place["yaw"], high=stand["high"]), body, place, "" if way == "stand" else way
    held, up = max(run["end"], frame), {}
    if run["later"] is not None and above and poses[run["later"]]["frame"]-held >= 24 and "position" not in poses[run["later"]].get(side+"Hand", {}):
        put(held+9, {side+"Hand": dict(position=above)})
    if run["later"] is not None and before:
        later = poses[run["later"]]
        if "pose" not in later:
            done, rows = rows, {}
            if low == "kneel":
                for at, stage in between(UP, held, later["frame"], last, side, ground):
                    put(at, stage)
            put(later["frame"], upright(before, last, here, ground))
            if low and run["wish"] and not run.get("both") and later.get("way") == "stand" and side+"Hand" not in later:
                # A new target for the other hand replaces the rise with its own, but must keep this release.
                release = done if "position" in later.get(idle+"Hand", {}) else rows
                release.setdefault(later["frame"], {})[side+"Hand"] = dict(relax=True)
            if any("position" in row.get(idle+"Hand", {}) for row in done.values()):
                put(later["frame"], {idle+"Hand": dict(relax=True)})
            up, rows = rows, done
    # A new pose behind a pose with ease hold would end that hold earlier.
    waits = lambda frame: next((pose.get("ease") == "hold" for pose in poses[::-1] if pose["frame"] < frame), False)  # noqa: E731
    said = {pose["frame"]: pose for pose in poses}

    def kept(frame):
        """What holds in the pose before and in the one after holds in between, too."""
        first, then = next((p for p in poses[::-1] if p["frame"] < frame), {}), next((p for p in poses if p["frame"] > frame), {})
        shared = [part for part in first.get("support", ()) if part in then.get("support", ())]
        return dict(support=shared) if frame not in said and shared else {}
    rows, up = ([dict(frame=frame, **kept(frame), **rest) for frame, row in sorted(some.items()) if (frame in said or not waits(frame)) and (rest := unsaid(row, said.get(frame, {})))] for some in (rows, up))
    return rows, up, here, (before, last, low, held)


def unsaid(patch, pose):
    """What the request does not say itself. So the poses to paste never replace a word of it, and they are the ones that were tried."""
    rest = {}
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(pose.get(key), dict):
            # A hand that has a place keeps it, whatever else could be said about it. Only how it lies may be added, if nothing says so.
            value = {k: v for k, v in value.items() if k == "palm" and not {"palm", "thumb", "wristDegrees", "wristSideDegrees", "anchor", "relax"} & pose[key].keys()} if key.endswith("Hand") else {name: v for name, v in value.items() if name not in pose[key]}
        elif key in pose:
            continue
        if value != {}:
            rest[key] = value
    return rest


def return_walk(args, run, after, low, write, row, size):
    """A written pelvis back at the start needs the feet too. Only add a walk straight from an upright release. Otherwise decline the outward step."""
    poses, i = args["poses"], run["keys"][-1]
    # A journey the caller planned may pass hand gestures. If another reach intervenes, it decides where the feet leave from.
    j = next((k for k in range(i+1, len(poses)) if "pose" in poses[k] or "position" in poses[k].get("pelvis", {})), None)
    if j is None or "move" in poses[i] or "position" not in poses[j].get("pelvis", {}):
        return True
    home = np.array(poses[j]["pelvis"]["position"][::2])
    far = np.linalg.norm(after["at"]-home)
    if far <= .1 or motion_rules.rule() >= 64 and run["wish"] in DEEP and "steps" not in row and far <= SHIFTS:
        return True                                            # Hips behind the feet of somebody who went down on the spot are no walk.
    early = run["next"] < j
    if early:
        if not run["retry"]:
            run["deferred"] = True
            return True
        # The next reach could not take over. Get back at release, while there is still time to walk.
        if i+1 < run["next"] and poses[i+1].get(run["side"]+"Hand", {}).get("relax") and "pelvis" not in poses[i+1]:
            j = i+1
    start = run["end"]
    if (j != i+1 or low or start >= poses[j]["frame"] or stays(args, j) or poses[i].get("ease") == "hold"
            or any(start < p["frame"] < poses[j]["frame"] for p in write)):
        run["returnTo"] = j
        row["why"] += f" The feet cannot walk back to the written pelvis at frame {poses[j]['frame']}. Write the return steps too."
        return False
    needs = float(travel(far, abs(poses[j].get("pelvis", {}).get("yawDegrees", after["yaw"])-after["yaw"])))
    if needs > (poses[j]["frame"]-start)/FPS+1e-6:
        run["returnTo"] = j
        row.update(late(needs, start, row["why"]+" The feet then have to walk back.", "pelvis", run))
        return False
    # A second reach may use only the arm where the first walk ended. Pin the starting pelvis for the return in that case too.
    leave = next((p for p in write if p["frame"] == start), None)
    if leave is None:
        leave = dict(frame=start)
        write.append(leave)
    point = placed(after, 0., args.get("groundMetres", 0.)+after["high"])
    leave.setdefault("pelvis", {}).setdefault("position", rounded(dict(position=point), size)["position"])
    leave["move"] = "walk"
    if early:
        after.update(at=home, feet={})
        point = placed(after, 0., args.get("groundMetres", 0.)+after["high"])
        write.append(dict(frame=poses[j]["frame"], pelvis=rounded(dict(position=point, yawDegrees=after["yaw"]), size)))
    row["why"] += f" Then the feet walk back to the written position by frame {poses[j]['frame']}."
    return True


def under(boxes, spot, high):
    """Whether a low place lies under a table or a shelf, or close to one. Who reaches there bends the back, or the head would be in the edge."""
    return bool(high < .55 and any(top > .5 and np.linalg.norm(np.maximum(0., np.maximum(lo-spot[[0, 2]], spot[[0, 2]]-hi))) < .26 for lo, hi, top in boxes))


def leans_as_written(poses, keys):
    """Degrees of pelvis and back that the poses of a squat write themselves, nan where they leave them open, or None. What one says holds until another says something else."""
    found, now = [], [np.nan, np.nan]
    for i in keys:
        now = [poses[i].get(part, {}).get(name, old) for (part, name), old in zip((("pelvis", "pitchDegrees"), ("spine", "leanDegrees")), now)]
        found.append(now)
    found = np.array(found, float)
    return found if np.isfinite(found).any() else None


def straighter(found, wish, frames, plan, places):
    """What to write for a straighter back where the engine chose to bend it far down. None if it did not, or if a squat is no better."""
    low = [found["found"][w]["posture"][m, i, 2:4].sum() if w in DEEP and w not in ("squat", wish) else 0. for m, (w, i) in enumerate(found["path"])]
    m = int(np.argmax(low))
    if low[m] <= STOOPS:
        return None
    other = plan(places, ["squat"])
    if other["way"] is None or other["hurried"] or other["found"]["squat"]["posture"][m, other["path"][m][1], 2:4].sum() > low[m]-10:
        return None
    return f'For bent knees and a straighter back write "way":"squat" at frame {frames[m]}.'


def with_trunk(lines, rows):
    """The sentence about a back that the engine bent, with what to write for a straighter one."""
    found = []
    for line in lines:
        if line.startswith("You left the trunk to me") and (at := re.search(r"frame (\d+)(?: to (\d+))?\.$", line)):
            first, last = int(at[1]), int(at[2] or at[1])
            line = " ".join((line, *[row["straighter"] for row in rows or () if row.get("done") and "straighter" in row and row["startFrame"] <= last and first < row["endFrame"]][:1]))
        found.append(line)
    return found


def reach_of(args, stands, run, last, size, left, wish, reserve=None, rooted=False):
    """What a body would do for this stretch, what to write for it and for getting up again, the way, where it stands then, and the body it ends with."""
    poses, ground, side = args["poses"], args.get("groundMetres", 0.), run["side"]
    stand, frames = dict(stands[run["keys"][0]], faces=any(stands[i]["faces"] for i in run["keys"])), np.array([poses[i]["frame"] for i in run["keys"]])
    seconds = (run["end"]-frames[0])/FPS
    guessed = {} if seconds else dict(seconds=V["seconds"])
    load, unknown = load_of(args, side, frames[0], run["end"])
    pair = run.get("apart") is not None
    if run.get("both"):
        others = load_of(args, "left" if side == "right" else "right", frames[0], run["end"])
        load, unknown = max(load, others[0]), unknown or others[1]
    if unknown:
        guessed["kilograms"] = 0
    seconds = max(seconds, 0.) or V["seconds"]
    ends = np.r_[frames[0], (frames[1:]+frames[:-1])/2, run["end"]]
    shares = np.diff(ends)/(ends[-1]-ends[0]) if ends[-1] > ends[0] else np.ones(1)
    if wish == "kneel" and any(stands[i]["planted"] for i in run["keys"]):
        return dict(part="both-hands" if pair else side+"-hand", frame=int(frames[0]), way=wish, why="Nobody goes down on a knee while a foot is held or written there."), [], None, stand, None
    # A step starts at the pose before. Where a clip starts, the body may stand anywhere.
    previous = np.array([poses[i-1]["frame"] if i else frames[0]-99*FPS for i in run["keys"]])
    # A fixed hand delays the whole transition, both within auto and across a change of way.
    since = np.maximum(previous, [left[3] if left else previous[0], *run["held"]])
    if "afterContact" in run:
        since[0] = max(since[0], run["afterContact"])
    feet = [stands[i]["planted"] or ("held" if any(stands[j]["planted"] for j in range(before+1, i)) else "") for before, i in zip([run["keys"][0]-1, *run["keys"]], run["keys"])]
    real = np.array([p[1]-ground for p in run["points"]])
    boxes = solids(args, size)
    places = footings(run["points"], real, stand, side, seconds, rooted or all(feet), boxes, run.get("apart"))
    if reserve is not None:
        reserve(frames, feet, places)
    high = np.where(real > -.1, np.maximum(real, .08), real)       # A palm on the floor is 8 cm up.
    trunk = leans_as_written(poses, run["keys"]) if wish == "squat" and motion_rules.rule() >= 64 else None

    def plan(options, allowed=None, trunk=trunk):
        return choose(np.stack([place["ahead"] for place in options], 1), high, seconds, load=load/size**2, **(dict(hands=2) if pair else {}), places=options, gaps=(frames-since)/FPS, last=last, shares=shares,
                      ways=allowed or (["stand"] if "station" in run else [way for way in ([wish] if wish in WAYS else WAYS) if way != "kneel" or not any(feet)]), feet=feet, begin=left[2] or None if left else None,
                      trunk=trunk, people=not any(under(boxes, spot, up) for spot, up in zip(run["points"], real)))

    found = plan(places)
    if motion_rules.rule() >= 64 and not (rooted or any(feet) or reserve):
        from motion_way_walk import approach, pace
        release = 18 if (left or "afterContact" in run) and not (run.get("apart") and max(run["apart"]) > SPAN) else 0
        available = frames[0]-since[0]-release
        # Steps straight ahead found a way for a hand that goes on from there. Where they did not, something may stand between, and he walks round it.
        candidate = approach(args, run, stand, real, seconds, boxes, available, several=found["way"] is None)
        if candidate:
            pace(candidate, int(frames[0]-since[0]), release, size, left and left[2])
            trial = plan([candidate], ["squat"] if candidate["low"] else None)
            if trial["way"] is None and candidate["low"]:
                trial = plan([candidate])
            if trial["way"] is not None:
                found, places = trial, [candidate]
    named = "both hands" if pair else f"the {side} hand"
    row = dict(part="both-hands" if pair else side+"-hand", frame=int(frames[found.get("hard", 0)]), startFrame=int(frames[0]), endFrame=int(run["end"])+1)
    if found["way"] is None:
        missing = f" and stays {found['short']*size:.2f} m short" if found["short"]*size > .005 else ""
        if trunk is not None and (free := plan(places, trunk=None))["way"]:
            # It does with a trunk of the engine. Then the written degrees are what keeps the hand away.
            m = found["hard"] if np.isfinite(trunk[found["hard"]]).any() else int(np.isfinite(trunk).any(1).argmax())
            q = free["found"]["squat"]["posture"][m, free["path"][m][1]]
            said, values = [(f"{part}.{name}", k) for k, (part, name) in enumerate((("pelvis", "pitchDegrees"), ("spine", "leanDegrees"))) if np.isfinite(trunk[m, k])], (q[2], q[3])
            row.update(way="none", frame=int(frames[m]), shortMetres=round(found["short"]*size, 2),
                       why=f"Squatting with the trunk as written does not bring {named} there{missing}. Leave out {' and '.join(name for name, _ in said)}, or write "
                           f"{', '.join(f'{name} {round(values[k])}' for name, k in said)}.")
            return row, [], None, stand, None
        if wish in WAYS:
            row.update(way="none", shortMetres=round(found["short"]*size, 2), why=f"{NOUN[wish]} does not bring {named} there{missing}. Another way may, so try auto.")
            return row, [], None, stand, None
        row.update(way="none", shortMetres=round(found["short"]*size, 2),
                   why=f"No way that was tried brings {named} there. {NOUN[found['nearest']]} comes nearest{missing}. {TRIED}")
        return row, [], None, stand, None
    if run.get("explain"):
        # The headline is the hardest target. The actual route may use a different way at every other key.
        run["path"] = [w for w, _ in found["path"]]
    way, k = found["path"][found["hard"]]
    place, body = places[k], found["found"][way]["posture"][found["hard"], k]
    steps = int(np.ceil(max(0, abs(place["shift"])-1e-9)/place["stride"]))
    row.update(way=way, **({"steps": steps} if steps else {}), **({"turnDegrees": round(place["yaw"]-stand["yaw"])} if place["turn"] else {}), price=round(found["price"], 2))
    bodies = []
    for m, (w, i) in enumerate(found["path"]):
        table = found["found"][w]
        bodies.append(posed(w, table["posture"][m, i], table["pelvis"][m, i], places[i], side, ground, places[i]["twist"]["arm" if table["upright"][m, i] else "trunk"][m], found["price"] < EASY and np.hypot(places[i]["ahead"][m], STANDS+.4356-high[m]) < .93*ARM))
    if run.get("both"):
        # Hips that stay over the feet still tip. A back that does all of it alone looks round.
        for body in bodies:
            if (bent := body.get("spine", {}).get("leanDegrees", 0.)) >= HINGE and "pitchDegrees" not in body.get("pelvis", {}):
                body["pelvis"] = dict(body.get("pelvis", {}), pitchDegrees=.45*bent)
                body["spine"] = dict(body["spine"], leanDegrees=.55*bent)
    if run.get("explain"):
        run["kept"] = {j: [field(poses[j], part+"."+name) for part, values in body.items() for name in values if name in poses[j].get(part, {})]
                       for j, body in zip(run["keys"], bodies)}
    row["why"] = why(row, found, place, real[found["hard"]]*size, seconds, size)
    if "route" in place:
        if len(place["route"].path) > 2:
            row["why"] = f"Walk {place['shift']*size:.2f} m around the obstacles, then face the target at frame {frames[0]}."
        gap = int(frames[0]-since[0])
        missing = place["need"]-gap
        if missing > 0:
            row["why"] = f"They need {place['need']/FPS:.2f} s to get there ({missing/FPS:.2f} s more), so there is no time."
            if "afterContact" in run:
                row["why"] += f" The {side} hand cannot leave before frame {since[0]+1}."
            run["late"] = (run["keys"][0], int(since[0]))
            run["fix"] = f"Write the hand at frame {frames[0]+missing} or later."
            row.update(needsSeconds=round(place["need"]/FPS, 2), why=row["why"]+" "+run["fix"])
            if missing <= max(15, place["need"]*.2):
                row["delayFrames"] = missing
            elif not rooted and len(place["route"].path) == 2:
                # Far too late for a step. Who gets there from where the feet are, by kneeling or bending far, does that.
                again = {k: v for k, v in run.items() if k not in ("walk", "late", "fix")}
                other = reach_of(args, stands, again, last, size, left, wish, reserve, rooted=True)
                if other[2] is not None:
                    if "why" in other[0]:
                        other[0]["why"] = other[0]["why"].replace(ALONE, "")+f" A step nearer would take until frame {frames[0]+missing}."
                    run.clear()
                    run.update(again)
                    return other
            return row, [], None, stand, None
    write, up, after, ends = written(args, run, found["path"], bodies, places, stand, size, left, since, boxes)
    after = dict(stand, **after)
    if found["hurried"]:
        here, low = dict(shift=0., turn=0.), bool(left and left[2])
        for (w, i), begin, frame, j in zip(found["path"], since, frames, run["keys"]):
            there, far, spun = places[i], abs(places[i]["shift"]-here["shift"]), abs(places[i]["turn"]-here["turn"])
            needs = float(travel(far, spun))+(drop(w)*(w not in ("stand", "bend") or spun > 60)+DROP*low if far or spun else drop(w)*(w == "kneel"))
            if needs > (frame-begin)/FPS+1e-6:
                import motion_kit
                needs += max(motion_kit.approach(poses[j], one, args.get("contacts", ())) for one in (SIDES if pair else (side,)))/FPS
                run["late"] = (j, int(begin))
                row.update(late(needs, int(begin), row["why"], "hand", run))
                break
            here, low = there, w != "stand"
        return row, [], None, stand, None
    # The route already counts getting up before walking. A delayed rise in place needs that time too.
    low = bool(left and left[2])
    for (w, _), start, begin, frame, j in zip(found["path"], previous, since, frames, run["keys"]):
        if low and w == "stand" and begin > start and frame-begin < DROP*FPS:
            run["late"] = (j, int(begin))
            row.update(late(DROP, int(begin), row["why"]+" The body has to rise after the hand lets go.", "hand", run))
            return row, [], None, stand, None
        low = w != "stand"
    if "station" not in run and not return_walk(args, run, after, ends[2], write, row, size):
        if steps and not rooted and motion_rules.rule() >= 63:
            # Without the step out there is nothing to walk back. Another way often costs the same.
            again = {k: v for k, v in run.items() if k not in ("returnTo", "walk")}
            other = reach_of(args, stands, again, last, size, left, wish, reserve, rooted=True)
            if other[2] is not None:
                if motion_rules.rule() >= 64 and "why" in other[0]:
                    # What was planned first, and why it was given up. "Nothing else gets there" would send the author to look for the fault in the reach.
                    other[0]["why"] = other[0]["why"].replace(ALONE, "")+given_up(row, poses[run["returnTo"]]["frame"], run.get("late"))
                run.clear()
                run.update(again)
                return other
        return row, [], None, stand, None
    if not any(bodies) and not write:
        row.pop("why")
        return row, [], way, after, None                     # The arm does it alone. Nothing more to say.
    if guessed:
        row["assumed"] = guessed
    if motion_rules.rule() >= 64 and wish and (text := straighter(found, wish, frames, plan, places)):
        row["straighter"] = text
    if other := found["next"]:
        row["next"] = dict(way=other[1], **({"steps": True} if other[2] else {}), price=round(other[0], 2))
    if "walk" in run:
        row["walk"] = dict(frame=run["walk"], roomMetres=place["route"].room)
        if "overlap" in place:
            row["walk"].update(arrival=int(frames[0])-place["approach"], overlap=place["overlap"])
    return dict(row, write=write, tried=False), up, way, after, ends


ALONE = " Nothing else that was tried gets there."


def given_up(row, frame, tight):
    """Why the feet stay although a step out would have been the first choice."""
    fix = f" in time: that takes {row['needsSeconds']:.1f} s. Write that pelvis later, or leave it out, and the step is possible." if tight else ". Write the steps back too, or leave that pelvis out, and the step is possible."
    return f" {NOUN[row['way']]} with a step came first, but from there the feet cannot get back to the pelvis that is written at frame {frame}{fix}"


def late(needs, begin, text, part, run=None):
    frame, needs = begin+int(np.ceil(needs*FPS-1e-6)), float(np.ceil(needs*10-1e-6)/10)
    fix = f"Write the {part} at frame {frame} or later."
    if run is not None:
        run["fix"] = fix
    return dict(needsSeconds=needs, why=text+f" That takes {needs:.1f} s, so there is no time. {fix}")


def why(row, found, place, high, seconds, size):
    """Where the hand goes and for how long, what a person does, and why not the next best."""
    where = f"{'Both hands go' if row['part'] == 'both-hands' else 'The '+row['part'].replace('-', ' ')+' goes'} {high:.2f} m high and {(place['ahead'][found['hard']]+abs(place['shift']))*size:.2f} m out for {seconds:.1f} s."
    does = [f"turns the feet by {abs(row['turnDegrees'])} degrees"] if "turnDegrees" in row else []
    does += [f"steps {abs(place['shift'])*size:.2f} m {'nearer' if place['shift'] > 0 else 'back'}"] if "steps" in row else []
    does += [SAYS[row["way"]]] if row["way"] != "stand" or not does else []
    text = f"{where} A person {' and '.join(does)}."
    if found["next"] is None:
        return text+ALONE
    price, other, steps, items = found["next"]
    more = price-found["price"]
    name = NOUN[other]+(" with a step" if steps else " on the spot" if other == row["way"] else "")
    worst = list(JOINTS)[k] if (k := int(np.argmax(items))) < len(JOINTS) else STRAINED[k-len(JOINTS)]
    says = JOINTS[worst]["says" if k < len(JOINTS) else "strains"]
    return text+(f" {name} is as good." if more < .1 else f" {name} costs {more:.1f} steps more: {says}.")


def looks(args, things, n, busy):
    """Looks at a point while no hand reaches: the pose, the point and how long it lasts."""
    poses, i = args["poses"], 0
    while i < len(poses):
        head, j = poses[i].get("head", {}).get("lookAt"), i+1
        while j < len(poses) and "head" not in poses[j]:
            j += 1
        spot = head
        if isinstance(head, str):
            frame = poses[i]["frame"]
            spot = things[head][1][frame] if head in things and frame < len(things[head][1]) else None
        if spot is not None and not any(a <= poses[i]["frame"] <= b for a, b in busy):
            yield i, np.array(spot, float), ((poses[j]["frame"] if j < len(poses) else n-1)-poses[i]["frame"])/FPS
        i = j


def look(args, stand, i, spot, seconds, size):
    """The eyes, the neck and the back share a look, or the feet turn. Says which way the body faces afterwards, too."""
    poses, (left, ahead) = args["poses"], turned(spot[[0, 2]]-stand["at"], -stand["yaw"])
    if np.hypot(left, ahead) < .3:
        return None, stand
    angle = float(np.degrees(np.arctan2(left, ahead)))
    found = gaze(abs(angle), seconds or V["seconds"], bool(stand["planted"] or stand["faces"]))
    row = dict(part="head", frame=poses[i]["frame"], way=found["way"], price=round(found["price"], 2))
    if not found["feet"]:
        return row, stand
    yaw = stand["yaw"]+float(np.copysign(found["feet"], angle))
    row.update(turnDegrees=round(yaw-stand["yaw"]), why=f"The look goes {abs(angle):.0f} degrees to the {'left' if angle > 0 else 'right'} for {seconds or V['seconds']:.1f} s. "
               f"A person turns the feet by {found['feet']} degrees, and the eyes, the neck and the back do the rest.")
    if not seconds:
        row["assumed"] = dict(seconds=V["seconds"])
    needs = float(travel(0., found["feet"]))
    if i and needs > (poses[i]["frame"]-poses[i-1]["frame"])/FPS+1e-6:
        row.update(late(needs, poses[i-1]["frame"], row["why"], "look"))
    elif "move" not in (poses[i-1] if i else {}) and abs(yaw) <= 720:
        at = [float(stand["at"][0]), args.get("groundMetres", 0.)+stand["high"], float(stand["at"][1])]
        row["write"] = [dict(frame=poses[k]["frame"], **more, **rounded(dict(pelvis=dict(position=at, yawDegrees=float(way))), size)) for k, more, way in ((i-1, dict(move="turn"), stand["yaw"]), (i, {}, yaw)) if k >= 0]
        return dict(row, tried=False), dict(stand, yaw=yaw, feet={})
    return row, stand


def wishes(poses):
    """For every pose the way that is asked for. auto goes on until the end, a named way is for its own pose."""
    lasts, found = "", []
    for pose in poses:
        way = pose.get("way", lasts)
        lasts = "auto" if way == "auto" else lasts
        found.append(way)
    return found


# What became of each explicit way ------------------------------------------------------------------------------------------------------------

def field(pose, name, **more):
    return dict(frame=pose["frame"], field=name, **more)


def unique(fields):
    """Keep the order of the poses and their fields, also in a replay."""
    return list({tuple(item.items()): item for item in fields}.values())


def held_by(args, written, limb, first, last):
    """A contact on the way to this key, including one implied by consecutive supports. endFrame is exclusive."""
    return [dict(frame=h["startFrame"], endFrame=h["endFrame"], field="contacts" if k < written else "support", joint=h["joint"])
            for k, h in enumerate(args.get("contacts", ())) if h["joint"].endswith(limb) and h["startFrame"] <= last and first < h["endFrame"]]


def planted_by(args, written, i):
    # Exactly the two tests for planted in stances and stays. One mention of support alone does not hold a foot.
    poses, p = args["poses"], args["poses"][i]
    feet = [field(p, key+".position") for key in ("leftFoot", "rightFoot") if "position" in p.get(key, {}) and p[key].get("space", "world") == "world"]
    return feet+held_by(args, written, "foot", poses[max(0, i-1)]["frame"]+1, p["frame"])


def refusal(why, fix, conflicts=()):
    return dict(why=why, fix=fix, **({"conflicts": unique(conflicts)} if conflicts else {}))


def declined(args, written, i, wish, row, run):
    """The planner considered this target but could not apply the way. Its detailed calculation stays in ways."""
    poses = args["poses"]
    if "needsSeconds" in row:
        j, begin = run.get("late", (run.get("returnTo", i), None))
        conflicts = [field(poses[j], "frame")]
        if begin is not None:
            conflicts += held_by(args, written, "hand", begin, begin)
        elif row["part"] == "body":
            conflicts += held_by(args, written, "hand", poses[max(0, i-1)]["frame"], poses[i]["frame"])
        return refusal("There is too little time for this transition.", run.get("fix", row["why"]), conflicts)
    if "returnTo" in run:
        j = run["returnTo"]
        return refusal("The feet cannot return to the written pelvis.", "Keep that pelvis and write the return steps, or end this reach nearer to it.",
                       [field(poses[j], "pelvis.position"), *planted_by(args, written, j)])
    if "shortMetres" in row:
        k = next(j for j in run["keys"] if poses[j]["frame"] == row["frame"])
        fields = []
        for target in ("leftHand", "rightHand") if run.get("both") else (run["side"]+"Hand",):
            source = next(p for p in reversed(poses[:k+1]) if "position" in p.get(target, {}))
            fields.append(field(source, target+".position"))
        feet = unique(item for j in range(run["keys"][0], run["keys"][-1]+1) for item in planted_by(args, written, j))
        fix = "Keep the stance and bring the target closer, or plan a step before the hold." if feet else (
            "Move this target closer, or leave out pelvis.position here so that the engine places the body." if "station" in run else
            "Move this target closer or put a step before it." if wish == "auto" else "Try way auto at this target or move the target closer.")
        return refusal("No permitted route reaches this target.", fix, fields+feet)
    if row["part"] == "body":
        frame = poses[i]["frame"]
        holds = held_by(args, written, "hand", frame, frame)
        holds += [field(poses[i], "support", joint=item.split("@")[0]) for item in poses[i].get("support", ()) if item.split("@")[0].endswith("hand")]
        holds += [dict(frame=h["startFrame"], endFrame=h["endFrame"], field="objects.held", joint=h["joint"], object=obj["name"])
                  for obj in args.get("objects", ()) for h in obj.get("held", ()) if h["startFrame"] <= frame < h["endFrame"]]
        return refusal(row["why"], "Keep the hold and stand after release, or let go earlier.", holds)
    if row["part"] == "head":
        if wish in WAYS and wish != "stand":
            return refusal(row["why"], "Add one hand target here, or use auto for the look.", [field(poses[i], "head.lookAt")])
        if i and "move" in poses[i-1]:
            return refusal("The previous move leaves no turn for the look.", "Keep the move and place the look after it.", [field(poses[i-1], "move")])
        if "turnDegrees" in row:
            return refusal("The turn would take the pelvis outside its yaw range.", "Set the facing yourself for this look.")
    if wish == "kneel":
        feet = [item for j in run["keys"] for item in planted_by(args, written, j)]
        if feet:
            return refusal("Kneeling needs both feet free throughout the reach.", "Keep the footing and try auto, or kneel after the listed foot constraints end.", feet)
    if row["way"] == "none":
        return refusal(row["why"], "Combine nearby targets or write this part by hand.")
    return refusal("Writing out this action would exceed the pose limit.", "Remove redundant poses here or write the transition by hand.")


def unused(args, written, i, wish, closed, both):
    """Why no action reached the planner at this frame."""
    p = args["poses"][i]
    feet = planted_by(args, written, i) if wish == "kneel" else []
    if closed or both or feet:
        causes, change = [], []
        if closed:
            causes.append("The body is already controlled here.")
            if any(f["field"] == "ballistic" for f in closed):
                change.append("move the target outside the flight")
            if any(f["field"] != "ballistic" for f in closed):
                change.append("leave the listed body controls free around the target")
        if both:
            causes.append("Both hands have targets.")
            change.append("use relax on one hand for this reach")
        if feet:
            causes.append("Kneeling needs both feet free.")
            change.append("kneel after the foot constraints end")
        if wish == "stand":
            fix = "Keep your standing pose, or let the previous reach restore the body by leaving the listed controls open and relaxing the hand."
        else:
            fix = "Keep this pose manual, or "+" and ".join(change)+"."
        return refusal(" ".join(causes), fix, closed+both+feet)
    local = [field(p, side+"Hand.space") for side in SIDES if "position" in p.get(side+"Hand", {}) and p[side+"Hand"].get("space", "world") != "world"]
    if local:
        return refusal("This hand target has no independent place for the planner.", "Keep it relative, or use a world position or an object before pickup.", local)
    if "lookAt" in p.get("head", {}):
        return refusal("The look has no separate turn here.", "Use a point farther away in the world, outside a reach, or set the facing yourself.", [field(p, "head.lookAt")])
    if wish == "stand":
        return refusal("No separate rise or reach was planned here.", "Keep the standing pose, or put stand at the end of a low reach and relax that hand.")
    return refusal("No separate target for this way.", "Keep the manual poses, or place one hand in the world on the pose that asks for this way.")


def decisions(feedback, requested, args, rows, runs, closed, both, written):
    """Index the final actions, after returns, merges, the pose budget and any retry. Never infer a route from the hardest target alone."""
    poses = args["poses"]
    index, rises = {p["frame"]: i for i, p in enumerate(poses)}, {}
    fallback = {(row["frame"], row["way"]): k for k, row in enumerate(rows) if row["part"] == "body"}
    # Two targets are no conflict where one body serves them both.
    served = {i for run in runs if run.get("both") and "wayIndex" in run and rows[run["wayIndex"]].get("done") for i in range(run["keys"][0], len(poses) if run["later"] is None else run["later"])}
    both = {i: fields for i, fields in both.items() if i not in served}
    selected = {index[row["frame"]]: (k, {}, row["way"]) for k, row in enumerate(rows)
                if "done" in row and (row["part"] == "head" or row["part"] == "body" and row["way"] == "stand")}
    for run in runs:
        if "wayIndex" not in run or not run["wish"]:
            continue
        k = run["wayIndex"]
        for j, i in enumerate(run["keys"]):
            if poses[i].get("way", run["wish"]) == run["wish"]:
                selected[i] = (k, run, run["path"][j] if "path" in run else "none")
        # A bare stand or a release can be part of the preceding reach. Count only an actual return written by that row.
        end = run["later"]
        if end is not None and poses[end].get("way") == "stand" and rows[k].get("done") and any(
                patch["frame"] == poses[end]["frame"] and (patch.get("pelvis", {}).get("pitchDegrees") == 0 or patch.get("spine", {}).get("leanDegrees") == 0)
                for patch in rows[k].get("write", ())):
            rises[end] = dict(frame=poses[end]["frame"], part="body", way="stand", done=True, merged=True, wayIndex=k)
            if end in closed:
                rises[end].update(kept=closed[end], why="The reach wrote a return where the pose left fields open.")

    auto, move, receipts = None, None, []
    for p in requested:
        i, frame = index.get(p["frame"]), p["frame"]
        if i is not None:
            move = field(p, "move") if "move" in p else None
        receipt = auto
        if "way" in p:
            receipt = dict(frame=frame, way=p["way"], actions=[])
            receipts.append(receipt)
            if p["way"] == "auto":
                auto = receipt
        if receipt is None:
            continue
        wish, actions = receipt["way"], receipt["actions"]
        hands = [side+"-hand" for side in SIDES if "position" in p.get(side+"Hand", {})]
        target = hands or "lookAt" in p.get("head", {})
        part = hands[0] if len(hands) == 1 else "head" if target and not hands else "body"
        action = dict(frame=frame, part=part, way="none", done=False)
        if i in rises:
            actions.append(rises[i])
            if i not in selected:
                continue
        if "partners" in args:
            if "way" not in p:
                continue
            action.update(refusal("The body planner does not run with partners.", "Keep the partner targets and write the body here."))
        elif i in selected:
            k, run, way = selected[i]
            row = rows[k]
            if run and run["wish"] != wish:
                continue                                  # A repeated point can still belong to an earlier named way.
            action.update(wayIndex=k, part=row["part"], done=row["done"])
            if run and i != run["keys"][0]:
                action["merged"] = True
            if row["done"]:
                action["way"] = way
                if kept := run.get("kept", {}).get(i):
                    action["kept"] = kept
                if "write" not in row:
                    action["why"] = "No extra body key was needed."
                if row["part"] == "head" and hands and i in both:
                    actions.append(dict(frame=frame, part="body", way="none", done=False, **unused(args, written, i, wish, [], both[i])))
            elif row["part"] == "head" and i in both:
                action.update(part="body", **unused(args, written, i, wish, [], both[i]))
            else:
                action.update(declined(args, written, i, wish, row, run))
        elif not target and ("way" not in p or wish == "auto"):
            continue
        elif i is None:
            action.update(refusal("This gesture falls inside a planned move.", "Keep the move or put this target on a separate pose after it.", [move] if move else []))
        else:
            action.update(unused(args, written, i, wish, closed.get(i, []), both.get(i, [])))
            if (frame, wish) in fallback:
                action["wayIndex"] = fallback[frame, wish]
        if wish == "tiptoe" or action["way"] == "tiptoe":
            heels = [field(p, foot+".pitchDegrees") for foot in ("leftFoot", "rightFoot") if "pitchDegrees" in p.get(foot, {})]
            if heels:
                action["kept"] = unique([*action.get("kept", ()), *heels])
                action["fix"] = (action.get("fix", "")+" Keep your foot pitch or leave it open for the heel lift.").strip()
        if actions and action.get("merged") and all(actions[-1].get(key) == action.get(key) for key in ("wayIndex", "part", "way", "done")):
            actions[-1].setdefault("frames", [actions[-1]["frame"]]).append(frame)
            if "kept" in action:
                actions[-1].setdefault("kept", []).extend(action["kept"])
        else:
            actions.append(action)
    for receipt in receipts:
        actions = receipt["actions"]
        if not actions:
            frame, wish = receipt["frame"], receipt["way"]
            i = index.get(frame)
            why = unused(args, written, i, wish, closed[i], both.get(i, [])) if i in closed else refusal(
                "Auto had no separate hand target or look.", "Leave one target for auto, or keep the manual poses and named ways.")
            action = dict(frame=frame, part="body", way="none", done=False, **why)
            if (frame, wish) in fallback:
                action["wayIndex"] = fallback[frame, wish]
            actions.append(action)
        receipt["done"] = any(action["done"] for action in actions)
        if receipt["done"] and not all(action["done"] for action in actions):
            receipt["partial"] = True
    feedback.extend(receipts)


def advise(args, size=1., *, feedback=None, requested=None, _retry=(), _reserve=None):
    """For every reach and look that leaves the body open: the way a person would take and what to write for it. args is the request in the size of the reference
    skeleton. A row with `done` was asked for by the pose: true if its poses are to be filled in, false if there is none.
    feedback, when supplied, receives one decision per explicit way in requested (before gestures on a walk were taken out)."""
    wished = any("way" in pose for pose in args["poses"])
    if motion_rules.rule() < 8 or "base" in args:
        return None
    requested = requested if requested is not None else args["poses"]
    explain = feedback is not None and any("way" in pose for pose in requested)
    if "partners" in args or args.get("draft") and not wished:
        if explain:
            decisions(feedback, requested, args, [], [], {}, {}, 0)
        return None
    import motion_keys
    import motion_keys_solve as solver
    original, failed = args, set()
    n = args.get("frames") or args["poses"][-1]["frame"]+1
    if args["poses"][-1]["frame"] < n-1:
        args = dict(args, poses=[*args["poses"], dict(frame=n-1)])          # What moves goes on moving after the last pose.
    # A support that two poses share holds like a contact.
    args = dict(args, contacts=[*args.get("contacts", ()), *motion_keys.implied(args)])
    closed, both = {}, {}
    stations = {} if wished and motion_rules.rule() >= 63 else None
    poses, stands, rows, last = args["poses"], stances(args, closed=closed if explain else None, stations=stations), [], None
    asked = wishes(poses)
    if not any(stands) and not wished:
        if explain:
            decisions(feedback, requested, args, [], [], closed, both, len(original.get("contacts", ())))
        return None
    # The placement is known through pickup. After that the carrier decides it, and the provisional
    # stationary track would make the hand reach for the place it just left. A snap starts at the palm.
    things = solver.tracks_of(args, n, None)
    for obj in args.get("objects", ()):
        until = min((flight["startFrame"] for flight in obj.get("flights", ())), default=n)
        if obj.get("held"):
            hold = obj["held"][0]
            until = min(until, hold["startFrame"] if hold.get("snap") else hold["startFrame"]+1)
        if until < n:
            things[obj["name"]] = tuple(track[:until] for track in things[obj["name"]])
    runs = list(reaches(args, stands, things, n, asked, both=both if explain else None, stations=stations))
    for run in runs:
        if "station" in run:
            stands[run["keys"][0]] = stations[run["keys"][0]]
    # An arm-only reach leaves no body to restore. Its contact still delays the next reach,
    # even when a named way starts a new stretch or the other hand takes over.
    releases = {}
    for run in runs:
        if run["release"] is not None:
            releases[run["later"]] = max(releases.get(run["later"], 0), run["release"])
    for run in runs:
        if run["keys"][0] in releases:
            run["afterContact"] = releases[run["keys"][0]]
    busy, starts = [(poses[run["keys"][0]]["frame"], run["end"]) for run in runs], {run["keys"][0] for run in runs if run["wish"] or not wished}
    said, jobs = {pose["frame"]: pose for pose in poses}, [(run["keys"][0], 0, run) for run in runs]+[(i, 1, (spot, seconds)) for i, spot, seconds in looks(args, things, n, busy)]
    left, waiting = None, None                                 # A stretch that ends where the other hand begins: its body, and the row that brings it up if nobody goes on.

    def add(row, more):
        """Two pieces of advice may meet in one pose. The later one leaves out what the earlier one has said, so it does not matter who pastes what first."""
        nonlocal said
        more = [dict(frame=patch["frame"], **rest) for patch in more if (rest := unsaid({k: v for k, v in patch.items() if k != "frame"}, said.get(patch["frame"], {})))]
        pasted = {pose["frame"]: pose for pose in applied(dict(poses=list(said.values())), [dict(write=more)])["poses"]}
        if len(pasted) > motion_keys.MAX_POSES:
            for key in ("write", "tried"):
                row.pop(key, None)
            if "done" in row:
                row["done"] = False
            row["why"] += f" Written out it would take more than {motion_keys.MAX_POSES} poses."
            return
        if not wished or "done" in row:                        # Else it is only advice, and the rest goes by what is really there.
            said = pasted
        row["write"] = sorted([*row.get("write", ()), *more], key=lambda patch: patch["frame"])
    many, named = 0, {}
    for i, kind, job in sorted(jobs, key=lambda job: job[:2]):
        wish = asked[i] if kind else job["wish"]
        many += not kind
        if stands[i] is None or args.get("draft") and not wish:
            continue
        up, ends, counts = [], None, bool(wish) or not wished      # Advice beside what is asked for is not done, so nothing goes on from it.
        if kind and wish in WAYS and wish != "stand":
            row = dict(part="head", frame=poses[i]["frame"], way=wish, why=f"{NOUN[wish]} needs a hand target. A look alone can only turn the body.")
            after = stands[i]
        elif kind:
            row, after = look(args, stands[i], i, *job, size)
        elif many > MOST:
            row, after = dict(part="both-hands" if job.get("apart") is not None else job["side"]+"-hand", frame=poses[i]["frame"], way="none", why=f"Only the first {MOST} stretches of a request are worked out."), stands[i]
        else:
            goes_on = left if counts and waiting and waiting[2] == i else None
            job["next"] = min((k for k in starts if k > job["keys"][-1]), default=len(poses))
            job["retry"] = i in _retry
            job["explain"] = explain
            row, up, way, after, ends = reach_of(args, stands, job, last, size, goes_on, wish, _reserve)
            if motion_rules.rule() >= 64 and wish == "auto":
                from motion_way_walk import busy
                if note := busy(args, job):
                    row["why"] = (row.get("why", "")+" "+note).strip()
                    row["done"] = way is not None
            last = way if counts else last
            if waiting and counts:
                no_rise = goes_on and goes_on[2] and "needsSeconds" in row and poses[i]["frame"]-goes_on[3] < DROP*FPS
                if not (goes_on and "write" in row or no_rise):
                    add(*waiting[:2])                          # Nobody goes on from there.
                left, waiting = None, None
        if row is None:
            continue
        if not kind and explain:
            job["wayIndex"] = len(rows)
        rows.append(row)
        write = row.pop("write", None)
        if wish:
            row.pop("tried", None)
            row.setdefault("done", write is not None or "why" not in row)  # An arm that does it alone needs nothing.
        if write is not None:
            add(row, write)
        if not kind:
            if row.get("done") and wish in WAYS and wish != "stand" and not job.get("both"):
                named[job["side"], job["later"]] = wish
            previous = named.get((job["side"], i))
            if previous and not wish and row.get("write"):
                row["why"] += f" This is advice only. The earlier {previous} ended when the hand changed target. To have the body filled in, specify a way at frame {poses[i]['frame']} or use way auto from the start."
        if ends and ends[2] and row.get("done") and not job.get("both"):
            # A bare stand has no reach of its own to report a hand that cannot yet move.
            hand, held = job["side"], job["end"]
            for j in range(i+1, len(poses) if job["later"] is None else job["later"]+1):
                pose = poses[j]
                if pose.get("way") != "stand" or {"position", "relax"} & pose.get(hand+"Hand", {}).keys():
                    continue
                if pose["frame"] <= held:
                    failure = dict(why=f"The {hand} hand still has to stay there. End its hold and write relax or a new hand target to stand up.")
                elif held > poses[job["keys"][-1]]["frame"] and pose["frame"]-held < DROP*FPS and j not in starts:
                    failure = late(DROP, held, f"The body has to rise after the {hand} hand lets go.", "stand")
                    up = []
                else:
                    continue
                rows.append(dict(part="body", frame=pose["frame"], way="stand", done=False, **failure))
        if up and "write" in row:
            if counts and job["later"] in starts:
                left, waiting = ends, (row, up, job["later"])
            else:
                add(row, up)
        if not counts:
            continue
        if not kind and ("write" not in row and "why" in row):
            failed.add(i)
        # Later stretches start where this one ends, until the request says something else.
        for k in range((i if kind else job["keys"][-1])+1, len(stands)):
            if stands[k] is None or {"position", "yawDegrees"} & poses[k].get("pelvis", {}).keys() or stands[k]["planted"] == "written":
                break
            gone = np.abs(after["at"]-stands[k]["at"]).max() > .01 or after["yaw"] != stands[k]["yaw"]
            stands[k] = dict(stands[k], at=after["at"], yaw=after["yaw"], feet={} if gone else stands[k]["feet"])
    if waiting:
        add(*waiting[:2])
    # Retry only once, and only the walks whose return was left to a reach that failed.
    if failed and not _retry:
        retry = {run["keys"][0] for run in runs if run.get("deferred") and run["next"] in failed}
        if retry:
            return advise(original, size, feedback=feedback, requested=requested, _retry=retry, _reserve=_reserve)
    for row in rows:
        if row.get("write") == []:
            row.pop("write")
            row.pop("tried", None)
    told = {k for _, kind, job in jobs for k in (job["keys"] if not kind else ())} | {i for i, kind, _ in jobs if kind}
    for i, pose in enumerate(poses):
        if pose.get("way", "stand") != "stand" and not any(k >= i if pose["way"] == "auto" else k == i for k in told):
            rows.append(dict(part="body", frame=pose["frame"], way=pose["way"], done=False, why=f"way has nothing to do from frame {pose['frame']} on. It needs one hand or a look with a place in "
                             "the world, on feet, and a pose that leaves out pelvis.position, its pitch and roll, and spine."))
    if explain:
        decisions(feedback, requested, args, rows, runs, closed, both, len(original.get("contacts", ())))
    return rows or None


def fill(args, rows):
    """The request with the poses of the ways that it asks for. They are told as `wrote`."""
    filled = applied(args, [row for row in rows if row.get("done")])
    walks = {row["walk"]["frame"]: row["walk"]["roomMetres"] for row in rows if row.get("done") and "walk" in row}
    if walks:
        filled["_approaches"] = walks
        early = {row["walk"]["arrival"]: row for row in rows if row.get("done") and "overlap" in row.get("walk", {})}
        if early:
            filled["_early"] = early
    for row in rows:
        if row.get("done") and "write" in row:
            row["wrote"] = row.pop("write")
            if motion_rules.rule() >= 64 and row["part"].endswith(("-hand", "-hands")):
                # The body goes there for this hand. Whoever moves hands afterwards has to leave it in its place.
                filled.setdefault("_planned", []).append((row["part"], row["startFrame"], row["endFrame"]))
    return filled


def applied(args, rows):
    """The request with the poses of this advice pasted in. What the request says itself stays."""
    poses = {pose["frame"]: dict(pose) for pose in args["poses"]}
    for row in rows:
        for patch in row.get("write", ()):
            pose = poses.setdefault(patch["frame"], dict(frame=patch["frame"]))
            for key, value in patch.items():
                pose[key] = {**value, **pose[key]} if isinstance(value, dict) and key in pose else pose.get(key, value)
    poses = [poses[frame] for frame in sorted(poses)]
    return dict(args, poses=poses)


def missed(report, row):
    """How far the hand of this advice stays from its place in a report."""
    return max((one["maxShortfallMetres"] for one in report.get("reach", ()) if (one["joint"] == row["part"] or row["part"] == "both-hands" and one["joint"].endswith("-hand")) and one["startFrame"] < row["endFrame"] and row["startFrame"] < one["endFrame"]), default=0.)


def unverified(row):
    """No copyable poses after a timeout or unavailable solve."""
    for key in ("write", "tried"):
        row.pop(key, None)
    row["trialState"] = "unverified"
    row["why"] += UNVERIFIED


def settle(row, before, after):
    """What came of the poses when they were tried. after is None where they made something worse: then nobody should paste them."""
    if after is None:
        for key in ("write", "tried"):
            row.pop(key, None)
        row["why"] += REFUSED
    else:
        row["tried"] = {"from": round(before, 4), "to": round(after, 4), "unit": "m"}


def verify(stated, report):
    """The way, the reason and the poses are worked out again, and how far the hand was off is measured again. What only a trial can know, how far it was off
    with the poses pasted in, is taken over if it can be true: nobody solves the changed request once more."""
    rows = report["ways"]
    if not isinstance(stated, list) or len(stated) != len(rows) or not all(isinstance(row, dict) for row in stated):
        raise ValueError("Ways does not match the delivered motion")
    for told, row in zip(stated, rows):
        tried = told.get("tried")
        if "write" in row and "write" not in told:
            if motion_rules.rule() >= 57 and told.get("trialState") == "unverified":
                unverified(row)
            else:
                settle(row, 0., None)
        elif motion_rules.rule() >= 57 and "write" in row and not isinstance(tried, dict):
            raise ValueError("Ways cannot offer unverified poses")
        elif "write" in row and isinstance(tried, dict) and set(tried) == {"from", "to", "unit"} and tried["unit"] == "m" and all(type(tried[key]) in (int, float) for key in ("from", "to")):
            before = missed(report, row)
            if abs(tried["from"]-before) < 2e-4 and 0 <= tried["to"] <= max(motion_rules.at("reach.target"), .15*before)+1e-4:
                row["tried"] = tried
