"""Solve several performers together. Each one is solved alone against the others as they are by now, in turns, until nobody moves.

A partner is nothing but moving places to the solver of motion_keyframe, so every rule of a single performance holds here too.
"""
import hashlib
import math

import numpy as np

from compose import load_clip, promote, skeleton
import motion_keys as keys
import motion_keys_solve as solver
from motion_keys_solve import SIDES, apply, ease, matrix
import motion_alive
import motion_hits
import motion_react
import motion_cast as cast
import motion_cast_body as body
from motion_solids import Solid

ROUNDS, SETTLED = 14, 5e-5                     # turns at most, and metres that nobody moves any more
GLANCE = .008                                  # metres that something may move before a gaze follows again
FREEZE = 4                                     # turns after which a blow keeps its direction
UP = np.array([0., 1., 0.])
LYING = dict(rest=.016, grip=.022)             # metres that the skin of a hand may be in what it lies on
# How two hands lie in each other: metres that each palm reaches past the middle and stays off it, and how far the fingers dip.
CLASP = dict(shake=(.024, .008, 14.), clap=(0., .004, 0.), hold=(.006, .006, 12.), clasp=(.10, .004, 5.))
HANG, LEAN = 14., 60.                          # degrees that held hands point forward when they hang, and that one of two may lean to its side
# Where a hand is before it touches and after it has let go, in its own axes: towards the fingers, off its back, towards the thumb.
HOVER, WAIT = dict(shake=(-.10, .05, 0.), clap=(0., .10, 0.), hold=(0., .07, 0.), clasp=(-.10, .06, 0.), rest=(-.02, .09, 0.), grip=(-.02, .09, 0.), take=(-.02, .07, 0.)), 6
FINGERS = dict(shake=dict(thumb=.58, index=.35, middle=.4, ring=.45, pinky=.5), clap=dict(shape="open", spread=.35), hold=dict(thumb=.45, index=.5, middle=.55, ring=.55, pinky=.55),
               clasp=dict(thumb=.5, index=.62, middle=.66, ring=.68, pinky=.7),
               take=dict(thumb=.6, index=.6, middle=.62, ring=.65, pinky=.7),
               grip=dict(thumb=.5, index=.62, middle=.66, ring=.68, pinky=.7), rest=dict(thumb=.2, index=.12, middle=.12, ring=.15, pinky=.2),
               strike={name: 1. for name in keys.DIGITS})
SLAP = dict(shape="open", spread=.2)
ARM = .60                                      # metres from the shoulder that a palm reaches with ease
PUMP = 11., .045                               # frames of one shake, metres up and down


def shrunk(args, size):
    """What a scene has put into the request of one performer, in the metres of the reference body."""
    objects = [dict(row, track=(row["track"][0], row["track"][1]/size)) if "track" in row else row for row in args.get("objects", ())]
    contacts = [dict(row, anchor=[v/size for v in row["anchor"]]) if "anchor" in row else row for row in args.get("contacts", ())]
    rides = [dict(row, pelvis=row["pelvis"]/size) for row in args.get("rides", ())]
    hovers = [dict(row, away=[v/size for v in row["away"]]) for row in args.get("hovers", ())]
    return dict(args, objects=objects, contacts=contacts, rides=rides, hovers=hovers)


def spun(yaw, count=None):
    turned = matrix(np.array([0., math.radians(yaw), 0.]))
    return turned if count is None else np.tile(turned, (count, 1, 1))


class Actor:
    """One performer: what it was asked to do, and the motion that it has by now."""

    def __init__(self, name, spec, ground):
        self.name, self.asked, self.size, self.ground = name, spec, spec.get("characterScale", 1.), ground
        self.base = self.labels = self.clip = self.came = None
        self.r = self.p = self.tracks = self.place = None
        self.leans, self.detours, self.sourced, self.parts, self.told, self.eased, self.alone, self.plain = [], [], {}, {}, [], [], None, None
        self.roomy = False
        self.glances, self.solved = {}, None        # what gazes follow, and the digest of the request that gave this motion

    def __repr__(self):
        return f"Actor({self.name})"

    def pose(self, r, p):
        """Take over a motion. All places on this body are asked for again."""
        self.r, self.p, self.parts = r, p, {}
        self.tracks = solver.forward(r, p, skeleton(77), offsets())
        self.tracks = dict(global_rot_mats=self.tracks[0], posed_joints=self.tracks[1], root_positions=p)

    def frame(self, part):
        if part not in self.parts:
            self.parts[part] = body.frame(self.tracks, part, self.size)
        return self.parts[part]

    def brought(self, part):
        """Rotation and place of this part in the finished take that the performer came with, before the scene moves anything. None without one."""
        if self.base is None:
            return None
        if self.came is None:
            turned, xyz = solver.forward(*self.base, skeleton(77), offsets())
            self.came = dict(global_rot_mats=turned, posed_joints=xyz, root_positions=self.base[1])
        return body.frame(self.came, part, self.size)


def offsets():
    parents, rest = skeleton(77).joint_parents.tolist(), body.rest()
    return np.array([rest[j]-rest[p] if p >= 0 else rest[j] for j, p in enumerate(parents)])


def scale_of(spec):
    """A finished take of another size brings that size along."""
    if "characterScale" in spec or "source" not in spec:
        return spec.get("characterScale", 1.)
    import motion_cast_files as files
    return files.context(spec["source"]).get("characterScale", 1.)


def read_take(actor, spec):
    """The finished motion of a performer at its place, before it is known how long the scene is."""
    row = {k: v for k, v in (("source", spec["source"]), ("startFrame", spec.get("sourceStart")), ("endFrame", spec.get("sourceEnd"))) if v is not None}
    r, p, meta = load_clip(row, retain_rate=True)
    if r.shape[1] == 34:
        raise ValueError(f"performers.{actor.name}.source is a G1 robot. A scene needs human skeletons.")
    from engine import arrays
    from plugin import source
    saved = arrays(source(spec["source"], {".npz"})).get("foot_contacts")
    place = spec.get("place", {})
    turn, at = spun(place.get("yawDegrees", 0.)), np.array(place.get("position", [0., 0., 0.]), float)
    r = promote(r).astype(float).copy()
    r[:, 0] = turn @ r[:, 0]
    p = (p.astype(float)*actor.size @ turn.T+at)/actor.size
    actor.clip = dict(meta, yaw=place.get("yawDegrees", 0.), at=at.tolist())
    if saved is not None and len(saved) >= meta["endFrame"]:
        actor.labels = saved[meta["startFrame"]:meta["endFrame"]]
    return r, p


def waiting(count, start, n):
    """Which frame of a take every frame of the scene shows: it waits in its first pose and stays in its last one."""
    return np.clip(np.arange(n)-start, 0, count-1)


class Stage:
    def __init__(self, args, progress=lambda text: None):
        self.args, self.progress, self.ground = args, progress, args.get("groundMetres", 0.)
        self.actors, takes = {}, {}
        for name, spec in args["performers"].items():
            size = scale_of(spec)
            spec = dict(spec, characterScale=size) if size != 1. else spec
            height = solver.initial_height(spec) if "poses" in spec and "source" not in spec else 1.
            actor = self.actors[name] = Actor(name, cast.placed(spec, height, self.ground), self.ground)
            if "source" in spec:
                takes[name] = read_take(actor, spec)
        ends = [spec["poses"][-1]["frame"]+1 for spec in args["performers"].values() if "poses" in spec]
        ends += [len(p)+args["performers"][name].get("startFrame", 0) for name, (_, p) in takes.items()]
        self.n = args.get("frames") or min(max(ends), cast.MAX_FRAMES)
        for name, (r, p) in takes.items():
            actor = self.actors[name]
            at = waiting(len(p), args["performers"][name].get("startFrame", 0), self.n)
            actor.base = r[at], p[at]
            actor.labels = None if actor.labels is None else actor.labels[at]
        self.touches = [dict(row, index=i, kind=cast.kind_of(row)) for i, row in enumerate(args.get("touches", ()))]
        self.blows = [dict(row, index=i) for i, row in enumerate(args.get("reactions", ()))]
        for row in self.touches:
            if reaction := cast.reaction_of(row):
                self.blows.append(dict(reaction, performer=row["on"].split(".")[0], part=row["on"].split(".")[1], frame=row["startFrame"], by=row["who"], touch=row["index"]))
        self.things = [dict(row, held=[dict(hold) for hold in row["held"]]) if "held" in row else dict(row) for row in args.get("objects", ())]
        self.brought()
        self.ways, self.round, self.rounds, self.lifts = {}, 0, [], {}
        self.notes, self.passes, self.begun = [], (1, 1), 0.         # what to tell, this pass and the most there can be, and the metres that it began with
        if "frames" not in args and max(ends) > cast.MAX_FRAMES:
            self.notes.append(f"The finished takes go on to frame {max(ends)}, and a scene has at most {cast.MAX_FRAMES} frames. The rest was left out. {cast.LONGER}")
        self.edits = {name: self.edited(name) for name in self.actors}

    def brought(self):
        """What stands around a finished take comes onto the stage with it."""
        import motion_cast_files as files
        names, self.props, self.boxes = {row["name"] for row in self.things}, [], list(self.args.get("obstacles", ()))
        for name, spec in self.args["performers"].items():
            if "source" not in spec:
                continue
            clip, start = self.actors[name].clip, spec.get("startFrame", 0)
            for row in files.things_of(spec["source"]):
                if len(row["positions"]) < clip["endFrame"]:
                    continue
                at = clip["startFrame"]+waiting(clip["endFrame"]-clip["startFrame"], start, self.n)
                turn = spun(clip["yaw"])
                new = row["name"] if row["name"] not in names else f"{name}-{row['name']}"
                names.add(new)
                moved = lambda frame: int(np.clip(frame-clip["startFrame"]+start, 0, self.n))  # noqa: E731, B023
                held = [dict(hold, joint=f"{name}.{hold['joint']}", startFrame=moved(hold["startFrame"]), endFrame=self.n if hold["endFrame"] >= clip["endFrame"] else moved(hold["endFrame"]))
                        for hold in row["held"]]
                self.props.append(dict({k: row[k] for k in ("points",) if k in row}, name=new, origin=row["origin"], track=(
                    turn @ row["turned"][at], row["positions"][at] @ turn.T+clip["at"]), held=[hold for hold in held if hold["endFrame"] > hold["startFrame"]+1], boxes=row["boxes"]))
                self.boxes += [dict(box, object=new, name=box["name"] if all(box["name"] != other["name"] for other in self.boxes) else f"{name}-{box['name']}") for box in row["boxes"]]

    def edited(self, name):
        """Does anything in the request change this performer? A finished take that nobody touches stays as it is, to the bit."""
        actor = self.actors[name]
        return actor.base is None or "poses" in actor.asked or "contacts" in actor.asked or any(name in self.moved_by(row) for row in self.touches) or any(
            row["performer"] == name for row in self.blows)

    def moved_by(self, touch):
        """The performers whose hands a touch places."""
        if touch["kind"] == "take":
            old, _ = self.giver(touch)
            return touch["who"].split(".")[0], old["joint"].split(".")[0]
        return touch["who"].split(".")[0], *([touch["on"].split(".")[0]] if cast.KINDS[touch["kind"]] == "hands" else [])

    def giver(self, touch):
        """The hold that a `take` ends and the one it begins, also of things that came along with a finished scene."""
        return cast.giver(touch, dict(objects=[*self.things, *self.props]))

    # ---- where everything is ------------------------------------------------------------------------------------------

    def frame(self, text):
        """Rotation and place of `b.right-hand` in every frame, or of the line between two of them."""
        parts = text.split("+")
        if len(parts) == 1:
            name, part = text.split(".")
            return self.actors[name].frame(part)
        (_, one), (_, other) = (self.frame(part) for part in parts)
        way = other-one
        across = way/np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        ahead = np.cross(across, UP)
        ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
        return np.stack((across, np.cross(ahead, across), ahead), axis=-1), (one+other)/2

    def tracks_of_things(self):
        """Every thing of the scene, whoever has it."""
        rows = []
        for row in self.things:
            held = [dict(hold, **({"lean": hold["lean"]} if hold.get("lean") else {})) for hold in row.get("held", ())]
            rows.append(dict(row, held=held) if held else row)
        found = solver.object_tracks(rows, self.n, self.frame)
        found.update({row["name"]: row["track"] for row in self.props})
        return found

    def rough(self, actor):
        """Somebody who has not been solved yet stands at the place of its first pose."""
        if actor.base is not None:
            return actor.pose(*actor.base)
        first = actor.asked["poses"][0].get("pelvis", {})
        start = solver.preset("stand")
        r = np.tile(start["joints"], (self.n, 1, 1, 1))
        r[:, 0] = spun(first.get("yawDegrees", 0.) if "space" not in first else 0.)
        at = first["position"] if "position" in first and "space" not in first else [0., start["height"]*actor.size+self.ground, 0.]
        actor.pose(r, np.tile(np.array(at, float)/actor.size, (self.n, 1)))

    # ---- touches ------------------------------------------------------------------------------------------------------

    def middle(self, touch):
        """Where two hands meet: a point and the horizontal way from the first performer to the second, in every frame."""
        (a, one), (b, other) = (touch[key].split(".") for key in ("who", "on"))
        first, second, start = self.actors[a], self.actors[b], touch["startFrame"]
        arms = [body.shoulder(actor.tracks, part.split("-")[0], actor.size) for actor, part in ((first, one), (second, other))]
        way = (second.frame("pelvis")[1]-first.frame("pelvis")[1])*[1., 0., 1.]
        far = np.linalg.norm(way, axis=1, keepdims=True)
        way = np.where(far > .1, way/np.maximum(far, 1e-9), way[start]/max(np.linalg.norm(way[start]), 1e-9))
        kind, spot = touch["kind"], (arms[0]+arms[1])/2
        high = lambda part: (first.frame(part)[1][:, 1]+second.frame(part)[1][:, 1])/2  # noqa: E731
        if kind == "shake":
            spot[:, 1] = high("chest")-.16*(first.size+second.size)/2
        elif kind == "clasp":
            spot[:, 1] = high("chest")-.06*(first.size+second.size)/2
        elif kind == "clap":
            spot[:, 1] = high("head")+.02
        elif hands := [at for actor, part in ((first, one), (second, other)) if (at := actor.brought(part)) is not None]:
            # Finished takes know where these hands are. Halfway between them both have the least way to go, and one take alone shows the other where to come.
            spot = np.mean([at for _, at in hands], axis=0)
        else:
            spot[:, 1] = high("pelvis")-.21*(first.size+second.size)/2
        # Both bodies sway. Hands that hold each other follow slowly.
        spot = np.stack([solver.smooth(v, mode="reflect", reflect_type="odd") for v in spot.T], axis=1)
        if "meetAt" in touch:
            spot = spot-spot[start]+np.array(touch["meetAt"], float)
        if kind == "shake" and touch.get("pumps", 2):
            count, (period, size) = touch.get("pumps", 2), PUMP
            begin = start+max(3, int(.2*(touch["endFrame"]-start)))
            period = min(period, max(5., (touch["endFrame"]-3-begin)/count))
            x = np.clip((np.arange(self.n)-begin)/period, 0., count)
            fade = 1.-.35*x/max(1, count)
            spot[:, 1] -= size*fade*np.sin(2*np.pi*x)*ease(x*4.)
        return spot, way

    def clasped(self, touch):
        """The two hands of a clasp: joint, rotation and palm centre of each in every frame."""
        spot, way = self.middle(touch)
        past, off, dip = CLASP[touch["kind"]]
        rows, taken = [], self.holding(touch) if touch["kind"] == "hold" else None
        for text, sign in ((touch["who"], 1.), (touch["on"], -1.)):
            name, part = text.split(".")
            side, ahead = part.split("-")[0], way*sign
            left = np.cross(UP, ahead)
            inward = left if side == "right" else -left
            if touch["kind"] in ("shake", "clasp"):
                fingers, faces = ahead*math.cos(math.radians(dip))-UP*math.sin(math.radians(dip)), inward
            elif touch["kind"] == "clap":
                fingers, faces = np.tile(UP, (self.n, 1))+.12*ahead, ahead
            else:
                # Hand in hand beside each other: who leads has the back of the hand in front.
                front = self.fronts(name)
                faces = -front if sign > 0 else front
                fingers = -np.tile(UP, (self.n, 1))+.25*front
                if taken is not None:
                    fingers, faces = taken[0][text], -sign*taken[1]
            turned = hand_axes(side, fingers, faces)
            rows.append((name, part, turned, spot+past*(ahead if touch["kind"] != "hold" else 0.)-off*faces))
        return rows if "meetAt" in touch else self.nearer(rows)

    def holding(self, touch):
        """How hands that hold each other in finished takes lie: where the fingers of each point, and where the back of the leading hand looks. None
        without a take: such hands hang.

        The palms lie on each other, so both hands are raised by the same angle, the mean of the takes: 0 hangs down with the back of the hand in front,
        90 points ahead, 180 points up with the palm in front, as an arm turns that is lifted forward. On the other palm each leans to its side as it did."""
        texts = touch["who"], touch["on"]
        one, other = (self.fronts(text.split(".")[0]) for text in texts)
        front = one+other if np.sum(one*other, axis=1).min() > 0. else one
        front = front/np.maximum(np.linalg.norm(front, axis=1, keepdims=True), 1e-9)
        left, ways = np.cross(UP, front), {}
        for text in texts:
            name, part = text.split(".")
            if (came := self.actors[name].brought(part)) is not None:
                ways[text] = came[0][:, :, 0]*SIDES[part.split("-")[0]]["sign"]
        if not ways:
            return None
        calm = lambda v: np.radians(solver.smooth(v, mode="reflect", reflect_type="odd"))[:, None]  # noqa: E731
        way = np.mean(list(ways.values()), axis=0)
        down, ahead = -way[:, 1], np.sum(way*front, axis=1)
        raised = (np.degrees(np.arctan2(ahead, down))+135.) % 360.-135.
        # Hands that point at each other do not say how far they are raised. The less they say, the more they hang.
        raised = calm(HANG+(raised-HANG)*ease(np.hypot(down, ahead)/.5))
        middle, back = front*np.sin(raised)-UP*np.cos(raised), front*np.cos(raised)+UP*np.sin(raised)
        fingers = {}
        for text in texts:
            aside = np.sum(ways[text]*left, axis=1) if text in ways else np.zeros(self.n)
            lean = calm(np.clip(np.degrees(np.arcsin(np.clip(aside, -1., 1.))), -LEAN, LEAN))
            fingers[text] = middle*np.cos(lean)+left*np.sin(lean)
        return fingers, back

    def nearer(self, rows):
        """Hands that meet go towards the one who cannot reach that far, as long as the other one can."""
        ways, far = [], []
        for name, part, _, at in rows:
            actor = self.actors[name]
            way = body.shoulder(actor.tracks, part.split("-")[0], actor.size)-at
            size = np.linalg.norm(way, axis=1)
            ways.append(way/np.maximum(size, 1e-9)[:, None])
            far.append(size-ARM*actor.size)
        shift = np.zeros((self.n, 3))
        for one, other in ((0, 1), (1, 0)):
            shift += np.minimum(np.maximum(0., far[one]), np.maximum(0., -far[other]))[:, None]*ways[one]
        if np.abs(shift).max() > 1e-4:
            shift = np.stack([solver.smooth(v) for v in shift.T], axis=1)
            rows = [(name, part, turned, at+shift) for name, part, turned, at in rows]
        return rows

    def fronts(self, name):
        """The horizontal way this body faces."""
        ahead = self.actors[name].frame("pelvis")[0][:, :, 2]*[1., 0., 1.]
        return ahead/np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)

    def reached(self, touch):
        """The hand or foot that goes to a place on a partner: rotation or None, and the place of its palm or sole."""
        name, part = touch["who"].split(".")
        on, place = touch["on"].split(".")
        actor, partner, at, side = self.actors[name], self.actors[on], touch["startFrame"], part.split("-")[0]
        hand, kind = part.endswith("hand"), touch["kind"]
        start = body.shoulder(actor.tracks, side, actor.size)[at] if hand else actor.frame(part)[1][at]+[0., .4, 0.]
        spot, out = body.skin(partner.tracks, place, partner.size, toward=start, at=at, offset=touch.get("offset", (0., 0., 0.)))
        turned, _ = partner.frame(place)
        tip = touch.get("tip") or ("instep" if not hand else "knuckles" if kind == "strike" else "palm")
        if kind == "strike" or not hand:
            own, _ = actor.frame(part)
            if hand:
                goal = spot-apply(own, body.tip(side, tip)-body.tip(side, "palm"))*actor.size
                # What is hit flies off faster than a fist can follow.
                arm = body.shoulder(actor.tracks, side, actor.size)
                way, full = goal-arm, ARM*actor.size
                far = np.linalg.norm(way, axis=1, keepdims=True)
                short = np.where(np.arange(self.n)[:, None] > at, np.minimum(1., full/np.maximum(far, 1e-9)), 1.)
                return None, arm+way*short
            ankle = spot-apply(own, body.tip(side, tip))*actor.size
            return None, ankle-UP*(solver.foot_height(own, 0.)*actor.size)[:, None]
        spot = spot+out*self.lifts.get(touch["index"], 0.)
        normal, chest = out[at], self.actors[name].frame("chest")[0][at]
        if kind == "grip":
            _, axis = partner.frame(place)
            first, second = (partner.tracks["posed_joints"][at, body.names().index(place.split("-")[0].capitalize()+joint)] for joint in body.LIMBS[place.split("-", 1)[1]][:2])
            line = second-first
            normal = normal-line*(normal @ line)/(line @ line)
            normal /= np.linalg.norm(normal)
            line = line/np.linalg.norm(line)
            inner = chest[:, 0]*(1. if side == "right" else -1.)
            thumb = line if line @ (.8*UP+.6*inner) > 0 else -line
            goal = np.stack((np.cross(normal, thumb), normal, thumb), axis=-1)
        else:
            # Fingers lie the way the forearm comes. Straight onto a wall they point up.
            along = lambda v: v-normal*(v @ normal)  # noqa: E731
            fingers = along(forearm(start, spot[at], chest, side, actor.size))
            fingers = fingers+along(UP)*max(0., .5-np.linalg.norm(fingers))
            goal = hand_axes(side, fingers[None], -normal[None])[0]
        # From there on the hand turns with what it lies on.
        return turned @ (turned[at].T @ goal), spot

    def taken(self, touch):
        """The hand that takes a thing from a partner: opposite to the hand that gives it, or next to it on a long handle."""
        old, new = self.giver(touch)
        a, name, part = touch["startFrame"], *touch["who"].split(".")
        actor, side = self.actors[name], part.split("-")[0]
        thing = next(row for row in self.things if row["name"] == touch["on"])
        (turned, at), (hand, palm) = self.now[touch["on"]], self.frame(old["joint"])
        chest, start = actor.frame("chest")[0][a], body.shoulder(actor.tracks, side, actor.size)[a]
        if "points" in thing:
            long = turned[a] @ np.array(thing["points"], float)
            line = long/np.linalg.norm(long)
            # Next to the hand that has it, on the side with more room.
            there = float((palm[a]-at[a]) @ line)
            step = .115 if np.linalg.norm(long)-there > .14 else -.115
            spot = at[a]+line*(there+step)
            faces = spot-start
            faces = faces-line*(faces @ line)
            faces /= max(np.linalg.norm(faces), 1e-9)
            up = line if line @ (UP+.3*chest[:, 0]*(1. if side == "right" else -1.)) > 0 else -line
            goal = np.stack((np.cross(-faces, up), -faces, up), axis=-1)
        else:
            boxes = [Solid(box).bounds for box in self.boxes if box.get("object") == touch["on"] and not box.get("ghost")]
            middle = at[a] if not boxes else at[a]+turned[a] @ (np.mean(boxes[0], axis=0)-solver.home_of(thing))
            faces = hand[a][:, 1]                              # towards the giver's palm
            wide = float((middle-palm[a]) @ -hand[a][:, 1])
            spot = middle-faces*max(.02, wide)
            fingers = forearm(start, spot, chest, side, actor.size)
            goal = hand_axes(side, fingers[None], faces[None])[0]
        own, place, until = turned[a].T @ goal, turned[a].T @ (spot-at[a]), new["startFrame"]
        turned, at = turned @ own, at+apply(turned, place)
        # From there on the thing follows this hand, which must not follow itself.
        turned[until+1:], at[until+1:] = turned[until], at[until]
        return turned, at, until, old

    def rows(self):
        """What the touches ask of every performer: contacts, the moving places that they are fixed to, and closed fingers."""
        found = {name: (dict(contacts=[], objects=[], clasps=[], hovers=[])) for name in self.actors}

        def add(name, part, touch, turned, at):
            end = touch["endFrame"] if touch["kind"] != "take" else touch["until"]+1
            label = f"touches[{touch['index']}] on {touch['on'] if touch['who'].startswith(name+'.') else touch['who']}"
            mine, own = found[name], turned is not None
            mine["objects"].append(dict(name=label, origin=[0., 0., 0.], track=(turned if own else np.tile(np.eye(3), (self.n, 1, 1)), at)))
            mine["contacts"].append(dict(joint=part, object=label, startFrame=touch["startFrame"], endFrame=end, anchor=[0., 0., 0.], **(
                {"turned": np.eye(3)} if own else {}), **({"thing": touch["on"]} if touch["kind"] == "take" else {}), **({"strike": True} if touch["kind"] == "strike" else {}), **(
                {k: touch[k] for k in ("toleranceMetres", "swivelDegrees") if k in touch}), **(
                {"palm": -UP} if touch["kind"] == "strike" and touch.get("tip", "knuckles") == "knuckles" and part.endswith("hand") else {})))
            if own and touch["kind"] in HOVER:
                side = part.split("-")[0]
                x, y, z = HOVER[touch["kind"]]
                mine["hovers"].append(dict(side=side, object=label, startFrame=touch["startFrame"], endFrame=end, before=touch["startFrame"]-WAIT, after=self.n if touch["kind"] == "take" else end-1+WAIT,
                                           away=[x*SIDES[side]["sign"]*self.actors[name].size, y*self.actors[name].size, z]))
            key, near = part.split("-")[0]+"Hand", range(touch["startFrame"], end)
            if part.endswith("hand") and not any("fingers" in pose.get(key, {}) and pose["frame"] in near for pose in self.actors[name].asked.get("poses", ())):
                mine["clasps"].append(dict(side=part.split("-")[0], startFrame=touch["startFrame"], endFrame=end,
                                           fingers=SLAP if touch["kind"] == "strike" and touch.get("tip") in ("palm", "fingertips") else FINGERS[touch["kind"]]))
        for touch in self.touches:
            if touch.get("kept"):
                continue
            if touch["kind"] == "take":
                turned, at, touch["until"], old = self.taken(touch)
                add(*touch["who"].split("."), touch, turned, at)
                # Whoever gives stays on it a moment longer.
                name, part = old["joint"].split(".")
                if touch["endFrame"]-touch["until"] >= 2:
                    found[name]["contacts"].append(dict(joint=part, object=touch["on"], startFrame=touch["until"], endFrame=touch["endFrame"]))
            elif cast.KINDS[touch["kind"]] == "hands":
                for name, part, turned, at in self.clasped(touch):
                    add(name, part, touch, turned, at)
            else:
                name, part = touch["who"].split(".")
                add(name, part, touch, *self.reached(touch))
        return found

    # ---- blows --------------------------------------------------------------------------------------------------------

    def impulses(self):
        found = {name: [] for name in self.actors}
        for k, blow in enumerate(self.blows):
            actor, f = self.actors[blow["performer"]], blow["frame"]
            if "direction" in blow:
                way, speed = np.array(blow["direction"], float), None
                way = way/np.linalg.norm(way)
            elif self.round <= FREEZE or k not in self.ways:
                way, speed = motion_react.way_of(self.frame(blow["by"])[1], f)
                if way is None:
                    name, part = blow["by"].split(".")
                    attacker = self.actors[name]
                    side, _, limb = part.partition("-")
                    if side in SIDES and limb in ("foot", "shin", "knee", "thigh"):
                        start = attacker.tracks["posed_joints"][f, SIDES[side]["leg"][0]]*attacker.size
                    elif side in SIDES:
                        start = body.shoulder(attacker.tracks, side, attacker.size)[f]
                    else:
                        start = attacker.tracks["posed_joints"][f, body.names().index("Chest")]*attacker.size
                    way = body.skin(actor.tracks, blow["part"], actor.size)[0][f]-start
                    way /= max(np.linalg.norm(way), 1e-9)
                if blow.get("kind") == "pull":
                    way = self.fronts(blow["by"].split(".")[0])[f]*-1. if speed < .3 else way
            else:
                way, speed = self.ways[k]
            self.ways[k] = way, speed
            tracks, size, index = actor.tracks, actor.size, body.names().index
            told = dict(head=tracks["global_rot_mats"][f, index("Head")], chest=tracks["global_rot_mats"][f, index("Chest")], pelvis=spun_front(tracks["global_rot_mats"][f, 0]),
                        neck=tracks["posed_joints"][f, index("Neck1")]*size, waist=tracks["posed_joints"][f, index("Spine1")]*size,
                        feet={side: actor.frame(side+"-foot")[1][f] for side in SIDES})
            place = body.skin(tracks, blow["part"], size)[0][f]
            row = motion_react.answer(dict(blow, way=way, place=place), told, self.n)
            blow["told"] = dict(row.pop("told"), way=[round(float(v), 2) for v in way], **({"speed": round(speed, 1)} if speed is not None else {}))
            found[blow["performer"]].append(row)
        return {name: motion_react.together(rows) for name, rows in found.items()}

    # ---- one performer against the others -----------------------------------------------------------------------------

    def rides(self, actor):
        """Stretches in which a partner carries this pelvis, frame by frame."""
        rows, open_ = [], []
        for pose in [*actor.asked.get("poses", ()), {"frame": self.n, "pelvis": {}}]:
            spot = pose.get("pelvis", {})
            if open_ and spot.get("space") != open_[-1]["pelvis"]["space"]:
                rows.append(open_)
                open_ = []
            if "space" in spot:
                open_.append(pose)
        found = []
        for poses in rows:
            frames = np.array([pose["frame"] for pose in poses])
            last = [[0., 0., 0.]]
            for pose in poses:
                last.append([pose["pelvis"].get(name+"Degrees", last[-1][k]) for k, name in enumerate(("yaw", "pitch", "roll"))])
            values = np.concatenate((np.array([pose["pelvis"]["position"] for pose in poses], float), np.array(last[1:], float)), axis=1)
            span = np.arange(frames[0], frames[-1]+1)
            i, moved = solver.follow(frames, np.diff(values, axis=0), [pose.get("ease", "smooth") for pose in poses], span.astype(float))
            local = values[i]+moved
            turned, at = (track[span] for track in self.space_of(poses[0]["pelvis"]["space"]))
            angles, _ = solver.attitude(turned @ solver.body(*local[:, 3:].T))
            angles[:, 0] = np.degrees(np.unwrap(np.radians(angles[:, 0])))
            found.append(dict(startFrame=int(frames[0]), endFrame=int(frames[-1]), pelvis=at+apply(turned, local[:, :3]), angles=angles))
        return found

    def space_of(self, text):
        return self.frame(text) if "." in text else self.now[text]

    def request(self, actor, touches, impulse, solved=False):
        """The scene as this one performer sees it, in the terms of motion_keyframe and in real metres. solved adds how things lie in the fist by now."""
        asked = actor.asked
        poses, contacts = [dict(pose) for pose in asked.get("poses", [{"frame": 0}])], [dict(row) for row in asked.get("contacts", ())]
        if not solved:
            poses = self.landing(actor, poses)
        rides, spots = self.rides(actor), [(text, place) for text, place in cast._places(self.args, actor.name, dict(asked, poses=poses)) if "." in text]
        names = {text for text, _ in spots}
        used = {text for text, place in spots if not place.endswith(".lookAt")}
        for ride in rides:
            for pose in poses:
                if ride["startFrame"] <= pose["frame"] <= ride["endFrame"]:
                    k = pose["frame"]-ride["startFrame"]
                    yaw, pitch, roll = ride["angles"][k].tolist()
                    pose["pelvis"] = dict(position=ride["pelvis"][k].tolist(), yawDegrees=yaw, pitchDegrees=pitch, rollDegrees=roll)
        objects = []
        for row in self.things:
            mine = [dict({k: v for k, v in hold.items() if k != "lean" or solved and v is not None}, joint=hold["joint"].split(".")[1], **({"passed": True} if any(other["startFrame"] == hold["endFrame"] for other in row["held"] if other is not hold) else {}))
                    for hold in row.get("held", ()) if hold["joint"].split(".")[0] == actor.name and "+" not in hold["joint"]]
            objects.append(dict({k: row[k] for k in ("name", "points", "axis") if k in row}, origin=solver.home_of(row).tolist(), track=self.now[row["name"]], **({"held": mine} if mine else {})))
        objects += [dict({k: row[k] for k in ("name", "points") if k in row}, origin=row["origin"], track=row["track"]) for row in self.props]
        objects += [dict(name=text, origin=[0., 0., 0.], track=self.frame(text) if text in used else self.glance(actor, text)) for text in sorted(names)]
        found = dict({k: asked[k] for k in cast._OWN if k in asked and k != "contacts"}, frames=self.n, poses=poses, partners=True, rides=rides, objects=[*objects, *touches["objects"]],
                     contacts=[*contacts, *touches["contacts"]], clasps=touches["clasps"], hovers=touches["hovers"], impulse=impulse)
        if self.boxes:
            found["obstacles"] = self.boxes
        if actor.eased:
            found["eased"] = actor.eased
        if "groundMetres" in self.args:
            found["groundMetres"] = self.ground
        if actor.base is not None:
            found["base"] = {k: asked[k] for k in ("source", "degrees") if k in asked}
        return found

    def landing(self, actor, poses):
        """The poses with a hit where a strike of this performer lands. Then the limb is fastest there and not a few frames before."""
        for touch in self.touches:
            name, part = touch["who"].split(".")
            if touch["kind"] != "strike" or name != actor.name or touch.get("kept") or part not in motion_hits.PARTS or actor.base is not None:
                continue
            at, earlier = touch["startFrame"], [pose for pose in poses if pose["frame"] < touch["startFrame"]]
            if not earlier:
                continue
            pose = next((pose for pose in poses if pose["frame"] == at), None)
            if pose is None:
                later = next((pose for pose in poses if pose["frame"] > at), earlier[-1])
                pose = dict(frame=at, support=[text for text in earlier[-1].get("support", ()) if text in later.get("support", ())])
                poses = sorted([*poses, pose], key=lambda row: row["frame"])
            # What the author wrote about this blow wins. The rest of the body keeps its time.
            pose.setdefault("hit", dict(kind="stop", part=part, leadFrames=0, joltDegrees=0.))
        return poses

    def glance(self, actor, text):
        """Where a partner's place is for somebody who only looks at it. Two people who look at each other would nod millimetres back and forth for many rounds."""
        track, old = self.frame(text), actor.glances.get(text)
        if old is None or np.abs(track[1]-old[1]).max() > GLANCE:
            actor.glances[text] = track
        return actor.glances[text]

    def walked(self, actor, request):
        """The same with footsteps, in the metres of the reference body. Blows come on top of the steps."""
        plain = {k: v for k, v in request.items() if k != "impulse"}
        stepped, notes, sourced = keys.walked(plain, actor.base, self.n)
        return dict(stepped, impulse=motion_react.shrunk(request["impulse"], actor.size)), notes, sourced

    def solve(self, actor, touches, impulse):
        request = self.request(actor, touches, impulse)
        if (known := digest(request)) == actor.solved:
            return                                  # Nothing that this performer depends on has moved.
        actor.solved = known
        stepped, notes, sourced = self.walked(actor, request)
        work = solver.Solver(stepped, actor.base, self.n, sourced)
        r, p = work.run()
        actor.pose(r, p)
        actor.detours, actor.sourced, actor.bent, actor.nodded = work.detours, sourced, work.bent, work.nodded
        if work.degrees == "written" and any(blow["performer"] == actor.name for blow in self.blows):
            # The poses returned for a reaction need the final angles of the performer.
            from motion_on_clip import reading
            still = solver.preset("stand")["joints"][4:7]
            actor.bent = reading(r[:, 1] @ r[:, 2] @ r[:, 3])[:, [1, 2, 0]]
            actor.nodded = reading(r[:, 4] @ r[:, 5] @ r[:, 6] @ (still[0] @ still[1] @ still[2]).T)
        actor.stepped, actor.notes, actor.holds, actor.angles = stepped, notes, work.contacts(), work.goal
        for row in work.args.get("objects", ()):
            for hold in row.get("held", ()):
                if hold.get("lean"):
                    own = next(h for thing in self.things if thing["name"] == row["name"] for h in thing["held"]
                               if h["startFrame"] == hold["startFrame"] and h["joint"] == f"{actor.name}.{hold['joint']}")
                    own["lean"] = [] if hold.get("rigid") else hold["lean"]

    def flatten(self):
        """A wrist does not bend far enough for every place, and then fingers would end in the partner. Such a hand stays off as far as that takes."""
        import motion_cast_check as check
        moved = 0.
        for touch in self.touches:
            if touch["kind"] not in LYING or not touch["who"].endswith("hand") or touch.get("kept"):
                continue
            name, part = touch["who"].split(".")
            frames = np.unique(np.linspace(touch["startFrame"], touch["endFrame"]-1, 6).astype(int))
            sunk = -min(check.gap_of(self, touch, {actor: check.Skins(self.actors[actor]) for actor in (name, touch["on"].split(".")[0])}, frames))
            lift = self.lifts.get(touch["index"], 0.)
            new = float(np.clip(lift+sunk-LYING[touch["kind"]], 0., .07))
            if abs(new-lift) > .001:
                self.lifts[touch["index"]] = new
                moved = max(moved, abs(new-lift))
        return moved

    def order(self):
        """Whoever needs nobody goes first."""
        needs = {name: {text.split(".")[0] for text, _ in cast._places(self.args, name, actor.asked) if "." in text} for name, actor in self.actors.items()}
        for row in self.touches:
            needs[row["who"].split(".")[0]].add(row["on"].split(".")[0] if row["kind"] != "take" else self.moved_by(row)[1])
        done, left = [], list(self.actors)
        while left:
            name = min(left, key=lambda name: (len(needs[name]-set(done)), left.index(name)))
            done.append(name)
            left.remove(name)
        return [self.actors[name] for name in done]

    def play(self):
        """The scene solved. Where the life or the style of somebody has no room, it holds back there and they are solved again."""
        for actor in self.actors.values():
            self.rough(actor)
        self.passes, begun = (1, len(keys.YIELDS)+1), None
        left = self.settle()
        for k, (share, room) in enumerate(keys.YIELDS, 2):
            self.progress(f"looking whether the life of everybody has room, after pass {k-1} of at most {len(keys.YIELDS)+1}")
            tight = [actor.name for actor in self.actors.values() if self.crowded(actor, share, room)]
            if not tight:
                break
            if k > 3 and begun is not None and abs(self.begun-begun) < .05*begun:
                # Holding back more moved nobody more than the time before. The next pass would only cost the same again.
                self.notes.append(f"The life of {' and '.join(tight)} has no room in some frames, and holding it back further did not change that. The warnings of these performers say where. "
                                  "Give them more room there, or write layers: {alive: 0} for them.")
                break
            begun, self.passes = self.begun, (k, len(keys.YIELDS)+1)
            left = self.settle()
        return left

    def crowded(self, actor, share, room):
        """Note where this performer has to keep stiller, and tell whether that is new."""
        if not self.edits[actor.name] or actor.base is not None or not motion_alive.wanted(actor.asked) or actor.solved == actor.roomy:
            return False
        touches = self.rows()[actor.name]
        asked = self.request(actor, touches, self.impulses()[actor.name], solved=True)
        stepped, _, sourced = self.walked(actor, asked)
        tracks = dict(actor.tracks, local_rot_mats=actor.r)
        short = {joint: row*actor.size for joint, row in solver.trace(stepped, None, self.n, sourced, tracks, actor.detours)["clamps"].items()}
        ask = lambda: keys.crowded(asked, actor.eased, tracks, short, actor.alone or {}, skeleton(77), self.n, share, room, stepped.get("gait", ()), actor.plain)  # noqa: E731
        eased = ask()
        if eased is not actor.eased and actor.plain is None:
            # Is it the life, or do the poses put it there? What they do by themselves is no reason to hold the life back.
            actor.plain, actor.alone = keys.plainly(stepped, self.n, sourced, skeleton(77))
            eased = ask()
        if eased is actor.eased:
            if not eased:
                actor.roomy = actor.solved              # All of the life fits. That stays so until this performer moves.
            return False
        actor.eased = eased
        return True

    def settle(self):
        """Everybody in turns until nobody moves any more. Returns the metres of the last move."""
        moved = math.inf
        for self.round in range(1, ROUNDS+1):
            moved = 0.
            for actor in self.order():
                if not self.edits[actor.name]:
                    continue
                self.now = self.tracks_of_things()
                before = actor.tracks["posed_joints"]
                self.solve(actor, self.rows()[actor.name], self.impulses()[actor.name])
                moved = max(moved, float(np.abs(actor.tracks["posed_joints"]-before).max())*actor.size)
            if 2 <= self.round <= ROUNDS-4 and moved < .01:
                moved = max(moved, self.flatten())
            self.rounds.append(round(moved, 6))
            if self.round == 1:
                self.begun = moved
            self.progress(f"solving everybody, pass {self.passes[0]} of at most {self.passes[1]}, round {self.round}, {moved*1000:.1f} mm")
            if moved < SETTLED:
                break
        self.now = self.tracks_of_things()
        return moved


def digest(value, into=None):
    """What a request says, as one short word: numbers, names and whole tracks."""
    work = into or hashlib.blake2b(digest_size=16)
    if isinstance(value, np.ndarray):
        work.update(str(value.shape).encode())
        work.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, (dict, list, tuple)):
        work.update(f"{type(value).__name__}{len(value)}".encode())
        for part in (value.items() if isinstance(value, dict) else value):
            digest(part, work)
    else:
        work.update(repr(value).encode()+b";")
    return None if into else work.hexdigest()


def spun_front(turned):
    """The heading of a pelvis alone, so that a body that bends still has a front."""
    ahead = turned[:, 2]*[1., 0., 1.]
    if np.linalg.norm(ahead) < .2:
        ahead = np.cross(turned[:, 0], UP)
    ahead = ahead/np.linalg.norm(ahead)
    return np.stack((np.cross(UP, ahead), UP, ahead), axis=-1)


def forearm(shoulder, palm, chest, side, size):
    """The way of a forearm whose elbow hangs down and a little out, as nobody has to think about it."""
    upper, lower = .288*size, .356*size
    way = palm-shoulder
    far = np.clip(np.linalg.norm(way), .2*size, .999*(upper+lower))
    line = way/max(np.linalg.norm(way), 1e-9)
    pole = chest @ np.array([.45*SIDES[side]["sign"], -1., -.25])
    pole = pole-line*(pole @ line)
    pole = pole/max(np.linalg.norm(pole), 1e-9)
    x = (upper**2-lower**2+far**2)/(2*far)
    elbow = shoulder+line*x+pole*math.sqrt(max(0., upper**2-x*x))
    return (palm-elbow)/max(np.linalg.norm(palm-elbow), 1e-9)


def hand_axes(side, fingers, faces):
    """Rotation of a hand whose fingers point one way and whose palm faces another, (n, 3) each. The palm counts exactly."""
    faces = faces/np.linalg.norm(faces, axis=1, keepdims=True)
    fingers = fingers-faces*np.sum(fingers*faces, axis=1, keepdims=True)
    fingers = fingers/np.maximum(np.linalg.norm(fingers, axis=1, keepdims=True), 1e-9)
    x = fingers*SIDES[side]["sign"]
    return np.stack((x, -faces, np.cross(x, -faces)), axis=-1)
