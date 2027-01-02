"""A thing in both hands that takes the short way while the body turns.

It goes along its own keys, and between two of them it goes straight. If the body turns meanwhile, the straight way leads through it. The clearance then says that
the torso is inside the box and to move the pelvis, which is no help. What is missing is a key of the thing in the middle of the turn (rules 64)."""
import json
import math

import numpy as np

import motion_rules

TURNS = 45.                                    # degrees that the body turns between two keys of the thing
NEARER = .75                                   # it comes so much nearer to the hips than at both keys
FARTHER = 1.25                                 # and with the keys that are added it is never so much farther away than at both keys: the arms would not reach it
ASIDE = math.radians(35.)                      # and never so much to the side of where the arms have it
INSIDE, THROUGH = .16, .10                     # metres from the middle of the hips: in the trunk, and right through its middle. The last fails a take also where the thing has no body to measure.
AWAY = .2                                      # nearer than that at a key it is no load in front of the body: a hoop around it, or something on the head
TRUNK = (-.15, .55)                            # metres over the hips
STEP = 90.                                     # a key for every so many degrees keeps it in front
MORE = 4                                       # keys that are added where those are not enough, as on a walk that ends in a turn
WORSE = .02                                    # metres that such a key may bring the thing nearer to the body before the turn or after it
CLOSE = 3                                      # frames between two keys
SWAY = 12.                                     # degrees that the hips turn to and fro in a walk
CARRY = .50                                    # metres ahead of the hips for a load carried between two reaches


def heading(turned):
    """Degrees of yaw of the hips over time, without jumps."""
    front = turned[:, 0, :, 2]
    return np.degrees(np.unwrap(np.arctan2(front[:, 0], front[:, 2])))


def carried(args, name, first, last):
    """Do both hands go with this thing from one frame to the other?"""
    for key in ("leftHand", "rightHand"):
        rows = [(pose["frame"], pose[key].get("space")) for pose in args["poses"] if key in pose]
        before = [space for frame, space in rows if frame <= first]
        after = [space for frame, space in rows if frame >= last]
        if not before or not after or before[-1] != name or after[0] != name or any(space != name for frame, space in rows if first < frame < last):
            return False
    return True


class Way:
    """Where a thing is as the body sees it: metres from the hips, and radians to the side of where they face."""

    def __init__(self, yaw, hips, at):
        self.yaw, self.hips, self.at = yaw, hips, at
        x, z = (at[:, [0, 2]]-hips).T
        turn = np.radians(yaw)
        self.away = np.hypot(x, z)
        self.side = np.arctan2(x*np.cos(turn)-z*np.sin(turn), z*np.cos(turn)+x*np.sin(turn))

    def behind(self, f, a, b):
        """The body turns one way and the thing goes around it the other way: it comes by on the side where it is at neither key."""
        return all(abs(math.remainder(self.side[f]-self.side[end], 2*math.pi)) > math.pi/2 for end in (a, b))

    def worst(self, a, b, held=None):
        """The frame between two keys in which it is most out of its place in front of the body, or None. held: the side on which the arms have it, per frame from a on.
        Then also where it goes ahead of the body or stays behind."""
        least, most = NEARER*min(self.away[a], self.away[b]), FARTHER*max(self.away[a], self.away[b])
        frames = np.arange(a+1, b)
        short = np.array([self.away[f]/least-(1. if self.behind(f, a, b) else 0.) for f in frames])
        if held is not None and len(frames):
            off = np.array([abs(math.remainder(self.side[f]-held[f-a], 2*math.pi)) for f in frames])
            short = np.minimum(short, np.minimum(most/np.maximum(self.away[frames], 1e-9), ASIDE/np.maximum(off, 1e-9)))
        return int(frames[short.argmin()]) if len(frames) and short.min() < 1. else None


def track(args, row, keys, count):
    """The places of this thing over time with these keys, by the very rule that moves it in the take."""
    import motion_keys_solve as solver
    return solver.tracks_of(dict(args, objects=[dict(row, keys=keys)]), count, None)[row["name"]][1]


def cuts(args, tracks, moving, clearance=()):
    """Where a thing in both hands goes through the body or right past the hips, with the keys that lead it around."""
    size, found = args.get("characterScale", 1.), []
    solids = {}
    for box in args.get("obstacles", ()):
        solids.setdefault(box.get("object"), set()).add(box.get("name"))
    yaw, count = None, len(tracks["root_positions"])
    for row in args.get("objects", ()):
        # Its place and its angle go each from key to key on their own.
        name, keys = row["name"], [key for key in row.get("keys", ()) if "position" in key]
        if row.get("held") or "track" in row or name not in moving or len(keys) < 2:
            continue
        for one, two in zip(keys, keys[1:]):
            a, b = one["frame"], min(two["frame"], count-1)
            if b-a < 4 or not carried(args, name, a, b):
                continue
            yaw = heading(tracks["global_rot_mats"]) if yaw is None else yaw
            if abs(yaw[b]-yaw[a]) < TURNS:
                continue
            hips = tracks["root_positions"]*size
            way = Way(yaw, hips[:, [0, 2]], moving[name][1])
            near, ends = a+int(way.away[a:b+1].argmin()), min(way.away[a], way.away[b])
            if way.away[near] > NEARER*ends:
                near = way.worst(a, b)            # Nearly a whole turn: the thing hardly moves, and the back of the body comes by.
            if near is None or ends < AWAY*size:
                continue
            least = way.away[near]
            # What is in the thing at a key already has another cause. So have hands and arms that are too close to it, unless it goes through the body as well.
            met = [r for r in clearance if r["obstacle"] in solids.get(name, ()) and a < r["startFrame"] and r["endFrame"] <= b and not r["part"].endswith("hand")]
            rows = [r for r in met if not r["part"].endswith("arm")]
            level = TRUNK[0]*size < way.at[near][1]-hips[near][1] < TRUNK[1]*size
            if not rows and not (level and (least < INSIDE*size or way.behind(near, a, b))):
                continue
            worst, rows = max(rows, key=lambda r: r["depthMetres"], default=None), met
            keys_to_add, last = around(args, row, one, two, a, b, way, count)
            found.append(dict(object=name, startFrame=a, endFrame=b, turnDegrees=float(yaw[b]-yaw[a]), frame=worst["peakFrame"] if worst else near, keys=keys_to_add, rows=rows,
                              fails=bool(worst) or bool(level and least < THROUGH*size), **({"last": last} if last else {}),
                              **({"part": worst["part"], "depthMetres": worst["depthMetres"]} if worst else {})))
    return found


def around(args, row, one, two, a, b, way, count):
    """Keys that keep the thing in front of the body: as far from the hips and on the same side of them as at the two ends. They are tried on the way of the thing."""
    size = args.get("characterScale", 1.)
    turn = way.yaw[b]-way.yaw[a]
    swing, parts = math.remainder(way.side[b]-way.side[a], 2*math.pi), max(1, math.ceil(abs(turn)/STEP-1e-6)-1)
    axis = np.array(row.get("axis", (0., 1., 0.)), float)
    axis /= np.linalg.norm(axis)
    spun = {key["frame"]: key for key in row["keys"] if "degrees" in key and "position" not in key and one["frame"] < key["frame"] < two["frame"]}
    upright, sign, last = "degrees" in one and "degrees" in two and not spun and abs(axis[1]) > .99, 1. if axis[1] > 0 else -1., None
    if upright:
        first, final = sign*float(one["degrees"]), sign*float(two["degrees"])
        # Degrees are followed as they are written. A last angle that means the same direction and is a full turn off would spin it back. A box that keeps its
        # angle while the body turns half around is not meant.
        off = turn-(final-first)
        if whole := math.copysign(math.floor(abs(off)/360.+.375), off):
            final += 360.*whole
            last = dict(frame=two["frame"], degrees=round(sign*final, 2)+0., instead=two["degrees"], later=sign*360*whole if any("degrees" in key and key["frame"] > two["frame"] for key in row["keys"]) else 0)

    walking = any(a <= p["frame"] < b and p.get("move") == "walk" for p in args["poses"])

    def key(f):
        # The hips of somebody who walks sway. What is carried straight on keeps its angle.
        faces = next((way.yaw[end] for end in (a, b) if abs(way.yaw[f]-way.yaw[end]) < SWAY), way.yaw[f])
        part = (faces-way.yaw[a])/turn
        reach, angle = way.away[a]+part*(way.away[b]-way.away[a]), way.side[a]+part*swing+math.radians(faces)
        if walking:
            # Both ends can be long reaches across tables. Bring the load
            # closer in transit so the arms have room for the weight shift.
            reach = min(reach, max(CARRY*size, NEARER*max(way.away[a], way.away[b])))
        spot = way.hips[f][0]+reach*math.sin(angle), way.at[f][1], way.hips[f][1]+reach*math.cos(angle)
        made = dict(frame=int(f), position=[round(float(v), 2)+0. for v in spot])
        if upright:
            made["degrees"] = round(sign*(first+(faces-way.yaw[a])+part*(final-first-turn)))+0
        return made
    def tried(frames):
        written = {k["frame"]: dict(k) for k in row["keys"]}
        for f in frames:
            written[f] = {**written.get(f, {}), **key(f)}
        return Way(way.yaw, way.hips, track(args, row, [written[f] for f in sorted(written)], count))
    frames = {a+1+int(np.abs(way.yaw[a+1:b]-(way.yaw[a]+k/(parts+1)*turn)).argmin()) for k in range(1, parts+1)}
    if motion_rules.rule() >= 64:
        # Where a walk sets out the body gathers speed. Between two keys a thing goes evenly, and would be ahead of it by more than an arm.
        for f in (pose["frame"] for pose in args["poses"] if pose.get("move") in ("walk", "run") and a < pose["frame"] < b):
            frames = {frame for frame in frames if abs(frame-f) >= CLOSE} | {f}
    now, outside = tried(frames), np.r_[0:a, b+1:count]
    held = way.side[a]+(way.yaw[a:b+1]-way.yaw[a])/turn*swing
    for _ in range(MORE):
        worst = now.worst(a, b, held)
        if worst is None or min(abs(worst-f) for f in (*frames, a, b)) < CLOSE:
            break
        # A key close before the last one lets the thing rest there. The body that walks on would then run into it.
        more = tried({*frames, worst})
        if len(outside) and (np.minimum(now.away, AWAY*2*size)-np.minimum(more.away, AWAY*2*size))[outside].max() > WORSE*size:
            break
        frames, now = {*frames, worst}, more
    # A key that says only how it is turned stays that and says where it is as well.
    return [{**spun.get(f, {}), **key(f)} for f in sorted(frames)], last


def said(rows, fails):
    """One sentence for each, in place of those about the parts that it went through."""
    texts = []
    for r in rows:
        where = f"{r['depthMetres']:.2f} m into the {r['part'].replace('-', ' ')} at frame {r['frame']}" if "part" in r else f"right past the hips at frame {r['frame']}"
        more, last = len(r["keys"]) > 1, r.get("last")
        text = (f"'{r['object']}' takes the short way from frame {r['startFrame']} to {r['endFrame']}: the body turns by {abs(r['turnDegrees']):.0f} degrees, and between two of its keys it goes straight, "
                f"{where}. It needs {'keys' if more else 'a key'} in between, in front of the body. Add {' and '.join(json.dumps(key) for key in r['keys'])} to its keys.")
        if last:
            text += (f" Write degrees {last['degrees']:g} instead of {last['instead']:g} at frame {last['frame']}"+(f", and {abs(last['later']):g} {'more' if last['later'] > 0 else 'less'} in every later key" if last["later"] else "")
                     +", or it spins back.")
        texts.append(text+(fails if r["fails"] else ""))
    return texts
