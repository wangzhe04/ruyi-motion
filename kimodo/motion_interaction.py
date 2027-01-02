"""Judge a take with things in it as an animator would: clipping, grips, doors that move by themselves, effort, support, joints, flow and eyes.

Every finding has numbers against the expected range, the frames, and one change to write in the request. Nothing here fails a take:
`passed` of a key-pose job stays a matter of geometry. The numbers come from the shipped examples and from generated and captured
clips, see test_motion_interaction.py.
"""
import hashlib
import json
import math
import re

import numpy as np
from scipy.spatial.transform import Rotation

from motion_around import FPS
import motion_hits
import motion_rules
from motion_rules import FINDINGS, JOINTS
from motion_solids import kind_of

SCHEMA = "ruyi.motion.interaction.v1"
CATEGORIES, WEIGHT = motion_rules.SCORE.categories, motion_rules.SCORE.lost
TOP, REST = 3, 6                               # findings told in full, and in one line
ORDER = dict(error=0, warning=1, note=2)
RAD = 180./math.pi


def grade(value, limits, mild="warning"):
    """error from the limit for it on, else the milder one."""
    return "error" if value > limits.error else mild


def find(kind, severity, frames, peak, text, fix, *, value=None, expected=None, unit=None, part=None, at=None, move=None, weight=1., wide=None, across=None, mask=None, edit=None):
    """One finding. Its category and, if they are not given, its unit and what is expected stand in motion_rules.json. weight orders findings of the same severity. For a picture: at is the place, move the way out, across the way to look along, wide the metres shown."""
    rule = FINDINGS["joint_*" if kind.startswith("joint_") else kind]
    if isinstance(fix, tuple):
        fix, edit = fix
    row = dict(kind=kind, category=rule.category, severity=severity, frames=[int(frames[0]), int(frames[1])], frame=int(peak), text=text, fix=fix)
    if value is not None:
        usual = rule.get("unit")
        row.update(value=round(float(value), 3), expected=rule.get("expected") if expected is None and unit in (None, usual) else expected, unit=unit or usual)
    if part:
        row["part"] = part
    row["_"] = dict(weight=float(weight), at=None if at is None else [float(v) for v in at], move=None if move is None else [float(v) for v in move], wide=wide,
                    across=None if across is None else [float(v) for v in across])
    if value is not None and motion_rules.rule() >= 6:
        row["_"]["measured"] = float(value)  # Rounding for display can hide a crossed limit.
    if mask is not None and not mask[slice(*frames)].all():
        row["_"]["mask"] = mask[slice(*frames)].tolist()
    if edit is not None:
        row["_"]["edit"] = edit
        if edit[2] == "frame":
            row["_"]["into"] = edit[1]  # Force and speed name the hand in part. Match the door as well.
    return row


def runs(mask, least=1, gap=0):
    """[first, end) of every stretch that is true, joined over gaps of up to `gap` frames."""
    mask = np.asarray(mask, bool).copy()
    if gap:
        on = np.flatnonzero(mask)
        for a, b in zip(on, on[1:]):
            if 1 < b-a <= gap+1:
                mask[a:b] = True
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return [(int(a), int(b)) for a, b in edges if b-a >= least]


def norm(v):
    return np.linalg.norm(v, axis=-1)


def between(a, b):
    """Degrees between directions."""
    return np.degrees(np.arccos(np.clip((a*b).sum(axis=-1)/np.maximum(norm(a)*norm(b), 1e-12), -1., 1.)))


def rate(track):
    """Metres per second at every frame, over the step before or after, whichever is there."""
    step = norm(np.diff(track, axis=0))*FPS
    return np.r_[step[:1], step] if len(step) else np.zeros(len(track))


def say(point):
    return "["+", ".join(f"{v:.2f}" for v in np.asarray(point, float)+0.)+"]"


def finger_curl(stage, side):
    """How far the last two joints of the fingers point back towards the wrist, per frame: 0 straight, about 200 in a fist."""
    cap = side.capitalize()
    way = stage.turn(cap+"Hand")[:, :, 0]*(1. if side == "left" else -1.)
    last = np.stack([stage.joint(f"{cap}Hand{finger}End")-stage.joint(f"{cap}Hand{finger}3") for finger in ("Index", "Middle", "Ring", "Pinky")], axis=1)
    bend = between(last, way[:, None])
    side_of = (last*stage.palms[side][1][:, None]).sum(axis=-1)
    return np.where((bend > 90) & (side_of < 0), 360.-bend, bend).mean(axis=1)


class Scene:
    """What the checks share: hands and feet, centre of mass, who touches what."""

    def __init__(self, stage):
        import motion_craft
        import motion_readback
        from motion_clearance import Limbs
        self.stage, self.n = stage, stage.n
        self.foot_supports = {}
        small = dict(stage.tracks, posed_joints=stage.xyz/stage.size, root_positions=stage.root/stage.size)
        self.craft = motion_craft.prepare(small, stage.sk, FPS, ground=stage.ground/stage.size) if stage.local is not None else None
        self.small = small
        self.com = self.craft.com*stage.size if self.craft else stage.root
        self.limbs = Limbs(stage.tracks, stage.sk, motion_readback._BODY, stage.size)
        self.hands = {side: self._hand(side) for side in ("left", "right")}
        self.declared = self._declared()
        self.touches = [touch for side in self.hands for touch in self._touches(side)]
        self.touches = sorted(self.touches+self._missed(), key=lambda row: row["start"])

    # ------------------------------------------------ hands

    def _hand(self, side):
        stage, cap, sign = self.stage, side.capitalize(), 1. if side == "left" else -1.
        turned = stage.turn(cap+"Hand")
        palm, normal = stage.palms[side]
        tips = np.stack([stage.joint(f"{cap}Hand{finger}End") for finger in ("Thumb", "Index", "Middle", "Ring", "Pinky")], axis=1)
        mids = np.stack([stage.joint(f"{cap}Hand{finger}{k}") for finger in ("Index", "Middle", "Ring", "Pinky") for k in (3, 4, "End")], axis=1)
        knuckles = np.stack([stage.joint(f"{cap}Hand{finger}2") for finger in ("Index", "Middle", "Ring", "Pinky")], axis=1)
        way = turned[:, :, 0]*sign
        return dict(palm=palm, normal=normal, way=way, thumb=turned[:, :, 2], tips=tips, mids=mids, knuckles=knuckles, curl=finger_curl(stage, side), wrist=stage.joint(cap+"Hand"))

    def local(self, solid, points):
        """Points (frames, 3) or (frames, m, 3) as the solid sees them."""
        points = np.asarray(points, float)
        return self.stage.placed.local(solid, points[:, None])[:, 0] if points.ndim == 2 else self.stage.placed.local(solid, points)

    def _touches(self, side):
        """Stretches in which this hand is on something and goes with it: the thing, the solid under the palm, first and end."""
        hand, rows = self.hands[side], []
        points = np.concatenate((hand["palm"][:, None], hand["knuckles"], hand["tips"]), axis=1)
        things = {}
        for solid in self.stage.placed.solids:
            things.setdefault((solid.carrier or solid.name, solid.carrier is not None), []).append(solid)
        held = {(joint, name): (a, b) for name, joint, a, b, _ in self.stage.holds()}
        for (name, carried), solids in things.items():
            if (side+"-hand", name) in held:
                continue
            solids = [solid for solid in solids if solid_to_hand(solid)]
            if not solids:
                continue
            gaps = np.stack([solid.distance(self.local(solid, points)) for solid in solids])         # solids, frames, points
            palm, near = gaps[:, :, 0], (gaps < .03).sum(axis=2)
            on = (palm < .055) & (near >= 2) | (near >= 4)
            slow = np.stack([rate(self.local(solid, hand["palm"])) < .15 for solid in solids])
            for a, b in runs((on & slow).any(axis=0), 4, 2):
                # A small thing under the hand is what it holds, the large one behind it only is near.
                best = min(range(len(solids)), key=lambda k: (  # noqa: B023
                    kind_of(solids[k]) not in ("handle", "wheel") or np.median(palm[k, a:b]) > .07, not on[k, a:b].mean() > .5, _bulk(solids[k]), palm[k, a:b].mean()))  # noqa: B023
                other = self._meant(side, name, carried, solids, best, a, b)
                best = best if other is None else other
                rows.append(dict(side=side, thing=name, solid=solids[best], carried=carried, start=a, end=b, gap=palm[best], **({"flat": True} if other is not None else {})))
        return sorted(rows, key=lambda row: row["start"])

    def _meant(self, side, thing, carried, solids, best, a, b):
        """A palm that the poses put on the panel beside a handle is on that panel: the solid at the asked place, if the handle is not there. None else."""
        if kind_of(solids[best]) not in ("handle", "wheel") or np.median(self.hands[side]["curl"][a:b]) > OPEN:
            return None                            # A fist is there for the handle, wherever it was put.
        spots = [(row["frame"], spec["position"]) for row in self.stage.poses for spec in [row.get(side+"Hand") or {}]
                 if row["frame"] < b+3 and "position" in spec and spec.get("space", "world") == (thing if carried else "world")]
        # What is asked for in these frames, or what the last pose before them asked for.
        spots = [spot for frame, spot in spots if frame >= a-3] or [spot for _, spot in spots[-1:]]
        if not spots:
            return None
        spots = np.array(spots, float)+(np.asarray(self.stage.homes.get(thing, (0., 0., 0.)), float) if carried else 0.)
        gaps = np.array([solid.distance(spots) for solid in solids])
        if gaps[[kind_of(solid) in ("handle", "wheel") for solid in solids]].min() < BESIDE:
            return None
        # One of the poses may stop short of it, on the way there or back.
        k = int(gaps.min(axis=1).argmin())
        return k if gaps[k].min() < BESIDE else None

    def _missed(self):
        """Holds that the request names and that no hand is near enough to: the grip is beside the thing, or the thing has left."""
        rows = []
        for side, thing, a, b in self.declared:
            solids = [s for s in self.stage.placed.solids if s.carrier == thing and thing is not None and solid_to_hand(s)]
            open_ = np.ones(max(0, b-a), bool)
            for t in self.touches:
                if t["side"] == side and t["thing"] == thing and t["start"] < b and a < t["end"]:
                    open_[max(0, t["start"]-a-2):t["end"]-a+2] = False
            spans = sorted(runs(open_, 3), key=lambda span: span[0]-span[1])
            if not solids or not spans or spans[0][1]-spans[0][0] < .35*(b-a):
                continue
            a, b = a+spans[0][0], a+spans[0][1]
            palm = self.hands[side]["palm"]
            gaps = [solid.distance(self.local(solid, palm)) for solid in solids]
            best = min(range(len(solids)), key=lambda k: (kind_of(solids[k]) != "handle", np.median(gaps[k][a:b])))
            if kind_of(solids[best]) == "handle" and np.median(gaps[best][a:b]) < .35:
                other = self._meant(side, thing, True, solids, best, a, b)
                best = best if other is None else other
                rows.append(dict(side=side, thing=thing, solid=solids[best], carried=True, start=a, end=b, gap=gaps[best], **({"flat": True} if other is not None else {})))
        return rows

    def _declared(self):
        """(side, thing, first, end) that contacts and key poses say about the hands."""
        rows = [(c["joint"][:-5], c.get("object"), c["startFrame"], min(c["endFrame"], self.n)) for c in self.stage.contacts if c["joint"].endswith("hand")]
        names = {row["name"] for row in self.stage.objects}
        for side in ("left", "right"):
            last = None
            for row in self.stage.poses:
                spec = row.get(side+"Hand", {})
                space = spec.get("space") if spec.get("space") in names else None
                here = spec.get("position")
                if last and space == last[1] and math.dist(here, last[4]) < .02:
                    last[3] = row["frame"]+1
                elif space:
                    # On the same thing at another place: the hand goes over, and holds nothing on the way.
                    last = [side, space, row["frame"], row["frame"]+1, here]
                    rows.append(last)
                elif spec:
                    last = None
        return [tuple(row[:4]) for row in rows]

    def feet(self):
        """For each foot: is it planted, and where its heel and ball are. On the floor or on any solid."""
        if not hasattr(self, "_feet"):
            from motion_keys_solve import SOLE, TOE
            stage, rows = self.stage, {}
            for side in ("left", "right"):
                cap = side.capitalize()
                ankle, turned = stage.joint(cap+"Foot"), stage.turn(cap+"Foot")
                toe, bent = stage.joint(cap+"ToeBase"), stage.turn(cap+"ToeBase")
                points = np.stack([ankle+turned @ SOLE[0]*stage.size, ankle+turned @ SOLE[1]*stage.size, toe+bent @ TOE*stage.size], axis=1)
                gap = points[:, :, 1]-stage.ground
                for solid in stage.placed.solids:
                    if not solid.ghost:
                        gap = np.minimum(gap, solid.distance(self.local(solid, points)))
                slow = np.stack([rate(points[:, k]) for k in range(3)], axis=1) < .3
                rows[side] = dict(points=points, gap=gap, on=(gap < .035*stage.size) & slow)
            self._feet = rows
        return self._feet

    def carried(self):
        """Per frame the spots that can carry weight, (x, z): feet, seat, back, hands, a body on the floor."""
        if not hasattr(self, "_carried"):
            stage, spots = self.stage, [[] for _ in range(self.n)]
            seat = np.zeros(self.n, bool)
            for row in self.feet().values():
                for f, k in zip(*np.nonzero(row["on"])):
                    spots[f].append(row["points"][f, k, [0, 2]])
            limbs = self.limbs
            trunk = np.array(limbs.parts["torso"]+limbs.parts["left-leg"]+limbs.parts["right-leg"]+limbs.parts["head"]+limbs.parts["left-arm"]+limbs.parts["right-arm"])
            points, radii = limbs.points[:, trunk], limbs.radii[trunk]
            under = points[:, :, 1]-radii-stage.ground < .05
            low = np.zeros(under.shape, bool)
            for solid in stage.placed.solids:
                if solid.ghost:
                    continue
                gap = solid.distance(self.local(solid, points))-radii
                low |= gap < .03
            hips = stage.joint("Hips")
            for f, k in zip(*np.nonzero(under | low)):
                spots[f].append(points[f, k, [0, 2]])
            torso = len(limbs.parts["torso"])
            legs = slice(torso, torso+len(limbs.parts["left-leg"])+len(limbs.parts["right-leg"]))
            thighs = points[:, legs, 1] > hips[:, None, 1]-.35*stage.size
            seat = (low[:, :5]).any(axis=1) | (low[:, legs] & thighs).any(axis=1)
            self.seat_support = None
            if motion_rules.rule() >= 17:
                import motion_seat_support
                self.seat_support = motion_seat_support.measure(stage)
            if self.seat_support is not None:
                seat = self.seat_support.seated
            else:
                for row in stage.poses and _between(stage.poses, self.n):
                    if any(text.startswith("pelvis") for text in row[2]):
                        seat[row[0]:row[1]] = True
            for touch in self.touches:
                for f in range(touch["start"], touch["end"]):
                    spots[f].append(self.hands[touch["side"]]["palm"][f, [0, 2]])
            self._carried = spots, seat
        return self._carried


def solid_to_hand(solid):
    """Is it there for a hand? What is only drawn is not, unless it is a handle: a hand closes around that, so its request may leave it out of the clipping."""
    return not solid.ghost or solid.kind in ("handle", "wheel")


def _between(poses, n):
    """(first, end, supports) that two neighbouring poses share, or one alone at its frame."""
    rows = []
    for a, b in zip(poses, [*poses[1:], None]):
        mine = {text for text in a.get("support", ())}
        rows.append((a["frame"], a["frame"]+1, mine))
        if b is not None:
            rows.append((a["frame"], b["frame"]+1, mine & set(b.get("support", ()))))
        else:
            rows.append((a["frame"], n, mine))
    return rows


def _bulk(solid):
    """How thick a thing is across its second longest side: a handle is small, a door leaf large."""
    low, high = solid.bounds
    return round(float(np.sort(high-low)[1]), 2) if solid.shape != "ring" else 2*solid.rim


def bar_of(solid):
    """The middle line of what a fist closes around: a function from points to the nearest place on it and the way it runs there, and its half
    thickness. None for a plate or a big thing."""
    if solid.shape == "ring":
        def ring(points):
            along = (points-solid.middle) @ solid.axis
            side = points-solid.middle-along[..., None]*solid.axis
            out = side/np.maximum(norm(side), 1e-9)[..., None]
            return solid.middle+out*solid.radius, np.cross(solid.axis, out)
        return (ring, solid.rim) if solid.rim <= .03 else None
    if solid.shape == "box":
        order = np.argsort(solid.half)
        if solid.half[order[1]] > .035 or solid.half[order[2]] < 1.5*solid.half[order[1]]:
            return None
        axis, long, thick = solid.turned[:, order[2]], solid.half[order[2]], float(solid.half[order[:2]].mean())
    elif solid.shape in ("capsule", "cylinder"):
        way = solid.b-solid.a
        long = float(np.linalg.norm(way))/2
        if solid.radius > .035 or long < 1e-6:
            return None
        axis, thick = way/(2*long), solid.radius
    else:
        size = np.sort(np.ptp(solid.points, axis=0))
        if size[1] > .07:
            return None
        k = int(np.ptp(solid.points, axis=0).argmax())
        axis, long, thick = np.eye(3)[k], size[2]/2, size[:2].mean()/2

    def line(points):
        t = np.clip((points-solid.middle) @ axis, -long, long)
        return solid.middle+t[..., None]*axis, np.broadcast_to(axis, points.shape)
    return line, thick


# ---------------------------------------------------------------- the key poses, for advice

class Request:
    """The authored poses, so that advice can name the pose and the field to change."""

    def __init__(self, stage):
        self.poses, self.frames = stage.poses, [row["frame"] for row in stage.poses]
        self.known = bool(stage.args and stage.args.get("poses"))

    def pose(self, frame, field=None, before=False):
        """The nearest pose, or the nearest that has this field."""
        rows = [row for row in self.poses if field is None or field in row]
        rows = [row for row in rows if row["frame"] <= frame] or rows if before else rows
        return min(rows, key=lambda row: abs(row["frame"]-frame)) if rows else None

    def where(self, frame, field=None):
        """`in the pose at frame 52`, or to add one when none is near."""
        row = self.pose(frame, field) if self.known else None
        if row is None:
            return f"at frame {frame}"
        if abs(row["frame"]-frame) > 6:
            return f"in a new pose at frame {frame}"
        return f"in the pose at frame {row['frame']}"

    def place(self, frame, limb, move, stage, suffix="."):
        """The new position for a limb of the pose near this frame, moved by `move` in the scene. None if the pose does not place it."""
        row = self.pose(frame, limb) if self.known else None
        spec = (row or {}).get(limb, {})
        if row is None or abs(row["frame"]-frame) > 6 or "position" not in spec:
            return None
        space, f = spec.get("space", "world"), row["frame"]
        if space == "world":
            turned = np.eye(3)
        elif space in stage.moving:
            turned = stage.moving[space][0][f]
        elif space in ("pelvis", "chest"):
            turned = stage.turn("Hips" if space == "pelvis" else "Chest")[f]
        else:
            return None
        there = np.array(spec["position"], float)+turned.T @ np.asarray(move, float)
        words = f"Write {limb}.position {say(there)} instead of {say(spec['position'])}"+("" if space == "world" else f" in space {space}")+f" in the pose at frame {f}"
        return words+suffix, (f, limb, "position", there)


def step_in_words(move):
    """A move in scene axes: 0.06 m up, 0.04 towards +X."""
    names = (("-X", "+X"), ("down", "up"), ("-Z", "+Z"))
    rows = [(abs(v), k, v) for k, v in enumerate(move) if abs(v) >= .005]
    return ", ".join(f"{size:.2f} m {'towards ' if k != 1 else ''}{names[k][int(v > 0)]}" for size, k, v in sorted(rows, reverse=True)[:2]) or "a little"


# ---------------------------------------------------------------- 2 and 7: clipping

def clearance(scene, request, rows):
    """Overlaps with things, each with a change that takes the part out."""
    stage, found, limits = scene.stage, [], FINDINGS["clipping"]
    for row in rows:
        deep, f, part = row["depthMetres"], row["peakFrame"], row["part"]
        long = row.get("_duration", row["endFrame"]-row["startFrame"])
        severity = "error" if deep >= limits.error or long >= limits.lasting["frames"] and deep >= limits.lasting["error"] or row.get("through") else "warning"
        move = np.array(row["moveMetres"], float)
        text = f"The {row['where']} {'are' if row['where'].endswith(('fingers', 'toes')) else 'is'} {deep*100:.0f} cm inside {row['obstacle']} at frame {f}"+(
            f" (between two frames, gone by {f+1})" if long < 2 and "betweenFrames" in row else f" (frames {row['startFrame']} to {row['endFrame']-1})")+"."
        if row.get("through"):
            text = f"The {row['where']} {'go' if row['where'].endswith('fingers') else 'goes'} right through {row['obstacle']} at frame {f} (frames {row['startFrame']} to {row['endFrame']-1}), {deep*100:.0f} cm past the side where {'they' if row['where'].endswith('fingers') else 'it'} went in."
            if scene.touches or scene.declared:
                found.append(find("hand_through", "warning", (row["startFrame"], row["endFrame"]), f, text, "Put the palm on the side of the thing that the hand comes from.", value=deep,
                                  part=part, at=row["at"], move=move, weight=.1, wide=.7))
        found.append(find("clipping", severity, (row["startFrame"], row["endFrame"]), f, text, _way_clear(stage, request, row, move), value=deep,
                          part=part, at=row["at"], move=move, weight=1+10*deep+.02*min(30, long), wide=.7 if "hand" in part else 1.1))
        found[-1]["_"]["into"] = row["obstacle"]
    return found


def _way_clear(stage, request, row, move):
    f, part, size = row["peakFrame"], row["part"], float(np.linalg.norm(move))
    words = step_in_words(move*(1+.01/max(size, 1e-6)))
    side, _, limb = part.partition("-")
    where = request.where(f)
    if row.get("seat"):
        return f"If the body sits on {row['obstacle']}, write \"support\": [\"pelvis@{row['obstacle']}\"] in those poses. Else raise the pelvis {words} {where}."
    if part == "torso":
        advice = f"Move the pelvis {words} {where}, or lean the spine away."
        place = request.place(f, "pelvis", move*(1+.01/max(size, 1e-6)), stage)
        return (advice, place[1]) if place else advice
    if part == "head":
        if move[1] < -.5*size:
            words = f"The head has to be {size:.2f} m lower {where}: lower the pelvis by that, or bend more with spine.leanDegrees +{min(25, 60*size/.6):.0f} or sideDegrees before the head gets there."
            place = request.place(f, "pelvis", [0., -size, 0.], stage)
            return (words, place[1]) if place else words
        return f"Bring the head {words} {where} with spine.leanDegrees, sideDegrees or a pelvis farther away."
    key = side+limb.replace("arm", "hand").replace("leg", "foot").capitalize()
    if limb in ("hand", "foot"):
        there = request.place(f, key, move*(1+.01/max(size, 1e-6)), stage)
        return there or f"Move the {side} {limb} {words} {where}: {key}.position with that offset."
    # A knee or an elbow swings about the line between its ends. That is the change that moves nothing else.
    names = dict(leg=("Leg", "Shin", "Foot"), arm=("Arm", "ForeArm", "Hand"))[limb]
    top, middle, end = (stage.joint(side.capitalize()+name)[f] for name in names)
    axis = (end-top)/max(np.linalg.norm(end-top), 1e-9)
    spot = np.array(row["at"], float)
    # The part goes along with the knee in proportion to how near to it the spot is.
    out = middle-top-((middle-top) @ axis)*axis
    reach = np.linalg.norm(out)
    share = max(.25, 1.-min(np.linalg.norm(spot-middle)/max(np.linalg.norm(middle-top), 1e-6), .75))
    tangent = np.cross(axis, out/max(reach, 1e-9))
    along = float(tangent @ move)/max(size, 1e-9)
    if reach > .06 and abs(along) > .45:
        degrees = np.degrees(np.arctan2(size/abs(along)/share, reach))
        if degrees <= 40:
            # Outwards is + for both sides.
            left = stage.turn("Hips")[f][:, 0]*(1. if side == "left" else -1.)
            sign = 1 if np.sign(along)*(tangent @ left) > 0 else -1
            old = (request.pose(f, key) or {}).get(key, {}).get("swivelDegrees", 0) if request.known else 0
            target = round(old+sign*max(5, round(degrees)))
            return (f"Turn the {'knee' if limb == 'leg' else 'elbow'} {'outwards' if sign > 0 else 'inwards'}: {key}.swivelDegrees {target} "
                    f"instead of {old:.0f} {request.where(f, key)}.", (f, key, "swivelDegrees", target))
    if limb == "leg" and np.linalg.norm(spot-top) < .55*np.linalg.norm(middle-top):
        return f"The place is close to the hip, so move the pelvis {words} {where}, or step to a place beside {row['obstacle']} before that."
    if limb == "leg" and move[1] < -.5*size:
        return f"The foot stands on the ground, so bend the knees less or raise the pelvis {where}, or set the {side} foot beside {row['obstacle']}."
    suffix = f", or lead it around {row['obstacle']} with one more pose before."
    return request.place(f, key, move/share, stage, suffix) or f"Move the {side} {'foot' if limb == 'leg' else 'hand'} {step_in_words(move/share)} {where}"+suffix


def self_clipping(scene, request, before=None, window=None):
    """The skin of one part in another: legs, arms and hands in the trunk, hands in the thighs, also between two frames."""
    import motion_selfclip
    stage, found = scene.stage, []
    for row in motion_selfclip.measure(stage.turned, stage.xyz, stage.size, before=before, window=window):
        f, a, b = row["peakFrame"], row["part"], row["other"]
        limits = FINDINGS["self_clipping"]["legs" if a.endswith(("leg", "foot")) and b.endswith(("leg", "foot")) else "hand" if a.endswith("hand") else "trunk"]
        if row["depthMetres"] < limits.warning*stage.size:
            continue
        severity = "error" if row["depthMetres"] >= limits.error*stage.size else "warning"
        text = f"The {row['where']} {'are' if row['where'].endswith(('fingers', 'toes')) else 'is'} {row['depthMetres']*100:.0f} cm inside the {row['in']} at frame {f} (frames {row['startFrame']} to {row['endFrame']-1})."
        side, _, limb = a.partition("-")
        move = np.array(row["moveMetres"], float)
        if a.endswith(("leg", "foot")) and b.endswith(("leg", "foot")):
            fix = (f"Lead the moving foot around the other leg with one more pose near frame {f}, set the feet {row['depthMetres']+.03:.2f} m farther apart, or turn a knee "
                   f"out: {side}Foot.swivelDegrees +15.")
            if motion_rules.rule() >= 63:
                import motion_readback
                if exchanged := motion_readback.feet_exchanged(stage.xyz, stage.names, row["startFrame"], row["endFrame"], f):
                    fix = f"{exchanged} If they are meant to cross, turn a knee out: {side}Foot.swivelDegrees +15."
        elif limb == "hand":
            there = request.place(f, side+"Hand", move*1.2, stage)
            fix = there or f"Move the {side} hand {step_in_words(move*1.2)} {request.where(f)}. A place in pelvis or chest space keeps it on the skin."
        elif limb == "arm":
            fix = f"Turn the elbow out: {side}Hand.swivelDegrees +{min(40, 10+400*row['depthMetres']):.0f} {request.where(f, side+'Hand')}, or move the hand {step_in_words(move*1.3)}."
        else:
            fix = f"Move the {row['where']} {step_in_words(move)} {request.where(f)}, or lean the trunk less there."
        found.append(find("self_clipping", severity, (row["startFrame"], row["endFrame"]), f, text, fix, value=row["depthMetres"], expected=[0, limits.warning],
                          part=a, at=row["at"], move=move, weight=1+10*row["depthMetres"], wide=.8))
        found[-1]["_"]["into"] = b
        if limb in ("arm", "leg", "foot"):
            key = side+("Hand" if limb == "arm" else "Foot")
            old = (request.pose(f, key) or {}).get(key, {}).get("swivelDegrees", 0)
            found[-1]["_"]["edit"] = (f, key, "swivelDegrees", old+(round(min(40, 10+400*row["depthMetres"])) if limb == "arm" else 15))
    return found+_estimated(stage, found, before)


_LIMB = re.compile(r"The (left|right) (\S+(?: arm)?) is ([\d.]+) m inside the (.+?) at frame")
_OF = dict(thigh="leg", shin="leg", foot="leg", hand="hand")


def _estimated(stage, found, before):
    """What the warnings say about limbs in the body, from round limbs, and the skin has not told. No category is at 100 beside such a sentence."""
    import motion_readback
    if stage.local is None:
        return []
    small, rows = dict(stage.tracks, posed_joints=stage.xyz/stage.size), []
    for text, f in zip(*motion_readback.tangled(small, stage.sk, scale=stage.size, before=None if before is None else before[1], limit=12)):
        side, limb, deep, other = _LIMB.match(text).groups()
        part = f"{side}-{_OF.get(limb, 'arm')}"
        if part.endswith("leg") and other.split()[-1] in ("thigh", "shin", "foot") or any(
                row["part"] in (part, f"{side}-foot" if part.endswith("leg") else part) and row["frames"][0]-4 <= f < row["frames"][1]+4 for row in found):
            continue                                   # Legs in a walk have a check of their own.
        rows.append(find("self_clipping", "warning", (max(0, f-1), min(stage.n, f+2)), f, text.split(". ")[0]+".",
                         "Move one of them, turn its elbow or knee with swivelDegrees, or add a pose that goes around.", value=float(deep),
                         part=part, at=stage.joint(side.capitalize()+dict(hand="Hand", leg="Shin").get(part.split("-")[1], "ForeArm"))[f], weight=1+10*float(deep), wide=.8))
        rows[-1]["_"]["into"] = other
    return rows


def margins(scene, window=None):
    """The least air between the head, the trunk, the legs and everything that they are not meant to touch: metres, thing and frame."""
    from motion_clearance import thickness
    stage, limbs, rows = scene.stage, scene.limbs, {}
    if not stage.obstacles or limbs.skin is None:
        return rows
    rests = {place for row in stage.poses for text in row.get("support", ()) for _, _, place in [text.partition("@")]}
    for name, members in dict(head=("head",), legs=("left-leg", "right-leg", "left-foot", "right-foot"), trunk=("torso",)).items():
        best = None
        for solid in stage.placed.solids:
            if solid.ghost or solid.name in rests or solid.soft or kind_of(solid) in ("seat", "back", "floor", "glass") or thickness(solid) < .004:
                continue
            for part in members:
                ids = np.array(limbs.parts[part])
                if name == "legs" and part.endswith("foot") and solid.bounds[1][1] < stage.ground+.02:
                    continue                           # The ground that somebody wrote down as a thing.
                gap = (solid.distance(scene.local(solid, limbs.points[:, ids]))-limbs.radii[ids]).min(axis=1)
                f = int(gap.argmin()) if window is None else window[0]+int(gap[slice(*window)].argmin())
                if best is not None and gap[f]-.05 > best[0]:
                    continue
                skin = _gap_there(scene, solid, part, f)
                if best is None or skin < best[0]:
                    best = skin, solid.name, f, part
        if best:
            rows[name] = dict(metres=round(max(0., best[0]), 3), to=best[1], frame=best[2], part=best[3])
    return rows


def _gap_there(scene, solid, part, f):
    """Least distance of the skin of a part from a solid in one frame."""
    way, points = scene.stage.placed.way(solid, scene.n), scene.limbs.spots(part, [f])[0]
    return float(solid.distance(points if way is None else (points-way[1][f]) @ way[0][f]).min())


def shaves(scene, request, air):
    """A head that passes an edge with a finger's breadth of air. People keep 14 cm, give or take 4, below a car's roof edge."""
    row, limits = air.get("head"), FINDINGS["close_shave"]
    if row is None or not 0 < row["metres"] < limits.note:
        return []
    f, (least, most) = row["frame"], limits.expected
    return [find("close_shave", "warning" if row["metres"] < limits.warning else "note", (f, f+1), f,
                 f"The head passes {row['to']} with {row['metres']*100:.0f} cm of air at frame {f}. People keep {100*least:.0f} to {100*most:.0f} cm.",
                 f"Bend {(least-row['metres'])*100:.0f} cm lower {request.where(f)}: neck first (head.pitchDegrees +10), then spine.leanDegrees +8.", value=row["metres"],
                 part="head", at=scene.stage.joint("HeadEnd")[f], weight=.9, wide=1.2)]


# ---------------------------------------------------------------- 1: grips

FIST, OPEN, TIGHT = motion_rules.at("grip.curl").values()                   # degrees of curl
BESIDE = motion_rules.at("grip.beside")


def grips(scene, request):
    """Palm, direction and fingers on what the hand holds, how it gets there and how it leaves."""
    stage, found = scene.stage, []
    for touch in scene.touches:
        side, solid, a, b = touch["side"], touch["solid"], touch["start"], touch["end"]
        hand, bar = scene.hands[side], bar_of(solid)
        name, key = touch["solid"].name, side+"Hand"
        moves = touch["carried"] and rate(_track(stage, solid, solid.middle))[a:b].max() > .15
        if touch.get("flat") or bar is None or not (moves or kind_of(solid) in ("handle", "wheel") or _said(scene, touch)):
            if moves or touch.get("flat"):
                found += _press(scene, request, touch) or _laid(scene, request, touch)
            continue
        line, thick = bar
        palm = scene.local(solid, hand["palm"])
        turn = _turn(stage, solid)
        spot, axis = line(palm[a:b])
        way = spot-palm[a:b]
        off = np.maximum(norm(way)-thick, 0.)
        mid = a+int(np.argsort(off)[len(off)//2])
        normal, fingers, thumb = (np.einsum("nji,nj->ni", turn[a:b], hand[k][a:b]) for k in ("normal", "way", "thumb"))
        size = stage.size
        at = hand["palm"][mid]
        # Fingers around it: their last joint or their tip is near the line. The first ones are there in an open hand too.
        joints = scene.local(solid, hand["mids"])[a:b].reshape(b-a, 4, 3, 3)[:, :, 1:]
        near = norm(joints-line(joints)[0]) < thick+.035*size
        around = near.any(axis=2).sum(axis=1)
        middle = float(np.median(off))
        # The palm may be a finger's length off when the fingers hook around it.
        hooks = np.median(around) >= 3 and np.median(hand["curl"][a:b]) > OPEN
        limits = FINDINGS["grip_beside"]
        if middle > (limits.hooked if hooks else limits.warning)*size:
            goal = _home(stage, solid, touch, line(palm[mid][None])[0][0])
            found.append(find("grip_beside", grade(middle/size, limits), (a, b), mid,
                              f"The {side} palm is {middle*100:.0f} cm beside {name} while the hand is on it (frames {a} to {b-1}).",
                              f"Put the palm on it: {key}.position {say(goal[0])}{goal[1]}.", value=middle, part=side+"-hand", at=at, weight=1+8*middle, wide=.5,
                              edit=(mid, key, "position", goal[0]) if (request.pose(mid, key) or {}).get(key, {}).get("space", "world") == (solid.carrier or "world") else None))
            if motion_rules.rule() >= 33:
                # Both the bar and the displaced palm are in the coordinate frame
                # of the edit. Try radial offsets here, not along a fixed world axis.
                radial = np.cross(way[mid-a], axis[mid-a])
                if np.linalg.norm(radial) > 1.e-8:
                    radial = radial/np.linalg.norm(radial)
                    if radial @ normal[mid-a] > 0:
                        radial = -radial
                    found[-1]["_"]["gripOffsets"] = [
                        (radial*sign*(thick+margin*size)).tolist() for margin in (.026, .018) for sign in (1., -1.)]
        facing = float(np.median(between(way, normal))) if np.median(norm(way)) > .015*size else 0.
        lies = float(np.median(np.minimum(between(axis, fingers), 180-between(axis, fingers))))
        direction = np.median(np.einsum("nij,nj->ni", turn[a:b], axis), axis=0)
        aim = direction*(1. if direction @ np.median(hand["thumb"][a:b], axis=0) >= 0 else -1.)
        limits = FINDINGS["grip_faces_away"]
        if facing > limits.warning and middle > limits.off*size:
            found.append(find("grip_faces_away", grade(facing, limits), (a, b), mid,
                              f"{name} is {'behind' if facing > limits.error else 'beside'} the {side} hand: the palm faces {facing:.0f} degrees away from it.",
                              f"Write {key}.thumb {say(aim)} (along {name}) instead of palm, and the engine finds the palm.", value=facing,
                              part=side+"-hand", at=at, weight=1+facing/90, wide=.5, edit=(mid, key, "thumb", aim)))
        elif lies < FINDINGS["grip_along"].warning:
            found.append(find("grip_along", "warning", (a, b), mid,
                              f"{name} runs along the fingers of the {side} hand ({lies:.0f} degrees between them), so they cannot close around it. In a grip it lies across them.",
                              f"Write {key}.thumb {say(aim)}: the thumb side of a fist points along the handle.", value=lies, part=side+"-hand",
                              at=at, weight=1.2, wide=.5, edit=(mid, key, "thumb", aim)))
        curl = float(np.median(hand["curl"][a:b]))
        if curl < OPEN and np.median(around) < 3 and b-a >= FINDINGS["grip_open"].frames and (moves or solid.kind in ("handle", "wheel")):
            found.append(find("grip_open", "warning" if moves else "note", (a, b), mid,
                              f"The fingers of the {side} hand stay open on {name} (bent {curl:.0f} degrees in all, a grip has {FIST:.0f} to {TIGHT:.0f}).",
                              f"Write {key}.fingers \"grip\" in the poses from frame {a} to {b-1}, and \"open\" 5 frames before.", value=curl,
                              part=side+"-hand", at=at, weight=1.1 if moves else .8, wide=.5, edit=(mid, key, "fingers", "grip")))
        found += _arrival(scene, request, touch, line, thick)
        found += _slip(scene, request, touch, palm)
    return found


def _surface_gap(stage, thing, solids, frame, tolerance, ways=None):
    """Accept contact on any side. For an unsupported release, report the vertical gap below it."""
    if ways is None:
        ways = {s.carrier: stage.placed.way(s, frame+1) for s in stage.placed if not s.ghost}

    def world(solid, points):
        way = ways[solid.carrier]
        return points if way is None else points @ way[0][frame].T+way[1][frame]

    def local(solid, points):
        way = ways[solid.carrier]
        return points if way is None else (points-way[1][frame]) @ way[0][frame]

    name = thing["name"]
    spin, at = stage.moving[name]
    samples = []
    for solid in solids:
        vertices = world(solid, solid.mesh()[0])
        bottom = vertices[vertices[:, 1] <= vertices[:, 1].min()+1e-6]
        samples.extend((vertices, bottom.mean(axis=0, keepdims=True)))
    if "points" in thing:
        tip = at[frame]+spin[frame] @ thing["points"]
        samples.append(np.linspace(at[frame], tip, 1+int(np.ceil(norm(tip-at[frame])/tolerance))))
    elif not solids or next((h.get("hangs") for h in reversed(thing.get("held", ())) if h["endFrame"] <= frame), False):
        samples.append(at[frame:frame+1])  # A hook can carry a hanging bag by the handle alone.
    points = np.concatenate(samples)
    low, high = points.min(axis=0), points.max(axis=0)
    gap, surface = low[1]-stage.ground, "ground"
    for other in stage.placed:
        if other.ghost or other.carrier == name:
            continue
        # A small peg can meet the middle of a face. Include projections for crossing edges,
        # where neither solid has a vertex next to the other one.
        here = local(other, points)
        if other.distance(here).min() <= tolerance:
            return 0., other.name
        if solids:
            nearby = world(other, np.concatenate((other.mesh()[0], other.surface(here))))
            if any(s.distance(local(s, nearby)).min() <= tolerance for s in solids):
                return 0., other.name
        corners = world(other, other.corners)
        if np.any(corners.max(axis=0)[[0, 2]] < low[[0, 2]]) or np.any(corners.min(axis=0)[[0, 2]] > high[[0, 2]]):
            continue
        # Project onto each triangle in XZ. An edge of the stove beside the pot cannot support it.
        for a, b, c in world(other, np.asarray(other.triangles)):
            u, v = b-a, c-a
            area = u[2]*v[0]-u[0]*v[2]
            if area <= 1e-12:
                continue
            x, y, z = (points-a).T
            s, t = (z*v[0]-x*v[2])/area, (x*u[2]-z*u[0])/area
            distances = y-s*u[1]-t*v[1]
            inside = (s >= -1e-8) & (t >= -1e-8) & (s+t <= 1+1e-8) & (distances >= -tolerance)
            nearest = distances[inside].min(initial=np.inf)
            if nearest < gap:
                gap, surface = nearest, other.name
    return gap, surface


def _unsupported(stage, thing, solids, start, end, limit):
    """Check a stationary object again only when a possible support changes pose."""
    name = thing["name"]
    spin, at = stage.moving[name]
    still = norm(np.diff(at[start:end], axis=0)) <= 1e-6*stage.size
    still &= (np.abs(np.diff(spin[start:end], axis=0)) <= 1e-6).all(axis=(1, 2))
    # Two stationary steps cover three frames.
    spans = runs(still, least=2)
    if not spans:
        return
    changed = np.zeros(end-start, bool)
    ways = {}
    for solid in stage.placed:
        if solid.ghost or solid.carrier in ways:
            continue
        way = ways[solid.carrier] = stage.placed.way(solid, end)
        if way is not None and solid.carrier != name:
            for track in way:
                changed[1:] |= (track[start+1:end] != track[start:end-1]).reshape(end-start-1, -1).any(axis=1)
    for a, b in spans:
        gaps = np.empty(b+1-a)
        surfaces = {}
        changed[a] = True
        samples = np.flatnonzero(changed[a:b+1])
        for left, right in zip(samples, [*samples[1:], len(gaps)]):
            gaps[left:right], surfaces[left] = _surface_gap(stage, thing, solids, start+a+left, limit, ways)
        for left, right in runs(gaps > limit, least=3):
            peak = left+int(gaps[left:right].argmax())
            yield start+a+left, start+a+right, start+a+peak, gaps[peak], surfaces[peak]


def _hand_off(scene, thing, solids, joint, a, b, start, end):
    """The carrying hand is excluded from inferred touches. Check its whole declared interval directly."""
    stage, name, side = scene.stage, thing["name"], joint[:-5]
    palm = scene.hands[side]["palm"]
    spin, at = stage.moving[name]
    offset = np.einsum("nji,nj->ni", spin[a:b], palm[a:b]-at[a:b])
    # A hanging object's origin is the grip even if the strap has no collision geometry.
    gaps = [norm(offset)]
    if "points" in thing:
        line = np.asarray(thing["points"], float)
        along = np.clip(offset @ line/max(line @ line, 1e-12), 0., 1.)
        gaps.append(norm(offset-along[:, None]*line))
    if solids:
        local = offset+stage.homes.get(name, at[0])
        gaps.extend(s.distance(local) for s in solids)
    gap = np.minimum.reduce(gaps)
    limit = FINDINGS["held_hand_off"].warning*stage.size
    away = gap > limit
    for p in stage.poses:
        if a <= p["frame"] < b and p.get(side+"Hand", {}).get("relax"):
            away[p["frame"]-a] = True
    found = []
    for left, right in runs(away[start-a:end-a]):
        first, last = start+left, start+right
        f = first+int(gap[first-a:last-a].argmax())
        distance = gap[f-a]
        text = (f"The {side} palm is {distance*100:.1f} cm from {name} at frame {f} during its hold." if distance > limit else
                f"The {side} hand is told to relax at frame {f} but still carries {name} through frame {b-1}.")
        fix = (f"Keep {side}Hand on {name} through frame {b-1}, move relax after the hold or set endFrame to {first}." if first > a else
               f"Place {side}Hand on {name} at frame {a} or delay startFrame until the hand grips it.")
        found.append(find("held_hand_off", "warning", (first, last), f, text, fix, part=name, at=palm[f],
                          value=distance if distance > limit else None, expected=[0, limit], weight=1+max(0., distance)))
    return found


def carried(scene, window):
    """Only an explicit level request makes tilt a fault. Give the largest tilt for each hold."""
    stage, found, seen = scene.stage, [], set()
    lo, hi = window or (0, stage.n)
    scene.held_tilt = []
    for thing in stage.objects:
        name = thing["name"]
        if name not in stage.moving:
            continue
        spin, at = stage.moving[name]
        solids = [s for s in stage.placed if s.carrier == name and not s.ghost]
        holds = thing.get("held", ())
        for k, hold in enumerate(holds):
            joint, a, b = hold["joint"], hold["startFrame"], min(hold["endFrame"], stage.n)
            if a >= b:
                continue
            hand = joint.endswith("-hand")
            start, end = max(lo, a), min(hi, b)
            if start < end:
                tilt = between(spin[start:end, :, 1], np.array([0., 1., 0.]))
                f = start+int(tilt.argmax())
                degrees = float(tilt.max())
                scene.held_tilt.append(dict(object=name, joint=joint, frames=[start, end], degrees=round(degrees, 3), frame=f))
                if hold.get("level") and degrees > FINDINGS["held_tilt"].warning:
                    fix = ("Keep the wrist steady or use hangs:true if the object starts upright." if hand else
                           f"Keep the {joint} upright or attach {name} to a hand with hangs:true.")
                    other = "left" if joint.startswith("right") else "right"
                    there = next((p[other+"Hand"] for p in reversed((stage.args or {}).get("poses", ())) if p["frame"] <= f and {"position", "relax"} & p.get(other+"Hand", {}).keys()), {})
                    # Not somebody who hands it over: the other hand is on it where it tilts, and has no hold of its own.
                    if hand and motion_rules.rule() >= 63 and there.get("space") == name and not any(h["joint"] == other+"-hand" for h in holds):
                        # One wrist turns what two hands carry. The thing goes its own way instead, and both hands go with it.
                        fix = (f"Two hands carry it: take held out, give {name} its own keys with degrees, and write both hands with space {name!r} in every pose. "
                               "See motion_guide {\"example\":\"box-to-other-table\"}.")
                    found.append(find("held_tilt", "warning", (start, end), f, f"{name} should stay level but tilts {degrees:.1f} degrees at frame {f}.",
                                      fix, value=degrees, part=name, at=at[f], weight=1+degrees/90))
                if name not in seen and "points" not in thing and not any(s.get("object") == name for s in stage.obstacles):
                    found.append(find("held_no_shape", "warning", (start, end), start, f"{name} has no shape. Only its position is shown and its body cannot be checked for collisions.",
                                      f"Give it a shape in obstacles with object set to {name}. For a rod, points draws the line from grip to tip.", part=name, at=at[start]))
                    seen.add(name)
                if hand:
                    found += _hand_off(scene, thing, solids, joint, a, b, start, end)
            if not hand:
                continue
            until = min([stage.n, *(h["startFrame"] for h in holds[k+1:]), *(t["startFrame"] for t in thing.get("flights", ()) if t["startFrame"] >= b)])
            if b >= until or hold.get("passed") or b >= hi or until <= lo:
                continue
            limit = FINDINGS["released_in_air"].warning*stage.size
            for first, last, f, gap, surface in _unsupported(stage, thing, solids, b, until, limit):
                found.append(find("released_in_air", "warning", (first, last), f,
                                  f"The {joint.replace('-', ' ')} lets go of {name} at frame {b}. At frame {f} it hangs {gap*100:.1f} cm above {surface} at {say(at[f])}.",
                                  f"Lower it {gap*100:.1f} cm, continue the hold or start a flight at frame {first}.",
                                  value=gap, expected=[0, limit], part=name, at=at[f]))
    return found


def nameless(scene, request):
    """Holds of something that nobody described: then neither palm nor fingers can be judged."""
    rows = []
    for side, thing, a, b in scene.declared:
        solids = [s for s in scene.stage.placed.solids if s.carrier == thing and thing is not None and solid_to_hand(s)]
        if b-a < FINDINGS["unknown_handle"].frames or not solids or any(t["side"] == side and t["thing"] == thing and t["start"] < b and a < t["end"] for t in scene.touches):
            continue
        spot = scene.hands[side]["palm"][(a+b)//2]
        rows.append(find("unknown_handle", "note", (a, b), (a+b)//2, f"The {side} hand holds something of {thing} in frames {a} to {b-1} that is not described, so its grip is not checked.",
                         f"Add what it holds as an obstacle: {{name: handle, shape: capsule, from, to, radius: .012, kind: handle, object: {thing}}} around {say(spot)}.",
                         part=side+"-hand", at=spot, weight=.6, wide=.6))
    return rows[:2]


def _said(scene, touch):
    """Did a contact or a pose name what this hand touches?"""
    return any(side == touch["side"] and thing in (touch["thing"], None) and a < touch["end"] and touch["start"] < b for side, thing, a, b in scene.declared)


def _track(stage, solid, point):
    """Where a point of a solid is in every frame."""
    way = stage.placed.way(solid, stage.n)
    return np.tile(point, (stage.n, 1)) if way is None else way[0] @ point+way[1]


def _turn(stage, solid):
    way = stage.placed.way(solid, stage.n)
    return np.tile(np.eye(3), (stage.n, 1, 1)) if way is None else way[0]


def _home(stage, solid, touch, point):
    """A point of the solid as a request writes it: in the space of its object measured from the origin there, else in the world."""
    if solid.carrier in stage.moving:
        return point-np.asarray(stage.homes.get(solid.carrier, stage.moving[solid.carrier][1][0])), f" in space {solid.carrier}"
    return point, ""


def _between_hands(scene, solid, a, b, fast):
    """Open hands carry a thing together if it lies on both palms or is held between them. One palm alone looks as if it held nothing.
    Both have to be measured at the skin of the thing, which has to be in front of the palm: the back of a hand carries nothing.
    Two palms flat on the same face of a door do not count."""
    if solid.carrier is None:
        return False
    stage = scene.stage
    left, right = (scene.hands[side]["normal"][fast] for side in ("left", "right"))
    under = np.median(np.minimum(left[:, 1], right[:, 1])) > math.cos(math.radians(60))
    if not under and np.median(between(left, right)) < 120:
        return False
    parts = [part for part in stage.placed.solids[:len(stage.obstacles)] if part.carrier == solid.carrier and not part.ghost]
    if not parts:
        return False
    for hand in (scene.hands[side] for side in ("left", "right")):
        ahead, behind = (np.min([part.distance(scene.local(part, hand["palm"]+way*.02*stage.size*hand["normal"]))[fast] for part in parts], axis=0)
                         for way in (1, -1))
        if (ahead < behind).mean() < .9:
            return False
    import motion_grasp
    return motion_grasp.both_hands(stage, a, b, name=solid.carrier) is not None


def _press(scene, request, touch):
    """An open hand that moves a door by its face: the palm has to look at it, or fingers have to hold the edge."""
    stage, side, solid, a, b = scene.stage, touch["side"], touch["solid"], touch["start"], touch["end"]
    hand = scene.hands[side]
    speed = _velocity(stage, solid, hand["palm"])
    fast = np.flatnonzero(norm(speed[a:b]) > .15)+a
    if len(fast) < 3:
        return []
    f = int(fast[len(fast)//2])
    push = float(np.median(between(speed[fast], hand["normal"][fast])))
    around = np.median(hand["curl"][fast])
    if push < FINDINGS["open_hand_pulls"].warning or around > OPEN+15:
        return []
    warning = find("open_hand_pulls", "warning", (a, b), f,
                   f"The {side} hand moves {touch['thing']} with open fingers and the palm {push:.0f} degrees away from the way it goes: nothing holds it.",
                   f"To pull, hold something: {side}Hand on a handle or around the edge with fingers \"grip\". To push, turn the palm to the way it goes, thumb up.",
                   value=push, part=side+"-hand", at=hand["palm"][f], weight=1.1, wide=.6)
    if motion_rules.rule() >= 63 and _between_hands(scene, solid, a, b, fast):
        warning["_"]["legacy"] = True              # Told nowhere. The original score still has it.
        return [warning]
    if motion_rules.rule() >= 21 and (stage.args or {}).get("surfaceChecks"):
        import motion_slide
        if span := motion_slide.supported(stage, touch, fast):
            note = find("slide_friction", "note", span, f,
                        f"The {side} palm stays on top of {touch['thing']} as it slides on the ground. Pressure and friction are unknown.",
                        "Review whether the palm can drive the slide. If it needs a grip, curl the fingers around an edge or handle.",
                        part=side+"-hand", at=hand["palm"][f], wide=.6)
            note["_"]["originalPress"] = warning
            return [note]
    return [warning]


def _laid(scene, request, touch):
    """A palm that is put on a plate lies on it: near the surface and looking at it. Fingers that hold its edge are no palm."""
    stage, side, solid, a, b = scene.stage, touch["side"], touch["solid"], touch["start"], touch["end"]
    hand, key = scene.hands[side], side+"Hand"
    if np.median(hand["curl"][a:b]) > OPEN+15 or b-a < 4 or not _said(scene, touch) and not touch.get("flat"):
        return []
    palm, turn = scene.local(solid, hand["palm"])[a:b], _turn(stage, solid)[a:b]
    gap, step = solid.distance(palm), .005*np.eye(3)
    out = np.stack([solid.distance(palm+way)-solid.distance(palm-way) for way in step], axis=1)
    looks = between(-out, np.einsum("nji,nj->ni", turn, hand["normal"][a:b]))
    mid = a+int(np.argsort(looks)[len(looks)//2])
    away, off, at = float(np.median(looks)), float(np.median(gap)), hand["palm"][mid]
    limits = FINDINGS["palm_off_surface"]
    if away > limits.warning:
        facing = stage.turn("Hips")[mid][:, 2]
        yaw = math.atan2(facing[0], facing[2])
        to = turn[mid-a] @ -out[mid-a]
        to = np.array([math.cos(yaw)*to[0]-math.sin(yaw)*to[2], to[1], math.sin(yaw)*to[0]+math.cos(yaw)*to[2]])
        k = int(np.abs(to).argmax())
        word = ("outward" if (to[0] > 0) == (side == "left") else "inward", "up" if to[1] > 0 else "down", "forward" if to[2] > 0 else "backward")[k]
        return [find("palm_off_surface", grade(away, limits), (a, b), mid,
                     f"The open {side} hand is put on {solid.name}, but its palm looks {away:.0f} degrees past it (frames {a} to {b-1}).",
                     f"Turn the palm to the surface: {key}.palm \"{word}\" and no thumb, with the elbow lower than the hand.", value=away,
                     part=side+"-hand", at=at, weight=1+away/90, wide=.5, edit=(mid, key, "palm", word))]
    if off > FINDINGS["palm_beside_surface"].warning*stage.size:
        return [find("palm_beside_surface", "warning", (a, b), mid, f"The open {side} hand is put on {solid.name}, but its palm stays {off*100:.0f} cm in front of it (frames {a} to {b-1}).",
                     f"Move {key} by {step_in_words(turn[mid-a] @ (-out[mid-a]/max(1e-9, norm(out[mid-a]))*off))} there.", value=off, part=side+"-hand", at=at, weight=1+8*off, wide=.5)]
    return []


def _velocity(stage, solid, points):
    """Metres per second of the spot of the solid that is where these points are, (frames, 3)."""
    way = stage.placed.way(solid, stage.n)
    if way is None:
        return np.zeros_like(points)
    local = np.einsum("nji,nj->ni", way[0], points-way[1])
    k = np.minimum(np.arange(stage.n)+1, stage.n-1)
    ahead = np.einsum("nij,nj->ni", way[0][k], local)+way[1][k]
    speed = (ahead-points)*FPS
    speed[-1] = speed[-2] if stage.n > 1 else 0.
    return speed


def _arrival(scene, request, touch, line, thick):
    """A hand opens before it takes a handle and before it lets go. A fist that arrives closed goes through it."""
    stage, side, solid, a, b = scene.stage, touch["side"], touch["solid"], touch["start"], touch["end"]
    hand, found, key = scene.hands[side], [], side+"Hand"
    palm = scene.local(solid, hand["palm"])
    held = float(np.median(hand["curl"][a:b]))
    if held < FIST:
        return found
    # The moments that count are those in which the palm is a hand's breadth away: later the fingers may be around it already.
    apart = solid.distance(palm) > .075*stage.size
    before = np.flatnonzero(apart[max(0, a-20):a])
    if len(before) and a >= 8:
        f = max(0, a-20)+int(before[-1])
        come = float(hand["curl"][max(0, f-1):f+1].min())
        limits = FINDINGS["arrives_closed"]
        if come > limits.warning*held:
            found.append(find("arrives_closed", "warning" if kind_of(solid) in ("handle", "wheel") else "note", (max(0, f-3), a+1), f,
                              f"The {side} hand comes to {solid.name} as a closed fist ({come:.0f} degrees of curl at frame {f}, still a hand's breadth away), so the handle passes through the fingers.",
                              f"Write {key}.fingers \"open\" {request.where(max(0, f-2), key)} and \"grip\" at frame {a+1}.", value=come, expected=[0, limits.expected*held],
                              part=side+"-hand", at=hand["palm"][f], weight=1., wide=.5, edit=(max(0, f-2), key, "fingers", "open")))
    after = np.flatnonzero(apart[b:b+20])
    if len(after):
        f = b+int(after[0])
        go = float(hand["curl"][f:f+2].min())
        limits = FINDINGS["leaves_closed"]
        if go > limits.note*held:
            found.append(find("leaves_closed", "note", (b-1, f+1), f,
                              f"The {side} hand leaves {solid.name} at frame {b} and is a hand's breadth away at frame {f} with its fingers still closed.",
                              f"Open it first: {key}.fingers \"open\" {request.where(b, key)}, and move the hand away 2 to 4 frames later.", value=go, expected=[0, limits.expected*held],
                              part=side+"-hand", at=hand["palm"][f], weight=.9, wide=.5, edit=(b, key, "fingers", "open")))
    return found


def _slip(scene, request, touch, palm):
    """A hand that holds something stays where it took it."""
    side, solid, a, b = touch["side"], touch["solid"], touch["start"], touch["end"]
    if b-a < 6 or not _said(scene, touch):
        return []
    way = norm(palm[a+2:b-2]-np.median(palm[a+2:b-2], axis=0)) if b-a > 8 else np.zeros(1)
    if way.max() < FINDINGS["grip_slides"].warning*scene.stage.size:
        return []
    f = a+2+int(way.argmax())
    return [find("grip_slides", "warning", (a, b), f, f"The {side} hand slides {way.max()*100:.0f} cm along {solid.name} while it holds it.",
                 f"Give it one place there in all poses from frame {a} to {b-1}, or a contact with object, or open the hand before it moves on.", value=way.max(),
                 part=side+"-hand", at=scene.hands[side]["palm"][f], wide=.5)]


# ---------------------------------------------------------------- 3: doors, drawers and other moving parts

# Car doors are shut with 1.0 to 1.2 m/s at the free edge, need 0.75 to latch, and a slam has 1.4 (published closing tests).
JUMPS, ALONE, BRAKES, STOPS, FAST = (FINDINGS[kind] for kind in ("part_jumps", "moves_alone", "brakes_alone", "stops_dead", "part_too_fast"))


def _left_out(stage, name, start, k):
    """A pose that does not mention a hand sends it on to its next place. Who put the hands on a thing once and then only moved the thing hears that."""
    if motion_rules.rule() < 63 or not stage.args or "partners" in stage.args:
        return ""
    poses, gone = [p for p in stage.args.get("poses", ()) if "auto" not in p], {}
    for side in ("leftHand", "rightHand"):
        told = [(p["frame"], p[side]) for p in poses if {"position", "relax"} & p.get(side, {}).keys()]
        before = [row for row in told if row[0] <= k]
        after = [row for row in told if row[0] > k]
        if before and after and before[-1][1].get("space") == name and (after[0][1].get("space"), after[0][1].get("position")) != (name, before[-1][1].get("position")):
            frames = [p["frame"] for p in poses if before[-1][0] < p["frame"] < after[0][0]]
            if frames:
                gone.setdefault((before[-1][0], after[0][0], tuple(frames)), []).append(side)
    if not gone:
        return ""
    (first, last, frames), sides = max(gone.items(), key=lambda item: len(item[1]))
    listed = ", ".join(map(str, frames[:8]))+(" and so on" if len(frames) > 8 else "")
    return (f"{' and '.join(sides)} {'are' if len(sides) > 1 else 'is'} on {name} at frame {first} and left out after that, so {'they go' if len(sides) > 1 else 'it goes'} "
            f"straight to frame {last}. Write the same position with space {name!r} again at {listed}.")


def parts(scene, request):
    """A part moves while something pushes or pulls it, or runs on and slows down. It never starts, speeds up or stops by itself."""
    stage, found = scene.stage, []
    for row in stage.objects:
        name = row["name"]
        if name not in stage.moving or row.get("held") or row.get("foreign"):
            continue
        solids = [s for s in stage.placed.solids if s.carrier == name and solid_to_hand(s)]
        spin, at = stage.moving[name]
        # What goes fastest: the free edge of a leaf.
        corners = np.concatenate([s.corners for s in solids]) if solids else np.asarray(stage.homes.get(name, at[0]), float)[None]+np.eye(3)*.3
        home = np.asarray(stage.homes.get(name, at[0]), float)
        tracks = np.einsum("nij,kj->nki", spin, corners-home)+at[:, None]
        speeds = norm(np.diff(tracks, axis=0))*FPS
        if not len(speeds) or speeds.max() < .1:
            continue
        edge = int(speeds.max(axis=0).argmax())
        speed, track = speeds[:, edge], tracks[:, edge]                         # speed[f] is from frame f to f+1
        turning = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", spin[:-1], spin[1:])-1)/2, -1, 1)))*FPS
        angle = np.degrees(np.arccos(np.clip((np.einsum("ij,nij->n", spin[0], spin)-1)/2, -1, 1)))
        near = _pushed(scene, name, solids)
        held = near[:-1] | near[1:]
        spins = turning.max() > 5
        unit = lambda f: f"{turning[f]:.0f} degrees/s" if spins else f"{speed[f]:.2f} m/s"  # noqa: B023,E731
        driven = _springs(row, stage)
        jumps = [f for f in range(len(speed)) if speed[f] > JUMPS.error and max(speed[f-1] if f else 0., speed[f+1] if f+1 < len(speed) else 0.) < .25*speed[f]]
        for f in jumps:
            found.append(find("part_jumps", "error", (f, f+2), f, f"{name} jumps by {turning[f]/FPS:.0f} degrees ({speed[f]/FPS:.2f} m at its edge) between frames {f} and {f+1}.",
                              f"At a join both clips have to show {name} alike: end the first clip or start the second where it stands the same, or key it in the second from where the first one leaves it.",
                              value=speed[f]/FPS, part=name, at=track[f], weight=2+speed[f]/10, wide=2.2))
            speed[f] = turning[f] = 0.
        for a, b in runs(~held & (speed > .05), 1):
            # Two frames of doubt at both ends, where a hand comes and goes.
            gain = speed[a:b]-np.minimum.accumulate(np.r_[speed[max(0, a-1)] if a else 0., speed[a:b]])[:-1]
            k = a+int(gain.argmax())
            if gain.max() > ALONE.note and not driven:
                start = a+int(np.argmin(speed[a:k+1]))
                still = speed[max(0, a-1)] < .05 and a > 0 or speed[a] < .05
                severity = "error" if gain.max() > ALONE.error or still else "warning" if gain.max() > ALONE.warning or k-a > 3 else "note"      # A hand lets go within a frame or two.
                far = min(float(solid.distance(scene.local(solid, hand["palm"]))[a:b+1].min()) for solid in solids for hand in scene.hands.values()) if solids else 1.
                if far < .22 and not any(thing == name for _, thing, _, _ in scene.declared) and not stage.poses:
                    severity = "note"                  # Perhaps it has a handle that nobody described.
                found.append(find("moves_alone", severity, (a, b+1), k,
                                  f"{name} {'starts to move' if still else 'speeds up'} by itself: from {unit(start)} at frame {start} to {unit(k)} at frame {k}, and nothing holds or pushes it in "
                                  f"frames {a} to {b} (the nearest palm is {max(0., far)*100:.0f} cm away).",
                                  _left_out(stage, name, start, k) or f"Hold it with a hand while it gains speed (contacts with object {name}, or hand poses in its space over frames {max(0, start-2)} to {k+2}), or let its keys only lose speed "
                                  "after the hand has let go.", value=gain.max(), part=name, at=track[k], weight=1.5+gain.max(), wide=2.2))
        for f in range(1, len(speed)):
            # It loses nearly all in one frame. Shut in its latch that is what doors do, if they do not come too fast.
            if speed[f-1]-speed[f] > BRAKES.warning and speed[f] >= .12*speed[f-1] and not near[max(0, f-1):f+2].any() and not driven:
                found.append(find("brakes_alone", "warning", (f-1, f+2), f,
                                  f"{name} brakes by itself at frame {f}: from {unit(f-1)} to {unit(f)} in one frame with nothing on it. Friction slows a door evenly, by about 1 degree/s in a frame.",
                                  f"Let its keys run on evenly after the hand has let go, over 10 to 20 frames, or keep the hand on it.", value=speed[f-1]-speed[f],
                                  part=name, at=track[f], weight=1.+speed[f-1]-speed[f], wide=2.2))
            if speed[f-1] > STOPS.warning and speed[f] < .12*speed[f-1]:
                shut = angle[f] < 1.5 and norm(track[f]-track[0]) < .03
                if shut and speed[f-1] <= STOPS.latch.warning:
                    continue
                if near[f] and not shut and speed[f-1] < STOPS.held:
                    continue
                found.append(find("stops_dead", "warning" if speed[f-1] < STOPS.error or shut else "error", (f-1, f+1), f,
                                  f"{name} stops dead at frame {f}{' in its latch' if shut else ''}: from {unit(f-1)} ({speed[f-1]:.1f} m/s at its edge) to nothing in one frame.",
                                  f"Doors are shut with 1.0 to 1.2 m/s at the edge, 1.6 is a slam: its last key later, about {int(math.ceil((speed[f-1]/1.2-1)*8))} frames more for the way." if shut else
                                  f"Let it run out over 4 to 8 frames: a last key at frame {f+6} with ease smooth, or a small swing back from its stop.", value=speed[f-1],
                                  expected=STOPS.latch.expected if shut else STOPS.expected, part=name, at=track[f], weight=1+.4*speed[f-1], wide=2.2))
        if speed.max() > FAST.warning:
            f = int(speed.argmax())
            a, b = next((a, b) for a, b in runs(speed > .6*speed.max()) if a <= f < b)
            found.append(find("part_too_fast", grade(speed.max(), FAST), (a, b), f,
                              f"The edge of {name} goes {speed.max():.1f} m/s at frame {f} ({unit(f)}). People open and close such a part with 0.6 to 2 m/s.",
                              f"Give the way {speed.max()/1.8:.1f} times as many frames, and the arm and body with it.", value=speed.max(), part=name, at=track[f],
                              weight=1+.3*speed.max(), wide=2.2, edit=(f, name, "frame", round(float(speed.max()/1.8), 1))))
        found += _hand_and_part(scene, request, name, speed, solids)
        if name in stage.measured:
            # The mechanism has a report of its own, which knows its latch, its stops and its mass. What it says counts here, and nothing twice.
            found = [row_ for row_ in found if row_.get("part") != name or row_["kind"] == "part_jumps"]
            for flag in stage.measured[name].get("flags", ()):
                f = int(np.clip(stage.measured[name].get("peakFrame", 0), 0, len(track)-1))
                found.append(find("mechanism", "warning", (0, stage.n), f, f"{name} {flag}", f"See result.keys.parts for {name}.", part=name, at=track[f], weight=1.3, wide=2.2))
        elif not driven:
            found += _force(scene, row, solids, spin, at, home)
    return found


def _mass(row, solids):
    """Kilograms of a part: as written, else like wood or a car door of its size, about 26 for a square metre."""
    known = row.get("mass", (row.get("mechanism") or {}).get("kilograms") if isinstance(row.get("mechanism"), dict) else None)
    if isinstance(known, (int, float)):
        return float(known)
    face = max((float(np.sort(np.ptp(s.corners, axis=0))[1:].prod()) for s in solids), default=0.)
    return float(np.clip(26.*face, 1., 60.))


def _force(scene, row, solids, spin, at, home):
    """What the hand has to give while it leads a part: too much force for one arm, or a hand that flies."""
    stage, name, found = scene.stage, row["name"], []
    turns = Rotation.from_matrix(np.einsum("nji,njk->nik", spin[:-1], spin[1:])).as_rotvec()*FPS if stage.n > 4 else np.zeros((0, 3))
    if not len(turns) or not solids:
        return found
    hinged = norm(turns).max() > .1
    axis = turns[norm(turns).argmax()]/max(norm(turns).max(), 1e-9)
    corners = np.concatenate([s.corners for s in solids])-home
    mass = _mass(row, solids)
    reach = norm(corners-(corners @ axis)[:, None]*axis).max()
    load = mass*reach**2/3 if hinged else mass
    pace = turns @ axis if hinged else np.r_[norm(np.diff(at, axis=0))*FPS]
    pace = np.convolve(np.pad(pace, 1, mode="edge"), np.ones(3)/3, "valid")
    gain = np.gradient(pace)*FPS
    for side, thing, a, b in scene.declared:
        b = min(b, len(pace))
        if thing != name or b-a < 5 or np.abs(pace[a:b]).max() < (.15 if hinged else .1):
            continue
        palm = scene.hands[side]["palm"]
        arm = palm[a:b]-at[a:b]
        lever = np.maximum(norm(arm-(arm @ axis)[:, None]*axis), .1) if hinged else np.ones(b-a)
        with_it = np.sign(pace[a:b])*gain[a:b] > 0
        newton = np.where(with_it, np.abs(gain[a:b])*load/lever, 0.)
        k = int(newton.argmax())
        limits = FINDINGS["too_heavy"]
        if newton[k] > limits.warning:
            more = math.sqrt(newton[k]/100.)
            found.append(find("too_heavy", grade(newton[k], limits), (a, b), a+k,
                              f"The {side} hand would have to give {newton[k]:.0f} N at frame {a+k} to bring {name} (about {mass:.0f} kg) up to speed. A person gives 40 to 120.",
                              f"Give the way {more:.1f} times as many frames, or a softer start: ease accelerate over the first 6 to 10 frames of the move.", value=newton[k],
                              part=side+"-hand", at=palm[a+k], weight=1+newton[k]/300, wide=1.8, edit=(a+k, name, "frame", round(more, 1))))
        quick = rate(palm)[a:b]
        k = int(quick.argmax())
        limits = FINDINGS["hand_flies"]
        if quick[k] > limits.warning*stage.size:
            found.append(find("hand_flies", grade(quick[k]/stage.size, limits), (a, b), a+k,
                              f"The {side} hand goes {quick[k]:.1f} m/s with {name} at frame {a+k}. Leading a door it does about 1, in a hurry 1.6.",
                              f"Let {name} take {quick[k]/1.4:.1f} times as long there, or let go earlier and let it run on.", value=quick[k], part=side+"-hand",
                              at=palm[a+k], weight=1+.3*quick[k], wide=1.6, edit=(a+k, name, "frame", round(float(quick[k]/1.4), 1))))
    return found


def _springs(row, stage):
    """Does the request say that something else drives it: a spring, a motor, gravity?"""
    if isinstance(row.get("mechanism"), dict):
        return bool(row["mechanism"].get("powered"))
    text = str({k: v for k, v in row.items() if k in ("mechanism", "drive", "powered", "spring")}).lower()
    return any(word in text for word in ("motor", "power", "spring", "gravity", "electric"))


def _pushed(scene, name, solids):
    """Frames in which something of the body can move this thing: a hand that closes around part of it, or any part that stands on the side
    it moves away from. A hand that slides over its outside does not pull it."""
    stage, limbs, near = scene.stage, scene.limbs, np.zeros(scene.n, bool)
    if not solids:
        return np.ones(scene.n, bool)                   # Nobody knows where it is, so nobody can say that it moves alone.
    size = stage.size
    for solid in solids:
        spots = [(limbs.points, limbs.radii+.012*size)]
        spots += [(np.concatenate((hand["palm"][:, None], hand["knuckles"], hand["tips"], hand["mids"]), axis=1), .035*size) for hand in scene.hands.values()]
        for k, (points, reach) in enumerate(spots):
            local = scene.local(solid, points)
            on = solid.distance(local) < reach
            for f in np.flatnonzero(on.any(axis=1)):
                mine = local[f, on[f]]
                out = solid.out(mine)
                speed = _speed_there(stage, solid, f, mine)
                fast = norm(speed) > .02
                around = k > 0 and len(out) > 2 and (out @ out.T).min() < -.3
                near[f] |= around or not fast.any() or bool(((out*speed).sum(axis=1)[fast] < -.25*norm(speed[fast])).any())
    for side, thing, a, b in scene.declared:
        if thing == name:
            near[a:b] = True
    return near


def _speed_there(stage, solid, f, points):
    """Metres per second of places of the solid around frame f, in the axes in which it is written."""
    way = stage.placed.way(solid, stage.n)
    if way is None or stage.n < 2:
        return np.zeros_like(points)
    a, b = max(0, f-1), min(stage.n-1, f+1)
    here, there = (points @ way[0][k].T+way[1][k] for k in (a, b))
    return (there-here) @ way[0][f]*FPS/(b-a)


def _hand_and_part(scene, request, name, speed, solids):
    """The grip is closed before the part moves, the hand goes with it and does not get left behind."""
    stage, found = scene.stage, []
    rest = speed < .04
    for a, b in runs(~rest, 4, 1):
        if a < 6 or not rest[max(0, a-5):a].all():
            continue
        mine = [t for t in scene.touches if t["thing"] == name and t["start"] <= a+2 and t["end"] > a]
        # A flat hand pushes as soon as it is there. What is pulled has to be held first.
        mine = [t for t in mine if t["start"] > a or np.median(scene.hands[t["side"]]["curl"][t["start"]:t["end"]]) > OPEN]
        if mine and (wait := a-min(t["start"] for t in mine)) < FINDINGS["no_grip_first"].frames:
            t = mine[0]
            found.append(find("no_grip_first", "warning", (max(0, a-3), a+3), a,
                              f"{name} moves at frame {a}, {'in the same frame in which' if wait <= 0 else 'one frame after'} the {t['side']} hand gets there. Fingers close first, then the arm pulls.",
                              f"Let the hand arrive 3 to 6 frames earlier, or start the move of {name} at frame {a+4}.", value=wait/FPS, part=t["side"]+"-hand",
                              at=scene.hands[t["side"]]["palm"][a], weight=1., wide=.7))
    for side, thing, a, b in scene.declared:
        if thing != name or b-a < 3:
            continue
        points = np.concatenate([scene.hands[side][k] if scene.hands[side][k].ndim == 3 else scene.hands[side][k][:, None] for k in ("palm", "tips", "knuckles", "mids")], axis=1)
        gap = np.min([solid.distance(scene.local(solid, points)).min(axis=1) for solid in solids], axis=0) if solids else np.zeros(stage.n)
        k = a+int(gap[a:b-2 if b-a > 5 else b].argmax())          # In the last frames the thing may run on.
        limits = FINDINGS["hand_left_behind"]
        if gap[k] > limits.warning*stage.size and speed[min(k, len(speed)-1)] > .1:
            found.append(find("hand_left_behind", grade(gap[k]/stage.size, limits), (a, b), k,
                              f"{name} runs away from the {side} hand that should hold it: {gap[k]*100:.0f} cm between them at frame {k}.",
                              f"Bring the body along (pelvis towards the hand, one step), slow {name} down there, or let go earlier than frame {k}.", value=gap[k],
                              part=side+"-hand", at=scene.hands[side]["palm"][k], weight=1.2+5*gap[k], wide=.8))
    return found


# ---------------------------------------------------------------- 5: effort

def effort(scene, request):
    """A heavy part takes the body, not an arm alone. Rising and sitting down are led by the weight."""
    stage, found = scene.stage, []
    chest, hips = stage.joint("Chest"), stage.joint("Hips")
    for touch in scene.touches:
        solid, a, b, side = touch["solid"], touch["start"], touch["end"], touch["side"]
        if not touch["carried"] or _heavy(stage, touch["thing"]) < .6:
            continue
        way = _track(stage, solid, solid.middle)
        speed = rate(way)
        going = np.flatnonzero(speed[a:b] > .1)+a
        if len(going) < 4 or norm(way[going[-1]]-way[going[0]]) < .15:
            continue
        lo, hi = max(0, going[0]-8), min(stage.n, going[-1]+4)
        moved = max(np.ptp(hips[lo:hi, [0, 2]], axis=0).max(), np.ptp(chest[lo:hi, [0, 2]], axis=0).max())/stage.size
        twist = float(np.ptp(np.unwrap(np.arctan2(stage.turn("Chest")[lo:hi, 0, 2], stage.turn("Chest")[lo:hi, 2, 2])))*RAD)
        limits = FINDINGS["arm_alone"]
        if moved < limits.warning and twist < limits.turned:
            f = int(going[len(going)//2])
            found.append(find("arm_alone", "warning", (int(going[0]), int(going[-1])+1), f,
                              f"The {side} arm alone moves {touch['thing']}: chest and hips stay within {moved*100:.0f} cm and {twist:.0f} degrees. A door is pulled with the weight of the body.",
                              f"Shift the pelvis 4 to 10 cm with the pull and turn the spine 8 to 15 degrees (spine.twistDegrees) {request.where(f)}, starting 3 frames before the door.",
                              value=moved, part="torso", at=chest[f], weight=1.1, wide=1.8))
        planted = np.stack([row["on"].any(axis=1) for row in scene.feet().values()]).any(axis=0) | scene.carried()[1]
        loose = runs(~planted[lo:hi], FINDINGS["no_brace"].frames)
        if loose:
            f = lo+loose[0][0]
            found.append(find("no_brace", "warning", (lo+loose[0][0], lo+loose[0][1]), f, f"No foot stands while the {side} hand moves {touch['thing']}. Nothing holds against the pull.",
                              f"Plant a foot {request.where(f)} (support left-foot or right-foot in the poses around it) and step before or after the pull.", part="feet", at=hips[f], weight=1., wide=1.8))
    return found+_rising(scene, request)


def _heavy(stage, name):
    """Longest side of everything that this object carries, in metres."""
    corners = [s.corners for s in stage.placed.solids if s.carrier == name and not s.ghost]
    return float(np.ptp(np.concatenate(corners), axis=0).max()) if corners else 0.


def _rising(scene, request):
    """The hips leave a seat when the weight is over the feet, and arrive on it slowly."""
    stage, (spots, seat), found = scene.stage, scene.carried(), []
    hips, n = stage.joint("Hips"), stage.n
    sink = np.gradient(hips[:, 1])*FPS/stage.size
    drift = np.gradient(scene.com, axis=0)[:, [0, 2]]*FPS
    for a, b in runs(seat & (hips[:, 1]-stage.ground > .3*stage.size), 6, 8):
        # Away from it: at the next frames the hips go up.
        up = hips[min(n-1, b+20), 1]-hips[b-1, 1] if b < n-3 else 0.
        if up > .18*stage.size:
            f = b-1
            feet = [row["points"][f, k, [0, 2]] for row in scene.feet().values() for k in (0, 1) if row["on"][f].any()]
            hand = [t for t in scene.touches if t["start"] <= f+2 and t["end"] > f-2]
            if not feet:
                found.append(find("rises_without_feet", "error", (max(0, f-4), f+4), f, f"The hips leave the seat at frame {f} and no foot stands on the ground.",
                                  f"Set a foot flat under the knee before frame {f-6} (support left-foot or right-foot) and rise after that.", part="feet", at=hips[f], weight=2., wide=1.8))
            else:
                # Who swings up brings some speed along.
                lead = scene.com[f, [0, 2]]+drift[f]*math.sqrt(max(.3, scene.com[f, 1]-stage.ground)/9.81)*.6
                away = _outside(lead, feet)/stage.size
                limits = FINDINGS["rises_behind_feet"]
                most = limits.withHand if hand else limits.warning
                if away > most:
                    lean = _lean(stage, f)
                    found.append(find("rises_behind_feet", "error" if away > most+limits.beyond else "warning", (max(0, f-6), f+4), f,
                                      f"The weight is {away*100:.0f} cm away from the feet when the hips leave the seat at frame {f}{' (a hand helps)' if hand else ''}. It rises as if lifted.",
                                      f"Lean forward before that: spine.leanDegrees {min(55, lean+15+100*(away-most)):.0f} instead of {lean:.0f} at frame {max(0, f-3)}, or set the feet {(away-most)+.05:.2f} m nearer to the seat.",
                                      value=away, expected=[0, most], part="torso", at=hips[f], weight=1.4+3*(away-most), wide=1.9))
        down = hips[max(0, a-15), 1]-hips[a, 1] if a > 4 else 0.
        if down > .15*stage.size:
            fall = float(-sink[max(0, a-3):a+2].min())
            limits = FINDINGS["drops_on_seat"]
            if fall > limits.warning:
                f = max(0, a-3)+int(sink[max(0, a-3):a+2].argmin())
                found.append(find("drops_on_seat", grade(fall, limits), (max(0, a-6), a+3), f,
                                  f"The hips hit the seat at {fall:.1f} m/s at frame {a}. The legs let a body down with 0.3 to 0.7.",
                                  f"Give the way down {max(3, round((fall/.6-1)*10))} more frames and slow it at the end: a pose with the pelvis 5 cm above the seat 5 frames before it touches.",
                                  value=fall, part="torso", at=hips[a], weight=1.1+.5*fall, wide=1.8))
    return found


def _lean(stage, f):
    up = stage.joint("Neck2")[f]-stage.joint("Hips")[f]
    return float(np.degrees(np.arctan2(np.hypot(up[0], up[2]), up[1])))


def _hull(spots):
    """Corners around these places, each (x, z), in order. A few places in every frame: a library that starts anew for each of them takes fifty times as long."""
    spots, rim = sorted(set(spots)), []
    for way in (spots, spots[::-1]):
        side = []
        for x, z in way:
            while len(side) > 1 and (side[-1][0]-side[-2][0])*(z-side[-2][1]) <= (side[-1][1]-side[-2][1])*(x-side[-2][0]):
                side.pop()
            side.append((x, z))
        rim += side[:-1]
    return rim or spots


def _outside(point, spots, margin=.05):
    """How far a point on the floor is outside the hull of these spots, less a margin for the size of a foot."""
    x, z = float(point[0]), float(point[1])
    rim, best, out = _hull(map(tuple, np.round(np.array(spots, float), 4).tolist())), math.inf, False
    for (ax, az), (bx, bz) in zip(rim, rim[1:]+rim[:1]):
        u, v = bx-ax, bz-az
        out |= u*(z-az) < v*(x-ax)
        t = min(1., max(0., ((x-ax)*u+(z-az)*v)/max(u*u+v*v, 1e-12)))
        best = min(best, math.hypot(ax+t*u-x, az+t*v-z))
    return max(0., best-margin) if out or len(rim) < 3 else 0.


# ---------------------------------------------------------------- support

def support(scene, request, window=None):
    """Something carries the body in every frame, or it flies as gravity says. A slow body has its weight over what carries it."""
    stage, (spots, seated), found = scene.stage, scene.carried(), []
    # A foot that slides over the floor carries too, though it should not slide.
    empty = np.array([not row for row in spots]) & (np.min([row["gap"].min(axis=1) for row in scene.feet().values()], axis=0) > .04*stage.size)
    args, height = stage.args or {}, scene.com[:, 1]/stage.size
    for a, b in runs(empty, FINDINGS["floats"].warning):
        if any(row["startFrame"] <= a+3 and b-3 <= row["endFrame"] for row in args.get("ballistic", ())):
            continue
        t = np.arange(a, b)/FPS
        falls = 2*np.polyfit(t, height[a:b], 2)[0] if b-a >= 5 else -9.8
        if -14 < falls < -5:
            continue
        f = (a+b)//2
        if not stage.obstacles and np.median(rate(stage.joint("Hips"))[a:b]) < .6:
            # Nobody said what stands around it. A body that rests in the air sits or lies on something.
            found.append(find("unknown_support", "note", (a, b), f, f"The body rests on something that nobody described in frames {a} to {b-1}, so seat, balance and clipping are not checked.",
                              "Give the thing as an obstacle (motion_analyze: interaction.scene.obstacles) and the poses support, for example [\"pelvis@seat\"].", part="torso",
                              at=stage.joint("Hips")[f], weight=.5, wide=2.))
            continue
        low = min(float(row["gap"][f].min()) for row in scene.feet().values())
        found.append(find("floats", "error" if b-a >= FINDINGS["floats"].error else "warning", (a, b), f, f"Nothing carries the body in frames {a} to {b-1}: the lower foot is {low*100:.0f} cm above anything it could stand on, "
                          "and the body does not fall.", f"Keep a foot on the ground or the pelvis on its seat there: raise or lower the pelvis {request.where(f)}, or name the flight in ballistic.",
                          value=(b-a)/FPS, part="feet", at=stage.joint("Hips")[f], weight=1.5+(b-a)/30, wide=2.2))
    ground = scene.com[:, [0, 2]]
    drift = np.gradient(ground, axis=0)*FPS if stage.n > 1 else np.zeros_like(ground)
    smooth = np.stack([np.convolve(np.pad(drift[:, k], 2, mode="edge"), np.ones(5)/5, "valid") for k in (0, 1)], axis=1)
    lead = ground+smooth*np.sqrt(np.maximum(scene.com[:, 1]-stage.ground, .3)/9.81)[:, None]
    away = np.array([_outside(lead[f], spots[f]) if spots[f] else 0. for f in range(stage.n)])/stage.size
    slow, limits = norm(smooth)/stage.size < .35, FINDINGS["off_balance"]
    mask = (away > limits.warning) & slow
    for a, b in runs(mask, limits.frames, 2):
        duration = b-a
        if window:
            a, b = max(a, window[0]), min(b, window[1])
            if a >= b or not mask[a:b].any():
                continue
        f = a+int(np.where(mask[a:b], away[a:b], -1.).argmax())
        nearest = np.mean(spots[f], axis=0)-ground[f]
        move = nearest/max(np.linalg.norm(nearest), 1e-9)*(away[f]-.02)*stage.size
        known = stage.obstacles or stage.args
        found.append(find("off_balance", "note" if not known else "error" if away[f] > limits.error and duration > limits.errorFrames else "warning", (a, b), f,
                          f"The weight hangs {away[f]*100:.0f} cm outside everything that carries the body in frames {a} to {b-1}, and it neither falls nor steps.",
                          f"Shift the pelvis {step_in_words([move[0], 0., move[1]])} {request.where(f)}, set a foot under it, or let a hand hold on.", value=away[f],
                          part="torso", at=stage.joint("Hips")[f], weight=1+4*away[f], wide=2., mask=mask,
                          edit=(request.place(f, "pelvis", [move[0], 0., move[1]], stage) or (None, None))[1]))
    if motion_rules.rule() >= 64 and (stage.obstacles or stage.args):
        found += _leans_out(scene, request, spots, seated, ground, norm(smooth)/stage.size, [row["frames"] for row in found if row["kind"] == "off_balance"], window)
    return found


def _leans_out(scene, request, spots, seated, ground, speed, told, window):
    """Somebody who stands nearly still with the weight beside the soles themselves. One of twenty recorded people gets 3 cm out for so long. Who sits, leans on
    a hand or is down on the floor is held by more than the soles."""
    stage, found, row = scene.stage, [], motion_rules.at("balance.still")
    free = (speed < row["slow"]) & ~seated & (stage.joint("Hips")[:, 1]-stage.ground > .55*stage.size)
    for touch in scene.touches:
        if not touch.get("carried"):
            free[touch["start"]:touch["end"]] = False
    for a, b in told:
        free[max(0, a-4):b+4] = False
    away = np.array([_outside(ground[f], spots[f], row["sole"]*stage.size) if free[f] and spots[f] else 0. for f in range(stage.n)])/stage.size
    for a, b in runs(away > row["far"], row["frames"]):
        if window and (b <= window[0] or a >= window[1]):
            continue
        f = a+int(away[a:b].argmax())
        nearest = np.mean(spots[f], axis=0)-ground[f]
        move = nearest/max(np.linalg.norm(nearest), 1e-9)*(away[f]+.03)*stage.size
        found.append(find("off_balance", "warning", (a, b), f, f"The weight is {away[f]*100:.0f} cm beside the soles in frames {a} to {b-1}, while the body stands nearly still. Nobody stands like that without falling.",
                          f"Shift the pelvis {step_in_words([move[0], 0., move[1]])} {request.where(f)}, or set a foot under it.", value=away[f], expected=[0, row["far"]], unit="m", part="torso", at=stage.joint("Hips")[f],
                          weight=.6+4*away[f], wide=2., edit=(request.place(f, "pelvis", [move[0], 0., move[1]], stage) or (None, None))[1]))
        found[-1]["_"]["new"] = True                           # The kind is an old one, this way of finding it is not.
    return found


def feet(scene, request):
    """A foot that is down and travels. Told by its height, because a foot that is dragged fast passes for one in the air wherever contacts go by speed."""
    import motion_join as join
    stage, found = scene.stage, []
    if stage.n < 4:
        return found
    small = np.stack([np.stack([stage.joint(cap+"Foot"), stage.joint(cap+"ToeBase")], axis=1) for cap in ("Left", "Right")], axis=1)/stage.size
    if join.on_the_spot(small, stage.root/stage.size) is not None:
        return found                                           # The floor would run under a walk on the spot.
    _, rests = join.slide_rests(small, ground=stage.ground/stage.size)
    floor = join.lowest(small)
    for k, side in enumerate(("left", "right")):
        # On everything that moves as that thing sees it, on every platform, and on the ground: on a cart or a lift a foot goes along, and only its own way counts.
        scene.foot_supports[side] = _under(scene, side)
        rows, _ = join.supported_drags(small[:, k], rests[k], floor, scene.foot_supports[side])
        for a, b, way, track, rest in rows:
            slid, way, f, key = (a, b) in [row[:2] for row in join.slides(track, rest)], way*stage.size, (a+b)//2, side+"Foot"
            # The foot of somebody who sits carries nothing. People shift it a centimetre or two over the floor, and drag it for a short way.
            sits = motion_rules.rule() >= 3 and scene.carried()[1][a:b+1].mean() > .8
            if sits and way < motion_rules.at("feet.seated")*stage.size:
                continue
            if slid:
                kind, text = "foot_slide", f"The {side} foot slides {way*100:.0f} cm while it is down (frames {a} to {b})."
                one, other = request.where(a, key), request.where(b, key)
                fix = (f"{key} is still down {one}, and it moves: lift it there by 5 cm (position, second number), or leave it where it stood." if one == other else
                       f"Keep {key}.position the same {one} and {other}, or lift it on the way: one more pose half way with the foot 5 cm up.")
            else:
                kind, text = "foot_skate", f"The {side} foot stands, and stands {way*100:.0f} cm farther on {(b-a)/FPS:.1f} s later {'and was hardly' if sits else 'without being'} lifted (frames {a} to {b})."
                if way > np.linalg.norm((track[b]-track[a])[:, [0, 2]], axis=1).min()*stage.size+.005:
                    text = f"The {side} foot moves up to {way*100:.0f} cm between stands with little lift (frames {a} to {b})."
                fix = f"Make it a step: one more pose near frame {f} with {key} 6 to 10 cm up, or leave the foot where it stood."
            severity = ("warning" if slid and way > FINDINGS[kind].error*stage.size else "note") if sits else grade(way/stage.size, FINDINGS[kind])
            lift = request.place(f, key, [0., .05 if slid else .08, 0.], stage)
            found.append(find(kind, severity, (a, b+1), f, text, fix, value=way,
                              part=side+"-foot", at=stage.joint(side.capitalize()+"ToeBase")[f], weight=1+6*way, wide=1.4, edit=lift and lift[1]))
    return found


def _under(scene, side):
    """Everything that moves or stands higher than the ground and that this foot is on: the frames, and its ankle and toe as the thing sees them, for a body
    of the reference size. A contact says so, a place in the space of the thing, or a solid of it under the sole. What passes beside the foot does not
    carry it."""
    stage, key, rows = scene.stage, side+"Foot", []
    points = np.stack([stage.joint(side.capitalize()+name) for name in ("Foot", "ToeBase")], axis=1)

    def carries(solid):
        sole, near = scene.feet()[side]["points"], .035*stage.size
        gap, above = (solid.distance(scene.local(solid, sole+[0., up, 0.])) for up in (0., near))
        return ((gap < near) & (above-gap > near/2)).any(axis=1)
    for name, (spin, at) in stage.moving.items():
        on = np.zeros(stage.n, bool)
        for c in stage.contacts:
            if c["joint"] == side+"-foot" and c.get("object") == name:
                on[c["startFrame"]:c["endFrame"]] = True
        placed = [row for row in stage.poses if key in row]
        for row, after in zip(placed, [*placed[1:], None]):
            if row[key].get("space") == name:
                on[row["frame"]:after["frame"]+1 if after else stage.n] = True
        for solid in stage.placed.solids:
            if solid.carrier == name and not solid.ghost:
                on |= carries(solid)
        if on.any():
            rows.append((on, np.einsum("nji,nkj->nki", spin, points-at[:, None])/stage.size))
    if motion_rules.rule() >= 3:
        for solid in stage.placed.solids:
            # What a foot stands on is measured by the lowest place where it ever stood. Up here it needs a rest of its own.
            if solid.carrier not in stage.moving and not solid.ghost and solid.bounds[1][1] > stage.ground+.05*stage.size and (on := carries(solid)).any():
                rows.append((on, points/stage.size))
    return rows


# ---------------------------------------------------------------- 6: joints

BEYOND = FINDINGS["joint_*"]
_FIXES = {
    "wrist": "Turn the whole hand, not the wrist: move the elbow with {side}Hand.swivelDegrees, or write thumb and let the engine find the wrist {where}.",
    "wristSide": "Raise or lower the elbow with {side}Hand.swivelDegrees {where}, so that the forearm runs on into the hand.",
    "forearm": "Turn the palm less far, or swing the elbow out with {side}Hand.swivelDegrees {where}.",
    "elbow": "Bring the {side} hand {closer} its shoulder {where}: move the body, not the arm.",
    "shoulderUp": "Bring the body nearer or raise it {where}, so that the {side} arm does not have to reach so high.",
    "shoulderBack": "Turn the trunk to the hand {where}: spine.twistDegrees or pelvis.yawDegrees by 20 towards the {side}.",
    "shoulderAcross": "Turn the trunk to the hand {where}: spine.twistDegrees or pelvis.yawDegrees by 20 away from the {side}, or use the other hand.",
    "knee": "Raise the pelvis or set the {side} foot farther from it {where}.",
    "kneeTurn": "Turn the {side} foot the way its knee points (yawDegrees), or the knee with {side}Foot.swivelDegrees {where}. In a copied or generated clip key this foot with the clip as base.",
    "hipBend": "Lean the trunk less or set the {side} foot lower or farther away {where}.",
    "hipSide": "Bring the feet nearer together or turn the pelvis to the {side} foot {where}.",
    "ankle": "Raise the {side} heel (pitchDegrees +) or set the foot farther forward {where}.",
    "anklePointed": "Lower the {side} heel (less pitchDegrees) or set the foot farther back {where}.",
    "foot": "Turn the {side} knee the way the toes point ({side}Foot.swivelDegrees), or turn the pelvis {where}.",
    "neckTurn": "Turn the trunk first {where}: spine.twistDegrees or pelvis.yawDegrees 20 towards what it looks at.",
    "neckNod": "Bend the back instead of the neck {where}, or look with less pitch.",
    "neckTilt": "Tilt the trunk instead of the head {where}.",
    "neckBend": "Reduce the local bend at {side} {where}. Spread the motion across the neck and upper back.",
    "spineBend": "Bend at the hips instead {where}: pelvis.pitchDegrees +15 and spine.leanDegrees less by 15.",
    "spineSide": "Shift the pelvis sideways instead {where}.",
    "spineTurn": "Turn the pelvis or step round {where}: pelvis.yawDegrees 15 to 25 farther.",
}
_NAMES = dict(wrist="wrist", wristSide="wrist", forearm="forearm", elbow="elbow", shoulderUp="arm", shoulderBack="arm", shoulderAcross="arm", knee="knee", kneeTurn="knee",
              hipBend="hip", hipSide="hip", ankle="ankle", foot="foot", neckTurn="head", neckNod="head", neckTilt="head", spineBend="back", spineSide="back", spineTurn="back")


_AT = dict(wrist="Hand", wristSide="Hand", forearm="ForeArm", elbow="ForeArm", shoulderUp="Arm", shoulderBack="Arm", shoulderAcross="Arm", knee="Shin", kneeTurn="Shin", hipBend="Leg",
           hipSide="Leg", ankle="Foot", foot="Foot")


def _old_ankle(stage, cap):
    """Reproduce the ankle measurement used by the original score."""
    rest = stage.sk.neutral_joints.numpy().astype(float)
    flat = between(rest[stage.names.index(cap+"ToeBase")]-rest[stage.names.index(cap+"Foot")], np.array([0., -1., 0.]))
    foot = stage.joint(cap+"Foot")
    return float(flat)-between(stage.joint(cap+"ToeBase")-foot, foot-stage.joint(cap+"Shin"))


def angles(stage):
    """Degrees of every region in every frame, as people call them. (region, side) to track."""
    import motion_keys_solve as solver
    from motion_biomechanics import _direction, neck_bends
    from motion_edit import wound
    names, turned, xyz, result = stage.names, stage.turned, stage.xyz, {}
    rest = stage.sk.neutral_joints.numpy().astype(float)
    relaxed = stage.sk.relaxed_hands_rest_pose.numpy().astype(float)
    hips, chest = stage.turn("Hips"), stage.turn("Chest")
    for side in ("left", "right"):
        cap, sign = side.capitalize(), 1. if side == "left" else -1.
        at = {part: xyz[:, names.index(cap+part)] for part in ("Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot")}
        _, _, lower, hand = solver.SIDES[side]["arm"]
        arm = at["Hand"]-at["ForeArm"]
        now = np.einsum("nji,nj->ni", turned[:, hand], arm)
        straight = relaxed[hand].T @ (rest[hand]-rest[lower])
        # Bent to the palm in the plane of the palm's normal, to the side out of that plane, so that one does not swell the other.
        result["wrist", side] = np.degrees(np.arctan2(now[:, 1], sign*now[:, 0])-np.arctan2(straight[1], sign*straight[0]))
        result["wristSide", side] = np.degrees(np.arctan2(straight[2], np.hypot(*straight[:2]))-np.arctan2(now[:, 2], np.hypot(now[:, 0], now[:, 1])))
        if stage.local is not None:
            along = lambda bone, end: (lambda v: v/np.linalg.norm(v))(rest[names.index(cap+end)]-rest[int(stage.sk.joint_parents[names.index(cap+end)])])  # noqa: B023,E731
            roll = lambda bone, end: np.degrees(wound(stage.local[:, names.index(cap+bone)], along(bone, end)))  # noqa: B023,E731
            whole = lambda v: v-360*np.round(np.median(v)/360)  # noqa: E731
            result["forearm", side] = whole(roll("ForeArm", "Hand")+roll("Hand", "Hand"))
            result["foot", side] = whole(roll("Foot", "Foot"))
            result["kneeTurn", side] = sign*whole(roll("Shin", "Foot"))
        result["elbow", side] = _direction(at["ForeArm"]-at["Arm"], arm)
        result["knee", side] = _direction(at["Shin"]-at["Leg"], at["Foot"]-at["Shin"])
        up = np.einsum("nji,nj->ni", chest, at["ForeArm"]-at["Arm"])
        up /= np.maximum(norm(up), 1e-9)[:, None]
        result["shoulderUp", side] = np.degrees(np.arccos(np.clip(-up[:, 1], -1, 1)))
        # An arm that points up has no side any more.
        level = np.hypot(up[:, 0], up[:, 2])
        result["shoulderBack", side] = np.where(up[:, 1] < .5, np.degrees(np.arcsin(np.clip(-up[:, 2], 0, 1))), 0.)*(level > .2)
        result["shoulderAcross", side] = np.where(up[:, 1] < .7, np.degrees(np.arcsin(np.clip(-sign*up[:, 0], 0, 1))), 0.)
        thigh = np.einsum("nji,nj->ni", hips, at["Shin"]-at["Leg"])
        thigh /= np.maximum(norm(thigh), 1e-9)[:, None]
        result["hipBend", side] = np.degrees(np.arctan2(thigh[:, 2], -thigh[:, 1]))
        result["hipBend", side] = np.where(result["hipBend", side] < -100, result["hipBend", side]+360, result["hipBend", side])
        result["hipSide", side] = np.degrees(np.arcsin(np.clip(sign*thigh[:, 0], -1, 1)))
        if motion_rules.rule() >= 4:
            result["ankle", side] = solver.bent_up(np.einsum("nji,nj->ni", stage.turn(cap+"Foot"), at["Foot"]-at["Shin"]))
        else:
            result["ankle", side] = _old_ankle(stage, cap)
    neck = _tilt(np.einsum("nji,njk->nik", chest, stage.turn("Head")) @ (relaxed[4] @ relaxed[5] @ relaxed[6]).T)
    back = _tilt(np.einsum("nji,njk->nik", hips, chest))
    result.update({(name, ""): track for name, track in zip(("neckTurn", "neckNod", "neckTilt", "spineTurn", "spineBend", "spineSide"), (*neck, *back))})
    if motion_rules.rule() >= JOINTS["neckBend"]["since"]:
        def local(joint):
            index = names.index(joint)
            if stage.local is not None:
                return stage.local[:, index]
            return turned[:, int(stage.sk.joint_parents[index])].transpose(0, 2, 1) @ turned[:, index]
        for joint, bend in neck_bends(local, names, rest):
            result["neckBend", joint] = bend
    return result


def _tilt(turned):
    """How far something on top is turned to the left, bent forward and bent to the left, in degrees. Straight up is no pole of these."""
    up = turned[:, :, 1]
    bend, side = np.degrees(np.arctan2(up[:, 2], up[:, 1])), np.degrees(np.arctan2(up[:, 0], np.hypot(up[:, 1], up[:, 2])))
    # Lean it back upright the short way, and what is left is the turn.
    axis = np.stack((up[:, 2], np.zeros(len(up)), -up[:, 0]), axis=1)
    size = np.maximum(norm(axis), 1e-9)
    upright = Rotation.from_rotvec(-axis/size[:, None]*np.arctan2(size, up[:, 1])[:, None]).as_matrix() @ turned
    return np.degrees(np.arctan2(upright[:, 0, 2], upright[:, 2, 2])), bend, side


def _plane(stage, key, side, f):
    """The way to look along so that the bend of this joint lies in the picture."""
    chains = {"Hand": ("ForeArm", "Hand", "HandMiddle1"), "ForeArm": ("Arm", "ForeArm", "Hand"), "Arm": ("ForeArm", "Arm", None), "Shin": ("Leg", "Shin", "Foot"),
              "Leg": ("Shin", "Leg", None), "Foot": ("Shin", "Foot", "ToeBase")}
    if key not in _AT:
        return stage.turn("Chest")[f][:, 1 if key.endswith("Turn") else 0 if key.endswith(("Nod", "Bend")) else 2]
    cap, (a, b, c) = side.capitalize(), chains[_AT[key]]
    one = stage.joint(cap+a)[f]-stage.joint(cap+b)[f]
    other = stage.joint(cap+c)[f]-stage.joint(cap+b)[f] if c else stage.joint("Chest")[f]-stage.joint("Hips")[f]
    if key == "wristSide":
        return stage.palms[side][1][f]
    way = np.cross(one, other)
    return way if np.linalg.norm(way) > 1e-3 else None


def joints(scene, request, tracks=None, *, window=None):
    """Where a joint goes farther than people can, or stays where nobody keeps it."""
    stage, found = scene.stage, []
    for (key, side), track in (angles(stage) if tracks is None else tracks).items():
        if JOINTS[key].get("since", 1) > motion_rules.rule():
            continue
        easy, limit = JOINTS[key]["easy"], JOINTS[key]["limit"]
        beyond = np.maximum(limit[0]-track, track-limit[1])
        strained = np.maximum(easy[0]-track, track-easy[1])
        warnings = []
        for mask, over, severity, least in ((beyond > BEYOND.warning.beyond, beyond, "warning", BEYOND.warning.frames), (strained > 0, strained, "note", BEYOND.note.frames)):
            for a, b in runs(mask, least, 2):
                duration = b-a
                if window:
                    a, b = max(a, window[0]), min(b, window[1])
                    if a >= b or not mask[a:b].any():
                        continue
                if severity == "warning":
                    warnings.append((a, b))
                elif any(lo < b and a < hi for lo, hi in warnings):
                    continue
                f = a+int(over[a:b].argmax())
                local = key == "neckBend"
                name = side if local else f"{side} {_NAMES[key]}".strip()
                hard = severity == "warning" and over[f] > BEYOND.error.beyond and duration >= BEYOND.error.frames
                grade = "error" if hard else severity
                text = (f"The {name} is {JOINTS[key]['low' if track[f] < 0 else 'high']} by {abs(track[f]):.0f} degrees at frame {f} "+
                        (f"(frames {a} to {b-1}), people reach about {abs(limit[1] if track[f] > limit[1] else limit[0])}." if severity == "warning" else
                         f"and stays beyond {abs(easy[1] if track[f] > easy[1] else easy[0])} for {duration/FPS:.1f} s. That is a strain."))
                if local:
                    text = f"{name} bends {track[f]:.0f} degrees relative to its parent at frame {f} (frames {a} to {b-1}). The reference limit is {limit[1]} degrees."

                def advice(at, where, track=track, key=key, side=side):   # an edit can add frames where the joint goes the other way
                    pointed = key == "ankle" and track[at] < 0 and motion_rules.rule() >= 4
                    return _FIXES["anklePointed" if pointed else key].format(side=side, where=where, closer="farther from" if track[at] > 90 else "nearer to")
                joint = side.capitalize()+_AT[key] if key in _AT else "Head" if key.startswith("neck") else "Spine2"
                spot = stage.joint(side if local else joint)[f]
                found.append(find("joint_"+key, grade, (a, b), f, text, advice(f, request.where(f)), value=track[f], expected=list(limit if severity == "warning" else easy),
                                  part=f"{side}-{_NAMES[key]}" if side and not local else name, at=spot, weight=1+over[f]/25+(b-a)/120, wide=.9,
                                  across=_plane(stage, key, side, f), mask=mask))
                found[-1]["_"]["advice"] = advice
    return found


# ---------------------------------------------------------------- 4: flow

_TOLD = {"single_frame_pop", "pose_jump", *(kind for kind, row in FINDINGS.items() if "severity" in row)}
_TRY = dict(moves_in_lockstep="Let the hips lead by 2 to 4 frames, then chest, then arms: move the pelvis key earlier, or offsets [{part: spine, frames: 2}, {part: head, frames: 3}].",
            dead_hold="Set layers.breath and layers.settle, and give the pelvis a shift of 1 to 2 cm during the hold.",
            single_frame_pop="Look at the poses on both sides of it: a key too much, or an elbow or knee that flips (write the same swivelDegrees in both).",
            pose_jump="Give the way between the two poses around it more frames, or one pose half way.",
            limb_snap="Keep 10 to 15 degrees of bend: bring the target 2 cm nearer or lower the pelvis.",
            constant_speed_move="Leave ease linear out there, or add a pose near the end so that it slows into its place.",
            ruler_straight_path="Add one pose half way with the hand 2 to 4 cm off the line.",
            mirrored_arms="Let one hand lead by 3 to 5 frames and give the elbows different heights.")
_WORDS = dict(moves_in_lockstep="{n} joints start, peak and arrive within {value:.0f} ms of each other. It reads as one pose turning into the next.",
              mirrored_arms="Both arms do the same thing at the same time ({value:.0%} of the movement).")


def flow(scene, request):
    """Pops, frozen parts, moves in lockstep, twins and robot stops, from the checks for body mechanics and two for key poses."""
    import motion_craft
    b, stage, found = scene.craft, scene.stage, []
    if motion_rules.rule() >= FINDINGS["idle_arm"].since and request.known and "base" not in stage.args:
        found += _idle_arms(scene, request)
    if b is None or b.n < 12:
        return found
    _, notes, _ = motion_craft._general(b, 0, b.n, (), None)
    spots = {"arm": "Hand", "leg": "Foot"}
    both = [(t["start"], t["end"]) for t in scene.touches]
    holds = [(a, c) for _, _, a, c, _ in stage.holds()]
    blows = motion_hits.rows(dict(poses=request.poses))
    for note in notes:
        kind = note["kind"]
        if kind not in _TOLD:
            continue                                   # Joints, legs and balance have checks of their own here.
        a, c = note["frames"]
        part = (note.get("parts") or [""])[0]
        if (kind == "pose_jump" or kind == "single_frame_pop" and note["value"] < FINDINGS["single_frame_pop"].inBlow) and part.endswith("arm") and any(
                a < h["frame"]+h["pause"]+3 and c > h["frame"]-3 for h in blows):
            continue                                   # A blow that was asked for ends in one frame, and the wrist swings about a palm that turns so fast.
        busy = sum(max(0, min(c, e)-max(a, s)) for s, e in both+holds) > .4*(c-a)
        if kind in ("mirrored_arms", "constant_speed_move", "ruler_straight_path") and busy:
            continue                                   # What a hand holds or stands on gives it its way.
        f = min(stage.n-1, (a+c)//2)
        severity, limits = FINDINGS[kind].get("severity", "error"), FINDINGS["single_frame_pop"]
        if kind in ("single_frame_pop", "pose_jump") and note["value"] < (limits.errorLeg if part.endswith("leg") else limits.error):
            severity = "warning" if note["value"] > limits.warning else "note"      # A heel strike turns a knee by 9 degrees and back.
        side, _, limb = part.partition("-")
        joint = side.capitalize()+spots[limb] if limb in spots else dict(head="Head", torso="Chest").get(part, "Hips")
        words = _WORDS.get(kind, note["why"]).format(n="Many", value=note["value"]) if kind in _WORDS else note["why"]
        if kind in ("single_frame_pop", "pose_jump"):
            words = f"The {part.replace('-', ' ')} {'flicks out and back' if kind == 'single_frame_pop' else 'jumps'} by {note['value']:.0f} degrees in one frame at {a+1}."
        elif kind != "stop_and_go":
            words += f" Frames {a} to {c-1}."
        found.append(find(kind, severity, (a, c), a+1 if "pop" in kind or "jump" in kind else f, words, _TRY.get(kind, note["try"]), value=note["value"], unit=note["unit"],
                          part=part or None, at=stage.joint(joint)[f], weight=.6+note["_rank"]/12, wide=1.8))
    leaps = _leaps(scene, request, blows)
    # A hand that is somewhere else in the next frame says it better than the joint that took it there.
    found = [row for row in found if row["kind"] != "pose_jump" or not any(
        leap["part"] in (row.get("part"), str(row.get("part")).replace("arm", "hand").replace("leg", "foot")) and row["frames"][0] < leap["frames"][1]+2 and leap["frames"][0] < row["frames"][1]+2 for leap in leaps)]
    return leaps+found+_spinning(stage, blows, found)+_frozen(scene, request)+_folded(scene, request)+_one_frame(scene, request)


def _body_contacts(stage):
    """A declared reach is purposeful. Task checks separately test whether it reached the body."""
    if motion_rules.rule() < 26:
        return ()
    return (stage.args or {}).get("taskChecks", {}).get("bodyTouches", ())


def _body_windows(stage, side):
    return [(r["startFrame"], r["endFrame"]) for r in _body_contacts(stage) if r["joint"] == side+"-hand"]


def _idle_arms(scene, request):
    """Measure a free wrist against gravity, outside steps, seats, flights and hand supports."""
    import motion_alive
    stage, found = scene.stage, []
    standing = ~scene.carried()[1] & (np.minimum.reduce([foot["gap"].min(axis=1) for foot in scene.feet().values()]) < .04*stage.size)
    standing &= stage.root[:, 1]-stage.ground > .25*stage.size
    for a, b, support in _between(request.poses, stage.n):
        if any("-hand@" in part for part in support):
            standing[a:b] = False
    for a, b in zip(request.poses, request.poses[1:]):
        if a.get("move") in ("walk", "run"):
            standing[a["frame"]:b["frame"]] = False
    for row in stage.args.get("ballistic", ()):
        standing[row["startFrame"]:row["endFrame"]+1] = False
    for side in ("left", "right"):
        cap = side.capitalize()
        wrist = stage.joint(cap+"Hand")
        angle = between(wrist-stage.joint(cap+"Arm"), np.array([0., -1., 0.]))
        idle = motion_alive.idle_arm(stage.args, side, stage.n) == 1.
        for touch in scene.touches:
            if touch["side"] == side:
                idle[touch["start"]:touch["end"]] = False
        for start, end in _body_windows(stage, side):
            idle[start:end] = False
        for a, b in runs(idle & standing & (angle > FINDINGS["idle_arm"].warning)):
            f = a+int(angle[a:b].argmax())
            found.append(find("idle_arm", "warning", (a, b), f,
                              f"The idle {side} arm points {angle[f]:.0f} degrees away from straight down at frame {f}, so try resting the palm on the thigh.",
                              f"Set {side}Hand.position below the shoulder or on the thigh {request.where(f)}.",
                              value=angle[f], part=side+"-arm", at=wrist[f], wide=1.5))
    return found


def _alone(stage, bone, end, trunk):
    """Degrees that a bone turns about itself from each frame to the next, against the trunk, as far as the bone after it does not come along. In a throw the
    forearm swings with the upper arm, and a hand that is turned goes with the forearm: nothing of that is left here."""
    tip, rest = stage.names.index(end), stage.sk.neutral_joints.numpy().astype(float)
    along = rest[tip]-rest[stage.sk.joint_parents.tolist()[tip]]
    along /= np.linalg.norm(along)
    against = lambda a, b: np.einsum("nji,njk->nik", a, b)  # noqa: E731

    def about(turns):
        q = Rotation.from_matrix(turns).as_quat()
        return (np.degrees(2*np.arctan2(q[:, :3] @ along, q[:, 3]))+180) % 360-180
    own, bend = against(stage.turn(trunk), stage.turn(bone)), against(stage.turn(bone), stage.turn(end))
    step = against(own[:-1], own[1:])
    turned, carried = about(step), about(step @ bend[1:] @ bend[:-1].swapaxes(1, 2))
    way = np.sign(turned)
    return way*np.clip(way*(turned-carried), 0., np.abs(turned))


def _spinning(stage, blows, told):
    """A bone that turns about itself and back, alone. Its joints stay where they are, so whatever compares places sees nothing, and a skin flickers."""
    limits, found = FINDINGS["bone_spins"], []
    if motion_rules.rule() < limits.since or stage.local is None:
        return found
    for side in ("left", "right"):
        for words, bone, next_, end, part, trunk in (("upper arm", "Arm", "forearm", "ForeArm", "arm", "Chest"), ("forearm", "ForeArm", "hand", "Hand", "arm", "Chest"),
                                                     ("thigh", "Leg", "shin", "Shin", "leg", "Hips"), ("shin", "Shin", "foot", "Foot", "leg", "Hips")):
            cap = side.capitalize()
            turned = _alone(stage, cap+bone, cap+end, trunk)          # turned[f] is from frame f to f+1
            # What is told already is not told twice, and does not hide the frames around it.
            for a, b in [(int(h["frame"])-3, int(h["frame"]+h["pause"])+3) for h in blows]+[
                    (row["frames"][0]-1, row["frames"][1]+1) for row in told if row["kind"] in ("single_frame_pop", "pose_jump") and row.get("part") == f"{side}-{part}"]:
                turned[max(0, a):max(0, b)] = 0.
            for a, b in runs(np.abs(turned) > limits.warning, 1, limits.window):
                way, count = turned[a:b], int((np.abs(turned[a:b]) > limits.warning).sum())
                if way.max() < limits.warning or way.min() > -limits.warning:
                    continue                                       # It goes on in one direction.
                f = a+int(np.abs(way).argmax())
                key = side+("Hand" if part == "arm" else "Foot")
                found.append(find("bone_spins", "error" if abs(turned[f]) > limits.error or count >= limits.frames else "warning", (a, b+1), f+1,
                                  f"The {side} {words} turns about itself by {abs(turned[f]):.0f} degrees from frame {f} to {f+1} and back again, {count} times over {limits.warning} degrees in frames {a} to {b}. "
                                  f"The {next_} does not come along, so every joint stays in its place and only a skin shows it.",
                                  f"Write the same {key}.swivelDegrees in the poses around it. In a copied or generated clip key {key} over these frames with the clip as base.",
                                  value=abs(turned[f]), part=f"{side}-{part}", at=stage.joint(cap+end)[f], weight=1.+abs(turned[f])/45, wide=1.))
    return found


# Metres in one frame, for a body of the reference size: one frame or two out of calm, which is less than this share of it in the two frames on each side.
# Then the same for a dash from rest to rest in so few frames. A blow, a kick or a somersault runs up to its peak or runs out after it, a hand on its way
# to a thing takes 8 to 20 frames.
JUMP, CALM, DASH, RUSHED, STILL = (FINDINGS["pose_jump"][k] for k in ("error", "calm", "dash", "rushed", "still"))


def _leaps(scene, request, blows):
    """A hand, a foot or the head that is somewhere else after one frame, or after a few of them, and was calm before and after. Nobody is that fast, and
    it looks like a cut. Seen in the room, and a single frame also against the hips, because a car takes everybody along. A rush of some frames against
    the hips is what the arms of a runner do."""
    stage, found = scene.stage, []
    hips = stage.joint("Hips")
    for part, joint, field in (("left-hand", "LeftHand", "leftHand"), ("right-hand", "RightHand", "rightHand"), ("left-foot", "LeftFoot", "leftFoot"),
                               ("right-foot", "RightFoot", "rightFoot"), ("head", "Head", "head")):
        track = stage.joint(joint)
        room = np.linalg.norm(np.diff(track, axis=0), axis=1)
        spans = []
        for steps, longest in ((room, RUSHED), (np.linalg.norm(np.diff(track-hips, axis=0), axis=1), 1)):
            spans += [(a, b, steps) for a, b in _bursts(steps, stage.size, longest) if room[a:b].max() > JUMP*stage.size and not any(a < end and first < b for first, end, _ in spans)]
        for a, b, steps in sorted(spans, key=lambda span: span[0]):
            if any((h["pause"] or h["part"] in (part, None) and part != "head") and a-3 < h["frame"]+h["pause"] and h["frame"] < b+3 for h in blows):
                continue                                   # A blow that was asked for ends in one frame, and out of its pause the whole body goes on at once.
            found.append(_leap(stage, request, part, field, track, steps, a, b))
    return found


def _sudden(steps, k, many, size):
    """Is each of these one or two steps more than a jump, and far more than the two on each side?"""
    least, around = steps[k:k+many].min(), np.r_[steps[max(0, k-2):k], steps[k+many:k+many+2]]
    return least > JUMP*size and len(around) >= 2 and around.max() < CALM*least


def _bursts(steps, size, longest):
    """(first, end) of the steps that are far more than those around them. steps[k] is the way from frame k to k+1."""
    spans = []
    for k in np.flatnonzero(steps > JUMP*size):
        if spans and k < spans[-1][1]:
            continue
        jump = next((many for many in (1, 2) if k+many <= len(steps) and _sudden(steps, k, many, size)), 0)
        if jump:
            spans.append((int(k), int(k)+jump))
            continue
        still, a, b = STILL*steps[k], int(k), int(k)+1
        if steps[k] < DASH*size or steps[k] < steps[max(0, k-longest):k+longest+1].max():
            continue                                       # Its neighbour is the peak.
        while a > 0 and steps[a-1] >= still:
            a -= 1
        while b < len(steps) and steps[b] >= still:
            b += 1
        if b-a <= longest and a >= (spans[-1][1] if spans else 0) and a >= 3 and b <= len(steps)-3 and max(steps[a-3:a].max(), steps[b:b+3].max()) < still:
            spans.append((a, b))
    return spans


def _leap(stage, request, part, field, track, steps, a, b):
    """The finding for one of them, with the two poses or the two contacts that lie too near to each other."""
    metres, name = float(np.linalg.norm(track[b]-track[a])), part.replace("-", " ")
    need, many = max(4, math.ceil(metres/.04)), "one frame" if b-a == 1 else f"{b-a} frames"
    written = [row["frame"] for row in request.poses if request.known and "position" in (row.get(field) or {})]
    before, after = max((f for f in written if f <= a+1 and f < b), default=None), min((f for f in written if f >= b-1 and f > a), default=None)
    held = [(c["startFrame"], c["endFrame"]) for c in stage.contacts if c["joint"] == part]
    left, taken = max((end for _, end in held if end <= a+1), default=None), min((start for start, _ in held if start >= b-1), default=None)
    if before is not None and after is not None and 0 < after-before < need:
        fix = f"{field} is written at frames {before} and {after}, {100*metres:.0f} cm apart. Put at least {need} frames between them, or leave one of them out."
    else:
        fix = f"Put at least {need} frames between the two places, or one more pose half way."
    if left is not None and taken is not None and taken-left < 24:
        fix += f" The contact before ends at frame {left} and the next one begins at {taken}: end the first earlier or begin the next later."
    calm = float(np.r_[steps[max(0, a-2):a], steps[b:b+2]].max())
    return find("pose_jump", "error", (a, b+1), a+1, f"The {name} travels {100*metres:.0f} cm in {many}, from frame {a} to {b} ({steps[a:b].max()*FPS:.1f} m/s), and at most {100*calm:.0f} cm in a frame "
                "before and after. It looks like a cut.", fix, value=100*metres, expected=[0, round(100*JUMP*stage.size)], part=part, at=track[b], weight=1.4+metres, wide=1.8)



_PARTS = dict(head=("Head", "Neck1"), torso=("Spine1", "Spine2", "Chest"))
_PARTS.update({f"{side}-arm": (side.capitalize()+"Arm", side.capitalize()+"ForeArm") for side in ("left", "right")})


def _pace(stage):
    """Degrees per second of each part against the part that carries it, smoothed over three frames."""
    from motion_craft import _spin
    rows = {}
    for part, names in {**_PARTS, "legs": ("LeftLeg", "RightLeg", "LeftShin", "RightShin"), "body": ("Hips",)}.items():
        turn = _spin(stage.local[:, [stage.names.index(name) for name in names]])*FPS
        pace = np.sqrt((turn**2).mean(axis=1))
        rows[part] = np.convolve(np.pad(pace, 1, mode="edge"), np.ones(3)/3, "valid")
    return rows


def _frozen(scene, request):
    """A part that stands still like wood while the rest of the body works."""
    stage, found = scene.stage, []
    if stage.local is None or stage.n < 45:
        return found
    pace = _pace(stage)
    for part in ("head", "torso", "left-arm", "right-arm"):
        rest = np.max([track for name, track in pace.items() if name != part], axis=0)
        busy = np.zeros(stage.n-1, bool)
        if part.endswith("arm"):
            side = part.split("-")[0]
            for a, b in [(t["start"], t["end"]) for t in scene.touches if t["side"] == side]+[(a, b) for _, joint, a, b, _ in stage.holds() if joint == side+"-hand"]:
                busy[a:b] = True
            for a, b in _body_windows(stage, side):
                busy[a:b] = True
        for a, b in runs((pace[part] < 2.) & ~busy, FINDINGS["frozen_part"].note, 1):
            if np.median(rest[a:b]) < 25 or (rest[a:b] > 40).mean() < .35:
                continue
            f = (a+b)//2
            words = part.replace("-", " ")
            fix = dict(head="Give the head something to look at: head.lookAt on the next thing 6 to 10 frames before the hand goes there, and layers.breath.",
                       torso="Let the trunk take part: spine.leanDegrees and twistDegrees 5 to 12 in the poses there, 2 to 4 frames after the pelvis.").get(
                part, f"Let the {words} hang and live: {_hangs(part, stage)} Only a hand that does something gets a target, in front of the body.")
            found.append(find("frozen_part", "warning" if b-a >= FINDINGS["frozen_part"].warning else "note", (a, b+1), f,
                              f"The {words} stays stiff for {(b-a)/FPS:.1f} s (frames {a} to {b}) while the rest of the body moves.", fix, value=(b-a)/FPS, part=part,
                              at=stage.joint(dict(head="Head", torso="Chest").get(part, part.split("-")[0].capitalize()+"ForeArm"))[f], weight=.8+(b-a)/90, wide=1.8))
    return found


def _hangs(part, stage):
    """How a request lets an arm hang. A target in the space of the pelvis is the second choice, because nothing in it lives."""
    side = part.split("-")[0]
    return (f"{side}Hand {{\"relax\": true}} in the poses there with layers.alive about 0.6, or move=walk, which swings free arms. "
            f"A palm that hangs is at {say(np.array([.22 if side == 'left' else -.22, -.2, .1])*stage.size)} in space pelvis.")


_FOLD_GAP = 6


def _fold_windows(stage, side):
    """Keep a brief, verified body contact from being joined across as a gap between idle poses."""
    if motion_rules.rule() < 34:
        return _body_windows(stage, side), []
    sustained, short = [], []
    for row in _body_contacts(stage):
        if row["joint"] != side+"-hand":
            continue
        a, b = row["startFrame"], row["endFrame"]
        if b-a > _FOLD_GAP:
            sustained.append((a, b))
        elif 0 <= a < b <= stage.n:
            short.append(row)
    if not short:
        return sustained, []
    from motion_body_touch import checks
    # The palm and digit goals for one target must both pass if both were requested.
    verified = {}
    for row in checks(stage, short):
        key = row["part"], row["startFrame"], row["endFrame"]
        verified[key] = verified.get(key, True) and row["passed"] is True
    return sustained, sorted({(a, b) for (_, a, b), ok in verified.items() if ok})


def _fold_runs(mask, breaks):
    """Judge both sides of every brief contact, with no grace period on either side."""
    start = 0
    for a, b in [*breaks, (len(mask), len(mask))]:
        for x, y in runs(mask[start:a], FINDINGS["arm_behind"].warning, _FOLD_GAP):
            yield start+x, start+y
        start = max(start, b)


def _folded(scene, request):
    """A free arm that stays bent behind the trunk, the hand at the hip: what a target beside the pelvis makes of an arm that was only meant to hang."""
    stage, found, masks, ahead = scene.stage, [], {}, {}
    if stage.local is None or stage.n < 30 or "tempo" in (stage.args or ()):
        return found                                           # In a dance every arm is placed for its look.
    hips, chest, size = stage.turn("Hips"), stage.turn("Chest"), stage.size
    sustained, brief = {}, {}
    for side in ("left", "right"):
        cap = side.capitalize()
        top, elbow, wrist = (stage.joint(cap+name) for name in ("Arm", "ForeArm", "Hand"))
        hand = np.einsum("nji,nj->ni", hips, scene.hands[side]["palm"]-stage.joint("Hips"))/size
        back = np.einsum("nji,nj->ni", chest, elbow-stage.joint("Chest"))/size
        # With the elbow out to the side it is a hand on the hip, and that is a gesture, like a fist beside it. Higher or farther ahead the hand is doing something.
        masks[side] = (scene.hands[side]["curl"] < FIST) & (between(elbow-top, wrist-elbow) > 50) & (back[:, 2] < -.10) & (np.abs(back[:, 0]) < .32) & (hand[:, 2] < .15) & (np.abs(hand[:, 1]) < .25)
        ahead[side] = hand[:, 2]
        for t in scene.touches:
            if t["side"] == side:
                masks[side][max(0, t["start"]-10):t["end"]+10] = False
        for _, joint, a, b, _ in stage.holds():
            if joint == side+"-hand":
                masks[side][a:b] = False
        sustained[side], brief[side] = _fold_windows(stage, side)
        for a, b in sustained[side]+brief[side]:
            masks[side][a:b] = False
    turn = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", chest[:-1], chest[1:])-1)/2, -1., 1.)))*FPS
    for side, other in (("left", "right"), ("right", "left")):
        takes = [t["start"] for t in scene.touches if t["side"] == side]+[a for _, joint, a, _, _ in stage.holds() if joint == side+"-hand"]
        takes.extend(a for a, _ in sustained[side])
        for a, b in _fold_runs(masks[side], brief[side]):
            if turn[max(0, a-12):b].max() > 250 or any(b-4 <= f <= b+15 for f in takes):
                continue                                       # It balances a throw or a blow, or it is on its way to something behind the body.
            if masks[other][a:b].mean() > .5 or np.median(ahead[side][a:b]) > .04:
                continue                                       # Both hands behind the back are meant, and a hand kept ready in front of the hip looks like it.
            back = np.einsum("nji,nj->ni", chest[a:b], stage.joint(side.capitalize()+"ForeArm")[a:b]-stage.joint("Chest")[a:b])[:, 2]
            f = a+int(np.where(masks[side][a:b], back, np.inf).argmin())
            found.append(find("arm_behind", "warning", (a, b), f, f"The {side} arm has nothing to do and stays bent behind the trunk for {(b-a)/FPS:.1f} s (frames {a} to {b-1}), like a hand on the hip.",
                              f"Let it hang: {_hangs(side+'-arm', stage)}", value=(b-a)/FPS, part=side+"-arm",
                              at=stage.joint(side.capitalize()+"ForeArm")[f], weight=.9+(b-a)/90, wide=1.6, mask=masks[side]))
    return found


def _one_frame(scene, request):
    """Everything starts or stops in the same frame."""
    stage, found = scene.stage, []
    if stage.local is None or stage.n < 30:
        return found
    pace = np.stack([track for track in _pace(stage).values()])
    fast = pace > np.maximum(30., .3*pace.max(axis=1, keepdims=True))
    for name, before, after in (("starts", 3, 1), ("stops", 1, 3)):
        hits = np.zeros(stage.n-1, int)
        for row, on in zip(pace, fast):
            for a, b in runs(on, 5):
                k = a if name == "starts" else b
                quiet = row[max(0, a-4):a] if name == "starts" else row[b:b+4]
                if len(quiet) >= 3 and quiet.max() < .25*row[a:b].max():
                    hits[min(stage.n-2, k)] += 1
        for f in np.flatnonzero(hits >= FINDINGS["all_at_once"].warning):
            found.append(find("all_at_once", "warning", (max(0, f-before), f+after), f, f"{hits[f]} of 6 body parts {'start' if name == 'starts' else 'stop'} in frame {f}.",
                              "Spread it over 3 to 8 frames: eyes and head first, then pelvis, chest and hands; or offsets for spine, head and arms.", value=int(hits[f]),
                              at=stage.joint("Chest")[f], weight=1., wide=1.9))
    return found


# ---------------------------------------------------------------- eyes

def eyes(scene, request):
    """People look at what they are about to take, before the hand is there."""
    stage, found, seen = scene.stage, [], set()
    head = stage.joint("Head")+stage.turn("Head") @ np.array([0., .055, .076])*stage.size
    front = stage.turn("Head")[:, :, 2]
    for touch in scene.touches:
        a, side = touch["start"], touch["side"]
        if a < 12 or touch["thing"] in seen:
            seen.add(touch["thing"])
            continue
        seen.add(touch["thing"])
        spot = scene.hands[side]["palm"][a]
        if norm(scene.hands[side]["palm"][a-10]-spot) < .1*stage.size:
            continue                                   # The hand was there already.
        lo = max(0, a-36)
        off = between(spot-head[lo:a], front[lo:a])
        least = float(off.min())
        if least > FINDINGS["never_looks"].note:
            f = max(0, a-6)
            found.append(find("never_looks", "warning" if least > FINDINGS["never_looks"].warning else "note", (lo, a+1), f,
                              f"The eyes never go to {touch['solid'].name} before the {side} hand takes it at frame {a}: the head points {least:.0f} degrees past it at best.",
                              f"head.lookAt {say(spot)} in a pose at frame {max(0, a-17)}: the eyes are there about 17 frames before the hand and leave again before it is done.", value=least,
                              part="head", at=head[f], weight=.9+least/120, wide=1.6, edit=(max(0, a-17), "head", "lookAt", spot)))
        elif (first := lo+int(np.argmax(off < max(30., least+5)))) > a-FINDINGS["looks_late"].note and least < off[0]-15:
            found.append(find("looks_late", "note", (first, a+1), first,
                              f"The eyes reach {touch['solid'].name} at frame {first}, only {(a-first)/FPS:.1f} s before the hand does. People look 10 to 20 frames ahead of the hand.",
                              f"Move head.lookAt {say(spot)} to frame {max(0, a-17)}.", value=(a-first)/FPS, part="head", at=head[first], weight=.7, wide=1.6,
                              edit=(max(0, a-17), "head", "lookAt", spot)))
    return found


# ---------------------------------------------------------------- all together

KNOWN = {}                                     # the last answer: a receipt asks for the same take again


def judge(stage, *, overlaps=None, before=None, window=None):
    """The scene, every finding, worst first, and the findings by the rules of engines up to 2.1.0, which `score` goes by. overlaps are the rows of
    motion_readback.clearance if the caller has them, before is the stage of a clip that was edited."""
    body = _body_contacts(stage)
    skin = None
    if motion_rules.rule() >= 34 and any(0 < r["endFrame"]-r["startFrame"] <= _FOLD_GAP for r in body):
        import motion_skin
        skin = motion_skin.can(stage.sk, stage.tracks) and stage.names == motion_skin.body()["names"]
    key = hashlib.sha256(json.dumps([stage.obstacles, stage.objects, stage.poses, stage.contacts, stage.size, stage.ground, stage.measured, overlaps is None, motion_rules.rule(), window,
                                    bool(stage.args and stage.args.get("poses")), "base" in (stage.args or {}), (stage.args or {}).get("ballistic"),
                                    {name: np.asarray(home).tolist() for name, home in stage.homes.items()},
                                    sorted(stage.partners), bool((stage.args or {}).get("partners")), body, skin],
                                    sort_keys=True, default=str).encode())
    for track in (stage.turned, stage.xyz, *(part for pair in stage.moving.values() for part in pair),
                  *(part for pair in stage.palms.values() for part in pair), *((before.turned, before.xyz) if before else ())):
        key.update(np.ascontiguousarray(track).tobytes())
    found = KNOWN.get(key.digest())
    if found is None:
        found = _judge(stage, overlaps, before, window)
        KNOWN.clear()
        KNOWN[key.digest()] = found
    return found


def _judge(stage, overlaps, before, window=None, *, baseline=False):
    scene, request = Scene(stage), Request(stage)
    if overlaps is None:
        overlaps = measure(stage, window)
    scene.air = margins(scene, window)
    beside = [*shaves(scene, request, scene.air), *self_clipping(scene, request, None if before is None else (before.turned, before.xyz/before.size), window), *grips(scene, request), *nameless(scene, request),
              *parts(scene, request), *effort(scene, request), *support(scene, request, window), *joints(scene, request, window=window), *flow(scene, request), *eyes(scene, request)]
    old = [[], []] if before is None else _judge(before, None, None, window, baseline=True)[1:]
    now = [*clearance(scene, request, overlaps), *(row for row in beside if not row["_"].get("legacy"))]
    if motion_rules.rule() == motion_rules.OLD:
        now = then = settled(now, old[1], window)
    else:
        # The original score predates the separate observation about friction.
        original_grip = (row["_"]["originalPress"] if row["kind"] == "slide_friction" else row for row in beside)
        first = [row for row in original_grip if since(row["kind"]) <= motion_rules.OLD and "new" not in row["_"]]
        # Match every interval of the base, including repeats omitted from its short report.
        now += feet(scene, request)
        if motion_rules.rule() >= 6:
            now += carried(scene, window)
        if motion_rules.rule() >= 10 and not baseline and stage.objects:
            import motion_prop_support
            scene.prop_support = motion_prop_support.report(stage, window=window)
        if not baseline or motion_rules.rule() < 5:
            now = settled(now, old[0], window)
        original = clearance(scene, request, lenient(stage, overlaps, window))
        replace_ankles = motion_rules.rule() >= 4
        restore_arms = bool(_body_contacts(stage)) and scene.craft is not None and scene.craft.n >= 12
        with motion_rules.by(motion_rules.OLD):
            if restore_arms:
                # A contact declaration can change the guidance and scoreV2, never the legacy score.
                first = [row for row in first if row["kind"] not in ("frozen_part", "arm_behind")]
                first += _frozen(scene, request)+_folded(scene, request)
            if replace_ankles:
                first = [row for row in first if row["kind"] != "joint_ankle"]
                first += joints(scene, request, {("ankle", side): _old_ankle(stage, side.capitalize()) for side in ("left", "right")}, window=window)
            then = settled([*original, *first], old[1], window)
    return scene, now, then


def since(kind):
    """The version of the rules that this finding came with."""
    return (JOINTS.get(kind[6:], {}) if kind.startswith("joint_") else FINDINGS.get(kind, {})).get("since", motion_rules.OLD)


def lenient(stage, rows, window=None):
    """These overlaps as engines up to 2.1.0 told them. Only hands had more room there."""
    if not any(row["part"].endswith("hand") for row in rows):
        return rows
    with motion_rules.by(motion_rules.OLD):
        hands = [row for row in measure(stage, window) if row["part"].endswith("hand")]
    return sorted([row for row in rows if not row["part"].endswith("hand")]+hands, key=lambda row: -row["depthMetres"])


def _window_frame(row, window):
    """Keep the peak if visible, otherwise use the first active frame in the selection."""
    a, b = row["frames"]
    lo, hi = max(a, window[0]), min(b, window[1])
    if lo >= hi:
        return None
    mask = row["_"].get("mask")
    f = row["frame"]
    if lo <= f < hi and (mask is None or mask[f-a]):
        return f
    return lo if mask is None else next((i for i in range(lo, hi) if mask[i-a]), None)


def settled(found, old, window=None):
    """Worst first and told once, without what the clip did before it was edited: that is not the fault of the edit."""
    if window:
        found = [row for row in found if _window_frame(row, window) is not None]
    if old:
        found = [changed for row in found if (changed := _changed(row, old)) is not None]
    # Only a combined movement that survives the edit comparison can account for a local bend.
    head = [row for row in found if row["kind"] in ("joint_neckNod", "joint_neckTilt")]
    if head:
        found = [row for row in found if row["kind"] != "joint_neckBend" or not any(_covers_bend(one, row) for one in head)]
    found.sort(key=lambda row: (ORDER[row["severity"]], -row["_"]["weight"], row["frame"], row["kind"]))
    return merged(found)


def _covers_bend(head, bend):
    start, end = head["frames"]
    a, b = bend["frames"]
    if ORDER[head["severity"]] > ORDER[bend["severity"]] or start > a or b > end:
        return False
    mask = head["_"].get("mask")
    return mask is None or not (np.logical_not(mask[a-start:b-start]) & bend["_"].get("mask", True)).any()


def _changed(row, old):
    """Keep the measured peak of a continuing event and identify the added intervals separately."""
    if motion_rules.rule() < 5:
        return None if any(_same(row, was) for was in old) else row
    a, b = row["frames"]
    overlaps = [was for was in old if row["kind"] == was["kind"] and row.get("part") == was.get("part") and a < was["frames"][1] and was["frames"][0] < b]
    if not overlaps:
        return row
    # A run can bridge short gaps. Compare only frames that crossed the threshold in each clip.
    added = np.ones(b-a, dtype=bool)
    added &= row["_"].get("mask", True)
    inherited = ~added
    for was in overlaps:
        start, end = was["frames"]
        lo, hi = max(a, start), min(b, end)
        span = slice(lo-a, hi-a)
        active = was["_"].get("mask")
        covered = True if active is None else active[lo-start:hi-start]
        added[span] &= np.logical_not(covered)
        if _same(row, was):
            inherited[span] |= covered
    if inherited.all():
        return None
    if added.any():
        fresh = [[a+lo, a+hi] for lo, hi in runs(added)]
        extra = ", ".join(f"{lo} to {hi-1}" for lo, hi in fresh[:3])
        if "advice" in row["_"] and not added[row["frame"]-a]:
            row = dict(row, fix=row["_"]["advice"](fresh[0][0], f"at frame {fresh[0][0]}"))
        return dict(row, newFrames=fresh, text=row["text"]+f" The edit also affects frames {extra}.")
    return row


def _same(row, old):
    """Can the old finding account for the overlapping frames of this one?"""
    gap = 4 if motion_rules.rule() < 5 else 0
    if row["kind"] != old["kind"] or row.get("part") != old.get("part") or row["frames"][0] >= old["frames"][1]+gap or old["frames"][0] >= row["frames"][1]+gap:
        return False
    if motion_rules.rule() >= 5 and ORDER[row["severity"]] < ORDER[old["severity"]]:
        return False
    if row["kind"] == "joint_ankle" and motion_rules.rule() >= 4 and row["value"]*old["value"] < 0:
        return False
    return "value" not in row or "value" not in old or abs(row["value"]) <= 1.15*abs(old["value"])+1e-6


def merged(found):
    """The same mistake told once: of several findings of one kind on one part within a second the worst stays."""
    rows = []
    for row in found:
        separate = row["kind"] == "mechanism" or row["kind"] == "released_in_air" and motion_rules.rule() >= 6
        if not separate and any(row["kind"] == old["kind"] and row.get("part") == old.get("part") and row["frames"][0] < old["frames"][1]+15 and old["frames"][0] < row["frames"][1]+15 for old in rows):
            continue
        rows.append(row)
    return rows


def measure(stage, window=None):
    """Clearance of any stage, as a key-pose job reports it."""
    import motion_clearance
    import motion_keys
    import motion_readback
    obstacles = [row for row in stage.obstacles if not row.get("ghost")]
    if not obstacles:
        return []
    fists = [(name, joint.split("-")[0], a, b) for name, joint, a, b, _ in stage.holds() if joint.endswith("hand")]
    args = dict(obstacles=stage.obstacles, poses=stage.poses, contacts=stage.contacts, characterScale=stage.size)
    small = dict(stage.tracks, posed_joints=stage.xyz/stage.size)

    return motion_clearance.measure(stage.tracks, stage.sk, stage.obstacles, motion_readback._BODY, motion_readback._runs, stage.poses or None, stage.moving,
                                    homes=stage.homes, fists=fists, touches=motion_keys.handled(args, small, stage.sk, stage.moving, stage.homes) if stage.poses else None,
                                    scale=stage.size, ground=stage.ground, window=window)[:24]


def scores(scene, found):
    """0 to 100 per category, None where the take has nothing of the kind, and one number over all."""
    stage = scene.stage
    moving = any(row["name"] in stage.moving and not row.get("held") and np.ptp(stage.moving[row["name"]][0], axis=0).max()+np.ptp(stage.moving[row["name"]][1], axis=0).max() > .02 for row in stage.objects)
    grip = bool(scene.touches or scene.declared or any(r["category"] == "grip" and since(r.get("kind", "")) >= 6 for r in found))
    has = dict(clearance=bool(stage.obstacles), grip=grip, parts=moving, eyes=any(t["start"] >= 12 for t in scene.touches))
    result = {}
    for name in CATEGORIES:
        if not has.get(name, True):
            result[name] = None
            continue
        left = 1.
        for row in found:
            if row["category"] == name:
                left *= 1.-WEIGHT[row["severity"]]
        result[name] = round(100*left)
    known = [value for value in result.values() if value is not None]
    return result, round(motion_rules.SCORE.mean*sum(known)/len(known)+motion_rules.SCORE.least*min(known))


def public(row, short=False, window=None):
    # Event measurements such as a slide between two stances need both endpoints.
    # Keep their context explicit when only part of the event was requested.
    if window:
        a, b = row["frames"]
        lo, hi = max(a, window[0]), min(b, window[1])
        if (a, b) != (lo, hi):
            at = row["frame"]
            text = f"Frames {lo} to {hi-1} overlap the full event (frames {a} to {b-1}, reference frame {at}). " + row["text"]
            row = dict(row, frames=[lo, hi], frame=_window_frame(row, window), text=text)
            if row["kind"] in ("foot_slide", "foot_skate"):
                row["eventFrames"] = [a, b]
    if short and since(row["kind"]) < 6:
        return dict(category=row["category"], severity=row["severity"], frame=row["frame"], text=row["text"])
    shown = {k: v for k, v in row.items() if k != "_"}
    if motion_rules.rule() >= 6 and "fix" in shown:
        shown["tried"] = False
    return shown


def worst(found, count=TOP):
    """What to fix next: the worst first, but not three times the same thing."""
    rows, kinds = [], {}
    for row in found:
        if row["severity"] == "note" and rows and rows[0]["severity"] == "error":
            break
        if kinds.get(row["category"], 0) < 2 and len(rows) < count:
            rows.append(row)
            kinds[row["category"]] = kinds.get(row["category"], 0)+1
    return rows


def report(stage, *, overlaps=None, before=None, every=False, category=None, window=None, supports=None, details=None):
    """The short answer: scores, the three worst with what to write, the next few in one line each.

    score keeps the meaning that it had up to 2.1.0, so that old and new takes compare. scoreV2 also counts what the rules in force added since then:
    a hand that sinks into a surface, feet that slide, bones that spin. Everything else in the report goes by the same rules as scoreV2."""
    if window is not None and not 0 <= window[0] < window[1] <= stage.n:
        raise ValueError(f"This clip has {stage.n} frames. Choose 0 <= startFrame < endFrame <= {stage.n}.")
    scene, found, then = judge(stage, overlaps=overlaps, before=before, window=window)
    if details is not None:
        details.extend(found)
    if supports is not None and stage.moving:
        supports.update(scene.foot_supports)
    points, total = scores(scene, then)
    top = worst(found)
    rest = [row for row in found if row not in top]
    later = {}
    if motion_rules.rule() > motion_rules.OLD:
        later["scoresV2"], later["scoreV2"] = scores(scene, found)
    result = dict(schema=SCHEMA, score=total, scores=points, **later, **({"margins": scene.air} if scene.air else {}), counts={kind: sum(row["severity"] == kind for row in found) for kind in WEIGHT})
    if getattr(scene, "held_tilt", None) and category in (None, "grip"):
        result["heldTilt"] = scene.held_tilt
    if getattr(scene, "prop_support", None) and category in (None, "grip"):
        from copy import deepcopy
        result["propSupport"] = deepcopy(scene.prop_support)
    if every:
        result["findings"] = [public(row, window=window) for row in found if category is None or row["category"] == category]
        return result
    result["worst"] = [public(row, window=window) for row in top]
    result["next"] = [public(row, True, window) for row in rest if row["severity"] != "note"][:REST]
    left = len(rest)-len(result["next"])
    if left:
        result["more"] = f"{left} more, mostly small ones: motion_analyze of this motion.npz with interaction {{\"all\": true}}."
    return result


def loaded(stage, window=None):
    """Only solids in the measured take. Its object tracks can come from a join or a later edit."""
    if motion_rules.rule() < 12 or not (stage.objects and stage.obstacles and stage.moving):
        return []
    import motion_load_clearance
    stated = dict(objects=stage.objects, obstacles=stage.obstacles, characterScale=stage.size)
    return motion_load_clearance.collisions(stated, stage.moving, stage.n, window=window)


def of_file(name, data, args, *, supports=None):
    """The report for motion_analyze: any take of the studio with the scene it brings along, or with the one of the request."""
    from motion_around import of_source
    wish = args["interaction"]
    if args.get("sourceFps", FPS) != FPS:
        raise ValueError("interaction reads takes with 30 frames per second. Resample this one with motion_compose first")
    stage = of_source(name, data, wish.get("scene"), ground=args.get("groundMetres"))
    a, b = args.get("startFrame", 0), args.get("endFrame", stage.n)
    result = report(stage, every=wish.get("all", False), category=wish.get("category"), window=(a, b) if a or b != stage.n else None, supports=supports)
    if wish.get("category") in (None, "clearance"):
        hits = loaded(stage, (a, b))
        if hits:
            result["loadClearance"] = hits
    import motion_task
    motion_task.validate(wish, stage.n)
    study = motion_task.physical(stage, result, wish.get("taskChecks", {}), (a, b), wish.get("category"))
    measured = motion_task.soles(stage, result, (a, b), wish.get("category"))
    if {"taskChecks", "surfaceChecks"} & wish.keys():
        motion_task.independently(stage, wish, result, a, b, study, measured)
    result["scene"] = dict(solids=len([row for row in stage.obstacles if not row.get("ghost")]), objects=[row["name"] for row in stage.objects], poses=len(stage.poses),
                           contacts=len(stage.contacts))
    if stage.partners:
        result["scene"]["partners"] = list(stage.partners)
        result["withPartners"] = with_partners(name)
    return result


def with_partners(name):
    """What the scene measured between this performer and the others. This report looks at one body and the things around it."""
    from plugin import HOME, read
    _, job, number, _ = name.split("/")
    scene = read(HOME / "jobs" / job / "scene.json")
    me = next(row["name"] for row in scene["performers"] if row["number"] == int(number))+"."
    return dict(source=f"jobs/{job}/scene.json", touches=[{k: row[k] for k in ("who", "on", "as", "startFrame", "endFrame", "passed", "why") if k in row}
                                                         for row in scene["touches"] if row["who"].startswith(me) or row["on"].startswith(me)],
                between=[row for row in scene["between"] if any(part.startswith(me) for part in row["parts"])])


def look(stage, *, highlights=False, landings=...):
    """For pictures: clipping rows to colour the skin, and what a problem sheet shows, worst first."""
    overlaps = measure(stage)
    scene, found, _ = judge(stage, overlaps=overlaps)
    rows = [dict(row, tag=f"{row['depthMetres']*100:.0f} cm in {row['obstacle']}") for row in overlaps]
    for row in found:
        if row["category"] == "selfClipping":
            rows.append(dict(part=row["part"], into=row["_"]["into"], startFrame=row["frames"][0], endFrame=row["frames"][1], peakFrame=row["frame"], at=row["_"]["at"],
                             tag=f"{row['value']*100:.0f} cm in the body"))
    shown = []
    for row in found:
        if row["_"]["at"] is None or row["severity"] == "note" and len(shown) >= 6:
            continue
        spot = row["_"]["at"]
        if row["category"] == "parts":
            # The thing and the person who should move it, in one picture.
            hips = stage.joint("Hips")[row["frame"]]
            row["_"].update(middle=((hips+spot)/2).tolist(), wide=float(max(2.2, 1.5*np.linalg.norm(hips-spot))))
        shown.append(dict(frame=row["frame"], at=spot, middle=row["_"].get("middle", spot), move=row["_"]["move"], across=row["_"]["across"], wide=row["_"]["wide"] or 1.1,
                          part=row.get("part") or row["category"], text=row["text"]))
    if highlights:
        import motion_picture_issues as issues
        extra = (issues.contacts(stage)+issues.loads(stage, loaded(stage))+issues.grasps(stage)
                 + issues.soles(stage, measured=landings)+issues.props(stage, getattr(scene, "prop_support", None) or {}))
        shown = extra[:5]+shown+extra[5:]
        if len(shown) <= 10:
            shown += issues.hand_turns(stage)[:2*((12-len(shown))//2)]
    return rows, shown
