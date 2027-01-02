"""Clear raised horizontal treads between two world-space footprints at reference scale.

Only the interior of an unpinned smooth segment is eligible. The existing leg
solver still owns heel roll, joint limits, stance, balance and collision checks.
"""
from dataclasses import dataclass

import numpy as np

from motion_solids import known


@dataclass(eq=False)
class Tread:
    name: str
    middle: np.ndarray
    half: np.ndarray
    turn: np.ndarray


GROUND = object()


def _tread(point, rotation, decks, ground):
    if abs(point[1]-ground) < .015:
        return GROUND
    for deck in decks:
        if abs(point[1]-deck.middle[1]-deck.half[1]) > .015:
            continue
        # The ankle may overhang a tread while the heel or ball stands on it.
        sole = point+np.array([-.055, 0., .132, .20])[:, None]*rotation[:, 2]
        local = (sole-deck.middle) @ deck.turn
        if (np.abs(local[:, [0, 2]]) <= deck.half[[0, 2]]-.005).all(1).any():
            return deck
    return None


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def _descend(p, turn, deck):
    """High end first. Predict whether the heel or toes will trail behind the upper edge as the foot drops."""
    lower = (p[-1]-deck.middle) @ deck.turn
    axis = 2*int(np.argmax(np.abs(lower[[0, 2]])-deck.half[[0, 2]]))
    normal = deck.turn[:, axis]*np.sign(lower[axis])
    forward = turn[:, :, 2] @ normal
    tail = np.maximum(.07*forward, -.20*forward)+.05*np.abs(turn[:, :, 0] @ normal)
    to_edge = (p-deck.middle) @ normal-deck.half[axis]-tail
    if to_edge[-1] < .003 or ((to_edge < -.025) & (p[:, 1] < p[0, 1]-.04)).sum() < 2:
        return None
    # Give the descent the last 45% of the swing, with a little overlap so there is no stop at the corner.
    t = np.linspace(0., 1., len(p))
    path = p[0]+(p[-1]-p[0])*_smooth(t/.58)[:, None]
    path[:, 1] = p[0, 1]+(p[-1, 1]-p[0, 1])*_smooth((t-.55)/.45)+.050*np.sin(np.pi*t)**1.5
    if np.any(((path-deck.middle) @ normal < deck.half[axis]+tail) & (path[:, 1] < p[0, 1]-.005)):
        return None
    return path


def _roll(owner, side, span, before, path, turn, swivel, pitch):
    """Try a smooth heel rise. Reject a path that cannot fit the leg without a new reach, knee or ankle problem."""
    import motion_keys_solve as solve
    from motion_rules import JOINTS

    leg = owner.limb_leg(side, owner.base_r[span], owner.r[span, 0], owner.p[span], span)
    _, knee, ankle = solve.SIDES[side]["leg"]

    def limits(points, angle):
        rotation = turn @ solve.body(0., angle)
        target = points+solve.foot_height(rotation, angle)[:, None]*[0., 1., 0.]
        top, mid, _, short = leg.solve(target, swivel, 1.)
        shin, thigh = solve.apply(mid, owner.rest[ankle]), solve.apply(top, owner.rest[knee])
        bend = solve.bent_up(solve.apply(solve.inv(rotation), shin))
        flex = np.degrees(np.arccos(np.clip(np.sum(thigh*shin, axis=1)/(leg.l1*leg.l2), -1., 1.)))
        return short, bend, flex, (leg.origin, leg.origin+thigh, leg.origin+thigh+shin)

    old, prior, knees, original = limits(before, pitch)
    low, high = JOINTS["ankle"]["limit"]
    # The endpoints may already ask for a strained ankle. Do not extend or deepen that strain.
    least, most = np.minimum(low, prior), np.maximum(high, prior)
    t = np.linspace(0., 1., len(pitch))
    if abs(path[0, 1]-path[-1, 1]) >= .06:
        # Roll as the foot passes the lip. Lifting the heel on departure can drive the knee into a sill.
        if path[0, 1] < path[-1, 1]:
            t = 1.-t
        arc = _smooth((t-.30)/.28)*_smooth((1.-t)/.42)
    else:
        arc = np.sin(np.pi*t)**1.5
    arc[[0, -1]] = 0.
    for lift in range(0, 41, 8):
        angle = pitch+lift*arc
        if np.any(angle > solve.TOES):
            break
        short, bend, flex, candidate = limits(path, angle)
        if (np.all(short <= np.maximum(.002, old)+1.e-6)
                and np.all((least-.1 <= bend) & (bend <= most+.1))
                and np.all(flex <= np.maximum(JOINTS["knee"]["easy"][1], knees)+.1)):
            return angle, original, candidate
    return None


def _clear(owner, f, g, path, turn, supports, lift, original, candidate):
    """Test the shoe and the entire leg against nearby objects at frames and halfway between."""
    import motion_readback
    import motion_rules

    # The last third of leg_lines belongs to the foot, tested below with the sole and heel included.
    count = 2*len(motion_readback.LEG_LINES)//3
    leg_radii = np.array(motion_readback.LEG_LINES[:count])*owner.size
    old, new = (motion_readback.leg_lines(*points, points[-1])[:, :count] for points in (original, candidate))
    # Coarse samples can miss the middle of a thin tread, changing the estimated peak by several millimetres.
    # Add points along the bones before comparing the candidate with the old path.
    def dense(p):
        return np.concatenate([p, *(p[:, 1:]*(1.-t)+p[:, :-1]*t for t in np.arange(1, 6)/6.)], axis=1)

    old, new = dense(old), dense(new)
    leg_radii = dense(leg_radii[None])[0]
    # Keep a margin for the final skin pass. Its tolerance, unlike the limb, does not grow with the body.
    room = .8*motion_rules.at("clearance.skin")*min(owner.size, 1.)

    heading = turn[:, :, 2].copy()
    heading[:, 1] = 0.
    heading /= np.maximum(np.linalg.norm(heading, axis=1)[:, None], 1.e-8)
    along = np.array([-.03, .04, .11, .17, 0.])
    radii = np.array([.075, .075, .068, .06, .058])
    centers = path[:, None]+heading[:, None]*along[None, :, None]
    centers[:, :, 1] += [.06, .06, .052, .04, .115]
    centers[:, -1, 1] += .132*np.sin(np.radians(lift))
    for row in owner.args["obstacles"]:
        if row.get("ghost"):
            continue
        solid = known(row)
        if solid.carrier and (solid.carrier not in owner.objects or solid.carrier in owner.held):
            return False

        def depth(points, widths):
            if solid.carrier:
                rotation, shift = owner.objects[solid.carrier]
                points = (points-shift[f:g+1, None]) @ rotation[f:g+1]+shift[0]
            points = points*owner.size
            return max((widths-solid.distance(p)).max() for p in (points, (points[:-1]+points[1:])*.5))

        if solid.name not in supports and depth(centers, owner.size*radii) >= 0.:
            return False
        hit = depth(new, leg_radii)
        if hit > room and hit > depth(old, leg_radii)+.002*owner.size:
            return False
    return True


def _braced(owner, side, f, g, decks):
    """An opposite footprint must stay put. A seated shuffle may instead use a seat directly under the pelvis."""
    other = owner.leg_keys["right" if side == "left" else "left"]
    times = sorted(other)
    before = max((t for t in times if t <= f), default=None)
    after = min((t for t in times if t >= g), default=None)
    if before is not None:
        initial = other[before][0]
        anchors = [other[t][0] for t in times if before <= t and (after is None or t <= after)]
        supported = _tread(initial.point[f], initial.rotation[f], decks, owner.ground) is not None
        if supported and all(not s.free and s.space in ("world", "") and np.linalg.norm(s.point[f]-initial.point[f]) < .02 for s in anchors):
            return True
    for row in owner.args["obstacles"]:
        if row.get("kind") != "seat" or row.get("ghost") or row.get("object"):
            continue
        seat = known(row)
        if seat.shape != "box" or seat.turned[1, 1] < .999999:
            continue
        local = (owner.p[f:g+1]*owner.size-seat.middle) @ seat.turned
        height = (local[:, 1]-seat.half[1])/owner.size
        if (np.abs(local[:, [0, 2]]) <= seat.half[[0, 2]]+.04*owner.size).all() and (height <= .17).all() and (height >= .06-seat.soft/owner.size).all():
            return True
    return False


def bracing(holds, f, g):
    """Both hands have a fixed contact in at least one interior frame of the swing."""
    fixed = {hand: [c for c in holds if c["joint"] == hand] for hand in ("left-hand", "right-hand")}
    return any(max(f+1, left["startFrame"], right["startFrame"]) < min(g, left["endFrame"], right["endFrame"])
               for left in fixed["left-hand"] for right in fixed["right-hand"])


def guide(owner, side, f, g, point, turn, first, last, swivel, pitch):
    """Leave authored poses and all contacts where they were, including anchors derived before the final leg pass."""
    if owner.based or g-f < 8 or not hasattr(owner, "leg_keys") or max(point[f, 1], point[g, 1])-owner.ground < .05:
        return
    distance = np.linalg.norm((point[g]-point[f])[[0, 2]])
    if not .10 <= distance <= .80:
        return
    if any(r["startFrame"] < g and f < r["endFrame"] for r in owner.gaits) or any(a < g and f < b for a, b in owner.flights):
        return
    if any(c["joint"] == side+"-foot" and c["endFrame"] > f+1 and c["startFrame"] < g for c in owner.holds):
        return
    # With both hands bracing the body, moving one leg can re-time the whole body's avoidance and pull the hands off.
    if bracing(owner.holds, f, g):
        import motion_rules
        if motion_rules.rule() < 21 or not owner.args.get("_tryBraced"):
            return
    if any(f < row["frame"] < g and any(part.split("@", 1)[0] == side+"-foot" for part in row.get("support", ()))
           for row in owner.args["poses"]):
        return
    for frame, state in ((f, first), (g, last)):
        if state.free or state.tips or state.space not in ("world", ""):
            return
        anchor = getattr(state, "at", frame)
        target = next((p[side+"Foot"] for p in owner.args["poses"] if p["frame"] == anchor and side+"Foot" in p), {})
        if "pitchDegrees" in target or "pivot" in target or not state.placed and "position" not in target:
            return
    decks = []
    for row in owner.args.get("obstacles", ()):
        if row.get("kind") != "floor" or row.get("object") or row.get("ghost"):
            continue
        solid = known(row)
        if solid.shape == "box" and solid.turned[1, 1] > .999999:
            decks.append(Tread(solid.name, solid.middle/owner.size, solid.half/owner.size, solid.turned))
    if not decks:
        return
    a, b = (_tread(point[i], turn[i], decks, owner.ground) for i in (f, g))
    if a is None or b is None:
        return
    span = slice(f, g+1)
    p = point[span]
    rise = p[-1, 1]-p[0, 1]
    if a is b and a is not GROUND and abs(rise) <= .015:
        if p[:, 1].max() >= max(p[0, 1], p[-1, 1])+.025:
            return
        path = p.copy()
        path[:, 1] += min(.085, .02+.12*distance)*np.sin(np.linspace(0., np.pi, len(p)))**1.5
    elif g-f >= 12 and .06 <= abs(rise) <= .42:
        # A step up clears the same edge in reverse order.
        sign, deck = (1, a) if rise < 0. else (-1, b)
        if deck is GROUND:
            return
        high_first = _descend(p[::sign], turn[span][::sign], deck)
        if high_first is None:
            return
        path = high_first[::sign]
    else:
        return
    if not _braced(owner, side, f, g, decks):
        return
    supports = {t.name for t in (a, b) if t is not GROUND}
    result = _roll(owner, side, span, p, path, turn[span], swivel[span], pitch[span])
    if result is None:
        return
    angle, old, new = result
    if _clear(owner, f, g, path, turn[span], supports, angle-pitch[span], old, new):
        p[1:-1] = path[1:-1]
        pitch[f+1:g] = angle[1:-1]
