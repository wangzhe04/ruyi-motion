"""A hand that has to go into something open: a carton, a bin, a pot, a niche in a cabinet.

It lands where it was sent, and the forearm behind it is in a wall. To move the target out to this side, as for any other wall, would take the hand out of the
carton again. What helps is to come in through the opening, with the fingers pointing into it (rules 64)."""
import numpy as np

from motion_solids import Placed

REACH = .6                                     # metres within which a wall belongs to what the hand is in, and as far it has to be free where it is open
STEP = .01
SKIN = .01                                     # so near to a wall the hand lies on it
SOLID = .05, .03                               # a block as thick as that, and the target so deep in it: whoever wrote it may have meant a hollow thing
ALONG = 50.                                    # degrees between the forearm and the way in up to which it comes through the opening
OVER = .16                                     # metres over the rim for the pose before and after: the fingers that point down are clear of it
NEAR = .15                                     # so far below the rim the palm can be while the forearm is still over it
RISE, SHORT = .45, .04                         # metres that a hand may be sent up to get over something, and that it still is before it then
WIDE, CLOSE = .30, 4                           # as narrow as that it has another side that the hand comes down on, and frames before and after the wall for that
WRITTEN = .85                                  # the cosine from which on the fingers are written to point in. Then the arm is in the way, not the hand
BENT = .4                                      # share of its full curl from which on a finger belongs to a fist
ASIDE = .08                                    # metres that the shoulder may be to the side of the opening
TIPS, FIST = .12, .04                          # from the middle of the palm to the tips of the fingers, and a little. And to the lowest finger of a fist
WORDS = {(1, 1): "top", (1, -1): "underside", (0, 1): "+X side", (0, -1): "-X side", (2, 1): "+Z side", (2, -1): "-Z side"}


def opening(placed, spot, frame, size=1., ground=0., without=()):
    """What this place lies in and where that is open: names of the walls around it, turn, axis, sign, metres to the rim, the bottom and the metres to it. None in the open,
    in a corner or in a solid.

    It looks along the six ways of the nearest upright box, so that a carton that stands askew is a carton too."""
    solids = [s for s in placed if not s.ghost and s.carrier not in without]
    ways = {s.name: placed.way(s, frame+1) for s in solids}

    def far(points):
        """Metres from every solid, one row each."""
        rows = []
        for s in solids:
            way = ways[s.name]
            rows.append(s.distance(points if way is None else (points-way[1][frame]) @ way[0][frame]))
        return np.array(rows)
    near = far(np.asarray(spot, float)[None])[:, 0] if solids else np.zeros(0)
    if not len(near) or near.min() <= 0:
        return None
    for k in np.argsort(near):
        if near[k] > REACH*size:
            return None
        s, way = solids[k], ways[solids[k].name]
        if s.shape == "box" and abs((turn := s.turned if way is None else way[0][frame] @ s.turned)[1, 1]) > .99:
            break
    else:
        turn = np.eye(3)
    steps, walls, free, away = np.arange(STEP, REACH+STEP/2, STEP)*size, {}, [], {}
    for axis in range(3):
        for sign in (1, -1):
            points = np.asarray(spot, float)+sign*steps[:, None]*turn[:, axis]
            gaps = far(points)
            hit = np.flatnonzero((gaps.min(axis=0) < STEP*size/2) | (points[:, 1] < ground))
            if len(hit):
                away[axis, sign] = steps[hit[0]]
            if not len(hit):
                free.append((axis, sign))
            elif points[hit[0], 1] >= ground:
                walls[axis, sign] = solids[int(gaps[:, hit[0]].argmin())].name
    if len(free) != 1 or len({*walls.values()}) < 2:
        return None
    (axis, sign), low = free[0], 0.
    bottom, sides = walls.get((axis, -sign)), {name for (other, _), name in walls.items() if other != axis}
    # A round jar is written as eight boards or twelve.
    for turned in np.linspace(0., 2*np.pi, 25)[1:-1]:
        one, other = (turn[:, k] for k in range(3) if k != axis)
        gaps = far(np.asarray(spot, float)+steps[:, None]*(np.cos(turned)*one+np.sin(turned)*other))
        if len(hit := np.flatnonzero(gaps.min(axis=0) < STEP*size/2)):
            sides.add(solids[int(gaps[:, hit[0]].argmin())].name)
    # The rim is as far out as the walls beside this place still go.
    for name in sides:
        s, way = next(s for s in solids if s.name == name), ways[name]
        corners = s.corners if way is None else s.corners @ way[0][frame].T+way[1][frame]
        low = max(low, float(((corners-spot) @ turn[:, axis]*sign).max()))
    return dict(walls=sorted(sides), turn=turn, axis=axis, sign=sign, rim=min(low, REACH*size), bottom=bottom, deep=float(away[axis, -sign]))


def _text(v):
    return "["+", ".join(f"{x+0.:.2f}" for x in np.asarray(v).round(2)+0.)+"]"


def fingers(side, palm, into):
    """palm and thumb of a hand whose fingers point this way, the palm as near as it can be to where it faces now."""
    palm = palm-into*(palm @ into)
    if np.linalg.norm(palm) < .35:
        palm = np.array([1. if side == "right" else -1., 0., 0.])
        palm = palm-into*(palm @ into)
        if np.linalg.norm(palm) < .35:
            palm = np.array([0., -1., 0.])-into*-into[1]
    palm = palm/np.linalg.norm(palm)
    return palm, np.cross(into, palm)*(1. if side == "right" else -1.)


def advice(asked, tracks, sk, rows, targets=()):
    """What to write for a hand or an arm that is in the wall of something it reaches into: by (part, obstacle, peak frame). Each text is the rest of the sentence.
    targets: what is known already, as a place for a hand that was sent into a solid. That stays."""
    import motion_keys_solve as solver
    from motion_load_clearance import thickness
    size, sides, found, told = asked.get("characterScale", 1.), {}, {}, {}
    hit = [row for row in rows if row["part"].partition("-")[2] in ("hand", "arm")]
    if not hit or not asked.get("obstacles"):
        return found
    moving = solver.tracks_of(asked, len(tracks["root_positions"]), solver.carried_by(tracks, sk, size))
    placed = Placed(asked["obstacles"], moving, {row["name"]: solver.home_of(row) for row in asked.get("objects", ())})
    for row in hit:
        side, key = row["part"].split("-")[0], (row["part"], row["obstacle"], row["peakFrame"])
        if side not in sides:
            sides[side] = list(_targets(asked, tracks, side, placed, moving, size))
        mine = sides[side]
        # The poses while it is in the wall, or the one it is on the way to or comes from.
        here = [k for k, one in enumerate(mine) if row["startFrame"] <= one["frame"] < row["endFrame"]] or [k for k in (
            next((k for k, one in enumerate(mine) if one["frame"] >= row["endFrame"]), None),
            next((k for k in range(len(mine)-1, -1, -1) if mine[k]["frame"] < row["startFrame"]), None)) if k is not None]
        if row["part"].endswith("hand") and (deep := next((mine[k] for k in here if row["obstacle"] in mine[k]["in"]), None)):
            if thickness(next(s for s in placed if s.name == row["obstacle"])) > SOLID[0]*size:
                hollow = f"If {row['obstacle']} is hollow, as a carton, a bin or a cup is, write it as boards and not as one solid."
                found[key] = f"{targets[key]}. {hollow}" if key in targets else f"{side}Hand.position at {deep['frame']} lies in it. {hollow} If not, move the target out of it."
            continue
        k = next((k for k in here if mine[k]["open"] and row["obstacle"] in mine[k]["open"]["walls"]), None)
        if k is None:
            if key not in targets and (places := _over(placed, row, tracks, sk, size, mine)):
                poses = " and ".join(f"at {f} with {side}Hand.position {_text(place)}" for f, place in places)
                found[key] = f"It is only on its way there: add {'poses' if len(places) > 1 else 'a pose'} {poses}, above its edge, or go around it."
            continue
        # The whole visit, from the first pose in there to the last. What stands in there beside the hand may be a wall to one pose and not to the next.
        box = mine[k]["open"]
        same = lambda i: (at := mine[i]["open"]) and (at["axis"], at["sign"]) == (box["axis"], box["sign"]) and (at["bottom"] == box["bottom"] or len({*at["walls"]} & {*box["walls"]}) > 1)  # noqa: B023,E731
        first, last = k, k
        while first and same(first-1):
            first -= 1
        while last+1 < len(mine) and same(last+1):
            last += 1
        visit = mine[first:last+1]
        axis, sign = box["axis"], box["sign"]
        into, name = -box["turn"][:, axis]*sign, WORDS[axis, sign]
        if (before := told.setdefault((side, visit[0]["frame"]), row["obstacle"])) != row["obstacle"] or any(k[1] == before and k[0].startswith(side) for k in found):
            found[key] = f"As for {before!r}: let hand and forearm come in through the opening at the {name}."
            continue
        lower, hand = solver.SIDES[side]["arm"][2:]
        knuckle = sk.bone_order_names.index(side.capitalize()+"HandMiddle1")
        xyz = tracks["posed_joints"][[one["frame"] for one in visit]]
        ahead = xyz[:, knuckle]-xyz[:, hand]
        askew = np.degrees(np.arccos(np.clip(ahead @ into/np.linalg.norm(ahead, axis=1), -1., 1.)))
        one = visit[0]
        r, middle = one["space"]
        rim = max(float((one["spot"]-v["spot"]) @ into)+v["open"]["rim"] for v in visit)
        over = f"{_text(r.T @ (one['spot']-into*(rim+OVER*size)-middle))}"+("" if one["name"] == "world" else f" in space {one['name']!r}")
        if askew.max() <= ALONG or all(one["ahead"] is not None and one["ahead"] @ into > WRITTEN for one in visit):
            if row["part"].endswith("hand") and (row["endFrame"] <= visit[0]["frame"] or row["startFrame"] > visit[-1]["frame"]):
                found[key] = (f"{side}Hand reaches into something open at the {name}, but on its way there or back it goes through a wall. Add a pose before frame "
                              f"{visit[0]['frame']} and one after {visit[-1]['frame']}, both at {over}, which is in front of the opening.")
                continue
            deep = max(v["open"]["rim"] for v in visit)
            found[key] = (f"{side}Hand reaches into something open at the {name}, and the forearm leans against its wall. Bring the shoulder {'over' if axis == 1 else 'in line with'} the opening"
                          f"{_step(tracks, sk, side, visit, into, size)}, "
                          + (f"let the palm stay within {NEAR*size:.2f} m of the rim, where it is {deep:.2f} m now" if deep > NEAR*size else "let the hand stay nearer to the rim")
                          + ", or write a thing that is wider or lower.")
            continue
        palm, thumb = fingers(side, one["palm"] if one["palm"] is not None else -tracks["global_rot_mats"][one["frame"], hand][:, 1], into)
        frames = [v["frame"] for v in visit]
        # A fist has to go deeper than an open hand, or it closes over what lies there.
        low = next((v for v in sorted(visit, key=lambda v: v["open"]["deep"]) if v["open"]["deep"] < v["reach"]*size), None)
        found[key] = (f"{side}Hand reaches into something open at the {name}, so let it come in there with the fingers ahead. Write {side}Hand.thumb {_text(r.T @ thumb)} and palm {_text(r.T @ palm)} "
                      f"{'at' if len(frames) == 1 else 'in every pose from'} {frames[0]}{'' if len(frames) == 1 else f' to {frames[-1]}'}, and a pose before and after at {over}"
                      + (f". Keep the palm {low['reach']*size:.2f} m from {low['open']['bottom'] or 'the ground'}{' while the fingers are open' if low['reach'] == TIPS else ', a fist reaches that far'}" if low else "")
                      + (f". {one['holds'][0]} turns with the hand: give it this thumb from frame {one['holds'][1]} on, or let go of it over the rim." if one["holds"] else "."))
    return found


def _over(placed, row, tracks, sk, size, mine):
    """Frames and places at which a hand that only passes gets over the thing in its way: before it, and behind it if it stands between two places of the hand. Nothing
    where that is far up or where something else is."""
    import motion_keys_solve as solver
    f = row["peakFrame"]
    if not row["part"].endswith("hand") or not row.get("through") or any(row["startFrame"] <= one["frame"] < row["endFrame"] for one in mine):
        return []
    before, after = next((one for one in reversed(mine) if one["frame"] < f), None), next((one for one in mine if one["frame"] > f), None)
    solids = {s.name: (s, placed.way(s, f+1)) for s in placed if not s.ghost}
    far = lambda name, at: float(solids[name][0].distance(at[None] if (way := solids[name][1]) is None else (at[None]-way[1][f]) @ way[0][f])[0])  # noqa: E731
    wall, way = solids[row["obstacle"]]
    top = float((wall.corners if way is None else wall.corners @ way[0][f].T+way[1][f])[:, 1].max())
    spot = (solver.points(tracks, sk, row["part"])*size)[f]
    over = np.array([spot[0], top+OVER*size, spot[2]])
    if over[1]-spot[1] > RISE*size:
        return []
    # On the side from which it comes. Right over the thing it would meet it a little earlier, again and again.
    back = np.array(row["moveMetres"], float)*[1., 0., 1.]
    places = [(f, over+back*(1+SHORT*size/max(np.linalg.norm(back), SHORT*size)))]
    if before and after and not before["open"] and not after["open"] and (after["spot"]-spot) @ back < 0 < (before["spot"]-spot) @ back:
        out = back/np.linalg.norm(back)
        behind = next((step for step in np.arange(0., WIDE, .01)*size if far(row["obstacle"], spot-out*step) > SHORT*size), None)
        if behind is not None:
            gap = max(CLOSE, round((after["frame"]-before["frame"])/8))
            places = [(max(f-gap, before["frame"]+1), places[0][1]), (min(f+gap, after["frame"]-1), over-out*(behind+SHORT*size))]
    return places if all(far(name, at) >= (OVER-.03)*size for _, at in places for name in solids) and len({k for k, _ in places}) == len(places) else []


def _step(tracks, sk, side, visit, into, size):
    """How far the shoulder is to the side of the opening where the hand is deepest in it. A step sideways brings it there. In front is what the thing stands on, so there
    the trunk leans."""
    one = min(visit, key=lambda v: v["open"]["deep"])
    f = one["frame"]
    across = np.cross([0., 1., 0.], tracks["global_rot_mats"][f, 0][:, 2]*[1., 0., 1.])
    gap = one["spot"]-tracks["posed_joints"][f, sk.bone_order_names.index(side.capitalize()+"Arm")]*size
    aside = (gap-into*(gap @ into))*[1., 0., 1.] @ across/max(np.linalg.norm(across), 1e-9)
    if abs(aside) < ASIDE*size:
        return " with pelvis and spine"
    return f": it is {abs(aside):.2f} m to the side of it at frame {f}. Move pelvis and feet by {_text(across/np.linalg.norm(across)*aside)} there, and lean over it"


def _shut(fingers):
    """A fist, or is one finger still stretched? It reaches farther than a fist does."""
    spec = dict(shape=fingers) if isinstance(fingers, str) else fingers
    bent = {name: spec.get("shape", "relaxed") == "grip" or spec.get("shape") == "point" and name != "index" for name in ("index", "middle", "ring", "pinky")}
    bent.update({name: float(np.mean(spec[name])) > BENT for name in bent if name in spec})
    return bool(all(bent.values()))


def _targets(asked, tracks, side, placed, moving, size):
    """The written places of one hand in the scene, and what each of them lies in."""
    shut = False
    # What it takes out of there is no wall, also before it has it.
    takes = {row["name"] for row in asked.get("objects", ()) for hold in row.get("held", ()) if hold["joint"] == side+"-hand"}
    for pose in asked["poses"]:
        spec, f = pose.get(side+"Hand", {}), pose["frame"]
        shut = _shut(spec["fingers"]) if "fingers" in spec else shut
        name = spec.get("space", "world")
        if "position" not in spec or name not in ("world", *moving):
            continue
        r, middle = (np.eye(3), np.zeros(3)) if name == "world" else (moving[name][0][f], np.asarray(moving[name][1][f], float))
        spot, palm, thumb = r @ np.array(spec["position"], float)+middle, spec.get("palm"), spec.get("thumb")
        ahead = None
        if isinstance(palm, (list, tuple)) and isinstance(thumb, (list, tuple)):
            ahead = r @ np.cross(palm, thumb)*(1. if side == "right" else -1.)
            ahead = ahead/max(np.linalg.norm(ahead), 1e-9)
        holds = [(row["name"], hold["startFrame"]) for row in asked.get("objects", ()) for hold in row.get("held", ()) if hold["joint"] == side+"-hand" and hold["startFrame"] <= f < hold["endFrame"]]
        within = {s.name for s in placed if not s.ghost and s.carrier not in takes and
                  float(s.distance(spot[None] if (way := placed.way(s, f+1)) is None else (spot[None]-way[1][f]) @ way[0][f])[0]) < -SOLID[1]*size}
        yield dict(frame=f, spot=spot, name=name, space=(r, middle), palm=r @ np.array(palm, float) if isinstance(palm, (list, tuple)) else None, ahead=ahead, reach=FIST if shut else TIPS,
                   holds=next((one for one in holds if one[1] < f), None), open=None if within else opening(placed, spot, f, size, asked.get("groundMetres", 0.), takes), **{"in": within})
