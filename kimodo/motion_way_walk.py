"""Footing for an automatic reach, and a clear walk from the preceding stance."""
import heapq
from dataclasses import dataclass

import numpy as np

import motion_ways as ways


# Half widths of the reference person, including the swing, tucked upper
# arm (shoulder offset + skin + sway), or the knees while crossing sideways.
FREE, TUCKED, PROFILE = .36, .25, .23


@dataclass
class Route:
    path: list
    distance: float
    room: float
    turn: float
    pivot: float
    before: int
    after: int
    walk: int
    stride: float

    @property
    def frames(self):
        return self.walk+self.before+self.after


def shortest(start, goals, boxes, room=FREE):
    """Shortest visible path to each goal. A taut path only bends at exposed corners.

    Work in the horizontal plane of the reference skeleton. Leave room beyond the
    body's radius for the swing of the arms and the gait's rounding of each corner.
    """
    if not boxes:
        return [[start, end] for end in goals]
    low, high = (np.array(rows) for rows in list(zip(*boxes))[:2])
    gap = np.maximum(low-start, start-high).max(axis=1)
    radius = np.clip(gap, min(ways.ROOM, room), room)[:, None]
    low, high = low-radius, high+radius
    corners = np.concatenate([low, high, np.column_stack((low[:, 0], high[:, 1])), np.column_stack((high[:, 0], low[:, 1]))])
    points = np.vstack((start, goals, np.unique(corners, axis=0)))
    inside = ((points[:, None] > low+1e-8) & (points[:, None] < high-1e-8)).all(2).any(1)
    distance, parent = np.full(len(points), np.inf), np.full(len(points), -1)
    distance[0] = 0.
    queue = [(0., 0)]
    while queue:
        cost, i = heapq.heappop(queue)
        if cost > distance[i] or inside[i]:
            continue
        delta = points-points[i]
        total = cost+np.linalg.norm(delta, axis=1)
        j = np.flatnonzero((total < distance-1e-9) & ~inside)
        if not len(j):
            continue
        # Slab intersections for the entire segment, including thin obstacles.
        direction = delta[j, None]
        inv = 1/np.where(direction == 0., 1e-20, direction)
        a, b = (low+1e-8-points[i])*inv, (high-1e-8-points[i])*inv
        enter = np.maximum(0., np.minimum(a, b).max(2))
        exit_ = np.minimum(1., np.maximum(a, b).min(2))
        for k in j[~(enter < exit_).any(1)]:
            parent[k], distance[k] = i, total[k]
            if k > len(goals):
                heapq.heappush(queue, (total[k], int(k)))
    paths = []
    for k in range(1, len(goals)+1):
        path = []
        while k >= 0:
            path.append(points[k])
            k = parent[k]
        paths.append(path[::-1] if len(path) > 1 else [])
    return paths


def wrap(angle):
    return (angle+180) % 360-180


def routes(start, goals, boxes, facing, turns, scale):
    """Allow for the arms first, then try a passage with the elbows in.

    Charge for the slower passage. A sideways crossing also needs two turns,
    and space for those turns outside the opening.
    """
    for room in (FREE, TUCKED, PROFILE) if boxes else (FREE,):
        for k, path in enumerate(shortest(start, goals, boxes, room)):
            if not path:
                continue
            delta = np.diff(path, axis=0)
            length = np.linalg.norm(delta, axis=1)
            distance = float(length.sum())
            heading = np.degrees(np.arctan2(*delta.T))
            first = wrap(heading[0]-facing)
            last = wrap(heading[-1]-facing-turns[k])
            sideways = room == PROFILE
            if sideways and (len(path) != 2 or abs(first) > 15 or abs(last) > 15 or
                             any(np.linalg.norm(np.maximum(0., np.maximum(lo-p, p-hi))) < .35
                                 for p in (start, path[-1]) for lo, hi, _ in boxes)):
                continue
            # The gait ramps up and down over 18 frames. Curves need extra
            # time for the higher local speed where a bend straightens out.
            side = sideways or distance <= .8 and abs(first) > 60 and abs(turns[k]) < 30
            pivot = np.sign(first)*(abs(first)-35) if distance >= .8 and abs(first) > 110 else 0.
            if sideways:
                pivot = first+90
            before = int(7+8*np.ceil(abs(pivot)/38)) if pivot else 0
            after = 34 if sideways else 0
            if side:
                walk = 8+16*np.ceil(distance/(.36 if sideways else .45)-.15)
            else:
                walk = min(18., 20*distance)+distance*max(1., scale)*(26 if len(path) > 2 else 20)
                walk = max(walk, 10+.19*abs(turns[k]-pivot))
                if len(path) == 2 and distance > .8 and min(abs(first), abs(last)) > 55:
                    # Leave the opening and closing steps time to turn.
                    # Two metres from rest to rest take at least 84 frames.
                    walk += max(12., 13*min(2., distance))
            yield Route(path, distance, room, turns[k], pivot, before, after, int(np.ceil(walk)), ways.SIDEWAYS if side else ways.STEP)


def approach(args, run, stand, real, seconds, boxes, available):
    """One destination. Choose a stance facing the work, including along the near edge of a table."""
    poses, first = args["poses"], run["keys"][0]
    if (not first or run["wish"] != "auto" or stand["feet"] or stand["faces"] or run.get("station")
            or any(p.keys() & {"move", "steps", "pelvis", "leftFoot", "rightFoot"} or
                   any(s.startswith("pelvis") for s in p.get("support", ())) for p in poses[:run["keys"][-1]+1])
            or poses[first-1].get("ease") == "hold" or any(np.linalg.norm(p-run["points"][0]) > .02 for p in run["points"][1:])):
        return None
    goal, start = run["points"][0][[0, 2]], stand["at"]
    local = ways.turned(goal-start, -stand["yaw"])
    bearing = np.degrees(np.arctan2(*local))
    far = np.linalg.norm(local)
    # Targets are palms. The wrist is several centimetres nearer, especially for a low reach.
    low = real[0] < .55 and any(top > .5 and np.linalg.norm(np.maximum(0., np.maximum(lo-goal, goal-hi))) < .26
                                for lo, hi, top in boxes)
    wide = bool(run.get("apart")) and max(run["apart"]) > ways.SPAN
    if far < .35 or far < .85 and abs(bearing) <= 45 and not (low or wide) or not -.1 <= real[0] <= 1.75:
        return None
    # A wide grip needs both shoulders close. Under a ledge, keep an
    # additional head radius behind the lip through the bottom of the squat.
    forward = .36 if wide else .76 if low else .55 if real[0] < .8 else .50
    arm = 0. if run.get("apart") else ways.SIDES[run["side"]]*ways.SHOULDER
    direct = bearing-np.degrees(np.arctan2(arm, forward))
    direct = wrap(direct)
    # Prefer the present facing for a forward reach. Along a table the direct
    # approach may be inside the table, so try the other sides of the target.
    turns = [0.] if wide or abs(bearing) <= 45 else [direct]
    if boxes and not wide:
        turns += [angle for angle in (0., direct, -90., 90., 180.) if angle not in turns]
    goals = [goal-ways.turned((arm, forward), stand["yaw"]+turn) for turn in turns]
    for end in goals:
        # The poses are written to centimetres. A few millimetres of
        # shoulder offset should not add a corner to a straight passage.
        same = np.abs(end-start) < .005
        end[same] = start[same]
        if np.linalg.norm(end-start) < .149:
            end[:] = start
    possible = list(routes(start, goals, boxes, stand["yaw"], turns, args.get("characterScale", 1.)))
    if not possible and boxes and not low:
        # If the near edge is deep, the usual stance is inside the table.
        # Give the reach solver a longer reach from outside the edge.
        goals = [goal-ways.turned((arm, .75), stand["yaw"]+turn) for turn in turns]
        possible = list(routes(start, goals, boxes, stand["yaw"], turns, args.get("characterScale", 1.)))
    if not possible:
        return None

    def cost(route):
        # A shorter path can fit when going around cannot. Only spend time
        # drawing in the arms when the narrow route saves a substantial detour.
        return (route.frames > available-settle,
                route.frames+12*route.distance+18*(route.room != FREE)+6*(len(route.path)-2))

    above = ways.over(boxes, run["points"][0], args.get("groundMetres", 0.), stand)
    settle = 32 if real[0] < .55 else 23 if above and not run.get("both") else 18
    route = min(possible, key=cost)
    distance, path, turn = route.distance, route.path, route.turn
    if distance < .1 and abs(turn) < 20:
        return None
    yaw = stand["yaw"]+turn
    if abs(yaw) > 720:
        return None
    there = dict(stand, at=path[-1], yaw=yaw, feet={})
    place = ways.footings(run["points"], real, there, run["side"], seconds, True, (), run.get("apart"))[0]
    # With enough time, open the leading foot before crossing along a
    # counter and bring the trailing one round after the forward steps.
    if len(path) == 2 and distance > .8 and abs(turn) < 15 and not route.before:
        across = wrap(np.degrees(np.arctan2(*(path[-1]-start)))-stand["yaw"])
        straight = int(np.ceil(18+20*distance*max(1., args.get("characterScale", 1.))))
        if 65 <= abs(across) <= 105 and straight+40+settle <= available:
            route.pivot = np.sign(across)*55.
            route.before = route.after = 20
            route.walk = straight
    place.update(shift=distance, turn=abs(turn), stride=route.stride, route=route, approach=settle, wide=wide,
                 startYaw=stand["yaw"]+route.pivot, low=low or real[0] < .35 and run.get("both", False))
    return place


def pace(place, gap, release, scale, rising):
    """Keep the ordinary arrival when it fits. Otherwise overlap the reach
    with braking, leaving the gait's full acceleration and braking ramps.
    Count from the preceding target, including time to free the hand.
    """
    route, settle = place["route"], place["approach"]
    turns = route.before+route.after
    span = gap-release-settle-turns
    if span >= route.walk and not extra_frames(place, span, scale):
        place.update(release=release, need=release+settle+route.frames)
        return

    # From a stand the hand can come back during the weight transfer.
    # A squat still needs time to rise and a low target needs the knees.
    release = min(release, 18 if rising else 14)
    overlap = 4 if settle == 32 else 10
    walk = route.walk
    if route.stride == ways.STEP:
        # At most 1.5 m/s on the centre line, with room for lateral sway.
        # Time the actual curves below instead of charging every bend alike.
        distance = route.distance
        walk = int(np.ceil(max(min(18., 20*distance)+20*distance*max(1., scale),
                               10+.19*abs(route.turn-route.pivot))))
        if len(route.path) == 2 and walk < route.walk:
            # Two turning steps at each end, 22 cm of travel apiece.
            walk = max(walk, 38+int(np.ceil(22*(distance-.44)*max(1., scale))))
    place["overlap"] = overlap
    span = max(walk, gap-release-turns-settle+overlap)
    span += extra_frames(place, span, scale)
    need = span+turns+release+settle-overlap
    place.update(release=release, approach=settle-overlap, need=need)


def delayed(args, row):
    """Move an independent hand target, its hold and release as one unit.
    A clock, another part of the body or a driven object owns its own time.
    """
    from motion_hand_arrival import clocked, moves
    from motion_timeline import MAX_FRAMES

    if (row["part"] not in ("left-hand", "right-hand") or
            clocked(args, "base", "partners", "tempo", "speech", "hits", "chains",
                    "surfaceChecks", "taskChecks", "ballistic", "offsets", "flow", "rhythm")):
        return
    hand = row["part"].split("-")[0]+"Hand"
    first, delta = row["startFrame"], row["delayFrames"]
    poses = list(args["poses"])
    i = next(i for i, p in enumerate(poses) if p["frame"] == first)
    target = poses[i].get(hand, {})
    if "position" not in target or poses[i-1].get("ease") == "hold":
        return
    limit = args.get("frames", MAX_FRAMES)
    for j in range(i, len(poses)):
        p = poses[j]
        if j > i and p["frame"] >= row["endFrame"] and not p.get(hand, {}).get("relax"):
            break
        shared = p.keys()-{"frame", "name", "role", "purpose", "way", hand}
        if p.get(hand, {}).get("relax") and (shared or p["frame"]+delta >= limit) and p["frame"]-poses[j-1]["frame"] >= 18:
            break
        if shared or p.get("way", "auto") != "auto":
            return
        poses[j] = dict(p, frame=p["frame"]+delta)
        if p.get(hand, {}).get("relax"):
            break
    if poses[-1]["frame"] >= limit or any(a["frame"] >= b["frame"] for a, b in zip(poses, poses[1:])):
        return
    moved = dict(args, poses=poses)
    end = args.get("frames", poses[-1]["frame"]+1)
    name = None
    for obj in args.get("objects", ()):
        if obj.keys() & {"mechanism", "flights", "track", "drive"} or moves(obj):
            return
        if obj.get("held"):
            if name or len(obj["held"]) != 1:
                return
            hold = obj["held"][0]
            if (hold["joint"] != row["part"] or hold["startFrame"] != first or hold["endFrame"]+delta > end
                    or hold.keys() & {"palmPose", "passed", "snap"}):
                return
            name = obj["name"]
            shifted = dict(hold, startFrame=first+delta, endFrame=hold["endFrame"]+delta)
            moved["objects"] = [dict(o, held=[shifted]) if o is obj else o for o in args["objects"]]
    if target.get("space", "world") not in ("world", name):
        return
    if args.get("contacts"):
        contacts = []
        for c in args["contacts"]:
            if c["endFrame"] <= first:
                contacts.append(c)
            elif c["joint"] == row["part"] and c["startFrame"] == first and c["endFrame"]+delta <= end:
                contacts.append(dict(c, startFrame=first+delta, endFrame=c["endFrame"]+delta))
            else:
                return
        moved["contacts"] = contacts
    action = f"the {name} is taken" if name else f"the {row['part'].replace('-', ' ')} arrives"
    return moved, action


def retime(args, rows, feedback):
    """Replan from the new times. Never sacrifice a later successful reach."""
    import motion_keys

    result, changes, tried_at = None, {}, set()
    for _ in range(len(rows)):
        row = next((r for r in rows if "delayFrames" in r and not r.get("done") and r["startFrame"] not in tried_at), None)
        if not row:
            break
        tried_at.add(row["startFrame"])
        if not (trial := delayed(args, row)):
            continue
        moved, action = trial
        report = [] if feedback is not None else None
        filled, tried = motion_keys.chosen(moved, feedback=report, _retry=False)
        first, delta = row["startFrame"], row["delayFrames"]
        at = first+delta
        done = {r.get("startFrame") for r in tried or () if r.get("done")}
        if at not in done or any(r.get("startFrame") not in done for r in rows if r.get("done")):
            continue
        changes[at] = first, action
        args, rows, result = moved, tried, (filled, tried)
        if feedback is not None:
            feedback[:] = report
    for row in rows:
        if (at := row.get("startFrame")) in changes:
            first, action = changes[at]
            seconds = f"{(at-first)/ways.FPS:.2f}".rstrip("0").rstrip(".")
            row.update(delayedFrom=first, why=f"They need {seconds} s more: {action} at frame {at} instead of {first}. Write frame {at} or later to have it as planned.")
    return result


def extra_frames(place, span, scale):
    """Check the actual gait interpolation. A short leg next to a long one
    can exceed walking speed even when the overall pace is comfortable.
    """
    from motion_steps import _Path

    start = dict(at=place["route"].path[0], yaw=place["startYaw"])
    end = span
    for _ in range(4):
        via = list(corners(place, 0, end))
        if not via:
            break
        # Match the centimetres and whole degrees in the poses we write.
        nodes = {0: start, **dict(via), end: place}
        rows = [dict(frame=t, pelvis=dict(position=np.round(np.insert(p["at"], 1, 1.)*scale, 2)/scale))
                for t, p in nodes.items()]
        curve = _Path(rows, [round(p["yaw"]) for p in nodes.values()])
        curve.steps(max(1, round(place["shift"]/ways.STEP)))
        path = np.array([curve.where(q) for q in curve.q])
        peak = np.linalg.norm(np.diff(path[:, [0, 2]], axis=0), axis=1).max()*ways.FPS*scale
        if peak <= 1.55:
            break
        end += max(1, int(np.ceil((peak/1.55-1)*end)))
        if end > 2*span:
            break
    return end-span


def corners(place, start, end):
    """Frame, position and heading along the way. The gait interpolates the turns."""
    path = place["route"].path
    if len(path) == 2 and (place["stride"] == ways.SIDEWAYS or place["shift"] < .8 or place["route"].after):
        return
    delta = np.diff(path, axis=0)
    length = np.linalg.norm(delta, axis=1)
    # The first and last legs lose half a ramp to acceleration and braking.
    ramp = min(9, (end-start)//5)
    frames = start+ramp+np.rint(np.cumsum(length)/length.sum()*(end-start-2*ramp)).astype(int)
    frames[-1] = end
    heads = np.unwrap(np.r_[place["startYaw"], np.degrees(np.arctan2(*delta.T))], period=360.)[1:]
    if len(path) == 2:
        if max(abs(heads[0]-place[key]) for key in ("startYaw", "yaw")) > 40:
            fraction = min(.35, .30/length[0])
            span = min(round(.35*(end-start)), round(fraction*(end-start-2*ramp)+1.5*ramp))
            # Leave the toes a little open towards the counter, so the
            # trailing leg can come through on the turn back.
            heading = heads[0]
            if min(abs(heading-place[key]) for key in ("startYaw", "yaw")) > 55:
                # Allow at most two steps per turn. The middle still needs
                # room to walk forward at a normal pace.
                heading = place["yaw"]+np.clip(heading-place["yaw"], -68., 68.)
                fraction = .22/length[0]
                span = int(np.clip((end-start-25*(length[0]-.44))/2, 19 if place.get("overlap") else 16, 24))
            yield start+span, dict(at=path[0]+fraction*delta[0], yaw=heading)
            yield end-span, dict(at=path[-1]-fraction*delta[0], yaw=heading)
        return
    # Face along the first and last legs within a step. Interpolating just
    # between bisectors at the corners makes the legs cross on a diagonal.
    if length[0] > .8:
        at = start+ramp+round(.38*(frames[0]-start-ramp))
        # On a diagonal detour the first foot opens towards the bend
        # before the pelvis turns. Share a large turn with the next step.
        opening = place["startYaw"]+np.clip(heads[0]-place["startYaw"], -50., 50.)
        yield at, dict(at=path[0]+.38*delta[0], yaw=opening)
    for i, point in enumerate(path[1:-1]):
        yield int(frames[i]), dict(at=point, yaw=(heads[i]+heads[i+1])/2)
    if length[-1] > .8:
        at = end-ramp-round(.38*(end-frames[-2]-ramp))
        yield at, dict(at=path[-1]-.38*delta[-1], yaw=heads[-1])


def low_hands(args, run, place, ground, put):
    """Guide the hands in world space as the torso folds and rises.

    A relaxed arm follows the trunk. At the bottom of a squat that can
    whip the palm through the last part of the arc or into a low box.
    """
    poses = args["poses"]
    i = run["keys"][0]
    later = poses[run["later"]] if run["later"] is not None else {}
    hands = run["spots"][0] if run.get("both") else {run["side"]: run["points"][0]}
    for side, spot in hands.items():
        hand = side+"Hand"
        if ways.occupied(args, side, i-1) or poses[i].get(hand, {}).get("space", "world") != "world":
            continue
        wide = .30 if run.get("both") else .20
        rest = ways.placed(place, .12, ground+.79, ways.SIDES[side]*wide)
        if spot[1]-ground < .35:
            put(poses[i]["frame"]-16, {hand: dict(position=((spot+rest)/2).tolist())})
            if later.get(hand, {}).get("relax") and later["frame"]-run["end"] >= 20:
                put((run["end"]+later["frame"])//2, {hand: dict(position=(.4*spot+.6*np.array(rest)).tolist())})


def swings(stepped):
    """Shorten generated swings on brisk legs and tuck elbows in a passage.

    The actual footfalls, including any extra step chosen by the gait, are
    known only here. Preserve the opposing rhythm and every authored key.
    """
    poses = {p["frame"]: p for p in stepped["poses"]}
    for gait in stepped.get("gait", ()):
        if early := stepped.get("_early", {}).get(gait["endFrame"]):
            anticipate(poses, gait, early)
        first = gait["startFrame"]
        if first not in stepped["_approaches"]:
            continue
        tight = stepped["_approaches"][first] == TUCKED
        path = np.array(gait["pelvis"])[:, [0, 2]]
        # A swinging hand is also carried by the turning pelvis.
        angular = np.abs(np.diff(np.unwrap(np.radians(gait["heading"]))))
        pace = (np.linalg.norm(np.diff(path, axis=0), axis=1)+.22*angular)*ways.FPS
        previous = first
        for _, frame in gait["falls"]:
            peak = pace[previous-first:frame-first].max(initial=0.)
            # Smooth interpolation peaks at 1.5 times the average speed.
            # Leave some of the hand's speed for the sweep of the torso.
            # In open space allow for the elbow absorbing part of a
            # slow swing at full extension. Keep the clearance by walls.
            limit = 2.4 if peak < 1.3 else 2.1
            arc = np.clip((limit-peak)*(frame-previous)/(3*ways.FPS), .02, .18)
            previous = frame
            for side, sign in ways.SIDES.items():
                hand = poses[frame].get(side+"Hand", {})
                if not hand.get("swings"):
                    continue
                x, y, z = hand["position"]
                if tight:
                    hand.update(position=[sign*.16, -.19, .19+np.sign(z-.10)*.06], swivelDegrees=-30.)
                else:
                    swing = (z-.08)*(1.12 if peak < 1.3 and not stepped.get("obstacles") else 1.)
                    hand["position"] = [x, y, float(.08+np.clip(swing, -arc, arc))]
    if "_early" in stepped:
        stepped["poses"] = [poses[t] for t in sorted(poses)]


def anticipate(poses, gait, row):
    """Move only generated rests, measured from the actual last landing.
    Do this after expansion so an arm cue cannot split a walk in two.
    """
    if not gait["falls"]:
        return
    end, land = gait["endFrame"], gait["falls"][-1][1]
    start = gait["startFrame"]
    goal = poses[row["startFrame"]]
    if (goal.get("spine", {}).get("leanDegrees") and land-4 > start
            and poses[end].get("spine", {}).get("leanDegrees") == 0):
        at = land-4
        cue = poses.setdefault(at, dict(frame=at, auto=True))
        cue["spine"] = dict({"leanDegrees": 0.}, **cue.get("spine", {}))
        poses[end]["spine"] = {k: v for k, v in poses[end]["spine"].items() if k != "leanDegrees"}
    for side, sign in ways.SIDES.items():
        key = side+"Hand"
        at = land-row["walk"]["overlap"]
        if (at <= start or row["part"] not in (side+"-hand", "both-hands") or "position" not in goal.get(key, {}) or
                any(key in pose and not pose[key].get("swings") for t, pose in poses.items() if at <= t < end) or
                poses[end].get(key) != dict(relax=True)):
            continue
        for t, pose in poses.items():
            if t == end or start < t < end and t > at-8 and pose.get(key, {}).get("swings"):
                pose.pop(key, None)
        poses.setdefault(at, dict(frame=at, auto=True))[key] = dict(space="pelvis", position=[sign*.21, -.18, .12], swings=True)


def busy(args, run):
    """An existing hold is the author's decision. Never transfer it on their behalf."""
    for i in run["keys"]:
        if note := occupied(args, args["poses"][i], run):
            return note
    return ""


def occupied(args, pose, run):
    frame = pose["frame"]
    for obj in args.get("objects", ()):
        for hold in obj.get("held", ()):
            side, _, limb = hold["joint"].partition("-")
            if limb != "hand" or not hold["startFrame"] < frame < hold["endFrame"]:
                continue
            if not run.get("both") and side != run["side"]:
                continue
            hand = pose.get(side+"Hand", {})
            space = hand.get("space", "world")
            if "position" not in hand or space in ("chest", "pelvis", obj["name"]):
                continue
            if any(c["joint"] == hold["joint"] and c.get("object") == obj["name"] and c["startFrame"] <= frame < c["endFrame"] for c in args.get("contacts", ())):
                continue
            # Moving a grip after its pickup can itself be the intended
            # carry. A different object, contact or fresh grip is new work.
            pickup = any(p["frame"] == hold["startFrame"] and "position" in p.get(side+"Hand", {}) for p in args["poses"])
            if pickup and space == "world" and hand.get("fingers") != "grip" and not any(
                    c["joint"] == hold["joint"] and c["startFrame"] == frame for c in args.get("contacts", ())):
                continue
            return f"At frame {frame} the {side} hand still holds {obj['name']!r}. Put it down first or carry it with the other hand."
    return ""
