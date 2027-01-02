"""Footing for an automatic reach, and a clear walk from the preceding stance."""
import heapq

import numpy as np

import motion_ways as ways


def shortest(start, goals, boxes, room=.32):
    """Shortest visible path to each goal. A taut path only bends at exposed corners.

    Work in the horizontal plane of the reference skeleton. Leave room beyond the
    body's radius for the swing of the arms and the gait's rounding of each corner.
    """
    if not boxes:
        return [[start, end] for end in goals]
    low, high = (np.array(rows) for rows in list(zip(*boxes))[:2])
    gap = np.maximum(low-start, start-high).max(axis=1)
    radius = np.clip(gap, ways.ROOM, room)[:, None]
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
    return shortest(start, goals, boxes, ways.ROOM) if not any(paths) and room > ways.ROOM else paths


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
    if far < .35 or far < .85 and abs(bearing) <= 45 or not -.1 <= real[0] <= 1.1 and not boxes:
        return None
    # Targets are palms. The wrist is several centimetres nearer, especially for a low reach.
    forward = .50 if real[0] >= .8 else .55
    arm = 0. if run.get("apart") else ways.SIDES[run["side"]]*ways.SHOULDER
    direct = bearing-np.degrees(np.arctan2(arm, forward))
    direct = (direct+180) % 360-180
    # Prefer the present facing for a forward reach. Along a table the direct
    # approach may be inside the table, so try the other sides of the target.
    turns = [0.] if abs(bearing) <= 45 else [direct]
    if boxes:
        turns += [angle for angle in (0., direct, -90., 90., 180.) if angle not in turns]
    goals = [goal-ways.turned((arm, forward), stand["yaw"]+turn) for turn in turns]
    for end in goals:
        if np.linalg.norm(end-start) < .149:
            end[:] = start
    paths = shortest(start, goals, boxes)
    possible = [(np.linalg.norm(np.diff(path, axis=0), axis=1).sum(), k) for k, path in enumerate(paths) if path]
    if not possible:
        return None
    distance, k = min(possible)
    path, turn = paths[k], turns[k]
    if not -.1 <= real[0] <= 1.1 and len(path) == 2:
        return None
    if distance < .1 and abs(turn) < 20:
        return None
    yaw = stand["yaw"]+turn
    if abs(yaw) > 720:
        return None
    there = dict(stand, at=path[-1], yaw=yaw, feet={})
    place = ways.footings(run["points"], real, there, run["side"], seconds, True, (), run.get("apart"))[0]
    stride = ways.SIDEWAYS if abs(bearing) > 60 and abs(turn) < 30 else ways.STEP
    # A sideways gait opens one foot and closes the other. Leave the final frames
    # for the reach, so a hand above a table never interrupts a group of steps.
    settle = 15 if real[0] < .8 else 10
    duration = max(float(ways.travel(distance, abs(turn)))*ways.FPS,
                   8+16*np.ceil(distance/.45-.15) if stride == ways.SIDEWAYS else 0.)
    need = int(np.ceil(duration))+settle
    if far < .85 and available < need:
        return None
    return dict(place, shift=float(distance), turn=abs(turn), stride=stride, path=path, approach=settle, need=need)


def corners(place, start, end):
    """Frame, position and heading along the way. The gait interpolates the turns."""
    path = place["path"]
    if len(path) <= 2:
        return
    delta = np.diff(path, axis=0)
    length = np.linalg.norm(delta, axis=1)
    frames = start+np.rint(np.cumsum(length)/length.sum()*(end-start)).astype(int)
    heads = np.degrees(np.unwrap(np.arctan2(*delta.T)))
    # Face along the first and last legs within a step. Interpolating just
    # between bisectors at the corners makes the legs cross on a diagonal.
    if length[0] > .8:
        yield start+round(.38*(frames[0]-start)), dict(at=path[0]+.38*delta[0], yaw=heads[0])
    for i, point in enumerate(path[1:-1]):
        yield int(frames[i]), dict(at=point, yaw=(heads[i]+heads[i+1])/2)
    if length[-1] > .8:
        yield end-round(.38*(end-frames[-2])), dict(at=path[-1]-.38*delta[-1], yaw=heads[-1])


def busy(args, run):
    """An existing hold is the author's decision. Never transfer it on their behalf."""
    if not run.get("both"):
        return ""
    pose = args["poses"][run["keys"][0]]
    frame = pose["frame"]
    for obj in args.get("objects", ()):
        for hold in obj.get("held", ()):
            side, _, limb = hold["joint"].partition("-")
            if limb != "hand" or not hold["startFrame"] < frame < hold["endFrame"]:
                continue
            hand = pose.get(side+"Hand", {})
            if "position" not in hand or hand.get("space", "world") != "world":
                continue
            if any(c.get("object") == obj["name"] and c["startFrame"] <= frame < c["endFrame"] for c in args.get("contacts", ())):
                continue
            return f"At frame {frame} the {side} hand still holds {obj['name']!r}. Put it down first or carry it with the other hand."
    return ""
