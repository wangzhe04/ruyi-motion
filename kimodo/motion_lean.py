"""How far a trunk has to turn until a hand gets to its place: the least turn, in the numbers that a pose writes.

"Move the pelvis or the target" says neither how far nor what else would help. People who cannot reach something lean first. The hips stay where
they are, so do the feet; the arm counts at nearly its full length."""
import numpy as np

import motion_on_clip

FIELDS = ("pitchDegrees", "leanDegrees", "sideDegrees", "twistDegrees")       # of the pelvis, then of the spine
LOW, HIGH = np.array([-20., -20., -30., -40.]), np.array([70., 70., 30., 40.])
EASE = np.array([1., 1., .35, .5])          # How readily each of them turns, against bending forward.
MOST = 60.                                  # More than that in all is no lean any more: crouch, step closer, or take the other hand.
ASIDE = 25.                                 # The same for side and twist alone. A body that winds up for it looks worse than one that misses.
SMALL, ALIKE = np.array([3., 3., 5., 5.]), 12
KNEE = .2                                   # metres above the ground: lower than that somebody kneels
STRAIGHT, LIFTS, UP = .985, .02, .035       # Of the arm. Metres that the solver gets out of the shoulder itself, once the trunk helps: more with the arm up.


def shoulder(tracks, frame, side):
    """Where the shoulder is for a pelvis and a trunk with other angles. What lies between them keeps its shape."""
    from motion_keys_solve import SIDES, body, inv
    joints, turned = tracks["posed_joints"][frame], tracks["global_rot_mats"][frame]
    ahead = turned[0][:, 2]
    pelvis, chest = turned[0], turned[3]
    yaw = np.degrees(np.arctan2(ahead[0], ahead[2])) if abs(ahead[1]) < .94 else np.degrees(np.arctan2(-turned[0][0, 1], -turned[0][2, 1])*np.sign(ahead[1]))
    level = inv(body(yaw)) @ pelvis
    pitch, roll = np.degrees(np.arctan2(-level[1, 2], np.hypot(level[0, 2], level[2, 2]))), np.degrees(np.arctan2(level[1, 0], level[1, 1]))
    twist, lean, aside = motion_on_clip.reading((inv(pelvis) @ chest)[None])[0]
    low, top = pelvis.T @ (joints[1]-joints[0]), chest.T @ (joints[SIDES[side]["arm"][1]]-joints[1])
    now = np.array([pitch, lean, aside, twist])
    base, trunk = body(yaw, pitch, roll).T @ pelvis, body(twist, lean, aside).T @ (inv(pelvis) @ chest)

    def at(angles):
        hips = body(yaw, angles[0], roll) @ base
        return joints[0]+hips @ low+hips @ body(angles[3], angles[1], angles[2]) @ trunk @ top
    return at, now


def least(tracks, rest, frame, side, short, ground=0.):
    """The whole degrees of FIELDS (None where nothing changes) that take this hand `short` (a vector, metres) further with the least turn, and what is
    then left, against what the shoulder gives, as a function of such a row. None if a lean alone does not do it."""
    from motion_keys_solve import SIDES
    _, upper, lower, hand = SIDES[side]["arm"]
    at, now = shoulder(tracks, frame, side)
    place = tracks["posed_joints"][frame, hand]+short
    arm = STRAIGHT*(np.linalg.norm(rest[lower])+np.linalg.norm(rest[hand]))
    up = place[1]-at(now)[1] > .5*arm
    gives = UP if up else LIFTS
    gap = lambda angles: float(np.linalg.norm(place-at(angles))-arm-gives)      # noqa: E731
    left = lambda row: gap(np.array([v if s is None else s for s, v in zip(row, now)], float))      # noqa: E731
    low, high, free = np.minimum(LOW, now), np.maximum(HIGH, now), np.ones(4, bool)
    low[2:], high[2:] = np.maximum(low[2:], now[2:]-ASIDE), np.minimum(high[2:], now[2:]+ASIDE)
    # Hips that tip over a knee on the ground push it into the floor. There only the spine bends.
    free[0] = all(tracks["posed_joints"][frame, row["leg"][1], 1] > ground+KNEE for row in SIDES.values())
    for turn_all in (True, False):
        angles = now.copy()
        for _ in range(15):
            far = gap(angles)+(gives/2. if up else gives)       # The shoulder should not have to do all it can.
            if far <= 0.:
                break
            slope = np.array([gap(angles+step)-gap(angles-step) for step in np.eye(4)])/2.
            slope[~free | (angles <= low) & (slope > 0) | (angles >= high) & (slope < 0)] = 0.
            if EASE*slope @ slope < 1e-9:
                break
            move = -EASE*slope*far/(EASE*slope @ slope)
            move = move*min(1., 15./max(1e-9, np.abs(move).max()))
            # Below a raised arm a shoulder moves in a curve: a step that goes too far gains nothing.
            tries = [np.clip(angles+move*part, low, high) for part in (1., .5, .25, .1)]
            best = min(tries, key=gap)
            if gap(best) > gap(angles)-1e-4:
                break
            angles = tries[0] if gap(tries[0]) <= 0. else best
        if turn_all:
            free &= np.abs(angles-now) >= SMALL              # Nobody writes a twist of two degrees. The others make up for it.
            if not free.any():
                free[np.abs(angles-now).argmax()] = True
    turn = np.where(free, angles-now, 0.)
    whole = np.where(free, np.sign(turn)*np.ceil(np.sign(turn)*angles-.1), now)
    if gap(whole) > 0. or not turn.any() or np.abs(whole-now).sum() > MOST or np.abs(whole-now)[2:].sum() > ASIDE:
        return None
    return [int(v) if t else None for v, t in zip(whole, free)], left


def advice(args, tracks, rest, off, side, first, end, peak):
    """(sentence, poses to write) for a hand that stays short in the frames [first, end), most at `peak`. Empty if leaning does not get it there.
    Neighbouring poses share their numbers where these do for all of them."""
    key = side+"Hand"
    poses = [row["frame"] for row in args["poses"] if first <= row["frame"] < end and np.linalg.norm(off[row["frame"]]) > .02 and any(part in row for part in (key, "pelvis", "spine"))]
    found = {frame: least(tracks, rest, frame, side, off[frame], args.get("groundMetres", 0.)) for frame in poses}
    if not found or not all(found.values()):
        return "", []
    size = lambda row: sum(abs(v) for v in row if v is not None)      # noqa: E731
    groups, open_ = [], sorted(poses, key=lambda f: -size(found[f][0]))
    while open_:
        said = found[open_[0]][0]
        near = [f for f in open_ if f == open_[0] or found[f][1](said) <= max(-.75*LIFTS, found[f][1](found[f][0])) and all(abs((a or 0)-(b or 0)) <= ALIKE for a, b in zip(said, found[f][0]))]
        groups.append((sorted(near), said))
        open_ = [f for f in open_ if f not in near]
    if len(groups) > 3:
        return "", []
    write, told = [], []
    for frames, said in sorted(groups):
        parts = {part: row for part, some in (("pelvis", (0,)), ("spine", (1, 2, 3))) if (row := {FIELDS[k]: said[k] for k in some if said[k] is not None})}
        write += [dict(frame=f, **{part: dict(row) for part, row in parts.items()}) for f in frames]
        told.append(f"{', '.join(f'{part}.{name} {value}' for part, row in parts.items() for name, value in row.items())} in the pose{'s' if len(frames) > 1 else ''} at "
                    +(" and ".join(filter(None, (", ".join(map(str, frames[:-1])), str(frames[-1]))))))
    return f"Lean towards it, the hips and feet can stay: write {'; '.join(told)}. ", sorted(write, key=lambda row: row["frame"])
