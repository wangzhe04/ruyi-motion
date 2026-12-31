"""How far a trunk has to turn until a hand gets to its place: the least turn, in the numbers that a pose writes.

"Move the pelvis or the target" says neither how far nor what else would help. People who cannot reach something lean first. The hips stay where
they are, so do the feet; the arm counts at nearly its full length. Nothing is said where a lean does not do it, where the numbers of a pose do not
stand for the body alone, or where the place comes along with the trunk."""
import numpy as np

import motion_on_clip

FIELDS = (("pelvis", "pitchDegrees"), ("spine", "leanDegrees"), ("spine", "sideDegrees"), ("spine", "twistDegrees"))
LOW, HIGH = np.array([-20., -20., -30., -40.]), np.array([70., 70., 30., 40.])
EASE = np.array([1., 1., .35, .5])          # How readily each of them turns, against bending forward.
MOST = 60.                                  # More than that in all is no lean any more: crouch, step closer, or take the other hand.
ASIDE = 25.                                 # The same for side and twist alone. A body that winds up for it looks worse than one that misses.
SMALL, ALIKE = np.array([3., 3., 5., 5.]), 12
KNEE = .2                                   # metres above the ground: lower than that somebody kneels
STRAIGHT, LIFTS, UP = .985, .02, .035       # Of the arm. Metres that the solver gets out of the shoulder itself, once the trunk helps: more with the arm up.
SHORT = .02                                 # metres that a hand may miss without a word
FEW = 6                                     # poses that a sentence lists one by one


def heading(turned):
    """Degrees that a pelvis faces. Seen from above, a body that lies has its front in the floor or the sky, and the head tells it."""
    ahead = turned[:, 2]
    if abs(ahead[1]) < .94:
        return np.degrees(np.arctan2(ahead[0], ahead[2]))
    down = -np.sign(ahead[1])
    return np.degrees(np.arctan2(down*turned[0, 1], down*turned[2, 1]))


def shoulders(tracks, frame, sides):
    """Where the shoulders are for a pelvis and a trunk with other angles, for any number of rows of FIELDS at once, and the row of now.
    The trunk turns in its three joints as the solver turns it. What else is in it, and what lies above, keeps its shape."""
    from motion_keys_solve import SIDES, SPINE, body, inv, matrix, vector
    joints, turned = tracks["posed_joints"][frame], tracks["global_rot_mats"][frame]
    yaw, chain = heading(turned[0]), [0, *SPINE]
    level = inv(body(yaw)) @ turned[0]
    pitch, roll = np.degrees(np.arctan2(-level[1, 2], np.hypot(level[0, 2], level[2, 2]))), np.degrees(np.arctan2(level[1, 0], level[1, 1]))
    twist, lean, aside = motion_on_clip.reading((inv(turned[0]) @ turned[chain[-1]])[None])[0]
    now, share = np.array([pitch, lean, aside, twist]), list(SPINE.values())
    bent = lambda rows: vector(body(rows[:, 3], rows[:, 1], rows[:, 2]))      # noqa: E731
    base = inv(body(yaw, pitch, roll)) @ turned[0]
    under = [inv(matrix(bent(now[None])[0]*part)) @ inv(turned[a]) @ turned[b] for a, b, part in zip(chain, chain[1:], share)]
    links = [inv(turned[a]) @ (joints[b]-joints[a]) for a, b in zip(chain, chain[1:])]
    tops = np.stack([inv(turned[chain[-1]]) @ (joints[SIDES[side]["arm"][1]]-joints[chain[-1]]) for side in sides])

    def at(rows):
        rows = np.atleast_2d(rows)
        here, place, turns = body(yaw, rows[:, 0], roll) @ base, np.tile(joints[0], (len(rows), 1)), bent(rows)
        for link, part, rest in zip(links, share, under):
            place, here = place+here @ link, here @ matrix(turns*part) @ rest
        return place[:, None]+tops @ here.swapaxes(-1, -2)
    return at, now


def least(tracks, rest, frame, short, kept=(), ground=0.):
    """The whole degrees of FIELDS (None where nothing changes) that take each hand of `short` (side: vector, metres) that much further with the least turn,
    and what is then left of a row like that. The hands `kept` stay where they are, as far as they get there now. None if a lean alone does not do it."""
    from motion_keys_solve import SIDES
    sides = [*short, *(side for side in kept if side not in short)]
    at, now = shoulders(tracks, frame, sides)
    arms = [SIDES[side]["arm"] for side in sides]
    places = np.stack([tracks["posed_joints"][frame, arm[3]]+short.get(side, 0.) for side, arm in zip(sides, arms)])
    reach = np.array([STRAIGHT*(np.linalg.norm(rest[arm[2]])+np.linalg.norm(rest[arm[3]])) for arm in arms])
    up = places[:, 1]-at(now)[0, :, 1] > .5*reach
    gives, asked = np.where(up, UP, LIFTS), np.array([side in short for side in sides])
    plain = lambda rows: np.linalg.norm(places-at(rows), axis=-1)-reach-gives      # noqa: E731
    allowed = np.where(asked, 0., np.maximum(0., plain(now)[0]))
    gaps = lambda rows: plain(rows)-allowed      # noqa: E731
    left = lambda row: float(gaps(np.array([v if s is None else s for s, v in zip(row, now)], float)).max())      # noqa: E731
    spare = np.where(asked, np.where(up, gives/2., gives), 0.)      # The shoulder should not have to do all it can.
    low, high, free = np.minimum(LOW, now), np.maximum(HIGH, now), np.ones(4, bool)
    low[2:], high[2:] = np.maximum(low[2:], now[2:]-ASIDE), np.minimum(high[2:], now[2:]+ASIDE)
    # Hips that tip over a knee on the ground push it into the floor. There only the spine bends.
    free[0] = all(tracks["posed_joints"][frame, row["leg"][1], 1] > ground+KNEE for row in SIDES.values())
    steps = np.concatenate((np.eye(4), -np.eye(4)))
    for turn_all in (True, False):
        angles = now.copy()
        for _ in range(15):
            far = gaps(angles)[0]+spare
            if (far <= 0.).all():
                break
            around = gaps(angles+steps)
            slope = ((around[:4]-around[4:])/2.).T[far > 0.]
            push = far[far > 0.] @ slope
            slope = slope*(free & ~((angles <= low) & (push > 0) | (angles >= high) & (push < 0)))
            square = slope*EASE @ slope.T
            if np.trace(square) < 1e-9:
                break
            move = -EASE*(slope.T @ np.linalg.solve(square+np.eye(len(square))*1e-3*np.trace(square), far[far > 0.]))
            move = move*min(1., 15./max(1e-9, np.abs(move).max()))
            # Below a raised arm a shoulder moves in a curve: a step that goes too far gains nothing.
            tries = np.clip(angles+move*np.array([[1.], [.5], [.25], [.1]]), low, high)
            then = (gaps(tries)+spare).max(axis=1)
            if then.min() > far.max()-1e-4:
                break
            angles = tries[then.argmin()]
        if turn_all:
            free &= np.abs(angles-now) >= SMALL              # Nobody writes a twist of two degrees. The others make up for it.
            if not free.any():
                free[np.abs(angles-now).argmax()] = True
    turn = np.where(free, angles-now, 0.)
    whole = np.where(free, np.sign(turn)*np.ceil(np.sign(turn)*angles-.1), now)
    if gaps(whole).max() > 0. or not turn.any() or np.abs(whole-now).sum() > MOST or np.abs(whole-now)[2:].sum() > ASIDE:
        return None
    return [int(v) if t else None for v, t in zip(whole, free)], left, [int(round(v)) for v in now]


def goes_along(args, side, frame):
    """Whether the place of this hand is one on the body, or on something that a hand holds. None if no pose sends it anywhere."""
    key = side+"Hand"
    row = next((row[key] for row in reversed(args["poses"]) if row["frame"] <= frame and key in row), {})
    space = row.get("space", "world") if "position" in row else None
    return space and (space in ("pelvis", "chest") or any(thing["name"] == space and "held" in thing for thing in args.get("objects", ())))


def plain(row):
    """Whether the degrees that this pose writes are those of the body, and nobody else finds its pelvis."""
    return "way" not in row and ("pose" not in row or "preset" not in row["pose"] and row["pose"].get("degrees") == "written")


def plan(args, tracks, rest, astray, passed=()):
    """What advice() says for all hands of a take, so that two hands never ask one trunk for different numbers.
    astray: how far each hand is from its place in every frame, by joint. passed: (side, frame) where somebody else has the word."""
    off = {side: astray[side+"-hand"] for side in ("left", "right") if side+"-hand" in astray}
    own = [row for row in args["poses"] if "auto" not in row]
    # Whoever goes over the head counts whole turns there. No lean replaces them.
    if any(abs(row.get("pelvis", {}).get(name, 0.)) > 90. for row in own for name in ("pitchDegrees", "rollDegrees")):
        return {}
    told = {row["frame"]: {side: goes_along(args, side, row["frame"]) for side in off} for row in own}
    # A hand that no pose has sent anywhere yet is only on its way.
    short = {f: {side: way[f] for side, way in off.items() if told[f][side] is not None and np.linalg.norm(way[f]) > SHORT} for f in told}
    rows = {row["frame"]: row for row in own}
    found, given = {}, sorted(frame for frame, sides in short.items() if sides)
    # One stretch of short poses stands or falls together: half of the numbers would leave the hand short all the same.
    order, stretches = sorted(rows), [[]]
    for frame in order:
        if short[frame]:
            stretches[-1].append(frame)
        elif stretches[-1]:
            stretches.append([])
    for stretch in stretches:
        solved = {}
        for frame in stretch:
            sides, still = short[frame], [side for side in off if told[frame][side] is False]
            if (not plain(rows[frame]) or any(side not in still or (side, frame) in passed for side in sides)
                    or not (answer := least(tracks, rest, frame, sides, still, args.get("groundMetres", 0.)))):
                break
            solved[frame] = answer
        else:
            found.update(solved)
    groups, open_ = [], sorted(found, key=lambda f: -sum(abs(v) for v in found[f][0] if v is not None))
    while open_:
        said = found[open_[0]][0]
        near = [f for f in open_ if f == open_[0] or found[f][1](said) <= max(-.75*LIFTS, found[f][1](found[f][0])) and all(abs((a or 0)-(b or 0)) <= ALIKE for a, b in zip(said, found[f][0]))]
        groups.append((near, said))
        open_ = [f for f in open_ if f not in near]
    result, moved = {}, set()
    said = {frame: row for frames, row in groups for frame in frames}
    for i, frame in enumerate(order):
        # What a pose writes stays until another one writes it. The next pose takes back what it does not need itself.
        mine = {k: v for k, v in enumerate(said.get(frame, ())) if v is not None}
        back = {}
        for k in moved-set(mine):
            part, name = FIELDS[k]
            if name not in rows[frame].get(part, {}):
                back[k] = found[frame][2][k] if frame in found else int(round(shoulders(tracks, frame, ("left",))[1][k])) if plain(rows[frame]) else None
        back = {k: v for k, v in back.items() if v is not None}
        moved = set(mine)
        if mine or back:
            result[frame] = dict(mine=mine, back=back)
    return dict(rows=result, given=given)


def written(numbers):
    parts = {}
    for k, value in sorted(numbers.items()):
        parts.setdefault(FIELDS[k][0], {})[FIELDS[k][1]] = value
    return parts


def listed(numbers):
    return ", ".join(f"{part}.{name} {value}" for part, row in written(numbers).items() for name, value in row.items())


def at_frames(frames):
    if len(frames) > FEW:
        return f"in {len(frames)} poses from {frames[0]} to {frames[-1]} (reach.write lists them)"
    return f"in the pose{'s' if len(frames) > 1 else ''} at "+" and ".join(filter(None, (", ".join(map(str, frames[:-1])), str(frames[-1]))))


def advice(planned, side, first, end):
    """(sentence, poses to write) for a hand that stays short in the frames [first, end). Empty if leaning does not get it there."""
    rows, mine = planned.get("rows", {}), []
    for frame in planned.get("given", ()):
        if first <= frame < end:
            if not rows.get(frame, {}).get("mine"):
                return "", []
            mine.append(frame)
    if not mine:
        return "", []
    after = next((frame for frame in sorted(rows) if frame > mine[-1]), None)
    if after is not None and rows[after]["mine"]:
        after = None                                  # The other hand goes on from there. Its own sentence says how it ends.
    groups = {}
    for frame in mine:
        groups.setdefault(tuple(sorted({**rows[frame]["back"], **rows[frame]["mine"]}.items())), []).append(frame)
    if len(groups) > 3:
        return "", []
    told = "; ".join(f"{listed(dict(numbers))} {at_frames(frames)}" for numbers, frames in sorted(groups.items(), key=lambda item: item[1]))
    back = f", and {listed(rows[after]['back'])} again at {after}" if after is not None else ""
    write = [dict(frame=frame, **written({**rows[frame]["back"], **rows[frame]["mine"]})) for frame in [*mine, *([after] if after is not None else [])]]
    return f"Lean towards it, the hips and feet can stay: write {told}{back}. ", write
