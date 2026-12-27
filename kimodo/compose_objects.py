"""Things of key-pose jobs go on through motion_compose and motion_loop: in a hand while it holds them, in the world otherwise."""
import numpy as np
from scipy.spatial.transform import Rotation

FPS = 30
MOVED_METRES, MOVED_DEGREES = .05, 2.
TILTED_DEGREES = 10.                         # up to here two clips point a thing the same way
TURN_FRAMES, SHORT_FRAMES = 30, 10           # how long a thing takes to turn back in the hand, and what is a snatch
BODY = "the body does not walk through the scene as in the source"


def sample(r, p, s):
    """The pose at fractional frames s: rotations on the short arc, positions straight."""
    from compose import mix
    s = np.clip(s, 0, len(p)-1)
    i = np.floor(s).astype(int)
    j = np.minimum(i+1, len(p)-1)
    w = (s-i)[:, None]
    return mix(r[i], r[j], w), p[i]+(p[j]-p[i])*w


def owners(row, n):
    """Who has the thing in each source frame: a joint name or None. A hold that is passed on ends one frame late, as in the source."""
    held, out = row.get("held", ()), [None]*n
    for k, hold in enumerate(held):
        a, b = hold["startFrame"], min(hold["endFrame"], n)
        b += b < n and k+1 < len(held) and held[k+1]["startFrame"] == b
        out[a:b] = [hold["joint"]]*(b-a)
    return np.array(out, dtype=object)


def heading(r):
    return np.arctan2(r[:, 0, 2], r[:, 2, 2])


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def window(i, edits, seams, total, when):
    """The output frames this clip decides alone (a blend changes hands in its middle) and the source frame in each."""
    start = seams[i-1]["startFrame"] if i else 0
    lo = start+seams[i-1]["frames"]//2 if i else 0
    hi = seams[i]["startFrame"]+seams[i]["frames"]//2 if i < len(seams) else total
    t = np.arange(lo, hi)
    clip = edits[i]
    step = clip["sourceFps"]*clip.get("speed", 1)/FPS
    length = clip["endFrame"]-clip["startFrame"]-1
    s = np.minimum((t-start)*step, length*clip.get("repeat", 1))
    if clip.get("speed", 1) != 1:
        from compose import source_times
        s = source_times(length*clip.get("repeat", 1), clip["frames"], clip["sourceFps"], clip["speed"])[t-start]
    s = clip["startFrame"]+(s % length if "repeat" in clip else s)
    return t, (when[t] if when is not None and i == 0 else s)


def runs(mask, names):
    rows, a = [], None
    for k in range(len(mask)+1):
        if a is not None and (k == len(mask) or names[k] != names[a]):
            rows.append(dict(joint=names[a], startFrame=a, endFrame=k))
            a = None
        if a is None and k < len(mask) and mask[k]:
            a = k
    return rows


def tracks(file, count):
    """The saved things of a job with their places, checked, so that a damaged file cannot spoil a finished motion."""
    from plugin import read
    saved, found = read(file), {}
    for row in saved["objects"]:
        p, q = np.array(row["positions"], float), np.array(row["quaternions"], float)
        if p.shape != (count, 3) or q.shape != (count, 4) or not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError("wrong length")
        found[row["name"]] = Rotation.from_quat(q).as_matrix(), p
    return saved, found


def carry(edits, seams, values, sk, warnings, job, when=None, *, size=None):
    """Write job/objects.json with the things of every clip that comes from a job with things. Returns what was carried."""
    from engine import arrays
    from compose import skeleton
    import motion_origin
    from plugin import HOME, save
    from motion_keys_solve import carried_by, home_of, replay
    import motion_solids
    found = [(i, clip, origin) for i, clip in enumerate(edits) if (origin := motion_origin.of(clip["source"])) and origin.surrounded()]
    if not found:
        return None
    if sk.name != "somaskel77":
        warnings.append("Things held in a hand were left out because the output is not the 77 joint body of a key-pose job. "
                        "Compose that job alone, or with other 77 joint clips.")
        return None
    total, out = len(values["root_positions"]), replay(values, sk)
    rows, boxes, notes = {}, [], []
    for i, clip, origin in found:
        body = replay(arrays(HOME / clip["source"]), skeleton(77))
        try:
            data = tracks(origin.file, len(body["root_positions"]))[1] if origin.file else {}
            objects, obstacles, scale = origin.things()
        except (OSError, ValueError, LookupError, TypeError, AttributeError):
            notes.append(f"The things of clip {i+1} were left out because {clip['source'].rpartition('/')[0]}/objects.json is damaged. Solve that job again.")
            continue
        if origin.complaint and not any("held" in row or "origin" in row for row in objects):
            notes.append(f"The {origin.complaint.replace(' ', ' of clip '+str(i+1)+' ', 1)}, so its things are placed in the world, not in a hand.")
        if behind := origin.left_behind():
            notes.append(f"Clip {i+1} is one performer of a scene. {', '.join(behind[:6])} stayed behind, because others have it in their hands.")
        if size is not None and scale != size:
            notes.append(f"The things of clip {i+1} were left out: characterScale {scale:g} differs from {size:g} of the first "
                         "clip. Give the clips one characterScale.")
            continue
        size = scale
        t, s = window(i, edits, seams, total, when)
        if not len(t):
            continue
        there, here = carried_by(body, sk, size), carried_by(out, sk, size)
        # Where the pelvis went in this clip against where it was in the source: a rigid move, or something else.
        (rs, ps), (ro, po) = sample(*there("pelvis"), s), (here("pelvis")[0][t], here("pelvis")[1][t])
        yaw = wrap(heading(ro)-heading(rs))
        turn = Rotation.from_rotvec(np.stack((0*yaw, yaw, 0*yaw), -1)).as_matrix()
        shift = (po-np.einsum("nij,nj->ni", turn, ps))*[1, 0, 1]
        moved = (np.linalg.norm((shift-shift[0])[:, [0, 2]], axis=1).max() > MOVED_METRES
                 or np.degrees(abs(wrap(yaw-yaw[0])).max()) > MOVED_DEGREES)
        rigid = np.linalg.norm(shift[0]) < 1e-3 and abs(np.degrees(yaw[0])) < .1
        things = {row["name"]: row for row in objects}
        data = {name: track for name, track in data.items() if name in things or not origin.performer}
        new = {}
        for name, (r0, p0) in data.items():
            thing = things.get(name, {})
            r, p, who = place(r0, p0, thing, dict(t=t, s=s, there=there, here=here, turn=turn[0], shift=shift[0]))
            new[name] = put_down(rows, name, i, r, p, who, thing, home_of(thing), int(t[0]), notes, here)
            if moved and not any(who):
                notes.append(f"The thing {new[name]} stands in the world while {BODY}. It keeps the place it has in the source, "
                             "so check it, or place it again with scene.")
        lost, beside = [], []
        for box in obstacles:
            if "object" in box and box["object"] in new:
                row = rows[new[box["object"]]]
                # Boxes are written around the first place of the thing, and that is the one of the first clip that has it.
                off = row["origin"]-home_of(things.get(box["object"], {}))
                if not any(b["name"] == box["name"] and b.get("object") == row["name"] for b in boxes):
                    boxes.append(dict(motion_solids.moved(box, off), object=row["name"]))
            elif "object" not in box and not moved:
                # The clip as a whole was turned and set somewhere else, and what stands around it goes along.
                there = box if rigid else motion_solids.moved(box, shift[0], np.degrees(yaw[0]))
                same = next((b for b in boxes if b["name"] == box["name"] and "object" not in b), None)
                if same is None:
                    boxes.append(there)
                elif (gap := float(np.linalg.norm(motion_solids.Solid(same).middle-motion_solids.Solid(there).middle))) > MOVED_METRES:
                    beside.append((gap, box["name"]))
            elif "object" not in box:
                lost.append(box.get("name", "?"))
        if beside:
            gap, name = max(beside)
            notes.append(f"{name} of clip {i+1} stands {gap:.2f} m from where an earlier clip has it, so the clips do not meet in one scene. It stays where it was first. "
                         f"Let clip {i+1} begin where the one before it ends: the same pelvis and feet in the same scene, and alignHeading=false.")
        if lost:
            notes.append(f"What stands in the world of clip {i+1} was left out because {BODY} or the clip was moved: {', '.join(lost[:8])}"
                         f"{' and more' if len(lost) > 8 else ''}. Place it again with scene.")
    part = [f"{row['name']} (frames {row['lo']} to {row['lo']+len(row['p'])-1})" for row in rows.values() if len(row["p"]) < total]
    if part:
        notes.append(f"Things that belong to a part of the motion rest where they are before and after it: {', '.join(part[:8])}"
                     f"{' and more' if len(part) > 8 else ''}.")
    warnings.extend(notes if len(notes) <= 10 else notes[:9]+[f"{len(notes)-9} more notes about things are left out."])
    if not rows and not boxes:
        return None
    save(job / "objects.json", dict(schema="ruyi.motion.objects.v1", fps=FPS, frames=total, unit="m", up="Y", quaternionOrder="xyzw",
                                    characterScale=size, objects=[written(row, total) for row in rows.values()], obstacles=boxes))
    return [dict(name=row["name"], fromName=row["from"], clip=row["clip"], frames=[row["lo"], row["lo"]+len(row["p"])]) for row in rows.values()]


def hanging(thing):
    return {hold["joint"] for hold in thing.get("held", ()) if hold.get("hangs")}


def taken_over(old, r, who, thing, lo, clip, notes, here):
    """The clips may hold one thing turned differently about its long side. It comes over as it was and turns back in the hand within a second."""
    before, now = old["r"][-1], r[0]
    if who[0] not in hanging(thing) | old["hanging"]:
        # What hangs keeps upright while the wrist turns. Anything else goes with the hand.
        hand = here(who[0])[0]
        before, now = hand[lo-1].T @ before, hand[lo].T @ now
    gap = Rotation.from_matrix(now.T @ before)
    angle = np.degrees(gap.magnitude())
    if angle <= MOVED_DEGREES:
        return r
    long = np.array(thing.get("points") or (0., 0., 0.), float)
    long /= np.linalg.norm(long) or 1.
    pointed = long.any()
    if not pointed or np.degrees(np.arccos(np.clip(long @ gap.apply(long), -1., 1.))) > TILTED_DEGREES:
        if angle > TILTED_DEGREES:
            notes.append(f"{old['name']} turns by {angle:.0f} degrees in the {who[0]} at frame {lo}, where clip {clip} takes "
                         "over. Let both clips hold it alike, or blend where it is hard to see.")
        return r
    quat = gap.as_quat()
    roll = wrap(2*np.arctan2(quat[:3] @ long, quat[3]))
    span = min(TURN_FRAMES, next((k for k, joint in enumerate(who) if joint != who[0]), len(who)))
    if span < SHORT_FRAMES and abs(np.degrees(roll)) > TILTED_DEGREES:
        notes.append(f"{old['name']} turns by {abs(np.degrees(roll)):.0f} degrees about its long side within {span} frames from frame {lo}, "
                     f"because clip {clip} soon lets it go. Let both clips hold it alike, or start clip {clip} earlier.")
    left = np.clip(1-np.arange(len(r))/span, 0, 1)
    return r @ Rotation.from_rotvec((roll*left*left*(3-2*left))[:, None]*long).as_matrix()


def put_down(rows, name, i, r, p, who, thing, home, lo, notes, here):
    """The same thing in the next clip goes on, any other gets a row of its own. Returns its name."""
    old = next((row for row in reversed(rows.values()) if row["from"] == name and row["lo"]+len(row["p"]) == lo), None)
    if old and old["points"] == thing.get("points"):
        jump = float(np.linalg.norm(old["p"][-1]-p[0]))
        if old["who"][-1] and old["who"][-1] == who[0] or jump < MOVED_METRES:
            if jump > 2*MOVED_METRES:
                notes.append(f"{old['name']} changes its place in the {who[0]} by {jump:.2f} m at frame {lo}, where clip {i+1} takes over. "
                             "Let both clips hold it alike, or blend where it is hard to see.")
            turned = float(np.degrees(Rotation.from_matrix(old["r"][-1].T @ r[0]).magnitude()))
            if turned > 2*MOVED_DEGREES and not who[0] and not old["who"][-1]:
                notes.append(f"{old['name']} jumps by {turned:.0f} degrees at frame {lo}, where clip {i+1} takes over: it stands otherwise at the end of the clip "
                             "before. Cut where both have it alike, or let the second take begin with it as the first one leaves it.")
            if who[0] and old["who"][-1] == who[0]:
                r = taken_over(old, r, who, thing, lo, i+1, notes, here)
            old.update(r=np.concatenate((old["r"], r)), p=np.concatenate((old["p"], p)), who=np.concatenate((old["who"], who)),
                       hanging=old["hanging"] | hanging(thing))
            return old["name"]
    new, names = name, {row["name"] for row in rows.values()}
    if new in names:
        new = f"{name}-{i+1}"
    while new in names:
        new += "'"
    rows[new] = {"name": new, "from": name, "clip": i+1, "lo": lo, "r": r, "p": p, "who": who, "points": thing.get("points"), "origin": home,
                 "hanging": hanging(thing)}
    return new


def written(row, total):
    """One thing in the file. Outside its own part it rests."""
    lo, hi = row["lo"], row["lo"]+len(row["p"])
    pad = lambda x: np.concatenate((np.repeat(x[:1], lo, 0), x, np.repeat(x[-1:], total-hi, 0)))  # noqa: E731
    held = [dict(hold, startFrame=hold["startFrame"]+lo, endFrame=hold["endFrame"]+lo,
                 **({"hangs": True} if hold["joint"] in row["hanging"] else {})) for hold in runs(row["who"] != None, row["who"])]  # noqa: E711
    return dict(name=row["name"], positions=pad(row["p"]).round(6).tolist(), quaternions=Rotation.from_matrix(pad(row["r"])).as_quat().round(8).tolist(),
                ownFrames=[lo, hi], origin=row["origin"].tolist(), **({"points": row["points"]} if row["points"] else {}), **({"held": held} if held else {}))


def in_hands(r, p, who, fl, ce, s, t, at, r0, p0):
    """Put the thing back into the hand that holds it, in the hand of the output. Returns which frames that took."""
    mine = np.zeros(len(t), bool)
    for joint in sorted({j for j in who if j}):
        cr, cp = at["there"](joint)
        used = (who[fl] == joint) & (who[ce] == joint)
        lr, lp = sample(np.einsum("nji,njk->nik", cr, r0), np.einsum("nji,nj->ni", cr, p0-cp), s[used])
        hr, hp = (x[t[used]] for x in at["here"](joint))
        r[used], p[used] = hr @ lr, np.einsum("nij,nj->ni", hr, lp)+hp
        mine |= used
    return mine


def at_rest(r, p, world, mine, at):
    """Where the hand is not, the thing stays where it was left. The move that the hand made when it let go goes on."""
    from compose import mix
    sr, sp = world
    first, last = mine & ~np.r_[False, mine[:-1]], mine & ~np.r_[mine[1:], False]
    times = np.flatnonzero(first | last)
    if not len(times):
        return at["turn"] @ sr, sp @ at["turn"].T+at["shift"]
    turn = r[times] @ sr[times].swapaxes(-1, -2)
    move = p[times]-np.einsum("nij,nj->ni", turn, sp[times])
    near = np.interp(np.arange(len(r)), times, np.arange(len(times)))
    a = np.floor(near).astype(int)
    b = np.minimum(a+1, len(times)-1)
    w = (near-a)[:, None]
    d = mix(turn[a], turn[b], w)
    free = ~mine
    r, p = r.copy(), p.copy()
    r[free] = (d @ sr)[free]
    p[free] = (np.einsum("nij,nj->ni", d, sp)+move[a]+(move[b]-move[a])*w)[free]
    return r, p


def place(r0, p0, thing, at):
    """Where one thing is in the frames of its clip, and who holds it there."""
    s, who = np.clip(at["s"], 0, len(p0)-1), owners(thing, len(p0))
    # A frame that is one of the source needs no neighbour, which may belong to another hand.
    fl, ce = np.floor(s+1e-9).astype(int), np.ceil(s-1e-9).astype(int)
    world = sample(r0, p0, s)
    r, p = world[0].copy(), world[1].copy()
    mine = in_hands(r, p, who, fl, ce, s, at["t"], at, r0, p0)
    r, p = at_rest(r, p, world, mine, at)
    return r, p, np.where(mine, who[fl], None)
