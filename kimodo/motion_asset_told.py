"""What came in with a file, in facts that somebody can judge who sees no picture: how long, how many people, what the body does from where to where, where its feet stand,
how high its hands go, which bones were guessed and what the file does not have. Metres and seconds of the master. It faces wherever it looks at the start."""
import numpy as np

import motion_asset_mend as mend

FPS = 30
WALK, RUN = .35, 2.3                           # Metres per second over most of a second.
LOW, FLAT, BOWED = .74, .42, 32.               # Height of the pelvis of somebody who no longer stands, and of one who lies, in standing heights. Degrees of a trunk that bends over.
UP, SHORT, MOST = .05, 9, 10                   # Metres of both soles above the floor for a body in the air. Frames that count as something of their own, and how many of those are told.
KNEE = .2                                      # Metres of a knee over the floor that somebody kneels on.


def _smooth(track, wide=11):
    wide = min(wide, 2*(len(track)//2)-1)
    if wide < 3:
        return track
    return np.convolve(np.pad(track, wide//2, mode="edge"), np.ones(wide)/wide, "valid")


def _phases(xyz, low, names, contacts):
    """[first, end), word: what the body does, one after the other."""
    at = lambda name: xyz[:, names.index(name)]  # noqa: E731
    hips, neck = at("Hips"), at("Neck1")
    tall = np.linalg.norm(at("LeftLeg")-at("LeftShin"), axis=1).mean()+np.linalg.norm(at("LeftShin")-at("LeftFoot"), axis=1).mean()+.16
    high, way = hips[:, 1]/tall, neck-hips
    lean = np.degrees(np.arccos(np.clip(way[:, 1]/np.linalg.norm(way, axis=1), -1, 1)))
    step = np.gradient(hips[:, [0, 2]], axis=0)*FPS if len(xyz) > 1 else np.zeros((1, 2))
    pace = np.hypot(_smooth(step[:, 0], 21), _smooth(step[:, 1], 21))
    knees = np.minimum(at("LeftShin")[:, 1], at("RightShin")[:, 1])
    supported = np.zeros(len(low), bool)
    for _, a, b, _ in contacts:
        supported[a:b] = True
    raised = low.min(axis=1) > UP
    flight = np.zeros(len(low), bool)
    for a, b in mend._runs(raised & ~supported):
        if b-a <= FPS and a and b < len(low) and high[a:b].min() > LOW and hips[a:b, 1].max() > max(hips[a-1, 1], hips[b, 1])+.03:
            flight[a:b] = True
    word = np.select([flight, raised & supported, raised, (high < FLAT) & (lean > 55), (high < LOW) & (knees < KNEE), high < LOW, pace > RUN, pace > WALK, lean > BOWED],
                     ["is in the air", "stands or moves higher", "has both feet off the floor", "lies or crawls", "kneels", "sits or squats", "runs", "walks", "bends over"], "stands")
    rows = [[a, b, str(word[a])] for a, b in zip(*(lambda e: (np.r_[0, e], np.r_[e, len(word)]))(np.flatnonzero(word[1:] != word[:-1])+1))]
    # What is over in a moment belongs to what is around it, but for a jump.
    while len(rows) > 1:
        # Never extend a flight into planted frames or merge two jumps.
        lengths = [SHORT if name == "is in the air" or any(row[2] == "is in the air" for row in rows[max(0, i-1):i+2]) else b-a
                   for i, (a, b, name) in enumerate(rows)]
        k = int(np.argmin(lengths))
        if lengths[k] >= SHORT:
            break
        near = k-1 if k == len(rows)-1 or k and rows[k-1][1]-rows[k-1][0] >= rows[k+1][1]-rows[k+1][0] else k+1
        rows[near][0], rows[near][1] = min(rows[near][0], rows[k][0]), max(rows[near][1], rows[k][1])
        rows.pop(k)
        for i in range(len(rows)-1, 0, -1):
            if rows[i][2] == rows[i-1][2]:
                rows[i-1][1] = rows.pop(i)[1]
    return [(int(a), int(b), name) for a, b, name in rows]


def _seconds(frame):
    return round(frame/FPS, 2)


def _way(ahead, left):
    """A distance over the ground in words, as the body sees it at the start."""
    parts = [f"{abs(ahead):.1f} m {'ahead' if ahead > 0 else 'back'}"] if abs(ahead) >= .1 else []
    parts += [f"{abs(left):.1f} m to its {'left' if left > 0 else 'right'}"] if abs(left) >= .1 else []
    return " and ".join(parts)


def facts(data, report, values, sk):
    """The field cameIn of an import. values: the channels of the master, report: what the transfer said about the rig."""
    names, xyz, meta = list(sk.bone_order_names), np.asarray(values["posed_joints"], float), data.get("meta", {})
    low, feet = mend.soles(np.asarray(values["local_rot_mats"], float), np.asarray(values["root_positions"], float), sk)
    ground = report["groundOffsetMetres"]
    n = len(xyz)
    contacts = mend.stands(low, feet, xyz[:, 0, 1])
    phases = _phases(xyz-[0., ground, 0.], low-ground, names, contacts)
    hips, turned = xyz[:, 0], np.asarray(values["global_rot_mats"][:, 0], float)
    # Over the shoulder line and not over the front, which points at the floor when somebody bends over.
    left = turned[:, :, 0]
    heading = np.unwrap(np.arctan2(-left[:, 2], left[:, 0]))
    gone, c, s = (hips[-1]-hips[0])[[0, 2]], np.cos(heading[0]), np.sin(heading[0])
    ahead, aside, turn = gone[0]*s+gone[1]*c, gone[0]*c-gone[1]*s, float(np.degrees(heading[-1]-heading[0]))
    hands = {}
    for side in ("left", "right"):
        track = xyz[:, names.index(side.capitalize()+"Hand"), 1]
        hands[side] = dict(highestMetres=round(float(track.max()), 2), atSecond=_seconds(int(track.argmax())), lowestMetres=round(float(track.min()), 2))
    stood = sorted((a, side, b, height) for side, a, b, height in contacts if b-a >= SHORT)
    places = [dict(foot=("left", "right")[side], seconds=[_seconds(a), _seconds(b)], atMetres=[round(float(v), 2) for v in np.median(feet[a:b, side, :, :][..., [0, 2]].mean(axis=1), axis=0)],
                   soleMetres=round(height, 3)) for a, side, b, height in stood]
    mapping = report["mapping"]
    armatures = meta.get("armatures", [])
    missing = [text for text, gone_ in (("fingers", not report["fingerJoints"]), ("some fingers", 0 < report["fingerJoints"] < 30), ("toes", not {"lefttoes", "righttoes"} <= mapping.keys()),
                                        ("neck", "neck" not in mapping), ("spine", not {"spine", "chest"} & mapping.keys())) if gone_]
    guessed = sorted(set(report.get("guessed", ())))
    told = dict(seconds=_seconds(n-1), frames=n, sourceFrames=len(data["frames"]), sourceFps=data["fps"], people=1, **({"otherSkeletons": [name for name in armatures if name != meta.get("armature")]} if armatures else {}),
                moves=dict(aheadMetres=round(float(ahead), 2), leftMetres=round(float(aside), 2), pathMetres=round(float(np.linalg.norm(np.diff(hips[:, [0, 2]], axis=0), axis=1).sum()), 2),
                           turnDegrees=round(turn), hipsMetres=[round(float(v), 2) for v in (hips[0, 1], hips[:, 1].min(), hips[-1, 1])]),
                does=[dict(what=what, seconds=[_seconds(a), _seconds(b-1)]) for a, b, what in phases[:MOST]], **({"moreDoes": len(phases)-MOST} if len(phases) > MOST else {}),
                hands=hands, feetStand=places[:12], **({"moreStands": len(places)-12} if len(places) > 12 else {}), guessedBones=guessed, missing=missing)
    if ground:
        told.update(groundOffsetMetres=ground, lowestSoleMetres=round(float(low.min()), 4))
    return dict(told, text=_say(told, report))


def _say(told, report):
    """The same in a few sentences."""
    does = [f"{row['what']} ({row['seconds'][0]:g} to {row['seconds'][1]:g} s)" if len(told["does"]) > 1 else row["what"] for row in told["does"]]
    text = f"{told['seconds']:g} s, one person"
    if told.get("otherSkeletons"):
        text += f" of {1+len(told['otherSkeletons'])} skeletons in the file (import the others by armature)"
    text += f". It {', then '.join(does)}{' and goes on' if told.get('moreDoes') else ''}."
    way = _way(told["moves"]["aheadMetres"], told["moves"]["leftMetres"])
    turn = told["moves"]["turnDegrees"]
    text += f" It ends {way} of where it began" if way else " It ends where it began"
    text += f", turned {abs(turn)} degrees to its {'left' if turn > 0 else 'right'}." if abs(turn) >= 10 else ", facing the same way."
    side = max(told["hands"], key=lambda key: told["hands"][key]["highestMetres"])
    text += f" The {side} hand is highest, {told['hands'][side]['highestMetres']:.2f} m at {told['hands'][side]['atSecond']:g} s."
    soles = report["soles"]
    if "groundOffsetMetres" in told:
        contact = "No steady contact" if soles["standMetres"] is None else "Steady contact"
        text += (f" {contact} was found at the estimated floor. With the {told['groundOffsetMetres']:+g} m offset,"
                 f" the lowest sole is {told['lowestSoleMetres']*100:.1f} cm relative to the floor.")
    elif soles["standMetres"] is None:
        text += " No steady foot contact on the floor was found."
    else:
        text += f" The soles stand {abs(soles['standMetres']*100):.1f} cm {'over' if soles['standMetres'] >= 0 else 'under'} the floor."
    if levels := soles.get("levels"):
        span = f"{levels[0]:.2f}" if len(levels) == 1 else f"{levels[0]:.2f} to {levels[-1]:.2f}"
        text += f" Feet rest {span} m higher."
    if told["guessedBones"]:
        text += f" Guessed by shape: {', '.join(told['guessedBones'][:12])}{' and more' if len(told['guessedBones']) > 12 else ''}."
    return text+(f" Missing in the file: {', '.join(told['missing'])}." if told["missing"] else "")
