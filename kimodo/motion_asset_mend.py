"""What a motion of another program needs before it is that of a body: a rest pose that stands, a spine without turned bones, elbows and knees that bend about their
hinge, a floor that one trembling toe does not move, and feet that stay where they stand.

Everything here is measured in the file itself, and whatever is changed is told. The source has Z up, as the reader gives it, the master Y up at 30 frames a second.
"""
import numpy as np
from scipy.spatial.transform import Rotation

import motion_editor_rig as rig

FPS = 30
UP = np.array([0., 0., 1.])
LEGS = tuple((side+a, side+b) for side in rig.SIDES for a, b in (("upperleg", "lowerleg"), ("lowerleg", "foot")))
# Degrees. Beyond these a rest pose is no standing body, and a clip that is measured from it comes in folded.
FOLDED = dict(trunk=35., bone=60., legs=45., twist=45.)
# From here on the legs of a rest pose stand so far apart, or its toes point so far up, that its feet may be tilted with them.
APART, TOES_UP = 15., 10.
# A frame in which somebody stands well enough to be measured from.
STANDS = dict(trunk=12., bone=40., legs=16., twist=25.)
LEVEL, SURE = 8., 10.                          # A sole that is tilted by less is left alone, and the frames have to agree this well about it.
ROUND, END, PAIR = 75., 130., 100.             # A spine bone so far from the middle of its neighbours, one at the end so far from its only one, and any two next to each other.
BENT, BEHIND = 25., 120.                       # Only a bent joint shows about which axis it bends, and one that is bent backwards does not.
EASY, FREE = 8., 12.                           # So much beside the hinge belongs to people: over the whole clip, and in single frames.
PRONE, SCREW = 95., 20.                        # What a forearm turns about itself at most, and a shin.
GENTLY = .03                                   # Metres that a foot is moved at most to stay where it stands. More shows, and is the fault of the file.
STILL, LEAST, SAME = .2, 4, .03                # A foot stands if it is slower than this for so many frames. Stands so near in height are on one floor.


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _unit(v):
    return v/np.maximum(_norm(v), 1e-12)[..., None]


def _between(a, b):
    """Degrees between directions."""
    return np.degrees(np.arctan2(_norm(np.cross(a, b)), np.sum(a*b, axis=-1)))


def _runs(mask):
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist()))


# ---- the rest pose ----------------------------------------------------------------------------------------------------

def shape(xyz, idx):
    """How far these poses are from an upright body, in degrees: trunk (hips to neck), its worst bone, the worst part of a leg, the hips against the shoulders, and how far
    the toes point up. poses x joints x 3, Z up."""
    xyz = np.asarray(xyz, dtype=float)
    at = lambda role: xyz[:, idx[role]]  # noqa: E731
    chain = [role for role in rig.TRUNK if role in idx]
    bones = [at(b)-at(a) for a, b in zip(chain, chain[1:])]
    long = _norm(at("head")-at("hips"))
    # Some files put several joints on one spot. Such a bone points nowhere.
    bent = [np.where(_norm(bone) > .05*long, _between(bone, UP), 0.) for bone in bones]
    across = [(at("left"+part)-at("right"+part))*[1., 1., 0.] for part in ("upperleg", "upperarm")]
    known = np.minimum(_norm(across[0]), _norm(across[1])) > .02*long
    toes = [np.degrees(np.arcsin(np.clip(_unit(at(side+"toes")-at(side+"foot"))[:, 2], -1., 1.))) for side in rig.SIDES if side+"toes" in idx]
    return dict(trunk=_between(at("neck" if "neck" in idx else "head")-at("hips"), UP), bone=np.max(bent, axis=0), legs=np.max([_between(at(b)-at(a), -UP) for a, b in LEGS], axis=0),
                twist=np.where(known, _between(*across), 0.), toes=np.max(toes, axis=0) if toes else np.full(len(xyz), -90.))


def folded(found):
    """What makes a rest pose no standing body, in words. found: shape() of one pose."""
    texts = dict(trunk="its trunk leans {:.0f} degrees", bone="a bone of its spine or neck leans {:.0f} degrees", legs="a leg is {:.0f} degrees from upright",
                 twist="its hips face {:.0f} degrees away from its shoulders")
    return [text.format(found[key][0]) for key, text in texts.items() if found[key][0] > FOLDED[key] and not (key == "bone" and found["trunk"][0] > FOLDED["trunk"])]


def standing(poses, idx):
    """The number of the pose that is nearest to somebody who just stands, or None if nobody does."""
    found = shape(poses[..., :3], idx)
    ankles = np.stack([poses[:, idx[side+"foot"], 2] for side in rig.SIDES])
    leg = np.mean([_norm(poses[:, idx[b], :3]-poses[:, idx[a], :3]) for a, b in LEGS], axis=0)*2
    good = np.all([found[key] <= most for key, most in STANDS.items()], axis=0) & (np.abs(ankles[0]-ankles[1]) < .06*leg)
    if not good.any():
        return None
    cost = sum((found[key]/most)**2 for key, most in STANDS.items())
    return int(np.where(good, cost, np.inf).argmin())


def resting(data, idx, front=None):
    """(rest rows, what the answer says about them). A rest pose that is no standing body is replaced by a frame in which the person stands: poses of the whole clip if the
    caller has them, else the frames themselves. front: the direction in which the rest pose has to look, if somebody named one.

    Nothing is raised here. Without such a frame the answer has the field crooked with the reason.
    """
    rest = np.asarray(data["rest"], dtype=float)
    found = shape(rest[None, :, :3], idx)
    why = folded(found)
    if not why:
        told = {"from": "file"}
        if found["legs"][0] > APART or found["toes"][0] > TOES_UP:
            told["soles"] = dict(legsDegrees=round(float(found["legs"][0]), 1), **(dict(toesUpDegrees=round(float(found["toes"][0]), 1)) if found["toes"][0] > TOES_UP else {}))
        return rest, told
    told = {"from": "file", "crooked": " and ".join(why)}
    poses = data.get("poses", data.get("frames"))
    if poses is None or not len(poses):
        return rest, dict(told, looked=0)
    poses = np.asarray(poses, dtype=float)
    k = standing(poses, idx)
    if k is None:
        return rest, dict(told, looked=len(poses))
    rows = poses[k].copy()
    if front is not None:
        # The caller said where the rest pose looks. The person of that frame may look elsewhere.
        side = (rows[idx["leftupperleg"], :3]-rows[idx["rightupperleg"], :3])*[1., 1., 0.]
        if _norm(side) < 1e-6:
            side = (rows[idx["leftupperarm"], :3]-rows[idx["rightupperarm"], :3])*[1., 1., 0.]
        now = np.cross(side, UP)
        turn = Rotation.from_rotvec(UP*(np.arctan2(front[1], front[0])-np.arctan2(now[1], now[0])))
        rows = np.column_stack((turn.apply(rows[:, :3]), (turn*Rotation.from_quat(rows[:, 3:])).as_quat()))
    where = data["posesAt"][k] if "posesAt" in data else dict(frame=k)
    return rows, {**told, "from": "frame", **where}


def refused(told):
    """Why a crooked rest pose cannot be used, and what to do."""
    return (f"The rest pose of this file is no standing body: {told['crooked']}. The whole clip is measured from it and would come in folded. "
            + ("No frame of the clip shows the person standing upright either. " if told.get("looked") else "")
            + "Name another clip of the same skeleton in which the person stands as restSource, or export the file again with a T-pose or A-pose at rest.")


def substituted(told):
    """The same for one that was replaced, as a warning."""
    whose = f" of {told['source']}" if "source" in told else f" of {told['clip']!r}" if "clip" in told else ""
    return (f"The rest pose of this file is no standing body: {told['crooked']}. The clip was measured from frame {told['frame']}{whose} instead, in which the person stands. "
            "Look at trunk and feet once.")


def level(turned, height):
    """The turn that makes a sole level which is tilted while it stands, or None if nothing shows that it is. turned: the foot of the master in the room in poses all over
    the clip. height: of the ankle and the toes of the source there, in legs. A foot that is as low as it ever gets stands flat."""
    low = (height < np.percentile(height, 5, axis=0)+.03).all(axis=1)
    if low.sum() < 3:
        return None, None
    ways = turned[low].swapaxes(-1, -2)[..., 1]                 # Where up is, seen from the foot.
    middle = _unit(np.median(ways, axis=0))
    off = float(_between(middle, np.array([0., 1., 0.])))
    if np.median(_between(ways, middle)) > SURE or off > 60.:
        return None, None
    return (rig.align(np.array([0., 1., 0.]), middle) if off > LEVEL else np.eye(3)), off


# ---- the spine --------------------------------------------------------------------------------------------------------

def _middle(a, b):
    return a @ Rotation.from_rotvec(.5*Rotation.from_matrix(a.swapaxes(-1, -2) @ b).as_rotvec()).as_matrix()


def _apart(a, b):
    return np.degrees(Rotation.from_matrix(a.swapaxes(-1, -2) @ b).magnitude())


def spine(world, chain):
    """Bones of the trunk that are turned round against both of their neighbours, or at the end of the spine against the only one: no person does that, and only such a bone
    shows it, because the chest is right again. They are replaced by the middle of their neighbours. world: role to rotations, and chain the roles from the hips up.
    Returns what was found, worst first."""
    found = []
    for k in range(1, len(chain)):
        before, role = chain[k-1], chain[k]
        if k+1 < len(chain):
            after = chain[k+1]
            if np.median(_apart(world[before], world[after])) > 2*ROUND:
                continue                                        # One of its neighbours is turned round, and its own turn comes.
            if np.median(np.minimum(_apart(world[before], world[role]), _apart(world[role], world[after]))) < ROUND/2:
                continue                                        # It goes along with one of them, so it is not the one that is wrong.
            instead, most = _middle(world[before], world[after]), ROUND
        else:
            instead, most = world[before], END
        off = _apart(instead, world[role])
        if (off > most).mean() < .1:
            continue
        found.append(dict(role=role, degrees=round(float(np.median(off[off > most])), 1), share=round(float((off > most).mean()), 2)))
        world[role] = instead.copy()
    left = [(a, b, float(np.median(_apart(world[a], world[b])))) for a, b in zip(chain, chain[1:])]
    return sorted(found, key=lambda row: -row["degrees"]), [(a, b, round(angle)) for a, b, angle in left if angle > PAIR]


# ---- hinges -----------------------------------------------------------------------------------------------------------

def _about(axis, radians):
    return Rotation.from_rotvec(axis*np.asarray(radians)[..., None]).as_matrix()


def _swings(a, b):
    """Shortest turns from one direction to these."""
    q = np.concatenate((np.cross(np.broadcast_to(a, b.shape), b), 1.+(b @ a)[:, None]), axis=-1)
    return Rotation.from_quat(np.where(_norm(q)[:, None] < 1e-9, [0., 1., 0., 0.], q)).as_matrix()


def _smooth(track):
    bell = np.exp(-.5*(np.arange(-6, 7)/2.5)**2)
    return np.convolve(np.pad(track, 6, mode="edge"), bell/bell.sum(), "valid")


def _beside(way, along, ahead):
    """Radians that the upper bone has to turn about itself in every frame, or None if there is nothing to do. way: the lower bone as the upper one sees it, bent towards `ahead` in a body."""
    bend = _between(way, along)
    off = np.arctan2(way @ np.cross(along, ahead), way @ ahead)
    shows = bend > BENT
    if shows.sum() < 3:
        return None                                             # An arm that is nearly straight all the time shows nothing, and nothing shows on it.
    # Most files have one mistake for the whole clip: another idea of how an upper arm is turned at rest.
    whole = float(np.angle((np.exp(1j*off)*np.sin(np.radians(bend)))[shows].sum()))
    rest = np.angle(np.exp(1j*(off-whole)))
    shows &= np.abs(rest) < np.radians(BEHIND)
    if shows.sum() < 3:
        return None
    rest = (rest-np.clip(rest, -np.radians(FREE), np.radians(FREE)))[shows]
    whole = whole if abs(whole) > np.radians(EASY) else 0.
    if not whole and (np.abs(rest) > 1e-9).mean() < .05:
        return None
    turn = np.interp(np.arange(len(way)), np.flatnonzero(shows), rest)
    return whole+(_smooth(turn) if np.abs(rest).max() > 1e-9 else turn)


def hinges(local, sk):
    """(rotations, report) with elbows and knees that bend about their hinge. A file turns the upper bone about its own length as it likes, and then the joint of the master
    bends sideways. The upper bone is turned about itself until it does not. The lower one follows, and carries what the hand or the foot is turned about it as far as a
    person can. No joint changes its place, and hands and feet keep their attitude, but for a hand that no forearm can turn so far."""
    from motion_edit import wound
    from motion_keys_solve import SIDES
    rest, result, told = sk.neutral_joints.numpy().astype(float), local, {}
    for side in rig.SIDES:
        for name, chain, front in (("elbow", SIDES[side]["arm"][1:], 1.), ("knee", SIDES[side]["leg"], -1.)):
            upper, lower, end = chain
            along, below = (_unit(rest[b]-rest[a]) for a, b in ((upper, lower), (lower, end)))
            ahead = np.array([0., 0., front])
            ahead = _unit(ahead-along*(ahead @ along))
            turn = _beside(local[:, lower] @ below, along, ahead)
            if turn is None:
                continue
            if result is local:
                result = local.copy()
            spun = _about(along, turn)
            first = local[:, upper] @ spun
            second = spun.swapaxes(-1, -2) @ local[:, lower]     # The lower bone where it was, seen from the turned one.
            straight = _swings(below, second @ below)
            last = straight.swapaxes(-1, -2) @ second @ local[:, end]
            rolled = wound(last, below)
            rolled = rolled-2*np.pi*np.round(np.median(rolled)/(2*np.pi))
            back = np.zeros(len(turn))
            if name == "elbow":
                back = rolled-np.clip(rolled, -np.radians(PRONE), np.radians(PRONE))
                share = rolled-back
            else:
                share = np.clip(rolled, -np.radians(SCREW), np.radians(SCREW))
            # Along one line lie the bone, what it turns about itself and the roll of what hangs on it.
            result[:, upper], result[:, lower] = first, straight @ _about(below, share)
            result[:, end] = _about(below, -share) @ _about(below, -back) @ last if np.abs(back).max() > 1e-9 else _about(below, -share) @ last
            told[f"{side}-{name}"] = dict(turnedDegrees=round(float(np.degrees(np.abs(np.median(turn)))), 1), mostDegrees=round(float(np.degrees(np.abs(turn).max())), 1),
                                          **(dict(handTurnedBackDegrees=round(float(np.degrees(np.abs(back).max())), 1)) if np.abs(back).max() > np.radians(1.) else {}))
    return result, told


# ---- floor and feet ---------------------------------------------------------------------------------------------------

def soles(local, root, sk):
    """(lowest point of either sole, its ankle and toe) in every frame: frames x 2, frames x 2 x 2 x 3."""
    from motion_keys_solve import SIDES, SOLE, TOE
    rest = sk.neutral_joints.numpy().astype(float)
    low, feet = [], []
    for spec in SIDES.values():
        p, r, before = root, local[:, 0], 0
        places = []
        for j in (*spec["leg"], spec["toe"]):
            p = p+r @ (rest[j]-rest[before])
            r, before = r @ local[:, j], j
            if j == spec["leg"][-1]:
                sole = (p[:, 1:2]+r[:, 1] @ SOLE.T).min(axis=1)
                places.append(p)
        low.append(np.minimum(sole, p[:, 1]+r[:, 1] @ TOE))
        feet.append(np.stack((*places, p), axis=1))
    return np.stack(low, axis=1), np.stack(feet, axis=1)


def stands(low, feet):
    """(side, first, end, height of its sole) of every stretch in which a foot hardly moves. A foot that is held still in the air is one, too: its height tells."""
    rows = []
    for side in (0, 1):
        step = _norm(np.diff(feet[:, side], axis=0)).min(axis=1)*FPS          # In the room: a foot that goes straight up does not stand.
        pace = np.minimum(np.r_[step[:1], step], np.r_[step, step[-1:]])
        rows += [(side, a, b, float(np.median(low[a:b, side]))) for a, b in _runs(pace < STILL) if b-a >= min(LEAST, len(low))]
    return rows


def _weighted(rows):
    rows = sorted((height, b-a) for _, a, b, height in rows)
    count = np.cumsum([n for _, n in rows])
    return rows[int(np.searchsorted(count, count[-1]/2))][0]


def floor(low, feet):
    """Height of the lowest floor that somebody stands on. One toe that trembles does not count, but a lower step does. Without any stand it is the lowest point, or up to 3 cm
    more if a tenth of the frames is not as low."""
    found = stands(low, feet)
    if not found:
        worst = low.min(axis=1)
        return float(min(np.percentile(worst, 10), worst.min()+SAME))
    least = min(height for *_, height in found)
    return _weighted([row for row in found if row[3] <= least+SAME])


def footing(low, feet):
    """Where the soles are, for the answer. The floor is at 0."""
    found = stands(low, feet)
    worst = low.min(axis=1)
    down = np.zeros(len(low), bool)
    for _, a, b, height in found:
        down[a:b] |= height < 2*SAME
    return dict(standMetres=round(_weighted(found), 4) if found else None, lowestMetres=round(float(worst.min()), 4), lowestFrame=int(worst.argmin()),
                standingShare=round(float(down.mean()), 2))


def hold(local, root, sk):
    """(rotations, root, what the answer says) with standing feet kept where they stand. This is the foot lock of motion_compose, called once: whatever pass holds feet
    elsewhere can take its place here."""
    from motion_edit import repair_motion
    turned, moved, report, _ = repair_motion(local, root, sk, ground=0., automatic=False, lock_feet=True, gently=GENTLY)
    before, after = (report[key]["maxContactDriftMetres"] for key in ("before", "after"))
    stage = report["stages"][0]
    if before is None:
        return local, root, dict(way="held", changed=False, note="No foot stands long enough to be held.")
    changed = stage["status"] == "accepted"
    told = dict(way="held", changed=changed, driftMetres=round(after, 4), driftBeforeMetres=round(before, 4), **(dict(movedMetres=round(stage["maxCorrectionMetres"], 4)) if changed else {}))
    if not changed:
        told["note"] = "The feet were left as they are: " + ("they stand still already." if stage.get("reason") in ("no_correction", "no_measured_improvement") else
                                                             "holding them would have made something else worse.")
    return (turned, moved, told) if changed else (local, root, told)
