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
FOLDED = dict(trunk=35., bone=60., twist=45.)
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
    # The offset to the skull varies by build. Only the trunk has to be upright.
    chain = [role for role in rig.TRUNK if role in idx and role != "head"]
    bones = [at(b)-at(a) for a, b in zip(chain, chain[1:])]
    long = _norm(at("head")-at("hips"))
    # Some files put several joints on one spot. Such a bone points nowhere.
    bent = [np.where(_norm(bone) > .05*long, _between(bone, UP), 0.) for bone in bones]
    across = [(at("left"+part)-at("right"+part))*[1., 1., 0.] for part in ("upperleg", "upperarm")]
    known = np.minimum(_norm(across[0]), _norm(across[1])) > .02*long
    toes = [np.degrees(np.arcsin(np.clip(_unit(at(side+"toes")-at(side+"foot"))[:, 2], -1., 1.))) for side in rig.SIDES if side+"toes" in idx]
    return dict(trunk=_between(at("neck" if "neck" in idx else "head")-at("hips"), UP), bone=np.max(bent, axis=0) if bent else np.zeros(len(xyz)), legs=np.max([_between(at(b)-at(a), -UP) for a, b in LEGS], axis=0),
                twist=np.where(known, _between(*across), 0.), toes=np.max(toes, axis=0) if toes else np.full(len(xyz), -90.))


def folded(found):
    """What makes a rest pose no standing body, in words. found: shape() of one pose."""
    texts = dict(trunk="its trunk leans {:.0f} degrees", bone="a bone of its spine leans {:.0f} degrees",
                 twist="its hips face {:.0f} degrees away from its shoulders")
    return [text.format(found[key][0]) for key, text in texts.items() if found[key][0] > FOLDED[key] and not (key == "bone" and found["trunk"][0] > FOLDED["trunk"])]


def _across(xyz, idx):
    hips, arms = [(xyz[..., idx["left"+part], :3]-xyz[..., idx["right"+part], :3])*[1., 1., 0.] for part in ("upperleg", "upperarm")]
    return _unit(np.where((_norm(hips) < 1e-6)[..., None], arms, hips))


def _headings(xyz, idx):
    left = _across(xyz, idx)
    for side in rig.SIDES:
        if side+"toes" in idx:
            way = xyz[..., idx[side+"toes"], :3]-xyz[..., idx[side+"foot"], :3]
            yield side, np.degrees(np.arctan2((way*left).sum(axis=-1), (way*np.cross(left, UP)).sum(axis=-1)))


def standing(poses, idx):
    """The number of the pose that is nearest to somebody who just stands, or None if nobody does."""
    found = shape(poses[..., :3], idx)
    ankles = np.stack([poses[:, idx[side+"foot"], 2] for side in rig.SIDES])
    leg = np.mean([_norm(poses[:, idx[b], :3]-poses[:, idx[a], :3]) for a, b in LEGS], axis=0)*2
    good = np.all([found[key] <= most for key, most in STANDS.items()], axis=0) & (np.abs(ankles[0]-ankles[1]) < .06*leg)
    if not good.any():
        return None
    cost = sum((found[key]/most)**2 for key, most in STANDS.items())
    for _, heading in _headings(poses, idx):
        cost += (heading/35.)**2
    left = _across(poses, idx)
    for side in rig.SIDES:
        upper, elbow, hand = (poses[:, idx[side+part], :3] for part in ("upperarm", "lowerarm", "hand"))
        arm = elbow-upper
        cost += (_between(arm, hand-elbow)/45.)**2
        cost += (np.minimum(_between(arm, -UP), _between(arm, left if side == "left" else -left))/45.)**2
    if len(poses) > 1:
        # Stillness is a preference. Samples need not be adjacent frames.
        joints = [idx[role] for role in ("hips", "leftfoot", "rightfoot", "lefthand", "righthand")]
        step = _norm(np.diff(poses[:, joints, :3], axis=0)).mean(axis=1)
        cost += np.minimum(1., np.maximum(np.r_[step[0], step], np.r_[step, step[-1]])/(.04*leg))
    return int(np.where(good, cost, np.inf).argmin())


def resting(data, idx, front=None, *, trust=False):
    """(rest rows, what the answer says about them). A rest pose that is no standing body is replaced by a frame in which the person stands: poses of the whole clip if the
    caller has them, else the frames themselves. front: the direction in which the rest pose has to look, if somebody named one.

    Nothing is raised here. Without such a frame the answer has the field crooked with the reason.
    """
    rest = np.asarray(data["rest"], dtype=float)
    found = shape(rest[None, :, :3], idx)
    if trust:
        return rest, {"from": "file"}
    why = folded(found)
    if not why:
        told = {"from": "file"}
        # Thigh and shin directions are measured afresh. Only a sloping shin can carry the foot with it.
        shins = [_between(rest[idx[s+"foot"], :3]-rest[idx[s+"lowerleg"], :3], -UP) for s in rig.SIDES]
        if max(shins) > APART or found["toes"][0] > TOES_UP:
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
        now = np.cross(_across(rows, idx), UP)
        turn = Rotation.from_rotvec(UP*(np.arctan2(front[1], front[0])-np.arctan2(now[1], now[0])))
        rows = np.column_stack((turn.apply(rows[:, :3]), (turn*Rotation.from_quat(rows[:, 3:])).as_quat()))
    where = data["posesAt"][k] if "posesAt" in data else dict(frame=k)
    headings = {side: round(float(angle), 1) for side, angle in _headings(rows, idx)}
    return rows, {**told, "from": "frame", "feetDegrees": headings, **where}


def refused(told):
    """Why a crooked rest pose cannot be used, and what to do."""
    return (f"The rest pose of this file is no standing body: {told['crooked']}. "
            "Set restSource to a standing clip of this skeleton. If the bind pose is correct, use restPose=file. "
            "请用 restSource 指定同一骨架的站姿片段。确认静止姿势正确时可用 restPose=file。")


def substituted(told):
    """The same for one that was replaced, as a warning."""
    whose = f" of {told['source']}" if "source" in told else f" of {told['clip']!r}" if "clip" in told else ""
    return (f"The rest pose of this file is no standing body: {told['crooked']}. The clip was measured from frame {told['frame']}{whose}. "
            "Check the head and hands for rotation or set restSource to a plain stand. 请检查头和手的转向，或用 restSource 指定自然站姿。")


def level(turned, height, shin, toe, stand):
    """Estimate a bind tilt in foot coordinates. A sideways shin alone never explains a change of pitch."""
    if stand is not None:
        ways = turned[stand:stand+1, 1]
    else:
        low = (height < np.percentile(height, 5, axis=0)+.03).all(axis=1)
        if low.sum() < 3:
            return None
        ways = turned[low, 1]
    middle = _unit(np.median(ways, axis=0))
    up = np.array([0., 1., 0.])
    if np.median(_between(ways, middle)) > SURE or _between(middle, up) > 60.:
        return None
    # Decompose roll first. Lifting the heel while walking on toes must not redefine flat.
    roll = -np.arctan2(middle[0], middle[1])
    pitch = np.arcsin(np.clip(middle[2], -1., 1.))
    if stand is None:
        across, along = np.abs(np.arctan2(shin[[0, 2]], -shin[1]))+np.radians(3.)
        roll = np.clip(roll, -across, across)
        if toe is not None:
            along = max(along, np.arctan2(toe[1], np.hypot(toe[0], toe[2]))+np.radians(3.))
        pitch = np.clip(pitch, -along, along)
    if toe is not None and toe[1] <= 0:
        gap = height[:, 0]-height[:, 1]
        if (gap[stand] if stand is not None else np.median(gap[low])) > -toe[1]+.01:
            pitch = 0.
    return Rotation.from_euler("ZX", [roll, pitch])


# ---- the spine --------------------------------------------------------------------------------------------------------

def _middle(a, b):
    relative = Rotation.from_matrix(a.swapaxes(-1, -2) @ b)
    turn = relative.as_rotvec()
    # The two possible midpoints exchange places at 180 degrees. Follow the same one through the crossing.
    q = relative.as_quat(canonical=True)
    flip = np.r_[False, np.cumsum(np.sum(q[1:]*q[:-1], axis=1) < 0.) % 2 == 1]
    turn[flip] -= 2*np.pi*_unit(turn[flip])
    return a @ Rotation.from_rotvec(.5*turn).as_matrix()


def _apart(a, b):
    return np.degrees(Rotation.from_matrix(a.swapaxes(-1, -2) @ b).magnitude())


def _replace(world, instead, bad, limit):
    """Ease across the limit on a continuous track. A sudden overturned sample needs replacing right at the cut."""
    result = np.where(bad[:, None, None], instead, world)
    if bad.all():
        return result
    relative = instead.swapaxes(-1, -2) @ world
    joined = _apart(relative[1:], relative[:-1]) <= limit/2
    weight = bad.astype(float)
    for _ in range(7):
        near = np.maximum(np.r_[0., weight[:-1]*joined], np.r_[weight[1:]*joined, 0.])
        weight = np.maximum(weight, near-1./8)
    blend = (weight > 0.) & ~bad
    if blend.any():
        turn = Rotation.from_matrix(relative[blend]).as_rotvec()
        result[blend] = instead[blend] @ Rotation.from_rotvec(turn*(1.-weight[blend, None])).as_matrix()
    return result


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
        bad = off > most
        if bad.mean() < .1:
            continue
        found.append(dict(role=role, degrees=round(float(np.median(off[bad])), 1), share=round(float(bad.mean()), 2)))
        world[role] = _replace(world[role], instead, bad, most)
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


def _unwind(angle):
    angle = np.unwrap(angle)
    return angle-2*np.pi*np.round(np.median(angle)/(2*np.pi))


def _hand_roll(rolled, below, arm, last):
    """When the whole track straddles half a turn outside the limits, either stop is possible.
    Prefer the nearer one unless the other avoids adding a jump to the hand relative to the shoulder."""
    limit = np.radians(PRONE)
    if not np.pi < np.abs(rolled).max() < 2*np.pi-limit or np.abs(rolled).min() <= limit:
        return rolled

    def peak(back):
        hand = arm @ _about(below, -back) @ last
        return _apart(hand[1:], hand[:-1]).max()

    other = rolled-2*np.pi*np.sign(np.median(rolled))
    original = peak(np.zeros_like(rolled))
    if peak(rolled-np.clip(rolled, -limit, limit)) > original >= peak(other-np.clip(other, -limit, limit)):
        return other
    return rolled


def hinges(local, sk):
    """(rotations, report) with elbows and knees that bend about their hinge. A file turns the upper bone about its own length as it likes, and then the joint of the master
    bends sideways. The upper bone is turned about itself until it does not. The lower one follows, and carries what the hand or the foot is turned about it as far as a
    person can. No joint changes its place, and hands and feet keep their attitude, but for a hand that no forearm can turn so far."""
    from motion_edit import roll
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
            # Pick one winding for the clip. Resetting at a half turn would swap the two limits.
            rolled = _unwind(roll(last, below))
            back = np.zeros(len(turn))
            if name == "elbow":
                rolled = _hand_roll(rolled, below, first @ straight, last)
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


def stands(low, feet, hips=None):
    """(side, first, end, height) of stable contacts. Split at a sudden step, even between two still poses."""
    rows = []
    for side in (0, 1):
        step = _norm(np.diff(feet[:, side], axis=0)).min(axis=1)*FPS
        still = step < STILL
        if hips is not None:
            below = hips-low[:, side] > .3
            still &= below[1:] & below[:-1]
        for a, end in _runs(still):
            b = end+1
            if b-a >= min(LEAST, len(low)):
                rows.append((side, a, b, float(np.median(low[a:b, side]))))
    return rows


def _weighted(rows):
    rows = sorted((height, b-a) for _, a, b, height in rows)
    count = np.cumsum([n for _, n in rows])
    return rows[int(np.searchsorted(count, count[-1]/2))][0]


def _flat(feet):
    return np.abs(feet[:, :, 0, 1]-feet[:, :, 1, 1]-.05) < .035


def floor(low, feet, hips):
    """A stationary flat foot sets the floor even in a crouch. Estimate each stand separately."""
    found = stands(low, feet, hips)
    flat = _flat(feet)
    level = []
    for side, a, b, _ in found:
        heights = low[a:b, side][flat[a:b, side]]
        if len(heights) >= min(LEAST, b-a):
            level.append((side, a, b, float(np.median(heights))))
    if level:
        found = level
    if not found:
        worst = low.min(axis=1)
        # A sliding stand can lack any stationary foot. Ignore isolated dips there too.
        flat_low = np.any(flat & (hips[:, None]-low > .78) & (low <= worst[:, None]+SAME), axis=1)
        if flat_low.sum() >= LEAST and np.ptp(np.percentile(worst[flat_low], [10, 90])) < SAME:
            return float(np.median(worst[flat_low]))
        dips = np.flatnonzero(worst[1:-1]+SAME < np.minimum(worst[:-2], worst[2:]))+1
        if len(dips):
            worst = np.delete(worst, dips)
        return float(min(np.percentile(worst, 10), worst.min()+SAME))
    least = min(height for *_, height in found)
    return _weighted([row for row in found if row[3] <= least+SAME])


def footing(low, feet, hips):
    """Report the ground separately from higher contacts and from feet held above the hips."""
    found = stands(low, feet, hips)
    ground = [row for row in found if abs(row[3]) <= SAME]
    worst = low.min(axis=1)
    down = np.zeros(len(low), bool)
    for _, a, b, _ in ground:
        down[a:b] = True
    levels = []
    flat = _flat(feet) & (hips[:, None]-low > .78)
    upright = [(b-a, h) for s, a, b, h in found if b-a >= 6 and flat[a:b, s].mean() >= .5 and np.median(worst[a:b]) >= h-SAME]
    for height in sorted(h for _, h in upright if h > SAME):
        if not levels or height > levels[-1]+SAME:
            levels.append(round(height, 3))
    told = dict(standMetres=round(_weighted(ground), 4) if ground else None, lowestMetres=round(float(worst.min()), 4), lowestFrame=int(worst.argmin()),
                standingShare=round(float(down.mean()), 2), levels=levels)
    if len(levels) == 1 and not any(abs(h) <= SAME for _, h in upright):
        told["checkHeightMetres"] = levels[0]
    return told


def _lift(need):
    """Ease into contact over a few frames without smoothing a required lift away."""
    need = np.maximum(need, 0.)
    wide = need.copy()
    for k, weight in enumerate((.9, .65, .35, .1), 1):
        wide[k:] = np.maximum(wide[k:], weight*need[:-k])
        wide[:-k] = np.maximum(wide[:-k], weight*need[k:])
    return wide


def _elbow(old_axis, old_bend, height, upper, ids):
    """Keep the measured bend, but take any extra bend about the hinge. A nearly straight arm gives no reliable pole."""
    hinge = -upper[ids, :, 2]
    pole = _unit(hinge-old_axis*np.sum(hinge*old_axis, axis=1, keepdims=True))
    across = np.cross(old_axis, pole)
    angle = np.arctan2(np.sum(old_bend*across, axis=1), np.sum(old_bend*pole, axis=1))
    for run in np.split(angle, np.flatnonzero(np.diff(ids) > 1)+1):
        run[:] = _unwind(run)
    share = np.minimum(1., _norm(old_bend)/np.maximum(height[:, 0], 1e-9))
    turn = (angle*share)[:, None]
    return pole*np.cos(turn)+across*np.sin(turn)


def contact(local, root, sk):
    """Clear the trunk first. Fold a pointing hand at the wrist, then take up any remaining gap with the arm."""
    from motion_edit import solve_limb
    from motion_keys_solve import SIDES, forward, offsets_of
    from motion_surface import skin
    offsets = offsets_of(sk)
    world, xyz = forward(local, root, sk, offsets)

    def surface(low, near, part):
        # Measure only near contact, in batches so a long floor exercise fits in memory.
        frames = np.flatnonzero(near)
        if len(frames):
            body = skin()
            patch = body["body"] if part == "trunk" else body[part][0]
            for start in range(0, len(frames), 64):
                at = frames[start:start+64]
                y = patch.points_at(world[at], xyz[at])[:, :, 1]
                if part == "trunk":
                    y = y[:, body["trunk"]]
                low[at] = np.minimum(low[at], y.min(axis=1)-.003)
        return low

    low = (xyz[:, 4:8, 1]-[.075, .055, .09, .02]).min(axis=1)
    low = surface(low, xyz[:, :5, 1].min(axis=1) < .3, "trunk")
    # In a handstand the wrists support the body. Using the feet would fold both arms against the head.
    inverted = xyz[:, 7, 1] < root[:, 1]-.35
    wrists = np.minimum.reduce([xyz[:, spec["arm"][-1], 1] for spec in SIDES.values()])
    low = np.where(inverted, np.minimum(low, wrists-.08), low)
    lift = _lift(-low)
    told = {}
    if lift.max() > .001:
        root[:, 1] += lift
        xyz[:, :, 1] += lift[:, None]
        told["liftMetres"] = round(float(lift.max()), 4)
    for side, spec in SIDES.items():
        wrist = spec["arm"][-1]
        fingers = spec["fingers"]

        def clearance():
            low = np.minimum(xyz[:, wrist, 1]-.027, xyz[:, fingers, 1].min(axis=1)-.01)
            return surface(low, low < .04, side)

        depth = -clearance()
        if depth.max() <= .001:
            continue
        # The wrist, arm and any remaining root lift share one margin around the original contact.
        near = np.zeros(len(depth), bool)
        margin = FPS//4
        for a, b in _runs(depth > 0.):
            near[max(0, a-margin):b+margin] = True
        # Extend the wrist towards the back of the hand, only where that lifts the fingers.
        was = local[:, wrist].copy()
        extension = _unwind(np.arctan2(was[:, 1, 0]*spec["sign"], was[:, 0, 0]))
        room = np.clip(np.radians(65.)-extension, 0., np.radians(65.))
        bend = room*np.clip(depth/.12, 0., 1.)
        axis = np.array([0., 0., spec["sign"]])
        local[:, wrist] = was @ _about(axis, bend)
        forward(local, root, sk, offsets, range(wrist, fingers.stop), (world, xyz))
        # Ease the useful wrist correction itself, then solve for the actual remaining depth.
        bend[clearance() < -depth] = 0.
        bend = np.minimum(room, _smooth(bend))
        local[:, wrist] = was
        moving = (bend > 0.) & near
        if moving.any():
            local[moving, wrist] = was[moving] @ _about(axis, bend[moving])
        forward(local, root, sk, offsets, range(wrist, fingers.stop), (world, xyz))
        delta = np.zeros_like(root)
        delta[:, 1] = _lift(-clearance())*near
        solve_limb(local, dict(posed_joints=xyz, global_rot_mats=world), sk, side+"-hand", delta, bend_plane=_elbow)
        forward(local, root, sk, offsets, range(spec["arm"][1], fingers.stop), (world, xyz))
        told.setdefault("hands", {})[side] = round(float(depth.max()), 4)
        # A shoulder too low for the arm to reach can still put the hand through the floor.
        extra = _lift(-clearance())*near
        if extra.max() > .001:
            root[:, 1] += extra
            xyz[:, :, 1] += extra[:, None]
            lift += extra
            told["liftMetres"] = round(float(lift.max()), 4)
    return told


def safe_hold(result, data, sk, side, delta):
    """Back off just this leg if a near-straight knee magnifies a small shift at toe-off."""
    from motion_edit import solve_limb
    from motion_keys_solve import SIDES
    chain = SIDES[side.split("-")[0]]["leg"]

    def speed(track):
        local = track[:, chain]
        world = local.copy()
        world[:, 0] = track[:, 0] @ local[:, 0]
        for j in (1, 2):
            world[:, j] = world[:, j-1] @ local[:, j]
        both = np.concatenate((local, world), axis=1)
        return _apart(both[1:].reshape(-1, 3, 3), both[:-1].reshape(-1, 3, 3))

    original = data["local_rot_mats"]
    bound = speed(original)+5.
    for fraction in (1., .5, .25):
        if fraction < 1.:
            solve_limb(result, data, sk, side, delta*fraction)
        if np.all(speed(result) <= bound):
            return fraction
    result[:, chain] = original[:, chain]
    return 0.


def hold(local, root, sk):
    """Keep standing feet in place. Compare drift over the original contacts."""
    from motion_edit import repair_motion
    turned, moved, report, _ = repair_motion(local, root, sk, ground=0., automatic=False, lock_feet=True, gently=GENTLY)
    before, after = (report[key]["maxContactDriftMetres"] for key in ("before", "after"))
    stage = report["stages"][0]
    if before is None:
        return local, root, dict(way="held", changed=False, note="No foot stands long enough to be held.")
    changed = stage["status"] == "accepted"
    told = dict(way="held", changed=changed, driftMetres=round(after, 4), driftBeforeMetres=round(before, 4), **(dict(movedMetres=round(stage["maxCorrectionMetres"], 4)) if changed else {}))
    if "limited" in stage:
        told["limited"] = stage["limited"]
    if not changed:
        told["note"] = "The feet were left as they are. Check driftMetres. 脚未锁定，请看漂移量。"
    return (turned, moved, told) if changed else (local, root, told)
