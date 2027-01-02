"""Fit declared supports to the posed skin. Check the delivered skin against a fixed floor independently."""
from functools import lru_cache

import numpy as np

import motion_rules
import motion_seat_support
import motion_skin
from motion_solids import Placed
from motion_surface import Patch


def _height(patch, world, xyz):
    return patch.points_at(world[:, :, 1:2], xyz[:, :, 1:2])[:, :, 0]


def _depths(tracks, ground):
    """How deep each part is below the floor in every frame, and its lowest vertex."""
    xyz, world = tracks["posed_joints"], tracks["global_rot_mats"]
    data, patch = motion_skin.body(), motion_skin.whole()
    depth = np.empty((len(xyz), len(motion_skin.PARTS)))
    vertex = np.empty(depth.shape, int)
    for a in range(0, len(xyz), 64):
        span = slice(a, a+64)
        y = _height(patch, world[span], xyz[span])
        for i in range(depth.shape[1]):
            ids = np.flatnonzero(data["part"] == i)
            k = ids[y[:, ids].argmin(axis=1)]
            depth[span, i] = ground-y[np.arange(len(y)), k]
            vertex[span, i] = k
    return depth, vertex


def below(tracks, ground, scale, offset, before=None):
    """Every vertex, in bounded batches. Keep simultaneous faults on different limbs separate.

    before: the clip that is edited. What it brought along is told and fails nothing."""
    from motion_readback import FAILS, _runs
    from motion_keys_solve import points
    limit, data, xyz = motion_rules.at("floor.skin"), motion_skin.body(), tracks["posed_joints"]
    whole, vertex = _depths(tracks, ground)
    own = np.zeros(whole.shape, bool)
    if before is not None:
        old = _depths(before, ground)[0]
        n = min(len(whole), len(old))
        own[:n] = whole[:n] <= old[:n]+.01
    found = []
    for i, part, brought in ((i, part, brought) for i, part in enumerate(motion_skin.PARTS) for brought in ((False, True) if own[:, i].any() else (False,))):
        depth = np.where(own == brought, whole, -1.)
        for first, last in _runs(depth[:, i]*scale > limit["warn"], gap=0):
            f = first+int(depth[first:last, i].argmax())
            d = depth[f, i]
            deep = d*scale > limit["fail"]
            fail = deep and not brought
            if not deep and last-first < limit["frames"]:
                continue
            k = vertex[f, i]
            name = motion_skin.spot_of(data["names"][data["owner"][k]])
            if part.endswith(("-leg", "-arm")):
                side, limb = part.split("-")
                bone, joint = ("Shin", "knee") if limb == "leg" else ("ForeArm", "elbow")
                if np.linalg.norm(data["points"][k]-data["bind"][data["names"].index(side.title()+bone), :3, 3]) < .105:
                    name = side+" "+joint
            if name.endswith(" fingers"):
                name = name.split()[0]+" hand"
            if name.endswith(" toes"):
                name = name.split()[0]+" foot"
            field, y = "pelvis", xyz[f, 0, 1]
            if part.endswith(("-hand", "-foot")):
                side, end = part.split("-")
                field, y = side+end.title(), points(tracks, None, part)[f, 1]
            text = (f"The {name} is {d*scale:.3f} m below the floor at frame {f+offset} (frames {first+offset} to {last-1+offset}). "
                    f"Write {field}.position y {(y+d)*scale:.3f} m at frame {f+offset} for this posture.")
            found.append((-float(d), f+offset, text+(FAILS if fail else "")))
    return found


def _supports(args):
    return {s for p in args["poses"] for s in p.get("support", ()) if "@" in s and "-foot@" not in s}


def _placed(args, n, size):
    from motion_keys_solve import tracks_of, home_of
    moving = {name: (spin, at*size) for name, (spin, at) in tracks_of(args, n).items()}
    homes = {o["name"]: np.asarray(home_of(o))*size for o in args.get("objects", ())}
    return Placed(args.get("obstacles", ()), moving, homes)


def _fitted(solid):
    # Kit expansion resolves the anchor to numbers. The solid keeps its kind,
    # softness and local place name, optionally prefixed by the kit name.
    return (solid.kind == "seat" and solid.soft > 0. and
            solid.name.rsplit("-", 1)[-1] in ("seat", "cushion", "saddle"))


def _astride(solid, placed, xyz):
    """A narrow face between or beside the thighs can meet their sides below the top."""
    from motion_keys_solve import SIDES
    if solid.shape not in ("box", "capsule", "cylinder"):
        return np.zeros(len(xyz), bool)
    legs = [joint for side in SIDES.values() for joint in side["leg"][:2]]
    local = placed.local(solid, xyz[:, legs])-solid.middle
    way = placed.way(solid, len(xyz))
    up = np.broadcast_to([0., 1., 0.], xyz[:, 0].shape) if way is None else way[0][:, 1]
    if solid.shape == "box":
        # Never mistake the thickness of a tilted board for its width.
        across = local @ solid.turned
        half = np.where(abs(up @ solid.turned) > .71, np.inf, solid.half)
    else:
        lateral = np.cross(up, solid.b-solid.a)
        lateral /= np.maximum(1e-9, np.linalg.norm(lateral, axis=1, keepdims=True))
        across = local @ lateral[:, :, None]
        half = solid.radius
    left, knee_l, right, knee_r = across.transpose(1, 0, 2)
    span = abs(left-right)
    # Test across the hips, in the face's own coordinates. Parallel thighs
    # can still sit on a narrow bench. A splayed knee clears its edge by a
    # thigh radius (about half the hip spacing).
    outside = np.maximum(abs(knee_l), abs(knee_r))-half
    return ((span > 2*half) & (outside > .5*span)).any(axis=1)


def _seat_gap(world, xyz, place, placed, size, ground):
    """Signed gap in reference metres. A cushion can keep its written compression."""
    patch = motion_seat_support.patch()
    if place == "ground":
        y = _height(patch, world, xyz).min(axis=1)
        # When lying, the back, belly or shoulder may meet the floor before the hips.
        lying = np.abs(world[:, 0, 1, 1]) < .65
        if lying.any():
            for part in ("torso", "head"):
                y[lying] = np.minimum(y[lying], motion_skin.all_of(part, world[lying], xyz[lying])[:, :, 1].min(axis=1))
        # On the side, the upper arm can be the surface under the shoulder.
        for side, sign in (("left", -1), ("right", 1)):
            down = world[:, 0, 1, 0]*sign > .65
            if down.any():
                arm = motion_skin.all_of(side+"-arm", world[down], xyz[down])
                y[down] = np.minimum(y[down], arm[:, :, 1].min(axis=1))
        return y-ground
    gap = np.full(len(xyz), np.inf)
    for solid in placed:
        if solid.ghost or place not in (solid.name, solid.carrier):
            continue
        skin = patch.points_at(world, xyz)*size
        up = np.broadcast_to([0., 1., 0.], xyz[:, 0].shape)
        if (way := placed.way(solid, len(xyz))) is not None:
            up = way[0][:, 1]
            skin = (skin-way[1][:, None]) @ way[0]
        samples = motion_seat_support._gap(solid, skin, up, size)
        d = samples.min(axis=1)
        # A thigh hanging down the side is not a vertical collision. Where
        # the skin crosses the finite upper face it is already in contact.
        astride = _astride(solid, placed, xyz*size)
        if astride.any():
            face = samples[astride]
            above = np.where(face >= 0., face, np.inf).min(axis=1)
            d[astride] = np.where(np.isfinite(above), np.maximum(d[astride], 0.), np.inf)
        if solid.soft:
            # Leave 2 mm for convergence, the skin between samples and export rounding.
            depth = max(motion_rules.at("clearance.skin"), solid.soft)-.002
            if _fitted(solid):
                depth = max(depth, motion_rules.at("clearance.cushion")*size)
            d = np.maximum(d, 0.)+np.minimum(d+depth, 0.)
        gap = np.minimum(gap, d/size)
    return gap


def _curve(rows, support, gap, size):
    """Follow the actual gap throughout a hold. Ease the end corrections to zero at adjacent keys."""
    from motion_keys_solve import ease
    f = np.array([r["frame"] for r in rows])
    on = np.array([support in r.get("support", ()) for r in rows])
    on &= gap[f]*size <= motion_rules.at("floor.skin")["near"]
    t = np.arange(len(gap))
    i = np.clip(np.searchsorted(f, t, side="right")-1, 0, len(f)-1)
    j = np.minimum(i+1, len(f)-1)
    delta = np.where(on, -gap[f], 0.)
    w = ease((t-f[i])/np.maximum(1, f[j]-f[i]))
    result = np.where(on[i] & on[j] & np.isfinite(gap), -gap, delta[i]*(1.-w)+delta[j]*w)
    if support.startswith("pelvis@"):
        # On the way up the thighs can still be on the edge past the last
        # seated key. Ease away only once the skin can clear that edge.
        near = np.convolve(on[i].astype(int), np.ones(17), mode="full")[8:8+len(t)] > 0
        result = np.where(near & (gap < 0.), np.maximum(result, -gap), result)
    return result


def _seat_lift(rows, support, gap, size, written):
    """Ease over the edge even when the first skin sample over the seat is deep inside it."""
    from motion_keys_solve import ease
    t = np.arange(len(gap))
    f = np.array([p["frame"] for p in rows if support in p.get("support", ())])
    active = np.isin(t, f[gap[f]*size <= motion_rules.at("floor.skin")["near"]])
    change = _curve(rows, support, gap, size)
    # The nearest written key can be a long way from the actual edge.
    # Over empty space use the ten-frame approach below, even on a level slide.
    change[~np.isfinite(gap)] = 0.
    # Hold the attained height on departure until the rising path catches up.
    # The same rule in reverse covers a descent onto the edge.
    for order in (slice(None), slice(None, None, -1)):
        y, on, dy, distance = written[order], active[order], change[order], gap[order]
        for a in np.flatnonzero(on):
            if dy[a] <= 0.:
                continue
            for b in range(a+1, len(y)):
                if on[b] or y[b] < y[b-1]-.001 or y[b] >= y[a]+dy[a]:
                    break
                if not np.isfinite(distance[b]) and y[b] <= y[a]:
                    break
                dy[b] = max(dy[b], y[a]+dy[a]-y[b])
    lift = np.maximum(0., change)
    for k in range(1, 10):
        w = ease(1.-k/10.)
        lift[k:] = np.maximum(lift[k:], w*change[:-k])
        lift[:-k] = np.maximum(lift[:-k], w*change[k:])
    lift = np.where(lift > 0., lift, change)
    # Round the join between neighbouring samples without cutting into the seat.
    height = written+lift
    smooth = np.convolve(np.pad(height, 4, mode="edge"), [1, 2, 3, 4, 5, 4, 3, 2, 1], mode="valid")/25.
    height = np.where(lift != 0., np.maximum(height-.001, smooth), written)
    # A steep approach can add its speed to the lift. Start that lift earlier.
    for order in (slice(None), slice(None, None, -1)):
        y, base = height[order], written[order]
        for j in range(1, len(y)):
            if y[j-1] > base[j-1]:
                y[j] = max(y[j], y[j-1]-max(.020, base[j-1]-base[j]))
    return height-written


def _stays(body, side, limb):
    """1 where this limb keeps its place in the scene, 0 where its place is written from the hips or the chest and goes along with them."""
    key = side+limb.title()
    rows = [(p["frame"], float(p[key].get("space", "world") not in ("pelvis", "chest"))) for p in body.args["poses"] if "position" in p.get(key, {})]
    return np.interp(body.t, *zip(*rows)) if rows else np.ones(body.n)


def _room(offset, length):
    """Vertical travel left before the horizontal reach would straighten a limb."""
    x, y, z = offset.T
    return np.maximum(0., np.sqrt(np.maximum(0., length**2-x*x-z*z))-y)


def _hand_room(body, side, shoulder, reach):
    """World and object pins before the arm solve, including holds between written keys."""
    from motion_keys import implied
    joint = side+"-hand"
    room = np.full(body.n, np.inf)
    targets = {}
    for pose in body.args["poses"]:
        hand = pose.get(side+"Hand", {})
        space = hand.get("space", "world")
        if "position" not in hand or space in ("pelvis", "chest"):
            continue
        f = pose["frame"]
        targets[f] = body.place(space, hand["position"])
        if any(s.startswith(joint+"@") for s in pose.get("support", ())):
            room[f] = _room(shoulder[[f]]-targets[f][[f]], reach)[0]
    for pin in (*body.windows(joint), *implied(body.args)):
        if pin["joint"] != joint:
            continue
        a, b = pin["startFrame"], pin["endFrame"]
        if "anchor" in pin:
            target = body.place(pin["object"], pin["anchor"])
        else:
            # Like the arm solver, take the first placement inside a hold,
            # otherwise keep the last placement leading into it.
            f = next((f for f in targets if a <= f < b), max((f for f in targets if f < a), default=None))
            if f is None:
                continue
            target = body.place(pin["object"], body.local(pin["object"], targets[f][f], f))
        room[a:b] = np.minimum(room[a:b], _room(shoulder[a:b]-target[a:b], reach))
    return room


SINK = .006             # metres a frame by which a lift gives way before a limb is planted


def _limit(body, xyz, dy, moved, *, solved):
    """Preserve world contacts. Legs are solved before the seat, arms before the floor.

    moved: the lift of the rounds before. The whole of it has to give way in time, or the hips drop in the frame in which a foot is put down."""
    from motion_keys_solve import SIDES
    if not (dy > 0.).any():
        return dy
    room = np.full(body.n, np.inf)
    for side, spec in SIDES.items():
        for limb, chain in (("foot", spec["leg"]), ("hand", spec["arm"])):
            joint = side+"-"+limb
            top, mid, end = chain[-3:]
            full = np.linalg.norm(body.rest[mid])+np.linalg.norm(body.rest[end])
            if limb == "hand" and not solved:
                reach = full+np.linalg.norm(spec["palm"])
                room = np.minimum(room, _hand_room(body, side, xyz[:, top], reach))
                continue
            # A written foot has to reach throughout its approach too. Clipping
            # the lift only on the first planted frame would introduce a step.
            written = limb == "foot" and any("position" in p.get(side+"Foot", {}) for p in body.args["poses"])
            fixed = np.full(body.n, written)
            for row in body.windows(joint):
                fixed[row["startFrame"]:row["endFrame"]] = True
            for p in body.args["poses"]:
                if any(s.startswith(joint+"@") for s in p.get("support", ())):
                    fixed[p["frame"]] = True
            spare = _room(xyz[:, top]-xyz[:, end], .995*full)
            fixed &= _stays(body, side, limb) > 0.
            room[fixed] = np.minimum(room[fixed], spare[fixed])
    if (dy <= room).all():
        return dy
    most = np.where(room < dy, moved+room, np.inf)
    for order in (slice(None), slice(None, None, -1)):
        y = most[order]
        for k in range(1, len(y)):
            y[k] = min(y[k], y[k-1]+SINK)
    return np.minimum(moved+dy, most)-moved


def _move(body, world, xyz, dy, *, hands=True):
    """Keep planted soles and placed palms in world space, including their orientation."""
    from motion_edit import solve_limb
    data = dict(global_rot_mats=world, posed_joints=xyz)
    shift = np.zeros_like(body.p)
    shift[:, 1] = dy
    for side in ("left", "right"):
        solve_limb(body.r, data, body.sk, side+"-foot", -shift*_stays(body, side, "foot")[:, None])
        if hands and (any("position" in p.get(side+"Hand", {}) for p in body.args["poses"]) or body.windows(side+"-hand")):
            solve_limb(body.r, data, body.sk, side+"-hand", -shift*_stays(body, side, "hand")[:, None])
    body.p += shift


@lru_cache(maxsize=4)
def _joint_patch(joint):
    data = motion_skin.body()
    at = data["bind"][data["names"].index(joint), :3, 3]
    ids = np.flatnonzero(np.linalg.norm(data["points"]-at, axis=1) < .105)
    return Patch(ids, *(data[k] for k in ("points", "normals", "joints", "weights", "bind")))


def kneel(body, plans):
    """Find the lowest hips that clear both knees, keeping the planned ankle and bend plane."""
    from motion_keys_solve import SIDES, apply, ease, foot_height
    supports = _supports(body.args)
    knees = [s for s in supports if s.endswith("-knee@ground")]
    if not knees:
        return
    rows = body.args["poses"]
    frames = np.array([p["frame"] for p in rows])
    lift = np.full(body.n, -np.inf)
    room = np.full(body.n, .35)
    world, xyz = np.zeros_like(body.r), np.zeros(body.r.shape[:3])
    for side, (point, turned, swivel, _, pitch) in plans.items():
        hip, knee, _ = SIDES[side]["leg"]
        target = point.copy()
        target[:, 1] += foot_height(turned, pitch)
        leg = body.limb_leg(side, body.base_r, body.r[:, 0], body.p)
        offset = leg.origin-target
        room = np.minimum(room, _room(offset, .995*leg.full))
        support = side+"-knee@ground"
        if support not in knees:
            continue
        patch = _joint_patch(body.sk.bone_order_names[knee])
        origin = leg.origin.copy()

        def clearance(rise):
            leg.origin = origin+rise[:, None]*[0., 1., 0.]
            top, mid, _, _ = leg.solve(target, swivel, 1.)
            world[:, hip], world[:, knee] = top, mid
            xyz[:, hip] = leg.origin
            xyz[:, knee] = leg.origin+apply(top, body.rest[knee])
            return _height(patch, world, xyz).min(axis=1)-body.ground

        # A seated person opening the knees has a different support under the pelvis.
        on = [support in p.get("support", ()) and not any(s.startswith("pelvis@") for s in p["support"]) for p in rows]
        weight = np.interp(body.t, frames, on)
        gap = clearance(np.zeros(body.n))
        need = (weight > 0.) & (gap*body.size <= motion_rules.at("floor.skin")["near"])
        if not need.any():
            continue
        low = np.full(body.n, -.04)
        high = np.full(body.n, .35)
        for _ in range(10):
            middle = .5*(low+high)
            deeper = clearance(middle) < 0.
            low, high = np.where(deeper, middle, low), np.where(deeper, high, middle)
        # On approach the knee is meant to be in the air. Ease towards the
        # small lowering at contact instead of pulling it down at the near limit.
        lower = np.where(on & need[frames], np.minimum(high[frames], 0.), 0.)
        approach = np.interp(body.t, frames, lower)
        correction = np.where(weight == 1., high, np.maximum(high, approach))
        lift = np.maximum(lift, np.where(need, correction*ease(weight*3.), -np.inf))
    lift[~np.isfinite(lift)] = 0.
    # Round the onset without progressively spreading the lift across the hold.
    rounded = np.convolve(np.pad(lift, 2, mode="edge"), [1, 4, 6, 4, 1], mode="valid")/16.
    body.p[:, 1] += np.minimum(room, np.maximum(lift, rounded))


def _bend(body, support, world, xyz, implicit=False):
    """Fit an elbow or clear a prone knee without switching sides of the bend."""
    from motion_keys_solve import SIDES, matrix, inv, _unit
    from motion_readback import _runs
    side, part = support.split("@")[0].split("-")
    leg = part == "knee"
    a, b, c = SIDES[side]["leg" if leg else "arm"][-3:]
    patch = _joint_patch(body.sk.bone_order_names[b])
    gap = _height(patch, world, xyz).min(axis=1)-body.ground
    delta = np.maximum(-gap, 0.) if implicit else _curve(body.args["poses"], support, gap, body.size)
    if abs(delta).max() < .0005:
        return
    axis = _unit(xyz[:, c]-xyz[:, a], np.array([0., 0., 1.]))
    arm = xyz[:, b]-xyz[:, a]
    u = arm[:, 1]-axis[:, 1]*np.sum(axis*arm, axis=1)
    v = np.cross(axis, arm)[:, 1]
    angle = np.arctan2(v, u)
    goal = np.arccos(np.clip((u+delta)/np.maximum(np.hypot(u, v), 1e-9), -1., 1.))
    turn = np.zeros_like(angle)
    for first, last in _runs(abs(delta) >= .0005, gap=0):
        # The two solutions meet at a vertical bend. Choose the shorter
        # branch for the entire interval, even when breathing changes v's sign.
        span = slice(first, last)
        options = angle[span]+np.array([[-1.], [1.]])*goal[span]
        options = np.unwrap(np.angle(np.exp(1j*options)), axis=1)
        turn[span] = options[np.argmin(np.sum(options**2, axis=1))]
    rotation = matrix(axis*turn[:, None])
    parent = body.sk.joint_parents.tolist()[a]
    body.r[:, a] = inv(world[:, parent]) @ rotation @ world[:, a]
    body.r[:, c] = inv(rotation @ world[:, b]) @ world[:, c]


def _pickup(body, rise):
    """Give a seated reach down to a held item enough trunk flexion before solving either arm."""
    from motion_keys_solve import SIDES, SPINE, chain, ease
    bend = np.zeros(body.n)
    for obj in body.args.get("objects", ()):
        for hold in obj.get("held", ()):
            joint, a = hold["joint"], hold["startFrame"]
            if not joint.endswith("-hand") or rise[a] < .005:
                continue
            side = joint.split("-")[0]
            arm = body.arm(side)
            # The palm extends past the wrist and the shoulder girdle can come forward.
            reach = arm.full+np.linalg.norm(SIDES[side]["palm"])+.05
            previous = None
            for row in body.args["poses"]:
                f, hand = row["frame"], row.get(side+"Hand", {})
                if abs(f-a) > 45 or "position" not in hand or hand.get("space", "world") != "world":
                    continue
                point = np.asarray(hand["position"])
                if point[1] >= body.p[f, 1] or (point-body.p[f]) @ body.heading[f, :, 2] < 0.:
                    continue
                short = np.linalg.norm(arm.origin[f]-point)-reach
                if short > 0.:
                    # About 19 cm of extra downward reach per radian of
                    # distributed flexion. Stay bent between nearby grasps.
                    angle = min(np.radians(30.), short/.19)
                    bend = np.maximum(bend, angle*ease(1.-abs(body.t-f)/20.))
                    if previous is not None:
                        start, before = previous
                        if 0 < f-start <= 24:
                            w = ease((body.t[start:f]-start)/(f-start))
                            bend[start:f] = np.maximum(bend[start:f], before+(angle-before)*w)
                    previous = f, angle
    active = bend > 0.
    if active.any():
        body.spread(SPINE, bend[active, None]*[1., 0., 0.], active)
        body.chest = chain(body.r[:, 0], body.p, body.r, SPINE, body.rest)
        body.reaching_down = active


def touch(body, side):
    """Close a small remaining air gap over a solid before recording its offset in the hand."""
    from motion_edit import solve_limb
    from motion_keys_solve import ease, forward, points
    joint = side+"-hand"
    for obj in body.args.get("objects", ()):
        holds = obj.get("held", ())
        if len(holds) != 1 or holds[0]["joint"] != joint or body.windows(joint):
            continue
        f = holds[0]["startFrame"]
        if not body.reaching_down[f]:
            continue
        spec = next((p.get(side+"Hand", {}) for p in body.args["poses"] if p["frame"] == f), {})
        if "position" not in spec or spec.get("space", "world") != "world":
            continue
        world, xyz = forward(body.r, body.p, body.sk, body.rest)
        data = dict(global_rot_mats=world, posed_joints=xyz)
        skin = motion_skin.all_of(joint, world[[f]], xyz[[f]])*body.size
        placed = _placed(body.args, body.n, body.size)
        gap = np.inf
        for solid in placed:
            if solid.carrier != obj["name"] or solid.ghost:
                continue
            rotation, shift = placed.way(solid, body.n)
            local = (skin-shift[f]) @ rotation[f]
            gap = min(gap, motion_seat_support._gap(solid, local, rotation[[f], 1], body.size).min())
        room = (motion_rules.at("reach.target")-.001)/body.size
        room -= np.linalg.norm(points(data, body.sk, joint)[f]-spec["position"])
        if room > 0. and .001 < gap <= .03*body.size:
            dy = -min(gap/body.size, room)*ease(1.-abs(body.t-f)/9.)
            solve_limb(body.r, data, body.sk, joint, dy[:, None]*[0., 1., 0.])


def seated(body):
    """Fit solid seats before the arms so body-relative hands follow and world targets stay fixed."""
    from motion_keys_solve import forward
    seats = sorted(s for s in _supports(body.args) if s.startswith("pelvis@") and s != "pelvis@ground")
    if seats and "seatFit" in body.args.get("layers", {}):
        # An explicit cushion fit compares the original depth with its own
        # candidate. False keeps that original. Both still check actual depth.
        cushions = {row.get("name") for row in body.args.get("obstacles", ()) if row.get("soft")}
        seats = [s for s in seats if s.split("@")[1] not in cushions]
    if not seats:
        return
    before = body.p[:, 1].copy()
    if body.seen:
        # Trace reads hand targets from the delivered body, just as it reads the knees.
        body.p[:, 1] = body.seen["root_positions"][:, 1]
    else:
        placed = _placed(body.args, body.n, body.size)
        for _ in range(4):
            world, xyz = forward(body.r, body.p, body.sk, body.rest)
            moved = body.p[:, 1]-before
            dy = -moved
            for s in seats:
                gap = _seat_gap(world, xyz, s.split("@")[1], placed, body.size, body.ground)
                dy += _seat_lift(body.args["poses"], s, gap-moved, body.size, before)
            dy = _limit(body, xyz, dy, moved, solved=False)
            if abs(dy).max() <= .001:
                break
            _move(body, world, xyz, dy, hands=False)
    body.chest[1][:, 1] += body.p[:, 1]-before
    if body.held:
        _pickup(body, body.p[:, 1]-before)


def _gently(lift, step=.004):
    """A hand that the floor holds up comes to that height and leaves it by at most `step` metres a frame. All at once is a jolt through the whole arm."""
    up = np.maximum(lift, 0.)
    for order in (slice(None), slice(None, None, -1)):
        y = up[order]
        for j in np.flatnonzero(y[:-1] > step):
            for k in range(j+1, len(y)):
                if y[k] >= y[k-1]-step:
                    break
                y[k] = y[k-1]-step
    return np.where(up > np.maximum(lift, 0.), up, lift)


def _loose(body, side):
    """1 where nobody gave this hand a place, 0 at a place or in a contact. relax leaves it to the engine as much as silence does, and then it must not hang into the floor."""
    key = side+"Hand"
    rows = [(p["frame"], float("position" not in p[key] or bool(p[key].get("swings")))) for p in body.args["poses"] if key in p]
    free = np.interp(body.t, *zip(*rows)) if rows else np.ones(body.n)
    for row in body.windows(side+"-hand"):
        free[row["startFrame"]:row["endFrame"]] = 0.
    return free


def delivered(body):
    """Who sits or lies on the floor was moved there after the limbs. What is read back goes by the height that the file has, or a hand beside the hips looks out of reach by as much."""
    if "pelvis@ground" in _supports(body.args):
        body.p[:, 1] = body.seen["root_positions"][:, 1]


def rest(body):
    from motion_edit import solve_limb
    from motion_keys_solve import forward
    supports = _supports(body.args)
    if not any(s.endswith("@ground") for s in supports):
        return
    # Declared knees were solved with the feet. Never swivel them again to
    # hide a residual depth, including when a seat limits the available lift.
    bends = ("elbow",) if any(s.endswith("-knee@ground") for s in supports) else ("knee", "elbow")
    before = body.p[:, 1].copy()
    for iteration in range(4):
        world, xyz = forward(body.r, body.p, body.sk, body.rest)
        if "pelvis@ground" in supports:
            gap = _seat_gap(world, xyz, "ground", (), body.size, body.ground)
            dy = _curve(body.args["poses"], "pelvis@ground", gap, body.size)
            dy = _limit(body, xyz, dy, body.p[:, 1]-before, solved=True)
            if abs(dy).max() > .001:
                _move(body, world, xyz, dy)
                world, xyz = forward(body.r, body.p, body.sk, body.rest)
        # A prone body's knees can point down through the floor. An
        # unoccupied arm can go underneath a body rolling onto its side.
        for side in ("left", "right"):
            joint = side+"-hand"
            loose = _loose(body, side)
            if joint+"@ground" in supports or loose.any():
                gap = motion_skin.all_of(joint, world, xyz)[:, :, 1].min(axis=1)-body.ground
                lift = np.zeros_like(body.p)
                if joint+"@ground" in supports and not iteration:
                    # Translate the solved wrist without changing its orientation.
                    # Do not extend an already short arm beyond its reach, or
                    # repeatedly pull the release down by the remaining gap.
                    short = body.clamps.get(joint, 0.) > motion_rules.at("reach.target")/body.size
                    reachable = np.where(short & (gap > 0.), np.inf, gap)
                    lift[:, 1] = np.maximum(-gap, _curve(body.args["poses"], joint+"@ground", reachable, body.size))
                else:
                    lift[:, 1] = np.maximum(-gap, 0.)*(1. if joint+"@ground" in supports else loose)
                if abs(lift).max() > .001:
                    lift[:, 1] = _gently(lift[:, 1])
                    solve_limb(body.r, dict(global_rot_mats=world, posed_joints=xyz), body.sk, joint, lift)
                    if joint+"@ground" in supports:
                        # Measure against the intended move, even if unreachable.
                        body.surfaced[joint] = body.surfaced.get(joint, 0.)+lift
                    world, xyz = forward(body.r, body.p, body.sk, body.rest)
            for part in bends:
                s = side+"-"+part+"@ground"
                _bend(body, s, world, xyz, implicit=s not in supports)


def anchors(body, rows):
    """An implied ground pin follows the skin adjustment once, never each frame."""
    for row in rows:
        joint = row["joint"]
        if (row["declared"] == "support" and joint in body.surfaced
                and joint+"@ground" in _supports(body.args) and row["object"] == "world"):
            row["anchor"][1] += float(body.surfaced[joint][row["startFrame"], 1])
    return rows


def _alone(stage):
    """Judge keyed translation and rotation against the nearer palm, including the object's own solids."""
    from motion_readback import _runs
    palms = np.stack([p for p, _ in stage.palms.values()], axis=1)
    for row in stage.objects:
        name = row["name"]
        if (not row.get("keys") or name not in stage.moving or
                any(row.get(k) for k in ("mechanism", "held", "drive", "foreign", "flights"))):
            continue
        turn, at = stage.moving[name]
        motion = (np.linalg.norm(np.diff(at, axis=0), axis=1) > 1e-6) | (np.max(abs(np.diff(turn, axis=0)), axis=(1, 2)) > 1e-6)
        if not motion.any():
            continue
        distance = np.linalg.norm(palms-at[:, None], axis=2)
        for solid in stage.placed:
            if solid.carrier == name and not solid.ghost:
                distance = np.minimum(distance, solid.distance(stage.placed.local(solid, palms)))
        nearest = distance.min(axis=1)
        for a, b in _runs(motion, gap=0):
            if nearest[a:b+1].min() <= .12*stage.size:
                continue
            f = int(a)
            yield f"The {name} moves on its own keys at frame {f}. The nearest hand is {nearest[f]:.2f} m away."
            break


def _head_note(stage, row):
    """Try neck pitches on the delivered spine, keeping the back on the floor."""
    from motion_keys_solve import NECK, forward, matrix, offsets_of
    f, head = row["frame"], row.get("head", {})
    if stage.turned[f, 0, 1, 2] < .85 or "lookAt" in head or stage.local is None:
        return

    def gap(world, xyz):
        return motion_skin.all_of("head", world, xyz)[:, :, 1].min(axis=1)*stage.size-stage.ground

    above = gap(stage.turned[[f]], stage.xyz[[f]]/stage.size)[0]
    if above <= motion_rules.at("floor.skin")["warn"]:
        return
    pitch = head.get("pitchDegrees", 0.)
    choices = np.arange(int(pitch), -61, -1)
    local = np.repeat(stage.local[[f]], len(choices), axis=0)
    for j, weight in NECK.items():
        local[:, j] = matrix(np.radians(choices-pitch)[:, None]*[weight, 0., 0.]) @ local[:, j]
    trial = gap(*forward(local, stage.root[[f]]/stage.size, stage.sk, offsets_of(stage.sk)))
    best = np.argmin(abs(trial))
    if abs(trial[best]) < above:
        return (f"The head is {above:.3f} m above the floor at frame {f}. "
                f"Try head.pitchDegrees {choices[best]} for this posture.")


def describe(keys, args, tracks, sk, points):
    from motion_around import of_request
    supports = sorted(_supports(args))
    if not supports and not args.get("objects"):
        return
    stage = of_request(args, tracks, sk)
    lines, raised = [], None
    for s in supports:
        part, place = s.split("@")
        if part == "pelvis":
            gap = _seat_gap(stage.turned, tracks["posed_joints"], place, stage.placed, stage.size, stage.ground/stage.size)
            key, y = part, stage.root[:, 1]
        elif place == "ground" and part.endswith("-hand"):
            key = part.split("-")[0]+"Hand"
            y = points[key][:, 1]
            gap = motion_skin.all_of(part, stage.turned, tracks["posed_joints"])[:, :, 1].min(axis=1)-stage.ground/stage.size
        elif place == "ground" and part.endswith(("-knee", "-elbow")):
            side, joint = part.split("-")
            bone = side.title()+("Shin" if joint == "knee" else "ForeArm")
            key, y = part, stage.joint(bone)[:, 1]
            gap = _height(_joint_patch(bone), stage.turned, tracks["posed_joints"]).min(axis=1)-stage.ground/stage.size
        else:
            continue
        said = set()
        for row in args["poses"]:
            if s not in row.get("support", ()):
                continue
            f = row["frame"]
            away = gap[f]*stage.size > motion_rules.at("floor.skin")["warn"]
            if part == "pelvis" and not away and abs(stage.turned[f, 0, 1, 1]) < .65:
                if place == "ground" and "head" not in said and (note := _head_note(stage, row)):
                    lines.append(note)
                    said.add("head")
                for line in keys["body"]:
                    if line["frame"] == f:
                        line["body"] = line["body"].replace("sits on "+place, "lies on "+place)
            written = row.get(key, {}).get("position")
            if part.endswith("-knee"):
                pelvis = row.get("pelvis", {}).get("position")
                if pelvis and not any(k.startswith("pelvis@") for k in row["support"]):
                    rise = stage.root[f, 1]-pelvis[1]
                    if rise > .02 and (raised is None or rise > raised[0]):
                        raised = rise, f, pelvis[1]
            if away:
                text = f"The {part.replace('-', ' ')} does not touch {place} at frame {f}."
                if part.endswith("-knee"):
                    text += f" It is {gap[f]*stage.size:.3f} m above the floor."
                    if "pelvis@ground" in row["support"]:
                        text += f" Increase {side}Foot.swivelDegrees to open the knee."
                if part == "pelvis":
                    known = place == "ground" or any(place in (o.name, o.carrier) and not o.ghost for o in stage.placed)
                    if not known:
                        text = f"No solid named {place} was supplied to check the pelvis at frame {f}."
                    for line in keys["body"]:
                        if line["frame"] == f:
                            line["body"] = line["body"].replace("sits on "+place, ("does not touch " if known else "unverified support ")+place)
                kind = "away"
            elif part == "pelvis" and gap[f]*stage.size < -.002:
                text = (f"At frame {f} the pelvis needs {-gap[f]*stage.size:.3f} m more lift to clear {place}. "
                        "Keep the feet and hands within reach.")
                kind = "below"
            elif part.endswith("-knee") and gap[f]*stage.size < -motion_rules.at("floor.skin")["warn"]:
                text = f"The {side} knee is {-gap[f]*stage.size:.3f} m below the floor at frame {f}."
                kind = "below"
            elif written and abs(written[1]-y[f]) > .001 and row[key].get("space", "world") == "world":
                text = f"{s} at frame {f} was written at {written[1]:.3f} m and is now at {y[f]:.3f} m."
                kind = "moved"
            else:
                continue
            if kind not in said:
                lines.append(text)
                said.add(kind)
    if raised:
        _, f, written = raised
        lines.append(f"Kneeling at frame {f} raised the pelvis from {written:.3f} m to {stage.root[f, 1]:.3f} m.")
    if stage.objects:
        lines.extend(_alone(stage))
    if lines:
        keys["supportNotes"] = lines

