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


def below(tracks, ground, scale, offset):
    """Every vertex, in bounded batches. Keep simultaneous faults on different limbs separate."""
    from motion_readback import FAILS, _runs
    from motion_keys_solve import points
    limit = motion_rules.at("floor.skin")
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
    found = []
    for i, part in enumerate(motion_skin.PARTS):
        for first, last in _runs(depth[:, i]*scale > limit["warn"], gap=0):
            f = first+int(depth[first:last, i].argmax())
            d = depth[f, i]
            fail = d*scale > limit["fail"]
            if not fail and last-first < limit["frames"]:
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
        d = motion_seat_support._gap(solid, skin, up, size).min(axis=1)
        if solid.soft:
            # Leave 2 mm for convergence, the skin between samples and export rounding.
            d = np.maximum(d, 0.)+np.minimum(d+max(.02, solid.soft)-.002, 0.)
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


def _move(body, world, xyz, dy, *, hands=True):
    """Keep planted soles and placed palms in world space, including their orientation."""
    from motion_edit import solve_limb
    data = dict(global_rot_mats=world, posed_joints=xyz)
    shift = np.zeros_like(body.p)
    shift[:, 1] = dy
    for side in ("left", "right"):
        solve_limb(body.r, data, body.sk, side+"-foot", -shift)
        if hands and (any("position" in p.get(side+"Hand", {}) for p in body.args["poses"]) or body.windows(side+"-hand")):
            solve_limb(body.r, data, body.sk, side+"-hand", -shift)
    body.p += shift


@lru_cache(maxsize=4)
def _joint_patch(joint):
    data = motion_skin.body()
    at = data["bind"][data["names"].index(joint), :3, 3]
    ids = np.flatnonzero(np.linalg.norm(data["points"]-at, axis=1) < .105)
    return Patch(ids, *(data[k] for k in ("points", "normals", "joints", "weights", "bind")))


def _bend(body, support, world, xyz, implicit=False):
    """Rotate the bend around the line between the fixed ends to put the knee or elbow on the plane."""
    from motion_keys_solve import SIDES, matrix, inv, _unit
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
    turn = np.where(abs(delta) < .0005, 0., angle-np.copysign(goal, angle))
    rotation = matrix(axis*turn[:, None])
    parent = body.sk.joint_parents.tolist()[a]
    body.r[:, a] = inv(world[:, parent]) @ rotation @ world[:, a]
    body.r[:, c] = inv(rotation @ world[:, b]) @ world[:, c]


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
            dy = np.zeros(body.n)
            for s in seats:
                gap = _seat_gap(world, xyz, s.split("@")[1], placed, body.size, body.ground)
                dy += _curve(body.args["poses"], s, gap, body.size)
            if abs(dy).max() <= .001:
                break
            _move(body, world, xyz, dy, hands=False)
    body.chest[1][:, 1] += body.p[:, 1]-before


def rest(body):
    from motion_edit import solve_limb
    from motion_keys_solve import forward
    supports = _supports(body.args)
    if not any(s.endswith("@ground") for s in supports):
        return
    for iteration in range(4):
        world, xyz = forward(body.r, body.p, body.sk, body.rest)
        if "pelvis@ground" in supports:
            gap = _seat_gap(world, xyz, "ground", (), body.size, body.ground)
            dy = _curve(body.args["poses"], "pelvis@ground", gap, body.size)
            if abs(dy).max() > .001:
                _move(body, world, xyz, dy)
                world, xyz = forward(body.r, body.p, body.sk, body.rest)
        # A prone body's knees can point down through the floor. An
        # unoccupied arm can go underneath a body rolling onto its side.
        for side in ("left", "right"):
            joint = side+"-hand"
            if joint+"@ground" in supports or not any(side+"Hand" in p for p in body.args["poses"]):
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
                    lift[:, 1] = np.maximum(-gap, 0.)
                if abs(lift).max() > .001:
                    solve_limb(body.r, dict(global_rot_mats=world, posed_joints=xyz), body.sk, joint, lift)
                    if joint+"@ground" in supports:
                        # Measure against the intended move, even if unreachable.
                        body.surfaced[joint] = body.surfaced.get(joint, 0.)+lift
                    world, xyz = forward(body.r, body.p, body.sk, body.rest)
            for part in ("knee", "elbow"):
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


def describe(keys, args, tracks, sk, points):
    from motion_around import of_request
    supports = sorted(_supports(args))
    if not supports and not args.get("objects"):
        return
    stage = of_request(args, tracks, sk)
    lines = []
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
                for line in keys["body"]:
                    if line["frame"] == f:
                        line["body"] = line["body"].replace("sits on "+place, "lies on "+place)
            written = row.get(key, {}).get("position")
            if away:
                text = f"The {part.replace('-', ' ')} does not touch {place} at frame {f}."
                if part == "pelvis":
                    known = place == "ground" or any(place in (o.name, o.carrier) and not o.ghost for o in stage.placed)
                    if not known:
                        text = f"No solid named {place} was supplied to check the pelvis at frame {f}."
                    for line in keys["body"]:
                        if line["frame"] == f:
                            line["body"] = line["body"].replace("sits on "+place, ("does not touch " if known else "unverified support ")+place)
                kind = "away"
            elif written and abs(written[1]-y[f]) > .001 and row[key].get("space", "world") == "world":
                text = f"{s} at frame {f} was written at {written[1]:.3f} m and is now at {y[f]:.3f} m."
                kind = "moved"
            else:
                continue
            if kind not in said:
                lines.append(text)
                said.add(kind)
    if stage.objects:
        lines.extend(_alone(stage))
    if lines:
        keys["supportNotes"] = lines

