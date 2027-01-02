"""Static, independent trials for one authored key. No jobs, clips or generation.

motion_body.py already makes the review mesh. This experiment lives beside its tests.
"""
from itertools import product
from time import perf_counter
from typing import NamedTuple
import unittest

import numpy as np

import motion_craft
import motion_interaction
import motion_keys
import motion_keys_solve as solve
import motion_rules
from motion_around import Stage
from motion_edit import _orthogonal, _unit
from motion_keys_solve import SIDES, apply, body, inv, matrix, vector
from motion_repose import Pose


class Price(NamedTuple):
    usual: float
    low: float
    high: float
    spread: float
    carry: float = np.inf     # kg through a knee, N m at the shoulder or elbow
    speed: float = 180.       # degrees per second


# Regions measured by motion_interaction. Spreads start at motion_follow_solve:28-35.
PRICES = {name: Price(0, *row["limit"], 35) for name, row in motion_rules.JOINTS.items()}
PRICES.update(
    spineBend=Price(0, -35, 70, 18, 105, 100), spineTurn=Price(0, -50, 50, 16, speed=110),
    spineSide=Price(0, -40, 40, 14), neckTurn=Price(0, -75, 75, 30, speed=240),
    neckNod=Price(0, -45, 50, 18), neckTilt=Price(0, -38, 38, 14),
    hipBend=Price(4, -25, 130, 35), hipSide=Price(5, -30, 65, 16),
    knee=Price(3, 0, 150, 45, 100, 150), ankle=Price(0, -58, 40, 16),
    shoulderUp=Price(10, 0, 172, 55, 50), elbow=Price(30, 0, 150, 60, 35),
    forearm=Price(0, -90, 90, 40), wrist=Price(0, -70, 80, 16), wristSide=Price(0, -35, 25, 9),
    collarUp=Price(0, -12, 32, 8), collarForward=Price(0, -22, 25, 8),
    pelvis=Price(0, -40, 40, 20, speed=90))
START = dict(pelvis=1.5, step=8., turn=6., kneel=11.)
WAYS = dict(stand="站着够", lean="探身", squat="蹲下", kneel="跪下", step="挪步", turn="转脚")


def price(angle, joint, penalty=6.):
    """Squared displacement and time from rest, with a rising surcharge in the last quarter."""
    d = angle-joint.usual
    span = np.where(d < 0, joint.usual-joint.low, joint.high-joint.usual)
    edge = np.maximum(0., 4*abs(d)/np.maximum(span, 1e-9)-3)
    cost = (d/joint.spread)**2+(d/joint.speed)**2+penalty*edge**2
    return np.where((angle < joint.low-1e-7) | (angle > joint.high+1e-7), np.inf, cost)


def posture_price(angles, prices, loads, penalty=6.):
    """Per candidate. A side-specific price overrides the shared one."""
    cost = 0.
    for key, angle in angles.items():
        rule = prices.get(key, prices[key[0]])
        cost = cost+price(angle, rule, penalty)
        if key in loads:
            load = loads[key]
            cost += np.where(load > rule.carry, np.inf, 12*(load/max(rule.carry, 1e-9))**2)
    return cost


# Seeds in reference metres. Pelvis height, fore/aft shift, pelvis pitch, spine lean.
STAND = (1., 0., 0., 0.)
LEAN = [(h, z, pitch, bend) for h, z, pitch in
        ((1., 0., 0.), (.99, .035, 6.), (.98, -.03, 13.), (.96, -.065, 24.),
         (.95, -.08, 36.), (.94, -.10, 48.), (.92, -.12, 62.))
        for bend in (6., 17., 30., 44.)]
SQUAT = [(h, z, pitch, bend) for h, z, pitch in
         ((.9, -.08, 18.), (.82, -.10, 24.), (.7, -.13, 28.), (.58, -.14, 28.),
          (.49, -.14, 23.), (.42, -.13, 16.)) for bend in (5., 19., 33., 47.)]
KNEEL = [(h, 0., pitch, bend) for h, pitch in ((.53, 0.), (.48, 8.), (.42, 10.))
         for bend in (0., 16., 32., 48.)]


def trials(goal, side, looking):
    """Choice of support, then alternatives for the trunk. Translation can take several steps."""
    x, y, z = goal
    bearing = np.degrees(np.arctan2(x, z))
    if looking:
        turns = np.unique(np.r_[0., np.arange(15., abs(bearing)+1, 15.), abs(bearing)])*np.sign(bearing)
        bends = [0.] if abs(y-1.65) < .6*np.hypot(x, z) else [0., -25., -12., 15., 30.]
        for turn, yaw, twist, bend in product(turns, (0., 10., 20., 30.), range(0, 51, 5), bends):
            sign = np.sign(bearing-turn)
            yield ("turn" if turn else "lean" if bend else "stand", 1., 0., 0., bend,
                   turn, yaw*sign, twist*sign, 0., 0.)
        return
    sign = SIDES[side]["sign"]
    for way, seeds in (("stand", [STAND]), ("lean", LEAN), ("squat", SQUAT), ("kneel", KNEEL)):
        for seed, twist in product(seeds, (0., -sign*14., -sign*28.)):
            yield way, *seed, 0., 0., twist, 0., 0.
    for seed, gap in product([STAND]+LEAN[::2]+SQUAT, (.02, .18, .32, .46, .58)):
        yield "step", *seed, 0., 0., 0., x-sign*.17, z-gap
    for seed, turn in product([STAND]+LEAN[::3]+SQUAT[::2], (bearing/2, bearing)):
        yield "turn", *seed, turn, 0., 0., 0., 0.


def measured(r, p, sk, rest):
    world, xyz = solve.forward(r, p, sk, rest)
    stage = Stage(dict(global_rot_mats=world, posed_joints=xyz, local_rot_mats=r), sk)
    return stage, motion_interaction.angles(stage)


class Trials(solve.Solver):
    """Use the key solver's independent limb solves. Adjacent rows here are alternatives, never frames."""

    def __init__(self, p, root, spine):
        self.n, self.p, self.sk = len(p), p, solve.skeleton(77)
        self.rest, self.soft = solve.offsets_of(self.sk), {}
        self.r = np.tile(solve.preset("stand")["joints"], (self.n, 1, 1, 1))
        self.r[:, 0] = root
        self.spread(solve.SPINE, vector(spine), slice(None))
        self.chest = solve.chain(root, p, self.r, solve.SPINE, self.rest)

    def leg(self, side, sole, yaw, pitch, swivel):
        spec = SIDES[side]
        hip, knee, ankle = spec["leg"]
        foot = body(yaw, pitch)
        target = sole.copy()
        target[:, 1] += solve.foot_height(foot, pitch)
        limb = self.limb_leg(side, self.r, self.r[:, 0], self.p)
        top, mid, _, miss = limb.solve(target, -spec["sign"]*np.radians(swivel), 0.)
        self.r[:, hip], self.r[:, knee], self.r[:, ankle] = inv(limb.parent) @ top, inv(top) @ mid, inv(mid) @ foot
        self.screw(side)
        self.r[:, spec["toe"]] = body(0., -np.clip(pitch, 0, solve.TOES))
        return miss

    def hand(self, side, target, swivel, palm):
        spec, sign = SIDES[side], SIDES[side]["sign"]
        collar, upper, lower, hand = spec["arm"]
        # Same shoulder help as reach_hand, without spreading it to adjacent trials.
        limb = self.arm(side)
        way = apply(inv(self.chest[0]), target-self.chest[1])-self.rest[collar]
        way[:, 1] = np.maximum(way[:, 1], -.15*np.linalg.norm(way, axis=1))
        full = vector(solve._swing(np.tile(self.rest[upper], (self.n, 1)), way))
        stretch = np.linalg.norm(target-limb.origin, axis=1)/(limb.full+.07)
        share = solve.yielding(np.linalg.norm(full, axis=1), np.radians(20.)*solve.ease((stretch-.6)/.45))
        self.r[:, collar] = matrix(full*share[:, None])
        # End the second link at the palm for a straight wrist. The actual FK bones never change.
        wrist = self.rest[hand].copy()
        self.rest[hand] = wrist+self.r[0, hand] @ spec["palm"]
        limb = self.arm(side)
        self.rest[hand] = wrist
        swing = np.radians(swivel)*sign
        top, mid, _, _ = limb.solve(target, swing, 0.)
        if palm is not None:
            # Fix the palm normal. Aim the fingers along the forearm in that plane, then solve to the wrist.
            y = -_unit(palm, solve.FACE)
            x = _unit(solve.Limb.across(sign*apply(mid, wrist), y), _orthogonal(y))
            turned = np.stack((x, y, np.cross(x, y)), axis=2)
            top, mid, _, _ = self.arm(side).solve(target-apply(turned, spec["palm"]), swing, 0.)
            fore = _unit(apply(mid, wrist), x)
            roll = solve.signed(fore, solve.Limb.across(mid[:, :, 1], fore), solve.Limb.across(y, fore))
            mid = matrix(fore*roll[:, None]) @ mid
            self.r[:, hand] = inv(mid) @ turned
        self.r[:, upper], self.r[:, lower] = inv(limb.parent) @ top, inv(top) @ mid

    def look(self, point, prices):
        """Aim from the moving eyes. Only the head has authored yaw and pitch in a key."""
        yaw = pitch = np.zeros(self.n)
        for _ in range(9):
            self.r[:, 4:7] = np.eye(3)
            self.spread(solve.NECK, vector(body(yaw, pitch)), slice(None))
            neck, head = solve.chain(*self.chest, self.r, solve.NECK, self.rest)
            ray = apply(inv(self.chest[0]), point-head-apply(neck, solve.EYES))
            x, y, z = ray.T
            yaw = np.clip(np.degrees(np.arctan2(x, z)), *prices["neckTurn"][1:3])
            pitch = np.clip(np.degrees(np.arctan2(-y, np.hypot(x, z))), *prices["neckNod"][1:3])
        return np.degrees(np.arccos(np.clip((_unit(ray, [0., 0., 1.])*apply(inv(self.chest[0]), neck[:, :, 2])).sum(1), -1., 1.)))


def balance(stage, mass, weight, hand, supports, kneeling):
    """Signed distance to the support boundary, sampled in 32 directions. Include the load."""
    com = motion_craft.prepare(dict(stage.tracks, root_positions=stage.root), stage.sk, 30, ground=0.).com
    com = (com*mass+weight*hand)/(mass+weight)
    rays = np.stack((np.cos(np.arange(32)*np.pi/16), np.sin(np.arange(32)*np.pi/16)))
    edges, centres = [], []
    for side in supports:
        _, knee, ankle = SIDES[side]["leg"]
        sole = stage.xyz[:, ankle, None]+apply(stage.turned[:, ankle, None], solve.SOLE)
        low = sole[:, :, 1] < .003
        feet = np.where(low[:, :, None], sole[:, :, [0, 2]] @ rays+.035, -np.inf)
        joint = stage.xyz[:, knee]
        cap = np.where(kneeling[side][:, None], joint[:, [0, 2]] @ rays+.04, -np.inf)
        edges.append(np.maximum(feet.max(1), cap))
        centres.append(np.where(kneeling[side][:, None], joint, sole.mean(1))[:, [0, 2]])
    margin = (np.maximum.reduce(edges)-com[:, [0, 2]] @ rays).min(1)
    shares = np.ones((1, stage.n))
    if len(centres) == 2:
        line = centres[1]-centres[0]
        d = ((com[:, [0, 2]]-centres[0])*line).sum(1)/np.maximum((line*line).sum(1), 1e-9)
        shares = np.stack((1.-d, d)).clip(0., 1.)
    return margin, {("knee", s): fraction*(mass+weight) for s, fraction in zip(supports, shares)}


def choose(person, written, goal, kg=0., hold=None):
    """World metres, Y up. E.g. choose(dict(size=1), {}, dict(rightHand=dict(position=[-.17, 1., .45]))).

    One goal, leftHand/rightHand (optional palm) or head (lookAt). Written fields take priority.
    A side override in person['prices'] is keyed by e.g. ('knee', 'right'). hold fixes the way.
    """
    size, prices = person.get("size", 1.), {**PRICES, **person.get("prices", {})}
    if size <= 0 or kg < 0 or len(goal) != 1:
        raise ValueError("Expected one goal, positive size and non-negative load.")
    part, = goal
    looking = part == "head"
    side = "left" if part == "leftHand" else "right"
    at = "lookAt" if looking else "position"
    target = np.array(goal[part][at], float)/size
    supports = [s for s in SIDES if prices.get(("knee", s), prices["knee"]).carry > 0
                and written.get(s+"Foot", {}).get("position", [0., 0., 0.])[1] <= .003*size]
    if not supports:
        raise ValueError("No leg can support this body.")
    fields = dict(pelvis="position yawDegrees pitchDegrees rollDegrees", head="lookAt yawDegrees pitchDegrees rollDegrees",
                  Hand="position palm swivelDegrees", Foot="position yawDegrees pitchDegrees swivelDegrees")
    for key, row in [*goal.items(), *written.items()]:
        if key in ("frame", "name"):
            continue
        kind = key.removeprefix("left").removeprefix("right")
        if kind not in fields or row.get("space", "world") != "world" or set(row)-set(fields[kind].split())-{"space"}:
            raise ValueError("Use world positions, angles and palm directions only.")
    # Work about the written stance, even far from the world origin.
    centres = [np.array(written[s+"Foot"]["position"])/size-[.10*spec["sign"], 0., 0.]
               for s, spec in SIDES.items() if "position" in written.get(s+"Foot", {})]
    origin = np.mean(centres, axis=0) if centres else np.array(written.get("pelvis", {}).get("position", [0., 0., 0.]))/size
    origin[1] = 0.
    rows = list(trials(target-origin, side, looking))
    directed = any("palm" in row for where in (goal, written) for k, row in where.items() if k.endswith("Hand"))
    swings = (0., -40., 40., -80., 80.) if directed else (0.,)
    elbow = np.repeat(swings, len(rows))
    rows *= len(swings)
    names = np.array([r[0] for r in rows])
    height, shift, pitch, bend, turn, yaw, twist, dx, dz = np.array([r[1:] for r in rows]).T
    n = len(rows)
    zero = np.zeros(n)
    pelvis = written.get("pelvis", {})
    pitch = zero+pelvis.get("pitchDegrees", pitch)
    heading = zero+pelvis.get("yawDegrees", turn+yaw)
    roll = pelvis.get("rollDegrees", 0.)
    offset = origin+np.stack((dx, zero, dz), axis=1)
    lateral = zero if len(supports) == 2 else zero+SIDES[supports[0]]["sign"]*.115
    p = offset+apply(body(turn), np.stack((lateral, height, shift), axis=1))
    if "position" in pelvis:
        p[:] = np.array(pelvis["position"])/size
    batch = Trials(p, body(heading, pitch, roll), body(twist, bend))
    allowed = np.ones(n, bool)
    feet, hands, knees = {}, {}, {}
    if all("position" in written.get(s+"Foot", {}) for s in SIDES):
        allowed &= (names != "step") & (names != "turn")
    for s, spec in SIDES.items():
        sign = spec["sign"]
        foot = written.get(s+"Foot", {})
        hip, knee, ankle = spec["leg"]
        down = (names == "kneel") & (s == side)
        knees[s] = down
        if s not in supports:
            allowed &= ~down
        # A kneeling shin ends behind the knee. Place its centre one radius above the floor.
        raised = zero+foot.get("pitchDegrees", np.where(down, 65., 0.))
        forward = zero+foot.get("yawDegrees", turn+6*sign)
        swivel = zero+foot.get("swivelDegrees", 0.)
        sole = offset+apply(body(turn), np.stack((zero+.10*sign, zero+.045*(s not in supports),
                                                  np.where(names == "kneel", .36, 0.)), axis=1))
        thigh = p+apply(batch.r[:, 0], batch.rest[hip])
        leg = [np.linalg.norm(batch.rest[j]) for j in (knee, ankle)]
        high = solve.foot_height(body(forward, raised), raised)
        reach = np.sqrt(np.maximum(0., leg[0]**2-(thigh[:, 1]-solve.KNEE)**2))
        back = np.sqrt(np.maximum(0., leg[1]**2-(high-solve.KNEE)**2))
        sole[down, 0], sole[down, 2] = thigh[down, 0], (thigh[:, 2]+reach-back)[down]
        if "position" in foot:
            sole[:] = np.array(foot["position"])/size
        allowed &= batch.leg(s, sole, forward, raised, swivel) < 1e-7
        feet[s] = sole, forward, raised, swivel
    for s, spec in SIDES.items():
        key = s+"Hand"
        row = {**goal.get(key, {}), **written.get(key, {})}
        if not row:
            continue
        if "position" not in row:
            # A direction alone leaves the palm at the relaxed arm's point.
            turned, end = solve.chain(*batch.chest, batch.r, spec["arm"], batch.rest)
            point = end+apply(turned, spec["palm"])
        else:
            point = np.asarray(row["position"])/size
        normal = row.get("palm")
        if isinstance(normal, str):
            normal = apply(body(heading), solve.palm_way(s, normal))
        elif normal is not None:
            normal = np.tile(normal, (n, 1))
        if normal is not None and np.linalg.norm(normal[0]) == 0:
            raise ValueError("Missing palm direction.")
        swivel = zero+row.get("swivelDegrees", elbow if normal is not None else 0.)
        batch.hand(s, point, swivel, normal)
        hands[s] = row, swivel
    head = written.get("head", goal.get("head", {}))
    if "lookAt" in head and len(head) > 1:
        raise ValueError("Give head angles or lookAt.")
    if "lookAt" in head:
        error = batch.look(np.array(head["lookAt"])/size, prices)
        if "lookAt" in written.get("head", {}):
            allowed &= error < 1e-4
    else:
        nod = head.get("pitchDegrees", np.clip(-.5*(pitch+bend), -35., 35.))
        batch.spread(solve.NECK, vector(body(zero+head.get("yawDegrees", 0.), nod, head.get("rollDegrees", 0.))), slice(None))
    stage, angles = measured(batch.r, p, batch.sk, batch.rest)
    for s, spec in SIDES.items():
        _, knee, _ = spec["leg"]
        up = stage.xyz[:, knee, 1]
        allowed &= np.where(knees[s], abs(up-solve.KNEE) < .002, up >= solve.KNEE)
        allowed &= angles["hipBend", s] <= 80.+.65*angles["knee", s]
        shoulder = np.degrees(vector(batch.r[:, spec["arm"][0]]))*spec["sign"]
        angles["collarUp", s], angles["collarForward", s] = shoulder[:, 2], -shoulder[:, 1]
        placed = written.get(s+"Hand", {})
        if "position" in placed:
            allowed &= np.linalg.norm(stage.palms[s][0]*size-placed["position"], axis=1) < 1e-7
    angles["pelvis", ""] = (heading-turn+180.) % 360.-180.
    hand = stage.palms[side][0]
    mass = person.get("mass", 70.*size**3)
    margin, loads = balance(stage, mass, kg, hand, supports, knees)
    for key, j in zip(("shoulderUp", "elbow"), SIDES[side]["arm"][1:3]):
        arm = np.linalg.norm((hand-stage.xyz[:, j])[:, [0, 2]], axis=1)
        loads[key, side] = kg*solve.GRAVITY*arm*size
    loads["spineBend", ""] = kg*solve.GRAVITY*size*np.linalg.norm((hand-p)[:, [0, 2]], axis=1)
    if looking:
        ray = target-stage.joint("Head")-apply(stage.turn("Head"), solve.EYES)
        miss = np.degrees(np.arccos(np.clip((_unit(ray, [0., 0., 1.])*stage.turn("Head")[:, :, 2]).sum(1), -1., 1.)))
    else:
        miss = np.linalg.norm(hand-target, axis=1)*size
    palm_error = zero
    if not looking and "palm" in goal[part]:
        normal = goal[part]["palm"]
        normal = apply(body(heading), solve.palm_way(side, normal)) if isinstance(normal, str) else np.tile(normal, (n, 1))
        cosine = (stage.palms[side][1]*_unit(normal, solve.FACE)).sum(1)
        palm_error = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
    start = {**START, **person.get("start", {})}
    cost = posture_price(angles, prices, loads, person.get("penalty", 6.))
    cost += (abs(angles["pelvis", ""])+abs(pitch)+abs(p[:, 1]-1.) > 1e-6)*start["pelvis"]
    cost += (elbow/55.)**2+(kg/12.)**2*(bend/14.)**2
    cost += (names == "step")*start["step"]+4*(dx**2+dz**2)
    cost += (names == "turn")*start["turn"]+(turn/65)**2+(names == "kneel")*start["kneel"]
    cost += (np.maximum(.045-margin, 0.)/.015)**2
    cost += np.maximum(0., miss-1e-6)*(5. if looking else 1800./size)+(palm_error/10.)**2
    cost[~allowed | (margin < 0) | ~np.isfinite(cost)] = np.inf
    costs = {k: float(cost[names == k].min(initial=np.inf)) for k in WAYS}
    way = hold or min(costs, key=costs.get)
    if not np.isfinite(costs[way]):
        raise ValueError("No supported trial respects the written parts, load and joint limits.")
    i = np.flatnonzero((names == way) & (cost == costs[way]))[0]
    pose = Pose(batch.r[i], p[i], batch.sk)
    neck = solve.attitude((inv(stage.turn("Chest")[i]) @ stage.turn("Head")[i])[None])[0][0]
    key = dict(frame=0, name=way, support=[s+"-foot" for s in supports],
               pelvis=dict(position=(pose.p*size).tolist(), yawDegrees=float(heading[i]), pitchDegrees=float(pitch[i]), rollDegrees=roll),
               spine=dict(leanDegrees=float(bend[i]), twistDegrees=float(twist[i])),
               head=dict(yawDegrees=float(neck[0]), pitchDegrees=float(neck[1]), rollDegrees=float(neck[2])))
    for s, (sole, forward, raised, swivel) in feet.items():
        key[s+"Foot"] = dict(position=(sole[i]*size).tolist(), yawDegrees=float(forward[i]),
                             pitchDegrees=float(raised[i]), swivelDegrees=float(swivel[i]))
        key[s+"Hand"] = dict(relax=True)
    for s, (row, swivel) in hands.items():
        j = SIDES[s]["arm"][-1]
        actual = pose.at[j]+pose.world[j] @ SIDES[s]["palm"]
        key[s+"Hand"] = dict(row, position=(actual*size).tolist(), swivelDegrees=float(swivel[i]))
    for k, value in written.items():
        if isinstance(value, dict):
            if "lookAt" in value:
                key[k] = {}
            key[k] = {**key.get(k, {}), **value}
        else:
            key[k] = value
    unit = "°" if looking else "cm"
    gap = miss[i] if looking else miss[i]*100
    label = "原地看" if looking and way == "stand" else WAYS[way]
    other = min((k for k in costs if k != way), key=costs.get)
    why, cause = "按指定方式", "was fixed"
    if not hold and np.isfinite(costs[other]):
        saving = costs[other]-costs[way]
        why, cause = f"比{WAYS[other]}省{saving:.2f}分", f"costs {saving:.2f} less than {other}"
    elif not hold:
        why, cause = "是唯一可行办法", "is the only feasible way"
    reason = dict(zh=f"{label}{why}，目标差{gap:.2f}{unit}，重心在支撑边内{100*size*margin[i]:.1f}厘米。",
                  en=f"{way.capitalize()} {cause}, with {gap:.2f} {unit} error and {100*size*margin[i]:.1f} cm inside support.")
    return dict(way=way, pose=key, costs=costs, reason=reason, miss=float(miss[i]), balance=float(margin[i]*size),
                palmMiss=float(palm_error[i]), met=bool(miss[i] <= (1. if looking else .02) and palm_error[i] < 1.),
                angles={s+name: float(a[i]) for (name, s), a in angles.items()},
                loads={s+name: float(a[i]) for (name, s), a in loads.items()}, rotations=pose.r.tolist())


# ------------------------------ paired tests and reproducible measurements
STIFF = {"neckTurn": PRICES["neckTurn"]._replace(low=-10, high=10, spread=5)}
LIMITED = {("knee", "right"): PRICES["knee"]._replace(high=40)}
UNLOADED = {("knee", "right"): PRICES["knee"]._replace(carry=0)}
FIELDS = ("rightknee", "righthipBend", "spineBend", "rightshoulderUp", "rightelbow")


def reach(y, z, size=1., kg=0., prices=None, written=None, hold=None, **more):
    goal = dict(rightHand=dict(position=[-.17, y, z], **more))
    return choose(dict(size=size, prices=prices or {}), written or {}, goal, kg, hold)


def look(degrees, prices=None):
    a = np.radians(degrees)
    return choose(dict(prices=prices or {}), {}, dict(head=dict(lookAt=[3*np.sin(a), 1.65, 3*np.cos(a)])))


def play(result, size=1., alive=.6):
    """Repeat the whole key over a short take. Read the last frame from rotations alone."""
    sk, n = solve.skeleton(77), 9
    poses = [dict(result["pose"], frame=f) for f in (0, n-1)]
    args = motion_keys.prepared(dict(poses=poses, characterScale=size, groundMetres=0., layers=dict(alive=alive)))
    motion_keys.validate(args, n)
    stepped, _, sourced = motion_keys.walked(args, None, n)
    _, _, (r, p, *_) = motion_keys.solved(args, stepped, None, n, sourced, sk, lambda _: None)
    stage, angles = measured(r, p, sk, solve.offsets_of(sk))
    key = result["pose"]
    palm = stage.palms["right"][0][-1]*size
    hand = np.linalg.norm(palm-key["rightHand"]["position"])
    pelvis = np.linalg.norm(p[-1]*size-key["pelvis"]["position"])
    delta = [angles[name, s][-1]-result["angles"][s+name] for name, s in
             (("knee", "left"), ("knee", "right"), ("spineBend", ""), ("elbow", "right"))]
    return 100*hand, 100*pelvis, *delta


class BodyTests(unittest.TestCase):
    def test_height(self):
        high, low = (reach(y, .45) for y in (.8, .2))
        self.assertLess(high["angles"]["righthipBend"], low["angles"]["righthipBend"])
        self.assertTrue(high["met"] and low["met"])

    def test_distance(self):
        near, far = (reach(1.2, z) for z in (.45, 1.2))
        self.assertNotEqual(near["way"], "step")
        self.assertEqual(far["way"], "step")
        self.assertLess(far["miss"], .001)

    def test_size(self):
        tall, small = (reach(1.6, .45, size) for size in (1., .65))
        self.assertTrue(tall["met"])
        self.assertGreater(small["miss"], .2)

    def test_load(self):
        light, heavy = (reach(.8, .45, kg=kg) for kg in (0., 12.))
        self.assertLess(heavy["angles"]["spineBend"], light["angles"]["spineBend"])
        self.assertEqual(heavy["way"], "step")

    def test_knee(self):
        free, stiff, sore = (reach(.2, .6, prices=rule) for rule in ({}, LIMITED, UNLOADED))
        self.assertGreater(free["angles"]["rightknee"], 40.)
        self.assertLessEqual(stiff["angles"]["rightknee"], 40.)
        self.assertGreater(stiff["miss"], free["miss"])
        self.assertEqual(sore["pose"]["support"], ["left-foot"])
        self.assertEqual(sore["loads"]["leftknee"], 70.)
        self.assertGreater(sore["balance"], 0.)

    def test_look(self):
        free, stiff = (look(75, rule) for rule in ({}, STIFF))
        self.assertLessEqual(abs(stiff["angles"]["neckTurn"]), 10.)
        self.assertTrue(stiff["met"] and free["met"])
        self.assertEqual((free["way"], stiff["way"]), ("stand", "turn"))

    def test_written(self):
        fixed = dict(pelvis=dict(position=[0., .96, 0.], pitchDegrees=3.),
                     leftFoot=dict(position=[.1, 0., 0.]), leftHand=dict(position=[.2, 1., .37]),
                     head=dict(lookAt=[.2, 1.4, 2.]))
        result = reach(1.1, .45, written=fixed)
        for part, row in fixed.items():
            for k, v in row.items():
                self.assertEqual(result["pose"][part][k], v)
        pose = Pose(np.array(result["rotations"]), np.array(fixed["pelvis"]["position"]), solve.skeleton(77))
        np.testing.assert_allclose(pose.of("LeftHand")+pose.world[14] @ SIDES["left"]["palm"], [.2, 1., .37], atol=1e-7)
        with self.assertRaises(ValueError):
            reach(1., 1., written=dict(pelvis=dict(position=[0., 3., 0.])))

    def test_written_stance(self):
        feet = dict(leftFoot=dict(position=[2.1, 0., 3.]), rightFoot=dict(position=[1.9, 0., 3.]))
        a = choose({}, feet, dict(leftHand=dict(position=[2.17, 1.2, 3.45])))
        self.assertTrue(a["met"])
        self.assertEqual(a["pose"]["leftFoot"]["position"], feet["leftFoot"]["position"])
        self.assertEqual(a["costs"]["step"], np.inf)

    def test_palm_and_repeat(self):
        a, b = [reach(1.1, .45, palm=[0., 1., 0.]) for _ in range(2)]
        self.assertEqual(a, b)
        self.assertTrue(a["met"])
        self.assertLess(a["palmMiss"], 1e-4)
        self.assertEqual(a["costs"][a["way"]], min(a["costs"].values()))

    def test_play(self):
        self.assertLess(play(reach(1.2, .45), alive=0.)[0], 2.)


def timed(function, *args):
    start = perf_counter()
    result = function(*args)
    return result, (perf_counter()-start)*1000


def grid(size, kg, penalty=6.):
    """Each cell has way, knee/hip/back/upper arm/elbow, miss and margin in cm, milliseconds."""
    rows = []
    for y, z in product(range(12), range(1, 8)):
        goal = dict(rightHand=dict(position=[-.17, y/5, z/5]))
        result, ms = timed(choose, dict(size=size, penalty=penalty), {}, goal, kg)
        rows.append([result["way"], *(round(result["angles"][name]) for name in FIELDS),
                     100*result["miss"], 100*result["balance"], ms])
    return rows


def jumps(hold=False, slack=0.):
    """Compare all local rotations. Either lock the first way, or allow a price gap before switching."""
    peak, previous, switches, fixed, worst, times = 0., None, 0, None, 0., []
    for cm in range(20, 141):
        row, ms = timed(reach, 1.2, cm/100, 1., 0., None, None, fixed)
        if slack and previous and row["way"] != previous["way"]:
            old = previous["way"]
            if row["costs"][old] <= min(row["costs"].values())+slack:
                same, more = timed(reach, 1.2, cm/100, 1., 0., None, None, old)
                ms += more
                if same["met"]:
                    row = same
        times.append(ms)
        if hold:
            fixed = row["way"]
        worst = max(worst, row["miss"]*100)
        if previous:
            delta = inv(np.array(previous["rotations"])) @ row["rotations"]
            change = np.degrees(np.linalg.norm(vector(delta), axis=1))
            switches += previous["way"] != row["way"]
            if change.max() > peak:
                peak = change.max()
                where = cm, solve.skeleton(77).bone_order_names[change.argmax()], previous["way"], row["way"]
        previous = row
    return peak, where, switches, worst, np.percentile(times, [0, 50, 95, 100])


CASES = [(1.6, .45, 1., 0.), (1.2, .45, 1., 0.), (.8, .45, 1., 0.), (.2, .45, 1., 0.),
         (.2, .6, 1., 0.), (.1, .2, 1., 0.), (1.2, 1.2, 1., 0.), (.8, .45, 1., 12.),
         (1.2, .45, .65, 0.), (.8, .45, 1.12, 12.)]


def takes():
    for y, z, size, kg in CASES:
        row, ms = timed(reach, y, z, size, kg)
        print(y, z, size, kg, row["way"], round(ms, 1), round(100*row["miss"], 2))
        for alive in (0., .6):
            delta, duration = timed(play, row, size, alive)
            print(alive, *np.round(delta, 4), round(duration, 1))


if __name__ == "__main__":
    unittest.main()
