"""Optional open-hand proposals for an explicit plane. Keep the arm controls, timing and in-plane keys."""
from copy import deepcopy

import numpy as np

import motion_interaction
import motion_keys_solve as solver
import motion_rules
import motion_skin
import motion_surface_check as surface
import motion_surface_trace as trace


def _plane(stage, row):
    """Origin and outward normal of a ground plane or a finite, possibly moving, box top."""
    a, b = row["startFrame"], row["endFrame"]
    if row["surface"] == "ground":
        return np.tile([0., stage.ground, 0.], (b-a, 1)), np.tile([0., 1., 0.], (b-a, 1)), None
    if row.get("face") != "top":
        raise ValueError("For palm fitting choose ground or a box with face top.")
    solid = stage.placed.solids[surface._obstacle(row, stage.obstacles)]
    spin = np.broadcast_to(solid.turned, (b-a, 3, 3))
    centre = np.broadcast_to(solid.middle, (b-a, 3))
    way = stage.placed.way(solid, b)
    if way is not None:
        spin = way[0][a:b] @ spin
        centre = way[0][a:b] @ solid.middle+way[1][a:b]
    side = row["part"].split("-")[0]
    local = np.einsum("ni,nij->nj", stage.palms[side][0][a:b]-centre, spin)
    if np.any(np.abs(local[:, [0, 2]]) > solid.half[[0, 2]]):
        raise ValueError("Keep the palm centre over the face throughout the window.")
    up = spin[:, :, 1]
    return centre+up*solid.half[1], up, solid.carrier


def _heights(stage, side, frames, shapes, origin, up):
    """Preview finger curls at solved wrists before spending a whole solve on a candidate."""
    ids = solver.SIDES[side]["fingers"]
    k, n = len(shapes), len(frames)
    r = np.repeat(stage.local[frames][None], k, axis=0)
    r[:, :, ids.start:ids.stop] = [[solver.finger_joints(side, shape) for shape in batch] for batch in shapes]
    data = dict(local_rot_mats=r.reshape(-1, 77, 3, 3), root_positions=np.tile(stage.root[frames]/stage.size, (k, 1)))
    tracks = solver.replay(data, stage.sk)
    joints, weights = surface._binding(side+"-hand")
    rot = tracks["global_rot_mats"][:, joints]*stage.size
    at = tracks["posed_joints"][:, joints]*stage.size-np.tile(origin, (k, 1))[:, None]
    projected = np.einsum("ni,nmij->nmj", np.tile(up, (k, 1)), np.concatenate((rot, at[..., None]), axis=-1))
    return (projected.reshape(k*n, -1) @ weights).reshape(k, n, -1)


def _shape(stage, side, frames, original, origin, up):
    """Choose each finger separately from a mild curl range, keeping the original if already close."""
    grid = [i/100 for i in range(5, -26, -3)]
    trials = [original]+[[{**s, **dict.fromkeys(solver.DIGITS, value)} for s in original] for value in grid]
    y = _heights(stage, side, frames, trials, origin, up)/stage.size
    names = np.array([stage.names[i] for i in motion_skin.owners(side+"-hand")])
    palm = trace.regions(side)[0]
    lowest = y[:, :, palm].min(axis=2)
    result = deepcopy(original)
    for digit in solver.DIGITS:
        delta = y[:, :, np.char.find(names, digit.capitalize()) >= 0].min(axis=2)-lowest
        # Some flex is fine. A finger below the palm would prop it up once the whole hand is lowered.
        cost = np.abs(delta-.002)+2.*np.maximum(-delta-.002, 0.)
        cost[1:] += .001+.008*np.abs(grid)[:, None]
        for j, index in enumerate(cost.argmin(axis=0)):
            if index:
                result[j][digit] = grid[index-1]
    y = _heights(stage, side, frames, [result], origin, up)[0]
    return result, -.56*y.min(axis=1)-.44*y[:, palm].min(axis=1)


def _shapes(take, field, frames):
    result = []
    for f in frames:
        hand = take.poses[f][field]
        fingers = hand.get("fingers", "open")
        spec = dict(shape=fingers) if isinstance(fingers, str) else fingers
        if ("thumb" in hand or spec.get("shape", "relaxed") not in ("open", "relaxed")
                or any(isinstance(spec.get(d), list) or spec.get(d, 0.) > .15 for d in solver.DIGITS)):
            raise ValueError("Palm fitting needs open or relaxed fingers, without a thumb aim or individual joint angles.")
        result.append(spec)
    return result


def _settle(row, frames):
    a, b = row["startFrame"], row["endFrame"]
    tol = min(trace.BAND, row["toleranceMetres"])
    result = []
    for j, f in enumerate(frames):
        left = (frames[j-1]+f)//2 if j else a
        right = (frames[j+1]+f)//2+1 if j+1 < len(frames) else b
        s = slice(left-a, right-a)
        low = np.asarray(row["signedMetres"][s])
        palm = np.asarray(row["trace"]["palm"]["signedMetres"][s])
        bottom, top = low.min(), low.max()
        if bottom >= -tol and palm.max() <= tol:
            step = 0.
        elif top <= tol:
            # Lower toward the palm only as far as the deepest finger allows.
            step = max(-bottom-.6*tol, -np.median(.5*(low+palm)))
        elif bottom >= -tol:
            step = max(-bottom-.85*tol, -top+.6*tol)
        else:
            step = -.5*(bottom+top)
        result.append(.9*step)
    return result


class Palm:
    """Plan for one hand window. The proposal remains local and either replays exactly or is withheld."""
    def __init__(self, first, index, field, frames):
        self.index, self.field, self.frames = index, field, frames
        row = first.rows[index]
        self.side = row["part"].split("-")[0]
        self.a, self.b = row["startFrame"], row["endFrame"]
        self.original = _shapes(first, field, frames)
        if "palm" not in row.get("trace", {}):
            raise ValueError("Choose ground or a box with face top and a measurable hand.")
        self._normal(first)
        self.authored = {f: first.poses[f][field] for f in frames}
        self.protected = set()
        self.old = np.array([first.poses[f][field]["position"] for f in frames])

    def _normal(self, take):
        stage, row = take.stage, take.rows[self.index]
        origin, up, carrier = _plane(stage, row)
        faces = stage.palms[self.side][1][self.a:self.b]
        if np.any(np.sum(-faces*up, axis=1) < .70):
            raise ValueError("Aim the palm toward the surface before fitting it.")
        return origin, up, carrier

    def write(self, take, poses, initial):
        stage, row = take.stage, take.rows[self.index]
        origin, up, carrier = self._normal(take)
        ids = np.subtract(self.frames, self.a)
        if initial:
            fingers, step = _shape(stage, self.side, self.frames, self.original, origin[ids], up[ids])
        else:
            step = _settle(row, self.frames)
        for j, f in enumerate(self.frames):
            if f in self.protected:
                poses[f][self.field] = deepcopy(self.authored[f])
                continue
            hand = poses[f][self.field]
            direction = up[ids[j]]
            space = hand.get("space", "world")
            if space != "world":
                if space != carrier:
                    raise ValueError("Fit a palm in world space or in the space of the working face.")
                direction = stage.moving[space][0][f].T @ direction
            if initial and fingers[j] != self.original[j]:
                hand["fingers"] = fingers[j]
            delta = np.clip(step[j], -.06*stage.size, .06*stage.size)*direction
            target = np.array(hand["position"])+delta
            if np.linalg.norm(target-self.old[j]) > .09*stage.size:
                raise ValueError("Move the hand closer to the surface before asking for a local fit.")
            hand["position"] = [round(float(x), 7) if abs(d) > 1.e-9 else old for x, d, old in zip(target, delta, hand["position"])]

    def turned(self, first, take):
        """IK may spin a directed palm about its normal. Retry with the nearest affected keys put back."""
        s = slice(self.a, self.b)
        joint = self.side.capitalize()+"Hand"
        change = np.einsum("nij,nij->n", first.stage.turn(joint)[s], take.stage.turn(joint)[s])
        bad = np.flatnonzero(change < 1.+2.*np.cos(np.radians(25.)))+self.a
        free = np.array([f for f in self.frames if f not in self.protected])
        if len(bad) and len(free):
            self.protected.update(free[np.abs(free[:, None]-bad).argmin(axis=0)])
        return len(bad) > 0

    def safe(self, first, take):
        self._normal(take)
        before, after = (t.rows[self.index]["trace"] for t in (first, take))
        if any(after[key] < before[key] for key in ("withinReferenceFrames", "longestWithinReferenceFrames")):
            return "The trial would lose continuous reference contact."
        x, y = (np.array(r["path"]["xzMetres"]) for r in (before, after))
        if np.max(np.linalg.norm(y-x, axis=1)) > .01*take.stage.size:
            return "The palm would leave its in-plane path."
        if after["palm"]["withHandFrames"] < before["palm"]["withHandFrames"]:
            return "The trial would lose palm contact."
        s = slice(self.a, self.b)
        old, new = (motion_interaction.angles(t.stage) for t in (first, take))
        for key in ("wrist", "wristSide"):
            easy, limit = (motion_rules.JOINTS[key][name] for name in ("easy", "limit"))
            x, y = old[key, self.side][s], new[key, self.side][s]
            low, high = max(limit[0], min(easy[0], x.min())-5.), min(limit[1], max(easy[1], x.max())+5.)
            if y.min() < low or y.max() > high:
                return "The trial would strain the wrist."


def plans(first):
    import motion_surface_fit as fit
    result = []
    unavailable = ""
    for i, row in enumerate(first.rows):
        part = row.get("part")
        if part not in fit.HANDS:
            continue
        field, a, b = fit.HANDS[part], row["startFrame"], row["endFrame"]
        if (fit._locked(first.args, part, a, b)
                or any(joint == part and start < b and a < end for _, joint, start, end, _ in first.stage.holds())):
            unavailable = "Fit an unpinned hand without a hold in this window."
            continue
        overlap = next((p for p in result if p.field == field and p.a < b and a < p.b), None)
        if overlap:
            # A finite patch may also be checked against the floor beneath it. Edit once, guard both.
            x, u, _ = overlap._normal(first)
            y, v, _ = _plane(first.stage, row)
            if ((overlap.a, overlap.b) == (a, b) and np.allclose(u, v, atol=1.e-8)
                    and np.allclose(np.sum((x-y)*u, axis=1), 0., atol=1.e-8)):
                continue
            raise ValueError("Choose one working face per hand at a time.")
        frames = [f for f, pose in first.poses.items() if a <= f < b and "position" in pose.get(field, {})]
        if not frames:
            raise ValueError("Write hand positions inside the window before fitting the palm.")
        result.append(Palm(first, i, field, frames))
    if not result:
        raise ValueError(unavailable or "Declare a hand surface check to fit an open palm.")
    return result


def search(first, result, rounds):
    import motion_surface_fit as fit
    targets = plans(first)
    result["palmChecks"] = [p.index for p in targets]
    total = sum(p.b-p.a for p in targets)

    def count(take):
        return sum(take.rows[p.index]["trace"]["palm"]["withHandFrames"] for p in targets)

    take = best = first
    if count(first) == total:
        return best, "The palm and hand already meet the reference band."
    why = "No safe gain in palm contact. Check reach and aim the palm along the surface normal."
    for i in range(rounds):
        poses = deepcopy(take.poses)
        try:
            for p in targets:
                p.write(take, poses, i == 0)
        except ValueError as exc:
            why = str(exc)
            break
        trial = dict(take.args, poses=list(poses.values()))
        if trial == take.args:
            break
        take = fit._Take(trial, first.sk)
        result.update(tested=True, rounds=i+1)
        turns = [p.turned(first, take) for p in targets]  # Mark affected keys on both hands before retrying.
        if any(turns):
            why = "The trial would turn the hand too far from the authored path."
            continue
        reason = fit._regression(first.goals, take.goals) or fit._worse(first.rows, take.rows)
        if not reason:
            for p in targets:
                try:
                    reason = p.safe(first, take)
                except ValueError as exc:
                    reason = str(exc)
                if reason:
                    break
        if reason:
            why = reason
            continue
        if count(take) > count(best):
            best = take
            if count(best) == total:
                break
    result.update(palmReferenceFrames=count(best), palmRemainingFrames=total-count(best))
    return best, why
