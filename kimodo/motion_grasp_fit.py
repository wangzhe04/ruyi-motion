"""Optional finger shape proposals for held props. Bindings, palm keys and timings stay authored."""
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from compose import skeleton
from motion_around import of_request
import motion_fixes
import motion_grasp as grasp
import motion_interaction
import motion_keys as keys
import motion_keys_solve as solver
import motion_rules
import motion_skin
import motion_surface_fit as fit

SCHEMA = "ruyi.motion.graspFit.v1"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def apply(args, edits):
    """Apply proposed bends to a fresh copy. A hand edited since the trial cannot reuse it."""
    request = deepcopy(args)
    poses = {p["frame"]: p for p in request["poses"]}
    for edit in edits:
        f, field = edit["frame"], edit["field"]
        hand = poses.get(f, {}).get(field)
        if field not in fit.HANDS.values() or not hand or hand != edit["was"] or hand.get("fingers") != "grip":
            raise ValueError(f"The {field} grip at frame {f} changed. Measure the request again.")
        hand["fingers"] = deepcopy(edit["fingers"])
    keys.validate(request)
    return request


@lru_cache(maxsize=2)
def _groups(part):
    """Vertex indices by dominant finger, with the hand itself in the last group."""
    body = motion_skin.body()
    names = np.array([body["names"][j] for j in motion_skin.owners(part)])
    fingers = [np.char.find(names, digit.capitalize()) >= 0 for digit in FINGERS]
    return [np.flatnonzero(mask) for mask in (*fingers, ~np.any(fingers, axis=0))]


def _preview(stage, part, frames, shapes, pieces):
    """Try many finger bends together at the existing wrists. The whole take is solved again before recommending."""
    side = part.split("-")[0]
    ids = solver.SIDES[side]["fingers"]
    k, n = len(shapes), len(frames)
    r = np.repeat(stage.local[frames][None], k, axis=0)
    r[:, :, ids.start:ids.stop] = np.array([solver.finger_joints(side, x) for x in shapes])[:, None]
    data = dict(local_rot_mats=r.reshape(-1, 77, 3, 3), root_positions=np.tile(stage.root[frames]/stage.size, (k, 1)))
    tracks = solver.replay(data, stage.sk)
    posed = SimpleNamespace(turned=tracks["global_rot_mats"], xyz=tracks["posed_joints"]*stage.size, size=stage.size)
    points = grasp._points(posed, part, slice(None))
    spin, shift = stage.placed.way(pieces[0], stage.n)
    at = np.tile(frames, k)
    local = (points-shift[at, None]) @ spin[at]
    d = np.full(points.shape[:2], np.inf)
    for piece in pieces:
        np.minimum(d, grasp._distances(local, piece), out=d)
    return d.reshape(k, n, -1)


def _cost(d, weights):
    """Rank previews only. Reward close samples and penalize both lost contact and depth in millimetres."""
    low = d.min(axis=2)*1000
    miss = np.maximum(low-4., 0.).mean(axis=1)
    depth = np.maximum(-low-3., 0.)
    near = (np.abs(d) <= grasp.BAND) @ weights
    deep = (d < -grasp.REVIEW) @ weights
    return depth.max(axis=1)+.6*depth.mean(axis=1)+12.*deep.mean(axis=1)+.42*miss-3.*near.mean(axis=1)


def _shape(stage, part, a, b, hold, pieces):
    # A hanging prop can change direction in the hand. Otherwise the grip is mostly rigid.
    frames = np.linspace(a, b-1, min(b-a, 7 if hold.get("hangs") else 2), dtype=int)
    options = [-.16, 0., .15, .30, .45, .6, .75, .9, 1., [.05, .55, .6], [.2, .8, .75], [.5, .95, .75], [.8, .45, .25], [.95, .2, .15], [1., 0., 0.]]
    weights = grasp._weights(part)
    candidates = []
    for spread in (0., .35, .75):
        trial = dict(shape="grip", spread=spread)
        shapes = [trial]+[dict(trial, **dict.fromkeys(FINGERS, v)) for v in options]
        gap = _preview(stage, part, frames, shapes, pieces)
        for digit, ids in zip(FINGERS, _groups(part)):
            w = weights[ids]
            i = _cost(gap[:, :, ids], w/w.sum()).argmin()
            if i:
                trial[digit] = options[i-1]
        candidates.append(trial)
    combined = _preview(stage, part, frames, candidates, pieces)
    return candidates[_cost(combined, weights).argmin()]


def _edits(first):
    """Change only explicit grip keys. A close immediately before a pickup can span the pickup."""
    edits, used = [], set()
    for name, part, a, b, hold in first.stage.holds():
        if part not in fit.HANDS or a >= b or (name, part) not in first.study.bounds:
            continue
        series = first.study.measure(name, part)
        if series is None:
            continue
        gap = series["gap"][a-series["first"]:b-series["first"]]
        if not np.any(gap < -grasp.REVIEW):
            continue
        field = fit.HANDS[part]
        # The giver may close right through the exchange frame. Don't borrow keys from another hold.
        end = b + any(s[:2] == (name, part) and s[3] == b for s in first.study.switches)
        others = [(start, stop) for obj, hand, start, stop in first.study.holds
                  if hand == part and (obj, start, stop) != (name, a, b)]
        targets = [p for p in first.args["poses"] if a-grasp.NEIGHBOURS <= p["frame"] < end
                   and not any(start <= p["frame"] < stop for start, stop in others)
                   and p.get(field, {}).get("fingers") == "grip"]
        if not targets:
            continue
        shape = _shape(first.stage, part, a, b, hold, series["parts"])
        for pose in targets:
            key = pose["frame"], field
            if key in used:
                raise ValueError("Two holds would change the same grip key.")
            used.add(key)
            edits.append(dict(frame=pose["frame"], field=field, was=deepcopy(pose[field]), fingers=deepcopy(shape)))
    return edits


class _Take:
    def __init__(self, args, sk):
        self.args = args
        self.evidence = motion_fixes.evidence(args, None, keys.length(args), sk, {}, False)
        actual, _, _, saved, *_ = self.evidence
        self.stage = of_request(actual, solver.replay(saved, sk), sk)
        self.study = grasp.Study(self.stage, args.get("taskChecks", {}).get("touches", ()))

    def judge(self):
        findings = []
        return keys.assess(*self.evidence, details=findings), findings


def _kept_tracks(before, after):
    """Exact equality on every frame and object. A matched origin alone cannot certify the rotation."""
    if before.moving.keys() != after.moving.keys():
        return False
    if any(not np.array_equal(x, y) for name, track in before.moving.items() for x, y in zip(track, after.moving[name])):
        return False
    return (np.array_equal(before.root, after.root)
            and np.array_equal(before.local[:, solver.BODY], after.local[:, solver.BODY]))


def _touch(stage, series, part, a, b):
    """Keep contact on a named handle and at multiple hand regions, even where the deepest point improves."""
    pieces = series["parts"]
    spin, shift = stage.placed.way(pieces[0], b)
    regions, handles = [], []
    for f in range(a, b, 24):
        s = slice(f, min(f+24, b))
        local = (grasp._points(stage, part, s)-shift[s, None]) @ spin[s]
        near = np.zeros(local.shape[:2], bool)
        handle = np.zeros(len(local), bool)
        for piece in pieces:
            band = np.abs(grasp._distances(local, piece)) <= grasp.BAND
            near |= band
            if piece.kind == "handle":
                handle |= band.any(axis=1)
        regions.append(sum(near[:, ids].any(axis=1).astype(int) for ids in _groups(part)))
        handles.append(handle)
    return np.concatenate(regions), np.concatenate(handles)


def _preserved(first, trial, edited, *, require_deep_gain=True):
    """Check both sides of transfers and each frame of each hold, not just its worst point."""
    improved = False
    for obj, part, a, b in first.study.holds:
        if fit.HANDS[part] not in edited:
            continue
        x, y = (t.study.measure(obj, part) for t in (first, trial))
        if x is None or y is None:
            return "Missing hand skin or a non-ghost collision part for an edited hand."
        i = slice(a-x["first"], b-x["first"])
        old, new = x["gap"][i], y["gap"][i]
        if (np.any((new > grasp.REVIEW) & (old <= grasp.REVIEW))
                or np.any((new < -grasp.REVIEW) & (old >= -grasp.REVIEW))
                or np.any((np.abs(new) > grasp.BAND) & (np.abs(old) <= grasp.BAND))
                or new.min() < min(-grasp.REVIEW, old.min())-1.e-8
                or y["deep"][i].max() > x["deep"][i].max()+1.e-8):
            return "An edited hand would lose contact or penetrate the prop more deeply."
        old_count, old_handle = _touch(first.stage, x, part, a, b)
        new_count, new_handle = _touch(trial.stage, y, part, a, b)
        if np.any(new_count < np.minimum(2, old_count)) or np.any(old_handle & ~new_handle):
            return "The hand would lose contact regions or leave the handle."
        improved |= bool(new.min() > old.min()+.0005 and y["deep"][i].mean() < x["deep"][i].mean())
    for handoff in first.study.switches:
        old, new = (t.study.transfer(*handoff) for t in (first, trial))
        if ("unmeasured" in old or "unmeasured" in new or new["simultaneousFrames"] < old["simultaneousFrames"]
                or new["bothAwayFrames"] > old["bothAwayFrames"]
                or any(abs(new[k]) > max(abs(old[k]), grasp.REVIEW) for k in ("givingMetres", "receivingMetres", "beforeReleaseMetres") if k in old)):
            return "The handoff would lose contact before release or on pickup."
    if require_deep_gain and not improved:
        return "No material reduction in both peak depth and deeply embedded skin area."


def _goals(before, after):
    old, new = before["task"]["checks"], after["task"]["checks"]
    for a, b in zip(old.get("touches", ()), new.get("touches", ())):
        if "withinFrames" in a and (b.get("withinFrames", -1) < a["withinFrames"] or abs(b["signedMetres"]) > abs(a["signedMetres"])):
            return "A declared touch would get worse."
    surfaces = [r.get("surfaceChecks", {}).get("checks", ()) for r in (before, after)]
    if any(row.get("unmeasured") for rows in surfaces for row in rows):
        return "A declared surface check could not be measured."
    return fit._regression(old, new) or fit._worse(*surfaces)


def _summary(take):
    report = take.study.report() or {}
    return dict(holds=[{k: v for k, v in row.items() if k not in ("fix", "peak")} for row in report.get("holds", ())],
                transfers=report.get("transfers", []))


def propose(args):
    """Trial a new grip on a copy. Never apply it to the delivered take."""
    result = dict(schema=SCHEMA, tested=False, recommended=False, edits=[])
    if motion_rules.rule() < 16:
        return dict(result, why="Grip fitting needs rules 16 or later.")
    if args.get("draft") or any(k in args for k in ("base", "continues", "partners", "kits")) or keys.sources(args):
        return dict(result, why="Use a full, self-contained request with explicit objects and poses.")
    if not any(h["joint"] in fit.HANDS for o in args.get("objects", ()) for h in o.get("held", ())):
        return dict(result, why="Declare a held object and its collision parts.")
    caches = [(cache, cache.copy()) for cache in (solver.SOLVED, motion_interaction.KNOWN)]
    try:
        first = _Take(deepcopy(args), skeleton(77))
        result["before"] = _summary(first)
        edits = _edits(first)
        if not edits:
            return dict(result, why="No measured deep hold with an explicit grip key to adjust.")
        trial = _Take(apply(args, edits), first.stage.sk)
        result.update(tested=True, after=_summary(trial), tracksPreserved=_kept_tracks(first.stage, trial.stage))
        if not result["tracksPreserved"]:
            return dict(result, why="The trial would change a prop, the root or a non-finger joint.")
        edited = {e["field"] for e in edits}
        if why := _preserved(first, trial, edited):
            return dict(result, why=why)
        if motion_rules.rule() >= 18:
            import motion_grasp_edges
            changed = {part for part, field in fit.HANDS.items() if field in edited}
            if why := motion_grasp_edges.check(result, first, trial, changed):
                return dict(result, why=why)
        before, old = first.judge()
        after, new = trial.judge()
        if why := _goals(before, after):
            return dict(result, why=why)
        if not motion_fixes.safer(before, old, after, new, gains=True):
            return dict(result, why="A whole-take check found a new or worse geometry or interaction error.")
        if apply(args, edits) != trial.args:
            return dict(result, why="The grip edits would not replay exactly.")
        remaining = sum(r.get("deepFrames", 0) for r in result["after"]["holds"])
        return dict(result, edits=edits, recommended=True, remainingDeepFrames=remaining,
                    why="Reduced penetration. Review remaining deep holds." if remaining else "Reduced penetration without moving the props.")
    except ValueError as exc:
        return dict(result, why=str(exc))
    finally:
        for cache, prior in caches:
            cache.clear()
            cache.update(prior)
