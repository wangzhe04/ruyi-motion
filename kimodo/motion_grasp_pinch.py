"""Read-only rigid box pinch trials. The offset approach needs a separate, explicit edit."""

from copy import deepcopy
from itertools import islice
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from compose import skeleton
from motion_around import Stage
import motion_edit
import motion_fixes
import motion_geometry_cache
import motion_grasp as grasp
import motion_grasp_edges as edges
import motion_grasp_fit as fingers
import motion_grasp_offset as offset
import motion_interaction
import motion_keys as keys
import motion_keys_solve as solver
import motion_pinch_search as search
import motion_rules
import motion_surface_fit as surface

LIMIT = 3


def ramp(start, frames):
    """Use the existing six-frame offset window but arrive earlier."""
    u = np.clip(1.0 - (start - frames) / offset.EASE, 0.0, 1.0)
    u = u * u * (3.0 - 2.0 * u)
    return u * (2.0 - u)


def move(stage, obj, hold, delta):
    """Only for a terminal rigid hold and a user-selected gripApproach.
    The pole is free only where no elbow direction has been authored.
    """
    hand = hold["joint"]
    side = hand.split("-")[0]
    frames = np.arange(stage.n)
    a = hold["startFrame"]
    weight = ramp(a, frames)
    turn = stage.moving[obj["name"]][0][np.maximum(a, frames)]
    shift = (turn @ delta) * weight[:, None]
    original = motion_interaction.angles(stage)

    def solve(swing=None):
        def pole(axis, bend, height, world, ids):
            rotation = Rotation.from_rotvec(axis * (swing[ids] * weight[ids])[:, None], degrees=True)
            return rotation.apply(bend)

        local = stage.local.copy()
        missed = motion_edit.solve_limb(local, stage.tracks, stage.sk, hand, shift, bend_plane=pole if swing is not None else None)
        if missed.any():
            frame = int(np.flatnonzero(missed)[0])
            raise ValueError(f"The pinch offset exceeds {hand} reach at frame {frame}. Reduce the shift.")
        trial = solver.replay(dict(local_rot_mats=local, root_positions=stage.root / stage.size), stage.sk)
        later = motion_interaction.angles(Stage(trial, stage.sk, size=stage.size))
        changed = np.zeros(stage.n)
        for name in offset.REGIONS:
            x, y = original[name, side], later[name, side]
            lo, hi = motion_rules.JOINTS[name]["easy"]
            changed = np.maximum(changed, np.maximum(y - np.maximum(hi, x), np.minimum(lo, x) - y))
        return local, np.flatnonzero(changed > 0.009)

    local, bad = solve()
    if not len(bad):
        return local
    if not any("swivelDegrees" in p.get(surface.HANDS[hand], {}) for p in stage.poses):
        # Distance to the nearest out-of-limit sample, linear in take length.
        right = np.searchsorted(bad, frames)
        d = np.minimum(abs(frames - bad[(right - 1).clip(0)]), abs(frames - bad[right.clip(max=len(bad) - 1)]))
        u = np.clip(1.0 - d / 9.0, 0.0, 1.0)
        w = u * u * (3.0 - 2.0 * u)
        for step in (2.5, 5.0, 7.5, 10.0, 12.5):
            for sign in (1.0, -1.0):
                candidate, errors = solve(w * step * sign)
                if not len(errors):
                    return candidate
    raise ValueError(
        f"The pinch offset tightens the {side} arm at frame {int(bad[0])}. Reduce the shift or review elbow direction."
    )


def apply(args, edits):
    """Require unchanged hand keys and hold before copying the proposed edits."""
    output = deepcopy(args)
    rows = {p["frame"]: p for p in output["poses"]}
    for edit in edits:
        if "fingers" in edit:
            frame, field = edit["frame"], edit["field"]
            hand = rows.get(frame, {}).get(field)
            if field not in surface.HANDS.values() or not hand or hand != edit["was"] or "fingers" not in hand:
                raise ValueError(f"Remeasure the changed {field} at frame {frame}.")
            hand["fingers"] = deepcopy(edit["fingers"])
        else:
            found = [h for obj, h in offset._holds(output) if obj["name"] == edit["object"] and h == edit["was"]]
            if len(found) != 1 or offset.FIELD in found[0]:
                raise ValueError("The hand binding changed. Remeasure this hold.")
            found[0].update(gripOffsetMetres=deepcopy(edit[offset.FIELD]), gripApproach=edit["gripApproach"])
    keys.validate(output)
    return output


def _context(args, first, stats):
    stage = first.stage
    obj, hold = offset._holds(args)[0]
    hand = hold["joint"]
    a, b = hold["startFrame"], hold["endFrame"]
    side, field = hand.split("-")[0], surface.HANDS[hand]
    name = obj["name"]
    series = first.study.measure(name, hand)
    if not series:
        raise ValueError(f"Add a visible box collision part for {name} at frame {a}.")
    parts = series["parts"]
    requested = {
        r["onSolid"]
        for r in args.get("taskChecks", {}).get("touches", ())
        if r.get("joint") == hand and r.get("object") == name and "onSolid" in r
    }
    boxes = [p for p in parts if p.shape == "box" and (not requested or p.name in requested)]
    if not requested and len(boxes) > 1:
        handles = [p for p in boxes if p.kind == "handle"]
        boxes = handles if len(handles) == 1 else boxes
    if len(boxes) != 1 or len(requested) > 1:
        raise ValueError(f"Name one box with taskChecks.touches.onSolid for {hand} on {name} at frame {a}.")
    box = boxes[0]
    spin, at = stage.placed.way(box, stage.n)
    keys_at = [(p["frame"], p[field]["fingers"]) for p in args["poses"] if "fingers" in p.get(field, {})]
    ready = [(i, q) for i, q in keys_at if i <= a]
    if not ready or ready[-1][0] < a - grasp.NEIGHBOURS:
        raise ValueError(f"Give {field}.fingers a closing shape at pickup frame {a} or just before it.")
    start, shape = ready[-1]
    if any(value != shape for i, value in keys_at if start < i < b):
        raise ValueError(
            f"Review changing {field}.fingers from frame {start}. The trial preserves authored changes by declining a single-pose pinch."
        )
    pre = ready[-2][0] if len(ready) >= 2 and ready[-2][1] == "open" and start - 15 <= ready[-2][0] <= start - 3 else None
    outside = [s for s in stage.placed.solids[: len(stage.obstacles)] if s.carrier != name and not s.ghost]
    return SimpleNamespace(
        args=args,
        scene=stage,
        hand=hand,
        field=field,
        side=side,
        ids=solver.SIDES[side]["fingers"],
        obj=name,
        hold=hold,
        a=a,
        b=b,
        parts=parts,
        box=box,
        turn=spin[a],
        shift=at[a],
        pre=pre,
        frames={i for i, _ in keys_at if start <= i < b},
        shape=shape,
        wide=offset.FIELD not in hold and not obj.get("points"),
        stats=stats,
        outside=outside,
    )


def _edits(ctx, shape, lead, delta):
    changes = []
    for pose in ctx.args["poses"]:
        frame = pose["frame"]
        value = shape if frame in ctx.frames else lead if frame == ctx.pre else None
        if value is not None and pose[ctx.field]["fingers"] != value:
            changes.append(dict(frame=frame, field=ctx.field, was=deepcopy(pose[ctx.field]), fingers=deepcopy(value)))
    if delta is not None:
        changes.append(dict(object=ctx.obj, was=deepcopy(ctx.hold), gripOffsetMetres=delta, gripApproach="pinch"))
    return changes


def _spans(stage, side, start, pairs):
    """Rig tip distances for the actual facing pairs, never a force or comfort test."""
    prefix = side.capitalize() + "Hand"
    thumb = stage.joint(prefix + "ThumbEnd")
    spans = {}
    for digit, column in zip(fingers.FINGERS[1:], pairs.T):
        frames = np.flatnonzero(column) + start
        if not len(frames):
            continue
        tips = stage.joint(prefix + digit.capitalize() + "End")
        distance = np.linalg.norm(tips[frames] - thumb[frames], axis=1)
        peak = int(distance.argmax())
        spans[digit] = dict(frames=len(frames), peakMetres=round(float(distance[peak]), 7), peakFrame=int(frames[peak]))
    return spans


def _span_note(report):
    spans = report["thumbPairs"]
    if set(spans) == {"pinky"}:
        pair = spans["pinky"]
        return f"Only the pinky opposes the thumb. Inspect the {pair['peakMetres'] * 1000:.1f} mm tip span at frame {pair['peakFrame']}. "
    return ""


def _measure(ctx, take):
    row = dict(
        object=ctx.obj,
        joint=ctx.hand,
        startFrame=ctx.a,
        endFrame=ctx.b,
        onSolid=ctx.box.name,
        evidence="opposed150",
        toleranceMetres=0.005,
    )
    study = grasp.Study(take.stage, [row], collect=True)
    pairs = np.zeros((take.stage.n, 4), bool)
    study.pairs[ctx.obj, ctx.hand] = {(ctx.box.name, row["toleranceMetres"]): pairs}
    report = study.test(row)
    if "withinFrames" not in report:
        raise ValueError(f"Cannot measure the two facing patches on {ctx.box.name} at frame {ctx.a}.")
    series = study.measure(ctx.obj, ctx.hand)
    i = ctx.a - series["first"]
    d = series["gap"][i : i + ctx.b - ctx.a]
    active = pairs[ctx.a : ctx.b] & (np.abs(d) <= row["toleranceMetres"])[:, None]
    if int(active.any(axis=1).sum()) != report["withinFrames"]:
        raise ValueError(f"Missing digit evidence on {ctx.box.name} at frame {ctx.a}.")
    return dict(
        report,
        minimumMetres=round(float(d.min()), 8),
        minimumFrame=ctx.a + int(d.argmin()),
        thumbPairs=_spans(take.stage, ctx.side, ctx.a, active),
    )


def _comparison(ctx, first, trial, result):
    old, new = first.stage, trial.stage
    result.update(offset._drift(old, new))
    arm = solver.SIDES[ctx.side]["arm"][-3:]
    kept = np.setdiff1d(np.arange(77), [*arm, *ctx.ids])
    if not np.array_equal(old.root, new.root) or not np.array_equal(old.local[:, kept], new.local[:, kept]):
        return "The replay changes a joint outside the specified arm. Check other contacts and leave this option off."
    wrist = arm[-1]
    chord = np.linalg.norm(old.turned[:, wrist] - new.turned[:, wrist], axis=(1, 2)).max() / np.sqrt(8.0)
    angle = float(np.degrees(2.0 * np.arcsin(min(1.0, chord))))
    shift = np.linalg.norm(old.xyz[:, wrist] - new.xyz[:, wrist], axis=1)
    result.update(
        maxWristTurnDegrees=round(angle, 7),
        maxWristShiftMetres=round(float(shift.max()), 9),
        wristFrame=int(shift.argmax()),
        maxElbowShiftMetres=round(float(np.linalg.norm(old.xyz[:, arm[1]] - new.xyz[:, arm[1]], axis=1).max()), 8),
    )
    if angle > 0.002 or shift.max() > 0.02001:
        return f"Review the wrist goal at frame {int(shift.argmax())}. The correction would turn it or move it farther than 20 mm."
    if not offset._arm(motion_interaction.angles(old), new, ctx.side):
        return f"The {ctx.side} arm would exceed its current range. Reduce the shift or review its elbow direction."
    evidence = result["after"]
    if evidence["withinFrames"] != ctx.b - ctx.a or evidence["minimumMetres"] < -0.002:
        return f"Adjust the wrist approach to {ctx.box.name} at frame {ctx.a}. Replay misses an opposed patch or exceeds 2 mm penetration."
    if ctx.a:
        outside = grasp._series(new, ctx.obj, ctx.hand, 0, ctx.a, ctx.parts)
        if not outside:
            return f"Cannot measure {ctx.hand} before pickup at frame {ctx.a}."
        f = int(outside["gap"].argmin())
        result.update(approachMinimumMetres=round(float(outside["gap"][f]), 8), approachFrame=f)
        if outside["gap"][f] < -0.002:
            return f"Open {ctx.field} earlier. It crosses {ctx.obj} by {-1000.0 * outside['gap'][f]:.1f} mm at frame {f}."
    # Demand an explicit improvement when no >10 mm deep surface existed.
    initial = result["before"]
    if initial["withinFrames"] >= evidence["withinFrames"] and evidence["minimumMetres"] - initial["minimumMetres"] <= 0.0005:
        return "No gain in opposing patches or penetration. Keep the existing grasp."
    if why := fingers._preserved(first, trial, {ctx.field}, require_deep_gain=False):
        return why
    if why := edges.check(result, first, trial, {ctx.hand, ctx.side + "-arm"}):
        return why
    before, x = first.judge()
    after, y = trial.judge()
    if why := fingers._goals(before, after):
        return why
    if not motion_fixes.safer(before, x, after, y):
        return "A whole-take check gets worse. Keep the current hand or review the approach."
    if before["passed"] and not after["passed"] or after["interaction"]["score"] < before["interaction"]["score"]:
        return "The new grip loses a passing check or lowers the interaction score."
    if motion_rules.rule() >= 62:
        import motion_grasp_mesh
        return motion_grasp_mesh.review(result, new, ctx.hand, ctx.obj, pinch=True)
    return None


def _eligible(args):
    holds = offset._holds(args)
    if len(holds) != 1:
        raise ValueError("Use one hand-held box through the final frame, without a handoff.")
    obj, hold = holds[0]
    offset._eligible(args, obj, hold)
    if hold["endFrame"] != keys.length(args) or hold.get("hangs") or hold.get("level") or hold.get("palmPose"):
        raise ValueError("Use one rigid hold through the final frame. For a level palm carry try graspFit pickup.")


@motion_geometry_cache.remember("pinchGrip")
def _propose(original, sk):
    """Only offer validated edits. The submitted motion and the replay caches remain unchanged."""
    stats = dict(previews=0, translations=0, patchCandidates=0, replays=0)
    result = dict(mode="pinch", tested=False, recommended=False, edits=[], search=stats)
    previous = [(c, c.copy()) for c in (solver.SOLVED, motion_interaction.KNOWN)]
    try:
        _eligible(original)
        args = deepcopy(original)
        for key in ("graspFit", "surfaceFit", "wait", "priority", "idempotencyKey", "expectedSources"):
            args.pop(key, None)
        first = fingers._Take(deepcopy(args), sk)
        ctx = _context(args, first, stats)
        result.update(object=ctx.obj, hand=ctx.hand, holdFrame=ctx.a)
        result["before"] = old = _measure(ctx, first)
        full = old["withinFrames"] == ctx.b - ctx.a
        if full and old["minimumMetres"] >= -0.002:
            return dict(
                result,
                why=_span_note(old)
                + f"The held {ctx.box.name} already has facing patches in every frame within 5 mm and at most 2 mm penetration.",
            )
        reason = None
        for option in islice(search.options(ctx), LIMIT):
            changes = _edits(ctx, *option)
            if not changes:
                continue
            stats["replays"] += 1
            attempt = dict(result, tested=True)
            try:
                request = apply(args, changes)
                if keys.prepared(request) != request:
                    return dict(result, why="A new submission changes the expanded request. Use explicit frame controls.")
                trial = fingers._Take(deepcopy(request), sk)
                attempt["after"] = _measure(ctx, trial)
                reason = _comparison(ctx, first, trial, attempt)
                if not reason and apply(args, changes) == trial.args:
                    delta = attempt["maxWristShiftMetres"] * 1000.0
                    elbow = attempt["maxElbowShiftMetres"] * 1000.0
                    return dict(
                        attempt,
                        recommended=True,
                        edits=changes,
                        candidate=request,
                        why=_span_note(attempt["after"])
                        + f"Opposed patches in every held frame. Peak wrist shift {delta:.2f} mm, elbow shift {elbow:.2f} mm. "
                        "Review the edits before resubmitting. Contact does not test force.",
                    )
            except ValueError as exc:
                reason = str(exc)
        if reason:
            return dict(attempt, why=reason)
        fixed = "Existing offset or directed grip retained. " if not ctx.wide else ""
        return dict(
            result,
            why=f"{fixed}No sampled shape fits {ctx.box.name} at frame {ctx.a}. Review {ctx.field} orientation and space by the support edge. No wrist turn was tried.",
        )
    except (ValueError, ArithmeticError, LookupError, TypeError) as exc:
        return dict(result, why=str(exc))
    finally:
        for cache, original in previous:
            cache.clear()
            cache.update(original)


def propose(args):
    if motion_rules.rule() < 59:
        return dict(tested=False, recommended=False, edits=[], why="Pinch trials need rules 59 or later.")
    return _propose(args, skeleton(77))
