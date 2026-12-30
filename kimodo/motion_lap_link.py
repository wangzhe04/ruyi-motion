"""Explicit seated-hand linkage after independently verifying a seat adjustment."""

from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation

import motion_body_touch as touch
import motion_geometry_cache as memo
import motion_hand_cross
import motion_keys as keys
import motion_lap_fit as hands
import motion_seat_back
import motion_seat_fit as seating
import motion_lap_geometry as geometry
import motion_lap_pose as lap


def _offset(delta, landing, palm, weights, facing_y, angle, limit):
    """Signed millimetres to raise a free hand. None outside the local margin."""
    top = delta.max()
    third = np.sort(delta[palm])[-3] if landing else top
    if not np.isfinite((top, third)).all():
        return None
    low = max(-limit, top + 1.2)
    high = min(limit, third + 4.1)
    if low > high:
        return None
    mean = (top + 1.9 + third + 2.6) * 0.5 if landing else top + 2.15
    shift = float(np.clip(mean, low, high))
    if landing:
        share = (delta[palm] - shift >= -4.7) @ weights
        cost = (
            abs(third - shift + 2.5) * 0.35 + abs(top - shift + 1.65) * 0.20 - share * 4 + 0.012 * abs(angle) + 2 * (1 + facing_y)
        )
    else:
        cost = 0.42 * abs(top - shift + 2.15) + 0.025 * abs(angle)
    return float(cost + 0.05 * abs(shift)), shift


def move(sweep, size, landing, limit=8.0):
    if sweep.choose(landing)[0] is not None:
        return 0.0
    _, _, _, palm, weights, _ = touch._arm(sweep.side)
    options = []
    for angle in range(0, -32, -1):
        turn = Rotation.from_rotvec(sweep.rotation * (angle / sweep.folded)).as_matrix()
        y = (turn @ sweep.initial)[1]
        if y > min(-0.82, sweep.initial[1] + 0.0005):
            continue
        samples = (sweep.points - sweep.centre) @ turn.T + sweep.centre
        choice = _offset(geometry.vertical(samples, sweep.triangles) * 1000.0, landing, palm, weights, y, angle, limit * size)
        if choice:
            options.append(choice)
    return min(options)[1] if options else None


def propose(stage, sides, first, solve, *, authorized=False):
    """Return a deep-copied hand-position draft for an already accepted seat.
    Authorize only for an explicit linkage request with a selected hand.
    The ordinary lap and seat trials must separately audit the final solve.
    """
    if authorized is not True or not sides or any(s not in ("left", "right") for s in sides):
        return None, dict(why="scope")
    check, why = lap.inspect(stage, sides, first)
    if why:
        return None, dict(why=why)
    _, plans = check
    calibration = lap.bend(stage.args, {s: dict.fromkeys(row["keys"], -24) for s, row in plans.items()})
    bent = solve(calibration)
    q = deepcopy(stage.args)
    edits = []
    for side, plan in plans.items():
        for frame in plan["keys"]:
            sweep = lap.Sweep.from_trial(stage, bent, side, frame, -24)
            dy = move(sweep, stage.size, frame >= plan["landing"])
            if dy is None:
                return None, dict(why="insufficientLink", joint=side + "-hand", frame=frame)
            if abs(dy) <= 0.0001:
                continue
            row = next(p for p in q["poses"] if p["frame"] == frame)
            pos = row[side + "Hand"]["position"]
            old = pos.copy()
            pos[1] += dy * 0.001
            edits.append(dict(joint=side + "-hand", frame=frame, dyMM=dy, positionBefore=old, positionAfter=pos.copy()))
    if not edits:
        return None, dict(why="noShiftRequired")
    return q, dict(positions=edits)


def _trial(q, seat_plan, sk, offsets=None):
    n = keys.length(q)
    plan, _, sourced = keys.walked(q, None, n)
    if sourced:
        raise ValueError("Borrowed pose.")
    # A re-solve of the public targets would also change the gait, descent
    # and the compensation for hand interpolation from the first adjustment.
    for k in ("gait", "eased", "pelvisShift", "_panelReach"):
        if k in seat_plan:
            plan[k] = deepcopy(seat_plan[k])
    if offsets:
        shifts = plan.setdefault("_panelReach", {})
        for side, delta in offsets.items():
            shifts[side] = shifts.get(side, 0.0) + delta / (1000.0 * q.get("characterScale", 1.0))
    arms = {}
    request, plan, result = keys._solved(q, plan, None, n, {}, sk, lambda *a: None, soft_arms=arms)
    plan, result = seating._finish(request, plan, sk, result, arms)
    return request, plan, result


@memo.remember("lapFit")
def _proposal(q, seat_plan, sk, r, p):
    stage = seating._stage(q, sk, r, p)
    attempts = 0

    def solve(request):
        nonlocal attempts
        attempts += 1
        chosen, _, found = _trial(request, seat_plan, sk)
        return seating._stage(chosen, sk, *found[:2])

    sides = hands._sides(q)
    draft, change = propose(stage, sides, stage.n - 30, solve, authorized=True)
    if draft is None and change.get("why") != "noShiftRequired":
        return None, dict(change, attempts=attempts)
    if draft is not None:
        stage = solve(draft)
    candidate, note = lap.suggest(stage, sides, stage.n - 30, solve)
    if not candidate:
        return None, dict({k: note[k] for k in ("why", "frame", "joint") if k in note}, attempts=attempts)
    positions = [
        dict(joint=e["joint"], frame=e["frame"], positionBefore=e["positionBefore"], positionAfter=e["positionAfter"])
        for e in change.get("positions", ())
    ]
    wrists = [
        dict(joint=s + "-hand", frame=int(t), wristDegrees=int(v["angle"]))
        for s, group in note["bends"].items()
        for t, v in group.items()
        if v["angle"]
    ]
    between = {s: round(float(x) * 0.001, 7) for s, x in note["peakBetweenMM"].items()}
    return candidate, dict(attempts=attempts + 1, linkedEdits=positions, wrists=wrists, betweenMetres=between)


@memo.remember("lapFit")
def _check(old_q, new_q, sk, old_r, old_p, new_r, new_p):
    before = seating._stage(old_q, sk, old_r, old_p)
    after = seating._stage(new_q, sk, new_r, new_p)
    failure = motion_seat_back.check(before, after)
    if failure:
        return failure
    seat, why = seating.geometry.measure(before)
    if why:
        return dict(why=why)
    hit = motion_hand_cross.inspect(after, max(0, seat.first - 1), depth=False, stop=True)
    if not hit:
        return {}
    fields = {k: hit[k] for k in ("joint", "other") if k in hit}
    return dict(
        why="sampling" if hit.get("unresolved") else "oppositeLimb",
        frame=int(hit["frame"]),
        betweenFrames=not float(hit["frame"]).is_integer(),
        **fields,
    )


FIX = dict(
    hands.FIX,
    seatNotReady="Review keys.seatFit first. Both adjustments were skipped.",
    insufficientLink="Move the free hand nearer its thigh or choose another palm pose.",
    freeSwing="Keep the recovered free-arm swing or write a seated hand target.",
)


def select(original, seated, sk, progress):
    """Keep each adjustment only if independently verified. A later veto may keep a valid seat."""
    args, plan, result = seated
    report = plan["seatFitReport"]
    control = dict(args, layers={k: v for k, v in args["layers"].items() if k != "seatFit"})
    current = dict(plan, layers=control["layers"])
    current.pop("seatFitReport")
    seat_safe = False

    def skip(why, attempts=0, **info):
        note = dict(kept=False, seatKept=seat_safe, attempts=attempts, why=why, **info)
        note["fix"] = FIX.get(why, "Review the seat and hand targets before retrying.")
        if seat_safe or not report["kept"]:
            return args, dict(plan, lapFitReport=note), result
        denied = dict(kept=False, why=why, fix=note["fix"], attempts=report["attempts"], **info)
        return original[0], dict(original[1], seatFitReport=denied, lapFitReport=note), original[2]

    def check(q, found):
        return _check(original[0], q, sk, *original[2][:2], *found[:2])

    if not report["kept"]:
        if report["why"] != "noDeepHold":
            return skip("seatNotReady", seatWhy=report["why"])
        q, steps, found = hands.select(control, current, None, keys.length(args), {}, sk, result, progress)
        note = dict(steps["lapFitReport"], seatKept=False, seatWhy=report["why"])
        if note["kept"]:
            error = check(q, found)
            if error:
                return skip(attempts=note["attempts"], **error)
        return dict(q, layers=args["layers"]), dict(steps, layers=plan["layers"], seatFitReport=report, lapFitReport=note), found

    try:
        error = check(args, result)
        if error:
            return skip(**error)
        seat_safe = True
        if report.get("freeSwing"):
            return skip("freeSwing")
        progress("solving bodies, hands and contacts")
        candidate, note = _proposal(control, current, sk, *result[:2])
        if candidate is None:
            return skip(**note)
        request, shifts = candidate
        new, steps, found = _trial(request, current, sk, shifts)
        progress("rebuilding joint and contact tracks")

        def brief(x):
            return (*x[:2], None, *x[3:])

        audit = hands._audit(control, current, sk, brief(result), new, steps, brief(found), note["linkedEdits"])
        if "why" in audit:
            return skip(attempts=note["attempts"], **audit)
        error = check(new, found)
        if error:
            return skip(attempts=note["attempts"], **error)
        final = seating._audit(original[0], original[1], sk, brief(original[2]), new, steps, brief(found))
        if "why" in final:
            return skip(
                attempts=note["attempts"],
                **{k: v for k, v in final.items() if k in ("why", "frame", "joint", "betweenFrames", "failedCheck")},
            )
        note.update(audit, kept=True, seatKept=True, finalComChangeMetres=final["comChangeMetres"])
        return (
            dict(new, layers=args["layers"]),
            dict(steps, layers=plan["layers"], seatFitReport=report, lapFitReport=note),
            found,
        )
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return skip("numeric")
