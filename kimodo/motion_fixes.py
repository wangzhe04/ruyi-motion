"""Test only edits supplied by the judge. Never interpret a sentence as a request."""
from contextlib import contextmanager
from contextvars import copy_context
from copy import deepcopy
import sys
from time import perf_counter as monotonic

import numpy as np

import motion_interaction as judge
import motion_keys as keys
import motion_keys_solve as solver
import motion_rules


FAILED = "The tested changes did not reduce this finding by a third."
WORSE = "A change that reduced this finding introduced or worsened another problem."


class _TrialExpired(BaseException):
    """Let the deadline escape ordinary solver exception handlers."""


def changes(args, row):
    """The exact numbers to paste, including their rounding. Each trial starts from the original."""
    edit = row["_"].get("edit")
    if not edit:
        return
    frame, key, field, goal = edit
    if field == "frame":
        # Slow the actual interval containing the peak, within the authored clip.
        track = next((obj.get("keys", []) for obj in args.get("objects", ()) if obj["name"] == key), [])
        for i, (a, b) in enumerate(zip(track, track[1:])):
            if a["frame"] <= frame < b["frame"]:
                for factor in (1, .5, 2):
                    end = b["frame"]+round((b["frame"]-a["frame"])*(goal-1)*factor)
                    if b["frame"] < end < (track[i+2]["frame"] if i+2 < len(track) else keys.length(args) or 0):
                        trial = deepcopy(args)
                        obj = next(obj for obj in trial["objects"] if obj["name"] == key)
                        obj["keys"][i+1]["frame"] = end
                        yield trial, f"Move the {key} key at frame {b['frame']} to frame {end}."
        return

    poses = args["poses"]
    if field == "lookAt":
        trial = deepcopy(args)
        pose = next((p for p in trial["poses"] if p["frame"] == frame), None)
        if pose is None:
            if len(poses) >= keys.MAX_POSES:
                return
            pose = dict(frame=frame)
            trial["poses"].append(pose)
            trial["poses"].sort(key=lambda p: p["frame"])
        pose["head"] = dict(lookAt=[round(float(x), 2) for x in goal])
        yield trial, f"Set head to {{\"lookAt\": {judge.say(pose['head']['lookAt'])}}} at frame {frame}."
        return
    i = min((i for i, pose in enumerate(poses) if key in pose), key=lambda i: abs(poses[i]["frame"]-frame), default=None)
    if i is None or "position" not in poses[i][key]:
        return
    at, spec = poses[i]["frame"], poses[i][key]
    if field in ("palm", "fingers"):
        trial = deepcopy(args)
        target = trial["poses"][i][key]
        if field == "palm":
            target.pop("thumb", None)
        target[field] = goal
        yield trial, f'Write {key}.{field} "{goal}" at frame {at}'+(" instead of thumb." if field == "palm" else ".")
        return
    old = np.asarray(spec.get(field, 0.), float)
    # A centreline can drive fingers through a handle. Each radial candidate
    # has to preserve both depth and separation under the ordinary safety checks.
    candidates = [old+(goal-old)*factor for factor in ((1,) if field == "thumb" else (1, .5, 2, -1))]
    if motion_rules.rule() >= 33 and field == "position" and row.get("kind") == "grip_beside":
        candidates[1:1] = [np.asarray(goal)+offset for offset in row["_"].get("gripOffsets", ())]
    for value in candidates:
        if field == "swivelDegrees":
            value = round(float(value))
            if abs(value) > 120:
                continue
            words = str(value)
        else:
            value = [round(float(x), 2) for x in value]
            words = judge.say(value)
        trial = deepcopy(args)
        target = trial["poses"][i][key]
        if field == "thumb":
            target.pop("palm", None)
        target[field] = value
        space = " in space "+spec["space"] if field == "position" and "space" in spec else ""
        yield trial, f"Write {key}.{field} {words}{space} at frame {at}"+(" instead of palm." if field == "thumb" else ".")


def evidence(args, base, frames, sk, loaded, calm):
    """Solve a complete candidate in memory and keep the channels at the precision of a saved take."""
    keys.validate(args, frames)
    args, _ = keys.chosen(args, told=False)
    stepped, notes, sourced = keys.walked(args, base, frames, loaded=loaded)
    args, stepped, (r, p, _, detours, leans) = keys.solved(args, stepped, base, frames, sourced, sk, lambda stage: None)
    args, stepped = keys.leaning(args, leans), keys.leaning(stepped, leans)
    if calm and args.get("face"):
        r = keys.motion_face.calm(r, args)
    r, _ = keys.motion_face.act(r, p, args, sk, keys.seen(args, r, p, sk))
    data = dict(local_rot_mats=r.astype(np.float32), root_positions=p.astype(np.float32))
    return args, stepped, notes, data, sk, base, sourced, detours


def measure(args, base, frames, sk, loaded, calm, *, inspect=None):
    """A pose affects interpolation, holds and errors elsewhere, so check the whole take in memory."""
    trial = evidence(args, base, frames, sk, loaded, calm)
    if inspect is not None:
        inspect(trial[0], trial[3], sk)
    found = []
    result = keys.assess(*trial, details=found)
    return result, found


def _deviation(row):
    """Signed distance outside the expected range, negative below the lower limit."""
    value, expected = row.get("value", 0), row.get("expected")
    if motion_rules.rule() < 6:
        if not expected:
            return value
        low, high = expected
        return round(value-min(high, max(low, value)), 6)
    if "value" not in row:
        # A qualitative problem can still last longer after an edit.
        return row["frames"][1]-row["frames"][0]
    measured = row.get("_", {}).get("measured", value)
    if round(measured, 3) != value:
        measured = value  # A caller supplied a different measurement.
    # Clearance already selects the overlaps to report. Count their full depth.
    if row["kind"] in ("clipping", "hand_through"):
        return measured or 1e-6
    low, high = expected or (0, 0)
    delta = measured-min(high, max(low, measured))
    if delta:
        return round(delta, 6) or delta
    if low < measured < high and row["kind"].startswith("joint_"):
        return 0.  # An angle strictly within the limits is not a joint finding.
    # A scaled warning can fall inside the reference range. Order these below
    # one unit of trial precision so crossing the limit never looks better.
    if low == 0 and high > 0 and measured > 0:
        return 1e-6*measured/high
    return -1e-6 if measured == low < high else 1e-6


def amount(row):
    return abs(_deviation(row))


def _same_subject(a, b):
    return a["kind"] == b["kind"] and a.get("part") == b.get("part") and a["_"].get("into") == b["_"].get("into")


def same(a, b):
    return (_same_subject(a, b) and a["frames"][0] < b["frames"][1] and b["frames"][0] < a["frames"][1]
            and _deviation(a)*_deviation(b) >= 0)


def _alike(a, b):
    """A finding without a value is measured in frames. That cannot be compared with metres or degrees."""
    return motion_rules.rule() < 6 or ("value" in a) == ("value" in b)


def _no_worse(row, prior):
    less = judge.ORDER[row["severity"]]-judge.ORDER[prior["severity"]]
    # A note about a joint counts from what is easy, a warning from the limit. Who comes back from the one to the other is better off, whatever the numbers say.
    eased = motion_rules.rule() >= 64 and less > 0 and row["kind"].startswith("joint_")
    return _alike(row, prior) and less >= 0 and (eased or amount(row) <= amount(prior))


def remaining(row, old, new):
    """Count the target even if it moved. Ignore separate, pre-existing occurrences that did not grow."""
    worst = 0.
    for current in new:
        if not _same_subject(row, current):
            continue
        # An overlap alone can hide a target that has moved into its neighbour.
        a, b = current["frames"]
        if not same(row, current) and any(same(current, prior) and _no_worse(current, prior)
                                         and (motion_rules.rule() < 6 or prior["frames"][0] <= a and b <= prior["frames"][1])
                                         for prior in old):
            continue
        worst = max(worst, amount(current if _alike(row, current) else row))
    return worst


def safer(before, old, after, new, *, gains=False):
    """Whether the changed take has nothing that is worse. gains: it gets a hand to a place that it missed, and for that a warning may grow, but no error."""
    if after["interaction"]["counts"]["error"] > before["interaction"]["counts"]["error"] or before["passed"] and not after["passed"]:
        return False
    if motion_rules.rule() >= 12 and not _kept_evidence(before, after):
        return False
    if motion_rules.rule() >= 55 and after.get("handCrossings"):
        from motion_hand_review import preserved
        if not preserved(before, after):
            return False
    for row in new:
        matches = [prior for prior in old if same(row, prior)]
        if not matches and row["severity"] == "error":
            return False
        if not matches and motion_rules.rule() >= 6:
            matches = [prior for prior in old if _same_subject(row, prior)]     # the same fault at another time
        if matches and not (gains and row["severity"] != "error") and not any(_no_worse(row, prior) for prior in matches):
            return False
    if any(text.endswith(keys.motion_readback.FAILS) and text not in before.get("warnings", ()) for text in after.get("warnings", ())):
        return False
    # A take already failing clearance can still lose a target or a contact.
    for group, field in (("targets", "errorMetres"), ("contacts", "maxDriftMetres"), ("reach", "maxShortfallMetres"), ("clearance", "depthMetres")):
        for row in after.get(group, ()):
            if row.get("passed") or group == "reach" and row[field] <= keys.TARGET:
                continue
            if not any(not prior.get("passed") and row[field] <= prior[field] and all(row.get(k) == prior.get(k) for k in ("joint", "frame", "part", "obstacle", "object"))
                       and ("startFrame" not in row or row["startFrame"] < prior["endFrame"] and prior["startFrame"] < row["endFrame"])
                       for prior in before.get(group, ())):
                return False
    return True


def _kept_contact(before, after):
    """Check each side separately. A deep hold cannot be fixed by pulling the hand into the air."""
    was, now = (v.get("grasp", {}) for v in (before, after))
    old, new = ((*value.get("holds", ()), *value.get("anchors", ())) for value in (was, now))
    if len(old) != len(new):
        return False
    for left, right in zip(old, new):
        if any(left[k] != right[k] for k in ("object", "joint", "startFrame", "endFrame")):
            return False
        if "unmeasured" in left:
            continue
        if "unmeasured" in right:
            return False
        for key, signed, direction in (("separatedFrames", "farthestMetres", 1), ("deepFrames", "closestMetres", -1)):
            if right[key] > left[key] or right[key] and direction*(right[signed]-left[signed]) > .0005:
                return False
    first, last = (value.get("transfers", ()) for value in (was, now))
    if len(first) != len(last):
        return False
    for left, right in zip(first, last):
        if "unmeasured" in left:
            continue
        if "unmeasured" in right or right["bothAwayFrames"] > left["bothAwayFrames"] or "fix" in right and "fix" not in left:
            return False
    for drag in after.get("soleMotion", ()):
        if not any(prior["joint"] == drag["joint"] and prior["surface"] == drag["surface"] and
                   prior["startFrame"] < drag["endFrame"] and prior["endFrame"] > drag["startFrame"] and
                   drag["driftMetres"] <= prior["driftMetres"]+.001 for prior in before.get("soleMotion", ())):
            return False
    return True


def _kept_evidence(before, after):
    """An improvement elsewhere cannot excuse a new load collision or the loss of a declared goal."""
    if motion_rules.rule() >= 15 and not _kept_contact(before, after):
        return False
    for hit in after.get("loadClearance", ()):
        if not any(all(hit.get(k) == prev.get(k) for k in ("object", "solid", "obstacle", "joint", "otherObject"))
                   and prev["startFrame"] <= hit["startFrame"] < hit["endFrame"] <= prev["endFrame"]
                   and hit["depthMetres"] <= prev["depthMetres"]
                   for prev in before.get("loadClearance", ())):
            return False
    for field, checked in before.get("task", {}).get("checks", {}).items():
        later = after.get("task", {}).get("checks", {}).get(field, ())
        if len(later) != len(checked) or any(a.get("passed") is True and b.get("passed") is not True for a, b in zip(checked, later)):
            return False
        if field == "touches" and any(a.get("withinFrames", 0) > b.get("withinFrames", 0) for a, b in zip(checked, later)):
            return False
    prior = before.get("surfaceChecks", {}).get("checks", ())
    current = after.get("surfaceChecks", {}).get("checks", ())
    if len(prior) != len(current):
        return False
    for a, b in zip(prior, current):
        if any(a[k] > b[k] for k in ("measuredFrames", "withinToleranceFrames")):
            return False
    return True


@contextmanager
def trials(seconds, *asked):
    """One shared budget. Gives a function that tries a request and says what comes of it, or None if the request is refused, and the time that no new
    trial starts after. A trial cannot invalidate a finished job."""
    start = monotonic()
    # A single solve can take longer than the entire allowance. Interrupt at Python
    # call boundaries on this thread, without leaving a worker running after timeout.
    stop = start+min(seconds*1.2+.05, 9.95)

    def expired(frame, event, arg):
        if monotonic() >= stop:
            raise _TrialExpired

    def attempt(trial):
        try:
            sys.settrace(expired)
            made = copy_context().run(measure, trial, *asked)
        except ValueError:
            return None
        finally:
            sys.settrace(trace)
        if monotonic() >= stop:
            raise _TrialExpired
        return made

    saved, known = solver.SOLVED.copy(), judge.KNOWN.copy()
    trace = sys.gettrace()
    try:
        yield attempt, start+min(seconds, 10.)
    except _TrialExpired:
        return
    except Exception:  # noqa: BLE001
        # Advice is optional. A solver failure does not prove anything about a proposed change.
        return
    finally:
        for cache, prior in ((solver.SOLVED, saved), (judge.KNOWN, known)):
            cache.clear()
            cache.update(prior)


def check(args, report, found, base, frames, sk, seconds, *, loaded=None, calm=False):
    """Try what the three public findings propose."""
    if seconds <= 0:
        return
    with trials(seconds, base, frames, sk, loaded or {}, calm) as (attempt, deadline):
        if motion_rules.rule() >= 57:
            return _rounds(args, report, found, attempt, deadline)
        for row, shown in zip(judge.worst(found), report["interaction"]["worst"][:3]):
            initial = amount(row)
            if not initial or motion_rules.rule() >= 6 and "unit" not in row:
                continue
            for trial, words in changes(args, row):
                if monotonic() >= deadline:
                    return
                made = attempt(trial)
                if made is None:
                    continue
                result, new = made
                left = remaining(row, found, new)
                if left*3 > initial*2:
                    if shown["fix"] != WORSE:
                        shown["fix"] = FAILED
                elif safer(report, found, result, new):
                    shown.update(fix=words, tried={"from": initial, "to": left, "unit": row["unit"]})
                    break
                else:
                    shown["fix"] = WORSE


def _rounds(args, report, found, attempt, deadline):
    """Give each issue its first turn before trying variants. A partial search proves no negative."""
    queue = []
    for row, shown in zip(judge.worst(found), report["interaction"]["worst"][:3]):
        if amount(row) and "unit" in row and row.get("_", {}).get("edit"):
            queue.append((row, shown, changes(args, row), None, True))
    while queue:
        following = []
        for row, shown, options, rejected, complete in queue:
            item = next(options, None)
            if item is None:
                if complete and rejected:
                    shown["fix"] = rejected
                continue
            if monotonic() >= deadline:
                return
            trial, words = item
            made = attempt(trial)
            if made is None:
                complete = False
            else:
                result, new = made
                initial, left = amount(row), remaining(row, found, new)
                if left*3 > initial*2:
                    rejected = rejected or FAILED
                elif safer(report, found, result, new):
                    shown.update(fix=words, tried={"from": initial, "to": left, "unit": row["unit"]})
                    continue
                else:
                    rejected = WORSE
            following.append((row, shown, options, rejected, complete))
        queue = following


def outcomes(interaction, found):
    """Read the result of the optional fix checks. Keep the old interaction schema unchanged."""
    rows = []
    for i, (shown, row) in enumerate(zip(interaction.get("worst", ())[:3], judge.worst(found))):
        if not row.get("_", {}).get("edit") or "fix" not in row:
            continue
        tried = shown.get("tried")
        state = ("improved" if isinstance(tried, dict) else
                 "regression" if shown.get("fix") == WORSE else
                 "insufficient" if shown.get("fix") == FAILED else "unverified")
        where = {k: row[k] for k in ("kind", "category", "part", "frame", "frames") if k in row}
        rows.append(dict(where, worstIndex=i, trialState=state, tried=tried))
    return rows


def review(args, report, found, base, frames, sk, *, loaded, calm, edits):
    """Share a frame-based allowance, including way checks, independent of how long the main solve took."""
    budget = min(8.20, 1.6 + frames/72.)
    started = monotonic()
    if "ways" in report:
        ways(args, report, found, base, frames, sk, budget, loaded=loaded, calm=calm)
    if edits:
        left = budget - max(0., monotonic() - started)
        check(args, report, found, base, frames, sk, left, loaded=loaded, calm=calm)
    return outcomes(report["interaction"], found)


def ways(args, report, found, base, frames, sk, seconds, *, loaded=None, calm=False):
    """Paste the poses of the advice, all of them at once and else one more at a time. What makes the take worse is not offered."""
    import motion_ways
    rows = [row for row in report.get("ways", ()) if "write" in row]
    if not rows or seconds <= 0:
        if motion_rules.rule() >= 57:
            for row in rows:
                motion_ways.unverified(row)
        return
    with trials(seconds, base, frames, sk, loaded or {}, calm) as (attempt, deadline):
        measured = False
        def better(some):
            nonlocal measured
            made, gains = attempt(motion_ways.applied(args, some)), any(motion_ways.missed(report, row) > keys.TARGET for row in some)
            measured = made is not None
            # A hand that comes a little nearer is not there yet.
            if made and safer(report, found, *made, gains=gains) and all(motion_ways.missed(made[0], row) <= max(keys.TARGET, .15*motion_ways.missed(report, row)) for row in some):
                return [motion_ways.missed(made[0], row) for row in some]
        kept, after = rows, better(rows)
        if after is None:
            kept = []
            for row in rows:
                if len(rows) > 1 and monotonic() >= deadline:
                    break
                more = better([*kept, row]) if len(rows) > 1 else None
                if more is None:
                    if not measured and motion_rules.rule() >= 57:
                        motion_ways.unverified(row)
                    else:
                        motion_ways.settle(row, 0., None)
                else:
                    kept, after = [*kept, row], more
        for row, left in zip(kept, after or ()):
            motion_ways.settle(row, motion_ways.missed(report, row), left)
    if motion_rules.rule() >= 57:
        for row in rows:
            if "write" in row and not isinstance(row.get("tried"), dict):
                motion_ways.unverified(row)


def verify(args, stated, found):
    """Check the proposed edit, original measurement and bounds on tried.to.

    The trial was measured while making the take. Checking the file does not solve the
    edited request again, so it cannot establish the actual value of tried.to.
    """
    worst = stated.get("worst") if isinstance(stated, dict) else None
    if not isinstance(worst, list) or not all(isinstance(row, dict) for row in worst):
        raise ValueError("Interaction does not match the delivered motion")
    states = outcomes(stated, found) if motion_rules.rule() >= 57 else None
    for shown, row in zip(worst, judge.worst(found)):
        tried = shown.get("tried")
        if tried is False and shown.get("fix") in (FAILED, WORSE) and row["_"].get("edit"):
            shown["fix"] = row["fix"]
        elif (isinstance(tried, dict) and set(tried) == {"from", "to", "unit"} and tried["from"] == amount(row) > 0 and tried["unit"] == row.get("unit")
              and type(tried.get("to")) in (int, float) and 0 <= 3*tried["to"] <= 2*amount(row)
              and any(shown.get("fix") == words for _, words in changes(args, row))):
            shown.update(fix=row["fix"], tried=False)
    return states
