"""Optional, in-memory surface edits for prepared key-pose requests.

propose solves copies and returns edits only after comparing both whole takes. apply replays those
edits on another copy. A job and its receipt request these trials only through surfaceFit.
"""
from copy import deepcopy

import numpy as np

from compose import skeleton
from motion_around import of_request
from motion_fit_repair import MOST, STEP
import motion_fixes
import motion_interaction
import motion_keys as keys
import motion_keys_solve as solver
import motion_rules
import motion_surface_check as surface
import motion_task

SCHEMA = "ruyi.motion.surfaceFit.v1"
HANDS = {"left-hand": "leftHand", "right-hand": "rightHand"}
FIELDS = (*HANDS.values(), "pelvis")


def _edits(original, trial):
    """All and only the keys needed to reproduce a trial. Preserve unrounded axes with no change."""
    source = {p["frame"]: p for p in original["poses"]}
    edits = []
    for pose in trial["poses"]:
        f = pose["frame"]
        for field in FIELDS:
            was, now = source.get(f, {}).get(field), pose.get(field)
            if now == was:
                continue
            edit = dict(frame=f, field=field, was=deepcopy(was), position=now["position"])
            if was is None:
                edit["insert"] = {k: v for k, v in now.items() if k != "position"}
            else:
                edit["byMetres"] = (np.asarray(now["position"])-was["position"]).round(8).tolist()
                if now.get("fingers") != was.get("fingers"):
                    edit["fingers"] = deepcopy(now["fingers"])
            if any(c["endFrame"] == f for c in original["surfaceChecks"]):
                edit["atEndFrame"] = True
            edits.append(edit)
    return edits


def apply(args, edits):
    """Write the suggested positions on a copy, in each key's own space. Refuse a stale pose."""
    result = deepcopy(args)
    poses = {p["frame"]: p for p in result["poses"]}
    for edit in edits:
        f, field = edit["frame"], edit["field"]
        if field not in FIELDS:
            raise ValueError(f"Unknown surface edit field {field!r}.")
        if "insert" in edit:
            if f in poses or edit["was"] is not None or field == "pelvis":
                raise ValueError(f"Cannot insert a hand key at frame {f}.")
            poses[f] = {"frame": f, field: deepcopy(edit["insert"])}
        elif field not in poses.get(f, {}) or poses[f][field] != edit["was"]:
            raise ValueError(f"The {field} key at frame {f} changed. Measure the request again.")
        poses[f][field]["position"] = list(edit["position"])
        if "fingers" in edit:
            if field not in HANDS.values() or "insert" in edit:
                raise ValueError("A palm edit needs an existing hand key.")
            poses[f][field]["fingers"] = deepcopy(edit["fingers"])
    result["poses"] = [poses[f] for f in sorted(poses)]
    keys.validate(result)
    return result


def _unsupported(args):
    if not args.get("surfaceChecks"):
        return "Declare at least one surfaceChecks window."
    if motion_rules.rule() < 10:
        return "Surface edits need rules 10 or later."
    if args.get("draft") or any(k in args for k in ("base", "continues", "partners")) or keys.sources(args):
        return "Use a complete, self-contained key-pose take without a base, partners or borrowed poses."
    if any(p.get("way") or p.get("move") or p.get("hit") for p in args["poses"]):
        return "Write the poses and their positions explicitly before fitting a way, a step or a hit."


class _Take:
    """Solve through the same float32 channels as keyframe. Save full assessment for the two finalists."""

    def __init__(self, args, sk):
        self.args, self.sk = args, sk
        self.evidence = motion_fixes.evidence(args, None, keys.length(args), sk, {}, False)
        actual, _, _, saved, *_ = self.evidence
        self.stage = of_request(actual, solver.replay(saved, sk), sk)
        self.rows = surface.report(self.stage, args["surfaceChecks"], every=True)["checks"]
        self.goals = motion_task.report(self.stage, dict(passed=True), args.get("taskChecks", {}), {})["checks"]
        self.poses = {p["frame"]: p for p in args["poses"]}

    def judge(self):
        found = []
        return keys.assess(*self.evidence, details=found), found


def _regression(before, after):
    for field, rows in before.items():
        for i, old in enumerate(rows):
            now = after[field][i]
            reason = f"taskChecks.{field}[{i}] would get worse."
            if old["passed"] != now["passed"] and now["passed"] is not True:
                return reason
            for key in ("errorMetres", "turnDegrees"):
                if key in old and (key not in now or abs(now[key]) > abs(old[key])):
                    return reason
            if field == "steps" and old.get("steps") is not None:
                if now.get("steps") is None or abs(now["steps"]-now["count"]) > abs(old["steps"]-old["count"]):
                    return reason


def _summary(rows):
    fields = ("part", "surface", "solid", "face", "startFrame", "endFrame", "toleranceMetres", "withinToleranceFrames",
              "maxGapMetres", "maxPenetrationMetres", "passed", "unmeasured")
    checks = []
    for row in rows:
        item = {k: row[k] for k in fields if k in row}
        item["remainingFrames"] = row["endFrame"]-row["startFrame"]-row["withinToleranceFrames"]
        if "trace" in row:
            trace = row["trace"]
            item["trace"] = {k: v for k, v in trace.items() if k != "longest" and not isinstance(v, dict)}
            for key in ("palm", "finger", "tip", "path"):
                if key in trace:
                    item["trace"][key] = {k: v for k, v in trace[key].items() if not isinstance(v, list)}
        checks.append(item)
    return checks


def _outcome(result):
    return dict(checks=_summary(result["surfaceChecks"]["checks"]), geometryPassed=result["passed"],
                declaredPassed=result["task"]["declaredPassed"], score=result["interaction"]["score"],
                counts=result["interaction"]["counts"])


def _rank(rows):
    """Prefer fewer unfulfilled windows, then fewer failing frames, then lower peak excess."""
    return (sum(not c["passed"] for c in rows), -sum(c["withinToleranceFrames"] for c in rows),
            sum(max(0., c["maxDeviationMetres"]-c["toleranceMetres"]) for c in rows))


def _worse(before, after):
    for i, (old, now) in enumerate(zip(before, after)):
        if (now.get("unmeasured") or now["withinToleranceFrames"] < old["withinToleranceFrames"]
                or now["maxDeviationMetres"] > max(old["toleranceMetres"], old["maxDeviationMetres"])
                or now["maxPenetrationMetres"] > max(old["toleranceMetres"], old["maxPenetrationMetres"])):
            return f"surfaceChecks[{i}] would lose contact or go deeper."


def _locked(args, part, a, b):
    return any(c["joint"] == part and c["startFrame"] < b and a < c["endFrame"]
               for c in (*args.get("contacts", ()), *keys.implied(args)))


def _channels(take):
    """Map a declaration to one editable position field. A held pad needs two linked checks."""
    result = []
    for i, row in enumerate(take.rows):
        part, a, b = row.get("part", ""), row["startFrame"], row["endFrame"]
        if not part:
            continue
        if part.endswith("knee") and row["surface"] == "ground":
            if any("pelvis" in keys.supports(p) and a <= p["frame"] <= b for p in take.args["poses"]):
                raise ValueError("A supported pelvis is not available to move the knee.")
            field = "pelvis"
        elif part in HANDS:
            if _locked(take.args, part, a, b):
                raise ValueError(f"{part} is locked in this window. Check contacts and support.")
            field = HANDS[part]
        else:
            continue  # Other declared surfaces are still measured and guarded in _worse.
        linked = None
        if row["surface"] != "ground":
            solid = next(s for s in take.stage.placed if s.name == row["surface"])
            holds = [(first, end, hold) for obj, joint, first, end, hold in take.stage.holds()
                     if obj == solid.carrier and joint == part and first < b and a < end]
            if holds:
                linked = next((j for j, c in enumerate(take.rows) if c.get("solid") == solid.name and c["startFrame"] == a and c["endFrame"] == b), None)
                first, end, hold = holds[0]
                if linked is None or first != a or end < b or hold.get("snap") or row.get("face") != "top":
                    raise ValueError("For a held box, check its top and its bottom together from pickup, without snap.")
        if any(other == field and start < b and a < end for _, other, start, end, _ in result):
            raise ValueError(f"Overlapping checks would move the same {field} key.")
        result.append((i, field, a, b, linked))
    if not result:
        raise ValueError("Fit a hand to a surface or a knee to ground. To move a held box, check the hand on its top.")
    return result


def _anchors(first, take, field, a, b):
    """Only explicit positions in the window. Also its closing key if originally level with the last key."""
    frames = [f for f, p in take.poses.items() if a <= f < b and "position" in p.get(field, {})]
    if not frames:
        raise ValueError(f"No explicit {field}.position from frame {a} through {b-1}.")
    last = next(f for f in reversed(frames) if f in first.poses)
    end = first.poses.get(b, {}).get(field, {})
    if ("position" in end and end.get("space", "world") == first.poses[last][field].get("space", "world")
            and abs(end["position"][1]-first.poses[last][field]["position"][1]) < 1e-7
            and not any(c["startFrame"] == b for c in first.rows)
            and not any(c["startFrame"] == b for c in (*first.args.get("contacts", ()), *keys.implied(first.args)))):
        frames.append(b)
    return frames


def _step(take, previous, i, key, f, k, move, frames):
    """Estimate knee response to a pelvis shift from the last two solves. Hands generally follow one to one."""
    if key != "pelvis":
        row = take.rows[i]
        if row["surface"] == "ground":
            # A fingertip can be lower halfway to the next key than it is at either end.
            # Keep half the allowed depth in reserve over the frames closest to this key.
            a, b = row["startFrame"], row["endFrame"]
            j = frames.index(f)
            low = (frames[j-1]+f)//2 if j else a
            high = (frames[j+1]+f)//2+1 if j+1 < len(frames) else b
            heights = row["signedMetres"][low-a:high-a]
            floor, top, tol = min(heights), max(heights), row["toleranceMetres"]
            if previous is None:
                move[1] = max(move[1], -floor-.5*tol)
            elif max(abs(floor), abs(top)) <= tol:
                move[1] = 0.
            else:
                move[1] = max(-.4*(floor+top), -floor-.75*tol)
        return move
    slope = 1.2
    if previous is not None:
        dy = take.poses[f][key]["position"][1]-previous.poses[f][key]["position"][1]
        if abs(dy) > .0001:
            slope = np.clip((take.rows[i]["signedMetres"][k]-previous.rows[i]["signedMetres"][k])/dy, .8, 3.)
    return move/slope


def _insert(poses, frames, key, row, limit):
    """Add a few corrective peaks only between plain keys. Do not break implicit support or touch its timing."""
    for issue in row["worst"][:6]:
        f = issue["frame"]
        if len(poses) >= limit or f in poses or not frames[0] < f < frames[-1] or "tryPose" not in issue:
            continue
        nearest = min(frames, key=lambda t: abs(t-f))
        if abs(nearest-f) <= 3 or any("support" in poses[t] for t in poses if frames[0] <= t <= frames[-1]):
            continue
        if any(abs(t-f) <= 3 and key in pose for t, pose in poses.items()):
            continue
        poses[f] = {"frame": f, key: dict(poses[nearest][key], position=issue["tryPose"][key]["position"])}


def _settle(row, frames):
    """One isolated miss of a held bottom. Adjust only its two neighbouring keys, leaving the grip alone."""
    a, b = row["startFrame"], row["endFrame"]
    moves = np.zeros((b-a, 3))
    f = row["worst"][0]["frame"]
    j = int(np.searchsorted(frames, f))
    dy = row["signedMetres"][f-a]
    shift = .5*(np.copysign(.8*row["toleranceMetres"], dy)-dy)
    for at in frames[max(j-1, 1):j+1]:
        moves[min(at-a, b-a-1), 1] = shift
    return moves


def _next(first, take, previous, channels, insert):
    poses = deepcopy(take.poses)
    for i, key, a, b, linked in channels:
        row = take.rows[i]
        if row["passed"] and (linked is None or take.rows[linked]["passed"]):
            continue
        frames = _anchors(first, take, key, a, b)
        moves = np.asarray(row["movesMetres"])
        carrier = next((s.carrier for s in take.stage.placed if s.name == row["surface"]), None) if row["surface"] != "ground" else None
        if linked is not None:
            if frames[0] != a:
                raise ValueError(f"Write a {key}.position at pickup frame {a}.")
            # The object stays put at pickup and follows the hand thereafter. Correct the grip first,
            # then damp the height adjustment as a rotating hand also changes the low corner.
            low = take.rows[linked]
            bottom = np.asarray(low["movesMetres"])
            grip = np.zeros(3) if row["passed"] else moves[0]
            if row["passed"] and low["intervals"] == 1 and low["withinToleranceFrames"] >= .95*(b-a):
                moves = _settle(low, frames)
            else:
                moves = grip+(.5 if previous is None else .65)*(bottom-bottom[0])
        channel = "pelvis" if key == "pelvis" else "hand"
        for f in frames:
            k = min(f-a, b-a-1)
            delta = _step(take, previous, i, key, f, k, moves[k], frames)
            space = poses[f][key].get("space", "world")
            if space != "world":
                if space != carrier or linked is not None:
                    raise ValueError(f"Fit {key} in world space or in the space of its independent target.")
                delta = take.stage.moving[space][0][a+k].T @ delta
            delta = delta*min(1., STEP[channel]/max(np.linalg.norm(delta), 1e-12))
            place = poses[f][key]["position"]
            target = [round(x+float(d), 6) if abs(d) > 1.e-8 else x for x, d in zip(place, delta)]
            if f in first.poses and np.linalg.norm(np.subtract(target, first.poses[f][key]["position"])) > MOST[channel]:
                raise ValueError(f"{key} at frame {f} needs more than a local adjustment.")
            poses[f][key]["position"] = target
        if insert and previous is not None and key != "pelvis" and row["surface"] == "ground":
            _insert(poses, frames, key, row, min(len(first.poses)+6, keys.MAX_POSES))
    return dict(take.args, poses=[poses[f] for f in sorted(poses)])


def _positions(first, result, rounds, insert):
    if all(c["passed"] for c in first.rows):
        return first, "All declared surfaces already meet tolerance."
    channels, previous, best, take = _channels(first), None, first, first
    why = "No trial improved the declared contacts."
    for _ in range(rounds):
        trial = _next(first, take, previous, channels, insert)
        if trial == take.args:
            break
        previous, take = take, _Take(trial, first.sk)
        result.update(tested=True, rounds=result["rounds"]+1)
        if any(c.get("unmeasured") for c in take.rows):
            why = "Missing skin or obstacle evidence on the tested take."
            break
        if reason := _regression(first.goals, take.goals) or _worse(first.rows, take.rows):
            why = reason
            continue
        if _rank(take.rows) < _rank(best.rows):
            best = take
            if all(c["passed"] for c in best.rows):
                break
    return best, why


def propose(args, *, rounds=3, insert=False, palm=False):
    """Suggest bounded edits on a copy. Palm mode also tries finger bends on existing hand keys."""
    if type(rounds) is not int or not 1 <= rounds <= 6 or type(insert) is not bool or type(palm) is not bool:
        raise ValueError("Use 1 to 6 rounds and boolean insert and palm.")
    palm = palm or args.get("surfaceFit") == "palm"
    result = dict(schema=SCHEMA, tested=False, recommended=False, rounds=0, edits=[])
    if palm and (insert or motion_rules.rule() < 14):
        return dict(result, why="Palm fitting needs rules 14 or later, without insertion.")
    if why := _unsupported(args):
        return dict(result, why=why)
    caches = [(cache, cache.copy()) for cache in (solver.SOLVED, motion_interaction.KNOWN)]
    try:
        first = _Take(deepcopy(args), skeleton(77))
        result["before"] = dict(checks=_summary(first.rows))
        if any(c.get("unmeasured") for c in first.rows):
            return dict(result, why="One or more surface checks could not be measured.")
        if palm:
            import motion_surface_palm
            best, why = motion_surface_palm.search(first, result, rounds)
        else:
            best, why = _positions(first, result, rounds, insert)
        if best is first:
            return dict(result, why=why)
        before, old = first.judge()
        after, new = best.judge()
        result.update(before=_outcome(before), after=_outcome(after))
        if reason := _regression(before["task"]["checks"], after["task"]["checks"]) or _worse(before["surfaceChecks"]["checks"], after["surfaceChecks"]["checks"]):
            return dict(result, why=reason)
        if not motion_fixes.safer(before, old, after, new, gains=True):
            errors = [r for r in new if r["severity"] == "error" and not any(motion_fixes.same(r, prior) for prior in old)]
            if errors:
                return dict(result, why=f"The trial introduced {errors[0]['kind']} at frame {errors[0]['frame']}.")
            return dict(result, why="A whole-take check found a new or worse geometry or interaction error.")
        edits = _edits(args, best.args)
        if apply(args, edits) != best.args:
            return dict(result, why="These edits would not reproduce the tested request.")
        complete = after["surfaceChecks"]["passed"]
        if palm:
            message = ("Palm and hand meet the reference band." if not result["palmRemainingFrames"]
                       else "Partial palm contact. See palmRemainingFrames.")
            if not complete:
                message += " Some declared surface checks still miss tolerance."
            return dict(result, edits=edits, recommended=True, surfacesPassed=complete, why=message)
        return dict(result, edits=edits, recommended=True, surfacesPassed=complete,
                    why="All surface checks meet tolerance." if complete else "Partial improvement. See remainingFrames for each check.")
    except ValueError as exc:
        return dict(result, why=str(exc))
    finally:
        for cache, prior in caches:
            cache.clear()
            cache.update(prior)
