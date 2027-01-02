"""Guarded, source-absolute retiming of one motion. Admission uses only the standard library."""
import json
import math

from motion_library import npz

SCHEMA_ID = "ruyi.motion.time-map.v1"
MAX_KEYS = 16
TOLERANCE = 1.e-8
LIMITS = ("maxRootStepMetres", "maxRootAcceleration", "maxHorizontalAcceleration", "peakRotationDegrees",
          "maxContactStepMetres", "maxContactDriftMetres", "maxContactPathMetres", "maxPenetrationMetres")
ALLOWED = ("clips", "timeMap", "groundMetres", "expectedFrames", "blender", "unreal", "glb", "rootMotion",
           "scene", "space", "biomechanics", "craft")
SCHEMA = dict(type="object", additionalProperties=False, required=["startFrame", "endFrame", "keys"],
              description="One complete human NPZ at 30 fps. Pin its hash and provide groundMetres. "
                          "Maps output frame to sourceFrame. Endpoints stay fixed. "
                          "Check time_map_guard and the trial before choosing the output.",
              properties=dict(startFrame=dict(type="integer", minimum=0, maximum=3595),
                              endFrame=dict(type="integer", minimum=5, maximum=3600),
                              keys=dict(type="array", minItems=1, maxItems=MAX_KEYS,
                                        items=dict(type="object", additionalProperties=False,
                                                   required=["frame", "sourceFrame"],
                                                   properties=dict(frame=dict(type="integer", minimum=1, maximum=3598),
                                                                   sourceFrame=dict(type="number", exclusiveMinimum=0,
                                                                                    exclusiveMaximum=3599))))))


def _repair(spec, interval):
    """Keep every source cue if a single timing change suffices. Otherwise reduce the shifts together."""
    keys = spec["keys"]
    frames = [spec["startFrame"], *(k["frame"] for k in keys), spec["endFrame"]-1]

    def legal(candidate):
        try:
            segments(candidate, suggest=False)
            return True
        except ValueError:
            return False

    # Only the four knots defining this segment and its tangents can fix it.
    moves = []
    for i in range(max(0, interval-2), min(len(keys), interval+2)):
        moves.extend((abs(f-frames[i+1]), i, f) for f in range(frames[i]+1, frames[i+2]) if f != frames[i+1])
    for _, i, frame in sorted(moves):
        candidate = dict(spec, keys=[*keys[:i], dict(keys[i], frame=frame), *keys[i+1:]])
        if legal(candidate):
            return candidate

    def reduced(fraction):
        return dict(spec, keys=[dict(frame=x, sourceFrame=round(x+fraction*(key["sourceFrame"]-x), 7))
                                for x, key in zip(frames[1:], keys)])
    low, high = 0., 1.
    for _ in range(32):
        mid = (low+high)/2
        if legal(reduced(mid)):
            low = mid
        else:
            high = mid
    return reduced(low)


def segments(spec, *, suggest=True):
    """Monotone Hermite interpolation with harmonic internal tangents and unit boundary rates.

    Check the analytic derivative over every interval, including between samples. A
    repeated source key produces a flat segment. No implicit clamping or extrapolation.
    """
    if not isinstance(spec, dict) or set(spec) != {"startFrame", "endFrame", "keys"}:
        raise ValueError("Provide timeMap startFrame, endFrame and keys")
    a, end, keys = spec["startFrame"], spec["endFrame"], spec["keys"]
    if (type(a) is not int or type(end) is not int or not 0 <= a <= end-5 or end > 3600
            or not isinstance(keys, list) or not 1 <= len(keys) <= MAX_KEYS):
        raise ValueError("Use a time map of at least 5 frames with 1 to 16 interior keys")
    b = end-1
    knots = [(a, a)]
    for key in keys:
        if not isinstance(key, dict) or set(key) != {"frame", "sourceFrame"}:
            raise ValueError("Each time key needs an output frame and a sourceFrame")
        frame, sample = key["frame"], key["sourceFrame"]
        if (type(frame) is not int or type(sample) not in (int, float)
                or not knots[-1][0] < frame < b or not a < sample < b or sample < knots[-1][1]):
            if type(frame) is int and type(sample) in (int, float) and math.isfinite(sample) and a < frame and sample-a > 2*(frame-a):
                raise ValueError(f"From {a} to source frame {sample:g} needs at least {math.ceil((sample-a)/2)+1} frames at 2x including both ends. "
                                 "timeMap keeps both endpoints fixed. Use clips[0].speed to shorten the whole clip.")
            raise ValueError(f"After frame {knots[-1][0]} use a later frame below {b} and a sourceFrame at least {knots[-1][1]:g} inside ({a}, {b}).")
        knots.append((frame, sample))
    if all(x == y for x, y in knots):
        raise ValueError("The time map makes no change. Omit timeMap or move a sourceFrame.")
    knots.append((b, b))
    h = [x-u for (u, _), (x, _) in zip(knots, knots[1:])]
    slopes = [(y-v)/width for ((_, v), (_, y)), width in zip(zip(knots, knots[1:]), h)]
    tangents = [1.]
    for i in range(1, len(slopes)):
        left, right = slopes[i-1:i+1]
        w1, w2 = 2*h[i]+h[i-1], h[i]+2*h[i-1]
        tangents.append((w1+w2)/(w1/left+w2/right) if left and right else 0.)
    tangents.append(1.)
    parts = []
    bounds = tangents.copy()
    worst = (0., 0, 0.)
    for i, width in enumerate(h):
        m, n = tangents[i:i+2]
        c, d = 3*slopes[i]-2*m-n, m+n-2*slopes[i]
        if d and 0 < (u := -c/(3*d)) < 1:
            bounds.append(m+u*(2*c+u*3*d))
            worst = max(worst, (abs(bounds[-1]-1), i, bounds[-1]))
        worst = max(worst, (abs(m-1), i, m), (abs(n-1), i, n))
        parts.append((*knots[i], width, m, c, d))
    if min(bounds) < -TOLERANCE or max(bounds) > 2.+TOLERANCE:
        _, i, rate = worst
        x, y = knots[i]
        stop, target = knots[i+1]
        need = math.ceil((target-y)/2)
        message = (f"Between frames {x} and {stop} playback reaches {rate:.6g}x (allowed 0 to 2x). "
                   f"At 2x this stretch needs at least {need} frame intervals.")
        if suggest:
            repaired = _repair(spec, i)
            frames = [a, *(key["frame"] for key in repaired["keys"]), b]
            if frames[i+1]-frames[i] > need:
                message += f" Use {frames[i+1]-frames[i]} with easing."
            message += "\nTry "+json.dumps({"timeMap": repaired}, separators=(",", ":"))
        raise ValueError(message)
    return parts, max(0., min(bounds)), min(2., max(bounds))


def validate(args, hashes=None):
    clips = args.get("clips")
    if (set(args)-set(ALLOWED) or not isinstance(clips, list) or len(clips) != 1
            or not isinstance(clips[0], dict) or set(clips[0])-{"source", "sourceFps"}
            or clips[0].get("sourceFps", 30) != 30 or not npz(clips[0].get("source"))):
        raise ValueError("Use timeMap on one complete 30 fps human NPZ, without other edits. "
                         "To change the speed of a clip use speed in a separate motion_compose call.")
    if "craft" in args:
        from motion_craft import sources
        if set(sources(args["craft"]))-{clips[0]["source"]}:
            raise ValueError("With timeMap, craft can only name the timed source itself, e.g. as approved")
    if hashes is not None and set(hashes) != {clips[0]["source"]}:
        raise ValueError("Pin the timeMap source in expectedSources")
    ground = args.get("groundMetres")
    if type(ground) not in (float, int) or not -10000 <= ground <= 10000:
        raise ValueError("Supply groundMetres for the time map floor check")
    if ("expectedFrames" in args and isinstance(args["timeMap"], dict) and type(args["timeMap"].get("endFrame")) is int
            and args["timeMap"]["endFrame"] > args["expectedFrames"]):
        end = args["timeMap"]["endFrame"]
        raise ValueError(f"timeMap keeps the full length and needs expectedFrames of at least {end}. "
                         f"To shorten {end} frames use clips[0].speed instead. At 2x the shortest length is {math.ceil((end-1)/2)+1} frames.")
    segments(args["timeMap"])


def curve(spec, frames):
    """Give a source sample for each output key, in original 30 fps frame coordinates."""
    import numpy as np
    parts, slow, fast = segments(spec)
    if frames < spec["endFrame"] or frames > 3600:
        raise ValueError("The full time map must fit the source")
    original = np.arange(frames, dtype=float)
    q = original.copy()
    for start, source, width, m, c, d in parts:
        u = np.arange(width, dtype=float)/width
        q[start:start+width] = source+width*u*(m+u*(c+u*d))
    nearest = np.rint(q)
    q = np.where(abs(q-nearest) < 1.e-10, nearest, q)
    changed = np.flatnonzero(q != original)
    if not len(changed) or np.min(np.diff(q)) < -TOLERANCE or np.max(np.diff(q)) > 2.+TOLERANCE:
        raise ValueError("Invalid or ineffective time map")
    held = np.diff(q) == 0
    held = np.r_[False, held] | np.r_[held, False]
    details = dict(schema=SCHEMA_ID, interpolation="monotone_cubic",
                   startFrame=spec["startFrame"], endFrame=spec["endFrame"],
                   guardStartFrame=max(0, int(changed[0])-2), guardEndFrame=min(frames, int(changed[-1])+3),
                   minRate=slow, maxRate=fast, holdFrames=int(held.sum()),
                   maxShiftFrames=float(abs(q-original).max()))
    return q, held, details


def sample(r, p, q):
    """Copy exact integer poses. Interpolate root positions linearly and each local rotation on SO(3)."""
    import numpy as np
    from compose import mix
    first = np.floor(q).astype(int)
    rows = np.flatnonzero(q != first)
    u, v = r[first].copy(), p[first].copy()
    for start in range(0, len(rows), 256):
        j = rows[start:start+256]
        a = first[j]
        weight = (q[j]-a)[:, None]
        u[j] = mix(r[a], r[a+1], weight[:, None])
        v[j] = p[a]+weight*(p[a+1]-p[a])
    return u, v


def _metrics(data, sk, start, end, ground):
    import numpy as np
    from motion_quality import evidence
    m = evidence(data, sk, start, end, ground=ground)
    p = data["root_positions"][start:end, [0, 2]].astype(float)
    m["maxHorizontalAcceleration"] = float(np.linalg.norm(np.diff(p, n=2, axis=0), axis=1).max())*30**2
    labels = data["foot_contacts"][start:end]
    return dict({key: m[key] for key in LIMITS}, contactPairs=m["contactPairs"],
                contactStatus=m["contactEvidence"]["status"],
                doubleSupportFrames=int((labels[:, :2].any(1) & labels[:, 2:].any(1)).sum()))


def _loss(source, trial, q):
    """Do not allow accelerated feet or a skipped landing to erase the evidence of sliding."""
    import numpy as np
    from motion_quality import support_runs
    projected = source[np.floor(q).astype(int)] & source[np.ceil(q).astype(int)]
    lost_frames = int((projected & ~trial).any(axis=1).sum())
    lost_runs = 0
    for channel, a, b in support_runs(source):
        start, end = np.searchsorted(q, a), np.searchsorted(q, b-1, side="right")
        labels = trial[start:end, channel]
        if not (labels[:-1] & labels[1:]).any():
            lost_runs += 1
    return projected, lost_frames, lost_runs


def _verdict(report, *, no_change, unsupported_hold):
    before, after = report["before"], report["trial"]
    regressions = [name for name in LIMITS if before[name] is not None and after[name] is not None
                   and after[name] > before[name]+1.e-6]
    regressions.extend(key for key in ("lostSupportFrames", "lostSupportRuns") if report[key])
    missing = (unsupported_hold or any(item["contactStatus"] != "estimated"
                                       or any(item[name] is None for name in LIMITS)
                                       for item in (before, after)))
    reason = ("regression" if regressions else "missing_evidence" if missing else
              "no_change" if no_change else "accepted")
    return dict(status="applied" if reason == "accepted" else "reverted", reason=reason, regressions=regressions)


def trial(before, sk, args):
    """Reuse the original FK and perform one guarded in-memory resampling."""
    import numpy as np
    from motion_quality import pose_tracks
    validate(args)
    if sk.name not in ("smplx22", "somaskel30", "somaskel77"):
        raise ValueError("A human motion skeleton is required for timeMap")
    r, p = before["local_rot_mats"], before["root_positions"]
    q, held, report = curve(args["timeMap"], len(r))
    # Native Kimodo masters are float32. Preserve extra precision if present
    # in an imported clip so the outside window remains exactly equal.
    dtype = np.float32 if all(np.array_equal(x, x.astype(np.float32)) for x in (r, p)) else np.float64
    u, v = sample(r.astype(float, copy=False), p.astype(float, copy=False), q)
    u, v = u.astype(dtype), v.astype(dtype)
    ground = args["groundMetres"]
    after = pose_tracks(u, v, sk, 30., ground)
    start, end = report["guardStartFrame"], report["guardEndFrame"]
    projected, frames, runs = _loss(before["foot_contacts"], after["foot_contacts"], q)
    report.update(before=_metrics(before, sk, start, end, ground), trial=_metrics(after, sk, start, end, ground),
                  maxRootOffsetMetres=float(np.linalg.norm(v.astype(float)-p, axis=1).max()),
                  lostSupportFrames=frames, lostSupportRuns=runs)
    report.update(_verdict(report, no_change=np.array_equal(u, r) and np.array_equal(v, p),
                           unsupported_hold=not projected[held].any(axis=1).all()))
    return after, report


def apply(r, p, sk, args):
    """Keep the source when any guard fails."""
    from motion_quality import pose_tracks
    before = pose_tracks(r, p, sk, 30., args.get("groundMetres"))
    after, report = trial(before, sk, args)
    u, v = after["local_rot_mats"], after["root_positions"]
    if report["status"] == "reverted":
        return r.astype(u.dtype, copy=False), p.astype(v.dtype, copy=False), report
    return u, v, report


def verify(data, report, args, hashes):
    """Replay against the worker's hash-bound snapshot before issuing a receipt."""
    import numpy as np
    from compose import load_clip, skeleton
    validate(args, hashes)
    r, p, _ = load_clip(args["clips"][0], retain_rate=True)
    actual = data["local_rot_mats"], data["root_positions"]
    a, b = args["timeMap"]["startFrame"], args["timeMap"]["endFrame"]
    for source, output in zip((r, p), actual):
        if (source.shape != output.shape or not np.array_equal(source[:a+1], output[:a+1])
                or not np.array_equal(source[b-1:], output[b-1:])):
            raise ValueError("The time map changed a pinned or out-of-window frame")
    u, v, expected = apply(r, p, skeleton(r.shape[1]), args)
    if report != expected or not np.array_equal(u, actual[0]) or not np.array_equal(v, actual[1]):
        raise ValueError("Time map result does not match its source or measured guard")
    return {"accepted": "passed", "regression": "failed"}.get(expected["reason"], "inconclusive")
