"""CPU-only, advisory motion comparison. No pose fitting, synthesis or reference pose export.

Only compare measurements in the same canonical rig. A reference describes one
example, not a distribution of human limits. Keep the 49-sample curves private.
"""
import math

from motion_rules import AUDITION

VERSION = "ruyi.motion.reference.v1"
WEIGHT, _WEIGHTS = AUDITION.reference["share"], AUDITION.reference["weights"]
_INTERVALS = 48
_MAX_LAG = 6  # at most 1/8 of either clip, with no wrapping, warping or extrapolation
_HUMAN = ("smplx22", "somaskel30", "somaskel77")


def _score(error):
    return round(100.*max(0., min(1., 1.-float(error))), 3)


def _angular(name):
    return name == "shoulderPelvisYaw" or name.endswith("Twist")


def _track(name, values, seconds, grid):
    """Exclude partial tracks. Quantiles follow the continuous branch, then wrap for reporting."""
    import numpy as np
    from motion_biomechanics import _wrap
    if not np.isfinite(values).all():
        return None
    signed = _angular(name)
    if signed:
        values = np.unwrap(values, period=360.)
    quantiles = np.percentile(values, [5, 50, 95])
    span = float(quantiles[2]-quantiles[0])
    if signed and span >= 360.:
        return None  # a single interval would be ambiguous
    displayed = _wrap(quantiles) if signed else quantiles
    row = dict(metric=name, **{k: round(float(v), 4) for k, v in zip(
        ("p05Degrees", "p50Degrees", "p95Degrees"), displayed)}, spanDegrees=round(span, 4))
    return dict(row=row, quantiles=displayed, span=span,
                speed=float(np.abs(np.diff(values)).sum()/seconds),
                curve=np.interp(grid, np.linspace(0., 1., len(values)), values-quantiles[1]))


def _body(sk):
    """Normalize distances by average hip-to-ankle chain length. Keep a rig/proportion guard."""
    import numpy as np
    from motion_biomechanics import _references
    rest = sk.neutral_joints.numpy().astype(float)
    refs = _references(sk)
    lengths = [np.linalg.norm(rest[b]-rest[a]) for a, b in refs.values() if b is not None]
    leg = sum(np.linalg.norm(rest[refs[side+part][1]]-rest[refs[side+part][0]])
              for side in ("left", "right") for part in ("Thigh", "Shin"))/2.
    if not np.isfinite(lengths).all() or not leg > 1e-5:
        return None
    return leg, np.asarray(lengths)/leg


def _velocity(data, sk, fps, length, grid):
    """Instantaneous hip-frame velocity preserves forward/backward and side steps across yaw."""
    import numpy as np
    points = data["posed_joints"]
    a, b = sk.hip_joint_idx[:2]
    lateral = (points[:, a]-points[:, b])[:, [0, 2]]
    norm = np.linalg.norm(lateral, axis=1)
    if not np.isfinite(norm).all() or np.min(norm) < .01*length:
        return None
    x, z = (lateral/norm[:, None]).T
    yaw = np.unwrap(np.arctan2(z, -x))
    vx, vy, vz = (np.diff(data["root_positions"], axis=0)*fps/length).T
    rates = np.column_stack((vx*x[:-1]+vz*z[:-1], vy, vz*x[:-1]-vx*z[:-1],
                             np.diff(yaw)*fps))
    midpoints = (np.arange(len(rates))+.5)/len(rates)
    return dict(curve=np.stack([np.interp(grid, midpoints, r) for r in rates.T]),
                mean=rates.mean(axis=0), absolute=np.abs(rates).mean(axis=0),
                speed=float(np.hypot(vx, vz).mean()))


def measure(data, sk, fps, *, estimated=False):
    """Take an existing source-rate FK result. No cached NPZ positions or contacts are trusted."""
    import numpy as np
    import motion_biomechanics as bio
    from motion_quality import contact_evidence, contact_tracks
    n = len(data["root_positions"])
    profile = dict(skeleton=sk.name, joints=len(sk.bone_order_names), frames=n, fps=fps,
                   seconds=(n-1)/fps, reason=None, tracks={})
    if sk.name not in _HUMAN:
        return dict(profile, reason="unsupported_skeleton")
    if estimated:
        return dict(profile, reason="estimated_source")
    body = _body(sk)
    if n < 6 or body is None:
        return dict(profile, reason="insufficient_evidence")
    length, proportions = body
    grid = np.linspace(0., 1., _INTERVALS+1)
    velocity = _velocity(data, sk, fps, length, grid)
    if velocity is None:
        return dict(profile, reason="insufficient_evidence")
    values = bio._angles(data, sk)
    tracks = {}
    for name in bio.METRICS:
        track = _track(name, values[name], profile["seconds"], grid)
        if track is not None:
            tracks[name] = track
    if len(tracks) < 8 or not all(name in tracks for name in bio.METRICS[:4]):
        return dict(profile, reason="insufficient_evidence")
    # A sliding rest pose can have a perfectly plausible root speed. Without
    # articulated motion there is no phase or dynamic style to learn from it.
    if max(t["span"] for t in tracks.values()) < 1.:
        return dict(profile, reason="static_motion")
    labels = contact_tracks(data, sk)[1]
    support = None
    if contact_evidence(labels, "fk_velocity_height")["status"] == "estimated":
        feet = np.column_stack((labels[:, :2].any(axis=1), labels[:, 2:].any(axis=1)))
        support = feet[np.rint(grid*(n-1)).astype(int)].T
    return dict(profile, tracks=tracks, velocity=velocity, support=support, proportions=proportions,
                names=tuple(sk.bone_order_names), parents=tuple(sk.joint_parents.tolist()))


def describe(profile, digest):
    """A small reusable reference report without frame arrays, source paths or instructions."""
    reason = profile["reason"]
    angles = [track["row"] for track in profile["tracks"].values()]
    result = {key: profile[key] for key in ("frames", "fps", "joints", "skeleton")}
    result.update(schema=VERSION, sourceSha256=digest, status="inconclusive" if reason else "ready",
                  advisoryOnly=True, weight=WEIGHT, angleCount=len(angles), angles=angles)
    if reason:
        result["reason"] = reason
    return result


def unavailable(reason):
    return dict(status="inconclusive", reason=reason, score=None, phaseOffsetFraction=None,
                components=dict.fromkeys(_WEIGHTS))


def _relative(a, b, floor):
    """Bounded symmetric relative difference with a floor for nearly fixed channels."""
    return abs(a-b)/(abs(a)+abs(b)+floor)


def _tempo(ref, candidate):
    """Use physical seconds here, separately from the duration-normalized pose curves."""
    import numpy as np
    a, b = ref["velocity"], candidate["velocity"]
    # m per leg length per second for the three velocity axes, rad/s for yaw.
    floor = np.array([.16, .12, .16, .3])
    rates = _relative(a["absolute"], b["absolute"], floor)
    signed = _relative(a["mean"], b["mean"], floor)
    speed = _relative(a["speed"], b["speed"], .16)
    duration = _relative(ref["seconds"], candidate["seconds"], .1)
    return _score(.35*speed + .25*rates.mean() + .25*signed.mean() + .15*duration)


def _phase(ref, candidate, keys, weight, span):
    """One lag for all channels and both feet. Preserve different timing of individual limbs."""
    import numpy as np
    pose_a, pose_b = (np.stack([p["tracks"][k]["curve"] for k in keys]) for p in (ref, candidate))
    vel_a, vel_b = (p["velocity"]["curve"] for p in (ref, candidate))
    # Less active joints must not mask mistimed gestures in a moving limb.
    active = weight*np.maximum(span, .01)
    active /= active.sum()
    limits = np.array([.2, .14, .2, .4])[:, None]
    def error(lag):
        a = slice(max(0, -lag), len(pose_a[0])-max(0, lag))
        b = slice(max(0, lag), len(pose_b[0])-max(0, -lag))
        motion = np.abs(pose_a[:, a]-pose_b[:, b]).mean(axis=1)
        pose = np.minimum(1., 2.*motion/(span+4.)) @ active
        velocity = _relative(vel_a[:, a], vel_b[:, b], limits).mean()
        return .72*pose+.28*velocity+.25*abs(lag)/_INTERVALS, abs(lag), lag, a, b
    best, _, lag, a, b = min(error(i) for i in range(-_MAX_LAG, _MAX_LAG+1))
    support = None
    left, right = ref["support"], candidate["support"]
    if left is not None and right is not None:
        disagreement = np.mean(left[:, a] != right[:, b])
        fraction = np.abs(left.mean(axis=1)-right.mean(axis=1)).mean()
        support = _score(.7*disagreement+.3*fraction)
    return _score(best), lag/_INTERVALS, support


def compare(ref, candidate):
    """Advisory, never a feasibility gate. Missing support is omitted from the weighted mean."""
    import numpy as np
    from motion_biomechanics import _wrap
    if ref["reason"]:
        return unavailable("reference_unavailable")
    if ref["skeleton"] != candidate["skeleton"] or ref["joints"] != candidate["joints"]:
        return unavailable("skeleton_mismatch")
    if candidate["reason"]:
        return unavailable(candidate["reason"])
    if (ref["names"] != candidate["names"] or ref["parents"] != candidate["parents"]
            or ref["proportions"].shape != candidate["proportions"].shape
            or not np.allclose(ref["proportions"], candidate["proportions"], rtol=.03, atol=.001)):
        return unavailable("skeleton_mismatch")
    keys = [k for k in ref["tracks"] if k in candidate["tracks"]]
    if len(keys) < max(8, .8*len(ref["tracks"])):
        return unavailable("insufficient_evidence")
    a, b = ([profile["tracks"][k] for k in keys] for profile in (ref, candidate))
    span_a, span_b, speed_a, speed_b = (np.array([t[key] for t in tracks])
                                         for key in ("span", "speed") for tracks in (a, b))
    span = (span_a+span_b)/2.
    weight = 1.+np.minimum(span/10., 3.)
    delta = np.stack([x["quantiles"]-y["quantiles"] for x, y in zip(a, b)])
    angular = [_angular(k) for k in keys]
    delta[angular] = _wrap(delta[angular])
    pose = _score(np.average(np.minimum(1., np.abs(delta).mean(axis=1)/30.), weights=weight))
    dynamics = _score(np.average(.55*_relative(span_a, span_b, 4.)
                                 +.45*_relative(speed_a, speed_b, 8.), weights=weight))
    phase, offset, support = _phase(ref, candidate, keys, weight, span)
    scores = dict(pose=pose, dynamics=dynamics, tempo=_tempo(ref, candidate), phase=phase, support=support)
    total = sum(_WEIGHTS[k] for k, v in scores.items() if v is not None)
    score = sum(_WEIGHTS[k]*v for k, v in scores.items() if v is not None)/total
    return dict(status="compared", score=round(score, 3), phaseOffsetFraction=round(offset, 6), components=scores)


def attach(row, comparison):
    base, style = row["score"], comparison["score"]
    combined = (style if base is None else base if style is None else
                round((1.-WEIGHT)*base+WEIGHT*style, 3))
    if combined is not None and (not math.isfinite(combined) or not 0 <= combined <= 100):
        raise ValueError("Invalid reference preference")
    row.update(reference=comparison, selectionScore=combined)
    return row
