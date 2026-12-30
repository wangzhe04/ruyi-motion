"""Ruyi Motion Engine. Edit rotations at source resolution, never on a review proxy."""
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from kimodo.exports.motion_io import complete_motion_dict, save_kimodo_npz
from kimodo.skeleton.registry import build_skeleton

from engine import arrays, timed
import motion_child
import motion_credits
import motion_origin
from motion_quality import ANALYSIS_MAX_FRAMES
from plugin import read, save, source

FPS = 30
MAX_FRAMES = 3600
HAND_FADE = 12                                # frames in which an imported hand comes to its place and leaves it
SMPL_NAMES = ("Hips LeftLeg RightLeg Spine1 LeftShin RightShin Spine2 LeftFoot RightFoot Chest "
              "LeftToeBase RightToeBase Neck1 LeftShoulder RightShoulder Head LeftArm RightArm "
              "LeftForeArm RightForeArm LeftHand RightHand").split()


@lru_cache(maxsize=4)
def skeleton(n):
    if n not in (22, 30, 34, 77):
        raise ValueError("Expected SMPL-X 22, SOMA 30/77, or G1 34")
    return build_skeleton(n)


def rotation_delta(a, b, *, continuous=False):
    """Relative rotation vectors on an optional continuous branch across the seam."""
    relative = a.swapaxes(-1, -2) @ b
    delta = Rotation.from_matrix(relative.reshape(-1, 3, 3))
    axis = delta.as_rotvec().reshape(*a.shape[:-2], 3)
    if continuous:
        # Pick the equivalent rotation vector nearest to the previous sample, even
        # through pi and full turns. At identity the previous axis supplies the limit.
        for j in range(1, len(axis)):
            current, prev = axis[j], axis[j-1]
            direction = np.where(np.linalg.norm(current, axis=1, keepdims=True) > 1e-7, current, prev)
            direction = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
            turns = np.rint(np.sum((prev-current)*direction, axis=1, keepdims=True)/(2*np.pi))
            current += direction * (2*np.pi*turns)
    return axis


def mix(a, b, weight, *, continuous=False):
    axis = rotation_delta(a, b, continuous=continuous)
    return a @ Rotation.from_rotvec((axis * weight).reshape(-1, 3)).as_matrix().reshape(a.shape)


# Engines up to 2.2 dropped the end of many clips of more than 60 frames per second. What they made on such a clip is one frame shorter, and still right.
_SHORT_ENDS = ContextVar("short_ends", default=False)


@contextmanager
def short_ends():
    """Clips as the engines up to 2.2 read them, in this thread only."""
    token = _SHORT_ENDS.set(True)
    try:
        yield
    finally:
        _SHORT_ENDS.reset(token)


def source_times(intervals, count, rate, speed):
    """One clock for the body and its companions. Keep the old arithmetic on an exact grid."""
    if speed != 1 and (count-1)*(rate*speed)/FPS != intervals:
        return np.linspace(0., intervals, count)
    return np.minimum(np.arange(count)*(rate*speed)/FPS, intervals)


def adjusted_step(clip):
    """Source frames per output interval when the requested speed misses the endpoint."""
    speed = clip.get("speed", 1)
    if speed != 1:
        intervals = (clip["endFrame"]-clip["startFrame"]-1)*clip.get("repeat", 1)
        steps = clip["frames"]-1
        if steps*(clip["sourceFps"]*speed)/FPS != intervals:
            return intervals/steps


def resample(r, p, rate, speed=1, *, saved_length=False):
    """Samples at 30 fps. speed above 1 makes the clip shorter: its last frame is still its last frame."""
    if rate == FPS and speed == 1:
        return r, p
    count = round(len(p) * FPS / rate)
    if speed != 1:
        count = round((count-1) / speed) + 1
    if not _SHORT_ENDS.get():
        # Every moment of the result that the clip still has. Rounding alone left the last one out of 61 frames at 60.
        count = max(count, math.floor((len(p)-1) * FPS / (rate*speed) + 1e-6) + 1)
        if speed != 1 and not saved_length:
            # There are N-1 intervals. Some short clips only fit the old frame limits.
            wanted = round((len(p)-1)*FPS/(rate*speed))+1
            if 3 <= wanted <= MAX_FRAMES or not 3 <= count <= MAX_FRAMES:
                count = wanted
    if not 3 <= count <= MAX_FRAMES:
        raise ValueError("Clip outside 3..3600 frames after resampling and speed. Change speed or select other frames.")
    t = source_times(len(p)-1, count, rate, speed)
    i = t.astype(int)
    j = np.minimum(i + 1, len(p) - 1)
    w = (t - i)[:, None]
    return mix(r[i], r[j], w[:, None]), p[i] + (p[j] - p[i]) * w


def normalized(v):
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.min(norms) < 1e-7:
        raise ValueError("Degenerate body direction")
    return v / norms


def basis(left, up):
    x = normalized(left)
    z = normalized(np.cross(x, up))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def fit_reference(clip):
    """Estimate a body pose from the legacy 15 points. Unobserved detail stays at rest."""
    from ruyi_motion_reference.reference import NAMES
    xyz = np.asarray(clip["positions"], dtype=float)
    if (clip.get("schema") != "ruyi.motion.v1" or clip["joints"] != NAMES
            or xyz.ndim != 3 or xyz.shape[1:] != (15, 3) or not 3 <= len(xyz) <= MAX_FRAMES
            or not np.isfinite(xyz).all() or np.max(abs(xyz)) > 100):
        raise ValueError("Invalid motion.json")
    xyz = xyz[..., [0, 2, 1]]
    xyz[..., 2] *= -1
    sk = skeleton(77)
    rest = sk.neutral_joints.numpy()
    r = np.tile(sk.relaxed_hands_rest_pose.numpy(), (len(xyz), 1, 1, 1)).astype(float)
    up = xyz[:, 1] - xyz[:, 0]
    pelvis = basis(xyz[:, 9] - xyz[:, 12], up)
    chest = basis(xyz[:, 3] - xyz[:, 6], up)
    r[:, 0] = pelvis
    delta = Rotation.from_matrix(pelvis.transpose(0, 2, 1) @ chest)
    r[:, 1:4] = Rotation.from_rotvec(delta.as_rotvec() / 3).as_matrix()[:, None]
    # Minimum swing in the moving parent's frame. A single video cannot determine axial roll.
    def aim(j, child, direction, parent):
        a = normalized(rest[child] - rest[j])
        b = normalized((parent.transpose(0, 2, 1) @ direction[..., None])[..., 0])
        cross = np.cross(a, b)
        angle = np.arccos(np.clip(b @ a, -1, 1))
        axis = np.cross(a, np.eye(3)[np.argmin(abs(a))])
        cross[np.linalg.norm(cross, axis=1) < 1e-7] = axis
        r[:, j] = Rotation.from_rotvec(normalized(cross) * angle[:, None]).as_matrix()
        return parent @ r[:, j]
    aim(4, 6, xyz[:, 2] - xyz[:, 1], chest)
    for bone, point, parent in [(12, 3, chest), (40, 6, chest), (67, 9, pelvis), (72, 12, pelvis)]:
        upper = aim(bone, bone + 1, xyz[:, point + 1] - xyz[:, point], parent)
        lower = aim(bone + 1, bone + 2, xyz[:, point + 2] - xyz[:, point + 1], upper)
        if point >= 9:
            r[:, bone + 2] = lower.transpose(0, 2, 1) @ pelvis
    height = np.median(np.linalg.norm(xyz[:, 9] - xyz[:, 10], axis=1)
                       + np.linalg.norm(xyz[:, 10] - xyz[:, 11], axis=1))
    p = xyz[:, 0] * (.85 / max(height, .1))
    p[:, 1] += .075
    return r, p


ROOT_DROPPED = "Multi-clip, loop, time map or root edit. UE travel will be derived from the edited pelvis."


class AnalysisLengthError(ValueError):
    """A full candidate exceeds the read-only frame budget."""

    def __init__(self, frames, joints, rate):
        self.frames, self.joints, self.rate = frames, joints, rate
        self.metric = "framesMax"
        super().__init__(f"{frames} frames exceed the analysis limit of {ANALYSIS_MAX_FRAMES}. Supply a shorter motion.")


def load_clip(spec, *, retain_rate=False, native=None, saved_length=False, analysis=False, selection=None):
    retain_rate = retain_rate or analysis
    path = source(spec["source"], {".npz", ".json"})
    if path.suffix.lower() == ".json":
        clip = read(path)
        r, p = fit_reference(clip)
        rate = float(clip["fps"])
        kind = "estimated-15"
    else:
        data = arrays(path)
        if not {"local_rot_mats", "root_positions"} <= data.keys():
            raise ValueError("Convert to Kimodo NPZ with kimodo_convert first")
        r, p = data["local_rot_mats"], data["root_positions"]
        if (r.ndim != 4 or r.shape[2:] != (3, 3) or r.shape[1] not in (22, 30, 34, 77)
                or p.shape != (len(r), 3) or r.dtype.kind != "f" or p.dtype.kind != "f"):
            raise ValueError("Invalid rotation or root shape")
        rate = spec.get("sourceFps", FPS)
        kind = skeleton(r.shape[1]).name
    start, end = spec.get("startFrame", 0), spec.get("endFrame", len(p))
    if not 1 <= rate <= 240:
        raise ValueError(f"{spec['source']}: sourceFps is a number from 1 to 240.")
    maximum = ANALYSIS_MAX_FRAMES if analysis else MAX_FRAMES
    if analysis and start == 0 and end == len(p) and end > maximum:
        raise AnalysisLengthError(end, r.shape[1], rate)
    if not 0 <= start < end <= len(p) or not 3 <= end-start <= maximum:
        raise ValueError(f"{spec['source']} has {len(p)} frames. startFrame {start} and endFrame {end} do not choose 3 to {maximum} of them. "
                         f"Frames count from 0 and endFrame is not included, so the whole clip is 0 to {len(p)}.")
    if selection is not None:
        selection.update(sourceFrames=len(p), sourceFps=rate, startFrame=start, endFrame=end)
    r, p = r[start:end].astype(float), p[start:end].astype(float)
    bad_root = ~np.isfinite(p) | (abs(p) > 1e4)
    if bad_root.any():
        frame, axis = np.unravel_index(bad_root.argmax(), bad_root.shape)
        raise ValueError(f"root_positions[{start+frame}][{axis}] is {p[frame, axis]}. Use finite metres from -10000 to 10000.")
    with np.errstate(invalid="ignore", over="ignore"):
        error = np.max(abs(r.swapaxes(-1, -2) @ r - np.eye(3)), axis=(-2, -1))
        det = np.linalg.det(r)
    bad = ~np.isfinite(error) | (error > .002) | (det < .998)
    if bad.any():
        frame, joint = np.unravel_index(bad.argmax(), bad.shape)
        raise ValueError(f"local_rot_mats at source frame {start+frame}, joint {joint} has orthogonality error "
                         f"{error[frame, joint]:.6g} and determinant {det[frame, joint]:.6g}. "
                         "Supply a proper 3x3 rotation matrix with R^T R = I and determinant +1.")
    repeat = spec.get("repeat", 1)
    if repeat != 1:
        r, p = cycles(r, p, repeat, spec["source"])
    speed = spec.get("speed", 1)
    if type(speed) not in (int, float) or not .25 <= speed <= 4:
        raise ValueError("speed is a number from 0.25 to 4. 1 is the original speed, 1.2 is 20 % faster.")
    if not retain_rate:
        r, p = resample(r, p, rate, speed, saved_length=saved_length)
        if native is not None and path.suffix.lower() == ".npz" and "ue_root_xy_yaw" in data:
            t = source_times((end-start-1)*repeat, len(p), rate, speed)
            for key, columns in (("ue_root_xy_yaw", 3), ("ue_pelvis_xyz", 3), ("ue_elbow_roll", 2)):
                if key not in data:
                    continue
                track = data[key]
                if (track.shape != (len(data["root_positions"]), columns) or track.dtype.kind != "f"
                        or not np.isfinite(track).all() or np.max(abs(track)) > 1e5):
                    raise ValueError("Invalid UE planar root track" if key == "ue_root_xy_yaw" else f"Invalid track {key}")
                selected = track[start:end].astype(float)
                if key == "ue_root_xy_yaw":
                    selected -= selected[0]
                native[key] = np.column_stack([np.interp(t, np.arange(len(col)), col) for col in selected.T])
    clip = dict(source=spec["source"], input=kind, sourceFps=rate, startFrame=start,
                endFrame=end, frames=len(p), **({"speed": speed} if speed != 1 else {}), **({"repeat": repeat} if repeat != 1 else {}))
    if not retain_rate and (step := adjusted_step(clip)) is not None:
        clip["sourceStep"] = step
    return r, p, clip


def closure(r, p):
    """Degrees of the joint and metres of height that part the last pose from the first."""
    return float(np.degrees(np.linalg.norm(rotation_delta(r[:1], r[-1:]), axis=-1)).max()), abs(float(p[-1, 1]-p[0, 1]))


def cycles(r, p, repeat, name):
    """A closed loop played several times. Each round starts exactly where the last one ended, so nothing drifts or fades."""
    if type(repeat) is not int or not 2 <= repeat <= 20:
        raise ValueError("repeat is a whole number from 2 to 20: how often this closed loop plays.")
    gap, height = closure(r, p)
    if gap > 1. or height > .01:
        raise ValueError(f"repeat plays a closed loop several times, but in {name} the last chosen frame is not the pose of the first "
                         f"({gap:.0f} degrees and {height*100:.0f} cm of height apart). Make a loop with motion_loop first and repeat all of it.")
    n = len(p)-1
    if n*repeat+1 > MAX_FRAMES:
        raise ValueError(f"{repeat} rounds of {n} frames are more than {MAX_FRAMES} frames.")
    travel = (p[-1]-p[0])*[1., 0., 1.]
    root = np.concatenate([p[:n]+k*travel for k in range(repeat)]+[p[:1]+repeat*travel])
    return np.concatenate([r[:n]]*repeat+[r[:1]]), root


def promote(r):
    if r.shape[1] == 77:
        return r
    sk = skeleton(77)
    dst = np.tile(sk.relaxed_hands_rest_pose.numpy(), (len(r), 1, 1, 1)).astype(float)
    names = SMPL_NAMES if r.shape[1] == 22 else skeleton(30).bone_order_names
    dst[:, [sk.bone_order_names.index(n) for n in names]] = r
    if r.shape[1] == 22:
        # Match limb directions in component space despite different bind poses.
        src = skeleton(22)
        src_rest, dst_rest = src.neutral_joints.numpy(), sk.neutral_joints.numpy()
        global_rot = src.fk(torch.tensor(r, dtype=torch.float32), torch.zeros(len(r), 3))[0].numpy()
        for side in ("Left", "Right"):
            for chain in (("Leg", "Shin", "Foot", "ToeBase"), ("Arm", "ForeArm", "Hand")):
                parent = global_rot[:, int(src.joint_parents[names.index(side+chain[0])])]
                for name, child in zip(chain, chain[1:]):
                    i, k = names.index(side+name), sk.bone_order_names.index(side+name)
                    a = normalized(dst_rest[sk.bone_order_names.index(side+child)] - dst_rest[k])
                    b = normalized(src_rest[names.index(side+child)] - src_rest[i])
                    correction = Rotation.from_quat([*np.cross(a, b), 1+np.dot(a, b)]).as_matrix()
                    target = global_rot[:, i] @ correction
                    dst[:, k] = parent.swapaxes(-1, -2) @ target
                    parent = target
    return dst


def fk(r, p):
    s = skeleton(r.shape[1])
    # Apply the world translation in double precision so far-away origins don't
    # change the hip direction used for alignment.
    return s.fk(torch.as_tensor(r, dtype=torch.float32), torch.zeros(len(r), 3))[1].numpy() + p[:, None, :]


def stitch(a, b, overlap, align=True, stabilize=True, *, phase_search=0, ground=0.):
    r, p = a
    v, q = b
    if not 3 <= overlap < min(len(p), len(q)):
        raise OtherLength("blendFrames must be >=3 and shorter than either clip")
    s = skeleton(r.shape[1])
    x = fk(r[-overlap:], p[-overlap:])
    y = fk(v[:overlap], q[:overlap])
    mid = overlap // 2
    def heading(j):
        right, left = s.hip_joint_idx
        d = j[mid, right] - j[mid, left]
        return np.arctan2(d[2], -d[0])
    def way(path, at):
        """Direction of travel over .4 s around a frame. None for a body that stays about where it is."""
        half = min(6, (len(path)-1)//2)
        at = max(half, min(at, len(path)-1-half))
        d = path[at+half]-path[at-half]
        return np.arctan2(d[0], d[2]) if np.hypot(d[0], d[2])*FPS > .4*2*half else None
    angle, aligned = 0., "nothing"
    if align:
        angle, aligned = heading(x) - heading(y), "body"
        ways = way(p, len(p)-overlap+mid), way(q, mid)
        if None not in ways:
            # Hips sway with every step. The path tells better, unless one clip goes ahead and the other sideways or back.
            travel = ways[0]-ways[1]
            if abs(np.arctan2(np.sin(travel-angle), np.cos(travel-angle))) < np.radians(40.):
                angle, aligned = travel, "travel"
    rot = Rotation.from_rotvec([0., angle, 0.]).as_matrix()
    v = v.copy()
    v[:, 0] = rot @ v[:, 0]
    q = q @ rot.T
    # Match the middle of both overlapping trajectories without flattening jumps.
    q[:, [0, 2]] += (p[mid-overlap] - q[mid])[[0, 2]]
    feet = [s.bone_order_names.index(n) for n in s.foot_joint_names]
    y = fk(v[:overlap], q[:overlap])[:, feet]
    x = x[:, feet]
    phase = None
    if phase_search:
        from motion_edit import transition
        w, phase = transition(r[-overlap:], p[-overlap:], v[:overlap], q[:overlap], x, y, phase_search, ground)
    else:
        t = np.linspace(0, 1, overlap)
        w = (t*t*(3-2*t))[:, None]
    if phase and phase["frames"] != overlap:
        # Unwrap only the active fade, so a turn before the fade cannot force an extra rotation.
        start, stop = phase["offset"], phase["offset"]+phase["frames"]
        blended = r[-overlap:].copy()
        active = slice(start, stop)
        blended[active] = mix(blended[active], v[active], w[active, None], continuous=True)
        blended[stop-1:] = v[stop-1:overlap]
    else:
        blended = mix(r[-overlap:], v[:overlap], w[:, None], continuous=True)
    root = p[-overlap:] * (1-w) + q[:overlap] * w
    pos = fk(blended, root)[:, feet]
    # Fit a bounded horizontal correction to planted contacts. Preserve endpoint velocities.
    def planted(f):
        speed = np.linalg.norm(np.gradient(f, axis=0), axis=-1) * FPS
        return np.clip(1-speed/.25, 0, 1) * np.clip((ground+.16-f[..., 1])/.08, 0, 1)
    ca, cb = planted(x)*(1-w), planted(y)*w
    displacement = ((x-pos)*ca[..., None] + (y-pos)*cb[..., None]).sum(1)
    correction = displacement / np.maximum((ca+cb).sum(1, keepdims=True), 1.)
    correction[:, 1] = 0
    correction *= np.minimum(1., .08 / np.maximum(np.linalg.norm(correction, axis=1, keepdims=True), 1e-7))
    correction = (np.pad(correction, ((1, 1), (0, 0)))[:-2] + 2*correction
                  + np.pad(correction, ((1, 1), (0, 0)))[2:]) * (w*(1-w))
    if stabilize:
        root += correction
    def horizontal_peak(path):
        return float(np.linalg.norm(np.diff(path[:, [0, 2]], n=2, axis=0), axis=1).max()*FPS**2)
    feet_report = None
    if stabilize and r.shape[1] != 34:
        (blended, root), q, feet_report = _keep_feet((r, p), (v, q), (blended, root), w, s)
        if feet_report and feet_report["method"] == "stepped":
            correction = np.zeros_like(root)
    seam = dict(startFrame=len(r)-overlap, frames=overlap, headingDeltaDegrees=round(float(
        np.degrees(np.arctan2(np.sin(angle), np.cos(angle)))), 3), headingAlignedBy=aligned,
        sourceHorizontalAcceleration=max(horizontal_peak(p[-overlap-1:]), horizontal_peak(q[:overlap+1])),
        maxRootStepMetres=float(np.linalg.norm(np.diff(root, axis=0), axis=1).max()),
        contactCorrectionMetres=float(np.linalg.norm(correction, axis=1).max()) if stabilize else 0.)
    if feet_report:
        for row in feet_report["slides"]+feet_report.get("slidesBefore", []):
            row["startFrame"] += seam["startFrame"]
            row["endFrame"] += seam["startFrame"]
        seam["feet"] = feet_report
    if phase:
        phase["startFrame"] = seam["startFrame"] + phase.pop("offset")
        phase["endExclusive"] = phase["startFrame"] + phase.pop("frames")
        seam["phase"] = phase
    return (np.concatenate((r[:-overlap], blended, v[overlap:])),
            np.concatenate((p[:-overlap], root, q[overlap:]))), seam


def _keep_feet(outgoing, incoming, plain, w, s):
    """Replace a plain fade that drags a standing foot. Fades without a drag stay exactly as they were."""
    from motion_join import drags, feet_first, lowest, stances
    (r, p), (v, q), (blended, root) = outgoing, incoming, plain
    n, names = len(blended), s.bone_order_names
    ids = [[names.index(i) for i in group[:2]] for group in (s.left_foot_joint_names, s.right_foot_joint_names)]
    edge = min(12, len(r)-n, len(v)-n)
    def feet(a, b):
        return fk(a, b)[:, ids]
    x, y = feet(r[-n-edge:], p[-n-edge:]), feet(v[:n+edge], q[:n+edge])
    rests, low = stances(np.concatenate((x, y))), lowest(np.concatenate((x, y)))
    if any(rest is None for rest in rests):
        return plain, q, None

    def dragged(middle, after, *, editing=False):
        path = np.concatenate((x[:edge], middle, after))
        found = []
        for side, name in enumerate(("left", "right")):
            rest = rests[side]
            rows = drags(path[:, side], rest, low, editing=editing)
            if not rows:
                continue
            # Compare the join and both sources with the same measurement.
            own = [(a-edge, b-edge) for a, b, _ in drags(x[:, side], rest, low, editing=editing)]
            own += [(a, b) for a, b, _ in drags(y[:, side], rest, low, editing=editing)]
            for a, b, way in rows:
                a, b = a-edge, b-edge
                if b > 0 and a < n-1:
                    source = any(c <= a+1 and d >= b-1 for c, d in own)
                    found.append(dict(foot=name, startFrame=a, endFrame=b, metres=round(way, 4), inSource=source))
        return found

    def cost(middle, after):
        return sum(row["metres"] for row in dragged(middle, after, editing=True) if not row["inSource"])

    fade = feet(blended, root)
    before = dragged(fade, y[n:])
    initial = cost(fade, y[n:])
    if not initial:
        return plain, q, dict(method="fade", slides=before)
    found = feet_first(r[-n:], p[-n:], v[:n], q[:n], w, x[-n:], y[:n], s, rests, blended)
    if found:
        out, place, shift, details = found
        step = feet(out, place)
        if cost(step, y[n:]+shift) < .5*initial and details["maxMissMetres"] < .03:
            prior = [{k: v for k, v in row.items() if k != "inSource"} for row in before if not row["inSource"]]
            return (out, place), q+shift, dict(method="stepped", slides=dragged(step, y[n:]+shift),
                                               slidesBefore=prior, **details)
    return plain, q, dict(method="fade", slides=before)


def derive(r, p, sk, ground, dtype):
    """Every Kimodo channel of an edited clip, with contacts relative to its ground plane."""
    from motion_quality import pose_tracks
    # Kimodo's smoothing matrix is singular with fewer than five samples.
    frames = len(r)
    if frames < 5:
        r = np.concatenate((r, np.repeat(r[-1:], 5-frames, axis=0)))
        p = np.concatenate((p, np.repeat(p[-1:], 5-frames, axis=0)))
    motion = complete_motion_dict(torch.tensor(r, dtype=dtype), torch.tensor(p, dtype=dtype), sk, FPS)
    motion = {key: value[:frames] for key, value in motion.items()}
    if not all(torch.isfinite(x).all() for x in motion.values()):
        raise ValueError("Invalid derived channels")
    if frames < 5 or ground is not None and ground != 0:
        # Keep the reported reference plane and exclude the temporary smoothing padding.
        contact = pose_tracks(motion["local_rot_mats"].numpy(), motion["root_positions"].numpy(),
                              sk, FPS, ground)["foot_contacts"]
        motion["foot_contacts"] = torch.as_tensor(contact, dtype=motion["foot_contacts"].dtype)
    return motion


def export(job, motion, sk, report, progress, *, unreal, blender):
    """Write the report and the optional engine companions next to motion.npz."""
    with timed(progress, "exportMs"):
        if "ue_root_xy_yaw" in motion and report["rootMotion"] == "travel":
            x, y, turn = motion["ue_root_xy_yaw"][-1].tolist()
            report["ueRoot"] = dict(deltaXYMetres=[x, y], yawRadians=turn, frames=report["frames"])
        if owed := motion_credits.now():
            report["credits"] = owed
        save(job / "edit.json", report)
        if unreal:
            progress("preparing UE animation")
            packet(job, motion, sk, report)
        if blender:
            progress("baking full skeleton in Blender")
            save(job / "skeleton.json", dict(names=sk.bone_order_names, parents=sk.joint_parents.tolist(),
                                             rest=sk.neutral_joints.tolist(), fps=FPS))
            motion_child.run([sys.executable, "-I", "-X", "utf8", Path(__file__).with_name("bake.py")],
                             cwd=job, timeout=600, progress=progress)
            proof = job / "export-readback.json"
            report["exportReadback"] = read(proof)
            save(job / "edit.json", report)
            proof.unlink()


class OtherLength(ValueError):
    """The frame count does not fit the requested edit."""


def compose(job, args, progress):
    try:
        return _compose(job, args, progress)
    except OtherLength:
        if any(clip.get("speed", 1) != 1 for clip in args["clips"]):
            with suppress(OtherLength):
                return _compose(job, args, progress, saved_length=True)
        if "expectedFrames" not in args:
            raise
        # Somebody may have written down the length that an engine up to 2.2 gave.
        with short_ends(), suppress(OtherLength):
            return _compose(job, args, progress)
        raise


def _compose(job, args, progress, *, saved_length=False):
    from motion_edit import close_cycle, cycle_window, fit_targets, repair_metrics, repair_motion
    from motion_join import remeasure
    from motion_quality import cycle_evidence, evidence, leap_warning, motion_profile, pose_tracks, target_evidence
    edits, seams, warnings, gaits = [], [], [], []
    if saved_length:
        warnings.append("Kept the saved frame count to fit this edit. 变速后沿用原帧数，以保留剪辑。")
    if _SHORT_ENDS.get():
        warnings.append("expectedFrames names the length that engines up to 2.2 gave, so the last frame of a clip of more than 30 frames per second is left out as they did. "
                        "Without expectedFrames, or with the new length, the clip keeps its end.")
    native, rounds = {}, False
    for i, spec in enumerate(args["clips"]):
        progress(f"reading clip {i+1}")
        v, q, meta = load_clip(spec, native=native, saved_length=saved_length)
        edits.append(meta)
        gaits.append(gait(v, q))
        if "endFrame" in spec and meta["endFrame"]-meta["startFrame"] <= 10 and "repeat" not in spec:
            warnings.append(f"Clip {i+1} takes only {meta['endFrame']-meta['startFrame']} frames of its source. startFrame and endFrame are "
                            f"frames, not seconds: one second is {meta['sourceFps']:g}.")
        if i == 0:
            r, p = v, q
            continue
        if r.shape[1] != v.shape[1]:
            if 34 in (r.shape[1], v.shape[1]):
                raise ValueError("G1 cannot be mixed with human skeletons")
            r, v = promote(r), promote(v)
        default = max(3, min(12, len(q)//2, edits[-2]["frames"]//2))
        overlap = spec.get("blendFrames", args.get("blendFrames", default))
        if seams and overlap + seams[-1]["frames"] > edits[-2]["frames"]:
            raise OtherLength("Incoming and outgoing blends overlap. Reduce blendFrames.")
        if all(edits[-2][key] == meta[key] for key in ("source", "startFrame", "endFrame")) and closure(v, q)[0] < 1. and not rounds:
            rounds = True
            warnings.append(f"Clip {i+1} plays the closed loop of clip {i} again through a fade, which costs frames and lets it drift. One clip with repeat plays the rounds exactly.")
        if len(p) + len(q) - overlap > MAX_FRAMES:
            raise OtherLength("Maximum length is 3600 output frames")
        (r, p), seam = stitch((r, p), (v, q), overlap, args.get("alignHeading", True),
                              args.get("stabilizeFeet", True), phase_search=args.get("phaseSearchFrames", 0),
                              ground=args.get("groundMetres", 0.))
        seams.append(seam)
        if abs(turned := seam["headingDeltaDegrees"]) > 5.:
            warnings.append(f"Clip {i+1} was turned by {turned:.0f} degrees about the vertical, to go on in the direction of the clip "
                            "before it. alignHeading=false keeps the direction it has.")
    spot, away = ([i+1 for i, kind in enumerate(gaits) if kind == which] for which in ("spot", "travels"))
    if spot and away:
        warnings.append(f"Clips that walk on the spot ({', '.join(map(str, spot))}) are joined with clips that travel ({', '.join(map(str, away))}), counted from 1. "
                        "The body stops or starts dead where they meet. Take versions that all travel, or make the others stay in place too "
                        "with motion_loop and loopMode inPlace.")
    before_edit = p.copy() if native else None
    sk = skeleton(r.shape[1])
    ground = args.get("groundMetres")
    time_map = None
    if "timeMap" in args:
        from motion_time_map import apply, curve
        from motion_quality import estimated_source
        if estimated_source(edits[0]["source"]):
            raise ValueError("Use a native motion NPZ for timeMap")
        progress("checking local timing, support and motion peaks against the source")
        r, p, time_map = apply(r, p, sk, args)
        if time_map["status"] == "reverted":
            warnings.append(reverted(time_map))
    mode = args.get("loopMode")
    automatic = args.get("repair", False)
    lock_feet = args.get("lockFeet", False)
    repair_seams = args.get("repairSeams", False)
    editing = automatic or lock_feet or repair_seams
    targets = args.get("targets", [])
    repair = None
    loop = None
    if mode:
        progress("checking cyclic pose and velocity")
        search = args.get("searchFrames", 0)
        if search and (len(edits) != 1 or edits[0]["sourceFps"] != FPS or "speed" in edits[0]):
            raise ValueError("searchFrames needs one native 30 fps clip at speed 1. Search first, then retime the result with speed.")
        if len(r) < 2 * args.get("loopBlendFrames", 3):
            raise OtherLength("Loop too short for two disjoint boundary fades")
        begin, stop, selected = cycle_window(r, p, sk, FPS, search, args.get("expectedFrames"), ground,
                                             2 * args.get("loopBlendFrames", 3))
        if selected:
            edits[0]["requestedRange"] = dict(source=edits[0]["source"], sourceFps=FPS,
                                               sourceStart=edits[0]["startFrame"], sourceEnd=edits[0]["endFrame"])
            edits[0].update(startFrame=edits[0]["startFrame"]+begin, endFrame=edits[0]["startFrame"]+stop,
                            frames=stop-begin)
            r, p = r[begin:stop], p[begin:stop]
        blend = args.get("loopBlendFrames", min(12, len(r)//2))
        away = (p[-1]-p[0])*[1., 0., 1.] if mode == "inPlace" else None
        loop = dict(search=selected, blendFrames=blend, periodFrames=len(r)-1, terminalClosureKey=True,
                    before=cycle_evidence(pose_tracks(r, p, sk, FPS, ground), sk, FPS, mode))
        r, p = close_cycle(r, p, "travel" if editing else mode, blend)
    if "expectedFrames" in args and args["expectedFrames"] != len(r):
        raise OtherLength(f"Expected {args['expectedFrames']} frames after blending, got {len(r)}")
    if editing:
        progress("checking bounded repairs against the original support intervals")
        r, p, repair, support = repair_motion(r, p, sk, ground=ground, automatic=automatic,
                                              lock_feet=lock_feet, blend=blend if mode else None,
                                              seams=seams if repair_seams else (), targets=targets,
                                              scene=args.get("scene", ()) if args.get("repairScene") else ())
        # Check support in the travelling frame. A stationary loop intentionally
        # moves its stance feet relative to world space.
        ramp = np.zeros_like(p)
        if mode == "inPlace":
            ramp = np.linspace(0., 1., len(r))[:, None]*(p[-1]-p[0])
            p = p-ramp
            p[-1] = p[0]
    if targets:
        progress("solving wrist and ankle targets")
        r, original = fit_targets(pose_tracks(r, p, sk, FPS, ground), sk, targets)
        if mode:
            # Endpoint constraints can compete with closure. Keep closure, check actual errors below.
            r, p = close_cycle(r, p, mode, blend)
    scene_repair = None
    if args.get("repairScene"):
        from motion_scene import repair_scene
        progress("checking bounded scene corrections")
        r, scene_repair = repair_scene(r, p, sk, args, support=support if lock_feet else None)
    joint_repair = None
    estimated = False
    if "biomechanics" in args or "craft" in args:
        from motion_quality import estimated_source
        estimated = any(estimated_source(clip["source"]) for clip in edits)
    if args.get("repairBiomechanics"):
        from motion_biomechanics import repair_angles
        progress("checking bounded local joint corrections")
        r, joint_repair = repair_angles(r, p, sk, args, support=support if lock_feet else None, estimated=estimated)
    unreal = args.get("unreal", r.shape[1] != 34)
    if unreal and r.shape[1] == 34:
        raise ValueError("G1 is not a UE humanoid. Use unreal=false.")
    progress("rebuilding joint and contact tracks")
    frames = len(r)
    motion = derive(r, p, sk, ground, torch.float64 if time_map is not None and r.dtype == np.float64 else torch.float32)
    if native:
        if len(edits) == 1 and not (time_map or mode or "repeat" in edits[0]) and np.array_equal(p, before_edit):
            motion.update({key: torch.from_numpy(track) for key, track in native.items()})
        else:
            warnings.append(ROOT_DROPPED)
    with timed(progress, "exportMs"):
        save_kimodo_npz(str(job / "motion.npz"), motion)
    values = {key: value.numpy() for key, value in motion.items()}
    things = None
    origins = [motion_origin.of(clip["source"]) for clip in edits]
    scales = []
    for i, origin in enumerate(origins):
        try:
            scales.append(origin.scale() if origin else 1.)
        except InterruptedError:
            raise
        except (OSError, ValueError, LookupError, TypeError, AttributeError):
            scales.append(1.)
            if not origin.file:  # carry reports damaged object files.
                warnings.append(f"Cannot read characterScale for clip {i+1}. Using 1. 第 {i+1} 段的角色比例无法读取，按 1 处理。")
    if any(size != scales[0] for size in scales):
        warnings.append(f"The clips have different sizes. Using characterScale {scales[0]:g} from clip 1. 角色大小不同，沿用第一段的比例 {scales[0]:g}。")
    if any(origin and origin.surrounded() for origin in origins):
        from compose_objects import carry
        when = curve(args["timeMap"], frames)[0] if time_map and time_map["status"] == "applied" else None
        things = carry(edits, seams, values, sk, warnings, job, when, size=scales[0])
    import motion_carry
    beside = motion_carry.along(job, edits, seams, values, sk, warnings, size=scales[0], blend=blend if mode else None, away=away if mode else None,
                                when=curve(args["timeMap"], frames)[0] if time_map and time_map["status"] == "applied" else None)
    # Edit operations may change a seam after stitch(). Report the actual saved motion,
    # using the same sample window and precision as the checked HyperLink receipt.
    for seam in seams:
        a = seam["startFrame"]
        interval = values["root_positions"][a:a+seam["frames"]].astype(float)
        peak = float(np.linalg.norm(np.diff(interval, axis=0), axis=1).max())
        if abs(peak-seam["maxRootStepMetres"]) > 1e-6:
            seam["preEditMaxRootStepMetres"] = seam["maxRootStepMetres"]
        seam["maxRootStepMetres"] = peak
        if "feet" in seam:
            seam["feet"] = remeasure(seam["feet"], values, sk, a, a+seam["frames"])
    warnings.extend(jerks(values["local_rot_mats"], seams, sk))
    warnings.extend(rough(values, seams, args))
    if mode != "inPlace":
        warnings.extend(slid(values, sk, seams, ground, repair))
    warnings.extend(leap_warning(values["root_positions"], FPS, "Look at the source clips and at the joins there."))
    report = dict(skeleton=sk.name, joints=r.shape[1], fps=FPS, frames=frames, clips=edits, seams=seams,
                  rootMotion=args.get("rootMotion", "pelvis" if mode == "inPlace" else "travel"), unreal=unreal,
                  metrics=evidence(values, sk, ground=ground), profile=motion_profile(values, sk, FPS))
    if scales[0] != 1.:
        report["characterScale"] = scales[0]
    hands = carried_hands(args, edits, seams, frames, time_map)
    for clip in edits:
        clip.pop("sourceStep", None)  # Internal timing, recoverable from the reported frame ranges.
    if r.shape[1] == 77:
        # A hand on the own body belongs there on a character with other proportions too, though nobody asked for it.
        import motion_surface
        hands += motion_surface.resting(*(values[key].astype(float) for key in ("global_rot_mats", "posed_joints")), hands, bool(loop))
    if hands:
        report["hands"] = hands
    report.update(beside)
    if time_map is not None:
        report["timeMap"] = time_map
    if warnings:
        report["warnings"] = warnings
    if things:
        report["objects"] = things
    elif (job / "objects.json").is_file():
        report["solids"] = True
    if loop:
        loop["after"] = cycle_evidence(values, sk, FPS, mode)
        if mode == "inPlace":
            # The path of the profile adds up every sway. This says how far the body leaves its place at all.
            loop["swayMetres"] = float(np.linalg.norm(np.ptp(values["root_positions"][:, [0, 2]], axis=0)))
            if loop["swayMetres"] > .15:
                report.setdefault("warnings", warnings).append(
                    f"The loop ends where it starts, but the body moves up to {loop['swayMetres']:.2f} m to and fro in between, "
                    "because the source does not travel at an even pace. Choose a steadier window.")
        report["loop"] = loop
    if targets:
        report["targets"] = target_evidence(values, sk, targets)
        for row, initial in zip(report["targets"], original):
            row.update(beforeMetres=initial["errorMetres"], reachClamped=initial["reachClamped"])
    if repair:
        # Include the final quantized result and any explicit target overrides.
        delivered = pose_tracks(values["local_rot_mats"], values["root_positions"]+ramp, sk, FPS, ground)
        repair["delivered"] = repair_metrics(delivered, sk, support, ground)
        repair["removedTravelMetres"] = ramp[-1].tolist()
        report["repair"] = repair
    if any(key in args for key in ("scene", "space", "biomechanics", "craft")):
        # Read back FK in the output coordinate system, including in-place loops.
        delivered = pose_tracks(values["local_rot_mats"], values["root_positions"], sk, FPS, ground)
        if "scene" in args:
            from motion_scene import measure
            report["scene"] = measure(delivered, sk, args["scene"], repair=scene_repair)
        if "space" in args:
            import motion_space
            report["space"] = motion_space.measure(delivered, sk, args["space"])
        accents = ()
        if "craft" in args:
            import motion_craft
            report["craft"] = motion_craft.review(delivered, sk, FPS, args["craft"], ground=ground, scene=args.get("scene"),
                                                  seams=seams, mode=mode, estimated=estimated)
            accents = motion_craft.accents(report["craft"])
        if "biomechanics" in args:
            import motion_biomechanics as bio
            report["biomechanics"] = bio.evaluate(delivered, sk, FPS, args["biomechanics"],
                                                   detail=True, ground=ground, fk=True, estimated=estimated,
                                                   accents=accents)
            if joint_repair is not None:
                report["biomechanics"]["repair"] = joint_repair
        if "craft" in args:
            motion_craft.finish(report["craft"], motion_craft.hard_status(report))
    export(job, motion, sk, report, progress, unreal=unreal, blender=args.get("blender", True))
    return report


def jerks(local, seams, sk):
    """Joins in which a joint turns much faster than it does just before and after them."""
    if not seams:
        return []
    turned = Rotation.from_matrix(np.einsum("nkji,nkjl->nkil", local[:-1], local[1:]).reshape(-1, 3, 3)).magnitude()
    steps, found = np.degrees(turned).reshape(len(local)-1, -1), []
    for seam in seams:
        a, b = max(0, seam["startFrame"]-1), min(len(steps), seam["startFrame"]+seam["frames"]+1)
        around = np.concatenate((steps[max(0, a-10):a], steps[b:b+10], np.zeros((1, steps.shape[1])))).max(axis=0)
        over = np.where(steps[a:b] > np.maximum(30., 2*around), steps[a:b], 0.)
        if over.any():
            frame, joint = np.unravel_index(over.argmax(), over.shape)
            found.append(f"At the join at frame {seam['startFrame']} {sk.bone_order_names[joint]} turns {over.max():.0f} degrees in one frame, at frame {a+frame+1}. "
                         "That shows as a jump. Use a longer blendFrames, or join where the two clips have a similar pose.")
    return found


def gait(r, p):
    """"spot" for a clip that walks without going anywhere, "travels" for one that goes, else None."""
    from motion_join import on_the_spot
    if np.linalg.norm((p[-1]-p[0])[[0, 2]])*FPS/len(p) > .4:
        return "travels"
    if r.shape[1] == 34:
        return None
    from motion_quality import foot_indices
    feet = fk(r, p)[:, foot_indices(skeleton(r.shape[1]))].reshape(-1, 2, 2, 3)
    return "spot" if on_the_spot(feet, p) else None


def rough(values, seams, args):
    """Joins that push the body or drag a standing foot in the finished motion, and what to ask for against it."""
    root, told = values["root_positions"][:, [0, 2]].astype(float), []
    pushed = np.linalg.norm(np.diff(root, n=2, axis=0), axis=1)*FPS**2
    for seam in seams:
        a, b = seam["startFrame"], seam["startFrame"]+seam["frames"]
        peak, faults = float(pushed[max(0, a-2):b].max()), []
        if peak > max(20., 2*seam["sourceHorizontalAcceleration"]):
            faults.append(f"the body is pushed with {peak:.0f} m/s2 (its clips have {seam['sourceHorizontalAcceleration']:.0f})")
        rows = seam["feet"]["slides"] if "feet" in seam else []
        faults += [f"the {row['foot']} foot slides {row['metres']*100:.0f} cm while it is down, frames {row['startFrame']} to {row['endFrame']}"
                   for row in rows if not row["inSource"] and row["metres"] > .08]
        if faults:
            told.append(f"at frame {a} "+" and ".join(faults))
    if not told:
        return []
    ways = ([] if args.get("repairSeams") else ["repairSeams=true"])+([] if args.get("phaseSearchFrames") else ["phaseSearchFrames=10"])
    return [f"Rough joins: {'. '.join(told[:4])}{f'. {len(told)-4} more' if len(told) > 4 else ''}. "
            f"Try {', '.join([*ways, 'a longer blendFrames'])}, or cut the clips where the same foot stands."]


def slid(values, sk, seams, ground, repair):
    """The longest way of a foot over the floor while it is down, and what lockFeet does or did about it."""
    import motion_rules
    from motion_join import worst
    if motion_rules.rule() < 7 or len(sk.bone_order_names) == 34:
        return []
    found = worst(values, sk, FPS, ground=ground, with_part=True)
    if not found["footSlideMetres"]:
        return []
    foot, (a, b) = found["footSlidePart"], found["footSlideFrames"]
    told = [row for seam in seams if "feet" in seam for row in seam["feet"]["slides"] if not row["inSource"] and row["metres"] > .08]
    if any(foot.startswith(row["foot"]) and row["startFrame"] < b and row["endFrame"] >= a for row in told):
        return []       # The note on the join has it.
    step = next((row for row in (repair or {}).get("stages", ()) if row["stage"] == "foot_step"), None)
    own = not any(a < seam["startFrame"]+seam["frames"] and b > seam["startFrame"] for seam in seams)
    cut = "It is in the clip itself, so another blendFrames does not change it: cut these frames or take another clip." if own else "Look at these frames."
    note = f"The {foot.replace('-', ' ')} slides {100*found['footSlideMetres']:.0f} cm over the floor while it is down, frames {a} to {b-1}. "
    way = ("lockFeet=true turns a slide into a step while the other foot stands. Leave it as it is for skating." if step is None else
           f"lockFeet left it, because the other foot does not stand there. {cut}" if any(row[0] == foot for row in step.get("carries", ())) else
           f"lockFeet could not turn it into a step. {cut}")
    return [note+way]


def reverted(time_map):
    """Why nothing was retimed, and what to do. The job still comes back done, so this must be loud."""
    why = dict(regression="it made " + ", ".join(time_map["regressions"]) + " worse",
               missing_evidence="the guards could not measure the result",
               no_change="it did not change any frame")[time_map["reason"]]
    return (f"Nothing was retimed: the timeMap was reverted because {why}, and this motion is the unchanged clip "
            "(see result.timeMap). Change the keys and try again. To make a whole clip faster or slower "
            "use speed on the clip instead, for example 1.2 for 20 % faster.")


def carried_hands(args, edits, seams, frames, time_map=None):
    """Frame windows in which a hand has a place: asked for here, or in the receipts of the edited clips."""
    import math
    when = None
    if time_map and time_map["status"] == "applied":
        from motion_time_map import curve
        when = curve(args["timeMap"], frames)[0]
    rows = [dict(joint=t["joint"], startFrame=t["frame"], endFrame=t["frame"]+1) for t in args.get("targets", ())]
    rows += [dict(joint=c["joint"], startFrame=c.get("startFrame", 0), endFrame=c.get("endFrame", frames))
             for c in args.get("scene", ()) if c["mode"] == "contact"]
    ends = [seam["startFrame"] for seam in seams]+[frames]
    for i, clip in enumerate(edits):
        origin = motion_origin.of(clip["source"])
        if origin is None:
            continue
        # Inside a blend the hand already leaves for the next clip.
        start, rate = seams[i-1]["startFrame"] if i else 0, FPS/clip["sourceFps"]/clip.get("speed", 1)
        if "sourceStep" in clip:
            rate = 1./clip["sourceStep"]
        first = start+(seams[i-1]["frames"] if i else 0)
        for row in origin.hands():
            if row.get("found"):
                continue                          # Looked for again in the new motion.
            # The first output frame at or after a source frame. Retimed clips say themselves what each frame shows.
            a, b = (start+(math.ceil((row[key]-clip["startFrame"])*rate-1e-9) if when is None
                           else int(np.searchsorted(when, row[key]-(key == "endFrame")+1e-9*(key == "endFrame"), "right" if key == "endFrame" else "left")))
                    for key in ("startFrame", "endFrame"))
            for lap in range(clip.get("repeat", 1)):
                # Windows are whole frames. The rounds of a loop at another speed need not be.
                turn = round(lap*(clip["endFrame"]-clip["startFrame"]-1)*rate)
                rows.append(dict(row, startFrame=max(first, a+turn), endFrame=min(ends[i], b+turn)))
    return [row for row in rows if row["joint"].endswith("-hand") and row["startFrame"] < row["endFrame"]]


def hand_goals(motion, names, rest, report, axes=(0, 1, 2)):
    """The palms of the master for an importer, in centimetres, and how much each frame asks for them.

    A place in the scene counts fully in its windows and less and less around them. Between two windows close to each other
    the palm is followed too, so that the hand does not swing out and back. A place on the body is told as seen from the
    hips and from the shoulders. A straight arm rests on nothing there, so it keeps its joint angles.
    """
    windows = report.get("hands")
    if not windows:
        return []
    from motion_keys_solve import SIDES, ease
    turned, xyz = (np.asarray(motion[key], dtype=float) for key in ("global_rot_mats", "posed_joints"))
    at, t, axes = {name: i for i, name in enumerate(names)}, np.arange(len(xyz)), list(axes)
    start, rows, skin = xyz[0, 0]*[1., 0., 1.], [], None
    both = [sum(np.asarray(rest[at[side+name]], float) for side in ("Left", "Right"))/2 for name in ("Leg", "Arm")]

    def middle(name, bone):
        """The point between two joints, as if it were fixed to a bone."""
        offset = (rest[at["Left"+name]]+rest[at["Right"+name]])/2-rest[at[bone]]
        return xyz[:, at[bone]]+turned[:, at[bone]] @ offset

    def flat(points):
        return (points[..., axes]*100).round(3).tolist()

    def follow(spans):
        weight, until = np.zeros(len(t)), None
        for a, b in spans:
            if until is not None and a-until < 2*HAND_FADE:
                weight[max(0, until):max(0, a)] = 1.
            weight = np.maximum(weight, ease(1.-np.maximum(a-t, t-b+1)/HAND_FADE))
            until = max(b, until or 0)
        return weight
    for side, spec in SIDES.items():
        arm = [xyz[:, at[side.capitalize()+name]] for name in ("Arm", "ForeArm", "Hand")]
        palm = arm[2]+turned[:, at[side.capitalize()+"Hand"]] @ spec["palm"]
        row = dict(side=side, palmCm=(spec["palm"][axes]*100).tolist())
        for body in (False, True):
            spans = sorted((w["startFrame"], w["endFrame"]) for w in windows
                           if w["joint"] == side+"-hand" and bool(w.get("body")) == body)
            if not spans:
                continue
            if "loop" in report:
                # What fades out at the end goes on at the start.
                spans = sorted((a+turn, b+turn) for a, b in spans for turn in (-report["loop"]["periodFrames"], 0, report["loop"]["periodFrames"]))
            weight = follow(spans)
            if not body:
                row.update(weight=weight.round(4).tolist(), goalCm=flat(palm-start))
                continue
            long = np.linalg.norm(arm[1]-arm[0], axis=1)+np.linalg.norm(arm[2]-arm[1], axis=1)
            weight *= ease((.98-np.linalg.norm(arm[2]-arm[0], axis=1)/long)/.18)
            hips, chest = middle("Leg", "Hips"), middle("Arm", "Chest")
            trunk = chest-hips
            high = ((palm-hips)*trunk).sum(1)/(trunk*trunk).sum(1)
            found = all(w.get("found") for w in windows if w["joint"] == side+"-hand" and w.get("body"))
            row["body"] = dict(**({"found": True} if found else {}), weight=weight.round(4).tolist(), chest=ease((high-.2)/.6).round(4).tolist(),
                               trunkCm=float(np.linalg.norm(both[1]-both[0])*100),
                               hipsCm=flat(((palm-hips)[:, None] @ turned[:, at["Hips"]])[:, 0]),
                               chestCm=flat(((palm-chest)[:, None] @ turned[:, at["Chest"]])[:, 0]))
            if len(names) == 77:
                # How far the hand is from the skin of the master, for a character with another belly or waist.
                import motion_surface
                skin, busy = skin or motion_surface.Trunk(turned, xyz), np.flatnonzero(weight > 0)
                clear, rests = np.zeros(len(t)), np.zeros(len(t))
                if len(busy):
                    clear[busy], rests[busy] = motion_surface.standing_off(skin, turned[busy], xyz[busy], side, busy)
                row["body"].update(clearCm=(clear*100).round(3).tolist(), rests=rests.round(4).tolist())
        if len(row) > 2:
            rows.append(row)
    return rows


def packet(job, motion, sk, report):
    # Source +X left, +Y up, +Z forward -> UE mannequin +X left, +Y forward, +Z up (cm).
    axes = [0, 2, 1]
    g = motion["global_rot_mats"].numpy()[..., axes, :][..., axes]
    quat = Rotation.from_matrix(g.reshape(-1, 3, 3)).as_quat().reshape(*g.shape[:2], 4)
    rest = sk.neutral_joints.numpy()[:, axes]
    root = motion["root_positions"].numpy()[:, axes]
    root[:, :2] -= root[:1, :2].copy()
    data = dict(schema="ruyi.ue.motion.v1", fps=FPS, rootMotion=report["rootMotion"],
                names=SMPL_NAMES if len(rest) == 22 else sk.bone_order_names,
                referenceCm=((rest-rest[0])*100).tolist(), pelvisCm=(root*100).tolist(),
                rotations=quat.round(8).tolist())
    if "ueRoot" in report:
        data["rootXYCmYaw"] = (motion["ue_root_xy_yaw"].numpy() * [100., 100., 1.]).tolist()
    hands = hand_goals(motion, data["names"], sk.neutral_joints.numpy(), report, axes)
    if hands:
        data["hands"] = hands
    if "ueRoot" in report and "ue_pelvis_xyz" in motion:
        data["elbowRoll"] = motion["ue_elbow_roll"].numpy().round(6).tolist()
        # Things in the scene are placed from the pelvis of the master, so a hand on one needs the body there too.
        if not any("weight" in row for row in hands):
            data["pelvisOffsetCm"] = (motion["ue_pelvis_xyz"].numpy()*100).round(4).tolist()
    (job / "motion.ue.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), "utf8")
    shutil.copyfile(Path(__file__).with_name("unreal_import.py"), job / "Import_Ruyi.py")
