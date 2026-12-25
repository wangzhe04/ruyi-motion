"""Offline pose extraction and rendered-frame diagnostics. Runs only in the opted-in Python environment."""
import json
import math
import os
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np

from ruyi_motion_reference.identity import smooth_tracks, stabilize_video

SIDE = 384
VIEW_MARGIN = 1.31
VIEW_TURN = math.radians(35.)
VIEW_PITCH = math.radians(15.)
VIEW_TRAVEL = .35
VIEWS = ("front", "side", "back", "top", "follow")
# Where the body half looks from, turned from the three quarter view (front) of the opening frames.
BODY_TURN = dict(front=0., side=math.pi / 2 - VIEW_TURN, back=math.pi, top=math.pi - VIEW_TURN)
# Where the skeleton half looks from, as a function of the body half: a view that shows what the body half hides.
SKELETON_YAW = dict(front=lambda y: y - VIEW_TURN + math.pi / 2, side=lambda y: y + VIEW_TURN - math.pi / 2,
                    back=lambda y: y - VIEW_TURN - math.pi / 2, top=lambda y: y - math.pi / 2,
                    follow=lambda y: y - VIEW_TURN + math.pi / 2)
SHEET_FRAMES, SHEET_LIMIT, SHEET_WIDTH = 12, 16, 1600
NAMES = "hips chest head shoulder.L elbow.L wrist.L shoulder.R elbow.R wrist.R hip.L knee.L ankle.L hip.R knee.R ankle.R".split()
PARENTS = [-1, 0, 1, 1, 3, 4, 1, 6, 7, 0, 9, 10, 0, 12, 13]
# Source skeleton orders documented by the Kimodo skeleton registry. Preserve body motion only.
KIMODO = {
    77: [0, 3, 6, 12, 13, 14, 40, 41, 42, 67, 68, 69, 72, 73, 74],
    30: [0, 3, 6, 11, 12, 13, 17, 18, 19, 22, 23, 24, 26, 27, 28],
    22: [0, 9, 15, 16, 18, 20, 17, 19, 21, 1, 4, 7, 2, 5, 8],
    34: [0, 17, 17, 18, 21, 24, 26, 29, 32, 1, 4, 6, 8, 11, 13],
}

# Joints that tell the way a head and feet point: eyes left and right, the front of each foot. None where a skeleton has none.
FRONT = {77: (9, 10, 70, 75), 30: (8, 9, 25, 29), 22: (None, None, 10, 11)}

# The rest of each foot after its ankle: ball and tip, as far as a skeleton has them.
TOES = {77: ((70, 71), (75, 76)), 30: ((25,), (29,)), 22: ((10,), (11,)), 34: ((7,), (14,))}
HEEL = (0., -.062, -.05)          # from the ankle, on the sole of a foot that stands flat


def require(condition, code):
    if not condition:
        raise ValueError(code)


def save_json(file, value):
    Path(file).write_text(json.dumps(value, allow_nan=False, ensure_ascii=False), encoding="utf-8")


def load_kimodo(path):
    """The 15 joints of the proxy per frame, and where its head and feet point, as far as the skeleton tells."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("posed_joints.npy")
        require(info.file_size <= 16 * 1024**2, "npz_limit")
        with z.open(info) as stream:
            fmt = np.lib.format
            require(fmt.read_magic(stream) == (1, 0), "npz_header")
            shape, order, dtype = fmt.read_array_header_1_0(stream)
            require(len(shape) == 3 and 2 <= shape[0] <= 3600 and shape[1] in KIMODO
                    and shape[2] == 3 and dtype.kind == "f" and dtype.itemsize in (4, 8), "npz_skeleton")
            data = np.frombuffer(stream.read(), dtype=dtype).reshape(shape, order="F" if order else "C")
        turns = load_turns(z, shape)
    xyz = data[:, KIMODO[shape[1]], :][:, :, [0, 2, 1]].astype(float)
    xyz[:, :, 1] *= -1
    # The 15-joint proxy uses the same bilateral midpoints as video.
    # SOMA Chest (3) is a spine pivot well below the shoulder line.
    # Scaling from it can more than double the apparent distance.
    xyz[:, 1] = (xyz[:, 3] + xyz[:, 6]) * .5
    if np.any(xyz[:, 9] != xyz[:, 12]):
        xyz[:, 0] = (xyz[:, 9] + xyz[:, 12]) * .5
    if shape[1] == 34:  # G1 has no separate head joint
        xyz[:, 2] = xyz[:, 1] + (xyz[:, 1] - xyz[:, 0]) * .4
    ways = {}
    for name, a, b in (("head", *FRONT.get(shape[1], (None,)*4)[:2]), ("ankle.L", FRONT.get(shape[1], (None,)*4)[2], KIMODO[shape[1]][11]),
                       ("ankle.R", FRONT.get(shape[1], (None,)*4)[3], KIMODO[shape[1]][14])):
        if a is not None:
            way = (data[:, a] - data[:, b])[:, [0, 2, 1]].astype(float)
            way[:, 1] *= -1
            ways[name] = way
    ankles = data[:, [KIMODO[shape[1]][j] for j in (11, 14)]]
    feet = np.stack([data[:, list(toes)] for toes in TOES[shape[1]]], axis=1) - ankles[:, :, None]
    if turns is not None:
        # The way a sole points and the way its top looks, as the foot joint turns them.
        for name, k in (("sole.L", 0), ("sole.R", 1)):
            ways[name] = np.stack([turns[:, k, [0, 2, 1], axis] * [1, -1, 1] for axis in (2, 1)], axis=1)
        feet = np.concatenate(((turns @ np.array(HEEL))[:, :, None], feet), axis=2)
    ways["feet"] = feet[..., [0, 2, 1]] * [1., -1., 1.]
    return xyz, ways


def load_turns(archive, shape):
    """World rotations of both ankles (frames, 2, 3, 3), or None. A robot has other rest axes, a file may hold points only."""
    if "global_rot_mats.npy" not in archive.namelist() or shape[1] == 34:
        return None
    if archive.getinfo("global_rot_mats.npy").file_size > 64 * 1024**2:
        return None
    with archive.open("global_rot_mats.npy") as stream:
        fmt = np.lib.format
        require(fmt.read_magic(stream) == (1, 0), "npz_header")
        found, order, dtype = fmt.read_array_header_1_0(stream)
        require(found == (*shape[:2], 3, 3) and dtype.kind == "f" and dtype.itemsize in (4, 8), "npz_skeleton")
        turns = np.frombuffer(stream.read(), dtype=dtype).reshape(found, order="F" if order else "C")
    turns = turns[:, [KIMODO[shape[1]][j] for j in (11, 14)]].astype(float)
    require(np.isfinite(turns).all() and abs(turns).max() <= 1.01, "invalid_coordinate")
    return turns


def flag_collapsed_tracks(xyz, confidence, fps):
    # If both hips and shoulders suddenly collapse in screen space, then recover on the
    # same side, the tracker probably lost the body. Keep sustained side views and turns.
    def width(a, b):
        return np.linalg.norm((xyz[:, a] - xyz[:, b])[:, [0, 2]], axis=1)
    hips, shoulders = width(9, 12), width(3, 6)
    lost = (hips < .45 * np.nanmedian(hips)) & (shoulders < .84 * np.nanmedian(shoulders))
    edges = np.flatnonzero(np.diff(np.r_[False, lost, False]))
    for start, end in edges.reshape(-1, 2):
        if start == 0 or end == len(xyz) or end - start > round(.2 * fps):
            continue
        left, right = xyz[start - 1], xyz[end]
        if np.dot((left[3] - left[6])[[0, 2]], (right[3] - right[6])[[0, 2]]) > 0:
            confidence[start:end, 3:] = np.minimum(confidence[start:end, 3:], .3)


def track_video(path, times, *, evidence=None):
    import mediapipe as mp
    # The staged inputs are local video files. Forbid nested protocols and external data references.
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;ruyi-local|format_whitelist;mov,matroska,webm|max_pixels;8294400"
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    # A phone notes how it was held, see readings.video. Without this everybody in a film that was taken upright lies on the side.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    rate, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    require(cap.isOpened() and 1 <= rate <= 120 and count > 1, "video_unreadable")
    require(times[0] < count / rate, "outside_clip")
    poses, visibility, images, masks = [], [], [], []
    last = -1
    with mp.solutions.pose.Pose(model_complexity=1, enable_segmentation=True,
                                min_detection_confidence=.45, min_tracking_confidence=.5) as pose:
        for t in times:
            index = int(round(t * rate))
            if index >= count:
                break
            if last < 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            elif index == last:
                poses.append(poses[-1].copy())
                visibility.append(visibility[-1].copy())
                images.append(images[-1])
                masks.append(masks[-1])
                continue
            else:
                for _ in range(index - last - 1):
                    require(cap.grab(), "decode_gap")
            success, frame = cap.read()
            require(success, "decode_gap")
            last = index
            h, w = frame.shape[:2]
            require(0 < h * w <= 8294400, "video_size")
            if max(w, h) > 960:
                frame = cv2.resize(frame, (round(w * 960 / max(w, h)), round(h * 960 / max(w, h))))
                h, w = frame.shape[:2]
            images.append(frame)
            result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.pose_landmarks is None:
                poses.append(np.full((15, 3), np.nan))
                visibility.append(np.zeros(15))
                masks.append(np.zeros((h, w), np.uint8))
                continue
            points = np.array([[v.x * w, v.z * w, -v.y * h, v.visibility] for v in result.pose_landmarks.landmark])
            indices = [23, 11, 0, 11, 13, 15, 12, 14, 16, 23, 25, 27, 24, 26, 28]
            body = points[indices].copy()
            body[0] = points[[23, 24]].mean(axis=0)
            body[1] = points[[11, 12]].mean(axis=0)
            body[2] = points[[7, 8, 0]].mean(axis=0)
            body[:, 1] -= body[0, 1]
            poses.append(body[:, :3])
            visibility.append(body[:, 3])
            masks.append((result.segmentation_mask > .5).astype(np.uint8) * 255)
    cap.release()
    xyz, conf = np.asarray(poses), np.asarray(visibility)
    require(len(xyz) >= 2 and (conf[:, 0] > .45).mean() >= .65, "person_not_tracked")
    corrections = stabilize_video(xyz, conf, options.get("facing", "auto"), fps=options["fps"], evidence=evidence)
    flag_collapsed_tracks(xyz, conf, options["fps"])
    for j in range(15):
        good = (conf[:, j] >= .35) & np.isfinite(xyz[:, j]).all(axis=1)
        gaps = np.diff(np.r_[-1, np.flatnonzero(good), len(good)]) - 1
        require(good.mean() >= .5 and max(gaps) <= max(2, round(.45 * options["fps"])), "occluded_body")
        for dim in range(3):
            xyz[:, j, dim] = np.interp(np.arange(len(xyz)), np.flatnonzero(good), xyz[good, j, dim])
    # Never let smoothing cover a missing landmark before the occlusion checks.
    smooth_tracks(xyz, conf, options["fps"])
    # Monocular z is relative and can be off by more than a torso on stylized characters.
    # Bound out-of-plane excursions per segment before estimating fixed bone lengths.
    torso = np.median(np.linalg.norm((xyz[:, 1] - xyz[:, 0])[:, [0, 2]], axis=1))
    depth = xyz[:, :, 1].copy()
    for j, parent in enumerate(PARENTS[1:], 1):
        limit = torso * ([0, .42, .12, .31, .58, .56, .31, .58, .56, .19, .8, .8, .19, .8, .8][j])
        delta = (depth[:, j] - depth[:, parent]) * .4
        xyz[:, j, 1] = xyz[:, parent, 1] + np.clip(delta, -limit, limit)
    return xyz, conf, images, masks, corrections


def view_basis(yaw, pitch):
    """Orthonormal screen-right, toward-camera and screen-up unit vectors.

    yaw = 0 looks from -Y toward +Y, positive yaw orbits around the subject.
    A positive pitch raises the camera so the ground plane stays visible.
    A yaw per frame gives (frames, 3) vectors.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    sp, cp = math.sin(pitch), math.cos(pitch)
    zero = np.zeros_like(c)
    return np.stack((c, s, zero), -1), np.stack((s, -c, zero), -1), np.stack((-sp * s, sp * c, zero + cp), -1)


def facing_yaw(xyz):
    """Three-quarter camera yaw from the body facing in the opening frames."""
    xyz = np.asarray(xyz, dtype=float)
    start = xyz[:max(1, min(len(xyz), 5))]
    lateral = ((start[:, 3, :2] - start[:, 6, :2]) + (start[:, 9, :2] - start[:, 12, :2])).mean(axis=0)
    length = float(np.linalg.norm(lateral))
    if length < 1e-4:
        return 0.
    forward = np.array([lateral[1], -lateral[0]]) / length
    # Knees bend in front of the hip-ankle chord. Use them to reject mirrored labels.
    bend = ((start[:, [10, 13], :2] - (start[:, [9, 12], :2] + start[:, [11, 14], :2]) * .5)).mean(axis=(0, 1))
    if np.linalg.norm(bend) > .04 and float(bend @ forward) < 0:
        forward = -forward
    yaw = math.atan2(forward[0], -forward[1]) + VIEW_TURN
    return (yaw + math.pi) % (2 * math.pi) - math.pi


def smooth_path(path):
    """Centered nine-frame average; edge padding keeps linear travel straight."""
    path = np.asarray(path, dtype=float)
    weights = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1]) / 25.
    padded = np.pad(path, ((4, 4), (0, 0)), mode="edge")
    return sum(w * padded[i:i + len(path)] for i, w in enumerate(weights))


def framing(xyz, fixed, yaw=None, pitch=None):
    """Return [u, v, span, yaw, pitch] and per-frame world camera targets.

    In-place clips get one fixed view sized from all joints over all frames.
    Travelling clips follow the smoothed pelvis on the ground plane with a
    constant camera height; bounds are measured relative to that path so the
    scale never changes and a raised hand or foot is never cropped.
    """
    xyz = np.asarray(xyz, dtype=float)
    yaw = facing_yaw(xyz) if yaw is None else float(yaw)
    pitch = VIEW_PITCH if pitch is None else float(pitch)
    right, toward, up = view_basis(yaw, pitch)
    u, v = xyz @ right, xyz @ up
    u0 = float((u.min() + u.max()) / 2)
    v0 = float((v.min() + v.max()) / 2)
    fixed_span = max(float(u.max() - u.min()), float(v.max() - v.min()), .25) * VIEW_MARGIN
    if fixed:
        return [u0, v0, fixed_span, yaw, pitch], None
    pan = smooth_path(xyz[:, 0, :2])
    if float(np.ptp(pan, axis=0).max()) <= VIEW_TRAVEL:
        return [u0, v0, fixed_span, yaw, pitch], None
    du = u - (pan @ right[:2])[:, None]
    dv = v - (pan @ up[:2])[:, None]
    center_v = float((dv.min() + dv.max()) / 2)
    span = max(2 * max(float(-du.min()), float(du.max())), float(dv.max() - dv.min()), .25) * VIEW_MARGIN
    # Fixed world height: no vertical following. The camera only pans with the pelvis.
    root = camera_targets(pan, center_v, up, pitch)
    start = root[0]
    return [float(start @ right), float(start @ up), span, yaw, pitch], root.tolist()


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def camera_targets(pan, center_v, up, pitch):
    """Camera targets over the pelvis path, `center_v` along the screen's up. From above there is no height to move along, so they move over the ground."""
    cp = math.cos(pitch)
    if cp > 1e-6:
        return np.column_stack((pan, np.full(len(pan), center_v / cp)))
    return np.column_stack((pan + center_v * np.atleast_2d(up)[:, :2], np.zeros(len(pan))))


def smooth_heading(angle, fps):
    """The angle averaged over about a second with a Hann window, so a turn goes round and a step does not swing it."""
    half = max(1, round(.4 * fps))
    weights = np.hanning(2 * half + 3)[1:-1]
    padded = np.pad(np.asarray(angle, dtype=float), half, mode="edge")
    return np.convolve(padded, weights / weights.sum(), mode="valid")


def heading_yaws(xyz, fps):
    """Camera yaw per frame: the heading of the hips and shoulders, smoothed, with the same turn from it as the front view."""
    xyz = np.asarray(xyz, dtype=float)
    lateral = (xyz[:, 3, :2] - xyz[:, 6, :2]) + (xyz[:, 9, :2] - xyz[:, 12, :2])
    angle = np.arctan2(lateral[:, 1], lateral[:, 0])
    # Frames without a readable heading keep the last one.
    lost = np.linalg.norm(lateral, axis=1) < 1e-4
    angle[lost] = np.nan
    good = np.flatnonzero(~lost)
    angle = np.interp(np.arange(len(angle)), good, angle[good]) if len(good) else np.zeros(len(angle))
    angle = np.unwrap(angle)
    # The opening frames also look at the knees, which tell a mirrored label.
    start = angle[:5].mean()
    angle += math.pi * round(wrap(facing_yaw(xyz) - VIEW_TURN - start) / math.pi)
    return smooth_heading(angle, fps) + VIEW_TURN


def follow_framing(xyz, yaws, pitch=VIEW_PITCH):
    """[u, v, span, yaw, pitch], the camera targets and the yaw of each frame for a camera that goes round with the body.

    Bounds are taken against the smoothed pelvis in every frame's own direction, so the scale never changes."""
    xyz, yaws = np.asarray(xyz, dtype=float), np.asarray(yaws, dtype=float)
    right, _, up = view_basis(yaws, pitch)
    pan = smooth_path(xyz[:, 0, :2])
    flat = xyz - np.concatenate((pan, np.zeros((len(pan), 1))), axis=1)[:, None, :]
    du, dv = dot(flat, right), dot(flat, up)
    center_v = float((dv.min() + dv.max()) / 2)
    span = max(2 * max(float(-du.min()), float(du.max())), float(dv.max() - dv.min()), .25) * VIEW_MARGIN
    root = camera_targets(pan, center_v, up, pitch)
    return [float(root[0] @ right[0]), float(root[0] @ up[0]), span, float(yaws[0]), pitch], root.tolist()


def choose_view(xyz, mode, fps):
    """The body half's [u, v, span, yaw, pitch], camera targets and yaw per frame (None unless the camera turns)."""
    if mode == "follow":
        yaws = heading_yaws(xyz, fps)
        return (*follow_framing(xyz, yaws), yaws)
    view, centers = framing(xyz, fixed=False, yaw=wrap(facing_yaw(xyz) + BODY_TURN[mode]), pitch=math.pi / 2 if mode == "top" else None)
    return view, centers, None


def with_carried(xyz, scene):
    """The joints and the tips of what is held, for a view that shows both. The pelvis stays the first of them."""
    tips = np.asarray(scene.get("carried") or np.zeros((0, len(xyz), 3)), dtype=float)
    return np.concatenate((xyz, tips.transpose(1, 0, 2)), axis=1) if len(tips) and tips.shape[1] == len(xyz) else xyz


def axes(view, yaws=None):
    """Screen right and up of a panel: three numbers, or three per frame for a camera that turns."""
    yaw, pitch = (view[3], view[4]) if len(view) > 4 else (0., 0.)
    right, _, up = view_basis(yaw if yaws is None else yaws, pitch)
    return right, up


def dot(points, direction):
    """Points (frames, ..., 3) on one direction, or on one direction per frame."""
    if direction.ndim == 1:
        return points @ direction
    return np.einsum("...k,...k->...", points, direction[:, None, :] if points.ndim == 3 else direction)


def pixels(xyz, view, centers=None, yaws=None):
    cx, cz, span = view[:3]
    right, up = axes(view, yaws)
    xyz = np.asarray(xyz, dtype=float)
    uv = np.stack((dot(xyz, right), dot(xyz, up)), axis=-1)
    if centers is None:
        origin = np.array([cx, cz])
    else:
        target = view_targets(centers)
        origin = np.stack((dot(target, right), dot(target, up)), axis=-1)[:, None, :]
    return ((uv - origin) * [1, -1] / span + .5) * SIDE


def view_targets(centers):
    """World camera targets; accept the older [x, z] motion.json centers."""
    target = np.asarray(centers, dtype=float)
    if target.shape[-1] == 2:
        target = np.column_stack((target[:, 0], np.zeros(len(target)), target[:, 1]))
    return target


def floor_grid(view, centers, yaws=None):
    """World ground-plane lines covering the visible panel over the whole clip. A camera that turns gets lines along the world axes."""
    span = float(view[2])
    yaw, pitch = (view[3], view[4]) if len(view) > 4 else (0., 0.)
    right, toward, up = view_basis(yaw, pitch)
    sp, cp = math.sin(pitch), math.cos(pitch)
    if sp < 1e-3:
        return []
    if yaws is not None:
        target = view_targets(centers)[:, :2]
        reach = math.hypot(span / 2, span / (2 * sp))
        low, high = target.min(axis=0) - reach, target.max(axis=0) + reach
        step = max(.5, float((high - low).max()) / 32)
        a, b = (np.arange(math.ceil(low[k] / step) * step, high[k] + step * .5, step) for k in (0, 1))
        flat = lambda x, y: np.array([x, y, -.06])
        return [(flat(x, low[1]), flat(x, high[1])) for x in a] + [(flat(low[0], y), flat(high[0], y)) for y in b]
    if centers is None:
        us, vs = np.array([view[0]]), np.array([view[1]])
    else:
        target = view_targets(centers)
        us, vs = target @ right, target @ up
    # Blender lifts the rig 6 cm so the soles rest on the world floor.
    lift = .06
    half_u, half_d = span / 2, span / (2 * sp)
    depth = -(vs + cp * lift) / sp
    u_lo, u_hi = float(us.min() - half_u), float(us.max() + half_u)
    d_lo, d_hi = float(depth.min() - half_d), float(depth.max() + half_d)
    step = max(.5, max(u_hi - u_lo, d_hi - d_lo) / 32)

    def point(u, d):
        return u * right + d * toward + np.array([0., 0., -lift])

    lines = []
    for u in np.arange(math.ceil(u_lo / step) * step, u_hi + step * .5, step):
        lines.append((point(u, d_lo), point(u, d_hi)))
    for d in np.arange(math.ceil(d_lo / step) * step, d_hi + step * .5, step):
        lines.append((point(u_lo, d), point(u_hi, d)))
    return lines


def draw_skeleton(image, points, color, thickness):
    for j, p in enumerate(PARENTS[1:], 1):
        cv2.line(image, tuple(points[j].astype(int)), tuple(points[p].astype(int)), color, thickness, cv2.LINE_AA)


BOX_EDGES = [(a, a | bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]


def load_scene(times, rate, origin, scale):
    """Boxes and objects beside the source, where they are in every output frame and in the scale of the body.

    scene.npz has `corners` (boxes, frames, 8, 3) and `points` (objects, frames, 3), metres with Y up like the source.
    `carried` may add the tips of what the hands hold, for which the picture needs room.
    """
    path = Path("scene.npz")
    if not path.is_file():
        return {}
    require(path.stat().st_size <= 32 * 1024**2, "scene_limit")
    result = {}
    with np.load(path, allow_pickle=False) as data:
        for key, shape in (("corners", (8, 3)), ("points", (3,)), ("carried", (3,))):
            if key == "carried" and key not in data:
                continue
            rows = data[key]
            require(rows.dtype.kind == "f" and rows.ndim == 2 + len(shape) and rows.shape[2:] == shape
                    and len(rows) <= 32 and 1 <= rows.shape[1] <= 9600 and np.isfinite(rows).all(), "scene_shape")
            at = np.minimum(np.rint(times * rate).astype(int), rows.shape[1] - 1)
            rows = rows[:, at][..., [0, 2, 1]].astype(float) * [1, -1, 1]
            result[key] = ((rows - origin) * scale).round(4).tolist()
    return result


def sheet_request(frames):
    return frames is None or (isinstance(frames, list) and 1 <= len(frames) <= SHEET_LIMIT
                              and all(type(n) is int and 0 <= n <= 10**7 for n in frames))


def source_frame(i, fps, start, rate, offset):
    """The number, from 0, of the source frame that a film shows as its i-th."""
    return round((start + i / fps) * rate) + offset


def sheet_pick(count, fps, start, rate, offset, wanted=None):
    """The rendered frames a sheet shows, oldest first, and the source frame of each (at `rate`, from `offset`).

    Without `wanted` they are spread evenly over the clip. Source frames outside the film raise frames_outside."""
    if wanted is None:
        index = np.unique(np.linspace(0, count - 1, min(SHEET_FRAMES, count)).round().astype(int))
    else:
        first, last = math.ceil(start * rate - 1e-6) + offset, math.floor((start + (count - 1) / fps) * rate + 1e-6) + offset
        require(all(first <= n <= last for n in wanted), "frames_outside")
        index = np.unique([min(count - 1, max(0, round(((n - offset) / rate - start) * fps))) for n in wanted])
    return [int(i) for i in index], [source_frame(int(i), fps, start, rate, offset) for i in index]


def given():
    """Did the engine draw the film and the sheet itself? Then this worker adds the rig, the 15 joints and the report."""
    return options.get("film") == "given" and Path("review.mp4").is_file() and Path("sheet.png").is_file()


def extract():
    fps = options["fps"]
    require(fps in (24, 25, 30, 60) and 2 <= round(fps * options["seconds"]) <= 240
            and 0 <= options["start"] <= 86400 and 1 <= options["step"] <= 60
            and options["passes"] in range(4) and options["rig"] in ("reference", "hero", "compact")
            and options.get("view", "front") in VIEWS and sheet_request(options.get("frames")), "request_bounds")
    path = Path(options["source"])
    require(str(path) in ("input.mp4", "input.webm", "input.npz", "input.json") and path.is_file()
            and path.stat().st_size <= 128 * 1024**2, "input_invalid")
    times = options["start"] + np.arange(round(fps * options["seconds"])) / fps
    images = masks = None
    corrections = 0
    evidence, ways = {}, {}
    if path.suffix in (".npz", ".json"):
        if path.suffix == ".npz":
            data, ways = load_kimodo(path)
            rate, source = options["sourceFps"], "kimodo"
        else:
            clip = json.loads(path.read_text(encoding="utf-8"))
            require(clip["schema"] == "ruyi.motion.v1" and clip["joints"] == NAMES, "motion_schema")
            data = np.array(clip["positions"], dtype=float)
            rate, source = float(clip["fps"]), "motion"
        require(1 <= rate <= 120 and data.ndim == 3 and data.shape[1:] == (15, 3) and len(data) <= 3600, "motion_shape")
        ids = times * rate
        ids = ids[ids < len(data)]
        require(len(ids) >= 2, "outside_clip")
        i = ids.astype(int)
        xyz = data[i] + (data[np.minimum(i + 1, len(data) - 1)] - data[i]) * (ids - i)[:, None, None]
        # A turn has no length, so the nearest frame does.
        ways = {name: way[np.minimum(np.round(ids).astype(int), len(way) - 1)] for name, way in ways.items()}
        conf = np.ones(xyz.shape[:2])
        if source == "motion" and "confidence" in clip:
            prior = np.asarray(clip["confidence"], dtype=float)
            require(prior.shape == data.shape[:2] and np.isfinite(prior).all()
                    and prior.min() >= 0 and prior.max() <= 1, "invalid_confidence")
            conf = prior[i]
    else:
        xyz, conf, images, masks, corrections = track_video(path, times, evidence=evidence)
        source, rate = "video", options.get("sourceFps", 30)
    require(np.isfinite(xyz).all() and abs(xyz).max() < 1e6, "invalid_coordinate")
    torso = np.median(np.linalg.norm(xyz[:, 1] - xyz[:, 0], axis=1))
    require(torso > 1e-5, "degenerate_body")
    origin = np.array([xyz[0, 0, 0], xyz[0, 0, 1], np.percentile(xyz[:, [11, 14], 2], 2)])
    scale = .52 / torso
    xyz = (xyz - origin) * scale
    require(abs(xyz).max() <= 100, "invalid_coordinate")
    scene = load_scene(times[:len(xyz)], rate, origin, scale) if path.suffix == ".npz" else {}
    mode = "front" if images is not None else options.get("view", "front")
    yaws = None
    if mode == "front":
        view, centers = framing(with_carried(xyz, scene), fixed=False, **(dict(yaw=0., pitch=0.) if images is not None else {}))
    else:
        view, centers, yaws = choose_view(with_carried(xyz, scene), mode, fps)
    sheet_pick(len(xyz), fps, options["start"], rate, options.get("frameOffset", 0), options.get("frames"))
    if images is not None:
        # The video reference keeps its own camera orientation; only its
        # translation and scale follow the shared framing.
        x_mid = float((xyz[:, :, 0].min() + xyz[:, :, 0].max()) / 2)
        z_mid = float((xyz[:, :, 2].min() + xyz[:, :, 2].max()) / 2)
        pan_x = None if centers is None else np.asarray(centers)[:, 0]
    for i, pts in enumerate(() if given() else pixels(xyz, view, centers, yaws)):
        if images is None:
            mask = np.zeros((SIDE, SIDE), np.uint8)
            draw_skeleton(mask, pts, 255, max(2, round(SIDE * .116 / view[2])))
            frame = np.full((SIDE, SIDE, 3), (54, 45, 33), np.uint8)
            draw_skeleton(frame, pts, (216, 211, 95), 5)
        else:
            a = SIDE * scale / view[2]
            x_center = x_mid if pan_x is None else float(pan_x[i])
            matrix = np.array([[a, 0, SIDE / 2 - a * (origin[0] + x_center / scale)],
                               [0, a, SIDE / 2 + a * (origin[2] + z_mid / scale)]])
            frame = cv2.warpAffine(images[i], matrix, (SIDE, SIDE))
            mask = cv2.warpAffine(masks[i], matrix, (SIDE, SIDE))
        cv2.imwrite(f"ref-{i}.png", frame)
        cv2.imwrite(f"mask-{i}.png", mask)
    save_json("motion.json", dict(schema="ruyi.motion.v1", source=source, fps=fps, start=options["start"],
              sideCorrections=corrections, joints=NAMES, parents=PARENTS, view=view, positions=xyz.round(6).tolist(),
              confidence=conf.round(3).tolist(), description=options["description"], viewMode=mode, sheetRate=rate,
              **({"viewYaws": yaws.round(6).tolist()} if yaws is not None else {}),
              **({"viewCenters": centers} if centers is not None else {}),
              **({"facingEvidence": evidence} if evidence else {})))
    Path("scene.json").unlink(missing_ok=True)
    Path("ways.json").unlink(missing_ok=True)
    if source == "kimodo":
        # Video gives no trustworthy depth, so only bodies of a motion file turn about their own axis.
        ways["feet"] = ways["feet"] * scale
        save_json("ways.json", {name: way.round(5).tolist() for name, way in ways.items()})
    if scene:
        # Beside the clip, not in it: motion.json stays the body alone.
        save_json("scene.json", scene)


def motion_tags(clip):
    """Describe measurable features for text retrieval, even without an artist's caption."""
    pos = np.asarray(clip["positions"])
    tags = []
    if np.ptp(pos[:, 0, 0]) > .36:
        tags.append("横向移动 lateral travel")
    if np.ptp(pos[:, 0, 2]) > .24:
        tags.append("重心起伏 vertical hip motion")
    for side, wrist, shoulder in [("L", 5, 3), ("R", 8, 6)]:
        if (pos[:, wrist, 2] > pos[:, shoulder, 2]).mean() >= .15:
            tags.append("抬手 raised hand " + side)
        relative = pos[:, wrist, [0, 2]] - pos[:, shoulder, [0, 2]]
        if np.linalg.norm(np.ptp(relative, axis=0)) > .45:
            tags.append("摆臂 arm swing " + side)
    if np.ptp(pos[:, 11, 2] - pos[:, 14, 2]) > .25:
        tags.append("抬脚 foot lift")
    return tags


def grid(view, centers, count, yaws=None):
    """The floor lines in the screen plane, for each frame of a panel."""
    lines = floor_grid(view, centers, yaws)
    right, up = axes(view, yaws)
    if yaws is None:
        return [[tuple((float(p @ right), float(p @ up)) for p in line) for line in lines]] * count
    return [[tuple((float(p @ right[i]), float(p @ up[i])) for p in line) for line in lines] for i in range(count)]


def draw_floor(image, lines, view, origin):
    u0, v0 = origin
    for line in lines:
        a, b = ((round((u - u0) * SIDE / view[2] + SIDE / 2), round(-(v - v0) * SIDE / view[2] + SIDE / 2)) for u, v in line)
        if max(a[0], b[0]) < 0 or min(a[0], b[0]) > SIDE or max(a[1], b[1]) < 0 or min(a[1], b[1]) > SIDE:
            continue
        cv2.line(image, a, b, (96, 84, 68), 1, cv2.LINE_AA)


def view_origins(view, centers, count, yaws=None):
    if centers is None:
        return np.tile([view[0], view[1]], (count, 1))
    right, up = axes(view, yaws)
    target = view_targets(centers)
    return np.column_stack((dot(target, right), dot(target, up)))


def scene_pixels(scene, view, centers, yaws=None):
    """Boxes and objects in one panel, (frames, n, 2)."""
    result = {}
    for key, rows in scene.items():
        rows = np.asarray(rows, dtype=float)
        if rows.size:
            result[key] = pixels(rows.swapaxes(0, 1).reshape(rows.shape[1], -1, 3), view, centers, yaws)
    return result


def inside(a, b):
    """The part of a line that crosses the panel, with whole pixels, or None. Very long lines keep their direction."""
    low, high, way = 0., 1., b - a
    for k in (0, 1):
        if abs(way[k]) < 1e-9:
            if not -9 <= a[k] <= SIDE + 9:
                return None
            continue
        first, last = sorted(((-9 - a[k]) / way[k], (SIDE + 9 - a[k]) / way[k]))
        low, high = max(low, first), min(high, last)
    return None if low > high else [tuple(round(float(v)) for v in a + way * t) for t in (low, high)]


def draw_scene(image, drawn, frame):
    if "corners" in drawn:
        for box in drawn["corners"][frame].reshape(-1, 8, 2):
            for a, b in BOX_EDGES:
                if edge := inside(box[a], box[b]):
                    cv2.line(image, *edge, (150, 168, 120), 1, cv2.LINE_AA)
    if "points" in drawn:
        for x, y in drawn["points"][frame]:
            if not (-9 < x < SIDE + 9 and -9 < y < SIDE + 9):
                continue
            x, y = round(x), round(y)
            cv2.drawMarker(image, (int(x), int(y)), (80, 220, 250), cv2.MARKER_DIAMOND, 9, 2, cv2.LINE_AA)
            cv2.circle(image, (int(x), int(y)), 11, (80, 220, 250), 1, cv2.LINE_AA)


LEFT, RIGHT = (216, 211, 95), (82, 140, 245)


def depth_order(xyz, view, yaws=None):
    """Left, middle and right per frame, the farthest from the camera first."""
    depth = dot(np.asarray(xyz, dtype=float), view_basis(view[3] if yaws is None else yaws, view[4])[1])
    left, right = (depth[:, [j for j, n in enumerate(NAMES) if n.endswith(end)]].mean(axis=1) for end in (".L", ".R"))
    return [(".L", "", ".R") if a < b else (".R", "", ".L") for a, b in zip(left, right)]


def draw_side(points, feet=None, lines=()):
    """The body from its side: left limbs cyan, right limbs orange, the farther ones first."""
    image = np.full((SIDE, SIDE, 3), (57, 45, 34), np.uint8)

    def limbs(sides):
        for j, p in enumerate(PARENTS[1:], 1):
            side = NAMES[j][-2:] if NAMES[j][-2:] in (".L", ".R") else ""
            if side in sides:
                cv2.line(image, tuple(int(v) for v in points[j]), tuple(int(v) for v in points[p]),
                         {".L": LEFT, ".R": RIGHT, "": (225, 225, 225)}[side], 5, cv2.LINE_AA)
        for k, side in enumerate((".L", ".R")):
            if feet is not None and side in sides:
                for a, b in lines:
                    cv2.line(image, tuple(int(v) for v in feet[k][a]), tuple(int(v) for v in feet[k][b]), LEFT if side == ".L" else RIGHT, 2, cv2.LINE_AA)
    return image, limbs


def make_sheet(cells, labels, seconds, rate, mode, skeleton):
    """The chosen frames in a grid, each with its source frame number, under a line that says what the halves are."""
    columns = 2 if len(cells) <= 8 else 3
    gap = 6
    width = (SHEET_WIDTH - gap * (columns + 1)) // columns
    scale = min(1., width / cells[0].shape[1])
    width, height = round(cells[0].shape[1] * scale), round(cells[0].shape[0] * scale)
    rows = -(-len(cells) // columns)
    head = 30
    sheet = np.full((head + gap + rows * (height + gap), gap + columns * (width + gap), 3), (24, 18, 14), np.uint8)
    left = "left: skeleton from the side, left limbs cyan, right orange" if skeleton else "left: the video"
    text = f"{left}   right: the body, view {mode}   number: source frame at {rate:g} fps"
    cv2.putText(sheet, text, (gap + 4, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (235, 235, 235), 1, cv2.LINE_AA)
    for k, (cell, label, second) in enumerate(zip(cells, labels, seconds)):
        x, y = gap + (k % columns) * (width + gap), head + gap + (k // columns) * (height + gap)
        small = cv2.resize(cell, (width, height), interpolation=cv2.INTER_AREA) if scale < 1 else cell.copy()
        text = f"F{label}  {second:.2f}s"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .62, 2)
        cv2.rectangle(small, (width // 2 - w // 2 - 6, 0), (width // 2 + w // 2 + 6, h + 10), (24, 18, 14), -1)
        cv2.putText(small, text, (width // 2 - w // 2, h + 4), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 2, cv2.LINE_AA)
        sheet[y:y + height, x:x + width] = small
    return sheet


def fitted(clip, solve):
    """The report without pictures: how near the rig comes to the joints."""
    positions, confidence = np.array(clip["positions"]), np.array(clip["confidence"])
    view, centers = clip["view"], clip.get("viewCenters")
    yaws = np.array(clip["viewYaws"]) if "viewYaws" in clip else None
    target, actual = (pixels(points, view, centers, yaws) for points in (positions, np.array(solve["positions"])))
    rate, offset, rows = clip.get("sheetRate", 30), options.get("frameOffset", 0), []
    for i, error in enumerate(np.linalg.norm(actual-target, axis=2)):
        worst = int(error.argmax())
        rows.append(dict(frame=source_frame(i, clip["fps"], clip["start"], rate, offset), seconds=round(clip["start"]+i/clip["fps"], 4), silhouetteIoU=None,
                         poseErrorPx=round(float(error.mean()), 3), worstJoint=NAMES[worst], deltaToTargetPx=(target[i, worst]-actual[i, worst]).round(2).tolist(),
                         lowConfidenceJoints=[]))
    summary = dict(tags=motion_tags(clip), sideCorrections=clip["sideCorrections"], start=clip["start"], frameCount=len(rows), fps=clip["fps"], source=clip["source"],
                   description=clip["description"], silhouetteTarget="none", silhouetteIoU=None, lowConfidenceFraction=round(float((confidence < .35).mean()), 4),
                   worstFrames=sorted(rows, key=lambda f: f["poseErrorPx"], reverse=True)[:5], **{k: v for k, v in solve.items() if k != "positions"})
    summary.update(view=clip.get("viewMode", "front"), framing="tracking" if centers is not None else "fixed", pathInset=False, body="skin")
    save_json("report.json", dict(schema="ruyi.motion.report.v1", summary=summary, frames=rows))


def compare():
    import imageio_ffmpeg
    clip = json.loads(Path("motion.json").read_text(encoding="utf-8"))
    solve = json.loads(Path("solve.json").read_text())
    if given():
        return fitted(clip, solve)
    centers = clip.get("viewCenters")
    positions = np.array(clip["positions"])
    view, mode = clip["view"], clip.get("viewMode", "front")
    yaws = np.array(clip["viewYaws"]) if "viewYaws" in clip else None
    target = pixels(positions, view, centers, yaws)
    actual = pixels(np.array(solve["positions"]), view, centers, yaws)
    path = positions[:, 0, :2]
    travel = float(np.ptp(path, axis=0).max())
    inset = None
    if clip["source"] != "video" and travel > 2:
        local = (path - (path.min(axis=0) + path.max(axis=0))*.5) * [1, -1]
        inset = np.rint(local * (54/travel) + [48, SIDE-48]).astype(np.int32)
    origins, projected_grid = view_origins(view, centers, len(positions), yaws), grid(view, centers, len(positions), yaws)
    scene = json.loads(Path("scene.json").read_text(encoding="utf-8")) if Path("scene.json").is_file() else {}
    front = scene_pixels(scene, view, centers, yaws)
    side = None
    if clip["source"] != "video":
        # The same skeleton from the same place says nothing. From the side it shows depth.
        carried = with_carried(positions, scene)
        turn = SKELETON_YAW[mode](view[3] if yaws is None else yaws)
        if yaws is None:
            side_view, side_centers = framing(carried, fixed=False, yaw=turn, pitch=VIEW_PITCH)
        else:
            side_view, side_centers = follow_framing(carried, turn)
        looking = None if yaws is None else turn
        side = dict(points=pixels(positions, side_view, side_centers, looking), view=side_view, grid=grid(side_view, side_centers, len(positions), looking),
                    origins=view_origins(side_view, side_centers, len(positions), looking), order=depth_order(positions, side_view, looking),
                    scene=scene_pixels(scene, side_view, side_centers, looking))
        if Path("ways.json").is_file():
            ways = json.loads(Path("ways.json").read_text(encoding="utf-8"))
            feet = np.array(ways["feet"])
            feet = np.concatenate((np.zeros_like(feet[:, :, :1]), feet), axis=2) + positions[:, [11, 14], None]
            side.update(feet=pixels(feet.reshape(len(feet), -1, 3), side_view, side_centers, looking).reshape(*feet.shape[:3], 2),
                        lines=[(0, 1), *((k, k + 1) for k in range(1, feet.shape[2] - 1)), *([(0, 2)] if "sole.L" in ways else [])])
    confidence = np.array(clip["confidence"])
    frames, cells = [], []
    rate, offset = clip.get("sheetRate", 30), options.get("frameOffset", 0)
    picked, labels = sheet_pick(len(positions), clip["fps"], clip["start"], rate, offset, options.get("frames"))
    writer = imageio_ffmpeg.write_frames("review.mp4", (SIDE * 2, SIDE), fps=clip["fps"], codec="libx264", quality=8)
    writer.send(None)
    try:
        for i, pts in enumerate(actual):
            render = cv2.imread(f"render-{i}.png", cv2.IMREAD_UNCHANGED)
            ref = cv2.imread(f"ref-{i}.png")
            mask = cv2.imread(f"mask-{i}.png", 0) > 127
            alpha = render[:, :, 3:4].astype(float) / 255
            foreground = alpha[:, :, 0] > .5
            require(foreground.any(), "empty_render")
            iou = float((foreground & mask).sum() / max(1, (foreground | mask).sum())) if mask.any() else None
            error = np.linalg.norm(pts - target[i], axis=1)
            valid = confidence[i] >= .35
            worst = int(np.argmax(error * valid))
            number = source_frame(i, clip["fps"], clip["start"], rate, offset)
            frames.append(dict(frame=number, seconds=round(clip["start"] + i / clip["fps"], 4),
                               silhouetteIoU=round(iou, 4) if iou is not None else None,
                               poseErrorPx=round(float(error[valid].mean()), 3) if valid.any() else None,
                               worstJoint=NAMES[worst] if valid.any() else None,
                               deltaToTargetPx=(target[i, worst] - pts[worst]).round(2).tolist() if valid.any() else None,
                               lowConfidenceJoints=[NAMES[j] for j in np.flatnonzero(~valid)]))
            bg = np.empty((SIDE, SIDE, 3), np.uint8)
            bg[:] = (57, 45, 34)
            draw_floor(bg, projected_grid[i], view, origins[i])
            draw_scene(bg, front, i)
            rgb = render[:, :, :3] * alpha + (1 - alpha) * bg
            if side is not None:
                ref, limbs = draw_side(side["points"][i], side["feet"][i] if "feet" in side else None, side.get("lines", ()))
                draw_floor(ref, side["grid"][i], side["view"], side["origins"][i])
                draw_scene(ref, side["scene"], i)
                for name in side["order"][i]:
                    limbs((name,))
            if inset is not None:
                # Show planar progress even when running toward the camera.
                # This overlay never enters the silhouette measurements.
                cv2.rectangle(ref, (12, SIDE-84), (84, SIDE-12), (43, 32, 24), -1)
                cv2.polylines(ref, [inset], False, (132, 122, 108), 1, cv2.LINE_AA)
                cv2.polylines(ref, [inset[:i+1]], False, (216, 211, 95), 2, cv2.LINE_AA)
                cv2.circle(ref, tuple(inset[i]), 3, (255, 249, 211), -1, cv2.LINE_AA)
            pair = np.hstack((ref, rgb.astype(np.uint8)))
            if i in picked:
                cells.append(pair.copy())
            for x, label in [(12, f"{'REF' if side is None else 'SIDE'}  {frames[-1]['seconds']:.3f}s"), (SIDE+12, f"BLENDER  F{number:03}")]:
                cv2.putText(pair, label, (x, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
            writer.send(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
    finally:
        writer.close()
    sheet = make_sheet(cells, labels, [round(clip["start"] + i / clip["fps"], 2) for i in picked], rate, mode, side is not None)
    cv2.imwrite("sheet.png", sheet)
    scores = [f["silhouetteIoU"] for f in frames if f["silhouetteIoU"] is not None]
    summary = dict(tags=motion_tags(clip), sideCorrections=clip["sideCorrections"], start=clip["start"], frameCount=len(frames), fps=clip["fps"], source=clip["source"], description=clip["description"],
                   silhouetteTarget="segmentation" if clip["source"] == "video" else "skeleton proxy",
                   silhouetteIoU=round(float(np.mean(scores)), 4) if scores else None,
                   lowConfidenceFraction=round(float((confidence < .35).mean()), 4),
                   worstFrames=sorted(frames, key=lambda f: f["poseErrorPx"] or 0, reverse=True)[:5],
                   **{k: v for k, v in solve.items() if k != "positions"})
    if "facingEvidence" in clip:
        summary["facingEvidence"] = clip["facingEvidence"]
    summary["view"] = mode
    summary["sheet"] = dict(file="sheet.png", frames=labels, width=sheet.shape[1], height=sheet.shape[0])
    summary["framing"] = "tracking" if centers is not None else "fixed"
    summary["pathInset"] = inset is not None
    save_json("report.json", dict(schema="ruyi.motion.report.v1", summary=summary, frames=frames))


if __name__ == "__main__":
    options = json.loads(Path("request.json").read_text(encoding="utf-8"))
    try:
        {"extract": extract, "compare": compare}[sys.argv[1]]()
    except (ValueError, KeyError, zipfile.BadZipFile, ModuleNotFoundError) as error:
        print("MOTION_ERROR", str(error)[:64], file=sys.stderr)
        sys.exit(2)
