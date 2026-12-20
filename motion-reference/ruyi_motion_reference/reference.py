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
NAMES = "hips chest head shoulder.L elbow.L wrist.L shoulder.R elbow.R wrist.R hip.L knee.L ankle.L hip.R knee.R ankle.R".split()
PARENTS = [-1, 0, 1, 1, 3, 4, 1, 6, 7, 0, 9, 10, 0, 12, 13]
# Source skeleton orders documented by the Kimodo skeleton registry. Preserve body motion only.
KIMODO = {
    77: [0, 3, 6, 12, 13, 14, 40, 41, 42, 67, 68, 69, 72, 73, 74],
    30: [0, 3, 6, 11, 12, 13, 17, 18, 19, 22, 23, 24, 26, 27, 28],
    22: [0, 9, 15, 16, 18, 20, 17, 19, 21, 1, 4, 7, 2, 5, 8],
    34: [0, 17, 17, 18, 21, 24, 26, 29, 32, 1, 4, 6, 8, 11, 13],
}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def save_json(file, value):
    Path(file).write_text(json.dumps(value, allow_nan=False, ensure_ascii=False), encoding="utf-8")


def load_kimodo(path):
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
    return xyz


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
    """
    c, s = math.cos(yaw), math.sin(yaw)
    sp, cp = math.sin(pitch), math.cos(pitch)
    right = np.array([c, s, 0.])
    toward = np.array([s, -c, 0.])
    up = np.array([-sp * s, sp * c, cp])
    return right, toward, up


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
    root = np.column_stack((pan, np.full(len(pan), center_v / math.cos(pitch))))
    start = root[0]
    return [float(start @ right), float(start @ up), span, yaw, pitch], root.tolist()


def with_carried(xyz, scene):
    """The joints and the tips of what is held, for a view that shows both. The pelvis stays the first of them."""
    tips = np.asarray(scene.get("carried") or np.zeros((0, len(xyz), 3)), dtype=float)
    return np.concatenate((xyz, tips.transpose(1, 0, 2)), axis=1) if len(tips) and tips.shape[1] == len(xyz) else xyz


def pixels(xyz, view, centers=None):
    cx, cz, span = view[:3]
    yaw, pitch = (view[3], view[4]) if len(view) > 4 else (0., 0.)
    right, _, up = view_basis(yaw, pitch)
    xyz = np.asarray(xyz, dtype=float)
    uv = np.stack((xyz @ right, xyz @ up), axis=-1)
    if centers is None:
        origin = np.array([cx, cz])
    else:
        target = view_targets(centers)
        origin = np.stack((target @ right, target @ up), axis=-1)[:, None, :]
    return ((uv - origin) * [1, -1] / span + .5) * SIDE


def view_targets(centers):
    """World camera targets; accept the older [x, z] motion.json centers."""
    target = np.asarray(centers, dtype=float)
    if target.shape[-1] == 2:
        target = np.column_stack((target[:, 0], np.zeros(len(target)), target[:, 1]))
    return target


def floor_grid(view, centers):
    """World ground-plane lines covering the visible panel over the whole clip."""
    span = float(view[2])
    yaw, pitch = (view[3], view[4]) if len(view) > 4 else (0., 0.)
    right, toward, up = view_basis(yaw, pitch)
    sp, cp = math.sin(pitch), math.cos(pitch)
    if sp < 1e-3:
        return []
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


def extract():
    fps = options["fps"]
    require(fps in (24, 25, 30, 60) and 2 <= round(fps * options["seconds"]) <= 240
            and 0 <= options["start"] <= 86400 and 1 <= options["step"] <= 60
            and options["passes"] in range(4) and options["rig"] in ("reference", "hero", "compact"), "request_bounds")
    path = Path(options["source"])
    require(str(path) in ("input.mp4", "input.webm", "input.npz", "input.json") and path.is_file()
            and path.stat().st_size <= 128 * 1024**2, "input_invalid")
    times = options["start"] + np.arange(round(fps * options["seconds"])) / fps
    images = masks = None
    corrections = 0
    evidence = {}
    if path.suffix in (".npz", ".json"):
        if path.suffix == ".npz":
            data = load_kimodo(path)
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
        conf = np.ones(xyz.shape[:2])
        if source == "motion" and "confidence" in clip:
            prior = np.asarray(clip["confidence"], dtype=float)
            require(prior.shape == data.shape[:2] and np.isfinite(prior).all()
                    and prior.min() >= 0 and prior.max() <= 1, "invalid_confidence")
            conf = prior[i]
    else:
        xyz, conf, images, masks, corrections = track_video(path, times, evidence=evidence)
        source = "video"
    require(np.isfinite(xyz).all() and abs(xyz).max() < 1e6, "invalid_coordinate")
    torso = np.median(np.linalg.norm(xyz[:, 1] - xyz[:, 0], axis=1))
    require(torso > 1e-5, "degenerate_body")
    origin = np.array([xyz[0, 0, 0], xyz[0, 0, 1], np.percentile(xyz[:, [11, 14], 2], 2)])
    scale = .52 / torso
    xyz = (xyz - origin) * scale
    require(abs(xyz).max() <= 100, "invalid_coordinate")
    scene = load_scene(times[:len(xyz)], rate, origin, scale) if path.suffix == ".npz" else {}
    view, centers = framing(with_carried(xyz, scene), fixed=False, **(dict(yaw=0., pitch=0.) if images is not None else {}))
    if images is not None:
        # The video reference keeps its own camera orientation; only its
        # translation and scale follow the shared framing.
        x_mid = float((xyz[:, :, 0].min() + xyz[:, :, 0].max()) / 2)
        z_mid = float((xyz[:, :, 2].min() + xyz[:, :, 2].max()) / 2)
        pan_x = None if centers is None else np.asarray(centers)[:, 0]
    for i, pts in enumerate(pixels(xyz, view, centers)):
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
              confidence=conf.round(3).tolist(), description=options["description"],
              **({"viewCenters": centers} if centers is not None else {}),
              **({"facingEvidence": evidence} if evidence else {})))
    Path("scene.json").unlink(missing_ok=True)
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


def grid(view, centers):
    """Floor lines as screen-plane pairs, and the point in the middle of the panel per frame."""
    right, _, up = view_basis(view[3], view[4]) if len(view) > 4 else view_basis(0., 0.)
    return [tuple((float(p @ right), float(p @ up)) for p in line) for line in floor_grid(view, centers)]


def draw_floor(image, lines, view, origin):
    u0, v0 = origin
    for line in lines:
        a, b = ((round((u - u0) * SIDE / view[2] + SIDE / 2), round(-(v - v0) * SIDE / view[2] + SIDE / 2)) for u, v in line)
        if max(a[0], b[0]) < 0 or min(a[0], b[0]) > SIDE or max(a[1], b[1]) < 0 or min(a[1], b[1]) > SIDE:
            continue
        cv2.line(image, a, b, (96, 84, 68), 1, cv2.LINE_AA)


def view_origins(view, centers, count):
    if centers is None:
        return np.tile([view[0], view[1]], (count, 1))
    right, _, up = view_basis(view[3], view[4]) if len(view) > 4 else view_basis(0., 0.)
    target = view_targets(centers)
    return np.column_stack((target @ right, target @ up))


def scene_pixels(scene, view, centers):
    """Boxes and objects in one panel, (frames, n, 2)."""
    result = {}
    for key, rows in scene.items():
        rows = np.asarray(rows, dtype=float)
        if rows.size:
            result[key] = pixels(rows.swapaxes(0, 1).reshape(rows.shape[1], -1, 3), view, centers)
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


LEFT, RIGHT = (216, 211, 95), (82, 140, 245)


def depth_order(xyz, view):
    """Left, middle and right per frame, the farthest from the camera first."""
    depth = np.asarray(xyz, dtype=float) @ view_basis(view[3], view[4])[1]
    left, right = (depth[:, [j for j, n in enumerate(NAMES) if n.endswith(end)]].mean(axis=1) for end in (".L", ".R"))
    return [(".L", "", ".R") if a < b else (".R", "", ".L") for a, b in zip(left, right)]


def draw_side(points):
    """The body from its side: left limbs cyan, right limbs orange, the farther ones first."""
    image = np.full((SIDE, SIDE, 3), (57, 45, 34), np.uint8)

    def limbs(sides):
        for j, p in enumerate(PARENTS[1:], 1):
            side = NAMES[j][-2:] if NAMES[j][-2:] in (".L", ".R") else ""
            if side in sides:
                cv2.line(image, tuple(int(v) for v in points[j]), tuple(int(v) for v in points[p]),
                         {".L": LEFT, ".R": RIGHT, "": (225, 225, 225)}[side], 5, cv2.LINE_AA)
    return image, limbs


def compare():
    import imageio_ffmpeg
    clip = json.loads(Path("motion.json").read_text(encoding="utf-8"))
    solve = json.loads(Path("solve.json").read_text())
    centers = clip.get("viewCenters")
    positions = np.array(clip["positions"])
    view = clip["view"]
    target = pixels(positions, clip["view"], centers)
    actual = pixels(np.array(solve["positions"]), clip["view"], centers)
    path = positions[:, 0, :2]
    travel = float(np.ptp(path, axis=0).max())
    inset = None
    if clip["source"] != "video" and travel > 2:
        local = (path - (path.min(axis=0) + path.max(axis=0))*.5) * [1, -1]
        inset = np.rint(local * (54/travel) + [48, SIDE-48]).astype(np.int32)
    origins, projected_grid = view_origins(view, centers, len(positions)), grid(view, centers)
    scene = json.loads(Path("scene.json").read_text(encoding="utf-8")) if Path("scene.json").is_file() else {}
    front = scene_pixels(scene, view, centers)
    side = None
    if clip["source"] != "video":
        # The same skeleton from the same place says nothing. From the side it shows depth.
        side_view, side_centers = framing(with_carried(positions, scene), fixed=False, yaw=view[3] - VIEW_TURN + math.pi / 2, pitch=VIEW_PITCH)
        side = dict(points=pixels(positions, side_view, side_centers), view=side_view, grid=grid(side_view, side_centers),
                    origins=view_origins(side_view, side_centers, len(positions)), order=depth_order(positions, side_view), scene=scene_pixels(scene, side_view, side_centers))
    confidence = np.array(clip["confidence"])
    frames = []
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
            frames.append(dict(frame=i + 1, seconds=round(clip["start"] + i / clip["fps"], 4),
                               silhouetteIoU=round(iou, 4) if iou is not None else None,
                               poseErrorPx=round(float(error[valid].mean()), 3) if valid.any() else None,
                               worstJoint=NAMES[worst] if valid.any() else None,
                               deltaToTargetPx=(target[i, worst] - pts[worst]).round(2).tolist() if valid.any() else None,
                               lowConfidenceJoints=[NAMES[j] for j in np.flatnonzero(~valid)]))
            bg = np.empty((SIDE, SIDE, 3), np.uint8)
            bg[:] = (57, 45, 34)
            draw_floor(bg, projected_grid, view, origins[i])
            draw_scene(bg, front, i)
            rgb = render[:, :, :3] * alpha + (1 - alpha) * bg
            if side is not None:
                ref, limbs = draw_side(side["points"][i])
                draw_floor(ref, side["grid"], side["view"], side["origins"][i])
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
            for x, label in [(12, f"{'REF' if side is None else 'SIDE'}  {frames[-1]['seconds']:.3f}s"), (SIDE+12, f"BLENDER  F{i+1:03}")]:
                cv2.putText(pair, label, (x, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
            writer.send(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
    finally:
        writer.close()
    scores = [f["silhouetteIoU"] for f in frames if f["silhouetteIoU"] is not None]
    summary = dict(tags=motion_tags(clip), sideCorrections=clip["sideCorrections"], start=clip["start"], frameCount=len(frames), fps=clip["fps"], source=clip["source"], description=clip["description"],
                   silhouetteTarget="segmentation" if clip["source"] == "video" else "skeleton proxy",
                   silhouetteIoU=round(float(np.mean(scores)), 4) if scores else None,
                   lowConfidenceFraction=round(float((confidence < .35).mean()), 4),
                   worstFrames=sorted(frames, key=lambda f: f["poseErrorPx"] or 0, reverse=True)[:5],
                   **{k: v for k, v in solve.items() if k != "positions"})
    if "facingEvidence" in clip:
        summary["facingEvidence"] = clip["facingEvidence"]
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
