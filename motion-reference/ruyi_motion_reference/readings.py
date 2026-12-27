"""Read a video, cut or uncut, of one person for the engine's motion_follow.

Writes what several passes of the pose reader see in every distinct picture. No network, no Blender. The file format
(ruyi.motion.readings.v1) is described in load() of kimodo/motion_follow.py.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np

SCHEMA = "ruyi.motion.readings.v1"
DRAWN = "ruyi.motion.drawn.v1"                 # drawn.npz of a motion_follow job
FPS = 30.                                      # the rate of a take; pictures may lie between two of its frames
MIN_FRAMES, MAX_FRAMES, MAX_SHOTS = 3, 3600, 64  # what motion_follow takes
PASSES = ("track", "static", "mirror", "near")
SWAP = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31]
PLACED = .05                                   # frames: a picture as close to a frame as this is taken for it
CELLS = 270                                    # cells of the outline along the longer side


def require(condition, message):
    if not condition:
        raise ValueError(message)


def video(path):
    require(Path(path).is_file(), f"No such video: {path}")
    # Local files only. Forbid nested protocols and external references, as the worker does.
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file,crypto,data|format_whitelist;mov,matroska,webm|max_pixels;8294400"
    reader = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    # A phone writes the picture as its sensor lies and notes how it was held. Without this everybody in a film that was taken upright lies on the side.
    reader.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    rate = reader.get(cv2.CAP_PROP_FPS)
    require(reader.isOpened() and 1 <= rate <= 240, "The video cannot be read. Use a local MP4, MOV, MKV or WebM with 1 to 240 pictures per second")
    return reader, rate


def pictures(path, start, seconds, crop, whole=None):
    """Time in frames of the take and the picture, one after the other. The file says when each picture is shown: a phone or a
    screen recording does not keep one rate. whole: gets the width and height of the picture before the crop."""
    reader, _ = video(path)
    before, last, read, lost = -1., None if seconds is None else start+seconds, 0, 0
    try:
        while reader.grab():
            now = reader.get(cv2.CAP_PROP_POS_MSEC)/1000
            # Some files round their times to a thousandth of a second.
            if now < start-.001:
                continue
            if last is not None and now >= last-.001:
                break
            # A muxer may leave a few pictures with the time of the one before. Nobody gets to see both.
            if not now > before:
                lost += 1
                continue
            before, read = now, read+1
            done, image = reader.retrieve()
            if done:
                if whole is not None and not whole:
                    whole.extend(image.shape[1::-1])
                if crop:
                    x, y, w, h = crop
                    image = image[y:y+h, x:x+w]
                    require(image.shape[:2] == (h, w), "crop lies outside of the picture")
                at = max(0., (now-start)*FPS)
                yield float(round(at)) if abs(at-round(at)) < PLACED else at, image
        require(lost <= max(2, .05*(read+lost)), f"The video does not say when {lost} of its {read+lost} pictures are shown, so the movement would get a wrong "
                "speed. Convert it to a constant rate first, e.g. ffmpeg -i in.mp4 -vf fps=30 out.mp4")
    finally:
        reader.release()


class Changes:
    """Tells new pictures from repeated ones, and a cut from movement."""

    def __init__(self):
        self.gray = self.kept = self.colours = None
        self.at = -1e9

    def look(self, at, image):
        """None for a picture to leave out, else whether a new shot begins with it."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
        new = self.gray is None or (np.abs(gray-self.gray) > 10).mean() > .002
        small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        colours = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
        colours /= colours.sum()
        cut = False
        if self.kept is not None:
            # Other colours, or the same colours in other places: another angle in the same room.
            far = np.abs(small.astype(int)-self.kept).mean()
            alike = np.corrcoef(small.ravel(), self.kept.ravel())[0, 1]
            cut = far > 18 and cv2.compareHist(colours, self.colours, cv2.HISTCMP_BHATTACHARYYA) > .25 or far > 8 and alike < .5
        # A recording repeats pictures. A faster one shows more than a take can hold. A still person gets a look now and then.
        if not cut and (at-self.at < .75 or not new and at-self.at < 10):
            return None
        self.gray, self.kept, self.colours, self.at = gray, small.astype(int), colours, at
        return bool(cut)


class Shake:
    """Where the background of a picture lies in the first picture of its shot: shift, turn and size. followed says of the last
    picture whether that was seen, because a camera that stood still and a background that was lost give the same answer."""

    def __init__(self):
        self.gray = self.points = None
        self.base = self.way = np.eye(3)
        self.followed = True

    def look(self, image, body):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        free = (cv2.dilate(body, np.ones((25, 25), np.uint8)) == 0).astype(np.uint8)*255
        # The first picture has nothing to follow.
        self.followed = self.gray is None
        if self.gray is not None and self.points is not None:
            guess = cv2.perspectiveTransform(self.points, np.linalg.inv(self.way)).astype(np.float32)
            found, good, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, guess.copy(), winSize=(25, 25), maxLevel=3,
                                                      flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            spot = np.clip(np.nan_to_num(found[:, 0]).astype(int), 0, [gray.shape[1]-1, gray.shape[0]-1])
            good = (good[:, 0] == 1) & (free[spot[:, 1], spot[:, 0]] > 0)
            if good.sum() >= 15:
                turn, inner = cv2.estimateAffinePartial2D(found[good], self.points[good], ransacReprojThreshold=1.)
                if turn is not None and inner.mean() > .4:
                    self.way, self.followed = np.vstack([turn, [0, 0, 1.]]), True
                    if good.mean() > .5:
                        return self.base@self.way
        # Start again from here: the first picture, or too little of the old one is left.
        self.base, self.way, self.gray = self.base@self.way, np.eye(3), gray
        self.points = cv2.goodFeaturesToTrack(gray, 500, .005, 7, mask=free)
        return self.base


def steadied(ways, size, followed=None):
    """(from each picture to the middle one of its shot, how many pixels the middle of each picture went). A camera on a stand stays exactly still.
    A shot whose way leads far off is given up and taken as it is. If its background was lost, all of it is marked so in followed, one truth value per
    picture. If it was seen all along, the camera really went that far, and the second part says how far. It is empty (NaN) for every other shot."""
    middle = np.linalg.inv(ways[len(ways)//2])
    ways = np.stack([middle@way for way in ways])
    corners = np.array([[0, 0, 1.], [size[0], 0, 1], [0, size[1], 1], [size[0], size[1], 1]])
    moved = np.linalg.norm((np.einsum("kij,cj->kci", ways, corners)-corners)[..., :2], axis=-1)
    turned = np.linalg.det(ways[:, :2, :2])
    # Where the background was lost, the way leads far off. Such a shot is taken as it is.
    lost, went = moved.max() > max(size) or turned.min() < .25 or turned.max() > 4, np.full((len(ways), 2), np.nan)
    if lost and followed is not None:
        if np.mean(followed) >= 2/3:
            middle = np.array([size[0]/2, size[1]/2, 1.])
            went = (ways@middle)[:, :2]-middle[:2]
        else:
            followed[:] = [False]*len(followed)
    return np.tile(np.eye(3), (len(ways), 1, 1)) if lost or np.percentile(moved, 90) < .0012*max(size) else ways, went


class Reader:
    """The pose and the hand model over one shot after the other."""

    def __init__(self, passes, hands):
        import mediapipe as mp
        # In their own order: the first one draws the outline, and near looks closer at what the others found.
        self.mp, self.passes = mp, [name for name in PASSES if name in passes]
        models = Path(mp.__file__).parent/"modules/pose_landmark"
        # The library would fetch a missing model from the network. This tool does not.
        self.model = 2 if (models/"pose_landmark_heavy.tflite").is_file() else 1
        require(self.model == 2 or (models/"pose_landmark_full.tflite").is_file(), "The pose model is missing from this installation")
        self.open = {}
        self.hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1,
                                              min_detection_confidence=.25) if hands else None

    def begin(self):
        """A new shot: nothing of the old one may lead the tracking."""
        self.close(False)
        for name in self.passes:
            self.open[name] = self.mp.solutions.pose.Pose(
                model_complexity=self.model, smooth_landmarks=False, enable_segmentation=name == self.passes[0], smooth_segmentation=False,
                min_detection_confidence=.3, min_tracking_confidence=.3, static_image_mode=name in ("static", "near"))
        self.first = True

    def close(self, everything=True):
        for model in self.open.values():
            model.close()
        self.open = {}
        if everything and self.hands:
            self.hands.close()

    def read(self, image):
        """passes x 33 x 7, the outline of the body and 2 x 21 x 4, in pixels of this picture. NaN where nothing is seen."""
        h, w = image.shape[:2]
        pad, rows, body = round(.15*max(h, w)), [], np.zeros((h, w), np.uint8)
        wide = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        for name in self.passes:
            view, shift, zoom = wide, (pad, pad), 1.
            if name == "mirror":
                view = wide[:, ::-1]
            elif name == "near":
                seen = [row[:, :2] for row in rows if not np.isnan(row[0, 0])]
                if not seen:
                    rows.append(np.full((33, 7), np.nan))
                    continue
                seen = np.concatenate(seen)
                low, high = seen.min(0), seen.max(0)
                half = max(.2*max(h, w), .62*(high-low).max())
                view, shift, zoom = cut(image, (low+high)/2, half, 900)
            rgb = cv2.cvtColor(np.ascontiguousarray(view), cv2.COLOR_BGR2RGB)
            for _ in range(8 if self.first and name in ("track", "mirror") else 1):
                # A tracker needs some pictures to settle. At the start of a shot it sees the first one again.
                found = self.open[name].process(rgb)
            if found.pose_landmarks is None:
                rows.append(np.full((33, 7), np.nan))
                continue
            vh, vw = view.shape[:2]
            row = np.array([[p.x*vw/zoom-shift[0], p.y*vh/zoom-shift[1], p.z*vw/zoom, p.visibility, q.x, q.y, q.z]
                            for p, q in zip(found.pose_landmarks.landmark, found.pose_world_landmarks.landmark)])
            if name == "mirror":
                row = row[SWAP]
                row[:, 0], row[:, 4] = w-1-row[:, 0], -row[:, 4]
            rows.append(row)
            if name == self.passes[0] and found.segmentation_mask is not None:
                mask = found.segmentation_mask[:, ::-1] if name == "mirror" else found.segmentation_mask
                body = (mask[pad:pad+h, pad:pad+w] > .5).astype(np.uint8)
        self.first = False
        points = np.stack(rows)
        return points, body, self.read_hands(image, points) if self.hands else None

    def read_hands(self, image, points):
        """The hand model on enlarged pieces around both wrists."""
        out = np.full((2, 21, 4), np.nan)
        seen = points[~np.isnan(points[:, 0, 0])]
        if not len(seen):
            return out
        body = np.median(seen, 0)
        trunk = np.linalg.norm(body[[11, 12], :2].mean(0)-body[[23, 24], :2].mean(0))
        for side in (0, 1):
            wrist, best = body[15+side, :2], None
            for size in (.62, .95):
                view, shift, zoom = cut(image, wrist+.6*(body[19+side, :2]-wrist), max(40, trunk*size), 512)
                found = self.hands.process(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
                for hand, kind in zip(found.multi_hand_landmarks or (), found.multi_handedness or ()):
                    xyz = np.array([[p.x*512/zoom-shift[0], p.y*512/zoom-shift[1], p.z*512/zoom] for p in hand.landmark])
                    score, far = kind.classification[0].score, np.linalg.norm(xyz[0, :2]-wrist)/max(trunk, 1.)
                    # The model names hands as in a mirror.
                    sure = score if (kind.classification[0].label == "Left") == (side == 1) else -score
                    if far < .28 and (best is None or far-.15*score < best[0]):
                        best = far-.15*score, np.c_[xyz, np.full(21, sure)]
            if best:
                out[side] = best[1]
        return out


def cut(image, middle, half, size):
    """A square piece of the picture, enlarged; what lies outside repeats the edge."""
    x, y, side = int(round(middle[0]-half)), int(round(middle[1]-half)), max(2, int(round(2*half)))
    h, w = image.shape[:2]
    rows, cols = (np.clip(np.arange(a, a+side), 0, n-1) for a, n in ((y, h), (x, w)))
    return cv2.resize(image[rows][:, cols], (size, size), interpolation=cv2.INTER_CUBIC), (-x, -y), size/side


def read(path, target, *, start=0., seconds=None, crop=None, cuts=None, passes=PASSES, hands=True, say=print):
    """The whole video, one picture after the other, and one file at the end."""
    target = Path(target)
    require(target.suffix == ".npz", "The target has to end in .npz")
    require(passes and set(passes) <= set(PASSES), "passes are some of "+", ".join(PASSES))
    require(set(passes) != {"near"}, "The pass near looks closer at the place where another pass found the person. Add track, static or mirror")
    video(path)[0].release()
    changes, shake, reader = Changes(), None, Reader(passes, hands)
    frames, edges, points, outlines, fingers, steady, ways, count, size = [], [], [], [], [], [], [], 0, None
    whole, followed, seen, went = [], [], [], []        # seen: followed, of the shot that is being read
    # A cut at the start or before it is not in this part.
    asked = None if cuts is None else sorted((t-start)*FPS for t in cuts if (t-start)*FPS > .5)
    try:
        for at, image in pictures(path, start, seconds, crop, whole):
            new = changes.look(at, image)
            if asked is not None:
                # People and files write thousandths of a second.
                later = [t for t in asked if t > at+PLACED+.001*FPS]
                begins, asked = len(later) < len(asked), later
                new = True if begins else None if new is None else False
            if new is None:
                count = max(count, int(np.floor(at+1e-6))+1)
                continue
            if size is None:
                h, w = image.shape[:2]
                require(16 <= min(w, h) and max(w, h) <= 16384, "The picture has to be 16 to 16384 pixels wide and high")
                size, cell = (w, h), max(h, w)/min(CELLS, max(h, w))
                cells = max(1, round(w/cell)), max(1, round(h/cell))
            if new or not frames:
                # A shot begins with a frame. If the one before has none of its own left, this one takes its place.
                edge = int(np.ceil(at-1e-6))
                while frames and frames[-1] >= edge:
                    for kept in (frames, points, outlines, fingers, ways, seen):
                        kept.pop()
                if ways:
                    still, far = steadied(ways, size, seen)
                    steady.append(still)
                    went.append(far)
                    followed += seen
                    edges.append(edge)
                    require(len(edges) < MAX_SHOTS, f"More than {MAX_SHOTS} shots. Read a part with --start and --seconds, or name the cuts with --cuts")
                at = max(at, edges[-1]) if edges else at
                reader.begin()
                shake, ways, seen = Shake(), [], []
            count = max(count, int(np.floor(at+1e-6))+1)
            require(count <= MAX_FRAMES, f"More than {MAX_FRAMES/FPS:.0f} seconds. Read a part with --start and --seconds")
            if frames and at <= frames[-1]:
                continue
            row, body, hand = reader.read(image)
            frames.append(at)
            points.append(row)
            outlines.append(np.packbits(cv2.resize(body*255, cells, interpolation=cv2.INTER_AREA) > 127, axis=-1))
            fingers.append(hand)
            ways.append(shake.look(image, body))
            seen.append(shake.followed)
            if len(frames) % 50 == 0:
                say(f"{len(frames)} pictures, {at/FPS:.1f} s", flush=True)
    finally:
        reader.close()
    require(frames, "No picture in this part of the video")
    require(count >= MIN_FRAMES, f"This part of the video has {count} frames at {FPS:.0f} per second, at least {MIN_FRAMES} are needed")
    require(not all(np.isnan(row[:, 0, 0]).all() for row in points), "Nobody was found in any picture of this part of the video. The whole person "
            "has to be visible; read another part with --start and --seconds, or cut out the film with --crop")
    still, far = steadied(ways, size, seen)
    steady.append(still)
    went.append(far)
    followed += seen
    points = np.stack(points, 1).astype(np.float32)
    missing = [int(f) for f, lost in zip(frames, np.isnan(points[:, :, 0, 0]).all(0)) if lost]
    data = dict(schema=SCHEMA, fps=FPS, count=count, size=np.array(size), frames=np.array(frames), cuts=np.array(edges, int), points=points,
                steady=np.concatenate(steady), outline=np.stack(outlines), outline_width=cells[0], passes=np.array([name for name in PASSES if name in passes]), start=start,
                crop=np.array(crop or (0, 0, *size)), picture=np.array(whole), followed=np.array(followed), went=np.concatenate(went),
                model="heavy" if reader.model == 2 else "full")
    if hands:
        data["hands"] = np.stack(fingers).astype(np.float32)
    temp = target.with_suffix(".part.npz")
    np.savez_compressed(temp, **data)
    os.replace(temp, target)
    return dict(frames=count, pictures=len(frames), size=list(size), cuts=edges, withoutPerson=missing[:40],
                shakingShots=[k for k, way in enumerate(steady) if not np.allclose(way, np.eye(3))], model=data["model"],
                **({"hands": np.round(1-np.isnan(data["hands"][:, :, 0, 0]).mean(0), 2).tolist()} if hands else {}))


BONES = ((11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32), (11, 12), (23, 24), (11, 23), (12, 24))


LIMB_ENDS = ((11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28))


def answer(file, digest):
    """Where motion_follow put the body in the pictures: drawn.npz of a job."""
    said = f"--fitted {Path(file).name}: "
    try:
        with zipfile.ZipFile(file) as whole:
            large = sum(row.file_size for row in whole.infolist())
        require(large <= 64 << 20, said+"larger than any answer")
        with np.load(file, allow_pickle=False) as data:
            schema, readings = str(data["schema"]), str(data["readings"])
            got = {key: np.asarray(data[key], float) for key in ("frames", "marks", "nearer", "faces")}
    except (OSError, KeyError, EOFError, TypeError, ValueError, zipfile.BadZipFile) as error:
        raise ValueError(said+f"not the drawn.npz of a motion_follow job ({type(error).__name__})") from None
    require(schema == DRAWN, said+"not the drawn.npz of a motion_follow job")
    require(readings == digest, said+"it was made from other readings")
    n = len(got["frames"]) if got["frames"].ndim == 1 else 0
    require(n and [got[key].shape for key in ("marks", "nearer", "faces")] == [(n, 33, 2), (n, 4, 2), (n, 2)]
            and all(np.isfinite(value).all() for value in got.values()), said+"damaged")
    return got


def sheet(path, file, target, frames, height=900, fitted=None, part=None):
    """The pictures of some frames side by side with what was read in them and a ruler in pixels, to take notes from.
    With an answer of motion_follow: also where it put the body, how far the limbs reach towards the camera and the facing.
    part: x, y, width and height in pixels of the part to enlarge. The ruler goes on counting the whole picture."""
    if fitted is not None:
        with open(file, "rb") as stream:
            fitted = answer(fitted, hashlib.file_digest(stream, "sha256").hexdigest())
    with np.load(file) as data:
        require(str(data["schema"]) == SCHEMA, "Not a readings file")
        missing = [key for key in ("fps", "points", "start", "crop", "frames", "count", "cuts") if key not in data]
        require(not missing, f"These readings do not say {', '.join(missing)}, so the pictures cannot be found. Read the video with this component")
        # Frames are counted as a take counts them, 30 per second, whatever the file says.
        rate, points, start, crop = FPS/float(data["fps"]), data["points"], float(data["start"]), data["crop"].tolist()
        at, count, cuts = data["frames"]*rate, int(np.ceil(float(data["count"])*rate-1e-6)), np.unique(np.ceil(data["cuts"]*rate-1e-6))
    beyond = [f for f in frames if not 0 <= f < count]
    require(frames and not beyond, f"--frames: these readings have the frames 0 to {count-1}"+", not "*bool(beyond)+", ".join(f"{f:g}" for f in beyond))
    # What was read nearest to a frame, in the same shot.
    shot, shots = np.searchsorted(cuts, at, "right"), np.searchsorted(cuts, frames, "right")
    nearest = [int(np.where(shot == s, np.abs(at-f), np.inf).argmin()) for f, s in zip(frames, shots)]
    images, before = {}, None
    for t, image in pictures(path, start, None, crop):
        # A picture is shown until the next one. The first one of a shot may begin a little before its frame.
        images.update((k, before[1]) for k in nearest if k not in images and before and t > at[k]+1e-6)
        before = t, image
        if len(images) == len(set(nearest)):
            break
    images.update((k, before[1]) for k in nearest if k not in images and before and before[0] > at[k]-1)
    require(len(images) == len(set(nearest)), "The video ends before these frames. Is it the one that was read?")
    high, wide = images[nearest[0]].shape[:2]
    left, top, across, down = part or (0, 0, wide, high)
    require(0 <= left < left+across <= wide and 0 <= top < top+down <= high and min(across, down) >= 16,
            f"--part has to lie in the picture of {wide} x {high} pixels and be 16 or more along each side")
    require(len(frames)*min(height/down*across, 2400) <= 60000, "Fewer --frames at once, or a narrower --part: the sheet would be too wide")
    tiles, corner = [], np.array([left, top])
    for f, k in sorted(zip(frames, nearest)):
        zoom = min(height/down, 2400/across)
        tile = cv2.resize(images[k][top:top+down, left:left+across], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC)
        middle = (np.median(points[:, k], 0)[:, :2]-corner)*zoom
        for a, b in BONES:
            # The person's own left is orange, the right is blue.
            colour = (0, 140, 255) if a % 2 and b % 2 else (255, 120, 0) if not a % 2 and not b % 2 else (200, 200, 200)
            if np.isfinite(middle[[a, b]]).all():
                cv2.line(tile, *(tuple(int(v) for v in np.clip(middle[j], -30000, 30000)) for j in (a, b)), colour, 2, cv2.LINE_AA)
        turned = ""
        if fitted is not None:
            mine = int(np.abs(fitted["frames"]-at[k]).argmin())
            if abs(fitted["frames"][mine]-at[k]) < .01:
                places = np.clip((fitted["marks"][mine]-corner)*zoom, -30000, 30000)
                for a, b in BONES:
                    colour = (0, 255, 255) if a % 2 and b % 2 else (0, 255, 0) if not a % 2 and not b % 2 else (255, 255, 255)
                    for shade, wide in (((0, 0, 0), 3), (colour, 1)):
                        cv2.line(tile, *(tuple(int(v) for v in places[j]) for j in (a, b)), shade, wide, cv2.LINE_AA)
                for ends, near in zip(LIMB_ENDS, fitted["nearer"][mine]):
                    for j, v in zip(ends[1:], near):
                        x, y = (int(v) for v in places[j])
                        cv2.circle(tile, (x, y), 4, (0, 255, 255) if j % 2 else (0, 255, 0), -1, cv2.LINE_AA)
                        for shade, wide in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                            cv2.putText(tile, f"{v:+.2f}", (x+7, y+4), cv2.FONT_HERSHEY_SIMPLEX, .45, shade, wide, cv2.LINE_AA)
                turned = "pelvis {:.0f}  chest {:.0f}".format(*fitted["faces"][mine])
            else:
                turned = "not fitted"
        step = next((v for v in (10, 20, 50, 100) if v*zoom >= 45), 100)
        for v in range(-(-left//step)*step, left+across, step):
            cv2.putText(tile, str(v), (int((v-left)*zoom)+2, tile.shape[0]-4), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
        for v in range(-(-top//step)*step, top+down, step):
            cv2.putText(tile, str(v), (2, int((v-top)*zoom)+12), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, f"frame {f:g}" + ("" if abs(at[k]-f) < .5 else f" (still the picture of {at[k]:.1f})"), (50, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2, cv2.LINE_AA)
        if turned:
            cv2.putText(tile, turned, (50, 62), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    done, code = cv2.imencode(Path(target).suffix or ".jpg", np.hstack(tiles))
    require(done, "The target has to end in .jpg or .png")
    Path(target).write_bytes(code.tobytes())


def main(arguments):
    import json
    numbers = lambda text: [float(v) for v in text.split(",") if v]  # noqa: E731
    parser = argparse.ArgumentParser(prog="ruyi_motion_reference", description=__doc__)
    tools = parser.add_subparsers(dest="tool", required=True)
    one = tools.add_parser("read", help="video -> readings.npz")
    one.add_argument("video")
    one.add_argument("target")
    one.add_argument("--start", type=float, default=0., help="seconds")
    one.add_argument("--seconds", type=float)
    one.add_argument("--crop", type=lambda text: [int(v) for v in numbers(text)], help="x,y,width,height in pixels, if the film is only a part of the picture. From then on "
                     "pixels are those of the part, also in the points notes of motion_follow; the command pictures shows them")
    one.add_argument("--cuts", type=numbers, help="seconds of the video at which a new shot begins; left out they are found, '' for none")
    one.add_argument("--passes", type=lambda text: tuple(text.split(",")), default=PASSES, help="some of "+",".join(PASSES))
    one.add_argument("--no-hands", action="store_true")
    two = tools.add_parser("pictures", help="look at some frames: the picture, what was read in it, a ruler in pixels")
    for name in ("video", "readings", "target"):
        two.add_argument(name)
    two.add_argument("--frames", type=numbers, required=True, help="as motion_follow names them, e.g. 45,46,60")
    two.add_argument("--fitted", help="jobs/<id>/drawn.npz of a motion_follow job: its answer is drawn in thin lines with dots, yellow for the person's own left and "
                     "green for the right, over the thick orange and blue reading. The numbers are metres towards the camera, as middle and end of a depth note take them")
    two.add_argument("--part", type=lambda text: [int(v) for v in numbers(text)], help="x,y,width,height in pixels: enlarge this part. The ruler still shows the pixels of the whole picture")
    asked = parser.parse_args(arguments)
    try:
        if asked.tool == "pictures":
            require(asked.part is None or len(asked.part) == 4, "--part needs x,y,width,height")
            sheet(asked.video, asked.readings, asked.target, asked.frames, fitted=asked.fitted, part=asked.part)
            print(asked.target)
            return
        require(asked.crop is None or len(asked.crop) == 4 and min(asked.crop) >= 0 and min(asked.crop[2:]) >= 16, "crop needs x,y,width,height")
        print(json.dumps(read(asked.video, asked.target, start=asked.start, seconds=asked.seconds, crop=asked.crop, cuts=asked.cuts,
                              passes=asked.passes, hands=not asked.no_hands, say=lambda *a, **kw: print(*a, file=sys.stderr, **kw))))
    except ValueError as error:
        sys.exit(str(error))
