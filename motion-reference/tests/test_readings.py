"""The readings of a video: which pictures count, where a shot begins, how the camera shakes, and the file motion_follow reads."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ruyi_motion_reference import readings

W, H = 320, 480
ENGINE = Path(__file__).parents[2]/"kimodo"


def room(seed):
    """A wall with things on it."""
    rng = np.random.default_rng(seed)
    wall = cv2.resize(rng.integers(90, 230, (H//20, W//20, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    for _ in range(50):
        x, y, w, h = (int(v) for v in rng.integers([0, 0, 6, 6], [W, H, 40, 40]))
        cv2.rectangle(wall, (x, y), (x+w, y+h), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return wall


def film(path, pictures, rate=30.):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, (W, H))
    for image in pictures:
        writer.write(image)
    writer.release()
    return path


def walker(wall, x):
    image = wall.copy()
    cv2.rectangle(image, (x, 150), (x+60, 400), (30, 30, 160), -1)
    return image


class Stub:
    """Finds the red box instead of a person."""

    model = 1

    def __init__(self, passes, hands):
        self.passes, self.begun, self.hands = passes, 0, hands

    def begin(self):
        self.begun += 1

    def close(self):
        pass

    def read(self, image):
        box = (np.abs(image.astype(int)-(30, 30, 160)).max(-1) < 45).astype(np.uint8)
        points = np.zeros((len(self.passes), 33, 7))
        points[:, :, 0], points[:, :, 1], points[:, :, 3] = np.median(np.flatnonzero(box[200:380].any(0))), 275, .9
        return points, box, np.full((2, 21, 4), np.nan) if self.hands else None


class Landmark:
    def __init__(self, k):
        self.x, self.y, self.z, self.visibility = .4+.01*(k % 5), .2+.02*k, 0., .9


class Poses:
    """The pose library, in which every pass finds somebody or nobody."""

    somebody = {}
    opened = 0

    def __init__(self, **kw):
        # The models are opened in the order of the passes.
        self.name = readings.PASSES[Poses.opened % 4]
        Poses.opened += 1

    def process(self, rgb):
        marks = type("Marks", (), dict(landmark=[Landmark(k) for k in range(33)])) if self.somebody.get(self.name) else None
        return type("Found", (), dict(pose_landmarks=marks, pose_world_landmarks=marks, segmentation_mask=None))

    def close(self):
        pass


class NobodyTest(unittest.TestCase):
    """The real Reader with a stubbed library."""

    def read(self, somebody, pictures=3, **kw):
        library = sys.modules["mediapipe"] if "mediapipe" in sys.modules else __import__("mediapipe")
        Poses.opened = 0
        with tempfile.TemporaryDirectory() as tmp, patch.object(library.solutions.pose, "Pose", Poses), patch.object(Poses, "somebody", somebody):
            path = film(Path(tmp)/"a.mp4", [walker(room(1), 20+20*k) for k in range(pictures)])
            readings.read(path, Path(tmp)/"a.npz", hands=False, say=lambda *a, **kw: None, **kw)
            with np.load(Path(tmp)/"a.npz") as data:
                return data["points"], data["passes"].tolist()

    def test_a_film_without_a_person_is_refused_in_plain_words(self):
        with self.assertRaisesRegex(ValueError, "Nobody was found in any picture"):
            self.read({})

    def test_near_looks_where_one_other_pass_found_somebody(self):
        points, _ = self.read(dict(static=True, near=True))
        self.assertEqual(np.isfinite(points[:, :, 0, 0]).all(1).tolist(), [False, True, False, True])

    def test_near_needs_another_pass_and_comes_after_it(self):
        with self.assertRaisesRegex(ValueError, "near looks closer at the place where another pass found the person. Add track"):
            self.read(dict(near=True), passes=("near",))


class ReadingsTest(unittest.TestCase):
    def read(self, pictures, rate=30., **kw):
        with tempfile.TemporaryDirectory() as tmp, patch.object(readings, "Reader", Stub):
            said = readings.read(film(Path(tmp)/"a.mp4", pictures, rate), Path(tmp)/"a.npz", say=lambda *a, **kw: None, **kw)
            self.assertEqual([p.name for p in Path(tmp).glob("*.npz")], ["a.npz"])
            with np.load(Path(tmp)/"a.npz") as data:
                values = {key: data[key] for key in data.files}
            if (ENGINE/"motion_follow.py").is_file():
                sys.path.insert(0, str(ENGINE))
                try:
                    import motion_follow
                    with patch.dict(sys.modules, engine=type(sys)("engine")):
                        sys.modules["engine"].arrays = lambda path: dict(values)
                        self.loaded = motion_follow.load(Path(tmp)/"a.npz")
                finally:
                    sys.path.remove(str(ENGINE))
        return said, values

    def test_repeated_pictures_have_no_reading_and_a_cut_begins_a_shot(self):
        a, b = room(1), room(2)
        pictures = [walker(a, 20+8*(k-k//4)) for k in range(20)]+[walker(b, 200-8*(k-k//4)) for k in range(16)]
        # Every fourth picture is the one before it once more.
        pictures = [pictures[k-1] if k % 4 == 3 else image for k, image in enumerate(pictures)]
        said, data = self.read(pictures)
        self.assertEqual(data["frames"].tolist(), [k for k in range(36) if k % 4 != 3])
        self.assertEqual((said["cuts"], data["cuts"].tolist(), said["frames"]), ([20], [20], 36))
        self.assertEqual((data["points"].shape, data["hands"].shape), ((4, 27, 33, 7), (27, 2, 21, 4)))
        outline = np.unpackbits(data["outline"], axis=-1)[:, :, :int(data["outline_width"])]
        self.assertAlmostEqual(outline[0].mean(), 60*250/W/H, delta=.02)
        np.testing.assert_array_equal(data["steady"], np.tile(np.eye(3), (27, 1, 1)))
        if hasattr(self, "loaded"):
            self.assertEqual(self.loaded["shots"], [(0, 20), (20, 36)])
        _, data = self.read(pictures, cuts=[], hands=False, start=.2, seconds=.5, crop=(0, 100, 320, 320))
        self.assertEqual((data["cuts"].tolist(), int(data["count"]), data["size"].tolist()), ([], 15, [320, 320]))
        self.assertNotIn("hands", data)

    def test_other_rates_keep_their_moments(self):
        wall = room(3)
        _, data = self.read([walker(wall, 20+6*k) for k in range(24)], rate=24.)
        np.testing.assert_allclose(data["frames"], np.arange(24)*1.25, atol=1e-6)
        # Sixty pictures per second are more than a take can hold.
        _, data = self.read([walker(wall, 20+4*k) for k in range(40)], rate=60.)
        np.testing.assert_allclose(data["frames"], np.arange(20), atol=1e-6)

    def test_a_changing_rate_is_followed_and_missing_times_are_refused(self):
        """The pictures are the same, only the times that the file gives for them change."""
        real, wall = cv2.VideoCapture, room(3)

        class Uneven:
            def __init__(self, *args):
                self.inner, self.at = real(*args), -1

            def grab(self):
                self.at += 1
                return self.inner.grab()

            def get(self, key):
                return times[self.at] if key == cv2.CAP_PROP_POS_MSEC else self.inner.get(key)

            def __getattr__(self, name):
                return getattr(self.inner, name)
        pictures = [walker(wall, 20+8*k) for k in range(20)]
        frames = [k if k < 10 else 10+3*(k-10) for k in range(20)]
        # A thousandth of a second is all that some files keep.
        times = [round(k*1000/30) for k in frames]+[0]*9
        with patch.object(cv2, "VideoCapture", Uneven):
            _, data = self.read(pictures)
            self.assertEqual((data["frames"].tolist(), int(data["count"])), (frames, 38))
            times = [0.]*99
            with self.assertRaisesRegex(ValueError, "does not say when its pictures are shown.*constant rate"):
                self.read(pictures)

    def test_cuts_before_the_start_are_not_in_this_part(self):
        walls = [room(k) for k in range(3)]
        pictures = [walker(walls[k//12], 20+8*(k % 12)) for k in range(36)]
        self.assertEqual(self.read(pictures, cuts=[.4, .8])[0]["cuts"], [12, 24])
        for start, cuts in ((.5, [9]), (.8, []), (.4, [12])):
            self.assertEqual(self.read(pictures, start=start, cuts=[.4, .8])[0]["cuts"], cuts)

    def test_a_shaking_camera_is_held_still(self):
        wide = cv2.resize(room(4), (W+40, H+40))
        moves = np.round(8*np.sin(np.arange(16)[:, None]*[.9, .6])).astype(int)+10
        _, data = self.read([walker(wide[y:y+H, x:x+W], 40+6*k) for k, (x, y) in enumerate(moves)])
        spots = data["steady"]@[160, 200, 1.]
        still = spots[:, :2]/spots[:, 2:]-moves
        self.assertLess(np.abs(still-np.median(still, 0)).max(), 1.5)

    def test_bad_input_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arguments, text in ((["read", tmp+"/no.mp4", "a.npz"], "No such video"), (["read", "a.mp4", "a.npz", "--passes", "best"], "passes are some of"),
                                    (["read", "a.mp4", "a.npz", "--crop", "1,2"], "crop needs")):
                with self.assertRaisesRegex(SystemExit, text):
                    readings.main(arguments)


if __name__ == "__main__":
    unittest.main()
