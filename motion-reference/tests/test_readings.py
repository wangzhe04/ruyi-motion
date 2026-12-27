"""The readings of a video: which pictures count, where a shot begins, how the camera shakes, and the file motion_follow reads."""
import hashlib
import io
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

    def test_the_file_says_which_model_read_it(self):
        said, values = self.read([walker(room(1), 20+20*k) for k in range(8)])
        self.assertEqual((said["model"], str(values["model"])), ("full", "full"))
        if (ENGINE/"motion_follow.py").is_file():
            self.assertEqual(self.loaded["model"], "full")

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
            # A muxer repeats a time, at the start or later. Where nobody reads, it does not matter at all.
            times = [33.3, 33.3, *(round(k*1000/30, 1) for k in range(2, 20))]
            self.assertEqual(self.read(pictures)[1]["frames"].tolist(), [1, *range(2, 20)])
            times = [0.]*10+[k*1000/30 for k in range(10, 29)]
            self.assertEqual(self.read(pictures, start=1/3)[1]["frames"].tolist(), list(range(10)))
            for times in ([0.]*99, [k*1000/30 if k % 5 else 0. for k in range(1, 99)]):
                with self.assertRaisesRegex(ValueError, "does not say when .* of its 20 pictures are shown.*constant rate"):
                    self.read(pictures)

    def test_whatever_is_written_can_be_loaded(self):
        walls = [room(k) for k in range(3)]
        for rate in (24., 25., 30., 50., 60.):
            for count in (24, 25, 26, 27):
                # The last picture begins a shot, and one in the middle lies between two frames.
                pictures = [walker(walls[2 if k == count-1 else k > 8], 20+8*(k % 12)) for k in range(count)]
                with self.subTest(rate=rate, count=count):
                    said, data = self.read(pictures, rate)
                    self.assertGreater(said["frames"], said["cuts"][-1])
                    self.assertTrue(set(said["cuts"]) <= set(data["frames"].tolist()))
                    for seconds in (9.5/rate, (count-.5)/rate):
                        self.read(pictures, rate, seconds=seconds)
        with self.assertRaisesRegex(ValueError, "2 frames at 30 per second, at least 3"):
            self.read([walker(walls[0], 20+8*k) for k in range(2)])

    def test_two_cuts_within_one_frame_make_one_shot(self):
        walls = [room(k) for k in range(3)]
        for first in range(19, 23):
            pictures = [walker(walls[0 if k < first else 1 if k == first else 2], 20+8*(k % 12)) for k in range(40)]
            said, data = self.read(pictures, 60.)
            self.assertEqual((sorted(set(said["cuts"])), len(data["steady"])), (said["cuts"], len(data["frames"])))
            self.assertTrue(set(said["cuts"]) <= set(data["frames"].tolist()))
        # Two cuts that somebody gave, half a frame apart.
        self.assertEqual(self.read(pictures, 60., cuts=[19/60, 20/60])[0]["cuts"], [10])

    def test_every_frame_can_be_looked_at(self):
        walls = [room(k) for k in range(2)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(readings, "Reader", Stub):
            path, file, target = film(Path(tmp)/"a.mp4", [walker(walls[k > 8], 20+8*(k % 12)) for k in range(30)], 24.), Path(tmp)/"a.npz", Path(tmp)/"a.png"
            said = readings.read(path, file, say=lambda *a, **kw: None)
            self.assertEqual(said["cuts"], [12])                                 # Its picture is shown from 11.25 on.
            width = round(W*900/H)
            readings.sheet(path, file, target, range(said["frames"]))
            tiles = cv2.imread(str(target))
            self.assertEqual(tiles.shape, (900, width*said["frames"], 3))
            walls = [cv2.resize(wall, (width, 900)) for wall in walls]
            for f in range(said["frames"]):
                far = [np.abs(tiles[:, f*width:(f+1)*width].astype(int)-wall).mean() for wall in walls]
                self.assertEqual(int(np.argmin(far)), int(f >= 12), f)
            readings.sheet(path, file, target, [12])
            self.assertEqual(cv2.imread(str(target)).shape[1], width)
            with self.assertRaisesRegex(ValueError, "these readings have the frames 0 to 36, not 37, 99"):
                readings.sheet(path, file, target, [3, 37, 99])

    def test_the_answer_is_drawn_over_the_reading(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(readings, "Reader", Stub):
            folder = Path(tmp)
            path, file, target, fitted = film(folder/"a.mp4", [walker(room(1), 20+8*k) for k in range(12)]), folder/"a.npz", folder/"a.png", folder/"drawn.npz"
            readings.read(path, file, say=lambda *a, **kw: None)
            marks = np.tile([W*.25, H*.5], (11, 33, 1))                       # Nothing was fitted for the last picture.
            marks[:, 15] = W*.75, H*.5
            good = dict(schema=readings.DRAWN, readings=hashlib.sha256(file.read_bytes()).hexdigest(), frames=np.arange(11.), marks=marks,
                        nearer=np.zeros((11, 4, 2)), faces=np.zeros((11, 2)))
            np.savez(fitted, **good)
            readings.sheet(path, file, target, [5, 11])
            plain = cv2.imread(str(target)).astype(int)
            readings.sheet(path, file, target, [5, 11], fitted=fitted)
            drawn, width = cv2.imread(str(target)).astype(int), plain.shape[1]//2
            zoom = 900/H
            spot = lambda x: drawn[int(H*.5*zoom), int(x*zoom)]               # noqa: E731
            np.testing.assert_allclose(spot(W*.75), [0, 255, 255], atol=30)     # The left wrist is a yellow dot.
            np.testing.assert_allclose(spot(W*.5), [0, 255, 255], atol=90)      # The line from the elbow to it.
            changed = np.abs(drawn-plain).max(-1) > 40
            self.assertGreater(changed[:, :width].sum(), 500)
            self.assertFalse(changed[100:, width:].any(), "only the words not fitted stand in the last one")
            for change, text in ((dict(readings="0"*64), "made from other readings"), (dict(schema="x"), "not the drawn.npz"), (dict(faces=np.zeros(3)), "damaged"),
                                 (dict(marks=np.full((11, 33, 2), np.nan)), "damaged"), (dict(frames=np.array({}, object)), "not the drawn.npz")):
                np.savez(fitted, **dict(good, **change))
                with self.assertRaisesRegex(ValueError, "--fitted drawn.npz: .*"+text):
                    readings.sheet(path, file, target, [5], fitted=fitted)
            bare = io.BytesIO()
            np.save(bare, np.zeros(3))
            for wrong in (b"", b"no zip", bare.getvalue()):
                fitted.write_bytes(wrong)
                with self.assertRaisesRegex(ValueError, "not the drawn.npz"):
                    readings.sheet(path, file, target, [5], fitted=fitted)

    def test_readings_of_another_rate_are_looked_at_by_the_frames_of_the_take(self):
        walls = [room(k) for k in range(2)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(readings, "Reader", Stub):
            path, file, target = film(Path(tmp)/"a.mp4", [walker(walls[k > 11], 20+8*(k % 12)) for k in range(24)]), Path(tmp)/"a.npz", Path(tmp)/"a.png"
            readings.read(path, file, say=lambda *a, **kw: None)
            with np.load(file) as data:
                held = dict(data)
            np.savez(file, **dict(held, fps=15., count=12, frames=held["frames"]/2, cuts=held["cuts"]//2))
            width = round(W*900/H)
            readings.sheet(path, file, target, [11, 12, 23])
            tiles, walls = cv2.imread(str(target)).astype(int), [cv2.resize(wall, (width, 900)) for wall in walls]
            near = [int(np.argmin([np.abs(tiles[:, k*width:(k+1)*width]-wall).mean() for wall in walls])) for k in range(3)]
            self.assertEqual(near, [0, 1, 1])
            with self.assertRaisesRegex(ValueError, "the frames 0 to 23, not 24"):
                readings.sheet(path, file, target, [24])

    def test_a_part_of_the_picture_can_be_enlarged(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(readings, "Reader", Stub):
            wall = room(0)
            path, file, target = film(Path(tmp)/"a.mp4", [walker(wall, 20+8*k) for k in range(8)]), Path(tmp)/"a.npz", Path(tmp)/"a.png"
            readings.read(path, file, say=lambda *a, **kw: None)
            x, y, w, h = W//2, H//4, W//4, H//2
            readings.sheet(path, file, target, [0, 1], part=(x, y, w, h))
            tiles = cv2.imread(str(target)).astype(int)
            wide = tiles.shape[1]//2
            self.assertEqual((tiles.shape[0], wide), (900, round(w*900/h)))
            whole = cv2.resize(wall[y:y+h, x:x+w], (wide, 900), interpolation=cv2.INTER_CUBIC).astype(int)
            other = cv2.resize(wall[:h, :w], (wide, 900), interpolation=cv2.INTER_CUBIC).astype(int)
            self.assertLess(np.abs(tiles[:, :wide]-whole).mean(), .6*np.abs(tiles[:, :wide]-other).mean())
            for part in ((0, 0, W+1, H), (-1, 0, 20, 20), (0, 0, 8, 8)):
                with self.assertRaisesRegex(ValueError, "--part has to lie in the picture"):
                    readings.sheet(path, file, target, [0], part=part)

    def test_cuts_before_the_start_are_not_in_this_part(self):
        walls = [room(k) for k in range(3)]
        pictures = [walker(walls[k//12], 20+8*(k % 12)) for k in range(36)]
        self.assertEqual(self.read(pictures, cuts=[.4, .8])[0]["cuts"], [12, 24])
        for start, cuts in ((.5, [9]), (.8, []), (.4, [12])):
            self.assertEqual(self.read(pictures, start=start, cuts=[.4, .8])[0]["cuts"], cuts)
        # Somebody who writes thousandths of a second means the same picture.
        for k in (20, 21, 22, 23):
            self.assertEqual(self.read(pictures, cuts=[round(k/30, 3)])[0]["cuts"], [k])

    def test_a_shaking_camera_is_held_still(self):
        wide = cv2.resize(room(4), (W+40, H+40))
        moves = np.round(8*np.sin(np.arange(16)[:, None]*[.9, .6])).astype(int)+10
        _, data = self.read([walker(wide[y:y+H, x:x+W], 40+6*k) for k, (x, y) in enumerate(moves)])
        spots = data["steady"]@[160, 200, 1.]
        still = spots[:, :2]/spots[:, 2:]-moves
        self.assertLess(np.abs(still-np.median(still, 0)).max(), 1.5)

    def test_the_size_of_the_whole_picture_is_kept_beside_the_cut_out_part(self):
        pictures = [walker(room(1), 20+8*k) for k in range(8)]
        for crop, part in ((None, (0, 0, W, H)), ((10, 100, 300, 320), (10, 100, 300, 320))):
            _, data = self.read(pictures, crop=crop)
            self.assertEqual((data["picture"].tolist(), data["crop"].tolist(), data["size"].tolist()), ([W, H], list(part), list(part[2:])))
            if hasattr(self, "loaded"):
                self.assertEqual((self.loaded["picture"], self.loaded["corner"]), ((W, H), part[:2]))

    def test_a_lost_background_is_not_taken_for_a_camera_that_stood_still(self):
        _, data = self.read([walker(room(1), 20+8*k) for k in range(12)], cuts=[])
        self.assertEqual((data["followed"].dtype, data["followed"].tolist()), (bool, [True]*12))
        # A bare wall: nothing to follow from the second picture on.
        wall = np.full((H, W, 3), 140, np.uint8)
        _, data = self.read([walker(wall, 20+8*k) for k in range(12)], cuts=[])
        self.assertEqual(data["followed"].tolist(), [True]+[False]*11)
        np.testing.assert_array_equal(data["steady"], np.tile(np.eye(3), (12, 1, 1)))
        # A background that is another one in every picture, in the middle of a shot. The next shot starts afresh.
        noise = np.random.default_rng(7).integers(0, 255, (6, H, W, 3), np.uint8)
        _, data = self.read([walker(room(1), 20+8*k) for k in range(6)]+[walker(noise[k], 20+8*(k+6)) for k in range(6)]+[walker(room(2), 20+8*k) for k in range(6)], cuts=[12/30])
        self.assertEqual(data["followed"].tolist(), [True]*6+[False]*6+[True]*6)

    def test_a_shot_that_is_given_up_says_whether_the_camera_went_that_far(self):
        far, rest = np.array([[[1., 0, x], [0, 1, 0], [0, 0, 1]] for x in (0, 1.5*H, 3*H)]), np.tile(np.eye(3), (3, 1, 1))
        for ways, before, after, way in ((far, [True]*3, [True]*3, [[-1.5*H, 0], [0, 0], [1.5*H, 0]]), (far, [True, False, False], [False]*3, None), (rest, [True]*3, [True]*3, None)):
            followed = list(before)
            still, went = readings.steadied(ways, (W, H), followed)
            np.testing.assert_array_equal(still, rest)
            self.assertEqual(followed, after)
            np.testing.assert_allclose(went, np.full((3, 2), np.nan) if way is None else way)

    def test_a_film_that_was_taken_upright_is_upright_in_both_ways_to_read_it(self):
        try:
            import imageio_ffmpeg
        except ImportError:
            self.skipTest("ffmpeg is not installed here")
        import subprocess
        from types import SimpleNamespace
        from ruyi_motion_reference import reference
        seen = []

        class Pose:
            def __init__(self, **options):
                pass

            __enter__ = lambda self: self  # noqa: E731
            __exit__ = lambda self, *error: None  # noqa: E731

            def process(self, image):
                seen.append(image.shape[:2])
                return SimpleNamespace(pose_landmarks=None)
        stub = SimpleNamespace(solutions=SimpleNamespace(pose=SimpleNamespace(Pose=Pose)))
        with tempfile.TemporaryDirectory() as tmp:
            lying, phone = Path(tmp)/"lying.mp4", Path(tmp)/"phone.mp4"
            film(lying, [room(1)]*6)
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-display_rotation", "90", "-i", str(lying), "-c", "copy", str(phone)], check=True)
            for path, size in ((lying, (H, W)), (phone, (W, H))):
                seen.clear()
                with patch.dict(sys.modules, mediapipe=stub), self.assertRaisesRegex(Exception, "person_not_tracked"):
                    reference.track_video(path, [0., .1])
                self.assertEqual(set(seen), {size}, path.name)
                reader, _ = readings.video(path)
                self.assertEqual(reader.read()[1].shape[:2], size)
                reader.release()

    def test_bad_input_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arguments, text in ((["read", tmp+"/no.mp4", "a.npz"], "No such video"), (["read", "a.mp4", "a.npz", "--passes", "best"], "passes are some of"),
                                    (["read", "a.mp4", "a.npz", "--crop", "1,2"], "crop needs")):
                with self.assertRaisesRegex(SystemExit, text):
                    readings.main(arguments)


if __name__ == "__main__":
    unittest.main()
