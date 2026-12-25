"""The ruler for edits of clips: its list, what it calls worse, and that it runs."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import motion_bench_edits as edits

HERE = Path(__file__).resolve().parent


class EditTests(unittest.TestCase):
    def setUp(self):
        self.clips = edits.clips()
        if not self.clips:
            # On GitHub they come with the wheel. A ruler that is skipped there would be green for nothing.
            self.assertFalse(os.getenv("GITHUB_ACTIONS"), "The sample clips of Kimodo are missing")
            self.skipTest("Kimodo sample clips are not installed")

    def test_the_list_is_the_one_that_was_agreed_and_no_engine_has_a_part_in_it(self):
        rows = edits.asked(self.clips)
        self.assertEqual((len(rows), edits.digest(rows)), (edits.COUNT, edits.LIST))
        self.assertEqual({row["kind"] for row in rows}, set(edits.KINDS))
        self.assertEqual(sum(len({"palm" in pose["leftHand" if row["side"] == "left" else "rightHand"] for pose in row["poses"]}) == 2 for row in rows if row["kind"] == "hand") > 100, True)
        done = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", "import sys, motion_bench_edits as e; e.asked(e.clips(), 5); print(*sorted(m for m in sys.modules if m.startswith(('motion_', 'compose', 'plugin', 'engine'))))"],
                              cwd=HERE, capture_output=True, text=True, encoding="utf8")
        self.assertEqual(done.stdout.split(), ["motion_bench", "motion_bench_edits"], done.stderr)

    def made(self, **more):
        """One edit of the hips and one of a foot, on a clip in which nothing moves."""
        rows = [dict(kind="hips", clip=0, side="left", poses=[], sha="a"), dict(kind="near", clip=0, side="left", poses=[], sha="b")]
        still = np.zeros((edits.LONG, 10))
        still[:, 6:8] = 1.
        return dict(dict(rows=rows, refused={}, clips=still[None], frames=np.stack([still, still]), marks=np.zeros((2, 13))), **more)

    def test_each_kind_of_harm_is_seen_and_what_was_asked_for_is_none(self):
        worse = lambda new, old=None: {rule: [row[1:4] for row in found] for rule, found in edits.judged(old or self.made(), new).items() if found}  # noqa: E731
        self.assertEqual(worse(self.made()), {})

        def marked(n, index, value):
            marks = np.zeros((2, 13))
            marks[n, index] = value
            return marks

        def framed(n, rows):
            frames = self.made()["frames"].copy()
            for f, column, value in rows:
                frames[n, f, column] = value
            return frames
        toe, foot = edits.WATCHED.index("LeftToeBase"), edits.WATCHED.index("LeftFoot")
        self.assertEqual(worse(self.made(marks=marked(0, toe, .5))), {"unmentioned part turned": [(0, "hips", "LeftToeBase")]})
        self.assertEqual(worse(self.made(marks=marked(0, 6+foot, 5.))), {"unmentioned part moved": [(0, "hips", "LeftFoot")]})
        self.assertEqual(worse(self.made(marks=marked(1, foot, 30.))), {})                                    # This foot was to turn.
        self.assertEqual(worse(self.made(marks=marked(1, 12, 1.5))), {"farther from what was asked": [(1, "near", "left")]})
        self.assertEqual(worse(self.made(refused={"1": "no"})), {"refused": [(1, "near", "new")]})
        # A pose of which only the legs are borrowed has nothing to do with the hands.
        for part, seen in (("lower-body", {"unmentioned part turned": [(1, "pose", "LeftHand")]}), ("fullbody", {})):
            borrowed = self.made(marks=marked(1, edits.WATCHED.index("LeftHand"), 40.))
            borrowed["rows"][1] = dict(kind="pose", clip=0, side="left", poses=[dict(pose=dict(bodyPart=part))], sha="b")
            self.assertEqual(worse(borrowed), seen)
        snap = self.made(frames=framed(1, [(50, toe, 12.)]))
        self.assertEqual(worse(snap), {"snap": [(1, "near", "LeftToeBase")]})
        self.assertEqual(worse(snap, self.made(frames=framed(1, [(42, toe, 12.)]))), {})                      # As fast as before, a few frames later.
        self.assertEqual(worse(snap, self.made(frames=framed(1, [(30, toe, 12.)]))), {"snap": [(1, "near", "LeftToeBase")]})
        self.assertEqual(worse(self.made(frames=framed(0, [(20, 6, -.9), (20, 8, 25.)]))), {"toes in the floor": [(0, "hips", "LeftToeBase")]})
        self.assertEqual(worse(self.made(frames=framed(0, [(20, 6, -.9), (20, 8, 1.)]))), {})                 # Flat toes of a foot that stands too low.

    def test_an_engine_gives_the_same_numbers_twice_and_another_one_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp)/"one.npz", Path(tmp)/"two.npz"
            for path in (one, two):
                subprocess.run([sys.executable, "-B", "-X", "utf8", "motion_bench_edits.py", "run", str(path), "--count", "24"], cwd=HERE, check=True, capture_output=True)
            found = edits.load(two)
            self.assertEqual((len(found["rows"]), found["refused"]), (24, {}))
            # The palm and the sole are where the request puts them. The wrist is 9 cm off, and a palm that slips would not show in that.
            for kind, most in (("hand", .1), ("near", 1.5)):          # A foot that rolls inwards in the clip is a little higher at its ankle.
                self.assertLess(max(found["marks"][n, 12] for n, row in enumerate(found["rows"]) if row["kind"] == kind), most)

            def said(*more):
                with contextlib.redirect_stdout(io.StringIO()) as text, self.assertRaises(SystemExit) as end:
                    edits.main(["judge", str(one), str(two), *more])
                return bool(end.exception.code), text.getvalue()
            self.assertEqual(said("--same")[0], False)
            data = dict(np.load(two))
            data["rows"] = np.array(str(data["rows"]).replace(found["rows"][5]["sha"], "0"*16))
            np.savez(two, **data)
            self.assertEqual((said()[0], said("--same")[0]), (False, True))
            self.assertIn("Not the same: 5", said("--same")[1])


if __name__ == "__main__":
    unittest.main()
