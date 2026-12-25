"""The ruler for copied films: what it measures against the truth, and what it calls worse. The films themselves take minutes and are fitted by hand."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import motion_bench_film as film
import motion_follow
import motion_keys_solve as keys
from motion_quality import pose_tracks

SK = compose.skeleton(77)
NAMES = list(SK.bone_order_names)


def standing(frames=40):
    r = np.tile(np.asarray(keys.preset("stand")["joints"], float), (frames, 1, 1, 1))
    r[:, NAMES.index("RightArm")] = r[:, NAMES.index("RightArm")] @ Rotation.from_euler("x", np.linspace(0, 40, frames)[:, None], degrees=True).as_matrix()
    return r, np.tile([0., float(keys.preset("stand")["height"]), 0.], (frames, 1))


class FilmRulerTests(unittest.TestCase):
    def test_a_copy_is_held_against_the_truth_wherever_it_stands(self):
        r, p = standing()
        truth = pose_tracks(r, p, SK, 30)
        ruled = lambda r, p, ends=(40,): film.measured(pose_tracks(r, p, SK, 30), truth, NAMES, list(ends))  # noqa: E731
        good = dict.fromkeys(film.LIMITS, 0.)
        self.assertEqual(ruled(r, p), good)
        turn = Rotation.from_euler("y", 70, degrees=True).as_matrix()
        away = r.copy()
        away[:, 0] = turn @ r[:, 0]
        self.assertEqual(ruled(away, p @ turn.T+[3., 0, -2.]), good)                          # No film tells where on the earth it was made.
        # Every kind of harm has a number of its own. A forearm three degrees off is what the ruler has to call worse.
        bent = r.copy()
        for side in ("Left", "Right"):
            j = NAMES.index(side+"ForeArm")
            bent[:, j] = Rotation.from_euler("z", 3 if side == "Left" else -3, degrees=True).as_matrix() @ r[:, j]
        off = ruled(bent, p)
        self.assertGreater(off["joint95Cm"], film.LIMITS["joint95Cm"])
        self.assertAlmostEqual(ruled(r, p+[0, .02, 0])["pelvisHeightCm"], 2., places=1)
        self.assertAlmostEqual(ruled(r, p+np.linspace(0, .1, 40)[:, None]*[1, 0, 0])["feetSlideCm"], 20., delta=.2)      # Both feet.
        # Somebody who hops and lands a metre beside is not the same movement, though every joint is where the pelvis expects it.
        self.assertAlmostEqual(ruled(r, p+np.clip(np.arange(40)-10, 0, 10)[:, None]*[.1, 0, 0])["pelvisWayCm"], 100., delta=1.)
        spun = r.copy()
        spun[20:, NAMES.index("LeftArm")] = r[20:, NAMES.index("LeftArm")] @ Rotation.from_euler("x", 40, degrees=True).as_matrix()
        self.assertEqual(ruled(spun, p)["spinningFrames"], 1)

    def test_worse_and_other_are_two_answers(self):
        row = dict(jointMedianCm=1.5, joint95Cm=4., pelvisHeightCm=1., pelvisWayCm=5., feetSlideCm=1., spinningFrames=0, sha=dict(motion="a", lens="b", report="c"))
        found = lambda **more: dict(drawn=dict(lift="x"), films=dict(lift=dict(copy.deepcopy(row), **more)))  # noqa: E731
        self.assertEqual(film.judged(found(), found()), ({}, {}))
        self.assertEqual(film.judged(found(), found(sha=dict(motion="z", lens="b", report="c"))), ({}, dict(lift=["motion"])))
        self.assertEqual(film.judged(found(), found(jointMedianCm=1.79, joint95Cm=4.9, pelvisHeightCm=1.4, feetSlideCm=1.9))[0], {})
        self.assertEqual(film.judged(found(), found(jointMedianCm=1.9, spinningFrames=1))[0], dict(lift=["jointMedianCm 1.5 -> 1.9", "spinningFrames 0 -> 1"]))
        self.assertEqual(film.judged(found(jointMedianCm=1.9), found())[0], {})                                          # Better is not worse.
        with self.assertRaisesRegex(SystemExit, "did not get the same film"):
            film.judged(dict(found(), drawn=dict(lift="y")), found())
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ("old.json", "new.json")]
            for path, more in zip(paths, ({}, dict(sha=dict(motion="z", lens="b", report="c")))):
                path.write_text(json.dumps(found(**more)), "utf8")
            for same, code in (([], False), (["--same"], True), (["--same", "--but", "lift:lens"], True), (["--same", "--but", "lift:motion"], False)):
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as end:
                    film.main(["judge", *map(str, paths), *same])
                self.assertEqual(end.exception.code, code)

    def test_the_films_are_what_their_names_say(self):
        with tempfile.TemporaryDirectory() as tmp:
            film.draw(Path(tmp))
            self.assertEqual({path.name for path in Path(tmp).iterdir()}, {name+end for name in film.NAMES for end in (".npz", ".truth.npz")})
            facts = {}
            for name in film.NAMES:
                readings = motion_follow.load(Path(tmp)/f"{name}.npz")
                facts[name] = [motion_follow.film_rows(motion_follow.cut_out(readings, k), [760.])[1] for k in range(len(readings["shots"]))]
        self.assertEqual({name: len(rows) for name, rows in facts.items() if len(rows) > 1}, dict(cut=2))
        self.assertEqual({name for name, rows in facts.items() if any(sum(row["legsOutsideSeconds"].values()) for row in rows)}, {"seated"})
        self.assertEqual({name for name, rows in facts.items() if any(row["cameraDegrees"] for row in rows)}, {"hand-held"})
        self.assertFalse([name for name, rows in facts.items() if any(row["otherPersonFrames"] for row in rows)])


if __name__ == "__main__":
    unittest.main()
