"""Real fits of several people of one invented film, one to four minutes each: how far apart they come out, and that nobody is bent to get there."""
import unittest

import numpy as np

import engine
from motion_quality import pose_tracks
import plugin
from test_motion_follow import JOINTS, NAMES, SK, seen_by, step
from test_motion_follow_room import RoomCase, filmed, flight, leap, stands, turned, walk


class FitCase(RoomCase):
    def fitted(self, source, **args):
        """One job through the worker, to the end. Gives its take and what the report says about the room."""
        self.studio.number += 1
        name = f"{self.studio.number:032x}"
        job = self.studio.home/"jobs"/name
        job.mkdir()
        plugin.save(job/"request.json", dict(name="motion_follow", args=dict(source=source, effort="draft", **args), expectedSources={}))
        plugin.save(job/"status.json", dict(id=name, state="running", stage="queued"))
        engine.work(job)
        status = plugin.read(job/"status.json")
        self.assertEqual(status["state"], "done", status)
        report = plugin.read(job/"follow.json")
        return name, engine.arrays(job/"motion.npz"), report

    def bent(self, take, motion):
        """Centimetres that arms and legs are off, each seen from its own pelvis."""
        ids = [NAMES.index(name) for name in JOINTS]
        a, b = (xyz[:, ids]-xyz[:, :1] for xyz in (take["posed_joints"], pose_tracks(*motion, SK, 30)["posed_joints"]))
        return 100*float(np.linalg.norm(a-b, axis=-1).mean())


class RoomFitTests(FitCase):
    def test_two_people_stand_as_far_apart_as_in_the_film(self):
        """1.89 m, at most 5 cm off, in both shots of a cut film. The first one is copied with a camera of its own, the second one is a tenth larger, is read from a part of the picture, and
        nobody says so. In the longer film of dev/film-studies/room.py it is 1.90 m and 1.92 m. By the size alone it was 1.88 and 2.00, and 0.4 m too near to the camera."""
        cut, path = 10, np.concatenate([stands(10), stands(10, (2.2, 1.5, 4.))])
        motion = tuple(v[4:24] for v in step(30))
        first = self.studio.read(filmed(motion, path, seed=3), cuts=[cut])
        one, a, _ = self.fitted(first)
        second = self.studio.read(filmed(turned(motion, 0, (1.89, 0, 0)), path, 1.1), (560, 0, 720, 854), cuts=[cut])
        _, b, report = self.fitted(second, cameraPath=f"jobs/{one}/lens.json")
        way = (b["root_positions"]-a["root_positions"])[:, [0, 2]]
        apart = np.linalg.norm(way, axis=1)
        for shot, frames in enumerate((slice(0, cut), slice(cut, None))):
            self.assertAlmostEqual(float(apart[frames].mean()), 1.89, delta=.05, msg=str((shot, apart)))
            row = report["film"]["shots"][shot]["room"]
            self.assertEqual((row["placedBy"], row["people"][0]["job"]), ("floor", one))
            self.assertAlmostEqual(row["people"][0]["apartMetres"][1], float(apart[frames].mean()), delta=.006)
            self.assertAlmostEqual(row["size"], 1.1, delta=.06)
        self.assertLess(self.bent(b, motion), 4.)


class KnownFirstFitTests(FitCase):
    """The first person is known, so only the second one is fitted."""

    def known(self, motion, path):
        film = filmed(motion, path, seed=3, outline=True)
        readings = self.studio.read(film)
        return film, self.studio.known(film, path, readings, motion[1])

    def test_a_smaller_person_is_not_bent_into_the_room(self):
        """The feet belong to one distance and the size to another one. Before, the knees gave way and the trunk leaned back by half a metre: 17 cm off in the mean."""
        path, motion = stands(14), tuple(v[8:22] for v in step(30))
        _, job = self.known(motion, path)
        second = turned(motion, 0, (1.89, 0, 0))
        _, take, report = self.fitted(self.studio.read(filmed(second, path, .9)), cameraPath=f"jobs/{job}/lens.json")
        self.assertLess(self.bent(take, second), 4.)
        off = (take["root_positions"]-second[1])[:, [0, 2]].mean(0)
        self.assertLess(float(np.linalg.norm(off)), .07, off)
        self.assertTrue(report["film"]["shots"][0]["room"]["trusted"])

    def test_somebody_on_the_arms_of_another_hangs_in_the_air(self):
        """Before, this one stood on the floor with bent knees, or somewhere between."""
        path, motion = stands(14), tuple(v[8:22] for v in step(30))
        _, job = self.known(motion, path)
        up = turned(motion, 0, (.5, .9, .3))
        _, take, report = self.fitted(self.studio.read(filmed(up, path)), cameraPath=f"jobs/{job}/lens.json")
        self.assertLess(float(abs(take["root_positions"]-up[1]).mean(0).max()), .05)
        self.assertLess(self.bent(take, up), 4.)
        self.assertEqual((report["film"]["shots"][0]["room"]["offFloorFrames"], report["film"]["shots"][0]["room"]["trusted"]), ([[0, 14]], False))

    def test_a_child_on_the_arms_of_another_hangs_where_it_was(self):
        """0.6 times as large, the feet 0.9 m above the floor, and somebody gave the size. The feet hung at 1.51 m, and nothing was told."""
        path, motion = stands(14), tuple(v[8:22] for v in step(30))
        _, job = self.known(motion, path)
        child = turned(motion, 0, (.3, 0, .25))
        film = filmed(child, path, .6)
        film.points[..., :2] += seen_by(film.marks+[0, .9, 0], path)[0]-seen_by(film.marks, path)[0]
        _, take, report = self.fitted(self.studio.read(film), cameraPath=f"jobs/{job}/lens.json", proportions=dict(whole=.6))
        ids = [NAMES.index(name) for name in ("LeftToeBase", "RightToeBase")]
        np.testing.assert_allclose(take["posed_joints"][:, ids, 1].min(1), .93, atol=.05)
        feet = child[1].mean(0)*[1, 0, 1]
        off = (take["root_positions"]-(feet+(child[1]-feet)*.6))[:, [0, 2]].mean(0)                              # In the mean: the steps of the take are as long as those of the engine's body.
        self.assertLess(float(np.linalg.norm(off)), .04, off)
        self.assertLess(self.bent(take, child), 4.)
        room = report["film"]["shots"][0]["room"]
        self.assertEqual((room["offFloorFrames"], room["placedBy"]), ([[0, 14]], "given"))
        self.assertTrue(any("0.9 m above the floor of this room at the frames 0 to 13" in row["text"] for row in report["look"]))

    def test_somebody_who_is_lifted_for_a_moment_is_no_jumper(self):
        """0.8 m up and held there, two thirds of a second in all. Taken for a jump the copy stood up to 0.35 m aside meanwhile."""
        path, up = stands(34), leap(flight(34, 20, .8))
        _, job = self.known(tuple(v[:34] for v in walk(41, 0.)), path)
        lifted = turned(up, 0, (1.4, 0, 0))
        _, take, report = self.fitted(self.studio.read(filmed(lifted, path)), cameraPath=f"jobs/{job}/lens.json")
        room = report["film"]["shots"][0]["room"]
        (first, last), = room["offFloorFrames"]
        self.assertTrue(abs(first-7) <= 3 and abs(last-27) <= 3 and not room["trusted"], room)
        off = np.linalg.norm(take["root_positions"]-lifted[1], axis=1)
        self.assertLess(float(off.max()), .2, off.round(2))
        self.assertLess(self.bent(take, lifted), 5.)

    def test_a_reading_that_jumps_onto_the_other_one_pulls_nobody_along(self):
        """Two people pass each other, and for ten pictures afterwards the reading is on the wrong one. Before, the copy went 1.8 m aside with it and slid 6 cm."""
        path, a, b = stands(40), turned(walk(), 90, (.945, 0, .5)), turned(walk(), -90, (.945, 0, -.6))
        first, job = self.known(a, path)
        film = filmed(b, path)
        film.points[:, 24:34] = first.points[:, 24:34]+np.random.default_rng(1).normal(0, 1.5, first.points[:, 24:34].shape)*[1, 1, 0, 0, .01, .01, .01]
        _, take, report = self.fitted(self.studio.read(film), cameraPath=f"jobs/{job}/lens.json")
        off = np.linalg.norm((take["root_positions"]-b[1])[:, [0, 2]], axis=1)
        self.assertLess(float(off[[*range(22), *range(36, 40)]].max()), .06, off)
        self.assertLess(float(off.max()), .25, off)
        self.assertLess(report["shots"][0]["slidesCm"], 1.)
        self.assertEqual(report["film"]["shots"][0]["room"]["people"][0]["sameReadingFrames"], list(range(24, 34)))


if __name__ == "__main__":
    unittest.main()
