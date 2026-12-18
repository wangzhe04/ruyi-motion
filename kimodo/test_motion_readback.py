import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import motion_keys_solve as solver
import motion_readback as back
from motion_quality import pose_tracks

SK = compose.skeleton(77)


def body(frames=20, at=(0., 1., 0.), yaw=0., to=None):
    r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (frames, 1, 1, 1))
    r[:, 0] = Rotation.from_euler("y", yaw, degrees=True).as_matrix() @ r[:, 0]
    p = np.linspace(at, at if to is None else to, frames)
    return pose_tracks(r, p, SK, 30)


def box(name, lo, hi, **extra):
    return dict(name=name, boxMin=list(lo), boxMax=list(hi), **extra)


class ReadbackTest(unittest.TestCase):
    def test_a_stand_reads_as_a_stand(self):
        row = back.describe(body(), SK, [5], names=["stand"], supports=[["left-foot@ground", "right-foot@ground"]])[0]
        self.assertEqual((row["frame"], row["name"]), (5, "stand"))
        for words in ("pelvis 1.00 high", "faces 0", "weight over left foot and right foot", "L foot on floor", "R hand hip height"):
            self.assertIn(words, row["body"])
        self.assertRegex(row["body"], r"L foot on floor [^;]*left")
        self.assertRegex(row["body"], r"R hand [^;]*right")
        self.assertLess(len(row["body"]), 420)

    def test_left_stays_left_when_the_body_turns(self):
        a = back.describe(body(), SK, [0])[0]["body"]
        for yaw in (90, 180, -135):
            b = back.describe(body(yaw=yaw), SK, [0])[0]["body"]
            self.assertEqual(a.split("; ")[2:], b.split("; ")[2:], yaw)
            self.assertIn(f"faces {yaw}", b.replace("faces -180", "faces 180"))

    def test_weight_names_what_carries_it(self):
        moved = back.describe(body(), SK, [0], supports=[["right-foot@step"]])[0]["body"]
        self.assertIn("outside right foot", moved)
        self.assertIn("sits on seat", back.describe(body(), SK, [0], supports=[["pelvis@seat"]])[0]["body"])
        self.assertIn("nothing carries the body", back.describe(body(), SK, [0], supports=[[]])[0]["body"])

    def test_head_in_the_roof_is_found_and_a_free_body_is_not(self):
        tracks = body()
        top = float(tracks["posed_joints"][0, :, 1].max())
        rows = back.clearance(tracks, SK, [box("roof", (-1, top-.1, -1), (1, top+.2, 1))])
        self.assertEqual({r["part"] for r in rows}, {"head"})
        self.assertEqual((rows[0]["startFrame"], rows[0]["endFrame"]), (0, 20))
        self.assertIn("head is", back.warn(rows)[0])
        self.assertRegex(back.warn(rows)[0], r"shortest way out is 0\.\d\d m down")
        low, clear = body(at=(0., 1.+rows[0]["moveMetres"][1]-.001, 0.)), [box("roof", (-1, top-.1, -1), (1, top+.2, 1))]
        self.assertEqual(back.clearance(low, SK, clear), [])
        self.assertEqual(back.clearance(tracks, SK, [box("roof", (-1, top+.15, -1), (1, top+.3, 1))]), [])
        self.assertEqual(back.clearance(tracks, SK, [box("wall", (2, 0, -1), (2.2, 2, 1))]), [])

    def test_walking_through_a_wall_gives_its_frames(self):
        rows = back.clearance(body(61, (0, 1, 0), to=(0, 1, 3)), SK, [box("wall", (-2, 0, 1.4), (2, 2, 1.6))])
        torso = next(r for r in rows if r["part"] == "torso")
        self.assertTrue(20 < torso["startFrame"] < torso["peakFrame"] < torso["endFrame"] < 40)

    def test_a_declared_seat_may_give_way_but_not_hold_the_body_inside(self):
        tracks, hips = body(), 1.
        poses = [dict(frame=0, support=["pelvis@seat"])]
        soft = [box("seat", (-.3, .5, -.3), (.3, hips-.07, .3))]
        torso = lambda rows: [r for r in rows if r["part"] == "torso"]  # noqa: E731
        self.assertTrue(torso(back.clearance(tracks, SK, soft)))
        self.assertFalse(torso(back.clearance(tracks, SK, soft, poses)))
        self.assertTrue(torso(back.clearance(tracks, SK, [box("seat", (-.3, .5, -.3), (.3, hips+.1, .3))], poses)))

    def test_a_turning_door_is_checked_where_it_is(self):
        door = [dict(name="door", origin=[.9, 0, .5], keys=[dict(frame=0, degrees=0), dict(frame=19, degrees=90)])]
        moving = solver.object_tracks(door, 20)
        # Closed it stands in front of the body. Open it has left to the side.
        leaf = box("leaf", (-.9, 0, .45), (.9, 2, .5), object="door")
        rows = back.clearance(body(20, (0, 1, .45)), SK, [leaf], objects=moving)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["startFrame"], 0)
        self.assertLess(max(r["endFrame"] for r in rows), 20)
        self.assertRegex(" ".join(back.warn(rows)), r"shortest way out is (0\.\d\d m towards [+-][XZ]|by \[)")

    def test_a_crab_is_told_to_turn(self):
        crab = back.sideways(body(61, (0, 1, 0), to=(1.5, 1, 0)), SK)
        self.assertEqual([(r["facing"], r["heading"]) for r in crab], [(0, 90)])
        for yaw, to in ((90, (1.5, 1, 0)), (0, (0, 1, 1.5)), (0, (0, 1, -1.5)), (0, (.2, 1, 0))):
            self.assertEqual(back.sideways(body(61, (0, 1, 0), yaw=yaw, to=to), SK), [], (yaw, to))
        self.assertIn("walks sideways", back.acting(body(61, (0, 1, 0), to=(1.5, 1, 0)), SK)[0][0])

    def test_even_beats_are_named_and_uneven_ones_are_not(self):
        def swing(frames):
            """The whole body stops at each frame."""
            at = np.interp(np.arange(frames[-1]+1), frames, np.arange(len(frames)))
            at = np.floor(at)+(1-np.cos(np.pi*(at % 1)))/2
            p = np.zeros((len(at), 3))
            p[:, 1], p[:, 2] = 1., .3*at
            r = np.tile(np.asarray(solver.preset("stand")["joints"], float), (len(at), 1, 1, 1))
            return pose_tracks(r, p, SK, 30)
        even, uneven = swing([0, 15, 30, 45, 60, 75, 90, 105]), swing([0, 8, 44, 52, 66, 112, 121, 160])
        self.assertLess(back.rhythm(even, SK)["spread"], .2)
        self.assertGreater(back.rhythm(uneven, SK)["spread"], .42)
        self.assertIn("rhythm is even", " ".join(back.acting(even, SK)[0]))
        self.assertNotIn("rhythm", " ".join(back.acting(uneven, SK)[0]))
        self.assertIsNone(back.rhythm(body(20), SK))

    def test_mistakes_get_one_line(self):
        for rows, text in (([box("a", (0, 0, 0), (0, 1, 1))], "smaller"), ([box("a", (0, 0, 0), (1, 1, 1))]*2, "twice"),
                           ([box("a", (0, 0, 0), (1, 1, 1), object="door")], "not in objects")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                back.validate(rows)


if __name__ == "__main__":
    unittest.main()
