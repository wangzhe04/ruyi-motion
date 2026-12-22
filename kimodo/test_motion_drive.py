"""Doors and drawers that move because of a hand: motion, forces and what the report says about impossible ones."""
import math
import unittest

import numpy as np

import motion_drive as drive
import motion_kit

DOOR = motion_kit.Kit(dict(preset="sedan")).part("door")
FREE = []


def run(strokes, windows, frames=70, at=0., row=DOOR):
    part = drive.Part(row)
    track, loads = drive.run(part, strokes, windows, frames, drive.amount(part, at))
    return np.array(track)*part.unit, np.array(loads)


def speeds(q):
    return np.diff(q)*drive.FPS


class DriveTests(unittest.TestCase):
    def test_pulled_then_let_go_it_coasts_into_its_stop(self):
        q, loads = run([dict(to="stop", startFrame=10, endFrame=40)], [(5, 24)])
        self.assertEqual(np.ptp(q[:11]), 0.)
        self.assertAlmostEqual(q[-1], DOOR["mechanism"]["stops"][0], delta=1.5)
        v = speeds(q)
        # Nobody is on it from frame 24 on: it only slows down, gently at first, and stands.
        self.assertTrue((np.diff(v[24:]) < 1e-6).all(), v[24:])
        self.assertEqual(np.abs(loads[24:]).max(), 0.)
        self.assertLess(np.abs(np.diff(v[23:36])).max(), 12.)
        self.assertLess(np.abs(loads).max()/.95, 90.)

    def test_a_pull_to_the_latch_is_fastest_at_its_end(self):
        q, loads = run([dict(to="closed", startFrame=5, endFrame=33)], [(0, 40)], at=46)
        v = -speeds(q)
        shut = int(np.flatnonzero(q < .5)[0])
        self.assertAlmostEqual(shut, 33, delta=1)
        self.assertGreater(v[shut-3:shut].mean(), 1.2*v[5:shut].mean())
        # The edge of the door comes with one to two and a half metres a second, and the latch holds it.
        self.assertTrue(1. < math.radians(v[shut-2])*DOOR["mechanism"]["lengthMetres"] < 2.6)
        self.assertEqual(np.abs(q[shut+1:]).max(), 0.)

    def test_a_door_is_asked_for_no_more_than_it_can(self):
        """The farthest opening is a stop. A number beyond it, or one for the other side, is refused in words."""
        poses = [dict(frame=0), dict(frame=40)]
        on = [dict(joint="left-hand", object="door", startFrame=0, endFrame=41)]
        for strokes, text in (([dict(to=100, startFrame=5, endFrame=33)], "opens 62 degrees at most"),
                              ([dict(to=60, startFrame=2, endFrame=18), dict(to=-60, startFrame=20, endFrame=38)], "the other side")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                drive.expand([dict(DOOR, drive=dict(strokes=strokes))], poses, on, 41)
        with self.assertRaisesRegex(ValueError, "opens 62 degrees at most"):
            drive.expand([dict(DOOR, drive=dict(at=90, strokes=[dict(to="closed", startFrame=5, endFrame=33)]))], poses, on, 41)
        keys = drive.expand([dict(DOOR, drive=dict(strokes=[dict(to="open+40", startFrame=5, endFrame=33)]))], poses, on, 41)["objects"][0]["keys"]
        self.assertLessEqual(max(abs(key["degrees"]) for key in keys), 62.01)

    def test_a_thrown_door_shuts_by_itself(self):
        q, _ = run([dict(to="closed", startFrame=5, endFrame=33, style="brisk")], [(0, 18)], at=46)
        v = -speeds(q)
        self.assertAlmostEqual(int(np.flatnonzero(q < .5)[0]), 33, delta=2)
        self.assertTrue((np.diff(v[19:30]) < 1e-6).all())

    def test_time_follows_from_force_when_no_end_is_given(self):
        ends = {}
        for style, newtons in drive.STYLES.items():
            q, loads = run([dict(to="closed", startFrame=5, style=style)], [(0, 90)], 90, 46)
            ends[style] = int(np.flatnonzero(q < .5)[0])
            # Getting out of the stop takes the same for everybody.
            self.assertLess(np.abs(loads[q < 41.]).max()/(.85*1.08), newtons+1.)
        self.assertTrue(ends["gentle"] > ends["normal"] > ends["brisk"])

    def test_drawer_and_sliding_door(self):
        drawer = motion_kit.Kit(dict(preset="drawer")).part("drawer")
        q, _ = run([dict(to="open", startFrame=3, endFrame=30)], [(0, 40)], 40, row=drawer)
        self.assertAlmostEqual(q[-1], drawer["mechanism"]["limit"], delta=.01)
        side = motion_kit.Kit(dict(preset="van", row="rear", measures=dict(slides=1))).part("door")
        keys = drive.expand([dict(side, drive=dict(strokes=[dict(to="open", startFrame=3, endFrame=45)]))], [dict(frame=0), dict(frame=59)],
                            [dict(joint="left-hand", object="door", startFrame=0, endFrame=50)], 60)["objects"][0]["keys"]
        places = np.array([key["position"] for key in keys])
        # First away from the car, then back along it.
        self.assertGreater(places[:, 0].max(), .1)
        half = places[len(places)//4]
        self.assertGreater(half[0]/.13, -half[2])

    def test_words_and_mistakes(self):
        poses, on = [dict(frame=0), dict(frame=59)], [dict(joint="left-hand", object="door", startFrame=0, endFrame=60)]
        for strokes, text in (([dict(to=40, startFrame=10, endFrame=30), dict(to=0, startFrame=20)], "the stroke before ends at 30"),
                              ([dict(to=40, startFrame=10, endFrame=90)], "the clip has 60 frames")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                drive.expand([dict(DOOR, drive=dict(strokes=strokes))], poses, on, 60)
        with self.assertRaisesRegex(ValueError, "drive or keys, not both"):
            drive.expand([dict(DOOR, keys=[dict(frame=0, degrees=0)], drive={})], poses, on, 60)
        # A plain object without a kit gets the sign of its first stroke.
        row = drive.expand([dict(name="gate", drive=dict(strokes=[dict(to=-60, startFrame=5, endFrame=40)]))], poses, [dict(on[0], object="gate")], 60)["objects"][0]
        self.assertAlmostEqual(row["keys"][-1]["degrees"], -60., delta=.5)

    def test_the_body_leans_against_the_pull(self):
        place = [round(a-b, 4) for a, b in zip(motion_kit.Kit(dict(preset="sedan")).anchors["handle-outside"]["position"], DOOR["origin"])]
        hand = dict(position=place, space="door")
        poses = [dict(frame=f, support=["left-foot@ground"], pelvis=dict(position=[.5, 1., -.5]), leftHand=dict(hand)) for f in (0, 14, 30)]
        on = [dict(joint="left-hand", object="door", startFrame=0, endFrame=31)]
        drive.expand([dict(DOOR, drive=dict(strokes=[dict(to="stop", startFrame=8, endFrame=34)]))], poses, on, 50)
        self.assertEqual(poses[0]["pelvis"]["position"], [.5, 1., -.5])
        # The door comes towards +x, so the hips go there a little too. Nothing goes up or down.
        self.assertTrue(.01 < poses[1]["pelvis"]["position"][0]-.5 < .061 and poses[1]["pelvis"]["position"][1] == 1.)

    def test_a_part_without_a_way_is_refused_and_a_slider_has_one_way(self):
        poses, on = [dict(frame=0), dict(frame=59)], [dict(joint="left-hand", object="door", startFrame=0, endFrame=60)]
        slide = dict(name="door", axis=[0, 0, 1], mechanism=dict(kind="slider", kilograms=8, limit=.4))
        plain = dict(name="door", mechanism=dict(kilograms=20))
        for row, given, text in (
                (slide, dict(strokes=[dict(to=-.3, startFrame=5, endFrame=25)]), "asks for -0.3. A slider opens along its axis"),
                (dict(plain, mechanism=dict(opens=1)), dict(strokes=[dict(to=-60, startFrame=5, endFrame=25)]), "opens with \\+ degrees, and the drive asks for -60"),
                (dict(slide, axis=[0, 0, 0]), {}, "'door'.axis must not be zero"),
                (dict(plain, axis=[0, 0, 0]), {}, "'door'.axis must not be zero"),
                (dict(slide, mechanism=dict(kind="slider", path=[[0, 0, 0], [0, 0, 1], [0, 0, 1]])), {}, "same place twice in a row")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                drive.expand([dict(row, drive=given)], poses, on, 60)
        # A gate that stands open to the negative side at first shuts from there.
        keys = drive.expand([dict(plain, drive=dict(at=-40, strokes=[dict(to="closed", startFrame=5, endFrame=40)]))], poses, on, 60)["objects"][0]["keys"]
        self.assertAlmostEqual(keys[0]["degrees"], -40.)


def told(keys, windows, limbs=None, frames=60, row=DOOR):
    """The report on hand-written keys."""
    import motion_keys_solve as solver
    row = dict(row, keys=keys)
    tracks = solver.object_tracks([row], frames)
    turned, at = tracks["door"]
    place = at+(turned @ np.array([.085, .85, -.95]))
    contacts = [dict(joint="left-hand", object="door", startFrame=a, endFrame=b) for a, b in windows]
    return drive.report([row], tracks, {"left-hand": place, "right-hand": place, "left-foot": place, "right-foot": place}, contacts)


class ReportTests(unittest.TestCase):
    def test_a_driven_door_has_nothing_to_hide(self):
        poses, on = [dict(frame=0), dict(frame=69)], [dict(joint="left-hand", object="door", startFrame=5, endFrame=24)]
        keys = drive.expand([dict(DOOR, drive=dict(strokes=[dict(to="stop", startFrame=10, endFrame=40)]))], poses, on, 70)["objects"][0]["keys"]
        rows, notes = told(keys, [(5, 24)], frames=70)
        self.assertEqual(notes, [])
        self.assertTrue(20 < rows[0]["forceNewtons"] < 100 and rows[0]["by"] == "left-hand" and 0 < rows[0]["handMetresPerSecond"] < 2)

    def test_what_no_hand_can_have_done_is_named(self):
        for keys, windows, text in (
                ([dict(frame=5, degrees=0), dict(frame=35, degrees=-45)], [(20, 40)], "moves by itself from frame .*before a hand is on it at frame 20"),
                ([dict(frame=5, degrees=0), dict(frame=35, degrees=-45)], [], "moves by itself"),
                ([dict(frame=5, degrees=0), dict(frame=11, degrees=-45)], [(0, 40)], "takes [0-9]+ N of the left hand"),
                ([dict(frame=0, degrees=0), dict(frame=20, degrees=-30, ease="linear"), dict(frame=28, degrees=-52, ease="linear"), dict(frame=50, degrees=-52)], [(0, 18)], "stops dead at frame"),
                ([dict(frame=0, degrees=0), dict(frame=20, degrees=-8), dict(frame=40, degrees=-40)], [(0, 20)], "gets faster at frame .* while nobody is on it"),
                ([dict(frame=0, degrees=-50), dict(frame=30, degrees=-2)], [(0, 60)], "ends 2.0 degrees open and is not shut"),
                ([dict(frame=0, degrees=-50), dict(frame=50, degrees=-3), dict(frame=59, degrees=0)], [(0, 60)], "would not click shut")):
            with self.subTest(text):
                self.assertRegex(" ".join(told(keys, windows)[1]), text)
        # A motor may do what a hand cannot.
        own = dict(DOOR, mechanism=dict(DOOR["mechanism"], powered=True))
        self.assertEqual(told([dict(frame=5, degrees=0), dict(frame=45, degrees=-45)], [], row=own)[1], [])


if __name__ == "__main__":
    unittest.main()
