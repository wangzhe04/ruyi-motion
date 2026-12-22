"""Beats, counts and words become frames, and an accent stops the body on its frame."""
import unittest
import unittest.mock

import numpy as np

import motion_keys
import motion_timeline as timeline
import plugin
import test_motion_keys

BOTH = ["left-foot@ground", "right-foot@ground"]
WORDS = [dict(text="Welcome", startMs=100, endMs=560), dict(text="everyone.", startMs=560, endMs=1300), dict(text="One", startMs=1800, endMs=2050),
         dict(text="and", startMs=2050, endMs=2150), dict(text="one", startMs=2150, endMs=2500)]


def pose(**more):
    return dict(dict(support=BOTH, pelvis=dict(position=[0, .98, 0], yawDegrees=0, pitchDegrees=0, rollDegrees=0)), **more)


class PlaceTests(unittest.TestCase):
    def frames(self, poses, **more):
        return [p["frame"] for p in timeline.expand(dict(poses=poses, **more))["poses"]]

    def test_beats_and_counts_become_frames(self):
        beat = dict(bpm=120)
        self.assertEqual(self.frames([dict(beat=1), dict(beat=2.5), dict(beat=9)], tempo=beat), [0, 23, 120])
        self.assertEqual(self.frames([dict(count="1"), dict(count="4&"), dict(count="2.1"), dict(count="2.8a")], tempo=beat), [0, 53, 120, 236])
        self.assertEqual(self.frames([dict(beat=1), dict(beat=3)], tempo=dict(bpm=90, firstBeatSeconds=.5)), [15, 55])
        # A list of beats that hurries. Between two beats time runs evenly, after the last one the last step goes on.
        self.assertEqual(self.frames([dict(beat=1.5), dict(beat=3), dict(beat=4)], tempo=dict(beats=[1., 2., 2.8])), [45, 84, 108])

    def test_nearest_beat_prefers_whole_beats(self):
        beat, late = timeline.nearest_beat(dict(bpm=120), 46)
        self.assertEqual((beat, round(late, 6)), (4, 1.))
        self.assertEqual(timeline.nearest_beat(dict(bpm=120), 22)[0], 2.5)

    def test_words_become_frames(self):
        speech = dict(words=WORDS)
        # The hand arrives where the loud vowel begins, not with the first sound.
        self.assertEqual(self.frames([dict(word="welcome"), dict(word="everyone"), dict(word=dict(text="one", nth=2))], speech=speech), [6, 20, 68])
        self.assertEqual(self.frames([dict(word=dict(text="welcome", at="start")), dict(word=dict(text="Everyone", at="end", frames=-3))], speech=dict(speech, startSeconds=1.)), [33, 66])
        with self.assertRaisesRegex(ValueError, "said only 2 times"):
            self.frames([dict(word=dict(text="one", nth=3))], speech=speech)
        with self.assertRaisesRegex(ValueError, "'banana' is not in speech.words: Welcome everyone"):
            self.frames([dict(word="banana")], speech=speech)

    def test_a_pose_says_when_once(self):
        for poses, more, message in (
                ([dict(name="x")], {}, "frame is missing"), ([dict(frame=0, beat=1)], dict(tempo=dict(bpm=100)), "One of them tells when"),
                ([dict(beat=1)], {}, "needs tempo"), ([dict(word="one")], {}, "needs speech"), ([dict(count="9")], dict(tempo=dict(bpm=100)), "counts 1 to 8"),
                ([dict(beat=3), dict(beat=2)], dict(tempo=dict(bpm=100)), "not after the pose before"), ([dict(beat=99)], dict(tempo=dict(bpm=30)), "0 to 1499"),
                ([dict(beat=1)], dict(tempo=dict(beats=[2., 1.])), "must rise"), ([dict(beat=1)], dict(tempo=dict(bpm=100, beats=[1., 2.])), "either bpm or beats"),
                ([dict(word="b")], dict(speech=dict(words=[dict(text="b", startMs=5, endMs=5)])), "ends before it starts")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.frames(poses, **more)

    def test_a_request_with_frames_is_left_alone(self):
        args = dict(poses=[dict(frame=0), dict(frame=9, accent=1)], tempo=dict(bpm=100))
        self.assertIs(timeline.expand(args), args)

    def test_a_pose_comes_again_mirrored_and_held(self):
        first = dict(frame=0, name="right", support=["right-foot@ground"], ease="accelerate", accent=.5, pelvis=dict(position=[-.1, .97, .2], yawDegrees=-8, rollDegrees=9), spine=dict(sideDegrees=-12, leanDegrees=3),
                     head=dict(lookAt=[1, 1.5, 3]), leftHand=dict(position=[.5, 0, .2], space="chest", thumb=[1, 0, 0]), rightFoot=dict(position=[-.2, 0, 0], yawDegrees=-12), shoulders=dict(left=dict(raiseDegrees=9)))
        rows = timeline.expand(dict(poses=[first, dict(frame=15, like="right", mirror=True, name="left", spine=dict(leanDegrees=9)),
                                           dict(frame=60, name="turned", pelvis=dict(position=[0, 1, 0], yawDegrees=360)), dict(frame=90, like="right", holdFrames=8, ease="hold"), dict(frame=120)]))["poses"]
        other = rows[1]
        self.assertEqual((other["pelvis"], other["support"]), (dict(position=[.1, .97, .2], yawDegrees=8, rollDegrees=-9), ["left-foot@ground"]))
        self.assertEqual(other["rightHand"], dict(position=[-.5, 0, .2], space="chest", thumb=[-1, 0, 0]))
        self.assertEqual((other["leftFoot"]["position"], other["leftFoot"]["yawDegrees"], other["head"]["lookAt"]), ([.2, 0, 0], 12, [-1, 1.5, 3]))
        self.assertEqual((other["shoulders"], other["spine"], "accent" in other, "ease" in other), (dict(right=dict(raiseDegrees=9)), dict(leanDegrees=9), False, False))
        # After a whole turn the same pose counts on, and the way on starts after the hold.
        self.assertEqual([(p["frame"], p.get("ease")) for p in rows[3:]], [(90, None), (98, "hold"), (120, None)])
        self.assertEqual((rows[3]["pelvis"]["yawDegrees"], rows[3]["rightFoot"]["yawDegrees"], rows[4]["pelvis"]["yawDegrees"]), (352, 348, 352))
        for poses, message in (([dict(frame=0), dict(frame=3, like="x")], "nothing yet"), ([dict(frame=0, mirror=True)], "needs like"), ([dict(frame=0, holdFrames=9), dict(frame=9)], "comes 9 frames later")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                timeline.expand(dict(poses=poses))

    def test_admission_writes_it_out(self):
        with unittest.mock.patch.object(plugin, "submit", side_effect=lambda name, args, *more: args):
            args = plugin.call("motion_keyframe", dict(tempo=dict(bpm=100), poses=[dict(beat=1, name="a"), dict(beat=4, like="a")]))
            self.assertEqual([p["frame"] for p in args["poses"]], [0, 54])
            self.assertEqual(args["layers"], dict(alive=.6))
            # Who writes layers has decided. A clip that is edited stays as it is.
            self.assertEqual(plugin.call("motion_keyframe", dict(layers=dict(settle=True), poses=[dict(frame=0)], frames=9))["layers"], dict(settle=True))
            self.assertNotIn("layers", plugin.call("motion_keyframe", dict(base=dict(source="inbox/a.npz"), poses=[dict(frame=0)])))


class ClockTests(unittest.TestCase):
    def test_every_key_keeps_its_frame_and_time_never_runs_back(self):
        poses = [dict(frame=0), dict(frame=20), dict(frame=30, accent=1), dict(frame=36, accent=.4), dict(frame=60)]
        t = timeline.clock(np.arange(61), poses)
        np.testing.assert_allclose(t[[0, 20, 30, 36, 60]], [0, 20, 30, 36, 60], atol=1e-9)
        self.assertGreaterEqual(np.diff(t).min(), 0.)
        np.testing.assert_allclose(t[:21], np.arange(21))
        # The hard hit is still fast three frames before and then stops within two.
        rate = np.diff(t)
        self.assertGreater(rate[26], .85)
        self.assertLess(rate[29], .5)
        # Gravity and planned steps keep their own time.
        np.testing.assert_allclose(timeline.clock(np.arange(61), poses, [(0, 60)]), np.arange(61))


class AccentTests(test_motion_keys.KeyTests):
    def hit(self, power, **more):
        hand = lambda x, y: dict(position=[x, y, .3], space="chest", fingers="grip")  # noqa: E731
        poses = [pose(frame=0, rightHand=hand(-.2, -.2)), pose(frame=22, rightHand=hand(.05, -.25)), pose(frame=30, rightHand=hand(-.45, .45), name="hit", **power),
                 pose(frame=48, rightHand=hand(-.45, .43)), pose(frame=70, rightHand=hand(-.2, -.2))]
        return self.author(poses=poses, **more)

    def test_a_hit_stops_on_its_frame_and_rings(self):
        end = lambda tracks: tracks["posed_joints"][:, test_motion_keys.ARM["right"][2]]  # noqa: E731
        speed = lambda tracks: np.linalg.norm(np.diff(end(tracks), axis=0), axis=1)*30  # noqa: E731
        plain, _, before = self.hit({})
        result, _, after = self.hit(dict(accent=1.), tempo=dict(bpm=120, firstBeatSeconds=0.))
        self.assertNotIn("accents", plain["keys"])
        row = result["keys"]["accents"][0]
        self.assertEqual((row["frame"], row["part"], row["name"], row["beat"], row["framesBesideBeat"]), (30, "rightHand", "hit", 3, 0.))
        self.assertLessEqual(row["stopsAfterFrames"], 1)
        # Twice as sharp: as fast two frames before, but at rest on the frame.
        self.assertGreater(speed(before)[29], .7)
        self.assertLess(speed(after)[29], .4)
        self.assertGreater(speed(after)[25:28].max(), 1.1*speed(before)[25:28].max())
        # It is where the pose says, goes on a little and comes back.
        self.assertTrue(result["keys"]["passed"])
        way = end(after)-end(after)[30]
        self.assertGreater(np.linalg.norm(way[31:36], axis=1).max(), .008)
        self.assertLess(np.linalg.norm(way[31:46], axis=1).max(), .05)

    def test_an_accent_beside_the_beat_is_told(self):
        words = [text for text in self.hit(dict(accent=.8), tempo=dict(bpm=112))[0]["keys"]["warnings"] if "beat" in text]
        self.assertTrue(any("Write beat instead of frame" in text for text in words), words)


if __name__ == "__main__":
    unittest.main()
