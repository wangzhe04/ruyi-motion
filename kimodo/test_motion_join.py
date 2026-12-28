"""Feet across a join. Synthetic clips only."""
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import compose
import motion_audition as audition
import motion_hyperlink as rlink
import motion_join as join
from motion_edit import solve_limb
from motion_quality import effector_index, pose_tracks

SK = compose.skeleton(77)
LEGS = ("left-foot", "right-foot")


def stand(places, lifts=None, root=None):
    """A clip whose ankles are at places (frames x 2 x (x, z)) and lifts metres over the floor."""
    places = np.asarray(places, float)
    n = len(places)
    lifts = np.zeros((n, 2)) if lifts is None else np.asarray(lifts, float)
    r = np.tile(np.eye(3), (n, 77, 1, 1))
    xyz = compose.fk(r[:1], np.zeros((1, 3)))[0]
    ankle = [effector_index(SK, leg) for leg in LEGS]
    height = -xyz[ankle[0], 1]-.06
    p = np.zeros((n, 3))
    p[:, 1] = height
    p[:, [0, 2]] = places.mean(axis=1) if root is None else root
    data = pose_tracks(r, p, SK, 30)
    out = r.copy()
    for side, leg in enumerate(LEGS):
        goal = data["posed_joints"][:, ankle[side]].copy()
        goal[:, [0, 2]] = places[:, side]
        goal[:, 1] = lifts[:, side]
        solve_limb(out, data, SK, leg, goal-data["posed_joints"][:, ankle[side]]+1e-8)
    return out, p


def feet(r, p):
    ids = [SK.bone_order_names.index(side+part) for side in ("Left", "Right") for part in ("Foot", "ToeBase")]
    return compose.fk(r, p)[:, ids].reshape(-1, 2, 2, 3)


def still(n, left, right):
    return np.tile([left, right], (n, 1, 1))


class JoinTests(unittest.TestCase):
    def slid(self, r, p):
        track = feet(r, p)
        return [join.slides(track[:, side]) for side in (0, 1)]

    def test_a_step_a_roll_and_a_pivot_are_no_slide_and_a_drag_is(self):
        base = feet(*stand(still(40, (.1, 0), (-.1, 0))))[:, 0]
        self.assertEqual(join.slides(base), [])
        t = np.clip((np.arange(40)-10)/12, 0, 1)[:, None]
        step = base+np.hstack((0*t, np.sin(np.pi*t)*.12, t*.5))[:, None]
        self.assertEqual(join.slides(step), [])
        roll = base.copy()
        roll[:, 0] += np.hstack((0*t, t*.1, t*.08))
        self.assertEqual(join.slides(roll), [])
        drag = base+np.hstack((0*t, 0*t, t*.2))[:, None]
        (a, b, way), = join.slides(drag)
        self.assertTrue(10 <= a <= 13 and 19 <= b <= 22 and .15 < way <= .2, (a, b, way))

    def test_liftoff_and_landing_exclude_airborne_travel(self):
        for metres in (.03, .12):
            foot = np.zeros((16, 2, 3))
            foot[:, :, 0] = np.interp(np.arange(16), [5, 9, 10], [0., metres, .30])[:, None]
            foot[10:, :, 1] = .10
            for track, start in ((foot, 5), (foot[::-1], 6)):
                with self.subTest(metres=metres, start=start):
                    expected = [(start, start+4, metres)] if metres > join.SLIDE else []
                    self.assertEqual(join.drags(track, np.zeros(2), 0.), expected)

    def test_liftoff_keeps_the_minimum_time_spent_sliding(self):
        foot = np.zeros((12, 2, 3))
        foot[5:, :, 0] = np.arange(7)[:, None]*.03
        foot[8:, :, 1] = .10
        self.assertEqual(join.slides(foot, np.zeros(2)), [(5, 7, .06)])
        self.assertEqual(join.slides(foot[::-1], np.zeros(2)), [(4, 6, .06)])
        foot[7, :, 1] = .10
        self.assertEqual(join.slides(foot, np.zeros(2)), [])

    def test_a_foot_that_skates_between_two_stands_is_a_drag(self):
        base = feet(*stand(still(40, (.1, 0), (-.1, 0))))
        t = np.clip((np.arange(40)-15)/4, 0, 1)[:, None]
        # Nearly two centimetres over its rest, as where two clips stand at different heights: slides() alone does not see it.
        skate = base[:, 0]+np.hstack((0*t, .018*(t < 1), t*.24))[:, None]
        rest, floor = join.standing(base[:, 0]), join.lowest(base)
        self.assertEqual(join.slides(skate, rest), [])
        (a, b, way), = join.drags(skate, rest, floor)
        self.assertTrue(13 <= a <= 16 and 18 <= b <= 20 and .2 < way <= .24, (a, b, way))
        lifted = skate+np.hstack((0*t, np.sin(np.pi*t)*.1, 0*t))[:, None]
        self.assertEqual(join.drags(lifted, rest, floor), [])

    def test_a_walk_on_the_spot_is_told_from_one_that_travels_and_from_standing(self):
        n = 61
        phase = (np.arange(n)/30) % 1
        feet_at = np.zeros((n, 2, 2, 3))
        for side in (0, 1):
            t = (phase+.5*side) % 1
            down = t < .5
            z = np.where(down, .35-1.4*t, -.35+1.4*(t-.5))
            feet_at[:, side, :, 2] = z[:, None]+[0, .13]
            feet_at[:, side, :, 1] = np.where(down, 0, .1*np.sin(np.pi*(t-.5)*2))[:, None]+[.07, .02]
        root = np.zeros((n, 3))
        self.assertAlmostEqual(join.on_the_spot(feet_at, root), 1.4, places=2)
        travel = np.arange(n)[:, None]*[0, 0, 1.4/30]
        self.assertIsNone(join.on_the_spot(feet_at+travel[:, None, None], root+travel))
        self.assertIsNone(join.on_the_spot(np.repeat(feet_at[:1], n, axis=0), root))

    def test_a_join_without_a_drag_is_exactly_the_plain_fade(self):
        clip = stand(still(30, (.1, 0), (-.1, 0)))
        (r, p), seam = compose.stitch(clip, clip, 12)
        plain, _ = compose.stitch(clip, clip, 12, stabilize=False)
        np.testing.assert_array_equal(r, plain[0])
        self.assertEqual((seam["feet"]["method"], seam["feet"]["slides"]), ("fade", []))

    def test_both_feet_stand_elsewhere_and_one_steps(self):
        a = stand(still(40, (.1, 0), (-.1, 0)))
        b = stand(still(40, (.1, .25), (-.1, -.05)))
        (r, p), seam = compose.stitch(a, b, 24)
        self.assertEqual(seam["feet"]["method"], "stepped", seam["feet"])
        self.assertEqual(sorted((seam["feet"]["left"], seam["feet"]["right"])), ["added step", "stays"])
        self.assertEqual(self.slid(r, p), [[], []])
        # Outside the overlap nothing but the place of the second clip changes.
        np.testing.assert_array_equal(r[:16], a[0][:16])
        np.testing.assert_array_equal(r[-16:], b[0][-16:])
        np.testing.assert_allclose(np.diff(p[-16:], axis=0), np.diff(b[1][-16:], axis=0), atol=1e-9)
        # The stance does not move and the stepping ankle leaves the floor.
        moved = feet(r, p)[:, :, 0]
        stays = 0 if seam["feet"]["left"] == "stays" else 1
        self.assertLess(np.ptp(moved[:, stays], axis=0).max(), .004)
        self.assertGreater(np.ptp(moved[:, 1-stays, 1]), .04)

    def test_a_step_in_the_first_clip_lands_where_the_second_stands(self):
        t = np.clip((np.arange(50)-28)/14, 0, 1)
        places, lifts = still(50, (.1, 0), (-.1, 0)), np.zeros((50, 2))
        places[:, 0, 1] = .5*t*t*(3-2*t)
        lifts[:, 0] = .12*np.sin(np.pi*t)
        a, b = stand(places, lifts), stand(still(40, (.1, .25), (-.1, 0)))
        (r, p), seam = compose.stitch(a, b, 26)
        self.assertEqual((seam["feet"]["method"], seam["feet"]["left"]), ("stepped", "outgoing step"), seam["feet"])
        self.assertEqual(self.slid(r, p), [[], []])
        self.assertLess(np.ptp(feet(r, p)[:, 1, 0], axis=0).max(), .004)

    def test_an_unwanted_correction_and_a_robot_are_left_alone(self):
        a, b = stand(still(40, (.1, 0), (-.1, 0))), stand(still(40, (.1, .25), (-.1, -.05)))
        _, seam = compose.stitch(a, b, 24, stabilize=False)
        self.assertNotIn("feet", seam)
        robot = np.tile(np.eye(3), (30, 34, 1, 1)), np.tile([0., .8, 0.], (30, 1))
        self.assertNotIn("feet", compose.stitch(robot, robot, 12)[1])

    def test_the_verdict_names_the_foot_and_does_not_blame_the_join_for_its_source(self):
        row = dict(foot="left", startFrame=73, endFrame=80, metres=.1838, inSource=False)
        join_row = rlink.sliding([dict(feet=dict(slides=[row, dict(row, metres=.3, inSource=True)]))])
        # A workbench drops a whole result for a failed check it does not know.
        self.assertEqual(join_row["status"], "inconclusive")
        self.assertIn("left foot slides 0.18 m", join_row["reason"])
        self.assertIn("73 to 80", join_row["reason"])
        self.assertIn("phaseSearchFrames", join_row["reason"])
        source = rlink.sliding([dict(feet=dict(slides=[dict(row, inSource=True)]))])
        self.assertEqual(source["status"], "inconclusive")
        self.assertIn("source clip", source["reason"])
        self.assertEqual(rlink.sliding([dict(feet=dict(slides=[]))])["status"], "passed")
        self.assertEqual(rlink.sliding([dict(feet=dict(slides=[])), {}])["status"], "inconclusive")
        json.dumps([join_row, source])

    def test_the_take_that_stands_is_ranked_before_a_better_scored_one_that_skates(self):
        stands = dict(status="passed", score=90, index=2, metrics=dict(footSlideMetres=0.))
        skates = dict(status="passed", score=95, index=1, metrics=dict(footSlideMetres=.1))
        unknown = dict(status="passed", score=92, index=3, metrics=dict(footSlideMetres=None))
        self.assertEqual(sorted([skates, stands, unknown], key=audition._rank), [unknown, stands, skates])
        # Somebody who asked for a slide gets the better slide.
        for take in (stands, skates):
            take["intent"] = dict(activity="slide", status="inconclusive", score=None)
        self.assertEqual(sorted([stands, skates], key=audition._rank), [skates, stands])

    def joined(self, a, b, n, **options):
        (r, p), seam = compose.stitch(a, b, n, **options)
        return r, p, seam, feet(r, p)

    def walking(self, swings, n=40):
        """A clip whose feet stand at their first place except for swings (side, start, end, way in z)."""
        places, lifts = still(n, (.1, 0), (-.1, 0)), np.zeros((n, 2))
        for side, start, end, way in swings:
            t = np.clip((np.arange(n)-start)/(end-start), 0, 1)
            places[:, side, 1] += way*t*t*(3-2*t)
            lifts[:, side] += .12*np.sin(np.pi*t)
        return stand(places, lifts)

    def test_no_replacement_hovers_whips_or_jumps_at_the_edges(self):
        sets = [[], [(0, 22, 34, .3)], [(1, 24, 38, .4)], [(0, 14, 24, .3), (1, 26, 38, .3)]]
        early = [[], [(0, 2, 14, .3)], [(1, 6, 18, .35)], [(1, 2, 12, .3), (0, 14, 26, .3)]]
        used = 0
        for a in sets:
            for b in early:
                for n in (12, 20, 28):
                    one, two = self.walking(a), self.walking(b)
                    r, p, seam, track = self.joined(one, two, n)
                    if seam["feet"]["method"] != "stepped":
                        continue
                    used += 1
                    up = (track[:, :, :, 1] > track[..., 1].min()+.035).all(axis=(1, 2))
                    self.assertLess(up.sum(), 3, (a, b, n, seam["feet"]))
                    speed = np.linalg.norm(np.diff(track[:, :, 0], axis=0), axis=-1)*30
                    self.assertLess(speed.max(), 4.5, (a, b, n))
                    self.assertLess(track[:, :, 0, 1].max()-track[:, :, 0, 1].min(), .2)
                    start = len(one[0])-n
                    for frame in (start, start+n-1):
                        turned = Rotation.from_matrix((r[frame-1].swapaxes(-1, -2) @ r[frame]
                                                       if frame == start else
                                                       r[frame].swapaxes(-1, -2) @ r[frame+1])[[67, 68, 69, 72, 73, 74]])
                        self.assertLess(np.degrees(turned.magnitude()).max(), 25., (a, b, n, frame))
        self.assertGreater(used, 8)

    def test_reported_frames_are_those_of_the_finished_motion(self):
        # Too short for a step of its own: the drag stays and must be reported where it is.
        a, b = stand(still(40, (.1, 0), (-.1, 0))), stand(still(40, (.1, .3), (-.1, -.3)))
        r, p, seam, track = self.joined(a, b, 7)
        self.assertEqual(seam["feet"]["method"], "fade")
        rows = seam["feet"]["slides"]
        self.assertEqual({row["foot"] for row in rows}, {"left", "right"})
        for row in rows:
            side = ("left", "right").index(row["foot"])
            path = track[:, side, 0]
            inside = np.linalg.norm(path[row["endFrame"]]-path[row["startFrame"]])
            self.assertAlmostEqual(inside, row["metres"], delta=.005)
            self.assertLess(np.linalg.norm(path[row["startFrame"]]-path[row["startFrame"]-3]), .02)
            self.assertFalse(row["inSource"])
        again = join.remeasure(seam["feet"], pose_tracks(r, p, SK, 30), SK, seam["startFrame"], seam["startFrame"]+7)
        self.assertEqual([(x["foot"], x["startFrame"], x["endFrame"]) for x in again["slides"]],
                         [(x["foot"], x["startFrame"], x["endFrame"]) for x in rows])

    def test_a_foot_held_in_the_air_does_not_stand(self):
        places, lifts = still(40, (.1, 0), (-.1, 0)), np.zeros((40, 2))
        lifts[:, 1] = .4
        raised = stand(places, lifts)
        track = feet(*raised)
        self.assertIsNotNone(join.stances(track)[0])
        self.assertIsNone(join.stances(track)[1])
        a = stand(still(40, (.1, 0), (-.1, 0)))
        r, p, seam, track = self.joined(a, raised, 12)
        self.assertLess(np.abs(np.diff(track[:, 1, 0, 1])).max()*30, 3.)

    def test_a_slide_of_the_source_is_named_as_such(self):
        places = still(40, (.1, 0), (-.1, 0))
        places[:, 0, 1] = .3*np.clip((np.arange(40)-24)/10, 0, 1)
        skates = stand(places, root=np.zeros((40, 2)))
        _, _, seam, _ = self.joined(skates, stand(still(40, (.1, .3), (-.1, 0)), root=np.zeros((40, 2))), 12)
        rows = [row for row in seam["feet"]["slides"] if row["foot"] == "left"]
        self.assertTrue(rows and rows[0]["inSource"], seam["feet"])

    def test_phase_search_and_smaller_skeletons(self):
        a, b = stand(still(40, (.1, 0), (-.1, 0))), stand(still(40, (.1, .25), (-.1, -.05)))
        r, p, seam, track = self.joined(a, b, 24, phase_search=6)
        self.assertEqual([row for row in seam["feet"]["slides"] if not row["inSource"]], [], seam["feet"])
        for joints in (22, 30):
            sk = compose.skeleton(joints)
            rest = np.tile(np.eye(3), (40, joints, 1, 1))
            height = -compose.fk(rest[:1], np.zeros((1, 3)))[0][:, 1].min()
            clip = rest, np.tile([0., height, 0.], (40, 1))
            (r, _), seam = compose.stitch(clip, clip, 12)
            self.assertEqual((r.shape[1], seam["feet"]["slides"], len(sk.bone_order_names)), (joints, [], joints))

    def test_frame_rate_and_offset(self):
        for rate in (30, 60):
            n = rate*2
            t = np.clip((np.arange(n)/rate-.6)/.4, 0, 1)
            places = still(n, (.1, 0), (-.1, 0))
            places[:, 0, 1] = .2*t
            r, p = stand(places, root=np.zeros((n, 2)))
            found = join.worst(pose_tracks(r, p, SK, rate), SK, rate, offset=7)
            self.assertAlmostEqual(found["footSlideMetres"], .2, delta=.03)
            self.assertAlmostEqual(found["footSlideFrames"][0], 7+.6*rate, delta=3)

    def test_low_foot_warning_survives_sparse_contact(self):
        data = dict(maxContactDriftMetres=.004, contactEvidence=dict(coverage=.08))
        for metres, status in ((None, "unknown"), (0., "not_detected"), (1.24, "suspected")):
            interval = [2, 59] if metres else None
            row = join.slide_summary(dict(data, footSlideMetres=metres, footSlideFrames=interval))
            self.assertEqual((row["status"], row["metres"], row["framesExclusive"]), (status, metres, interval))
            self.assertEqual((row["supportCoverage"], row["plantedDriftMetres"]), (.08, .004))


if __name__ == "__main__":
    unittest.main()
