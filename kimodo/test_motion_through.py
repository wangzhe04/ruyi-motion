"""Speed of hands, blades and feet at and between their keys, and blows that land."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import motion_hits
import motion_keys
import motion_keys_solve as solver
from test_motion_keys import KeyTests

HAND = solver.SIDES["right"]["arm"][3]


def turning(data):
    """Degrees per frame that the thumb side of the right hand turns."""
    way = data["global_rot_mats"][:, HAND].astype(float) @ solver.THUMB
    return np.degrees(np.arccos(np.clip(np.sum(way[1:]*way[:-1], axis=1), -1., 1.)))


def swing(*frames, **more):
    """A blade that turns from up over ahead to down while the hand comes down in an arc."""
    ways = [[0, 1, .2], [0, .6, 1], [0, -.2, 1], [0, -1, .6]]
    places = [[-.2, 1.45, .3], [-.2, 1.35, .46], [-.2, 1.1, .5], [-.2, .9, .4]]
    return [dict(frame=f, rightHand=dict(position=p, thumb=t, fingers="grip"), **more) for f, p, t in zip(frames, places, ways)]


class ThroughTests(KeyTests):
    def test_a_held_blade_keeps_turning_through_a_key(self):
        sword = [dict(name="sword", points=[0, 1, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=31, snap=True)])]
        _, data, _ = self.author(poses=swing(0, 10, 20, 30), objects=sword)
        speed = turning(data)
        for key in (10, 20):
            self.assertGreater(min(speed[key-1], speed[key]), .55*speed[key-4:key+4].mean())
        _, data, _ = self.author(poses=swing(0, 10, 20, 30, ease="linear"), objects=sword)
        speed = turning(data)
        self.assertGreater(speed[11:19].min(), .5*speed[11:19].max())

    def test_two_keys_still_begin_and_end_at_rest(self):
        _, data, _ = self.author(poses=swing(0, 20))
        speed = turning(data)
        self.assertLess(max(speed[0], speed[-1]), .25*speed.max())

    def test_a_hand_passes_a_place_in_the_world_with_the_body(self):
        poses = [dict(frame=f, pelvis=dict(position=[0, 1, .12*f]), rightHand=dict(position=[-.3, 1.2, .12*f+z]))
                 for f, z in ((0, .1), (10, .3), (20, .45))]
        ballistic = [dict(startFrame=0, endFrame=20)]
        _, _, tracks = self.author(poses=[dict(p, support=[]) for p in poses], ballistic=ballistic)
        step = np.diff(tracks["posed_joints"][:, HAND, 2])
        self.assertGreater(step[8:12].min(), .09)
        # A place that two keys name is one that the hand holds on to while the body goes on.
        held = [dict(frame=f, pelvis=dict(position=[0, 1, .02*f]), rightHand=dict(position=[-.3, 1.2, z])) for f, z in ((0, .2), (10, .5), (20, .5))]
        _, _, tracks = self.author(poses=held)
        self.assertLess(np.ptp(tracks["posed_joints"][10:21, HAND, 2]), .03)

    def test_a_clip_may_begin_and_end_under_way(self):
        poses = [dict(frame=f, pelvis=dict(position=[0, 1, .1*f]), support=[]) for f in (0, 10, 20)]
        rest, _, _ = self.author(poses=poses)
        _, _, tracks = self.author(poses=poses, flow=dict(start=True, end=True))
        step = np.diff(tracks["root_positions"][:, 2])
        self.assertLess(np.ptp(step), .004)
        _, _, tracks = self.author(poses=poses, flow=dict(end=True))
        step = np.diff(tracks["root_positions"][:, 2])
        self.assertLess(step[0], .05)
        self.assertGreater(step[-1], .09)

    def test_a_palm_does_not_depend_on_the_poses_before_it(self):
        def off(first):
            poses = [dict(frame=0, rightHand=dict(position=[-.25, 1.15, .3], palm=first)),
                     dict(frame=16, rightHand=dict(position=[-.35, 1.45, .35], palm="forward")),
                     dict(frame=30, rightHand=dict(position=[-.35, 1.45, .35], palm="forward"))]
            result, _, _ = self.author(poses=poses)
            return max(row["palmDegrees"] for row in result["keys"]["targets"] if row["frame"] >= 16)
        self.assertLess(abs(off("up")-off("inward")), 5.)

    def test_a_forearm_does_not_snap_back_after_a_grip(self):
        grip = dict(position=[-.3, 1.1, .4], thumb=[1, .1, .1], fingers="grip")
        for gap in (3, 5):
            with self.subTest(gap=gap):
                poses = [dict(frame=0, rightHand=grip), dict(frame=12, rightHand=grip), dict(frame=12+gap, rightHand=dict(position=[-.33, 1.06, .36])),
                         dict(frame=40, rightHand=dict(position=[-.33, 1.06, .36]))]
                _, data, _ = self.author(poses=poses)
                r = data["local_rot_mats"][:, solver.SIDES["right"]["arm"][2]].astype(float)
                step = np.degrees(Rotation.from_matrix(r[:-1].swapaxes(1, 2) @ r[1:]).magnitude())
                self.assertLess(step.max(), 22.)

    def test_an_elbow_stays_out_of_a_table(self):
        table = [dict(name="table", boxMin=[-1, .70, .28], boxMax=[1, .74, 1.2])]
        seat = dict(pelvis=dict(position=[0, .55, 0]), support=["pelvis@seat", "left-foot@ground", "right-foot@ground"], pose=dict(preset="seated"))
        poses = [dict(frame=f, **seat, rightHand=dict(position=[-.2, .77, .42], palm="down")) for f in (0, 20)]
        result, _, _ = self.author(poses=poses, obstacles=table)
        self.assertEqual([row for row in result["keys"].get("clearance", ()) if row["part"] == "right-arm"], [])

    def test_an_offset_arm_arrives_late_and_a_late_head_is_measured_when_it_arrives(self):
        poses = [dict(frame=0, rightHand=dict(space="chest", position=[-.25, -.2, .3])), dict(frame=12, rightHand=dict(space="chest", position=[-.25, .3, .3])),
                 dict(frame=30, rightHand=dict(space="chest", position=[-.25, -.2, .3]))]
        for frames in (0, 4):
            more = dict(offsets=[dict(part="right-arm", frames=frames)]) if frames else {}
            result, _, tracks = self.author(poses=poses, **more)
            self.assertAlmostEqual(int(tracks["posed_joints"][:, HAND, 1].argmax()), 12+frames, delta=1)
            self.assertTrue(result["keys"]["passed"])
        look = [dict(frame=0, head=dict(lookAt=[0, 1.6, 3])), dict(frame=10, head=dict(lookAt=[2.5, 1.6, 2])), dict(frame=30, head=dict(lookAt=[2.5, 1.6, 2]))]
        result, _, _ = self.author(poses=look, offsets=[dict(part="head", frames=3)])
        self.assertFalse(any("lookAt" in w for w in result["keys"]["warnings"]))


    def test_a_take_goes_on_where_another_ends(self):
        both = ["left-foot@ground", "right-foot@ground"]
        first = [dict(frame=0, support=both), dict(frame=20, support=both, pelvis=dict(position=[0, 1, 0], yawDegrees=0)), dict(frame=50, support=both, pelvis=dict(position=[.8, .96, 1.6], yawDegrees=70), spine=dict(leanDegrees=30),
                 rightHand=dict(space="chest", position=[-.2, -.1, .35]))]
        first[1]["move"] = "walk"
        _, _, was = self.author(poses=first)
        name = f"jobs/{self.count:032x}/motion.npz"
        poses = [dict(frame=0, support=both, pose=dict(source=name, frame=50, place=True)), dict(frame=30, support=both, spine=dict(leanDegrees=0), head=dict(yawDegrees=0))]
        _, _, tracks = self.author(poses=poses)
        np.testing.assert_allclose(tracks["posed_joints"][0], was["posed_joints"][50], atol=.02)
        # A later pose that says how the trunk is does not add to what the clip lent the first one.
        _, _, plain = self.author(poses=[dict(frame=0, support=both, pelvis=dict(position=[.8, .96, 1.6], yawDegrees=70)), dict(frame=30, support=both, spine=dict(leanDegrees=0), head=dict(yawDegrees=0))])
        chest = lambda t, f: t["global_rot_mats"][f, 0].T @ t["global_rot_mats"][f, 3]  # noqa: E731
        np.testing.assert_allclose(chest(tracks, 30), chest(plain, 30), atol=.02)
        _, _, away = self.author(poses=[dict(poses[0], pose=dict(source=name, frame=50)), poses[1]])
        self.assertLess(np.abs(away["root_positions"][0, [0, 2]]).max(), .01)

    def test_a_standing_foot_turns_on_its_ball_or_its_heel(self):
        both = ["left-foot@ground", "right-foot@ground"]
        feet = lambda yaw, **more: dict(leftFoot=dict(position=[.12, 0, 0], yawDegrees=yaw, **more), rightFoot=dict(position=[-.12, 0, 0], yawDegrees=-5))  # noqa: E731
        away = {}
        for pivot in (None, "heel"):
            more = dict(pivot=pivot) if pivot else {}
            result, _, tracks = self.author(poses=[dict(frame=0, support=both, **feet(5)), dict(frame=30, support=both, **feet(60, **more)), dict(frame=45, support=both, **feet(60, **more))])
            spot = solver.points(tracks, solver.skeleton(77), "left-foot")
            away[pivot] = np.linalg.norm((spot[40]-spot[0])[[0, 2]])
            told = any("turns on its ball" in w for w in result["keys"]["warnings"])
            self.assertEqual(told, pivot is None)
            self.assertTrue(result["keys"]["passed"])
        self.assertGreater(away[None], .1)
        self.assertLess(away["heel"], .06)

    def test_a_long_scene_is_one_request(self):
        poses = [dict(frame=f, rightHand=dict(space="chest", position=[-.25, .1+.2*(k % 2), .3])) for k, f in enumerate(range(0, 1500, 15))]
        result, _, tracks = self.author(poses=poses)
        self.assertEqual((result["frames"], len(tracks["root_positions"])), (1486, 1486))
        self.assertTrue(result["keys"]["passed"])


class ShoulderTests(KeyTests):
    def test_help_from_the_shoulder_never_comes_for_one_frame(self):
        spike = np.r_[np.zeros(10), 8., np.zeros(10)]
        held = solver.unhurried(spike, 3.)
        self.assertTrue((held >= spike).all())
        self.assertLessEqual(np.abs(np.diff(held)).max(), 3.+1e-12)
        np.testing.assert_allclose(held[7:14], [0, 2, 5, 8, 5, 2, 0], atol=1e-12)
        slow = np.r_[np.linspace(0, 20, 9), np.linspace(20, 0, 9)]
        self.assertTrue((solver.unhurried(slow, 3.) == slow).all())    # To the bit, so slow reaches stay what they were.

    def test_the_collarbone_does_not_twitch_in_a_blow(self):
        both = ["left-foot@ground", "right-foot@ground"]
        poses = [dict(frame=0, support=both, rightHand=dict(position=[-.34, 1.54, -.2])),
                 dict(frame=6, support=both, pelvis=dict(position=[0, .95, .1], yawDegrees=-25), spine=dict(twistDegrees=-30), rightHand=dict(position=[-.34, 1.54, .0])),
                 dict(frame=9, support=both, pelvis=dict(position=[0, .9, .2], yawDegrees=20), spine=dict(leanDegrees=16, twistDegrees=10), rightHand=dict(position=[-.12, 1.32, .85]), hit="through"),
                 dict(frame=20, support=both, rightHand=dict(position=[.42, .9, .5]))]
        _, _, tracks = self.author(poses=poses)
        girdle = tracks["local_rot_mats"][:, solver.SIDES["right"]["arm"][0]].astype(float)
        turn, across = solver.angles(girdle[:, None])[:, 0], solver.angles(np.stack((girdle[:-2], girdle[2:]))[:, None].reshape(2, -1, 3, 3))[0]
        # The way there is limited to 3 degrees a frame, its direction may change a little on top of that. It was 7 there and 7 back.
        self.assertLess(turn.max(), 5.)
        there_and_back = np.minimum(turn[:-1], turn[1:])
        self.assertFalse(((there_and_back > 3.) & (across < .5*there_and_back)).any(), (turn.round(1), across.round(1)))


class HitTests(KeyTests):
    def blow(self, hit, **more):
        poses = swing(0, 8, 12, 24)
        poses[2]["hit"] = hit
        return self.author(poses=poses, objects=[dict(name="sword", points=[0, 1, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=25, snap=True)])], **more)

    def tip(self):
        saved = __import__("json").loads((self.home/"jobs"/f"{self.count:032x}"/"objects.json").read_text("utf8"))["objects"][0]
        way = np.array(saved["positions"])+Rotation.from_quat(saved["quaternions"]).apply([0, 1, 0])
        return np.linalg.norm(np.diff(way, axis=0), axis=1)*30

    def test_a_blow_is_fastest_where_it_lands(self):
        result, _, _ = self.blow("through")
        speed, row = self.tip(), result["keys"]["hits"][0]
        self.assertGreater(speed[11], .9*speed.max())
        self.assertGreater(speed[12], .3*speed[11])
        self.assertEqual((row["frame"], row["part"], row["kind"]), (12, "sword", "through"))
        self.assertAlmostEqual(row["speedMetresPerSecond"], speed[11], delta=.2)
        result, _, _ = self.blow("stop")
        speed = self.tip()
        self.assertGreater(speed[11], .9*speed.max())
        self.assertLess(speed[12], .15*speed[11])

    def test_a_pause_cannot_stop_a_clip_that_goes_on(self):
        import motion_hits
        poses = [dict(frame=0), dict(frame=10), dict(frame=30)]
        for pause, refused in ((8, True), (0, False)):
            args = dict(base=dict(source="jobs/a/motion.npz"), poses=[poses[0], dict(poses[1], hit=dict(kind="stop", pauseFrames=pause)), poses[2]])
            if refused:
                with self.assertRaisesRegex(ValueError, "base.*timeMap"):
                    motion_hits.validate(args, 40)
            else:
                motion_hits.validate(args, 40)

    def test_a_ball_in_the_other_hand_deals_no_blow(self):
        chest = lambda x, z: dict(space="chest", position=[x, .1, z])  # noqa: E731
        poses = [dict(frame=0, rightHand=chest(-.2, .1), leftHand=chest(.2, .35)), dict(frame=12, rightHand=chest(-.22, .05)),
                 dict(frame=16, rightHand=chest(-.05, .55), hit="stop"), dict(frame=30, rightHand=chest(-.2, .2))]
        ball = dict(name="ball", points=[0, .04, 0], held=[dict(joint="left-hand", startFrame=0, endFrame=31, snap=True)])
        row = self.author(poses=poses, objects=[ball])[0]["keys"]["hits"][0]
        self.assertEqual(row["part"], "right-hand")
        self.assertGreater(row["speedMetresPerSecond"], 5)

    def test_a_hit_pause_freezes_everybody_and_is_made_up_for(self):
        _, data, tracks = self.blow(dict(kind="through", pauseFrames=4))
        still = np.abs(np.diff(data["local_rot_mats"], axis=0)).max(axis=(1, 2, 3))
        self.assertLess(still[12:16].max(), .02)
        self.assertGreater(still[16], .02)
        _, _, plain = self.blow("through")
        np.testing.assert_allclose(tracks["posed_joints"][24], plain["posed_joints"][24], atol=1e-3)

    def test_a_blow_that_bounces_springs_back(self):
        poses = [dict(frame=0, rightHand=dict(position=[-.15, 1.4, .2], fingers="grip")), dict(frame=6, rightHand=dict(position=[-.05, 1.4, .55], fingers="grip"), hit=dict(kind="bounce", recoilMetres=.1)),
                 dict(frame=24, rightHand=dict(position=[-.05, 1.4, .55], fingers="grip"))]
        result, _, tracks = self.author(poses=poses)
        z = tracks["posed_joints"][:, HAND, 2]
        self.assertGreater(z[6]-z[7:12].min(), .06)
        self.assertLess(abs(z[24]-z[6]), .03)
        self.assertEqual(result["keys"]["hits"][0]["part"], "right-hand")

    def test_the_hips_go_ahead_of_a_blow(self):
        def lag(hit):
            poses = [dict(frame=0, pelvis=dict(yawDegrees=-50), rightHand=dict(position=[-.35, 1.35, -.05])), dict(frame=10, pelvis=dict(yawDegrees=20), rightHand=dict(position=[0, 1.4, .6])),
                     dict(frame=20, pelvis=dict(yawDegrees=25), rightHand=dict(position=[.05, 1.35, .55]))]
            if hit:
                poses[1]["hit"] = hit
            _, data, _ = self.author(poses=poses)
            yaw = np.unwrap(Rotation.from_matrix(data["global_rot_mats"][:, 0].astype(float)).as_euler("YXZ")[:, 0])
            return int(np.diff(yaw)[:12].argmax())
        self.assertLess(lag("stop"), lag(None))

    def test_what_cannot_be_is_refused(self):
        poses = swing(0, 8, 12)
        for change, text in ((dict(at=0, hit="stop"), "first pose"), (dict(at=1, hit=dict(pauseFrames=4)), "at least 6 frames"), (dict(at=1, hit=dict(part="axe")), "axe")):
            with self.subTest(change=change):
                rows = [dict(p) for p in poses]
                rows[change["at"]]["hit"] = change["hit"]
                with self.assertRaisesRegex(ValueError, text):
                    motion_keys.validate(dict(poses=rows))

    def test_the_clock_is_on_time_again_at_the_next_pose(self):
        rows = motion_hits.rows(dict(poses=[dict(frame=0), dict(frame=10, hit=dict(pauseFrames=5)), dict(frame=24), dict(frame=40)]))
        times = motion_hits.clock(rows, 41)
        self.assertEqual(times[10:16].tolist(), [10.]*6)
        self.assertGreater(np.diff(times[15:]).min(), .5)
        np.testing.assert_allclose(times[24:], np.arange(24, 41))


if __name__ == "__main__":
    unittest.main()
