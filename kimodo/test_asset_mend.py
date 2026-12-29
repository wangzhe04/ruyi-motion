"""What foreign files bring along that no body has: crooked rest poses, spine bones turned round, elbows about any axis, a floor under one trembling toe, feet that slide."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import motion_asset_rig as asset
from compose import skeleton
from test_asset_rig import clip, posed

SK = skeleton(77)
NAMES = list(SK.bone_order_names)


def turn(axis, degrees):
    return Rotation.from_euler(axis, degrees, degrees=True)


def body(rest, parents, names, turns, move=(0., 0., 0.)):
    """The pose in which every joint of `turns` is turned by this much more than its parent, about the axes of the room. Z up, the front is -Y, left is +X."""
    world, at = [], np.empty((len(names), 3))
    for i, (name, parent) in enumerate(zip(names, parents)):
        above = world[parent] if parent >= 0 else Rotation.identity()
        at[i] = at[parent]+above.apply(rest[i, :3]-rest[parent, :3]) if parent >= 0 else rest[i, :3]+move
        world.append(above*turns.get(name, Rotation.identity()))
    return np.column_stack((at, (Rotation.concatenate(world)*Rotation.from_quat(rest[:, 3:])).as_quat()))


def acted(poses, fps=30, **kwargs):
    """A clip of the invented character. poses: what body() takes, one for each frame."""
    data = clip(count=1, fps=fps, **kwargs)
    rows = [pose if isinstance(pose, tuple) else (pose,) for pose in poses]
    return dict(data, frames=np.stack([body(data["rest"], data["parents"], data["names"], *row) for row in rows]))


def master(data, **args):
    local, root, report = asset.retarget(data, args)
    xyz, world = posed(SK, local, root)
    return local, xyz, world, report


def at(xyz, name):
    return xyz[:, NAMES.index(name)]


def aside(world, xyz, upper, lower, end, straight):
    """How far the lower bone leaves the plane in which this joint bends, and how far it is bent. Degrees."""
    way = at(xyz, end)-at(xyz, lower)
    way = np.einsum("nji,nj->ni", world[:, NAMES.index(upper)], way/np.linalg.norm(way, axis=1)[:, None])
    off = way[:, 1] if straight[0] else way[:, 0]
    return np.degrees(np.arcsin(np.clip(off, -1, 1))), np.degrees(np.arccos(np.clip(way @ np.array(straight, float), -1, 1)))


def lean(xyz):
    """Degrees between the trunk and upright."""
    way = at(xyz, "Neck1")-at(xyz, "Hips")
    return np.degrees(np.arccos(way[:, 1]/np.linalg.norm(way, axis=1)))


BENT = {"Spine": turn("x", 75), "Neck": turn("x", 20)}


class RestPose(unittest.TestCase):
    def test_sitting_bind_and_forward_head_keep_the_original_motion(self):
        data = acted([{"Spine": turn("x", 40+k), "LeftFoot": turn("z", 25)} for k in range(6)])
        expected = master(data)
        sit = {side+part: turn("x", angle) for side in ("Left", "Right") for part, angle in (("UpLeg", -90), ("Leg", 90))}
        neck = data["rest"].copy()
        neck[data["names"].index("Head"), :3] = neck[data["names"].index("Neck"), :3]+[0., -.09, .03]
        for shape, rest in (("neck", neck), ("sitting", body(data["rest"], data["parents"], data["names"], sit))):
            with self.subTest(shape=shape):
                actual = master(dict(data, rest=rest))
                self.assertEqual(actual[3]["restPose"]["from"], "file")
                # Off-axis thigh offsets allow a different twist around the same bone.
                for name in ("Head", "LeftFoot", "RightFoot", "LeftHand", "RightHand"):
                    np.testing.assert_allclose(at(actual[2], name), at(expected[2], name), atol=1e-8)
                np.testing.assert_allclose(actual[1], expected[1], atol=1e-8)

    def test_a_substitute_keeps_foot_heading_and_prefers_a_quiet_pose(self):
        away = dict(Head=turn("z", 45), LeftFoot=turn("z", 52), LeftArm=turn("z", 50))
        data = acted([away]*4)
        crooked = body(data["rest"], data["parents"], data["names"], BENT)
        _, _, world, report = master(dict(data, rest=crooked))
        np.testing.assert_allclose(at(world, "LeftFoot"), at(master(data)[2], "LeftFoot"), atol=.001)
        self.assertAlmostEqual(report["restPose"]["feetDegrees"]["left"], 52, delta=1)
        self.assertTrue(any("head" in w and "hands" in w and "restSource" in w for w in report["warnings"]))
        choice = acted([away]*4+[({}, (0., -.1*k, 0.)) for k in range(4)]+[({}, (0., -.4, 0.))]*4)
        self.assertGreaterEqual(master(dict(choice, rest=crooked))[3]["restPose"]["frame"], 8)

    def test_spread_legs_do_not_flatten_a_tiptoe_walk(self):
        toes = dict(LeftFoot=turn("x", 25), RightFoot=turn("x", 25))
        apart = {"LeftUpLeg": turn("y", -20), "RightUpLeg": turn("y", 20)}
        for poses in ([{}]+[toes]*20, [toes]*20):
            data = acted(poses)
            spread = dict(data, rest=body(data["rest"], data["parents"], data["names"], apart))
            expected = at(master(data)[2], "LeftFoot")
            np.testing.assert_allclose(at(master(spread)[2], "LeftFoot"), expected, atol=.03)
            self.assertNotIn("levelled", master(spread, soles="source")[3]["restPose"]["soles"])

    def test_a_bent_rest_pose_is_replaced_by_a_frame_in_which_the_person_stands(self):
        crouch = {"Spine": turn("x", 40), "LeftUpLeg": turn("x", -50), "LeftLeg": turn("x", 70), "RightUpLeg": turn("x", -50), "RightLeg": turn("x", 70)}
        data = acted([crouch]*5+[{}]+[crouch]*4)
        good = master(data)
        crooked = dict(data, rest=body(data["rest"], data["parents"], data["names"], BENT))
        local, xyz, world, report = master(crooked)
        self.assertLess(lean(xyz)[5], 3.)
        np.testing.assert_allclose(xyz-xyz[:, :1], good[1]-good[1][:, :1], atol=.02)
        self.assertEqual((report["restPose"]["from"], report["restPose"]["frame"]), ("frame", 5))
        self.assertTrue(any("rest pose" in text and "frame 5" in text for text in report["warnings"]), report["warnings"])
        self.assertEqual(good[3]["restPose"], {"from": "file"})

    def test_a_bent_rest_pose_without_such_a_frame_is_refused_with_what_to_do(self):
        crouch = {"Spine": turn("x", 40), "LeftUpLeg": turn("x", -50), "LeftLeg": turn("x", 70), "RightUpLeg": turn("x", -50), "RightLeg": turn("x", 70)}
        data = acted([crouch]*6)
        crooked = dict(data, rest=body(data["rest"], data["parents"], data["names"], BENT))
        report = asset.inspect_rig(crooked, {})
        self.assertFalse(report["ready"])
        for word in ("rest pose", "trunk leans 59 degrees", "restSource"):
            self.assertIn(word, report["error"])
        with self.assertRaisesRegex(ValueError, "rest pose"):
            asset.retarget(crooked, {})

    def test_soles_are_level_though_the_legs_of_the_rest_pose_stand_apart(self):
        """A rest pose with its legs spread and its feet tilted with them, as in the files of a well-known library. Its people stand on flat feet."""
        data = acted([{"Spine": turn("x", k)} for k in range(8)])
        apart = {"LeftUpLeg": turn("y", -20), "RightUpLeg": turn("y", 20)}
        spread = dict(data, rest=body(data["rest"], data["parents"], data["names"], apart))
        _, xyz, world, report = master(spread)
        for side in ("Left", "Right"):
            tilt = np.degrees(np.arccos(np.clip(world[:, NAMES.index(side+"Foot"), 1, 1], -1, 1)))
            self.assertLess(tilt.max(), 2., side)
        self.assertEqual(report["restPose"]["soles"]["levelled"], True)
        # Feet that are flat in a rest pose with its legs apart are right as they are.
        flat = dict(apart, LeftFoot=turn("y", 20), RightFoot=turn("y", -20))
        _, _, world, report = master(dict(data, rest=body(data["rest"], data["parents"], data["names"], flat)))
        self.assertLess(np.degrees(np.arccos(np.clip(world[:, NAMES.index("LeftFoot"), 1, 1], -1, 1))).max(), 1.)
        self.assertNotIn("levelled", report["restPose"].get("soles", {}))


class Spine(unittest.TestCase):
    def test_the_middle_of_the_neighbours_stays_on_one_arc(self):
        angle = np.arange(90, 192, 2)[:, None]
        world = dict(hips=turn("z", angle*0.).as_matrix(), spine=turn("z", angle*.5+170.).as_matrix(), chest=turn("z", angle).as_matrix())
        asset.mend.spine(world, ["hips", "spine", "chest"])
        np.testing.assert_allclose(world["spine"], turn("z", angle*.5).as_matrix(), atol=1e-10)

    def test_a_slow_turn_across_the_head_limit_has_no_cut(self):
        angles = np.r_[np.arange(110, 151), np.arange(149, 109, -1)]
        _, _, world, report = master(acted([{"Head": turn("z", angle)} for angle in angles]))
        head = at(world, "Head")
        self.assertEqual(report["turnedBones"][0]["role"], "head")
        self.assertLess(asset.mend._apart(head[1:], head[:-1]).max(), 20.)
        np.testing.assert_allclose(head[40], np.eye(3), atol=1e-10)

    def test_only_the_overturned_head_samples_are_replaced(self):
        poses = [{"Head": turn("z", k)} for k in range(27)]
        good = master(acted(poses))[0]
        local, _, _, report = master(acted(poses+[{"Head": turn("z", 140)}]*3))
        head = NAMES.index("Head")
        np.testing.assert_array_equal(local[:27, head], good[:, head])
        np.testing.assert_allclose(local[27:, head], np.tile(np.eye(3), (3, 1, 1)), atol=1e-12)
        self.assertEqual(report["turnedBones"][0]["share"], .1)

    def test_a_spine_bone_that_is_turned_half_round_is_told_and_left_out(self):
        poses = [{"Spine": turn("x", 3*k)} for k in range(6)]
        for bone, role in (("Spine", "spine"), ("Neck", "neck")):
            data = acted(poses)
            i = data["names"].index(bone)
            # Only this bone turns about its own length. What hangs on it stays where it is.
            data["frames"][:, i, 3:] = (turn("z", 178)*Rotation.from_quat(data["frames"][:, i, 3:])).as_quat()
            local, _, _, report = master(data)
            with self.subTest(bone=bone):
                chain = [NAMES.index(name) for name in ("Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")]
                degrees = np.degrees(Rotation.from_matrix(local[:, chain].reshape(-1, 3, 3)).magnitude())
                self.assertLess(degrees.max(), 25.)
                self.assertTrue(any(bone in text and "178 degrees" in text for text in report["warnings"]), report["warnings"])
                self.assertEqual([row["role"] for row in report["turnedBones"]], [role])
        self.assertNotIn("turnedBones", master(acted(poses))[3])

    def test_where_nobody_knows_which_bone_is_wrong_it_is_only_told(self):
        data = acted([{"Spine": turn("x", 3*k)} for k in range(6)])
        for name in ("Neck", "Head"):
            i = data["names"].index(name)
            data["frames"][:, i, 3:] = (turn("z", 140)*Rotation.from_quat(data["frames"][:, i, 3:])).as_quat()
        report = master(data)[3]
        self.assertNotIn("turnedBones", report)
        self.assertTrue(any("Spine2 and Neck are turned 140 degrees against each other" in text for text in report["warnings"]), report["warnings"])


class Hinges(unittest.TestCase):
    def test_the_forearm_stays_on_one_side_of_the_limit_through_half_a_turn(self):
        data = acted([{"LeftForeArm": turn("z", -60), "LeftHand": turn("x", angle)} for angle in range(150, 211, 2)])
        i = data["names"].index("LeftArm")
        data["frames"][:, i, 3:] = (turn("x", 45)*Rotation.from_quat(data["frames"][:, i, 3:])).as_quat()
        _, _, world, report = master(data)
        for name in ("LeftForeArm", "LeftHand"):
            track = at(world, name)
            self.assertLess(asset.mend._apart(track[1:], track[:-1]).max(), 3.)
        self.assertGreater(report["hinges"]["left-elbow"]["handTurnedBackDegrees"], 100.)

    def arms(self, wrong):
        """Both elbows bend forward to 90 degrees. The bones of the upper arms are turned about themselves by `wrong` degrees more than the arm is."""
        poses = [{"LeftForeArm": turn("z", -10*k), "RightForeArm": turn("z", 10*k)} for k in range(10)]
        data = acted(poses)
        for name in ("LeftArm", "RightArm"):
            i = data["names"].index(name)
            data["frames"][:, i, 3:] = (turn("x", wrong)*Rotation.from_quat(data["frames"][:, i, 3:])).as_quat()
        return data

    def test_elbows_bend_about_their_hinge_and_no_joint_changes_its_place(self):
        _, right, _, _ = master(self.arms(0.))
        for wrong in (50., -35.):
            _, xyz, world, report = master(self.arms(wrong))
            np.testing.assert_allclose(xyz, right, atol=1e-6)
            for side, along in (("Left", 1.), ("Right", -1.)):
                off, bend = aside(world, xyz, side+"Arm", side+"ForeArm", side+"Hand", (along, 0, 0))
                self.assertLess(np.abs(off).max(), 3., (side, wrong))
                self.assertAlmostEqual(bend[-1], 90., delta=1.)
            self.assertAlmostEqual(report["hinges"]["left-elbow"]["turnedDegrees"], abs(wrong), delta=2.)
        self.assertNotIn("hinges", master(self.arms(0.))[3])

    def test_what_bends_right_keeps_its_bytes(self):
        """A few degrees are the shoulder of a person and no mistake of a file."""
        plain, some = self.arms(0.), self.arms(5.)
        before, after = asset.retarget(plain, {})[0], asset.retarget(some, {})[0]
        j = NAMES.index("LeftArm")
        self.assertAlmostEqual(np.degrees(Rotation.from_matrix(before[0, j].T @ after[0, j]).magnitude()), 5., places=3)

    def test_knees_too(self):
        poses = [{"LeftUpLeg": turn("x", -9*k), "LeftLeg": turn("x", 9*k), "RightUpLeg": turn("x", -9*k), "RightLeg": turn("x", 9*k)} for k in range(10)]
        data = acted(poses)
        i = data["names"].index("LeftUpLeg")
        rest = Rotation.from_quat(data["rest"][i, 3:])
        moved = Rotation.from_quat(data["frames"][:, i, 3:])*rest.inv()
        data["frames"][:, i, 3:] = (moved*turn("z", 40)*rest).as_quat()                 # About its own length, wherever the thigh is.
        _, xyz, world, report = master(data)
        off, bend = aside(world, xyz, "LeftLeg", "LeftShin", "LeftFoot", (0, -1., 0))
        self.assertGreater(bend.max(), 75.)
        self.assertLess(np.abs(off).max(), 3.)
        self.assertEqual(list(report["hinges"]), ["left-knee"])


class Floor(unittest.TestCase):
    def test_a_hand_dips_through_the_floor_and_comes_back(self):
        t = np.arange(-30, 31)
        for roll, bend in ((180., 0.), (90., 2.)):
            with self.subTest(roll=roll):
                local = np.tile(np.eye(3), (len(t), 77, 1, 1))
                local[:, NAMES.index("LeftArm")] = turn("z", -85.+t[:, None]).as_matrix() @ turn("x", roll).as_matrix()
                local[:, NAMES.index("LeftForeArm")] = turn("z", bend*t[:, None]/30).as_matrix()
                root = np.zeros((len(t), 3))
                hand = [j for j, name in enumerate(NAMES) if name.startswith("LeftHand")]
                root[:, 1] = .04-.16*np.cos(np.pi*t/30)-posed(SK, local, root)[0][:, hand, 1].min(axis=1)
                before, hips = local.copy(), root.copy()
                report = asset.mend.contact(local, root, SK)
                xyz, world = posed(SK, local, root)
                self.assertGreater(report["hands"]["left"], .1)
                self.assertGreaterEqual(xyz[:, hand, 1].min(), 0.)
                np.testing.assert_array_equal(root, hips)
                away = np.abs(t) >= 23
                np.testing.assert_array_equal(local[away], before[away])
                for name in ("LeftArm", "LeftForeArm", "LeftHand"):
                    track = at(world, name)
                    self.assertLess(asset.mend._apart(track[1:], track[:-1]).max(), 12., name)

    def test_flat_crouch_below_a_step_sets_the_floor(self):
        pose = {side+part: turn("x", angle) for side in ("Left", "Right")
                for part, angle in (("UpLeg", -55), ("Leg", 110), ("Foot", -55))}
        data = acted([(pose, (0., 0., -.36))]*15+[({}, (0., 0., .3))]*30)
        local, root, report = asset.retarget(data, {})
        low = asset.mend.soles(local, root, SK)[0]
        np.testing.assert_allclose(low[:15], 0., atol=.005)
        self.assertGreater(report["soles"]["levels"][0], .25)

    def test_low_tipped_foot_during_a_crouch_does_not_raise_the_stand(self):
        def crouch(k):
            pose = {side+part: turn("x", angle*k/6) for side in ("Left", "Right")
                    for part, angle in (("UpLeg", -50), ("Leg", 100), ("Foot", -20))}
            return pose, (0., 0., -.06*k)
        data = acted([crouch(0)]*25+[crouch(k) for k in range(1, 6)]+[crouch(6)]*10)
        local, root, report = asset.retarget(data, {})
        low = asset.mend.soles(local, root, SK)[0]
        self.assertLess(abs(low[0].min()), .005)
        self.assertLess(report["soles"]["lowestMetres"], -.05)

    def test_ground_contact_lifts_the_hand_without_lifting_the_standing_body(self):
        pose = {side+part: turn("x", angle) for side in ("Left", "Right")
                for part, angle in (("UpLeg", -55), ("Leg", 110), ("Foot", -55))}
        pose.update(Spine=turn("x", 100), LeftArm=turn("z", -90))
        data = acted([({}, (0., 0., 0.))]*12+[(pose, (0., 0., -.36))]*12)
        _, xyz, _, report = master(data)
        fingers = [j for j, name in enumerate(NAMES) if name.startswith("LeftHand")]
        self.assertGreaterEqual(xyz[:, fingers, 1].min(), -.001)
        self.assertLess(xyz[-1, fingers, 1].min(), .05)
        self.assertLess(abs(at(xyz, "Hips")[0, 1]-at(xyz, "Hips")[-1, 1]-.36*report["scale"]), .005)
        self.assertIn("left", report["floorContact"]["hands"])

    def test_a_fall_keeps_the_chest_above_ground_and_the_stand_down(self):
        data = acted([({}, (0., 0., 0.))]*20+[({"Hips": turn("x", 90)}, (0., 0., -1.12))]*15)
        _, xyz, _, report = master(data)
        self.assertGreaterEqual(at(xyz, "Chest")[-1, 1], .09)
        self.assertLess(at(xyz, "Hips")[0, 1], 1.03)
        self.assertGreater(report["floorContact"]["liftMetres"], .08)

    def test_a_sideways_fall_clears_the_skin_at_the_shoulder(self):
        from motion_surface import skin
        data = acted([({}, (0., 0., 0.))]*10+[({"Hips": turn("y", 90)}, (0., 0., -1.12))]*10)
        _, xyz, world, _ = master(data)
        body = skin()
        self.assertGreaterEqual(body["body"].points_at(world, xyz)[:, body["trunk"], 1].min(), 0.)
        self.assertGreaterEqual(body["left"][0].points_at(world, xyz)[:, :, 1].min(), 0.)

    def test_a_short_dip_does_not_lift_a_glide_without_stationary_feet(self):
        data = acted([({}, (0., -.03*k, -.12 if k == 10 else 0.)) for k in range(30)])
        local, root, report = asset.retarget(data, dict(feet="source"))
        self.assertIsNone(report["soles"]["standMetres"])
        low = asset.mend.soles(local, root, SK)[0]
        self.assertLess(abs(np.median(low.min(axis=1))), .003)
        self.assertLess(low.min(), -.1)

    def test_an_isolated_dip_does_not_lift_an_uneven_glide(self):
        poses = [({}, (0., -.03*k, .02*np.sin(2*np.pi*k/30))) for k in range(30)]
        def height():
            local, root, _ = asset.retarget(acted(poses), dict(feet="source"))
            return np.median(asset.mend.soles(local, root, SK)[0])
        before = height()
        poses[22] = ({}, (0., -.66, poses[22][1][2]-.12))
        self.assertAlmostEqual(height(), before, delta=.005)

    def test_one_trembling_toe_does_not_lift_the_body(self):
        still = [{"Spine": turn("x", k % 4)} for k in range(30)]
        good = master(acted(still))
        still[12] = dict(still[12], LeftToeBase=turn("x", 60))
        _, xyz, _, report = master(acted(still))
        np.testing.assert_allclose(xyz[:, 0, 1], good[1][:, 0, 1], atol=.004)
        self.assertLess(abs(report["soles"]["standMetres"]), .005)
        self.assertLess(report["soles"]["lowestMetres"], -.02)
        self.assertEqual(report["soles"]["lowestFrame"], 12)
        self.assertAlmostEqual(report["lowestSoleMetres"], report["soles"]["lowestMetres"], places=6)

    def test_a_step_down_is_still_a_floor(self):
        """The lowest place where somebody stands is the floor, also if the rest of the clip is higher."""
        data = acted([({}, (0., 0., .3))]*30+[({}, (0., 0., .3-.03*k)) for k in range(1, 10)]+[({}, (0., 0., 0.))]*8)
        _, xyz, _, report = master(data)
        self.assertLess(abs(report["soles"]["lowestMetres"]), .01)
        self.assertAlmostEqual(report["soles"]["standMetres"], 0., places=3)
        self.assertGreater(report["soles"]["levels"][0], .2)
        self.assertGreater(at(xyz, "LeftFoot")[0, 1]-at(xyz, "LeftFoot")[-1, 1], .2)

    def test_who_goes_straight_up_and_down_stands_only_before_and_after(self):
        up = [({}, (0., 0., max(0., 3.*k/30-.5*9.8*(k/30)**2))) for k in range(19)]
        _, _, _, report = master(acted([({}, (0., 0., 0.))]*8+up+[({}, (0., 0., 0.))]*8))
        self.assertGreater(report["soles"]["lowestMetres"], -.005)
        self.assertLess(report["soles"]["standingShare"], .55)
        # Cut out of the air nobody stands, and the lowest point is all that is known.
        _, _, _, report = master(acted(up[2:17]))
        self.assertIsNone(report["soles"]["standMetres"])
        self.assertGreater(report["soles"]["lowestMetres"], -.031)

    def test_the_offset_of_the_caller_counts_from_there(self):
        data = acted([{"Spine": turn("x", k)} for k in range(12)])
        one, other = master(data)[1], master(data, groundOffsetMetres=.15)[1]
        np.testing.assert_allclose(other[..., 1]-one[..., 1], .15, atol=1e-9)


def swaying(n=40):
    """Somebody who shifts the hips to and fro on feet that stand. The thighs of this character are long and its shins short, so on another body the feet slide."""
    data = clip(count=1)
    names, rest = data["names"], data["rest"].copy()
    index = {name: i for i, name in enumerate(names)}
    for side in ("Left", "Right"):
        rest[index[side+"Leg"], 2] -= .12
    poses = []
    for k in range(n):
        away = np.array([0., .14*np.sin(k*.25), -.03])
        turns = {}
        for side in ("Left", "Right"):
            hip, knee, foot = (rest[index[side+part], :3] for part in ("UpLeg", "Leg", "Foot"))
            a, b, way = np.linalg.norm(knee-hip), np.linalg.norm(foot-knee), foot-(hip+away)
            far = np.linalg.norm(way)
            out = np.arccos(np.clip((a*a+far*far-b*b)/(2*a*far), -1, 1))
            line = way/far
            front = np.array([0., -1., 0.])-line*(line @ [0., -1., 0.])
            middle = line*np.cos(out)+front/np.linalg.norm(front)*np.sin(out)
            thigh = asset.fingers._swing(knee-hip, middle)
            shin = asset.fingers._swing(thigh @ (foot-knee), way-a*middle) @ thigh
            turns[side+"UpLeg"] = Rotation.from_matrix(thigh)
            turns[side+"Leg"] = Rotation.from_matrix(thigh.T @ shin)
            turns[side+"Foot"] = Rotation.from_matrix(shin.T)
        poses.append(body(rest, data["parents"], names, turns, away))
    return dict(data, rest=rest, frames=np.stack(poses))


class Feet(unittest.TestCase):
    def test_a_pivot_keeps_the_rotation_and_original_floor(self):
        data = acted([{"Hips": turn("z", k)} for k in range(35)])
        local, root, report = asset.retarget(data, {})
        plain, _, _ = asset.retarget(data, dict(feet="source"))
        self.assertFalse(report["feet"]["changed"])
        np.testing.assert_array_equal(local, plain)
        self.assertLess(abs(asset.mend.soles(local, root, SK)[0].min()), 1e-15)

    def test_no_hold_for_millimetres(self):
        local = np.tile(np.eye(3), (40, 77, 1, 1))
        root = np.zeros((40, 3))
        root[:, 1] = -asset.mend.soles(local, root, SK)[0].min()
        root[:, 2] = np.linspace(0., .008, 40)
        np.testing.assert_array_equal(asset.mend.hold(local, root, SK)[0], local)

    def test_no_new_knee_snap_at_toe_off(self):
        local = np.tile(np.eye(3), (40, 77, 1, 1))
        root = np.zeros((40, 3))
        # Fast motion elsewhere masks the shin jump in the whole clip's peak speed.
        local[:, NAMES.index("LeftLeg")] = turn("x", -23).as_matrix()
        local[:, NAMES.index("LeftFoot")] = turn("x", 23).as_matrix()
        local[:, NAMES.index("LeftArm")] = turn("x", np.arange(40)[:, None]*35.).as_matrix()
        root[:, 1] -= asset.mend.soles(local, root, SK)[0][:, 0]
        root[:, 2] = np.interp(np.arange(40), [0, 22, 39], [0., .088, .513])
        held, _, told = asset.mend.hold(local, root, SK)
        shin = at(held, "LeftShin")
        self.assertLessEqual(asset.mend._apart(shin[1:], shin[:-1]).max(), 5.)
        self.assertIn("limited", told)

    def test_remaining_drift_is_told_even_if_the_hold_helped(self):
        data = acted([({}, (.004*k, 0., 0.)) for k in range(30)])
        report = master(data)[3]
        self.assertTrue(report["feet"]["changed"])
        self.assertGreater(report["feet"]["driftMetres"], .03)
        self.assertTrue(any("standing foot drifts" in w for w in report["warnings"]))

    def path(self, xyz):
        """Metres that both ankles go over the ground."""
        return sum(np.linalg.norm(np.diff(at(xyz, side+"Foot")[:, [0, 2]], axis=0), axis=1).sum() for side in ("Left", "Right"))

    def test_feet_that_stand_in_the_file_stand_on_the_other_body_too(self):
        data = swaying()
        i = data["names"].index("LeftFoot")
        self.assertLess(np.ptp(data["frames"][:, i, :3], axis=0).max(), 1e-9)
        _, left, _, said = master(data, feet="source")
        self.assertGreater(self.path(left), .04)
        self.assertEqual(said["feet"], dict(way="source", changed=False))
        _, held, _, report = master(data)
        self.assertLess(self.path(held), .35*self.path(left))
        self.assertTrue(report["feet"]["changed"])
        self.assertLess(report["feet"]["driftMetres"], .5*report["feet"]["driftBeforeMetres"])
        np.testing.assert_allclose(held[:, 0], left[:, 0], atol=1e-9)

    def test_what_comes_back_from_this_engine_is_left_alone(self):
        local = np.tile(np.eye(3), (12, 77, 1, 1))
        local[:, NAMES.index("LeftArm")] = turn("x", 50).as_matrix()
        local[:, NAMES.index("LeftForeArm")] = np.stack([turn("y", -6*k).as_matrix() for k in range(12)])
        xyz, world = posed(SK, local, np.tile([0., 1., 0.], (12, 1)))
        up = turn("x", 90)
        rows = lambda p, r: np.column_stack((up.apply(p), (up*Rotation.from_matrix(r)).as_quat()))  # noqa: E731
        data = dict(names=NAMES, parents=SK.joint_parents.tolist(), fps=30, rest=rows(SK.neutral_joints.numpy(), np.tile(np.eye(3), (77, 1, 1))),
                    frames=[rows(p, r) for p, r in zip(xyz, world)])
        found, _, report = asset.retarget(data, dict(scale=1.))
        np.testing.assert_allclose(found, local, atol=5e-6)
        self.assertEqual(report["feet"]["way"], "source")
        self.assertIn("skeleton of the engine", report["feet"]["note"])
        self.assertNotIn("hinges", report)

    def test_in_place_holds_the_feet_first_and_takes_the_way_out_then(self):
        _, xyz, _, report = master(swaying(), rootMotion="inPlace")
        np.testing.assert_allclose(xyz[:, 0, [0, 2]], 0., atol=1e-12)
        self.assertTrue(report["feet"]["changed"])


if __name__ == "__main__":
    unittest.main()
