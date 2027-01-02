"""One pose of a clip changed and the motion around it made again. Without a model: a network that is made up here draws the clip with the wanted pose
in it, and slides or leans if a test wants it to."""
import unittest
from unittest.mock import patch

from jsonschema import ValidationError
import numpy as np
from scipy.spatial.transform import Rotation

from compose import mix, skeleton
import motion_feet as feet
import motion_hyperlink as link
import motion_repose as repose
from motion_quality import target_points
import plugin
from test_motion_feet import on_steps, person, ramp, stair_edit, turned
from test_motion_feet_jobs import Studio


def at(r, p, sk):
    import torch
    return sk.fk(torch.as_tensor(np.asarray(r, float)), torch.as_tensor(np.asarray(p, float)))[1].numpy()


class Bend(unittest.TestCase):
    def test_a_target_at_the_base_of_a_limb_stays_finite(self):
        pose = repose.Pose(self.r[0], self.p[0], self.sk)
        for joint, start in (("left-hand", "LeftArm"), ("right-foot", "RightLeg")):
            with self.subTest(joint=joint), np.errstate(invalid="raise", divide="raise"):
                r, p, off, _ = repose.bend(self.r[0], self.p[0], self.sk, joint, pose.of(start), [False, False])
                self.assertTrue(np.isfinite(r).all() and np.isfinite(p).all() and np.isfinite(off))

    def setUp(self):
        self.r, self.p, self.sk = person(1)
        self.names = self.sk.bone_order_names
        self.here = dict(zip(self.names, at(self.r, self.p, self.sk)[0]))

    def bent(self, joint, way, standing=(True, True), also=None):
        name = dict(pelvis="Hips").get(joint, joint.title().replace("-", ""))
        r, p, off, lift = repose.bend(self.r[0], self.p[0], self.sk, joint, self.here[name]+way, standing, also)
        return dict(zip(self.names, at(r[None], p[None], self.sk)[0])), off, lift, r

    def test_every_joint_gets_to_its_place_and_the_feet_stay(self):
        for joint, way in (("pelvis", [.1, -.1, .05]), ("pelvis", [0., -.35, .05]), ("left-hand", [.1, .3, .25]), ("right-hand", [-.2, .5, .3]), ("right-hand", [0., -.1, .75])):
            with self.subTest(joint, way=way):
                there, off, _, _ = self.bent(joint, way)
                self.assertLess(off, .001)
                for name in ("LeftToeBase", "RightToeBase"):
                    np.testing.assert_allclose(there[name], self.here[name], atol=1e-4)

    def test_a_foot_goes_and_the_other_one_stays(self):
        there, off, lift, r = self.bent("right-foot", [-.05, .12, .25], (True, False))
        self.assertLess(off, .001)
        np.testing.assert_allclose(there["LeftFoot"], self.here["LeftFoot"], atol=1e-6)
        self.assertEqual(lift, [0., 0.])

    def test_a_foot_that_does_not_stand_comes_along_with_the_pelvis(self):
        there, off, _, _ = self.bent("pelvis", [.03, -.02, .05], (True, False))
        np.testing.assert_allclose(there["RightFoot"]-self.here["RightFoot"], [.03, -.02, .05], atol=1e-6)
        np.testing.assert_allclose(there["LeftFoot"], self.here["LeftFoot"], atol=1e-6)

    def test_the_heel_comes_up_when_the_pelvis_goes_deep(self):
        there, off, lift, r = self.bent("pelvis", [0., -.4, .15])
        self.assertLess(off, .001)
        for side, name in enumerate(("LeftFoot", "RightFoot")):
            self.assertGreater(lift[side], 5.)
            self.assertGreater(there[name][1], self.here[name][1]+.01)
            bent = -np.degrees(Rotation.from_matrix(r[self.names.index(name)]).as_rotvec()[0])
            self.assertLess(bent, repose.BEND+.1)

    def test_what_was_moved_before_stays_while_something_else_goes(self):
        first, second = self.here["RightHand"]+[-.1, .35, .4], self.here["LeftHand"]+[.05, .3, .35]
        hips = self.here["Hips"]+[.05, -.15, .05]
        foot = self.here["RightFoot"]+[-.05, .12, .2]
        for joint, goal, also, stands in (("left-hand", second, {"right-hand": first}, (True, True)), ("pelvis", hips, {"right-hand": first}, (True, True)),
                                          ("right-hand", first, {"pelvis": hips}, (True, True)), ("right-hand", first, {"left-hand": second, "pelvis": hips}, (True, True)),
                                          ("left-hand", second, {"right-foot": foot}, (True, False))):
            with self.subTest(joint, also=list(also)):
                name = repose.bone(joint)
                there, off, _, _ = self.bent(joint, goal-self.here[name], stands, also)
                self.assertLess(off, .001)
                for other, place in also.items():
                    np.testing.assert_allclose(there[repose.bone(other)], place, atol=.001)
                np.testing.assert_allclose(there["LeftToeBase"], self.here["LeftToeBase"], atol=1e-3)

    def test_what_no_arm_reaches_is_told_as_a_distance(self):
        there, off, _, _ = self.bent("left-hand", [0., 1.6, 1.5])
        self.assertGreater(off, .2)
        self.assertTrue(all(np.isfinite(value).all() for value in there.values()))
        np.testing.assert_allclose(there["LeftToeBase"], self.here["LeftToeBase"], atol=1e-3)


class Questions(unittest.TestCase):
    def test_a_step_for_balance_releases_the_pelvis_target_immediately(self):
        edit = self.edit(way=(.4, 0., 0.))
        self.assertFalse(edit.told)
        self.assertIn("weight", edit.why)
        tracks, origin, _ = edit.tracks(edit.told)
        np.testing.assert_allclose(tracks[-1]["root_positions"][0]+origin, edit.request["position"], atol=1e-6)
        self.assertAlmostEqual(edit.pose(edit.told)[0][2], 0.)

    def test_free_feet_do_not_pull_a_pelvis_target_down(self):
        r, p, sk = person(90, 77, hips=75.)
        p += [3., 0., -2.]
        request = dict(joint="pelvis", frame=45, position=[3., 1.10, -2.])
        for held in (False, True):
            edit = repose.Edit(dict(local_rot_mats=r, root_positions=p), request, held)
            tracks, origin, _ = edit.tracks(False)
            np.testing.assert_allclose(tracks[-1]["root_positions"][0]+origin, request["position"], atol=1e-6)

    def test_the_two_samples_at_each_loop_end_stay_intact(self):
        from motion_quality import cycle_evidence, pose_tracks
        r, p, sk = person(90)
        data = pose_tracks(r, p, sk, 30)
        data["foot_contacts"][:] = 0
        for frame, neighbour in ((15, 1), (74, -2)):
            edit = repose.Edit(data, dict(joint="pelvis", frame=frame, position=[0., .9, 0.]))
            q, root = r.copy(), p.copy()
            root[neighbour, 0] += .01
            q[neighbour, sk.bone_order_names.index("LeftArm")] = turned(4.) @ q[neighbour, sk.bone_order_names.index("LeftArm")]
            result = edit.joined(data, dict(local_rot_mats=q, root_positions=root), np.zeros(3))
            # The drift of the feet is that of the whole clip. All the rest is measured at the two ends.
            after, before = ({k: v for k, v in cycle_evidence(x, sk, 30, "inPlace").items() if k != "sidewaysDriftMetres"} for x in (result, data))
            self.assertEqual(after, before)
            for key in data:
                edge = [0, 1, -2, -1]
                self.assertEqual(data[key][edge].tobytes(), result[key][edge].tobytes(), key)

    def test_an_edit_cannot_report_zero_for_an_uncertain_foot(self):
        edit = self.edit(way=(0., 0., 0.), left=[0., .25, 0.])
        r, p, _ = person(135, 77, left=[0., .25, 0.])
        row = edit.judge(dict(local_rot_mats=r, root_positions=p))
        self.assertIsNone(row["slideMetres"])
        self.assertIn("not sure", feet.chosen([row], 0))
        self.assertFalse(edit.bad(row))
        self.assertEqual(feet.pick([row], edit.own[0]), 0)
        note = repose._say(dict(frame=60, joint="pelvis", offMetres=0., feetTold=False, feetFree=edit.why, slideOfTheClipMetres=edit.own[0]), row)
        self.assertIn("not sure", note)

    def after_landing(self, distances, *, both=False, pinned=False):
        """Support is uncertain before the landing. All added travel is on the floor."""
        from motion_quality import pose_tracks
        frames = np.arange(90)
        left = ramp(90, 27, 39, [0., -.12, 0.])+[0., .12, 0.]
        r, p, sk = person(90, 77, left=left)
        original = pose_tracks(r, p, sk, 30)
        request = dict(source="clip.npz", frame=55, joint="pelvis", position=[0., .97, 0.])
        ankle = original["posed_joints"][55, sk.bone_order_names.index("LeftFoot")]
        earlier = [dict(frame=55, joint="left-foot", position=ankle.tolist())] if pinned else []
        root = np.interp(frames, [35, 55, 75], [0., -.03, 0.])[:, None]*[0., 1., 0.]
        path = np.interp(frames, [55, 66, 77] if pinned else [42, 55, 68], [0., 1., 0.])[:, None]*[1., 0., 0.]
        draws = iter(distances)

        def model(texts, lengths, *, num_samples, **kwargs):
            samples = []
            for _ in range(num_samples):
                way = path*next(draws)
                samples.append(person(90, 77, root=root, left=left+way, right=-way if both else 0.))
            return dict(local_rot_mats=np.stack([r for r, _, _ in samples]), root_positions=np.stack([p for _, p, _ in samples]))
        model.skeleton = skeleton(30)
        with patch.object(plugin, "source"), patch("engine.arrays", return_value=original), patch.object(repose, "edits_of", return_value=earlier):
            result = repose.generate(dict(edit=request, segments=[dict(text="Stand still.", seconds=3)]), lambda _: None, "cpu", model)
        self.assertIsNone(result["edit"]["slideOfTheClipMetres"])
        self.assertTrue(result["edit"]["arrived"])
        toes = result["batch"][0]["posed_joints"][40:, [sk.bone_order_names.index(side+"ToeBase") for side in feet.SIDES]]
        return result, np.linalg.norm(np.diff(toes[:, :, [0, 2]], axis=0), axis=2).sum()

    def test_both_feet_count_toward_the_retry_after_landing(self):
        result, travel = self.after_landing([.07, 0., 0.], both=True)
        self.assertAlmostEqual(travel, 0., 4)
        self.assertEqual(result["choice"]["used"], 2)
        self.assertIn("16 cm", result["choice"]["rows"][0]["flaw"])

    def test_a_foot_pinned_by_an_earlier_edit_can_still_drag_afterwards(self):
        result, travel = self.after_landing([.12, 0., 0.], pinned=True)
        self.assertLess(result["edit"]["earlier"][0]["offMetres"], 1e-6)
        self.assertAlmostEqual(travel, 0., 4)
        self.assertEqual(result["choice"]["used"], 2)
        self.assertIn("24 cm", result["choice"]["rows"][0]["flaw"])

    def test_least_added_planted_travel_wins_when_all_retries_fail(self):
        result, travel = self.after_landing([.18, .12, .09])
        self.assertAlmostEqual(travel, .18, 4)
        self.assertEqual(result["choice"]["used"], 3)
        rows = result["choice"]["rows"]
        self.assertTrue(all(row["slideMetres"] is None and not row["fit"] for row in rows))
        self.assertEqual([row["addedPlantedMetres"] for row in rows], [.36, .24, .18])

    def test_an_edit_that_drags_a_foot_after_an_ascent_is_retried(self):
        from motion_quality import pose_tracks
        for source, jitter, distance in ((.003, .003, None), (.003, 0., .24), (0., 0., .24)):
            with self.subTest(source=source, jitter=jitter):
                r, p, sk = stair_edit(source, travel=0., drop=0.)
                original = pose_tracks(r, p, sk, 30)
                edit = repose.Edit(original, dict(frame=55, joint="pelvis", position=(p[55]-[0., .03, 0.]).tolist()))
                r, p, sk = stair_edit(jitter, travel=.05)
                self.assertFalse(edit.bad(edit.judge(pose_tracks(r, p, sk, 30))))
                r, p, sk = stair_edit(jitter)
                still, pins = edit.still()
                data, report = feet.finish(pose_tracks(r, p, sk, 30), sk, window=(25, 86), still=still, still_feet=pins)
                for receipt in (report, None):
                    row = edit.judge(data, receipt, edit.told)
                    self.assertTrue(edit.bad(row))
                    self.assertEqual(row["slideMetres"], distance)
                    if source:
                        self.assertIn("24 cm", row["flaw"])

    def test_a_retry_that_drags_a_foot_on_a_wavering_step_is_ranked_by_that_drag(self):
        from motion_quality import pose_tracks
        r, p, sk = stair_edit(.003, travel=0., drop=0.)
        edit = repose.Edit(pose_tracks(r, p, sk, 30), dict(frame=55, joint="pelvis", position=(p[55]-[0., .03, 0.]).tolist()))
        still, pins = edit.still()
        rows = []
        for travel in (.18, .12, .09):
            r, p, sk = stair_edit(.003, travel=travel, drop=0.)
            data, report = feet.finish(pose_tracks(r, p, sk, 30), sk, window=(25, 86), still=still, still_feet=pins)
            row = edit.judge(data, report, edit.told)
            self.assertIsNone(row["slideMetres"])
            self.assertIn("at the same height", row.get("flaw", ""))
            rows.append(row)
        self.assertEqual([round(row["addedPlantedMetres"], 2) for row in rows], [.36, .24, .18])
        self.assertEqual(feet.pick(rows, edit.own[0]), 2)

    def test_a_wavering_right_foot_cannot_hide_added_drag_on_the_left(self):
        from motion_quality import pose_tracks
        for source, candidate in ((90, 90), (32, 90), (77, 32)):
            with self.subTest(source=source, candidate=candidate):
                r, p, sk = stair_edit(0., travel=0., drop=0., right_until=source)
                original = pose_tracks(r, p, sk, 30)
                edit = repose.Edit(original, dict(frame=55, joint="pelvis", position=(p[55]-[0., .03, 0.]).tolist()))
                r, p, sk = stair_edit(0., right_until=candidate)
                joined = edit.joined(original, dict(local_rot_mats=r, root_positions=p), np.zeros(3))
                still, pins = edit.still()
                data, report = feet.finish(joined, sk, window=(edit.first-1, edit.end+1), still=still, still_feet=pins)
                row = edit.judge(data, report, edit.told)
                self.assertEqual(edit.own[0] is None, source > 32)
                self.assertEqual(row["slideMetres"], None if candidate > 32 else .24)
                self.assertLess(row["offMetres"], .001)
                self.assertTrue(edit.bad(row))
                self.assertIn("left foot", row["flaw"])
                self.assertIn("24 cm", row["flaw"])

    def test_a_wavering_right_foot_does_not_make_existing_or_requested_travel_a_flaw(self):
        from motion_quality import pose_tracks
        r, p, sk = stair_edit(0., right_until=90)
        data = pose_tracks(r, p, sk, 30)
        for joint, travel in (("pelvis", .12), ("left-foot", 0.)):
            with self.subTest(joint=joint):
                goal = data["posed_joints"][55, sk.bone_order_names.index(repose.bone(joint))]
                r, p, sk = stair_edit(0., travel=travel, drop=0., right_until=90)
                edit = repose.Edit(pose_tracks(r, p, sk, 30), dict(frame=55, joint=joint, position=goal.tolist()))
                self.assertFalse(edit.bad(edit.judge(data)))

    def test_a_requested_foot_move_on_a_wavering_step_does_not_trigger_a_retry(self):
        from motion_quality import pose_tracks
        r, p, sk = stair_edit(.003, travel=0., drop=0.)
        original = pose_tracks(r, p, sk, 30)
        r, p, sk = stair_edit(.003, drop=0.)
        data = pose_tracks(r, p, sk, 30)
        goal = data["posed_joints"][55, sk.bone_order_names.index("LeftFoot")]
        edit = repose.Edit(original, dict(frame=55, joint="left-foot", position=goal.tolist()))
        self.assertFalse(edit.bad(edit.judge(data)))

    def test_a_glide_is_not_pinned_in_an_edit(self):
        way = ramp(135, 0, 134, [0., 0., .6])
        edit = self.edit(left=way, right=way, root=way)
        self.assertEqual(feet.hold(edit.r, edit.p, edit.sk)[2]["stands"], 0)
        self.assertEqual(edit.stand, [False, False])
        self.assertFalse(edit.told)

    def edit(self, joint="pelvis", way=(0., -.1, 0.), n=135, frame=60, **body):
        r, p, sk = person(n, 77, **body)
        name = dict(pelvis="Hips").get(joint, joint.title().replace("-", ""))
        place = at(r, p, sk)[frame, sk.bone_order_names.index(name)]
        return repose.Edit(dict(local_rot_mats=r, root_positions=p), dict(frame=frame, joint=joint, position=(place+way).tolist()))

    def test_the_model_is_told_the_feet_only_where_both_stand(self):
        self.assertTrue(self.edit().told)
        self.assertTrue(self.edit("right-hand", (0., .2, .2)).told)
        step = ramp(135, 50, 66, [0., 0., .3])
        step[:, 1] = .12*np.sin(np.pi*np.interp(np.arange(135), [49, 67], [0., 1.]))
        for edit, why in ((self.edit(left=step, root=ramp(135, 45, 70, [0., 0., .15])), "not both feet stand"), (self.edit("left-foot", (0., .1, .1)), "a foot is what moves"),
                          (self.edit(way=(.45, -.12, 0.)), "weight")):
            self.assertFalse(edit.told)
            self.assertIn(why, edit.why)

    def test_feet_on_steps_stand_there(self):
        r, p, sk = on_steps(135, slip=.02)
        place = at(r, p, sk)[70, sk.bone_order_names.index("Hips")]
        edit = repose.Edit(dict(local_rot_mats=r, root_positions=p), dict(frame=70, joint="pelvis", position=(place+[0., -.05, 0.]).tolist()))
        self.assertEqual((edit.stand, edit.told), ([True, True], True), edit.why)
        # The bent pose keeps both on their steps, and what they slide there counts.
        there = at(edit.key[0][None], edit.key[1][None], edit.sk)[0]
        for name in ("LeftToeBase", "RightToeBase"):
            np.testing.assert_allclose(there[edit.names.index(name)], at(r, p, sk)[70, sk.bone_order_names.index(name)], atol=.002)
        row = edit.judge(dict(local_rot_mats=r, root_positions=p))
        self.assertGreater(edit.own[0], .02)
        self.assertAlmostEqual(row["slideMetres"], edit.own[0], 3)

    def test_the_weight_of_a_body_is_above_its_feet_or_beside_them(self):
        r, p, sk = person(1)
        place, names = at(r, p, sk)[0], sk.bone_order_names
        self.assertEqual(repose.beside(place, names), 0.)
        for way in ([.5, 0., 0.], [0., 0., -.4]):
            far = place.copy()
            far[[k for k, name in enumerate(names) if not name.endswith(("Foot", "ToeBase"))]] += way
            self.assertGreater(repose.beside(far, names), .2)
            # Somebody who moves that way or back may be on the way to his feet.
            self.assertLess(repose.beside(far, names, np.array(way)*-3.), .05)

    def test_what_is_pinned_and_what_is_asked(self):
        from kimodo.constraints import load_constraints_lst
        edit = self.edit(root=ramp(135, 0, 134, [0., 0., .1])+[2., 0., 3.])
        rows, origin, heading = edit.tracks(True)
        self.assertEqual([row["type"] for row in rows], ["fullbody", "end-effector", "right-foot", "left-foot", "root2d", "end-effector"])
        pins = rows[0]["frame_indices"]
        self.assertEqual([f for f in pins if 31 <= f <= 89], [*range(31, 36), *range(85, 90)])
        self.assertLess(len(pins), 20)
        self.assertEqual({row["frame_indices"][0] for row in rows[2:]}, {60})
        self.assertAlmostEqual(origin[1], 0.)
        self.assertLess(np.abs(np.array(rows[0]["root_positions"])[0][[0, 2]]).max(), .1)
        self.assertAlmostEqual(heading, 0., 2)
        self.assertEqual([row["type"] for row in edit.tracks(False)[0]], ["fullbody", "end-effector", "root2d", "end-effector"])
        self.assertEqual(self.edit("left-hand", (0., .1, 0.)).tracks(False)[0][-1]["type"], "left-hand")
        self.assertEqual(len(load_constraints_lst(rows, skeleton(30))), 6)

    def test_a_long_clip_shows_the_model_ten_seconds(self):
        self.assertEqual([repose.context(count, frame) for count, frame in ((135, 60), (300, 200), (900, 100), (900, 450), (900, 880))], [(0, 135), (0, 300), (0, 300), (300, 600), (600, 900)])
        self.assertEqual([repose.span(135, frame) for frame in (60, 15, 119)], [(31, 90), (0, 45), (90, 135)])
        edit = self.edit(n=700, frame=400)
        self.assertEqual(edit.seen, (250, 550))
        self.assertLess(max(edit.tracks(True)[0][0]["frame_indices"]), 300)
        for frame in (15, 119):
            pins = self.edit(frame=frame).tracks(False)[0][0]["frame_indices"]
            self.assertFalse([f for f in pins if abs(f-frame) < 10])


STANDS = dict(text="A person stands.", seconds=4.5)


class Jobs(Studio):
    """The network draws the source clip with the pose of the edit in it. slip: how far the left foot slides meanwhile, for each result in turn."""
    slip, lean, jump, fingers, share, late = (0.,), (0.,), (0.,), 25., 1., None

    def setUp(self):
        super().setUp()
        self.made = 0
        self.edit = None

    def drawn(self, n, k, samples):
        r, p, sk = person(n, 77)
        r[:, sk.bone_order_names.index("LeftHandIndex2")] = turned(self.fingers, "z")
        if self.edit is not None:
            r[:, sk.bone_order_names.index("LeftHandIndex2")] = np.eye(3)      # The model knows no fingers.
            index, share = self.made, np.interp(np.arange(n), [40, 60, 80], [0., self.share, 0.])
            self.made += 1
            key, hips, _, _ = self.edit.key
            r[:, self.edit.mine] = mix(r[:, self.edit.mine], np.broadcast_to(key, (n, 30, 3, 3)), share[:, None, None])
            p = p+(hips-p)*share[:, None]
            slip = self.slip[min(index, len(self.slip)-1)]
            foot = sk.bone_order_names.index("LeftLeg")
            r[:, foot] = r[:, foot] @ Rotation.from_euler("z", slip*np.sin(np.linspace(0., 3*np.pi, n))[:, None]**2, degrees=True).as_matrix()
            lean = self.lean[min(index, len(self.lean)-1)]
            r[65:67, foot] = r[65:67, foot] @ turned(self.jump[min(index, len(self.jump)-1)], "x")
            r[:, sk.bone_order_names.index("Spine1")] = turned(-lean, "x") @ r[:, sk.bone_order_names.index("Spine1")]
        return r, p, sk

    def clip(self):
        done = self.run_job(segments=[STANDS], feet="model")
        item = next(row for row in done["rlink"]["artifacts"] if row["role"] == "master")
        return done, item["path"], item["sha256"]

    def ask(self, joint="pelvis", way=(0., -.12, 0.), frame=60, **more):
        self.edit = self.broken = None
        source, path, digest = self.clip()
        data = self.motion(source)
        sk = skeleton(77)
        request = dict(source=path, frame=frame, joint=joint, position=(target_points(data, sk, joint)[frame]+way).tolist())
        self.edit, self.made, self.asked, self.broken = repose.Edit(data, request), 0, [], self.late
        done = self.run_job(segments=[STANDS], edit=request, expectedSources={path: digest}, seed=7, **more)
        return data, done

    def test_the_pose_is_reached_and_everything_far_from_it_keeps_its_bytes(self):
        for joint, way in (("pelvis", (0., -.12, 0.)), ("right-hand", (0., .3, .3)), ("left-foot", (0., .1, .15))):
            with self.subTest(joint):
                old, done = self.ask(joint, way)
                self.assertEqual(done["state"], "done", done)
                new = self.motion(done)
                for part in (slice(0, 32), slice(89, None)):
                    for key, value in old.items():
                        self.assertEqual(new[key][part].tobytes(), value[part].tobytes(), key)
                self.assertGreater(np.abs(new["local_rot_mats"][60]-old["local_rot_mats"][60]).max(), .05)
                # The model draws no fingers. Those of the clip stay.
                finger = skeleton(77).bone_order_names.index("LeftHandIndex2")
                np.testing.assert_allclose(new["local_rot_mats"][:, finger], old["local_rot_mats"][:, finger], atol=1e-6)
                row = done["result"]["candidates"][0]
                self.assertTrue(row["edit"]["arrived"])
                self.assertLess(row["edit"]["offMetres"], .005)
                actual = target_points(new, skeleton(77), joint)[60]
                np.testing.assert_allclose(actual, row["edit"]["position"], atol=.005)
                self.assertEqual(row["edit"]["feetTold"], joint != "left-foot")
                self.assertNotIn("choice", row)
                self.assertEqual([call["samples"] for call in self.asked], [1])
                self.assertEqual((row["seed"], row["batch"], row["sample"], row["batchSize"]), (7, 1, 1, 1))
                self.assertEqual(done["result"]["replaceRange"]["preservedFrames"], 135-59)
                checks = {check["name"]: check["status"] for check in done["rlink"]["checks"]}
                self.assertEqual((checks["outside_unchanged"], checks["effector_targets"]), ("passed", "passed"))
                master = next(item for item in done["rlink"]["artifacts"] if item["role"] == "master")
                self.assertEqual((master["edit"], master["fidelity"]), (row["edit"], "generated"))
                self.assertIn(done["rlink"]["sources"][0], done["rlink"]["sourceHashes"])
                meta = plugin.read(self.home/f"jobs/{done['id']}/01/meta.json")
                self.assertEqual(meta["generationConfig"]["edit"]["frame"], 60)
                config = meta["generationConfig"]
                self.assertEqual(config["rootMargin"], self.asked[0]["root_margin"])
                self.assertEqual(config["heading"], self.asked[0]["first_heading_angle"])
                self.assertEqual(config["edit"]["contextStartFrame"], 0)
                np.testing.assert_allclose(config["edit"]["origin"], self.edit.tracks(False)[1])
                self.assertNotIn("jobs/", str(meta["generationConfig"]))

    def test_the_heel_degrees_of_an_edit_is_that_of_the_motion_it_delivers(self):
        old, done = self.ask("pelvis", (0., -.4, 0.))
        row = done["result"]["candidates"][0]
        self.assertTrue(row["edit"]["feetTold"])
        self.assertGreater(max(self.edit.key[3]), 5.)               # The bent pose of the edit goes up on the balls of the feet.
        self.assertEqual(row["edit"].get("heelDegrees", 0.), row["feet"]["heelDegrees"])

    def test_two_more_are_made_only_if_the_first_is_not_good(self):
        self.slip = (18., 12., 0.)
        with patch.object(feet, "hold", side_effect=lambda r, p, sk, **more: (np.array(r, float), np.array(p, float), dict(stands=0, movedMetres=0., loweredMetres=0., heelDegrees=0., givenBack=0))):
            old, done = self.ask()
        self.assertEqual([(call["samples"], len(call["constraints"])) for call in self.asked], [(1, 6), (2, 6)])
        row = done["result"]["candidates"][0]
        self.assertEqual((row["choice"]["made"], row["choice"]["used"]), (3, 3))
        self.assertEqual((row["seed"], row["batch"], row["sample"], row["batchSize"]), (8, 2, 2, 2))
        self.assertTrue(row["choice"]["note"].startswith("The first result was not good. Made 3 and used number 3: its feet slide 0 cm."), row["choice"]["note"])

    def test_feet_that_make_the_body_lean_back_are_let_go(self):
        self.lean = (20., 20., 20., 0.)
        old, done = self.ask()
        self.assertEqual([(call["samples"], len(call["constraints"])) for call in self.asked], [(1, 6), (2, 6), (3, 4)])
        row = done["result"]["candidates"][0]
        self.assertFalse(row["edit"]["feetTold"])
        self.assertIn("leans back", row["edit"]["feetFree"])
        self.assertEqual((row["choice"]["made"], row["choice"]["used"]), (6, 4))

    def test_a_leg_that_jumps_is_not_good(self):
        self.jump = (30., 0., 30.)
        old, done = self.ask()
        row = done["result"]["candidates"][0]
        self.assertEqual((row["choice"]["made"], row["choice"]["used"]), (3, 2))
        self.assertIn("a leg jumps at frame 6", row["choice"]["note"])
        self.assertNotIn("flaw", row["edit"])
        # If all do, it is said, and the feet are not let go for it.
        self.jump = (30.,)
        old, done = self.ask()
        row = done["result"]["candidates"][0]
        self.assertEqual(row["choice"]["made"], 3)
        self.assertRegex(row["edit"]["flaw"], r"^a leg jumps at frame 6\d$")
        import motion_findings
        listed = motion_findings.beside(done)["rlink"]
        self.assertTrue(listed["findingsInfo"]["complete"], listed["findingsInfo"])
        self.assertIn("edit_flaw", [item["code"] for item in listed["findings"]])

    def test_a_place_that_nobody_reaches_is_said_and_not_tried_again_and_again(self):
        old, done = self.ask("right-hand", (0., 1.2, 1.))
        row = done["result"]["candidates"][0]["edit"]
        self.assertFalse(row["arrived"])
        self.assertIn("does not get there", row["fix"])
        self.assertLessEqual(sum(call["samples"] for call in self.asked), 3)
        self.assertIn(("effector_targets", "failed"), [(check["name"], check["status"]) for check in done["rlink"]["checks"]])
        import motion_findings
        listed = motion_findings.beside(done)["rlink"]
        self.assertTrue(listed["findingsInfo"]["complete"], listed["findingsInfo"])
        self.assertEqual([(row["code"], row.get("at"), row["status"]) for row in listed["findings"]], [("effector_targets", None, "failed"), ("target_missed", 60, "failed")])

    def test_the_way_of_the_model_alone_asks_once_and_holds_nothing(self):
        self.slip = (18.,)
        old, done = self.ask(feet="model")
        row = done["result"]["candidates"][0]
        self.assertEqual([(call["samples"], len(call["constraints"])) for call in self.asked], [(1, 4)])
        self.assertEqual((row["feet"]["way"], row["edit"]["feetTold"]), ("model", False))

    def test_a_body_that_could_get_there_is_not_told_that_it_does_not(self):
        """The bent pose is at its place, and the network goes only half of the way in every result."""
        self.share = .5
        old, done = self.ask("pelvis", (0., -.16, 0.))
        row = done["result"]["candidates"][0]["edit"]
        self.assertFalse(row["arrived"])
        self.assertAlmostEqual(row["offMetres"], .08, 2)
        self.assertEqual(row["fix"], "The body can reach it, but the model did not follow in 3 results: take another seed, set the pose with motion_keyframe on this clip (base), or accept 8 cm.")
        # Whoever goes on from it has accepted this place, so the next edit keeps the pelvis there.
        kept, = plugin.read(self.home/f"jobs/{done['id']}/01/meta.json")["edits"]
        np.testing.assert_allclose(kept["position"], self.motion(done)["posed_joints"][60, skeleton(77).bone_order_names.index("Hips")], atol=1e-3)
        import motion_findings
        self.assertEqual([item["fix"] for item in motion_findings.beside(done)["rlink"]["findings"] if item["code"] == "target_missed"], [row["fix"]])
        self.share = 1.
        old, done = self.ask("right-hand", (0., 1.2, 1.))
        self.assertEqual(done["result"]["candidates"][0]["edit"]["fix"], "The body does not get there: ask for a nearer place, or move the pelvis first.")

    def test_exactly_two_centimetres_keeps_the_target_without_a_retry(self):
        self.share = 0.
        _, done = self.ask(way=(0., -.02, 0.))
        row = done["result"]["candidates"][0]
        self.assertEqual([call["samples"] for call in self.asked], [1])
        self.assertTrue(row["edit"]["arrived"])
        kept, = plugin.read(self.home/f"jobs/{done['id']}/01/meta.json")["edits"]
        self.assertEqual(kept["position"], [0., .98, 0.])

    def test_a_miss_just_over_two_centimetres_is_retried_and_saved(self):
        self.share = 0.
        _, done = self.ask(way=(0., -.02004, 0.))
        row = done["result"]["candidates"][0]
        self.assertFalse(row["edit"]["arrived"])
        self.assertEqual(row["choice"]["made"], 3)
        kept, = plugin.read(self.home/f"jobs/{done['id']}/01/meta.json")["edits"]
        np.testing.assert_allclose(kept["position"], [0., 1., 0.])

    def test_the_length_that_a_refusal_names_is_taken(self):
        import re
        for count in range(31, 340):
            args = dict(edit=dict(frame=count//2), segments=[dict(text="A person stands.", seconds=.5)])
            with self.assertRaises(ValueError) as told:
                repose.validate(args, count)
            args["segments"][0]["seconds"] = float(re.search(r"seconds ([\d.]+), ", str(told.exception))[1])
            repose.validate(args, count)
            if count < 300:
                for other in (-1, 1):
                    args["segments"][0]["seconds"] = (count+other)/30
                    with self.subTest(count, other=other), self.assertRaises(ValueError):
                        repose.validate(args, count)

    def test_what_is_there_already_is_delivered_when_the_next_ones_fail(self):
        self.slip = (18.,)
        for call, error, reason in ((2, RuntimeError("CUDA out of memory. Tried to allocate 1.2 GiB"), "the card had no memory"), (2, ValueError("Invalid generated motion"), r"they failed \(Invalid generated motion\)\.")):
            with self.subTest(reason):
                self.broken = None
                self.late = call, error
                old, done = self.ask()
                self.assertEqual(done["state"], "done", done)
                row = done["result"]["candidates"][0]
                self.assertEqual((row["choice"]["made"], row["choice"]["used"], row["seed"]), (1, 1, 7))
                self.assertRegex(row["choice"]["note"], r"^The first result was not good\. 2 more were to be made, but "+reason+r".* This is the first result: its feet slide \d+ cm\.$")
        # Who cancels gets nothing.
        self.late = 2, InterruptedError()
        old, done = self.ask()
        self.assertEqual(done["state"], "cancelled")
        # And without any result there is nothing to deliver.
        self.late = 1, RuntimeError("CUDA out of memory")
        old, done = self.ask()
        self.assertEqual(done["state"], "failed")

    def test_requests_that_cannot_work_are_refused_before_there_is_a_job(self):
        source, path, digest = self.clip()
        good = dict(source=path, frame=60, joint="pelvis", position=[0., .9, 0.])
        base = dict(segments=[STANDS], edit=good, expectedSources={path: digest})
        before = len(list((self.home/"jobs").iterdir()))
        for name, more in dict(samples=dict(samples=2), choose=dict(choose=3), pins=dict(pins=[dict(source=path, type="fullbody", frames=[0])]), robot=dict(model="Kimodo-G1-RP-v1"),
                               early=dict(edit=dict(good, frame=14)), late=dict(edit=dict(good, frame=120)), joint=dict(edit=dict(good, joint="head")), nobody=dict(expectedSources={}),
                               length=dict(segments=[dict(STANDS, seconds=2)]), two=dict(segments=[STANDS, STANDS]), silent=dict(segments=[dict(STANDS, text=" ")]),
                               both=dict(replaceRange=dict(source=path, startFrame=0, endFrame=135))).items():
            with self.subTest(name), self.assertRaises((ValueError, ValidationError)):
                plugin.call("kimodo_generate", dict(base, **more))
        with self.assertRaisesRegex(ValueError, "15 to 119"):
            plugin.call("kimodo_generate", dict(base, edit=dict(good, frame=3)))
        with self.assertRaisesRegex(ValueError, "seconds 4.5"):
            plugin.call("kimodo_generate", dict(base, segments=[dict(STANDS, seconds=2)]))
        self.assertEqual(len(list((self.home/"jobs").iterdir())), before)
        self.assertTrue(link.capabilities()["capabilities"]["poseEdit"])


class Again(Studio):
    """Edits of a clip that was edited before. This network stands with hanging arms and does nothing but what it is told: a hand goes where a constraint wants
    it. deaf: a hand that it does not hear of."""
    deaf, clip = (), Jobs.clip

    def drawn(self, n, k, samples):
        from kimodo.constraints import EndEffectorConstraintSet
        from motion_edit import solve_limb
        from motion_quality import pose_tracks
        r, p, sk = person(n, 77)
        frames = np.arange(n)
        for one in self.asked[-1]["constraints"]:
            for joint in ("left-hand", "right-hand") if isinstance(one, EndEffectorConstraintSet) and self.edit is not None else ():
                name = repose.bone(joint)
                if name not in one.joint_names or joint in self.deaf or len(one.frame_indices) > 1:
                    continue
                frame, data = int(one.frame_indices[0]), pose_tracks(r, p, sk, 30)
                place = one.global_joints_positions[0, one.skeleton.bone_order_names.index(name)].numpy()
                near = np.interp(frames, [frame-14, frame, frame+14], [0., 1., 0.])[:, None]
                solve_limb(r, data, sk, joint, near*(place-data["posed_joints"][frame, sk.bone_order_names.index(name)]))
        return r, p, sk

    def change(self, done, joint, way, frame=60):
        """One more edit of the motion of a finished job. Where the joint has to go counts from where it is."""
        item = next(row for row in done["rlink"]["artifacts"] if row["role"] == "master")
        data = self.motion(done)
        place = (target_points(data, skeleton(77), joint)[frame]+way).tolist()
        self.edit = True
        new = self.run_job(segments=[STANDS], edit=dict(source=item["path"], frame=frame, joint=joint, position=place), expectedSources={item["path"]: item["sha256"]}, seed=7)
        self.assertEqual(new["state"], "done", new)
        return new, np.array(place)

    def off(self, done, joint, frame, place):
        return float(np.linalg.norm(target_points(self.motion(done), skeleton(77), joint)[frame]-place))

    def test_a_palm_edit_keeps_a_saved_wrist(self):
        for frame in (60, 75):
            with self.subTest(frame=frame):
                self.edit = None
                clip, _, _ = self.clip()
                with repose.rules.by(3):
                    one, wrist = self.change(clip, "right-hand", (-.05, .35, .35))
                two, palm = self.change(one, "left-hand", (.05, .3, .3), frame)
                old, new = plugin.read(self.home/f"jobs/{two['id']}/01/meta.json")["edits"]
                self.assertNotIn("point", old)
                self.assertEqual(new["point"], "palm")
                with repose.rules.by(3):
                    self.assertLess(self.off(two, "right-hand", 60, wrist), .02)
                self.assertLess(self.off(two, "left-hand", frame, palm), .02)
                self.assertTrue(two["result"]["candidates"][0]["edit"]["earlier"][0]["stayed"])

    def test_a_second_edit_keeps_the_first(self):
        for frame in (60, 75):
            with self.subTest(frame=frame):
                self.edit = None
                clip, _, _ = self.clip()
                one, right = self.change(clip, "right-hand", (-.05, .35, .35))
                self.assertNotIn("earlier", one["result"]["candidates"][0]["edit"])
                two, left = self.change(one, "left-hand", (.05, .3, .3), frame)
                self.assertLess(self.off(two, "right-hand", 60, right), .02)
                self.assertLess(self.off(two, "left-hand", frame, left), .02)
                row = two["result"]["candidates"][0]["edit"]
                self.assertEqual([(old["joint"], old["frame"], old["stayed"]) for old in row["earlier"]], [("right-hand", 60, True)])
                self.assertIn("The right hand of frame 60, moved before, stayed.", row["note"])
                self.assertEqual({check["name"]: check["status"] for check in two["rlink"]["checks"]}["effector_targets"], "passed")
                # And the third one knows of both.
                three, _ = self.change(two, "pelvis", (0., 0., 0.), 66)
                self.assertEqual({(old["joint"], old["frame"]) for old in three["result"]["candidates"][0]["edit"]["earlier"]}, {("right-hand", 60), ("left-hand", frame)})
                self.assertLess(max(self.off(three, "right-hand", 60, right), self.off(three, "left-hand", frame, left)), .02)

    def test_an_edit_that_loses_an_earlier_one_says_so_and_does_not_pass(self):
        import motion_findings
        clip, _, _ = self.clip()
        one, right = self.change(clip, "right-hand", (-.05, .35, .35))
        self.deaf, self.asked = ("right-hand",), []
        two, left = self.change(one, "left-hand", (.05, .3, .3))
        self.assertEqual(sum(call["samples"] for call in self.asked), 3)
        row = two["result"]["candidates"][0]["edit"]
        self.assertTrue(row["arrived"])
        self.assertFalse(row["earlier"][0]["stayed"])
        self.assertGreater(row["earlier"][0]["offMetres"], .3)
        self.assertRegex(row["note"], r"The right hand of frame 60, moved before, is now \d\d cm from its place\.")
        self.assertEqual({check["name"]: check["status"] for check in two["rlink"]["checks"]}["effector_targets"], "failed")
        listed = motion_findings.beside(two)["rlink"]
        self.assertTrue(listed["findingsInfo"]["complete"], listed["findingsInfo"])
        found = [item for item in listed["findings"] if item["code"] == "target_missed"]
        self.assertEqual([(item["status"], item["at"], item["args"]["part"]) for item in found], [("failed", 60, "right-hand")])
        self.assertTrue(found[0]["fix"])
        self.deaf = ()
        three, _ = self.change(two, "pelvis", (0., 0., 0.), 66)
        earlier = three["result"]["candidates"][0]["edit"]["earlier"]
        self.assertEqual([(old["joint"], old["stayed"]) for old in earlier], [("right-hand", True), ("left-hand", True)])

    def test_the_same_joint_once_more_replaces_what_was_there(self):
        clip, _, _ = self.clip()
        one, _ = self.change(clip, "right-hand", (-.05, .35, .35))
        for frame in (60, 63):
            two, place = self.change(one, "right-hand", (0., -.1, 0.), frame)
            self.assertNotIn("earlier", two["result"]["candidates"][0]["edit"])
            self.assertLess(self.off(two, "right-hand", frame, place), .02)

    def test_edits_far_away_keep_their_bytes_and_are_not_forgotten(self):
        clip, _, _ = self.clip()
        one, right = self.change(clip, "right-hand", (-.05, .35, .35), 30)
        two, _ = self.change(one, "left-hand", (.05, .3, .3), 90)
        self.assertNotIn("earlier", two["result"]["candidates"][0]["edit"])
        meta = plugin.read(self.home/f"jobs/{two['id']}/01/meta.json")
        self.assertEqual([(row["joint"], row["frame"]) for row in meta["edits"]], [("right-hand", 30), ("left-hand", 90)])
        three, _ = self.change(two, "pelvis", (0., 0., 0.), 45)
        self.assertEqual([(row["joint"], row["stayed"]) for row in three["result"]["candidates"][0]["edit"]["earlier"]], [("right-hand", True)])
        self.assertLess(self.off(three, "right-hand", 30, right), .02)
        # A replaced range takes with it what was in it, and nothing else.
        item = next(row for row in two["rlink"]["artifacts"] if row["role"] == "master")
        self.edit = None
        new = self.run_job(segments=[dict(STANDS, seconds=2)], replaceRange=dict(source=item["path"], startFrame=70, endFrame=130), expectedSources={item["path"]: item["sha256"]})
        self.assertEqual([(row["joint"], row["frame"]) for row in plugin.read(self.home/f"jobs/{new['id']}/01/meta.json")["edits"]], [("right-hand", 30)])


if __name__ == "__main__":
    unittest.main()
