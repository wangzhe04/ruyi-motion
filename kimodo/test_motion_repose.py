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
import plugin
from test_motion_feet import person, ramp, turned
from test_motion_feet_jobs import Studio


def at(r, p, sk):
    import torch
    return sk.fk(torch.as_tensor(np.asarray(r, float)), torch.as_tensor(np.asarray(p, float)))[1].numpy()


class Bend(unittest.TestCase):
    def setUp(self):
        self.r, self.p, self.sk = person(1)
        self.names = self.sk.bone_order_names
        self.here = dict(zip(self.names, at(self.r, self.p, self.sk)[0]))

    def bent(self, joint, way, standing=(True, True)):
        name = dict(pelvis="Hips").get(joint, joint.title().replace("-", ""))
        r, p, off, lift = repose.bend(self.r[0], self.p[0], self.sk, joint, self.here[name]+way, standing)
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

    def test_what_no_arm_reaches_is_told_as_a_distance(self):
        there, off, _, _ = self.bent("left-hand", [0., 1.6, 1.5])
        self.assertGreater(off, .2)
        self.assertTrue(all(np.isfinite(value).all() for value in there.values()))
        np.testing.assert_allclose(there["LeftToeBase"], self.here["LeftToeBase"], atol=1e-3)


class Questions(unittest.TestCase):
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
    slip, lean, fingers = (0.,), (0.,), 25.

    def setUp(self):
        super().setUp()
        self.made = 0
        self.edit = None

    def drawn(self, n, k, samples):
        r, p, sk = person(n, 77)
        r[:, sk.bone_order_names.index("LeftHandIndex2")] = turned(self.fingers, "z")
        if self.edit is not None:
            r[:, sk.bone_order_names.index("LeftHandIndex2")] = np.eye(3)      # The model knows no fingers.
            index, share = self.made, np.interp(np.arange(n), [40, 60, 80], [0., 1., 0.])
            self.made += 1
            key, hips, _, _ = self.edit.key
            r[:, self.edit.mine] = mix(r[:, self.edit.mine], np.broadcast_to(key, (n, 30, 3, 3)), share[:, None, None])
            p = p+(hips-p)*share[:, None]
            slip = self.slip[min(index, len(self.slip)-1)]
            foot = sk.bone_order_names.index("LeftLeg")
            r[:, foot] = r[:, foot] @ Rotation.from_euler("z", slip*np.sin(np.linspace(0., 3*np.pi, n))[:, None]**2, degrees=True).as_matrix()
            lean = self.lean[min(index, len(self.lean)-1)]
            r[:, sk.bone_order_names.index("Spine1")] = turned(-lean, "x") @ r[:, sk.bone_order_names.index("Spine1")]
        return r, p, sk

    def clip(self):
        done = self.run_job(segments=[STANDS], feet="model")
        item = next(row for row in done["rlink"]["artifacts"] if row["role"] == "master")
        return done, item["path"], item["sha256"]

    def ask(self, joint="pelvis", way=(0., -.12, 0.), frame=60, **more):
        self.edit = None
        source, path, digest = self.clip()
        data = self.motion(source)
        sk = skeleton(77)
        name = dict(pelvis="Hips").get(joint, joint.title().replace("-", ""))
        request = dict(source=path, frame=frame, joint=joint, position=(data["posed_joints"][frame, sk.bone_order_names.index(name)]+way).tolist())
        self.edit, self.made, self.asked = repose.Edit(data, request), 0, []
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
                self.assertNotIn("jobs/", str(meta["generationConfig"]))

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

    def test_a_place_that_nobody_reaches_is_said_and_not_tried_again_and_again(self):
        old, done = self.ask("right-hand", (0., 1.2, 1.))
        row = done["result"]["candidates"][0]["edit"]
        self.assertFalse(row["arrived"])
        self.assertIn("does not get there", row["note"])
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


if __name__ == "__main__":
    unittest.main()
