"""What becomes of the feet of a generated motion in a whole job: held by default, or left as the model made them. Without a model: a network that is
made up here draws somebody whose left foot creeps."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import ValidationError
import numpy as np

import engine
import motion_feet as feet
import motion_hyperlink as link
import plugin
from test_motion_feet import drift, person


class Studio(unittest.TestCase):
    """Real jobs in a studio of their own. creep: how far the left foot of every sample slides, in metres."""
    creep = (.06,)
    joints = 77

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))
        for name in ("jobs", "inbox", "motions"):
            (self.home/name).mkdir()
        self.enterContext(patch.dict(os.environ, RUYI_COMPUTE_HOME=str(self.home/"queue")))
        self.enterContext(patch.object(plugin, "ready_models", return_value=[plugin.DEFAULT, "Kimodo-G1-RP-v1", "Kimodo-SMPLX-RP-v1"]))
        self.asked = []

    def drawn(self, n, k, samples):
        """One sample of the made up network: rotations, root, skeleton."""
        return person(n, self.joints, left=drift(n, 5, n-5, [0., 0., self.creep[k % len(self.creep)]]))

    def network(self):
        import compose
        import torch
        from kimodo.exports.motion_io import complete_motion_dict
        case = self

        class Network:
            fps = 30
            skeleton = compose.skeleton(30 if case.joints == 77 else case.joints)

            def __call__(self, texts, lengths, *, num_samples, constraint_lst, **options):
                case.asked.append(dict(texts=texts, frames=list(lengths), samples=num_samples, constraints=constraint_lst, **options))
                rows = []
                for k in range(num_samples):
                    r, p, sk = case.drawn(sum(lengths), k, num_samples)
                    made = {key: value.numpy() for key, value in complete_motion_dict(torch.tensor(r).float(), torch.tensor(p).float(), sk, 30).items()}
                    if sk.name == "somaskel77":
                        made["foot_contacts"] = made["foot_contacts"][:, [0, 1, 1, 2, 3, 3]]
                    rows.append(made)
                return {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        return Network()

    def run_job(self, **args):
        """The finished status of a job, by way of the same door that every request takes."""
        class Started:
            pid = os.getpid()
        with patch.object(plugin.subprocess, "Popen", return_value=Started()):
            begun = plugin.call("kimodo_generate", args)
        job = self.home/"jobs"/begun["id"]
        with patch("kimodo.load_model", return_value=self.network()), \
                patch.object(engine, "run_model", side_effect=lambda args, progress, fn, **more: fn("cpu")), \
                patch.object(engine, "convert", side_effect=lambda src, out, options: out.write_text("export")):
            engine.work(job)
        return plugin.call("kimodo_status", dict(id=job.name))

    def motion(self, status, k=1):
        return engine.arrays(self.home/f"jobs/{status['id']}/{k:02d}/motion.npz")


WALK = [dict(text="A person stands.", seconds=2)]


class FeetInJobs(Studio):
    def test_feet_are_held_unless_somebody_asks_for_the_model(self):
        held, model = self.run_job(segments=WALK), self.run_job(segments=WALK, feet="model")
        for status in (held, model):
            self.assertEqual(status["state"], "done", status)
        one, other = self.motion(held), self.motion(model)
        sk = person(5, 77)[2]
        a, b = (feet.measure(data["local_rot_mats"], data["root_positions"], sk)["slideMetres"] for data in (one, other))
        self.assertLess(a, .002)
        self.assertGreater(b, .05)
        # What the model made is delivered to the last bit.
        r, p, _ = self.drawn(60, 0, 1)
        self.assertEqual(other["local_rot_mats"].tobytes(), r.astype("f4").tobytes())
        self.assertEqual(other["root_positions"].tobytes(), p.astype("f4").tobytes())
        told, plain = (status["result"]["candidates"][0]["feet"] for status in (held, model))
        self.assertEqual((told["way"], plain["way"]), ("held", "model"))
        self.assertAlmostEqual(told["slideMetres"], a, 3)
        self.assertAlmostEqual(told["slideBeforeMetres"], b, 3)
        self.assertAlmostEqual(plain["slideMetres"], b, 3)
        self.assertRegex(told["note"], r"slide 0 cm.* 6 cm")
        self.assertNotIn("stands", plain)
        # The receipt and the file beside the motion say the same.
        for status, row in ((held, told), (model, plain)):
            master = next(item for item in status["rlink"]["artifacts"] if item["role"] == "master")
            self.assertEqual(master["feet"], row)
            meta = plugin.read(self.home/f"jobs/{status['id']}/01/meta.json")
            self.assertEqual((meta["feet"], meta["generationConfig"]["feet"]), (row, row["way"]))
            self.assertEqual(master["generationFingerprint"], link.delivery_digest(meta["generationConfig"]))

    def test_every_channel_belongs_to_the_held_motion_and_the_rest_is_untouched(self):
        import torch
        from kimodo.exports.motion_io import complete_motion_dict
        held, model = self.motion(self.run_job(segments=WALK)), self.motion(self.run_job(segments=WALK, feet="model"))
        sk = person(5, 77)[2]
        whole = complete_motion_dict(torch.from_numpy(held["local_rot_mats"]), torch.from_numpy(held["root_positions"]), sk, 30)
        self.assertEqual(set(held), set(model))
        for key in ("posed_joints", "global_rot_mats", "smooth_root_pos", "global_root_heading"):
            np.testing.assert_allclose(held[key], whole[key].numpy(), atol=2e-5, err_msg=key)
        legs = [i for i, name in enumerate(sk.bone_order_names) if name.endswith(("Leg", "Shin", "Foot", "ToeBase", "ToeEnd"))]
        lowered = held["root_positions"][:, 1] != model["root_positions"][:, 1]
        for key in ("posed_joints", "global_rot_mats", "local_rot_mats"):
            a, b = (np.delete(data[key], legs, axis=1)[~lowered] for data in (held, model))
            self.assertEqual(a.tobytes(), b.tobytes(), key)
        self.assertEqual({key: value.dtype for key, value in held.items()}, {key: value.dtype for key, value in model.items()})
        self.assertEqual(held["foot_contacts"].tobytes(), model["foot_contacts"].tobytes())

    def test_samples_keep_their_number_and_order(self):
        self.creep = (.06, .02, .04)
        status = self.run_job(segments=WALK, samples=3)
        rows = [row["feet"]["slideBeforeMetres"] for row in status["result"]["candidates"]]
        np.testing.assert_allclose(rows, [.06, .02, .04], atol=.003)
        batch = self.run_job(segments=[*WALK, dict(text="A person waits.", seconds=3)], promptBatch={})
        self.assertEqual([row["feet"]["way"] for row in batch["result"]["candidates"]], ["held", "held"])

    def test_the_finished_motion_is_what_a_quality_limit_judges(self):
        self.assertEqual(self.run_job(segments=WALK, quality=dict(maxContactDriftMetres=.03))["state"], "done")
        self.assertEqual(self.run_job(segments=WALK, quality=dict(maxContactDriftMetres=.03), feet="model")["state"], "failed")

    def test_raw_output_stays_raw_and_can_still_be_held(self):
        plain = self.run_job(segments=WALK, postprocess=False)
        self.assertEqual(plain["result"]["candidates"][0]["feet"]["way"], "model")
        held = self.run_job(segments=WALK, postprocess=False, feet="held")
        self.assertEqual(held["result"]["candidates"][0]["feet"]["way"], "held")

    def test_pinned_frames_and_everything_outside_a_replaced_range_stay(self):
        source = self.run_job(segments=[dict(text="A person stands.", seconds=3)], feet="model")
        item = next(row for row in source["rlink"]["artifacts"] if row["role"] == "master")
        path = item["path"]
        bound = dict(expectedSources={path: item["sha256"]}, segments=WALK, seed=3)
        pins = [dict(source=path, type="left-foot", frames=[30], targetFrames=[20]), dict(source=path, type="right-hand", frames=[50], targetFrames=[40])]
        spans = dict(replaceRange=dict(source=path, startFrame=15, endFrame=75), pins=pins)
        model, held = self.run_job(**bound, **spans, feet="model"), self.run_job(**bound, **spans)
        self.assertEqual((model["state"], held["state"]), ("done", "done"), held)
        a, b, old = self.motion(model), self.motion(held), self.motion(source)
        for part in (slice(0, 16), slice(74, None), [35]):
            self.assertEqual(b["local_rot_mats"][part].tobytes(), a["local_rot_mats"][part].tobytes())
        self.assertEqual(b["root_positions"][[35, 55]].tobytes(), a["root_positions"][[35, 55]].tobytes())
        for part in (slice(0, 15), slice(75, None)):
            for key, value in old.items():
                self.assertEqual(b[key][part].tobytes(), value[part].tobytes(), key)
        told = held["result"]["candidates"][0]["feet"]
        # At both ends the clip itself creeps on, so not all of it can go.
        self.assertLess(told["slideMetres"], told["slideBeforeMetres"]-.02)
        self.assertEqual(told["frames"], [14, 76])
        self.assertIn("in the new part", told["note"])
        # Only a part of the body was given to be changed. The legs are not in it.
        arm = self.run_job(**bound, replaceRange=dict(source=path, startFrame=15, endFrame=75, bodyPart="left-arm"))
        self.assertEqual(arm["result"]["candidates"][0]["feet"]["way"], "model")
        self.assertIn(dict(name="unselected_unchanged", status="passed"), arm["rlink"]["checks"])

    def test_a_contact_that_was_asked_for_is_not_moved(self):
        r, p, sk = self.drawn(60, 0, 1)
        self.assertEqual(engine.kept_still([], dict(scene=[dict(joint="left-hand", mode="contact", startFrame=10, endFrame=12, position=[0, 1, 0]),
                                                           dict(joint="right-foot", mode="contact", startFrame=30, endFrame=31, position=[0, 0, 0]),
                                                           dict(joint="left-foot", mode="avoid", boxMin=[0, 0, 0], boxMax=[1, 1, 1])]), 60),
                         ([10, 11, 30], ([], [30])))
        tracks = [dict(type="fullbody", frame_indices=[0, 59]), dict(type="end-effector", frame_indices=[7], joint_names=["LeftFoot", "Hips"]), dict(type="root2d", frame_indices=[20])]
        self.assertEqual(engine.kept_still(tracks, {}, 60), ([0, 7, 59], ([0, 7, 59], [0, 59])))

    def test_only_two_ways_and_only_where_feet_can_be_held(self):
        for wrong in (dict(feet="glued"), dict(feet="held", model="Kimodo-G1-RP-v1"), dict(feet="held", model="Kimodo-SMPLX-RP-v1")):
            with self.subTest(wrong), self.assertRaises((ValueError, ValidationError)):
                plugin.call("kimodo_generate", dict(segments=WALK, **wrong))
        self.assertTrue(link.capabilities()["capabilities"]["heldFeet"])


class Listed(Studio):
    """The list of what did not pass, which a page shows. It has to know every field of a report, or it says that it is not everything."""

    def rows(self, status):
        import motion_findings
        link = motion_findings.beside(status)["rlink"]
        self.assertTrue(link["findingsInfo"]["complete"], link["findingsInfo"])
        return [row for row in link["findings"] if row["code"] != "not_verified"]

    def test_a_good_motion_has_nothing_in_the_list_and_a_bad_one_has_its_feet(self):
        self.assertEqual(self.rows(self.run_job(segments=WALK)), [])
        self.assertEqual(self.rows(self.run_job(segments=WALK, choose=2)), [])
        self.creep = (.22,)
        row, = self.rows(self.run_job(segments=WALK, feet="model"))
        self.assertEqual((row["code"], row["value"], row["unit"]), ("feet_slide", .2196, "m"))
        self.assertIn("22 cm", row["text"])

    def test_a_joint_past_its_limit_is_named_with_its_frame(self):
        drawn = self.drawn

        def twisted(n, k, samples):
            r, p, sk = drawn(n, k, samples)
            from test_motion_feet import turned
            r[40, sk.bone_order_names.index("RightForeArm")] = turned(-20., "y")
            return r, p, sk
        self.drawn = twisted
        rows = self.rows(self.run_job(segments=WALK))
        self.assertEqual([(row["code"], row["at"], row["args"]["part"]) for row in rows], [("joint_past_limit", 40, "right elbow")])


class Choice(Studio):
    creep = (.22, .15, .03, .04)

    def test_so_many_are_made_and_the_best_one_is_delivered(self):
        done, three = self.run_job(segments=WALK, choose=3, feet="model"), self.run_job(segments=WALK, samples=3, feet="model")
        self.assertEqual(done["state"], "done", done)
        self.assertEqual([call["samples"] for call in self.asked], [3, 3])
        self.assertEqual((done["result"]["samples"], len(done["result"]["candidates"])), (1, 1))
        self.assertEqual(self.motion(done)["local_rot_mats"].tobytes(), self.motion(three, 3)["local_rot_mats"].tobytes())
        row = done["result"]["candidates"][0]
        self.assertEqual((row["sample"], row["batchSize"], row["seed"]), (3, 3, 42))
        choice = row["choice"]
        self.assertEqual((choice["made"], choice["used"]), (3, 3))
        np.testing.assert_allclose([one["slideMetres"] for one in choice["rows"]], [.22, .15, .03], atol=.005)
        self.assertTrue(choice["note"].startswith("Made 3 and used number 3: its feet slide 3 cm. Number 1: 22 cm."), choice["note"])
        master = next(item for item in done["rlink"]["artifacts"] if item["role"] == "master")
        self.assertEqual(master["choice"], choice)
        meta = plugin.read(self.home/f"jobs/{done['id']}/01/meta.json")
        self.assertEqual((meta["generationConfig"]["choose"], meta["choice"]), (3, choice))
        # Held, the first two are no worse than the third.
        self.assertEqual(self.run_job(segments=WALK, choose=2)["result"]["candidates"][0]["feet"]["way"], "held")

    def test_without_it_nothing_is_chosen(self):
        self.assertNotIn("choice", self.run_job(segments=WALK)["result"]["candidates"][0])
        self.assertEqual(self.asked[-1]["samples"], 1)

    def test_it_goes_with_nothing_that_counts_or_judges_results_itself(self):
        for other in (dict(samples=2), dict(promptBatch={}), dict(quality=dict(maxRootStepMetres=.5)), dict(biomechanics={}), dict(model="Kimodo-G1-RP-v1"),
                      dict(scene=[dict(joint="left-hand", mode="contact", position=[0, 1, 0])]), dict(review=True, reviewCandidate=2)):
            with self.subTest(other), self.assertRaises((ValueError, ValidationError)):
                plugin.call("kimodo_generate", dict(dict(segments=WALK, choose=3), **other))
        for wrong in (1, 5, "3"):
            with self.subTest(wrong), self.assertRaises((ValueError, ValidationError)):
                plugin.call("kimodo_generate", dict(segments=WALK, choose=wrong))


class OtherBodies(Studio):
    joints = 22

    def drawn(self, n, k, samples):
        from compose import skeleton
        return np.tile(np.eye(3), (n, 22, 1, 1)), np.tile([0., .9, 0.], (n, 1)), skeleton(22)

    def test_a_body_without_these_feet_says_nothing_of_them(self):
        done = self.run_job(segments=WALK, model="Kimodo-SMPLX-RP-v1")
        self.assertEqual(done["state"], "done", done)
        self.assertNotIn("feet", done["result"]["candidates"][0])
        self.assertNotIn("feet", json.dumps(done["rlink"]["artifacts"]))


if __name__ == "__main__":
    unittest.main()
