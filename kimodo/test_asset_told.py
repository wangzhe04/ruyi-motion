"""What an import says in facts, and the frame that a crooked rest pose is replaced by, through the whole way of a job. Invented characters, no model, no Blender."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate

import engine
import motion_asset_access as access
import motion_findings
import motion_hyperlink as link
import plugin
from test_asset_mend import BENT, acted, body, turn

HERE = Path(__file__).resolve().parent


class Studio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.home, self.count = base/"studio", 0
        for name in ("inbox", "jobs", "motions"):
            (self.home/name).mkdir(parents=True)
        for module, key, value in ((engine, "HOME", self.home), (plugin, "HOME", self.home), (access, "GRANTS", base/"grants")):
            swap = patch.object(module, key, value)
            swap.start()
            self.addCleanup(swap.stop)

    def file(self, name, data):
        data = dict(data, schema="ruyi.asset.v1", rest=np.asarray(data["rest"]).tolist(), frames=np.asarray(data["frames"]).tolist())
        plugin.save(self.home/"inbox"/name, data)
        return "inbox/"+name

    def run_job(self, operation, args, state="done"):
        """The whole way of a worker: request, inputs, work, receipt."""
        self.count += 1
        job = self.home/"jobs"/f"{self.count:032x}"
        job.mkdir()
        plugin.save(job/"request.json", dict(name=operation, args=args, expectedSources={}))
        with patch.object(engine, "acquire_worker", lambda *_: None):
            engine.work(job)
        status = plugin.read(job/"status.json")
        self.assertEqual(status["state"], state, status.get("error"))
        if state == "done":
            validate(status["rlink"], plugin.read(HERE.parent/"docs/ruyi-hyperlink-v1.schema.json"))
            self.assertEqual(link.checked_status(job, status)["state"], "done")
        return job, status

    def source(self, job):
        return f"jobs/{job.name}/motion.npz"


class CameIn(Studio):
    def test_offset_separates_estimated_contact_from_delivered_height(self):
        _, status = self.run_job("motion_asset_import", dict(source=self.file("stand.ruyi.json", acted([{}]*30)), groundOffsetMetres=.5))
        came = status["result"]["cameIn"]
        self.assertIn("50.0 cm", came["text"])
        self.assertIn("offset", came["text"])
        self.assertEqual(came["groundOffsetMetres"], .5)
        self.assertAlmostEqual(came["lowestSoleMetres"], .5, places=3)
        self.assertAlmostEqual(came["feetStand"][0]["soleMetres"], .5, places=3)
        self.assertEqual(came["does"][0]["what"], "stands")

    def test_a_short_jump_still_has_a_flight(self):
        jump = [({}, (0., 0., max(0., 3.*k/30-.5*9.8*(k/30)**2))) for k in range(19)]
        _, status = self.run_job("motion_asset_import", dict(source=self.file("jump.ruyi.json", acted([{}]*12+jump+[{}]*12))))
        self.assertIn("is in the air", status["result"]["cameIn"]["text"])

    def test_steps_and_a_handstand_are_not_flights(self):
        poses = [({}, (0., 0., 0.))]*12+[({}, (0., 0., .2))]*36+[({}, (0., 0., .4))]*36
        _, status = self.run_job("motion_asset_import", dict(source=self.file("steps.ruyi.json", acted(poses))))
        came = status["result"]["cameIn"]
        self.assertNotIn("in the air", came["text"])
        self.assertIn("higher", came["text"])
        self.assertGreater(came["feetStand"][-1]["soleMetres"], .35)
        pose = {"Hips": turn("x", 180), "LeftArm": turn("y", -90), "RightArm": turn("y", 90)}
        _, status = self.run_job("motion_asset_import", dict(source=self.file("up.ruyi.json", acted([pose]*42))))
        result = status["result"]
        self.assertGreater(result["cameIn"]["moves"]["hipsMetres"][0], 1.)
        self.assertNotIn("in the air", result["cameIn"]["text"])
        self.assertIn("feet off", result["cameIn"]["text"])
        self.assertEqual(result["cameIn"]["feetStand"], [])
        self.assertIsNone(result["asset"]["rig"]["soles"]["standMetres"])

    def test_it_says_what_the_body_does_from_where_to_where(self):
        sit = {"LeftUpLeg": turn("x", -85), "LeftLeg": turn("x", 85), "RightUpLeg": turn("x", -85), "RightLeg": turn("x", 85)}
        poses = [({}, (0., -.03*k, 0.)) for k in range(40)]+[({}, (0., -1.17, 0.))]*30+[
            ({name: turn("x", (-1 if "Up" in name else 1)*85*min(1., k/20)) for name in sit}, (0., -1.17, -.42*min(1., k/20))) for k in range(60)]
        poses[50:60] = [({"LeftArm": turn("y", -80)}, (0., -1.17, 0.))]*10
        _, status = self.run_job("motion_asset_import", dict(source=self.file("sit.ruyi.json", acted(poses, digits=()))))
        came = status["result"]["cameIn"]
        self.assertEqual([row["what"] for row in came["does"]], ["walks", "stands", "sits or squats"])
        self.assertEqual((came["seconds"], came["people"]), (4.3, 1))
        self.assertAlmostEqual(came["moves"]["aheadMetres"], 1.17*status["result"]["asset"]["rig"]["scale"], delta=.02)
        self.assertEqual(came["moves"]["turnDegrees"], 0)
        self.assertGreater(came["hands"]["left"]["highestMetres"], came["hands"]["right"]["highestMetres"]+.3)
        self.assertTrue(1.6 <= came["hands"]["left"]["atSecond"] <= 2.)
        self.assertEqual(came["missing"], ["fingers"])
        self.assertTrue(any(row["foot"] == "left" and row["seconds"][0] <= 1.5 for row in came["feetStand"]))
        for words in ("4.3 s, one person", "walks", "then sits or squats", "m ahead", "left hand is highest", "Missing in the file: fingers"):
            self.assertIn(words, came["text"])
        listed = motion_findings.beside(status)["rlink"]["findingsInfo"]
        self.assertFalse({"result.cameIn"} & set(listed["missing"]))

    def test_an_inspection_says_which_frame_it_will_be_measured_from(self):
        data = acted([{"Spine": turn("x", 50)}]*8+[{}]+[{"Spine": turn("x", 50)}]*3)
        crooked = dict(data, rest=body(data["rest"], data["parents"], data["names"], BENT))
        name = self.file("bent.ruyi.json", crooked)
        _, status = self.run_job("motion_asset_inspect", dict(source=name))
        rig = status["result"]["armatures"][0]["rig"]
        self.assertTrue(rig["ready"])
        self.assertEqual(rig["restPose"]["frame"], 8)
        # The frames that somebody chooses need not hold that one.
        _, status = self.run_job("motion_asset_import", dict(source=name, startFrame=0, endFrame=6))
        self.assertEqual(status["result"]["asset"]["rig"]["restPose"]["frame"], 8)

    def test_another_clip_of_the_same_skeleton_shows_how_the_person_stands(self):
        data = acted([{"Spine": turn("x", 50)}]*8)
        name = self.file("bent.ruyi.json", dict(data, rest=body(data["rest"], data["parents"], data["names"], BENT)))
        _, status = self.run_job("motion_asset_inspect", dict(source=name))
        rig = status["result"]["armatures"][0]["rig"]
        self.assertFalse(rig["ready"])
        self.assertIn("restSource", rig["error"])
        self.assertTrue(status["result"]["next"]["needsSelection"])
        _, status = self.run_job("motion_asset_import", dict(source=name), state="failed")
        self.assertIn("no standing body", status["error"])
        _, status = self.run_job("motion_asset_import", dict(source=name, restPose="file"))
        self.assertEqual(status["result"]["asset"]["rig"]["restPose"], {"from": "file"})
        stand = self.file("stand.ruyi.json", acted([{}]*4))
        job, status = self.run_job("motion_asset_import", dict(source=name, restSource=stand))
        self.assertEqual(status["result"]["asset"]["rig"]["restPose"]["source"], stand)
        self.assertIn(stand, status["rlink"]["sources"])
        self.assertTrue(any(f"frame 0 of {stand}" in text for text in status["result"]["warnings"]), status["result"]["warnings"])
        other = self.file("other.ruyi.json", dict(acted([{}]*4), names=[f"bone{i}" for i in range(len(data["names"]))]))
        _, status = self.run_job("motion_asset_import", dict(source=name, restSource=other), state="failed")
        self.assertIn("another skeleton", status["error"])


if __name__ == "__main__":
    unittest.main()
