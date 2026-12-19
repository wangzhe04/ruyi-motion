"""Opt-in real stdio + isolated worker regression. Does not load model weights or open editors."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        source = Path(__file__).resolve().parent
        for filename in ("engine.py", "plugin.py", "compose.py", "motion_hyperlink.py", "motion_revise.py",
                         "motion_quality.py", "motion_edit.py", "motion_editor.py", "motion_scene.py",
                         "motion_space.py", "motion_biomechanics.py", "motion_audition.py", "motion_prompt_batch.py",
                         "motion_carried_box.py", "motion_reference_profile.py", "motion_intent.py",
                         "motion_trajectory.py", "motion_phases.py", "motion_gestures.py", "motion_time_map.py",
                         "motion_time_suggestion.py", "motion_step.py", "motion_footprint.py",
                         "motion_queue.py", "motion_child.py", "motion_pose_pins.py", "motion_craft.py", "motion_join.py", "motion_surface.py", "ruyi_compute.py",
                         "models.json"):
            shutil.copyfile(source / filename, self.base / filename)
        self.cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(self.base / "plugin.py")]
        self.server = subprocess.Popen([*self.cmd, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       cwd=self.base, text=True, encoding="utf8")
        self.addCleanup(self.close_server)
        self.rpc("initialize", protocolVersion="2025-11-25")
        self.home = self.base / "studio"
        self.clip = self.home / "inbox/pose.npz"
        r = np.tile(np.eye(3), (61, 77, 1, 1))
        p = np.tile([0., .88, 0.], (61, 1))
        p[:, 0] = .002 * np.arange(len(r))
        np.savez(self.clip, local_rot_mats=r, root_positions=p)

    def close_server(self):
        import psutil
        self.server.stdin.close()
        self.server.wait(timeout=30)
        self.server.stdout.close()
        # A worker publishes its terminal receipt before interpreter shutdown closes log.txt.
        for marker in (self.base / "studio/jobs").glob("*/process.json"):
            owner = json.loads(marker.read_text(encoding="utf8"))
            try:
                process = psutil.Process(owner["pid"])
                if process.create_time() == owner["created"]:
                    process.wait(timeout=30)
            except psutil.NoSuchProcess:
                pass

    def rpc(self, method, **params):
        request = dict(id=1, method=method, params=params, jsonrpc="2.0")
        self.server.stdin.write(json.dumps(request) + "\n")
        self.server.stdin.flush()
        response = json.loads(self.server.stdout.readline())
        self.assertNotIn("error", response)
        result = response["result"]
        self.assertFalse(result.get("isError"), result)
        return result

    def call(self, name, **arguments):
        reply = self.rpc("tools/call", name=name, arguments=arguments)
        self.assertEqual(json.loads(reply["content"][0]["text"]), reply["structuredContent"])
        return reply["structuredContent"]

    def terminal(self, job):
        deadline = time.monotonic() + 180
        while job["state"] == "running" and time.monotonic() < deadline:
            job = self.call("kimodo_status", id=job["id"], wait=3)
        self.assertEqual(job["state"], "done", job)
        return job

    def test_cli_and_stdio_share_contract(self):
        command = [*self.cmd, "cli", "motion_analyze"]
        expected = next(t for t in self.rpc("tools/list")["tools"] if t["name"] == "motion_analyze")
        schema = subprocess.check_output([*command, "--help"], cwd=self.base, timeout=20)
        self.assertEqual(json.loads(schema), expected)
        args = dict(source="inbox/pose.npz", loopMode="inPlace", limits={"maxContactDriftMetres": .02},
                    scene=[dict(joint="pelvis", mode="avoid", boxMin=[-.1,.7,-.1], boxMax=[.1,1.,.1])],
                    idempotencyKey="7"*32)
        submit = json.loads(subprocess.check_output(command, input=json.dumps(args).encode(),
                                                    cwd=self.base, timeout=30))
        done = self.terminal(submit)
        self.assertEqual(done, self.call("motion_analyze", **args))
        self.assertIn(done["timing"]["lane"], ("cpu", "serial"))
        self.assertGreater(done["timing"]["analysisMs"], 0.)
        self.assertEqual(done["timing"]["gpuQueueMs"], 0.)
        self.assertGreater(done["timing"]["startupMs"], 0.)
        self.assertEqual(done["result"]["status"], "failed")
        self.assertAlmostEqual(done["result"]["metrics"]["maxContactDriftMetres"], .12)
        self.assertEqual(done["result"]["issues"][0]["frames"], [0, 61])
        self.assertEqual(done["result"]["scene"]["status"], "failed")
        self.assertIn(dict(name="scene_constraints", status="failed"), done["rlink"]["checks"])
        import hashlib
        from scipy.spatial.transform import Rotation
        reference = self.clip.with_name("approved.npz")
        approved = np.tile(np.eye(3), (61, 77, 1, 1))
        approved[:, 68] = Rotation.from_euler("x", np.linspace(0., 1., 61)[:, None]).as_matrix()
        np.savez(reference, local_rot_mats=approved, root_positions=np.tile([0., .88, 0.], (61, 1)))
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        route = dict(mode="linear", toleranceMetres=.0001,
                     points=[dict(frame=0, x=0., z=0.), dict(frame=60, x=.12, z=0.)])
        checks = dict(motions=["inbox/pose.npz"], briefId="a"*64,
                      criteria=dict(speedMin=.01, endSpeedMax=.09, trajectoryXZ=route),
                      intent="walk",
                      reference="inbox/approved.npz", expectedSources={"inbox/approved.npz": digest},
                      biomechanics=dict(activity="walk", limits=[
                          dict(metric="leftElbowFlexion", kind="hard", maxDegrees=100.)]),
                      space=[dict(mode="inside", joint="body", radiusMetres=.05,
                                  boxMin=[-3.,-3.,-3.], boxMax=[3.,3.,3.])])
        audition = self.terminal(self.call("motion_audition", **checks))
        self.assertEqual(audition["result"], audition["rlink"]["audition"])
        self.assertEqual(audition["result"]["eligibleCount"], 1)
        metrics = audition["result"]["candidates"][0]["metrics"]
        self.assertEqual(metrics["trajectoryMeasuredFrames"], 61)
        self.assertAlmostEqual(metrics["trajectoryErrorMetres"], 0.)
        self.assertEqual(audition["result"]["intent"], "walk")
        self.assertEqual(audition["result"]["candidates"][0]["intent"]["status"], "conflict")
        self.assertIsNone(audition["result"]["recommendedIndex"])
        self.assertEqual(audition["rlink"]["sources"], ["inbox/pose.npz", "inbox/approved.npz"])
        self.assertEqual(audition["result"]["reference"]["sourceSha256"], digest)
        self.assertEqual(audition["result"]["reference"]["status"], "ready")
        self.assertEqual(audition["result"]["candidates"][0]["reference"]["reason"], "static_motion")
        self.assertEqual(audition["rlink"]["artifacts"][0]["type"], "motion.audition")
        self.assertEqual(audition["files"], [f"jobs/{audition['id']}/audition.json"])
        self.assertFalse((self.home/"jobs"/audition["id"]/"analysis.json").exists())

    def test_phases_single_stdio_worker_and_replay(self):
        import hashlib
        from motion_phases import digest
        name = "inbox/pose.npz"
        manifest = self.call("kimodo_info")["rlink"]
        self.assertTrue(manifest["capabilities"]["motionPhases"])
        self.assertTrue(manifest["capabilities"]["stepEvents"])
        self.assertTrue(manifest["capabilities"]["phaseGestures"])
        self.assertTrue(manifest["capabilities"]["phaseStepContext"])
        self.assertTrue(manifest["capabilities"]["timeMap"])
        self.assertTrue(manifest["capabilities"]["suggestTimeMap"])
        phases = [dict(startFrame=0, endFrame=30, criteria=dict(stepsMax=0), intent="idle"),
                  dict(startFrame=30, endFrame=61, intent="idle",
                       criteria=dict(trajectoryXZ=dict(points=[dict(frame=60, x=.12, z=0.)],
                                                       toleranceMetres=.0001, mode="keys")))]
        args = dict(motions=[name], phases=phases, idempotencyKey="a"*32,
                    expectedSources={name: hashlib.sha256(self.clip.read_bytes()).hexdigest()})
        done = self.terminal(self.call("motion_audition", **args))
        self.assertEqual(done, self.call("motion_audition", **args))
        self.assertEqual(done["timing"]["modelLoadMs"], 0)
        self.assertEqual(done["files"], [f"jobs/{done['id']}/audition.json"])
        self.assertEqual(done["rlink"]["sourceHashes"], args["expectedSources"])
        report = done["rlink"]["audition"]
        self.assertEqual((report["recommendedIndex"], report["phasesSha256"]), (1, digest(phases)))
        first, second = report["candidates"][0]["phases"]
        self.assertEqual(first["metrics"]["steps"], 0)
        self.assertEqual(second["metrics"]["trajectoryPeakFrame"], 60)
        self.assertEqual(len(list((self.home/"jobs").iterdir())), 1)

    def test_single_step_phase_cli_and_stdio_match_without_changing_walk(self):
        import hashlib
        from test_motion_step import rule, transfer
        _, r, p = transfer(foot="left", yaw=170., travel=(0., -.36))
        np.savez(self.clip, local_rot_mats=r, root_positions=p)
        tool = "motion_audition"
        name = "inbox/pose.npz"
        command = [*self.cmd, "cli", tool]
        schema = json.loads(subprocess.check_output([*command, "--help"], cwd=self.base, timeout=20))
        self.assertEqual(schema, next(t for t in self.rpc("tools/list")["tools"] if t["name"] == tool))
        self.assertTrue(self.call("kimodo_info")["rlink"]["capabilities"]["singleStepIntent"])
        props = schema["inputSchema"]["properties"]
        self.assertNotIn("step", props["intent"]["enum"])
        self.assertIn("step", props["phases"]["items"]["properties"]["intent"]["enum"])
        args = dict(motions=[name], expectedSources={name: hashlib.sha256(self.clip.read_bytes()).hexdigest()},
                    phases=[dict(startFrame=0, endFrame=10, criteria=dict(stepsMax=0)), rule(forwardMaxFraction=-.5)],
                    criteria=dict(stepsMin=1, stepsMax=1), idempotencyKey="5"*32)
        job = json.loads(subprocess.check_output(command, input=json.dumps(args).encode(), cwd=self.base, timeout=30))
        done = self.terminal(job)
        self.assertEqual(done, self.call(tool, **args))
        self.assertEqual((done["timing"]["modelLoadMs"], done["timing"]["gpuQueueMs"]), (0, 0))
        result = done["rlink"]["audition"]
        self.assertEqual((result["status"], result["recommendedIndex"], result["reviewRequired"]), ("passed", 1, True))
        cue = result["candidates"][0]["phases"][1]["intent"]
        self.assertEqual((cue["status"], cue["signals"]["stepFoot"]), ("supported", "left"))
        self.assertEqual(len(list((self.home/"jobs").iterdir())), 1)

    def test_loop_and_recompose(self):
        scene = [dict(joint="left-hand", mode="contact", position=[.7, 1.25, .05],
                      startFrame=20, endFrame=31)]
        loop = self.terminal(self.call("motion_loop", source="inbox/pose.npz", loopMode="inPlace",
                                       scene=scene, repairScene=True,
                                       unreal=False, blender=False, expectedFrames=61))
        item = next(a for a in loop["rlink"]["artifacts"] if a["role"] == "master")
        self.assertEqual(item["loop"]["periodFrames"], 60)
        self.assertTrue(item["scene"]["repair"]["requested"])
        self.assertEqual(loop["rlink"]["settings"]["scene"], scene)
        self.assertAlmostEqual(item["loop"]["after"]["rootGapMetres"], 0.)
        self.assertEqual(loop["rlink"]["timeline"]["ranges"][0]["sourceEnd"], 61)
        source = dict(source=item["path"])
        join = self.terminal(self.call("motion_compose", clips=[source, source], blendFrames=15,
                                       phaseSearchFrames=6, blender=False, unreal=False, repair=True,
                                       repairSeams=True, lockFeet=True,
                                       groundMetres=0., targets=[dict(joint="right-hand", frame=42,
                                                                     position=[-.60, 1.25, .08])],
                                       expectedSources={item["path"]:item["sha256"]}))
        seam = join["rlink"]["seams"][0]
        self.assertEqual((seam["startFrame"], seam["endExclusive"]), (46, 61))
        self.assertIn("phase", seam)
        self.assertEqual(join["rlink"]["settings"]["phaseSearchFrames"], 6)
        self.assertTrue(join["rlink"]["settings"]["repairSeams"])
        self.assertTrue(join["rlink"]["settings"]["lockFeet"])
        master = next(a for a in join["rlink"]["artifacts"] if a["role"] == "master")
        self.assertTrue(master["targets"][0]["passed"])
        self.assertEqual(master["repair"]["status"], "applied")
        self.assertGreater(join["timing"]["exportMs"], 0.)
        (self.home / "jobs" / loop["id"] / "edit.json").unlink()
        view = self.call("kimodo_status", id=loop["id"], scope="masters")
        self.assertEqual((view["state"], view["scope"]), ("done", "masters"))
        self.assertEqual(view["rlink"]["artifacts"], [item])
        self.assertIn(dict(name="scene_constraints", status=item["scene"]["status"]), view["rlink"]["checks"])
        self.assertEqual(self.call("kimodo_status", id=loop["id"])["code"], "motion.artifact_changed")


if __name__ == "__main__":
    unittest.main()
