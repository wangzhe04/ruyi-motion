"""Optional real-editor test. Uses disposable projects and a synthetic SOMA motion."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import uuid

import numpy as np

import motion_editor as editor
import motion_hyperlink as link
import plugin


GODOT = os.getenv("RUYI_TEST_GODOT")
BLENDER = os.getenv("RUYI_TEST_BLENDER") == "1"
# UnrealEditor-Cmd.exe plus a closed project with a Manny/Quinn mesh. The project is copied, never opened in place.
UE = os.getenv("RUYI_TEST_UE")
UE_PROJECT = os.getenv("RUYI_TEST_UE_PROJECT")
UE_MESH = os.getenv("RUYI_TEST_UE_MESH", "/Game/Characters/Mannequins/Meshes/SKM_Manny_Simple")
PYTHON = [sys.executable, "-I", "-B", "-X", "utf8"]
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@unittest.skipUnless(GODOT or BLENDER or UE, "Set RUYI_TEST_GODOT, RUYI_TEST_BLENDER=1 or RUYI_TEST_UE")
class NativeEditors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="ruyi-editor-native-")
        cls.addClassCleanup(temp.cleanup)
        cls.base = Path(temp.name).resolve()
        cls.studio = cls.base / "studio"
        for pattern in ("*.py", "*.gd", "*.json"):
            for file in editor.BASE.glob(pattern):
                shutil.copyfile(file, cls.base / file.name)
        for module, name, value in ((plugin, "HOME", cls.studio), (editor, "BASE", cls.base),
                                    (editor, "GRANTS", cls.base / "editor-projects")):
            item = patch.object(module, name, value)
            item.start()
            cls.addClassCleanup(item.stop)
        cls.server = subprocess.Popen([*PYTHON, cls.base / "plugin.py", "serve"], cwd=cls.base,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                      encoding="utf8", creationflags=HIDDEN)
        cls.addClassCleanup(cls.stop)
        cls.rpc("initialize", protocolVersion="2025-11-25")
        from scipy.spatial.transform import Rotation
        count = 31
        rotations = np.tile(np.eye(3), (count, 30, 1, 1))
        t = np.linspace(0, 1, count)
        rotations[:, 0] = Rotation.from_euler("y", t[:, None] * .3).as_matrix()
        rotations[:, 11] = Rotation.from_euler("z", -.5 * np.sin(t[:, None] * np.pi)).as_matrix()
        root = np.column_stack((t * .08, 1 + np.sin(t * np.pi) * .04, t * .4))
        np.savez(cls.studio / "inbox" / "test.npz", local_rot_mats=rotations, root_positions=root)
        job = cls.wait(cls.tool("motion_compose", clips=[{"source": "inbox/test.npz"}],
                                blender=True, unreal=bool(UE)))
        master = next(a for a in job["rlink"]["artifacts"] if a["role"] == "master")
        cls.source = master["path"]
        cls.sha = master["sha256"]

    @classmethod
    def stop(cls):
        import psutil

        cls.server.stdin.close()
        cls.server.wait(timeout=60)
        cls.server.stdout.close()
        # On a failed assertion, do not remove a stage underneath an active editor worker.
        for path in cls.studio.glob("jobs/*/process.json"):
            owner = editor.read(path)
            try:
                proc = psutil.Process(owner["pid"])
                if proc.create_time() == owner["created"]:
                    proc.wait(timeout=600)
            except psutil.NoSuchProcess:
                pass
        # UE starts short-lived build helpers that inherit the log handle and outlive the editor.
        # Wait for them, but let cleanup fail if something keeps the log open for good.
        deadline = time.monotonic() + 60
        for log in cls.studio.glob("jobs/*/log.txt"):
            while time.monotonic() < deadline:
                try:
                    log.rename(log)
                    break
                except PermissionError:
                    time.sleep(.2)

    @classmethod
    def rpc(cls, method, **params):
        request = dict(jsonrpc="2.0", id=1, method=method, params=params)
        cls.server.stdin.write(json.dumps(request) + "\n")
        cls.server.stdin.flush()
        response = json.loads(cls.server.stdout.readline())["result"]
        if response.get("isError"):
            raise RuntimeError(response["content"][0]["text"])
        return response

    @classmethod
    def tool(cls, name, **args):
        return cls.rpc("tools/call", name=name, arguments=args)["structuredContent"]

    @classmethod
    def wait(cls, job, expected="done"):
        deadline = time.monotonic() + 600
        while job["state"] == "running" and time.monotonic() < deadline:
            job = cls.tool("kimodo_status", id=job["id"], wait=2)
        if job["state"] != expected:
            log = cls.studio / "jobs" / job["id"] / "log.txt"
            raise RuntimeError(str(job) + "\n" + log.read_text(encoding="utf8", errors="replace")[-4096:])
        return job

    def check_recovery(self, alias, marker, binary=None, mesh=None):
        editor.bind(alias, alias, marker, binary=binary, mesh=mesh, writable=True)
        before = self.tool("motion_editor_inspect", project=alias)
        job = self.studio / "jobs" / uuid.uuid4().hex
        job.mkdir()
        args = dict(source=self.source, project=alias, expectedRevision=before["revision"])
        marker_sha = link.sha256(marker)

        def stop_after_save(stage):
            if stage == "reloading editor asset":
                raise InterruptedError()

        with self.assertRaises(InterruptedError):
            editor.deliver(job, args, stop_after_save)
        asset = "Ruyi_" + job.name
        path = editor.validate(editor.read(editor.grant_file(alias))) / (asset + editor.TYPES[alias])
        digest = link.sha256(path)
        state = self.tool("motion_editor_inspect", project=alias, asset=asset)
        self.assertNotIn("verifiedAsset", state)
        self.assertEqual(state["count"], 1)
        recovery = state["recovery"]
        self.assertTrue(recovery.pop("canVerify"))
        self.assertEqual(recovery.pop("state"), "written_unverified")
        self.assertEqual(recovery["expectedSources"], {self.source: self.sha})
        recovery["idempotencyKey"] = uuid.uuid4().hex
        result = self.wait(self.tool("motion_editor_import", **recovery))
        self.assertEqual(result, self.tool("motion_editor_import", **recovery))
        self.assertEqual(link.sha256(path), digest)
        self.assertEqual(link.sha256(marker), marker_sha)
        report = result["rlink"]["editor"]
        self.assertEqual(report["asset"], asset)
        self.assertEqual(report["verifyOnlyId"], job.name)
        current = self.tool("motion_editor_inspect", project=alias, asset=asset)
        self.assertEqual(current["count"], 1)
        self.assertEqual(current["verifiedAsset"], report)
        self.assertEqual(current["revision"], state["revision"])
        self.assertTrue(report["reloaded"])
        self.assertEqual(report["frames"], 31)

    @unittest.skipUnless(GODOT, "No test Godot executable")
    def test_godot_recovery(self):
        marker = self.base / "game" / "project.godot"
        marker.parent.mkdir()
        marker.write_text('config_version=5\n[application]\nconfig/name="Ruyi Test"\n', "utf8")
        self.check_recovery("godot", marker, Path(GODOT))

    def game(self, name):
        marker = self.base / name / "project.godot"
        marker.parent.mkdir()
        marker.write_text('config_version=5\n[application]\nconfig/name="Ruyi Hero"\n', "utf8")
        subprocess.run([GODOT, "--headless", "--path", marker.parent,
                        "--script", self.base / "test_motion_editor_character.gd"],
                       timeout=60, check=True, creationflags=HIDDEN)
        return marker

    def import_character(self, alias):
        state = self.tool("motion_editor_inspect", project=alias)
        result = self.wait(self.tool("motion_editor_import", source=self.source, project=alias,
                                     expectedSources={self.source: self.sha}, expectedRevision=state["revision"],
                                     idempotencyKey=uuid.uuid4().hex))
        report = result["rlink"]["editor"]
        self.assertEqual(report["targetRig"]["profile"], state["targetRig"]["profile"])
        self.assertEqual(report["tracks"], 22)
        self.assertEqual(report["targetRig"]["mapped"], 21)
        self.assertEqual(report["targetRig"]["skinnedMeshes"], 1)
        self.assertLessEqual(report["targetRig"]["maxPositionErrorMetres"], .002)
        self.assertLessEqual(report["targetRig"]["maxRotationErrorDegrees"], .25)
        self.assertGreater(report["targetRig"]["scale"], 1.02)
        self.assertGreater(len(report["sampledFrames"]), 3)
        comparison = report["targetRig"]["comparison"]
        self.assertEqual(comparison["schema"], "ruyi.motion.rig-comparison.v1")
        self.assertEqual(comparison["framesChecked"], report["frames"])
        self.assertLessEqual(comparison["nativePositionMaxMetres"], .002)
        self.assertGreater(comparison["wristOffsetP95Metres"], 0.)
        self.assertNotIn("comparisonPoints", json.dumps(result))
        self.assertNotIn("comparisonBones", json.dumps(result))
        self.assertEqual(self.tool("motion_editor_inspect", project=alias, asset=report["asset"])["verifiedAsset"],
                         report)
        print("Retarget", report["targetRig"], flush=True)
        return result

    @unittest.skipUnless(GODOT, "No test Godot executable")
    def test_existing_skinned_character(self):
        marker = self.game("retarget")
        original = marker.parent / "Walker.tscn"
        digest = link.sha256(original)
        editor.bind("walker", "godot", marker, binary=Path(GODOT), writable=True,
                    character="res://Walker.tscn", root_motion="travel")
        first = self.import_character("walker")
        report = first["rlink"]["editor"]
        self.assertEqual(report["targetRig"]["rootMotion"], "travel")
        second = self.import_character("walker")
        self.assertNotEqual(report["asset"], second["rlink"]["editor"]["asset"])
        self.assertEqual(report["targetRig"], second["rlink"]["editor"]["targetRig"])
        clips = ["Start=" + report["asset"], "Continue=" + second["rlink"]["editor"]["asset"],
                 "Finish=" + report["asset"]]
        actions, pins = [], {}
        for label, job in zip(clips, (first, second, first)):
            name, asset = label.split("=")
            artifact = job["rlink"]["artifacts"][0]
            actions.append(dict(name=name, asset=asset, source=artifact["path"]))
            pins[artifact["path"]] = artifact["sha256"]
        args = dict(project="walker", expectedRevision=self.tool("motion_editor_inspect", project="walker")["revision"],
                    actions=actions, blendFrames=6)
        denied = dict(args, expectedSources={**pins, actions[0]["source"]: "f" * 64})
        with self.assertRaises(RuntimeError):
            self.tool("motion_editor_playback", **denied)
        for invalid in (dict(expectedRevision="1" * 64), dict(blendFrames=16),
                        dict(actions=[actions[0], actions[0], actions[1]]),
                        dict(actions=[dict(actions[0], asset=actions[1]["asset"]), *actions[1:]]),
                        dict(actions=[dict(actions[0], name="RuyiSequence"), *actions[1:]])):
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                self.tool("motion_editor_playback", **{**args, "expectedSources": pins, **invalid})
        self.assertEqual(self.tool("motion_editor_inspect", project="walker")["collections"], [])
        # Make the real headless process fail before creating anything. This
        # test edits only the disposable stage's copy of the editor script.
        adapter = self.base / "motion_editor_rig.gd"
        before = adapter.read_bytes()
        request = dict(args, expectedSources=pins, idempotencyKey=uuid.uuid4().hex)
        try:
            adapter.write_text("extends SceneTree\nfunc _initialize():\n    quit(2)\n", "utf8")
            failure = self.wait(self.tool("motion_editor_playback", **request), expected="failed")
        finally:
            adapter.write_bytes(before)
        self.assertEqual(self.tool("motion_editor_playback", **request), failure)
        match = re.search(r"RuyiSet_[0-9a-f]{32}", failure["error"])
        self.assertIsNotNone(match, failure)
        attempted = match.group()
        pending = self.tool("motion_editor_inspect", project="walker", asset=attempted)
        self.assertEqual(pending["collections"], [])
        self.assertEqual(pending["recovery"], dict(state="not_written", canVerify=False, canRetryCreate=True))
        # Retry as a different worker/job, still writing the exact same deterministic native destination.
        stage = self.studio / "jobs" / uuid.uuid4().hex
        stage.mkdir()
        with editor.delivery_lock(attempted[8:], collection=True), self.assertRaisesRegex(ValueError, "in progress"):
            editor.deliver_playback(stage, args, lambda _: None)

        def cancel_after_create(phase):
            if phase.startswith("reloading animation library"):
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            editor.deliver_playback(stage, args, cancel_after_create)
        pending = self.tool("motion_editor_inspect", project="walker")
        self.assertEqual(len(pending["collections"]), 1)
        asset = pending["collections"][0]
        self.assertEqual(asset, attempted)
        collection = marker.parent / "RuyiMotion" / (asset + ".tscn")
        recorded = collection.stat().st_mtime_ns
        recovery = self.tool("motion_editor_inspect", project="walker", asset=asset)["recovery"]
        self.assertEqual(recovery["expectedSources"], pins)
        self.assertEqual(recovery["state"], "written_unverified")
        self.assertTrue(recovery["canVerify"])
        self.assertEqual(recovery["actions"], actions)
        args.update(expectedRevision=recovery["expectedRevision"], expectedSources=pins,
                    idempotencyKey=uuid.uuid4().hex)
        verification = self.wait(self.tool("motion_editor_playback", **args))
        self.assertEqual(self.tool("motion_editor_playback", **args), verification)
        self.assertEqual(verification["rlink"]["sourceHashes"], pins)
        result = verification["rlink"]["editor"]
        self.assertEqual(result["asset"], asset)
        self.assertEqual(collection.stat().st_mtime_ns, recorded)
        self.assertEqual(result["framesChecked"], 31 * 3 - 12)
        self.assertEqual(result["names"], ["Start", "Continue", "Finish"])
        self.assertEqual(result["transitions"], 2)
        self.assertLess(result["maxRootStepMetres"], .035)
        self.assertEqual(result["skinnedMeshes"], 1)
        self.assertTrue(result["reloaded"])
        self.assertEqual(len(result["seams"]), 2)
        self.assertEqual(result, editor.playback("walker", clips, 6))
        self.assertEqual(self.tool("motion_editor_inspect", project="walker",
                                   asset=asset)["verifiedCollection"]["sha256"], result["sha256"])
        state = self.tool("motion_editor_inspect", project="walker")
        self.assertEqual(state["collections"], [result["asset"]])
        self.assertEqual(state["count"], 2)
        collection.write_bytes(collection.read_bytes() + b"\n; user change\n")
        self.assertEqual(self.tool("kimodo_status", id=verification["id"])["state"], "failed")
        with self.assertRaisesRegex(ValueError, "changed"):
            editor.playback("walker", clips, 6)
        scene = marker.parent / "RuyiMotion" / (report["asset"] + ".tscn")
        self.assertIn("res://Walker.tscn", scene.read_text("utf8"))
        mapping = editor.read(editor.grant_file("walker"))["rig"]["mapping"]
        editor.bind("stationary", "godot", marker, binary=Path(GODOT), writable=True,
                    character="res://Walker.tscn", skeleton="Body/CharacterRig",
                    mapping=mapping, root_motion="inPlace")
        third = self.import_character("stationary")
        self.assertEqual(third["rlink"]["editor"]["targetRig"]["rootMotion"], "inPlace")
        self.assertIsNone(third["rlink"]["editor"]["targetRig"]["comparison"]["targetDriftMetres"])
        other = self.tool("motion_editor_inspect", project="stationary")
        with self.assertRaises(RuntimeError):
            self.tool("motion_editor_playback", project="stationary", expectedRevision=other["revision"],
                      actions=actions, blendFrames=6, expectedSources=pins)
        with self.assertRaises(RuntimeError):
            self.tool("motion_editor_inspect", project="stationary", asset=asset)
        self.assertNotIn("footLock", report["targetRig"])
        editor.bind("locked", "godot", marker, binary=Path(GODOT), writable=True,
                    character="res://Walker.tscn", foot_lock=True)
        locked = self.tool("motion_editor_inspect", project="locked")
        self.assertTrue(locked["targetRig"]["footLockEnabled"])
        self.assertNotEqual(locked["targetRig"]["profile"], report["targetRig"]["profile"])
        with self.assertRaises(RuntimeError):
            self.tool("motion_editor_import", source=self.source, project="locked",
                      expectedSources={self.source: self.sha}, expectedRevision=locked["revision"],
                      verifyOnlyId=first["id"], idempotencyKey=uuid.uuid4().hex)
        locked_result = self.import_character("locked")["rlink"]["editor"]["targetRig"]
        self.assertEqual(locked_result["footLock"]["reason"], "no_sustained_contact")
        self.assertIsNone(locked_result["footLock"]["afterDriftMetres"])
        self.assertEqual(link.sha256(original), digest)
        original.write_text(original.read_text("utf8") + "\n; changed profile\n", encoding="utf8")
        with self.assertRaisesRegex(RuntimeError, "profile changed"):
            self.tool("motion_editor_inspect", project="walker")
        self.assertEqual(self.tool("kimodo_status", id=first["id"])["state"], "failed")

    @unittest.skipUnless(GODOT, "No test Godot executable")
    def test_a_character_under_a_turned_node_reports_its_facing(self):
        marker = self.game("turned")
        (marker.parent / "Turned.tscn").write_text(
            '[gd_scene load_steps=2 format=3]\n\n[ext_resource type="PackedScene" path="res://Walker.tscn" id="1"]\n\n'
            '[node name="Root" type="Node3D"]\n\n[node name="Turn" type="Node3D" parent="."]\n'
            "transform = Transform3D(0.7660444, 0, 0.6427876, 0, 1, 0, -0.6427876, 0, 0.7660444, 0, 0, 0)\n\n"
            '[node name="Walker" parent="Turn" instance=ExtResource("1")]\n', "utf8")
        facing = []
        for alias, scene in (("plain", "res://Walker.tscn"), ("turned", "res://Turned.tscn")):
            editor.bind(alias, "godot", marker, binary=Path(GODOT), writable=True, character=scene, root_motion="travel")
            facing.append(self.import_character(alias)["rlink"]["editor"]["targetRig"]["facingDegrees"])
        self.assertAlmostEqual((facing[1]-facing[0]+180) % 360-180, 40, delta=.1)

    @unittest.skipUnless(GODOT, "No test Godot executable")
    def test_a_character_with_a_motion_scale_or_saved_in_a_pose_receives_the_motion(self):
        """A humanoid BoneMap sets the scale to the height of the hips, and nobody has to put a character back to rest before it is saved."""
        marker = self.game("scaled")
        for name, line in dict(Mapped="motion_scale = 0.93", Posed="bones/4/rotation = Quaternion(0.0871557, 0, 0, 0.9961947)").items():
            (marker.parent / f"{name}.tscn").write_text(
                '[gd_scene load_steps=2 format=3]\n\n[ext_resource type="PackedScene" path="res://Walker.tscn" id="1"]\n\n'
                f'[node name="Walker" instance=ExtResource("1")]\n\n[node name="CharacterRig" parent="Body" index="0"]\n{line}\n', "utf8")
            with self.subTest(name):
                editor.bind(name.lower(), "godot", marker, binary=Path(GODOT), writable=True, character=f"res://{name}.tscn", skeleton="Body/CharacterRig", root_motion="travel")
                self.import_character(name.lower())

    @unittest.skipUnless(GODOT, "No test Godot executable")
    def test_cycle_readback_failure_recovers_without_rewriting_the_asset(self):
        marker = self.game("cycles")
        editor.bind("cycled", "godot", marker, binary=Path(GODOT), writable=True,
                    character="res://Walker.tscn", cycle_closure=True)
        state = self.tool("motion_editor_inspect", project="cycled")
        self.assertTrue(state["targetRig"]["cycleClosureEnabled"])
        job = self.wait(self.tool("motion_loop", source=self.source, expectedSources={self.source: self.sha},
                                  loopMode="travel", blendFrames=6, blender=True, unreal=False))
        master = next(a for a in job["rlink"]["artifacts"] if a["role"] == "master")
        output = self.studio / "jobs" / uuid.uuid4().hex
        output.mkdir()
        real = editor.invoke

        def lose_evidence(tmp, request, grant, mode):
            report = real(tmp, request, grant, mode)
            if mode == "reload":
                del report["cyclePoints"]
            return report

        args = dict(project="cycled", source=master["path"], expectedRevision=state["revision"])
        with patch.object(editor, "invoke", side_effect=lose_evidence), self.assertRaisesRegex(
                ValueError, "Missing native target cycle"):
            editor.deliver(output, args, lambda _: None)
        self.assertFalse((output / "editor.json").exists())
        asset = "Ruyi_" + output.name
        path = marker.parent / "RuyiMotion" / (asset + ".tscn")
        stamp = link.sha256(path), path.stat().st_mtime_ns
        current = self.tool("motion_editor_inspect", project="cycled", asset=asset)
        self.assertNotIn("verifiedAsset", current)
        recovery = current["recovery"]
        self.assertTrue(recovery.pop("canVerify"))
        self.assertEqual(recovery.pop("state"), "written_unverified")
        self.assertEqual(recovery["verifyOnlyId"], output.name)
        result = self.wait(self.tool("motion_editor_import", idempotencyKey=uuid.uuid4().hex, **recovery))
        report = result["rlink"]["editor"]
        self.assertNotIn("cyclePoints", json.dumps(result))
        self.assertEqual(report["verifyOnlyId"], output.name)
        proof = report["targetRig"]["cycleClosure"]
        self.assertEqual(proof["periodFrames"], report["frames"] - 1)
        self.assertLessEqual(proof["nativeBoundaryErrorDegrees"], .001)
        self.assertEqual(stamp, (link.sha256(path), path.stat().st_mtime_ns))
        self.assertEqual(self.tool("motion_editor_inspect", project="cycled")["count"], 1)

    @unittest.skipUnless(BLENDER, "No test Blender runtime")
    def test_blender_recovery(self):
        marker = self.base / "blender" / "shot.blend"
        marker.parent.mkdir()
        subprocess.run([*PYTHON, "-c", 'import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); '
                        'bpy.ops.wm.save_as_mainfile(filepath="shot.blend")'],
                       cwd=marker.parent, timeout=120, check=True, creationflags=HIDDEN)
        self.check_recovery("blender", marker)

    def unreal_project(self, name):
        folder = self.base / name
        shutil.copytree(Path(UE_PROJECT).parent, folder, ignore=shutil.ignore_patterns(
            "Saved", "Intermediate", "DerivedDataCache", "RuyiMotion"))
        return folder / Path(UE_PROJECT).name

    @unittest.skipUnless(UE and UE_PROJECT, "Set RUYI_TEST_UE and RUYI_TEST_UE_PROJECT")
    def test_ue_recovery(self):
        self.check_recovery("ue", self.unreal_project("unreal"), Path(UE), UE_MESH)

    @unittest.skipUnless(UE and UE_PROJECT, "Set RUYI_TEST_UE and RUYI_TEST_UE_PROJECT")
    def test_ue_interruptions_never_duplicate_or_adopt_an_asset(self):
        import psutil

        alias = "unreal-faults"
        marker = self.unreal_project(alias)
        editor.bind(alias, "ue", marker, binary=Path(UE), mesh=UE_MESH, writable=True)
        folder = editor.validate(editor.read(editor.grant_file(alias)))
        inspect = lambda **args: self.tool("motion_editor_inspect", project=alias, **args)

        def attempt(side_effect):
            job = self.studio / "jobs" / uuid.uuid4().hex
            job.mkdir()
            args = dict(source=self.source, project=alias, expectedRevision=inspect()["revision"])
            with patch.object(editor.child, "run", side_effect=side_effect), self.assertRaises(RuntimeError):
                editor.deliver(job, args, lambda _: None)
            return "Ruyi_" + job.name

        # The editor dies before saving anything.
        asset = attempt(subprocess.CalledProcessError(1, "UnrealEditor-Cmd.exe"))
        self.assertEqual(list(folder.glob("*.uasset")), [])
        self.assertEqual(inspect()["count"], 0)
        recovery = inspect(asset=asset)["recovery"]
        self.assertFalse(recovery.get("canVerify", False))

        # The real editor saves the asset, then its independent reload process is killed while running.
        real, launches = editor.child.run, []

        def kill_reload(command, **options):
            launches.append(command)
            if len(launches) == 1:
                return real(command, **options)
            options = {k: v for k, v in options.items() if k not in ("timeout", "shared_helpers")}
            process = subprocess.Popen(command, **options)
            owner = psutil.Process(process.pid)
            while owner.is_running() and owner.memory_info().rss < 200 << 20:
                time.sleep(.1)
            for child in [*owner.children(recursive=True), owner]:
                child.kill()
            raise subprocess.CalledProcessError(process.wait(timeout=60), command)

        asset = attempt(kill_reload)
        self.assertEqual(len(launches), 2)
        path = folder / (asset + ".uasset")
        digest = link.sha256(path)
        state = inspect(asset=asset)
        self.assertNotIn("verifiedAsset", state)
        recovery = state["recovery"]
        self.assertTrue(recovery.pop("canVerify"))
        self.assertEqual(recovery.pop("state"), "written_unverified")
        result = self.wait(self.tool("motion_editor_import", idempotencyKey=uuid.uuid4().hex, **recovery))
        self.assertTrue(result["rlink"]["editor"]["reloaded"])
        self.assertEqual((link.sha256(path), inspect()["count"]), (digest, 1))

        # A later user edit must never be reported or adopted as the verified delivery.
        with path.open("ab") as file:
            file.write(b"edited")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            inspect(asset=asset)
        self.assertEqual(self.tool("kimodo_status", id=result["id"])["state"], "failed")


if __name__ == "__main__":
    unittest.main()
