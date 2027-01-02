"""Boundary checks without starting third-party editors. See EDITORS.md for native tests."""
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jsonschema import ValidationError
import numpy as np

import engine
import motion_editor as editor
import motion_hyperlink as link
import plugin
from test_motion_editor_rig import humanoid, target


class EditorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.home = self.root / "studio"
        for module, name, value in ((plugin, "HOME", self.home), (engine, "HOME", self.home),
                                    (editor, "GRANTS", self.root / "editor-projects")):
            item = patch.object(module, name, value)
            item.start()
            self.addCleanup(item.stop)
        self.marker = self.root / "project.blend"
        self.marker.write_bytes(b"fixture")
        editor.bind("show", "blender", self.marker, writable=True)
        self.src = self.home / "jobs" / ("a" * 32)
        self.job = self.src.with_name("b" * 32)
        self.src.mkdir(parents=True)
        self.job.mkdir()
        (self.src / "skeleton.json").write_text("{}")
        (self.src / "full.blend").write_bytes(b"armature")
        np.savez(self.src / "motion.npz", local_rot_mats=np.zeros((4, 22, 3, 3)),
                 posed_joints=np.zeros((4, 22, 3)), root_positions=np.array([[.54, 1., -.52]] * 4))
        self.source = "jobs/" + self.src.name + "/motion.npz"
        files = [self.source, "jobs/" + self.src.name + "/skeleton.json", "jobs/" + self.src.name + "/full.blend"]
        artifacts = [dict(path=f, type=link.kind(Path(f).name, {})[0], **link.fingerprint(self.src, f)) for f in files]
        self.hashes = {self.source: artifacts[0]["sha256"]}
        record = dict(schema=link.SCHEMA, profile="motion", operation="motion_compose", artifacts=artifacts)
        status = dict(id=self.src.name, state="done", files=files, rlink=record)
        plugin.save(self.src / "status.json", status)
        plugin.save(self.src / "delivery.json", dict(sha256=link.delivery_digest(status)))
        self.args = dict(project="show", source=self.source, expectedRevision=editor.inspect_project("show")["revision"])
        self.asset = self.root / "RuyiMotion" / ("Ruyi_" + self.job.name + ".blend")

    def test_only_local_grants(self):
        self.assertNotIn(str(self.marker), str(plugin.call("motion_editor_inspect", {})))
        with self.assertRaises(ValidationError):
            plugin.call("motion_editor_inspect", {"project": "../../evil"})
        with self.assertRaises(ValidationError):
            plugin.call("motion_editor_import", dict(self.args, expectedSources=self.hashes, executable="rogue"))
        with self.assertRaises(ValidationError):
            plugin.call("motion_editor_import", self.args)
        with self.assertRaises(ValueError):
            editor.inspect_project("show", "../escape")
        with self.assertRaises(ValueError):
            editor.inspect_project(None, self.asset.stem)
        with self.assertRaises(FileExistsError):
            editor.bind("show", "blender", self.marker, writable=False)

    def test_centimetre_character_placement_stays_in_metres(self):
        marker = self.root / "project.godot"
        marker.write_text("config_version=5", "utf8")
        binary = self.root / "Godot.exe"
        binary.write_bytes(b"godot")
        (self.root / "hero.tscn").write_text("character", "utf8")
        probe = target(humanoid())
        probe.update(up=[0., 1., 0.], metresPerUnit=.01)
        probe["positions"] = (np.asarray(probe["positions"]) * 100).tolist()

        def invoke(tmp, request, grant, mode):
            if mode == "probe":
                return probe
            asset = Path(grant["marker"]).parent / "RuyiMotion" / (request["asset"] + ".tscn")
            if mode == "create":
                asset.parent.mkdir(exist_ok=True)
                asset.write_bytes(b"native")
                return dict(tracks=22, posesVerified=True)
            return dict(tracks=22, posesVerified=True, targetRig=dict(
                profile=grant["rig"]["profile"], mapped=21, scale=99.3232, rootMotion="travel",
                skinnedMeshes=1, facingDegrees=0., maxPositionErrorMetres=.001,
                maxRotationErrorDegrees=.1))

        def prepare(tmp, request, hashes, master, job, grant):
            request.update(frames=4, samples=[0, 1, 2, 3])
            return SimpleNamespace(report=lambda points: {}, foot_lock=None, cycle=None)

        with patch.object(editor, "invoke", side_effect=invoke), \
                patch.object(editor, "prepare", side_effect=prepare):
            editor.bind("centimetres", "godot", marker, binary=binary, writable=True,
                        character="res://hero.tscn", root_motion="travel")
            state = editor.inspect_project("centimetres")
            self.assertAlmostEqual(state["characterScale"], .9932, places=4)
            args = dict(project="centimetres", source=self.source, expectedRevision=state["revision"])
            report = editor.deliver(self.job, args, lambda _: None)
        self.assertAlmostEqual(report["characterScale"], .9932, places=4)
        self.assertAlmostEqual(report["placement"]["xMetres"], .5363, delta=.001)
        self.assertAlmostEqual(report["placement"]["zMetres"], -.5165, delta=.001)

    def test_unreal_response_counts_after_errors_of_the_project(self):
        request = dict(asset="Ruyi_x", frames=4)
        good = json.dumps(dict(phase="create", tracks=5, frames=4, posesVerified=True))

        def invoke(error, response, engine="ue"):
            def run(command, *, cwd, **options):
                if response is not None:
                    (cwd / "create.json").write_text(response, "utf8")
                raise error
            grant = dict(engine=engine, binary="editor", marker=str(self.marker))
            with tempfile.TemporaryDirectory() as tmp, patch.object(editor.child, "run", run):
                return editor.invoke(Path(tmp), request, grant, "create")
        noisy = subprocess.CalledProcessError(1, "UE")
        self.assertTrue(invoke(noisy, good)["projectErrors"])
        for args in ((noisy, None), (noisy, good[:-4]), (noisy, good.replace("4", "5")), (noisy, good, "godot"),
                     (noisy, good, "blender"), (subprocess.TimeoutExpired("UE", 600), good)):
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                invoke(*args)

    def test_unreal_import_tells_how_far_the_hands_stay_away(self):
        marker, binary = self.root / "Game.uproject", self.root / "UnrealEditor-Cmd.exe"
        marker.write_text("{}", "utf8")
        binary.write_bytes(b"unreal")
        mesh = self.root / "Content/Characters/SKM_Manny.uasset"
        mesh.parent.mkdir(parents=True)
        mesh.write_bytes(b"mesh")
        editor.bind("game", "ue", marker, binary=binary, mesh="/Game/Characters/SKM_Manny", writable=True)
        rows = [dict(joint="left-hand", frames=8, missedFrames=0, maxErrorMetres=.0004, peakFrame=3),
                dict(joint="right-hand", frames=5, missedFrames=2, maxErrorMetres=.036, peakFrame=11),
                dict(joint="right-hand", on="body", frames=9, missedFrames=9, maxErrorMetres=.05, peakFrame=2, found=True)]

        def invoke(tmp, request, grant, mode):
            asset = self.root / "Content/RuyiMotion" / (request["asset"] + ".uasset")
            asset.parent.mkdir(exist_ok=True)
            asset.write_bytes(b"native")
            return dict(tracks=89, posesVerified=True, scale=.9344, **measured)
        for measured in (dict(hands=rows), {}):
            (self.root / "Content/RuyiMotion" / ("Ruyi_" + self.job.name + ".uasset")).unlink(missing_ok=True)
            editor.journal_file(self.job.name).unlink(missing_ok=True)
            args = dict(project="game", source=self.source, expectedRevision=editor.inspect_project("game")["revision"])
            # Whose work it is stands beside the asset in the project, if somebody has to be named.
            with patch.object(editor, "invoke", side_effect=invoke), patch("motion_credits._now", [dict(author="A")] if measured else []), \
                    patch.object(editor, "prepare", side_effect=lambda tmp, request, *_: request.update(frames=4, samples=[0, 3])):
                report = editor.deliver(self.job, args, lambda _: None)
            beside = self.root / "Content/RuyiMotion" / ("Ruyi_" + self.job.name + ".CREDITS.txt")
            self.assertEqual(beside.is_file(), bool(measured))
            beside.unlink(missing_ok=True)
            if measured:
                self.assertEqual([(r["joint"], r.get("passed"), r["maxErrorMetres"]) for r in report["hands"]],
                                 [("left-hand", True, .0004), ("right-hand", False, .036), ("right-hand", None, .05)])
            else:
                self.assertNotIn("hands", report)

    def test_read_only_and_revocation(self):
        editor.bind("read", "blender", self.marker)
        read = editor.inspect_project("read")
        self.assertFalse(read["writable"])
        with self.assertRaisesRegex(ValueError, "read-only"):
            editor.authorize(dict(self.args, project="read", expectedRevision=read["revision"]), self.hashes, self.home)
        editor.grant_file("show").unlink()
        with self.assertRaises(ValueError):
            editor.authorize(self.args, self.hashes, self.home)

    def test_source_pinning(self):
        editor.authorize(self.args, self.hashes, self.home)
        for expected in ({}, {self.source: "e" * 64}, dict(self.hashes, unexpected="c" * 64)):
            with self.assertRaises(ValueError):
                editor.authorize(self.args, expected, self.home)
        with self.assertRaises(ValueError):
            editor.authorize(dict(self.args, source="inbox/test.npz"), self.hashes, self.home)
        (self.src / "full.blend").write_bytes(b"tamper")
        with self.assertRaises(ValueError):
            editor.authorize(self.args, self.hashes, self.home)

    def test_a_draft_is_not_delivered(self):
        item = dict(path=self.source, sha256=self.hashes[self.source], keys=dict(draft=True, passed=False))
        with patch.object(link, "source_artifact", return_value=item), self.assertRaisesRegex(ValueError, "is a draft"):
            editor.deliver(self.job, self.args, lambda stage: None)
        self.assertFalse(self.asset.exists())

    def test_changed_marker_or_binary(self):
        self.marker.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "changed"):
            editor.authorize(self.args, self.hashes, self.home)
        marker = self.root / "project.godot"
        marker.touch()
        binary = self.root / "Godot.exe"
        binary.write_bytes(b"trusted")
        editor.bind("test", "godot", marker, binary=binary, writable=True)
        binary.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed editor"):
            editor.inspect_project("test")
        launcher = self.root / "Godot_console.exe"
        launcher.write_bytes(b"launcher")
        editor.bind("launch", "godot", marker, binary=launcher, writable=True)
        binary.write_bytes(b"substitution")
        with self.assertRaisesRegex(ValueError, "not pinned"):
            editor.inspect_project("launch")
        with self.assertRaisesRegex(ValueError, "mesh path"):
            marker = self.root / "game.uproject"
            marker.touch()
            editor.bind("ue", "ue", marker, mesh="/Game/../foo")

    def test_output_collision(self):
        self.asset.parent.mkdir()
        self.asset.write_bytes(b"reserved")
        with self.assertRaisesRegex(ValueError, "changed"):
            editor.authorize(self.args, self.hashes, self.home)
        self.args["expectedRevision"] = editor.inspect_project("show")["revision"]
        with self.assertRaisesRegex(ValueError, "occupied"):
            editor.deliver(self.job, self.args, lambda _: None)
        self.assertEqual(self.asset.read_bytes(), b"reserved")

    def test_revoke_after_creation(self):
        def revoke(tmp, request, grant, mode):
            self.asset.write_bytes(b"native")
            editor.grant_file("show").unlink()
        with patch.object(editor, "invoke", side_effect=revoke) as run:
            with self.assertRaises((ValueError, FileNotFoundError)):
                editor.deliver(self.job, self.args, lambda _: None)
        self.assertEqual(run.call_count, 1)
        self.assertFalse((self.job / "editor.json").exists())

    def test_rejected_unverified_reload(self):
        def failed(tmp, request, grant, mode):
            if mode == "create":
                self.asset.write_bytes(b"native")
            return dict(tracks=22, posesVerified=mode == "create")
        with patch.object(editor, "invoke", side_effect=failed):
            with self.assertRaisesRegex(ValueError, "verify"):
                editor.deliver(self.job, self.args, lambda _: None)
        self.assertFalse((self.job / "editor.json").exists())

    def run_job(self, job, args):
        plugin.save(job / "request.json", dict(name="motion_editor_import", args=args, expectedSources=self.hashes))
        engine.work(job)
        return plugin.call("kimodo_status", {"id": job.name})

    def interrupted(self):
        def create(tmp, request, grant, mode):
            self.assertEqual(mode, "create")
            self.asset.write_bytes(b"native")
            return dict(tracks=22, posesVerified=True, points=[1., 3., 2.])

        def stop(stage):
            if stage == "reloading editor asset":
                raise InterruptedError()

        with patch.object(editor, "invoke", side_effect=create) as run:
            with self.assertRaises(InterruptedError):
                editor.deliver(self.job, self.args, stop)
        self.assertEqual(run.call_count, 1)
        self.assertFalse((self.job / "editor.json").exists())
        state = plugin.call("motion_editor_inspect", dict(project="show", asset=self.asset.stem))
        self.assertNotIn("verifiedAsset", state)
        recovery = state["recovery"]
        self.assertTrue(recovery.pop("canVerify"))
        self.assertEqual(recovery.pop("state"), "written_unverified")
        self.assertEqual(recovery.pop("expectedSources"), self.hashes)
        self.assertEqual(recovery["verifyOnlyId"], self.job.name)
        self.assertEqual(recovery["expectedRevision"], state["revision"])
        return recovery

    def test_an_interrupted_delivery_keeps_the_credit_and_a_retry_does_not_replace_it(self):
        path = self.asset.with_suffix(".CREDITS.txt")
        with patch("motion_credits._now", [dict(author="A")]):
            self.interrupted()
            self.assertTrue(path.is_file())
            before = path.read_bytes()
            editor._publish_credits(self.asset.parent, self.asset.stem)
        with patch("motion_credits._now", [dict(author="B")]), self.assertRaisesRegex(ValueError, "already exists"):
            editor._publish_credits(self.asset.parent, self.asset.stem)
        self.assertEqual(before, path.read_bytes())

    def test_persistent_verify_only_after_interruption(self):
        args = self.interrupted()
        # A broken original status can neither verify an orphan nor mask a sound
        # creation record and a later independent verification receipt.
        status = self.job / "status.json"
        for raw in (b"{", b"null", b'{"rlink":[]}', b'{"rlink":{"editor":false}}'):
            status.write_bytes(raw)
            pending = editor.inspect_project("show", self.asset.stem)
            self.assertTrue(pending["recovery"]["canVerify"])
            self.assertNotIn("verifiedAsset", pending)
        other = self.job.with_name("c" * 32)
        other.mkdir()
        original = self.asset.stat()

        def reload(tmp, request, grant, mode):
            self.assertEqual(mode, "reload")
            self.assertEqual(request["asset"], self.asset.stem)
            self.assertEqual(editor.read(tmp / "create.json")["points"], [1., 3., 2.])
            return dict(tracks=22, posesVerified=True)

        with patch.object(editor, "invoke", side_effect=reload) as run:
            verified = self.run_job(other, args)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(verified["state"], "done", verified)
        report = verified["rlink"]["editor"]
        self.assertEqual(report["asset"], self.asset.stem)
        self.assertEqual(report["verifyOnlyId"], self.job.name)
        self.assertEqual(self.asset.stat().st_mtime_ns, original.st_mtime_ns)
        self.assertEqual(list(self.asset.parent.iterdir()), [self.asset])
        self.assertEqual(editor.inspect_project("show", self.asset.stem)["verifiedAsset"], report)
        self.assertEqual(status.read_bytes(), raw)
        self.assertFalse((self.job / "editor.json").exists())
        self.asset.write_bytes(b"edited")
        self.assertEqual(plugin.call("kimodo_status", {"id": other.name})["state"], "failed")
        with self.assertRaisesRegex(ValueError, "changed"):
            editor.inspect_project("show", self.asset.stem)

    def test_confirmed_prewrite_error_allows_only_a_matching_retry(self):
        with patch.object(editor.child, "run", side_effect=FileNotFoundError("editor unavailable")):
            with self.assertRaisesRegex(RuntimeError, self.asset.stem):
                editor.deliver(self.job, self.args, lambda _: None)
        self.assertFalse(self.asset.exists())
        recovery = editor.inspect_project("show", self.asset.stem)["recovery"]
        self.assertEqual(recovery, dict(state="not_written", canVerify=False, canRetryCreate=True))
        with self.assertRaisesRegex(ValueError, "creation evidence"):
            editor.authorize(dict(self.args, verifyOnlyId=self.job.name), self.hashes, self.home)

        # Even a valid new revision does not authorize recycling the old ID for another request.
        other = self.asset.with_name("Ruyi_" + "a" * 32 + ".blend")
        other.write_bytes(b"other")
        changed = dict(self.args, expectedRevision=editor.inspect_project("show")["revision"])
        with patch.object(editor, "invoke") as run, self.assertRaises(FileExistsError):
            editor.deliver(self.job, changed, lambda _: None)
        run.assert_not_called()
        other.unlink()

        def create(tmp, request, grant, mode):
            if mode == "create":
                self.assertNotIn("noOutput", editor.claim_for(self.job.name, "show", grant))
                self.asset.write_bytes(b"native")
            return dict(tracks=22, posesVerified=True)

        with patch.object(editor, "invoke", side_effect=create) as run:
            report = editor.deliver(self.job, self.args, lambda _: None)
        self.assertEqual([c.args[3] for c in run.call_args_list], ["create", "reload"])
        self.assertEqual(report["asset"], self.asset.stem)
        self.assertEqual(self.asset.read_bytes(), b"native")
        self.asset.unlink()
        with patch.object(editor, "invoke") as run, self.assertRaises(FileExistsError):
            editor.deliver(self.job, self.args, lambda _: None)
        run.assert_not_called()

    def test_interrupted_worker_cannot_reopen_an_intent(self):
        with patch.object(editor, "invoke", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            editor.deliver(self.job, self.args, lambda _: None)
        recovery = editor.inspect_project("show", self.asset.stem)["recovery"]
        self.assertEqual(recovery, dict(state="not_written", canVerify=False))
        with patch.object(editor, "invoke") as run, self.assertRaises(FileExistsError):
            editor.deliver(self.job, self.args, lambda _: None)
        run.assert_not_called()

    def test_revoke_during_prewrite_error_does_not_open_retry(self):
        def revoke(*args):
            editor.grant_file("show").unlink()
            raise RuntimeError("editor unavailable")
        with patch.object(editor, "invoke", side_effect=revoke), self.assertRaisesRegex(RuntimeError, "unavailable"):
            editor.deliver(self.job, self.args, lambda _: None)
        self.assertNotIn("noOutput", editor.read(editor.journal_file(self.job.name))["record"])

    def test_editor_launch_timeout_does_not_open_retry(self):
        timeout = editor.subprocess.TimeoutExpired("editor", 600)
        with patch.object(editor.child, "run", side_effect=timeout), self.assertRaises(RuntimeError):
            editor.deliver(self.job, self.args, lambda _: None)
        recovery = editor.inspect_project("show", self.asset.stem)["recovery"]
        self.assertEqual(recovery, dict(state="not_written", canVerify=False))

    def test_native_destination_has_a_single_writer(self):
        with editor.delivery_lock(self.job.name), patch.object(editor, "invoke") as run:
            with self.assertRaisesRegex(ValueError, "in progress"):
                editor.deliver(self.job, self.args, lambda _: None)
        run.assert_not_called()
        self.assertFalse(editor.journal_file(self.job.name).exists())
        self.assertFalse(self.asset.exists())

    def test_pending_claim_is_not_authority_to_adopt_an_orphan(self):
        def crash(tmp, request, grant, mode):
            self.asset.write_bytes(b"unknown")
            raise RuntimeError("terminated before native response")
        with patch.object(editor, "invoke", side_effect=crash):
            with self.assertRaises(RuntimeError):
                editor.deliver(self.job, self.args, lambda _: None)
        state = editor.inspect_project("show", self.asset.stem)
        self.assertEqual(state["recovery"], dict(state="unknown", canVerify=False))
        args = dict(self.args, verifyOnlyId=self.job.name, expectedRevision=state["revision"])
        with self.assertRaisesRegex(ValueError, "creation evidence"):
            editor.authorize(args, self.hashes, self.home)
        self.asset.unlink()
        state = editor.inspect_project("show", self.asset.stem)
        self.assertEqual(state["recovery"], dict(state="not_written", canVerify=False))
        # Do not repurpose a claimed ID when the original file disappeared.
        with patch.object(editor, "invoke") as run, self.assertRaises(FileExistsError):
            editor.deliver(self.job, self.args, lambda _: None)
        run.assert_not_called()

    def test_verify_only_changed_after_saving(self):
        args = self.interrupted()
        self.asset.write_bytes(b"edited")
        args["expectedRevision"] = editor.inspect_project("show")["revision"]
        with self.assertRaisesRegex(ValueError, "asset changed"):
            editor.authorize(args, self.hashes, self.home)
        self.asset.write_bytes(b"native")
        self.marker.write_bytes(b"another project")
        args["expectedRevision"] = editor.inspect_project("show")["revision"]
        with self.assertRaisesRegex(ValueError, "ownership record changed"):
            editor.authorize(args, self.hashes, self.home)
        self.marker.write_bytes(b"fixture")
        editor.grant_file("show").unlink()
        editor.bind("show", "blender", self.marker, writable=True)
        args["expectedRevision"] = editor.inspect_project("show")["revision"]
        with self.assertRaisesRegex(ValueError, "ownership record changed"):
            editor.authorize(args, self.hashes, self.home)

    def test_verify_only_modified_during_reload(self):
        args = self.interrupted()
        other = self.job.with_name("c" * 32)
        other.mkdir()
        def edit(tmp, request, grant, mode):
            self.assertEqual(mode, "reload")
            self.asset.write_bytes(b"edited")
            return dict(tracks=22, posesVerified=True)
        with patch.object(editor, "invoke", side_effect=edit):
            with self.assertRaisesRegex(ValueError, "changed"):
                editor.deliver(other, args, lambda _: None)
        self.assertFalse((other / "editor.json").exists())

    def test_source_edit_during_reload_blocks_delivery(self):
        args = self.interrupted()
        other = self.job.with_name("c" * 32)
        other.mkdir()

        def edit_source(tmp, request, grant, mode):
            (self.src / "skeleton.json").write_text('{"changed":true}')
            return dict(tracks=22, posesVerified=True)

        with patch.object(editor, "invoke", side_effect=edit_source):
            with self.assertRaisesRegex(ValueError, "intact motion_compose"):
                editor.deliver(other, args, lambda _: None)
        self.assertFalse((other / "editor.json").exists())

    def test_recovery_after_final_report_error(self):
        def run(tmp, request, grant, mode):
            if mode == "create":
                self.asset.write_bytes(b"native")
            return dict(tracks=22, posesVerified=True)

        with patch.object(editor, "invoke", side_effect=run), patch.object(editor, "write", side_effect=OSError()):
            with self.assertRaises(OSError):
                editor.deliver(self.job, self.args, lambda _: None)
        info = editor.inspect_project("show", self.asset.stem)
        self.assertTrue(info["recovery"]["canVerify"])
        self.assertNotIn("verifiedAsset", info)
        self.assertFalse((self.job / "editor.json").exists())

    def test_verify_only_tampered_claim(self):
        args = self.interrupted()
        path = editor.journal_file(self.job.name)
        saved = editor.read(path)
        saved["record"]["file"]["sha256"] = "f" * 64
        editor.write(path, saved)
        with self.assertRaisesRegex(ValueError, "ownership record changed"):
            editor.authorize(args, self.hashes, self.home)
        with self.assertRaises(ValueError):
            editor.journal_file("../other")

    def test_recovery_schema_and_unknown_original(self):
        for invalid in ("../bad", "f", 1234, True, None):
            with self.assertRaises((ValidationError, ValueError)):
                plugin.call("motion_editor_import", dict(self.args, expectedSources=self.hashes,
                                                         verifyOnlyId=invalid))
        with self.assertRaises((ValueError, OSError)):
            plugin.call("motion_editor_import", dict(self.args, expectedSources=self.hashes, verifyOnlyId="c" * 32))
        self.assertFalse(self.asset.exists())

    def test_cancel_before_creation_never_claims_success(self):
        def stop(_):
            raise InterruptedError()
        with patch.object(editor, "invoke") as run, self.assertRaises(InterruptedError):
            editor.deliver(self.job, self.args, stop)
        run.assert_not_called()
        self.assertFalse(self.asset.exists())
        self.assertFalse(editor.journal_file(self.job.name).exists())

    def test_edited_asset_invalidates_delivery(self):
        def successful(tmp, request, grant, mode):
            if mode == "create":
                self.asset.write_bytes(b"native")
            return dict(tracks=22, posesVerified=True)
        plugin.save(self.job / "request.json", dict(name="motion_editor_import", args=self.args,
                                                     expectedSources=self.hashes))
        with patch.object(editor, "invoke", side_effect=successful) as run:
            engine.work(self.job)
        self.assertEqual([x.args[-1] for x in run.call_args_list], ["create", "reload"])
        status = plugin.call("kimodo_status", {"id": self.job.name})
        self.assertEqual(status["state"], "done")
        self.assertEqual(status["rlink"]["checks"][-1], dict(name="editor_asset_reload", status="passed"))
        self.assertEqual(status["rlink"]["sourceHashes"], self.hashes)
        inspection = plugin.call("motion_editor_inspect", dict(project="show", asset=self.asset.stem))
        self.assertEqual(inspection["verifiedAsset"], status["rlink"]["editor"])
        self.assertNotEqual(inspection["revision"], self.args["expectedRevision"])
        editor.bind("other", "blender", self.marker, writable=True)
        with self.assertRaises(ValueError):
            editor.inspect_project("other", self.asset.stem)
        self.asset.write_bytes(b"edited")
        self.assertEqual(plugin.call("kimodo_status", {"id": self.job.name})["state"], "failed")
        with self.assertRaises(ValueError):
            editor.inspect_project("show", self.asset.stem)


if __name__ == "__main__":
    unittest.main()
