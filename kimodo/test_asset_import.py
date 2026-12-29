"""Asset job boundaries, hand-off to editors, discovery and real sampled skeleton imports."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from jsonschema import validate, ValidationError
import engine
import motion_asset as asset
import motion_asset_access as access
import motion_asset_gltf as gltf
import motion_editor
import motion_hyperlink as link
import plugin
from test_asset_rig import clip


class AssetImport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.home = base / "studio"
        self.inbox = self.home / "inbox"
        self.inbox.mkdir(parents=True)
        self.job = self.home / "jobs" / ("2"*32)
        self.job.mkdir(parents=True)
        for module, key, val in ((engine, "HOME", self.home), (plugin, "HOME", self.home),
                                 (access, "GRANTS", base / "editor-projects")):
            swap = patch.object(module, key, val)
            swap.start()
            self.addCleanup(swap.stop)
        self.source = "inbox/hero.ruyi.json"
        self.data = clip(fps=60, count=29)
        self.data["frames"][:, :, 0] += np.arange(29)[:, None]*.01
        self.data.update(schema="ruyi.asset.v1", rest=self.data["rest"].tolist(), frames=self.data["frames"].tolist())
        plugin.save(self.home/self.source, self.data)

    def test_discovery_and_each_guide_example_match_live_tools(self):
        guide = plugin.call("kimodo_info", {})["rlink"]["agent"]
        for tools in guide["routes"].values():
            self.assertTrue(set(tools) <= plugin.TOOLS.keys())
        self.assertEqual(guide["routes"]["ueSequence"], ["motion_asset_ue", "motion_asset_import"])
        lessons = plugin.call("motion_guide", dict(topics=guide["topics"]))["topics"]
        self.assertEqual(len(lessons), 3)
        for lesson in lessons:
            for item in lesson["entries"]:
                if example := item.get("example"):
                    validate(example["arguments"], plugin.TOOLS[example["tool"]]["inputSchema"])
        for tool in asset.OPERATIONS:
            self.assertTrue(link.host_task(tool, {}))
            self.assertFalse(link.cpu_task(tool, {}))

    def test_inspect_import_verify_export_and_recovery(self):
        args = dict(source=self.source)
        def run(operation, request):
            expected = request.pop("expectedSources", {})
            with link.capture_inputs(self.job, request, expected, plugin.source) as hashes:
                result = engine.execute(self.job, operation, request, lambda s: None)
            manifest = link.describe(self.job, operation, request, result, hashes)
            schema = Path(__file__).resolve().parents[1]/"docs/ruyi-hyperlink-v1.schema.json"
            validate(manifest, plugin.read(schema))
            return result, manifest
        inspected, _ = run("motion_asset_inspect", args)
        request = inspected["next"]["arguments"]
        self.assertEqual(request["expectedSources"][self.source], link.sha256(self.home/self.source))
        validate(request, plugin.TOOLS["motion_asset_import"]["inputSchema"])
        self.job = self.job.with_name("3"*32)
        self.job.mkdir()
        result, manifest = run("motion_asset_import", dict(request, unreal=True))
        self.assertEqual(result["frames"], 15)
        self.assertGreater(result["travel"]["metres"], .1)
        self.assertNotIn("note", result["travel"])
        self.assertEqual(manifest["timeline"]["ranges"][0]["sourceEnd"], 29)
        item, = [a for a in manifest["artifacts"] if a["role"] == "master"]
        self.assertEqual(item["fidelity"], "retargeted")
        self.assertEqual(item["sourceSha256"], request["expectedSources"][self.source])
        status = dict(id=self.job.name, state="done", rlink=manifest, result=result,
                      files=[a["path"] for a in manifest["artifacts"]])
        plugin.save(self.job/"status.json", status)
        plugin.save(self.job/"delivery.json", dict(sha256=link.delivery_digest(status)))
        key = item["path"]
        files = motion_editor.source_manifest(key, {key:item["sha256"]}, self.home)
        self.assertIn(f"jobs/{self.job.name}/motion.ue.json", files)
        with np.load(self.home/key) as f:
            x = f["root_positions"]
            self.assertAlmostEqual(np.linalg.norm(x[-1]-x[0]), result["asset"]["rig"]["scale"]*.28, places=5)
        (self.job/"edit.json").write_text("{}", "utf8")
        self.assertEqual(link.checked_status(self.job, status)["state"], "failed")
        self.assertEqual(link.checked_status(self.job, status, masters=True)["state"], "done")
        (self.home/key).write_bytes(b"gone")
        self.assertEqual(link.checked_status(self.job, status, masters=True)["state"], "failed")

    def test_an_import_says_that_the_clip_does_not_travel(self):
        plugin.save(self.home/self.source, dict(self.data, frames=[self.data["rest"]]*29))
        with patch("motion_join.on_the_spot", lambda *_: 1.6):
            result = engine.execute(self.job, "motion_asset_import", dict(source=self.source), lambda s: None)
        self.assertEqual(result["travel"]["onTheSpotMetresPerSecond"], 1.6)
        self.assertTrue(any("does not travel" in w and "1.6 m/s" in w for w in result["warnings"]))
        self.job = self.job.with_name("4"*32)
        self.job.mkdir()
        result = engine.execute(self.job, "motion_asset_import", dict(source=self.source), lambda s: None)
        self.assertIn("does not travel", result["travel"]["note"])
        self.assertFalse(any("on the spot" in w for w in result["warnings"]))

    def test_bad_skeleton_and_samples(self):
        for change in (lambda d: d["parents"].__setitem__(1, 1),
                       lambda d: d["names"].__setitem__(1, d["names"][0]),
                       lambda d: d.update(fps=float("nan")),
                       lambda d: d["rest"][0].__setitem__(0, float("inf")),
                       lambda d: d["frames"][1][0].__setitem__(slice(3, 7), [0]*4),
                       lambda d: d.update(schema="ruyi.motion.v1"),
                       lambda d: d["frames"].pop(0) and d["frames"][0].pop(0)):
            row = copy.deepcopy(self.data)
            change(row)
            with self.assertRaises(ValueError):
                asset.samples(row)

    def test_glTF_sidecars_are_explicit_snapshots(self):
        args = dict(source="inbox/test.gltf", buffers=["inbox/buffer.bin"])
        doc = dict(asset=dict(version="2.0"), buffers=[dict(uri="buffer.bin")],
                   images=[dict(uri="file:///unrelated")])
        src = self.home/args["source"]
        plugin.save(src, doc)
        buf = self.inbox/"buffer.bin"
        buf.write_bytes(b"first")
        expected = {args["buffers"][0]:link.sha256(buf)}
        with link.capture_inputs(self.job, args, expected, plugin.source):
            buf.write_bytes(b"replaced")
            original = asset.validate("motion_asset_inspect", args)
            payload = plugin.read(gltf.stage(original, self.job, args, plugin.source))
            self.assertEqual((self.job/payload["buffers"][0]["uri"]).read_bytes(), b"first")
            self.assertNotIn("unrelated", str(payload))
        with self.assertRaisesRegex(ValueError, "changed"):
            link.verify_inputs(args, expected, plugin.source)
        doc["buffers"][0]["uri"] = "./buffer.bin"
        plugin.save(src, doc)
        self.assertEqual(plugin.read(gltf.stage(src, self.job, args, plugin.source))["buffers"][0]["uri"], "buffer-0.bin")
        for uri in ("./../buffer.bin", ".//buffer.bin", "../buffer.bin", "buffer.bin", "https://localhost/sample.bin", "%2e%2e/secret.bin", "C:/file.bin"):
            doc["buffers"][0]["uri"] = uri
            plugin.save(src, doc)
            with self.assertRaises(ValueError):
                gltf.stage(src, self.job, dict(source=args["source"]), plugin.source)

    def test_malformed_glTF_is_named(self):
        src = self.inbox/"bad.gltf"
        for text, reason in (("{", "Damaged"), ("[" * 200000, "Damaged"), ('{"asset":{"version":"2.0"},"x":NaN}', "Damaged"),
                             ('{"asset":[]}', "glTF 2.0"), ('{"asset":{"version":"2.0"},"images":["a"]}', "images"),
                             ('{"asset":{"version":"2.0"},"buffers":{"a":1}}', "buffers")):
            src.write_text(text, "utf8")
            with self.subTest(text=text[:40]), self.assertRaisesRegex(ValueError, reason):
                gltf.stage(src, self.job, dict(source="inbox/bad.gltf"), plugin.source)

    def test_reader_gets_a_bvh_without_byte_order_mark_and_can_be_cancelled(self):
        seen = []

        def run(command, *, cwd, progress, **options):
            request = plugin.read(cwd/"request.json")
            seen.append(Path(request["source"]).read_bytes())
            progress.check_cancel()
        for raw in (b"\xef\xbb\xbfHIERARCHY", b"HIERARCHY"):
            path = self.inbox/"a.bvh"
            path.write_bytes(raw)
            progress = engine.JobProgress(self.job)
            (self.job/"cancel").touch()
            with patch("motion_child.run", run), self.assertRaises(InterruptedError):
                asset._blender(self.job, path, {}, True, progress)
            self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(seen, [b"HIERARCHY"]*2)

    @unittest.skipUnless(os.getenv("RUYI_TEST_BLENDER") == "1", "Set RUYI_TEST_BLENDER=1 for real files")
    def test_real_reader_names_what_another_action_leaves_and_takes_a_marked_bvh(self):
        here, folder = Path(__file__).resolve().parent, self.job/"files"
        python = [sys.executable, "-I", "-B", "-X", "utf8"]
        subprocess.run([*python, here/"verify_asset_blender.py", "--generate", folder], check=True, timeout=180,
                       stdout=subprocess.DEVNULL)
        # Only the Action that is active in the file turns the armature object.
        subprocess.run([*python, "-c", "import bpy, sys; bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); "
                        "rig = bpy.data.objects['Actor']; rig.rotation_mode = 'XYZ'; act = bpy.data.actions['Lower']; "
                        "rig.animation_data.action = act; rig.animation_data.action_slot = act.slots[0]; "
                        "rig.rotation_euler = (0, 0, 3.14159); rig.keyframe_insert('rotation_euler', frame=1); "
                        "bpy.ops.wm.save_mainfile()", folder/"fixture.blend"], check=True, timeout=180, stdout=subprocess.DEVNULL)

        def read(name, **args):
            return asset._blender(self.job, folder/name, args, False)
        told = [w for w in read("fixture.blend", action="Raise")["warnings"] if "previously active" in w]
        self.assertEqual(len(told), 1)
        self.assertIn("rotation_euler of the previously active Action Lower", told[0])
        self.assertNotIn("location", told[0])
        self.assertFalse(any("previously active" in w for w in read("fixture.blend", action="Lower")["warnings"]))
        marked = folder/"marked.bvh"
        marked.write_bytes(b"\xef\xbb\xbf"+(folder/"fixture.bvh").read_bytes())
        self.assertEqual(read("marked.bvh", bvhUp="Z")["frames"], read("fixture.bvh", bvhUp="Z")["frames"])
        # For a crooked rest pose every Action of the file is looked through, each as the clip that it is.
        found = asset._blender(self.job, folder/"fixture.blend", dict(armature="Actor"), False, poses=True)
        self.assertEqual({row["clip"] for row in found["posesAt"]}, {"Raise", "Lower"})
        self.assertEqual({len(row) for row in found["poses"]}, {len(found["names"])})
        k = found["posesAt"].index(dict(frame=2, clip="Raise"))
        np.testing.assert_allclose(found["poses"][k], read("fixture.blend", action="Raise")["frames"][2], atol=1e-6)

    def test_a_damaged_grant_does_not_hide_the_others(self):
        access.grant("ue", "good", dict(asset="/Game/Walk", files=dict(asset=dict(sha256="a"*64))))
        for alias, text in (("cut", '{"asset": "/Ga'), ("empty", "{}"), ("list", "[]")):
            access.entry("ue", alias).write_text(text, "utf8")
        rows = {row["alias"]: row for row in plugin.call("kimodo_info", {})["assetSequences"]}
        self.assertEqual(rows["good"]["sha256"], "a"*64)
        self.assertNotIn("invalid", rows["good"])
        for alias in ("cut", "empty", "list"):
            self.assertTrue(rows[alias]["invalid"])
            self.assertNotIn("sha256", rows[alias])

    def test_grants_appear_complete_or_not_at_all(self):
        with patch.object(access.os, "rename", side_effect=OSError("disk")), self.assertRaises(OSError):
            access.grant("ue", "walk", dict(asset="a"))
        self.assertEqual(list(access.GRANTS.iterdir()), [])
        access.grant("ue", "walk", dict(asset="a"))
        with self.assertRaises(FileExistsError):
            access.grant("ue", "walk", dict(asset="b"))
        self.assertEqual(access.read(access.entry("ue", "walk")), dict(asset="a"))
        self.assertEqual(len(list(access.GRANTS.iterdir())), 1)

    def test_ue_read_passes_on_what_the_project_logged(self):
        record = dict(editor="e", project="p", asset="/Game/Walk", mesh=None)

        def invoke(editor, project, *, outputs, progress, **options):
            plugin.save(outputs[0], self.data)
            return [dict(asset="/Game/Walk", warnings=["The project logged errors"])]
        with patch.object(asset, "validate", return_value=record), patch("motion_asset_ue.invoke", invoke):
            result = asset.execute(self.job, "motion_asset_ue", dict(alias="walk", assetSha256="a"*64), lambda s: None)
        self.assertEqual(result["warnings"], ["The project logged errors"])

    def test_grant_pins_blend_and_ue_inputs(self):
        path = self.inbox/"source.blend"
        path.write_bytes(b"original")
        with self.assertRaisesRegex(ValueError, "grant"):
            access.check_blend(path)
        access.trust_blend(path)
        access.check_blend(path)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "grant"):
            access.check_blend(path)
        editor, project = self.home/"UnrealEditor-Cmd.exe", self.home/"Test.uproject"
        content = self.home/"Content"
        content.mkdir()
        anim = content/"Walk.uasset"
        for f in (anim, editor, project):
            f.write_bytes(b"synthetic")
        access.bind_ue("walk", editor, project, "/Game/Walk")
        record, = plugin.info()["assetSequences"]
        self.assertNotIn(str(editor), str(record))
        args = dict(alias="walk", assetSha256=record["sha256"])
        asset.validate("motion_asset_ue", args)
        with self.assertRaises(ValidationError):
            plugin.call("motion_asset_ue", dict(args, editor=str(editor)))
        anim.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            asset.validate("motion_asset_ue", args)

    def test_explicit_false_scene_is_the_default_for_non_blender_sources(self):
        path = self.home / "inbox" / "takes.fbx"
        path.write_bytes(b"stub")
        for args in [dict(source="inbox/takes.fbx", action="Raise", slot="OBActor"), dict(source=self.source)]:
            self.assertEqual(asset.validate("motion_asset_import", dict(args, scene=False)),
                             asset.validate("motion_asset_import", args))
            with self.assertRaises(ValueError):
                asset.validate("motion_asset_import", dict(args, scene=True))

    def test_a_refused_file_says_why_and_who_reads_it(self):
        (self.inbox/"hero.fbx").write_bytes(b"x")
        (self.inbox/"empty.npz").touch()
        (self.inbox/"notes.txt").write_text("x")
        for name, says in (("inbox/hero.fbx", r"hero\.fbx is a \.fbx file.*takes \.npz.*motion_asset_import"),
                           ("inbox/empty.npz", r"empty\.npz is empty"), ("inbox/notes.txt", "No tool of this engine"),
                           ("C:/clips/hero.npz", "Copy the file into the folder inbox"), ("inbox", "Copy the file into the folder inbox")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, says):
                plugin.source(name, {".npz"})
        with patch.object(plugin.Path, "stat", return_value=os.stat_result((0o100644, 0, 0, 1, 0, 0, 65*1024**2, 0, 0, 0))), \
                self.assertRaisesRegex(ValueError, "has 65 MiB.*up to 64 MiB"):
            plugin.source("inbox/hero.fbx", {".fbx"})
        with self.assertRaisesRegex(ValueError, "'game' is unknown.*grant <alias>"):
            motion_editor.inspect_project("game")

    def test_choice_of_an_action_lists_what_there_is(self):
        from motion_asset_blender import choose
        rigs = [SimpleNamespace(name="Hero")]
        actions = [dict(name=f"Clip{i}", slot="OBHero", armatures=["Hero"]) for i in range(11)]
        with patch.dict(sys.modules, bpy=SimpleNamespace()):
            with self.assertRaisesRegex(ValueError, r"No matching Action 'Walk'.*action 'Clip0'.*'Clip7'; and 3 more"):
                choose(dict(action="Walk"), rigs, actions)
            with self.assertRaisesRegex(ValueError, "Say which action: action 'Clip0'; action 'Clip1'"):
                choose({}, rigs, actions[:2])
            with self.assertRaisesRegex(ValueError, "Say which slot: slot 'A'; slot 'B'"):
                choose(dict(action="Clip0"), rigs, [dict(actions[0], slot=slot) for slot in "AB"])
            with self.assertRaisesRegex(ValueError, "There are: 'Hero'"):
                choose(dict(armature="Villain"), rigs, actions)

    def test_reject_bad_paths_and_invalid_reader_options(self):
        for args in (dict(source="../untrusted.fbx"), dict(source=self.source, scene=True),
                     dict(source=self.source, bvhForward="Y"), dict(source=self.source, action="Wrong"),
                     dict(source=self.source, buffers=["inbox/a.bin"]), dict(source=self.source, startFrame=6, endFrame=5)):
            with self.assertRaises(ValueError):
                plugin.call("motion_asset_import", args)


if __name__ == "__main__":
    unittest.main()
