"""Asset job boundaries, hand-off to editors, discovery and real sampled skeleton imports."""
import copy
import json
from pathlib import Path
import tempfile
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
        for uri in ("../buffer.bin", "buffer.bin", "https://localhost/sample.bin", "%2e%2e/secret.bin", "C:/file.bin"):
            doc["buffers"][0]["uri"] = uri
            plugin.save(src, doc)
            with self.assertRaises(ValueError):
                gltf.stage(src, self.job, dict(source=args["source"]), plugin.source)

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

    def test_reject_bad_paths_and_invalid_reader_options(self):
        for args in (dict(source="../untrusted.fbx"), dict(source=self.source, scene=True),
                     dict(source=self.source, bvhForward="Y"), dict(source=self.source, action="Wrong"),
                     dict(source=self.source, buffers=["inbox/a.bin"]), dict(source=self.source, startFrame=6, endFrame=5)):
            with self.assertRaises(ValueError):
                plugin.call("motion_asset_import", args)


if __name__ == "__main__":
    unittest.main()
