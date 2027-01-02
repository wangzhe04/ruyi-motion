"""Offline HyperLink contract tests. Run using the Motion Engine runtime."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import engine
import motion_hyperlink as rlink
import motion_rules
import plugin


def _parts(node, name):
    """Every property of this name, however deep."""
    if isinstance(node, dict):
        if isinstance(node.get(name), dict):
            yield node[name]
        for value in node.values():
            yield from _parts(value, name)
    elif isinstance(node, list):
        for value in node:
            yield from _parts(value, name)


class HyperLinkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for sub in ("jobs", "inbox", "motions"):
            (self.root / sub).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.root))
        self.clip = self.root / "inbox/a.npz"
        np.savez(self.clip, local_rot_mats=np.tile(np.eye(3), (16, 77, 1, 1)),
                 root_positions=np.tile([0., 1., 0.], (16, 1)))
        self.options = dict(idempotencyKey="e"*32, clips=[dict(source="inbox/a.npz")]*2,
                            expectedSources={"inbox/a.npz": rlink.sha256(self.clip)},
                            blender=False, blendFrames=4, expectedFrames=28)
        self.key = hashlib.sha256(("ruyi.hyperlink.v1/motion/" + "e"*32).encode()).hexdigest()[:32]
        self.job = self.root / "jobs" / self.key

    def submit(self):
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())):
            return plugin.call("motion_compose", self.options)

    def test_submit_race_and_conflict(self):
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())) as spawn:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: plugin.call("motion_compose", self.options), range(4)))
            self.assertEqual({item["id"] for item in results}, {self.key})
            self.assertEqual(spawn.call_count, 1)
            with self.assertRaisesRegex(ValueError, "conflict"):
                plugin.call("motion_compose", dict(self.options, expectedFrames=29))
            with self.assertRaisesRegex(ValueError, "conflict"):
                plugin.call("kimodo_review", dict(idempotencyKey="e"*32, source="inbox/a.npz"))
            self.assertEqual(spawn.call_count, 1)

    def test_the_same_words_are_the_same_request_in_a_newer_engine(self):
        """A later version may write other defaults into a request. Its caller has not changed anything."""
        pose = dict(frame=0, name="stands", support=["left-foot@ground", "right-foot@ground"])
        args = dict(idempotencyKey="e"*32, poses=[pose, dict(pose, frame=20)])
        import motion_keys
        with patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())) as spawn:
            plugin.call("motion_keyframe", args)
            stored = plugin.read(self.job / "request.json")
            self.assertEqual(stored["args"]["layers"], dict(alive=.6))
            other = lambda given: dict(given, layers=dict(alive=.3), face=False)  # noqa: E731
            with patch.object(motion_keys, "prepared", other):
                self.assertEqual(plugin.call("motion_keyframe", args)["id"], self.key)
                with self.assertRaisesRegex(ValueError, "conflict"):
                    plugin.call("motion_keyframe", dict(args, frames=30))
            # The published engine stored the words themselves and no digest.
            old = dict(name="motion_keyframe", args={k: v for k, v in args.items() if k != "idempotencyKey"}, expectedSources={})
            plugin.save(self.job / "request.json", old)
            self.assertEqual(plugin.call("motion_keyframe", args)["id"], self.key)
            with self.assertRaisesRegex(ValueError, "conflict"):
                plugin.call("motion_keyframe", dict(args, frames=30))
            self.assertEqual(spawn.call_count, 1)

    def test_every_operation_is_in_the_published_schema(self):
        schema = json.loads((Path(plugin.__file__).resolve().parents[1] / "docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))
        motion = next(row for row in schema["oneOf"] if row["properties"]["profile"].get("const") == "motion")
        self.assertEqual(set(motion["properties"]["operation"]["enum"]), set(rlink.SUBMIT))
        masters = {"kimodo_generate", "kimodo_convert", "motion_asset_import", "motion_compose", "motion_loop", "motion_keyframe", "motion_scene", "motion_perform", "motion_fit", "motion_follow"}
        found = [row["enum"] for row in _parts(schema, "operation") if "enum" in row]
        self.assertEqual({tuple(sorted(row)) for row in found}, {tuple(sorted(rlink.SUBMIT)), tuple(sorted(masters))})

    def test_admission_failures(self):
        with patch.object(plugin.subprocess, "Popen", side_effect=OSError("cannot launch")) as spawn:
            with self.assertRaisesRegex(OSError, "launch"):
                plugin.call("motion_compose", self.options)
            self.assertEqual(plugin.call("motion_compose", self.options)["state"], "failed")
            self.assertEqual(spawn.call_count, 1)
            (self.job / "status.json").unlink()
            with self.assertRaisesRegex(ValueError, "unknown"):
                plugin.call("motion_compose", self.options)
            self.assertEqual(spawn.call_count, 1)

    def test_bind_only_referenced_inputs(self):
        for path, error in (("inbox/a.npz", "version"), ("inbox/b.npz", "undeclared")):
            with self.assertRaisesRegex(ValueError, error):
                plugin.call("motion_compose", dict(self.options, expectedSources={path: "a"*64}))
        self.assertFalse(self.job.exists())

    def test_input_replaced_in_queue(self):
        self.submit()
        self.clip.write_bytes(b"changed")
        with redirect_stderr(io.StringIO()):
            engine.work(self.job)
        status = plugin.call("kimodo_status", dict(id=self.key))
        self.assertEqual(status["state"], "failed")
        self.assertIn("version changed", status["error"])
        self.assertEqual(rlink.snapshots, {})
        self.assertFalse((self.job / "motion.npz").exists())

    def test_snapshot_is_immutable(self):
        self.submit()
        original = self.clip.read_bytes()
        with rlink.capture_inputs(self.job, self.options, self.options["expectedSources"], plugin.source):
            self.clip.write_bytes(b"other")
            local = plugin.source("inbox/a.npz", {".npz"})
            self.assertEqual(local.read_bytes(), original)
        self.assertFalse(local.exists())

    def test_duration_guard(self):
        self.options["expectedFrames"] = 27
        self.submit()
        with redirect_stderr(io.StringIO()):
            engine.work(self.job)
        status = plugin.call("kimodo_status", dict(id=self.key))
        self.assertIn("Expected 27 frames", status["error"])
        self.assertFalse((self.job / "motion.npz").exists())

    def test_interrupted_admission_is_not_perpetually_running(self):
        self.submit()
        (self.job / "process.json").unlink()
        for stage in ("loading", "publishing"):
            path = self.job / "status.json"
            plugin.save(path, dict(id=self.key, state="running", stage=stage))
            os.utime(path, (1000, 1000))
            with self.assertRaisesRegex(ValueError, "unknown"):
                plugin.call("kimodo_status", dict(id=self.key))

    def test_delivery_metadata_changes_are_detected(self):
        self.submit()
        engine.work(self.job)
        path = self.job / "status.json"
        original = path.read_bytes()
        for mutate in (lambda s: s["rlink"]["artifacts"][0].update(frames=999, joints=34),
                       lambda s: s.update(files=[], rlink={**s["rlink"], "artifacts": []}),
                       lambda s: s.pop("rlink"),
                       lambda s: s["result"].update(frames=999)):
            changed = json.loads(original)
            mutate(changed)
            plugin.save(path, changed)
            self.assertEqual(self.submit()["code"], "motion.artifact_changed")
        path.write_bytes(original)
        (self.job / "delivery.json").unlink()
        self.assertEqual(self.submit()["code"], "motion.artifact_changed")

    def test_result_and_external_change(self):
        self.submit()
        engine.work(self.job)
        status = plugin.call("kimodo_status", dict(id=self.key))
        self.assertEqual(status["state"], "done", status.get("error"))
        manifest = status["rlink"]
        self.assertEqual(manifest["sourceHashes"], self.options["expectedSources"])
        self.assertEqual([x["path"] for x in manifest["artifacts"]], status["files"])
        primary = next(x for x in manifest["artifacts"] if x["role"] == "master")
        self.assertEqual((primary["joints"], primary["frames"], primary["fps"]), (77, 28, 30))
        seam = manifest["seams"][0]
        self.assertEqual((seam["startFrame"], seam["endExclusive"]), (12, 16))
        spans = manifest["timeline"]["ranges"]
        self.assertEqual([(x["startFrame"], x["endExclusive"]) for x in spans], [(0, 16), (12, 28)])
        self.assertEqual(seam["maxRootStepMetres"], 0.)
        self.assertEqual({x["name"]: x["status"] for x in manifest["checks"]},
                         dict(artifact_integrity="passed", seam_sliding="passed",
                              ue_asset_reload="not_verified"))
        self.assertEqual(self.submit(), status)
        stale = self.root / primary["path"]
        stale.write_bytes(b"x" * primary["bytes"])
        self.assertEqual(self.submit()["code"], "motion.artifact_changed")
        stale.unlink()
        self.assertEqual(self.submit()["code"], "motion.artifact_changed")

    def test_inherit_estimated_lineage_only_for_matching_bytes(self):
        parent = self.root / "jobs" / ("b"*32)
        parent.mkdir()
        clip = parent / "motion.npz"
        clip.write_bytes(self.clip.read_bytes())
        name = clip.relative_to(self.root).as_posix()
        item = dict(path=name, sha256=rlink.sha256(clip), fidelity="contains_estimated_pose")
        result = dict(state="done", id=parent.name, rlink=dict(schema=rlink.SCHEMA, artifacts=[item]))
        plugin.save(parent / "status.json", result)
        plugin.save(parent / "delivery.json", dict(sha256=rlink.delivery_digest(result)))
        self.assertEqual(rlink.source_fidelity(self.root, name, "c"*64), "untracked")
        self.options["clips"] = [dict(source=name), dict(source="inbox/a.npz")]
        self.submit()
        engine.work(self.job)
        status = plugin.call("kimodo_status", dict(id=self.key))
        primary = next(x for x in status["rlink"]["artifacts"] if x["role"] == "master")
        self.assertEqual(primary["fidelity"], "contains_estimated_pose")

    def test_proxy_and_amass_are_not_masters(self):
        self.assertEqual(rlink.kind("motion.json", {}), ("motion.proxy", "proxy"))
        self.assertEqual(rlink.kind("motion.npz", dict(to="amass")), ("motion.export", "export"))
        self.assertEqual(rlink.kind("motion_amass.npz", {}), ("motion.export", "export"))
        self.assertEqual(rlink.kind("animation.blend", {})[1], "proxy")

    def test_legacy_job(self):
        self.job.mkdir()
        old = dict(id=self.key, state="done", files=["jobs/old/motion.npz"])
        plugin.save(self.job / "status.json", old)
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.key)), dict(old, shortId=self.key[:6]))

    def test_protocol_negotiation(self):
        for version in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"):
            requests = [dict(id=1, method="initialize", params=dict(protocolVersion=version)),
                        dict(id=2, method="tools/call", params=dict(name="kimodo_info"))]
            messages = b"".join(json.dumps(x).encode() + b"\n" for x in requests)
            with patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(messages))), \
                    redirect_stdout(io.StringIO()) as out:
                plugin.serve()
            result = json.loads(out.getvalue().splitlines()[1])["result"]
            text = json.loads(result["content"][0]["text"])
            self.assertEqual(text["rlink"]["schema"], "ruyi.hyperlink.v1")
            if version >= "2025-06-18":
                self.assertEqual(result["structuredContent"], text)
            else:
                self.assertNotIn("structuredContent", result)


class ApprovedRequestTests(unittest.TestCase):
    """The digest of a request: a host shows it to a person, sends it along, and finds it again in the receipt."""
    setUp, submit = HyperLinkTests.setUp, HyperLinkTests.submit

    def ask(self, options, *said, name="motion_compose", version="2025-11-25"):
        """What a host gets for this submission. said is what it sends as the approval."""
        params = dict(name=name, arguments=options, **({"_meta": {plugin.JOB: said[0], "progressToken": 7}} if said else {}))
        lines = b"".join(json.dumps(dict(id=i, method=method, params=row)).encode()+b"\n" for i, (method, row) in enumerate((
            ("initialize", dict(protocolVersion=version)), ("tools/call", params))))
        with patch.object(plugin.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(lines))), redirect_stdout(io.StringIO()) as out, \
                patch.object(plugin.subprocess, "Popen", return_value=SimpleNamespace(pid=os.getpid())) as self.spawn:
            plugin.serve()
        return json.loads(out.getvalue().splitlines()[1])["result"]

    def test_the_digest_tells_requests_apart_and_not_ways_of_writing(self):
        digest = lambda name="motion_compose", **args: rlink.request_digest(name, args)  # noqa: E731
        self.assertRegex(digest(), "^[a-f0-9]{64}$")
        plain = dict(blendFrames=4, clips=[dict(source="inbox/a.npz", speed=1.5)], text="step")
        same = (dict(plain, blendFrames=4.0), dict(reversed(plain.items())), dict(plain, idempotencyKey="e"*32, priority="background"), dict(plain, expectedSources={}))
        self.assertEqual({digest(**row) for row in (plain, *same)}, {digest(**plain)})
        other = (dict(plain, blendFrames=5), dict(plain, blendFrames="4"), dict(plain, blendFrames=True), dict(plain, blendFrames=None), dict(plain, text="Step"), dict(plain, clips=plain["clips"]*2),
                 dict(plain, expectedSources={"inbox/a.npz": "a"*64}), dict(plain, clips=[dict(source="inbox/a.npz", speed=1.5000000000000002)]), dict(plain, unreal=False))
        self.assertEqual(len({digest(**row) for row in (plain, *other)}), 1+len(other))
        self.assertNotEqual(digest(**plain), digest("motion_loop", **plain))
        self.assertEqual(digest(a=-0.0), digest(a=0))
        self.assertNotEqual(digest(a=1), digest(a=True))
        self.assertEqual(digest(a=2**60), digest(a=float(2**60)))
        self.assertEqual(len({digest(a=n) for n in (2**53, 2**53+1, 2**53+2, 10**400)}), 4)
        # A number is no text that looks like its digits.
        self.assertEqual(len({digest(a=a) for a in (3, "@4008000000000000", "@@4008000000000000", 4008000000000000)}), 4)
        self.assertRegex(digest(text="half of an emoji \ud83d"), "^[a-f0-9]{64}$")
        with self.assertRaisesRegex(ValueError, "infinite"):
            digest(a=float("nan"))

    def test_the_digest_goes_by_the_rules(self):
        args, film = dict(source="inbox/a.npz"), dict(motion_rules.TABLE, film=dict(motion_rules.TABLE["film"], version=motion_rules.TABLE["film"]["version"]+1))
        now = {name: rlink.request_digest(name, args) for name in ("motion_analyze", "motion_follow")}
        with patch.object(motion_rules, "NOW", motion_rules.NOW+1):
            self.assertTrue(all(rlink.request_digest(name, args) != was for name, was in now.items()))
        with patch.object(motion_rules, "TABLE", film):
            self.assertEqual(rlink.request_digest("motion_analyze", args), now["motion_analyze"])
            self.assertNotEqual(rlink.request_digest("motion_follow", args), now["motion_follow"])

    def test_an_approved_request_is_bound_to_its_job_and_its_receipt(self):
        good = rlink.request_digest("motion_compose", self.options)
        self.assertEqual(self.ask(self.options, dict(request=good, more="of a later host"))["structuredContent"]["state"], "running")
        self.assertEqual(plugin.read(self.job/"request.json")["request"], good)
        engine.work(self.job)
        status = plugin.call("kimodo_status", dict(id=self.key))
        self.assertEqual((status["state"], status["rlink"]["request"], status["rlink"]["rules"]), ("done", good, motion_rules.NOW), status)
        masters = plugin.call("kimodo_status", dict(id=self.key, scope="masters"))["rlink"]
        self.assertEqual((masters["request"], masters["rules"]), (good, motion_rules.NOW))
        # The digest is under the seal like the rest of the receipt.
        path = self.job/"status.json"
        saved = path.read_bytes()
        plugin.save(path, dict(status, rlink=dict(status["rlink"], request="0"*64)))
        self.assertEqual(plugin.call("kimodo_status", dict(id=self.key))["code"], "motion.artifact_changed")
        path.write_bytes(saved)
        # Sent again: with the same approval, without one as an old Ruyi does, and with a wrong one.
        for said in ((dict(request=good),), ()):
            self.assertEqual(self.ask(self.options, *said)["structuredContent"], status)
        wrong = self.ask(self.options, dict(request="1"*64))
        self.assertEqual((wrong["isError"], wrong["content"][0]["text"]), (True, plugin.ANOTHER))
        # There is a job under this key, so nobody may say that nothing was executed.
        self.assertNotIn("structuredContent", wrong)
        # Other words under the key and the approval of the job stay a conflict.
        self.assertIn("conflicts", self.ask(dict(self.options, blendFrames=5), dict(request=good))["content"][0]["text"])
        self.assertEqual(self.spawn.call_count, 0)

    def test_an_update_of_the_rules_does_not_take_back_a_yes(self):
        old = rlink.request_digest("motion_compose", self.options)
        self.ask(self.options, dict(request=old))
        with patch.object(motion_rules, "NOW", motion_rules.NOW+1):
            self.assertEqual(self.ask(self.options, dict(request=old))["structuredContent"]["id"], self.key)
            self.assertEqual(self.ask(self.options)["structuredContent"]["id"], self.key)
            # What would be approved today is another request than the one that this job was made from.
            self.assertTrue(self.ask(self.options, dict(request=rlink.request_digest("motion_compose", self.options)))["isError"])
            # Where no job exists yet, the old yes does not count any more.
            later = dict(self.options, idempotencyKey="f"*32)
            self.assertEqual(self.ask(later, dict(request=old))["structuredContent"]["why"], "request_changed")
            self.assertEqual(self.spawn.call_count, 0)

    def test_a_request_that_nobody_approved_leaves_nothing_behind(self):
        good = rlink.request_digest("motion_compose", self.options)
        refused = dict(code="motion.refused", executed=False, error=plugin.CHANGED, why="request_changed")
        for change in (dict(blendFrames=5), dict(expectedSources={}), dict(unreal=False)):
            with self.subTest(change):
                answer = self.ask(dict(self.options, **change), dict(request=good))
                self.assertEqual((answer["isError"], answer["structuredContent"], answer["content"][0]["text"]), (True, refused, plugin.CHANGED))
        # Without a key there is no code, as for every refusal of such a call, but nothing is started either.
        lone = {k: v for k, v in self.options.items() if k != "idempotencyKey"}
        self.assertEqual(self.ask(lone, dict(request="0"*64))["content"][0]["text"], plugin.CHANGED)
        # An approval that cannot be read is no missing approval.
        for said in ("yes", [], {}, dict(request=None), dict(request=good.upper()), dict(request=good[:32]), dict(digest=good)):
            with self.subTest(said):
                answer = self.ask(self.options, said)
                self.assertEqual({k: answer["structuredContent"][k] for k in ("code", "executed", "why")}, {k: refused[k] for k in ("code", "executed", "why")})
        self.assertEqual((list((self.root/"jobs").iterdir()), self.spawn.call_count), ([], 0))
        # None at all is what every host before Ruyi 3.4 sends. An older protocol gets the sentence alone.
        self.assertEqual(self.ask(dict(self.options, blendFrames=5), dict(request=good), version="2025-03-26"), dict(isError=True, content=[dict(type="text", text=plugin.CHANGED)]))
        self.assertEqual(self.ask(self.options, None)["structuredContent"]["state"], "running")
        # Only a submission can be approved.
        self.assertEqual(self.ask(dict(id=self.key), dict(request="0"*64), name="kimodo_status")["structuredContent"]["state"], "running")

    def test_other_refusals_look_as_before(self):
        answer = self.ask(dict(self.options, clips=[dict(source="inbox/none.npz")], expectedSources={}))
        self.assertEqual(set(answer["structuredContent"]), {"code", "executed", "error"})

    def test_jobs_of_an_older_engine(self):
        """Their request has no digest. What the words are now is all that can be compared."""
        self.submit()
        request = plugin.read(self.job/"request.json")
        self.assertEqual(set(request), {"name", "args", "expectedSources", "asked", "request"})
        del request["request"]
        plugin.save(self.job/"request.json", request)
        good = rlink.request_digest("motion_compose", self.options)
        self.assertEqual(self.ask(self.options, dict(request=good))["structuredContent"]["id"], self.key)
        self.assertTrue(self.ask(self.options, dict(request="0"*64))["isError"])
        engine.work(self.job)
        receipt = plugin.call("kimodo_status", dict(id=self.key))["rlink"]
        self.assertNotIn("request", receipt)
        self.assertEqual(receipt["rules"], motion_rules.NOW)

    def test_the_schema_names_the_new_fields(self):
        import jsonschema
        schema = json.loads((Path(plugin.__file__).resolve().parents[1]/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))
        self.submit()
        engine.work(self.job)
        receipt = plugin.call("kimodo_status", dict(id=self.key))["rlink"]
        jsonschema.validate(receipt, schema)
        for wrong in (dict(request="yes"), dict(rules="3"), dict(rules=0)):
            with self.subTest(wrong), self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(dict(receipt, **wrong), schema)


if __name__ == "__main__":
    unittest.main()
