"""Agent admission and output. No workers or models."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import plugin


class Admission(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.jobs = Path(folder.name)/"jobs"
        self.jobs.mkdir()
        self.enterContext(patch.object(plugin, "HOME", self.jobs.parent))

    def test_types_in_every_list(self):
        def walk(field, path):
            self.assertTrue(field.keys() & {"type", "anyOf", "enum", "oneOf", "const"}, path)
            for name, value in field.get("properties", {}).items():
                walk(value, path+"."+name)
            for name in ("items", "additionalProperties"):
                if isinstance(field.get(name), dict):
                    walk(field[name], path+"."+name)
            if "type" not in field:
                for option in field.get("anyOf", []):
                    walk(option, path)

        for tools in (plugin.TOOLS, plugin.LISTED, plugin.shorter().shown, plugin.hosted().shown):
            for tool in tools.values():
                walk(tool["inputSchema"], tool["name"])
            for key in ("objects", "obstacles"):
                schema = tools["motion_plan"]["inputSchema"]["properties"][key]
                self.assertEqual((schema["type"], schema["items"]["type"]), ("array", "object"))

    def test_text_plan(self):
        reply = plugin.call("motion_plan", dict(poses=[dict(frame=0, support='[]')], objects='[]', obstacles='[]'))
        for name in ("objects", "obstacles", "poses[0].support"):
            self.assertIn(name, " ".join(reply["readAs"]))
        self.assertIn("from text", " ".join(reply["readAs"]))

    def test_text_nested_and_ordinary_strings(self):
        with patch.object(plugin, "submit", return_value=dict(state="running")) as submit:
            reply = plugin.call("motion_keyframe", dict(poses=json.dumps([dict(frame=0, name="[]", leftHand='{"position":"[0,1,0]"}')]), frames=30))
            row = submit.call_args.args[1]["poses"][0]
            self.assertEqual(row["leftHand"]["position"], [0, 1, 0])
            self.assertEqual(row["name"], "[]")
            self.assertIn("poses[0].leftHand.position", str(reply["readAs"]))
        self.assertIn("readAs", plugin.call("motion_guide", dict(topics='["kits"]')))

    def test_unique_ambiguous_and_misspelled(self):
        ident = "abc123"+"0"*26
        (self.jobs/ident).mkdir()
        answer = plugin.call("kimodo_status", dict(job="abc123"))
        self.assertEqual((answer["id"], answer["shortId"]), (ident, "abc123"))
        (self.jobs/("abc123"+"f"*26)).mkdir()
        for value in ("abc123", "abc12", "abc12g"):
            with self.assertRaisesRegex(ValueError, "abc1230.*abc123f"):
                plugin.call("kimodo_cancel", dict(id=value))
        self.assertFalse(list(self.jobs.glob("*/cancel")))
        self.assertEqual(plugin.call("kimodo_status", dict(id=ident))["shortId"], "abc1230")

    def test_path_and_pin(self):
        ident = "decade"+"e"*26
        (self.jobs/ident).mkdir()
        source = "jobs/decade/02/motion.npz"
        with patch.object(plugin, "submit", return_value=dict(state="running")) as submit:
            plugin.call("motion_compose", dict(clips=[dict(source=source)], expectedSources={source: "d"*64}))
            _, args, expected = submit.call_args.args[:3]
            full = source.replace("decade", ident)
            self.assertEqual(args["clips"][0]["source"], full)
            self.assertEqual(expected, {full: "d"*64})

    def test_borrowed_shapes_and_other_tools(self):
        poses = [dict(frame=0, support=[], leftHand=dict(position="[0, 1, 0]"))]
        self.assertIn("poses[0].leftHand.position", str(plugin.call("motion_plan", dict(poses=poses)).get("readAs")))
        with patch.object(plugin, "submit", return_value=dict(state="running")) as submit:
            result = plugin.call("motion_compose", dict(clips='[{"source":"inbox/take.npz"}]', expectedSources="{}"))
            self.assertEqual(submit.call_args.args[1]["clips"], [dict(source="inbox/take.npz")])
            self.assertIn("expectedSources", str(result["readAs"]))

    def test_surface_evidence_and_short_limit(self):
        import motion_summary
        rows = [dict(part="left-hand", surface="table", startFrame=i*30, endFrame=i*30+30,
                     withinToleranceFrames=15) for i in range(40)]
        text = motion_summary.describe(dict(surfaceChecks=dict(checks=rows)), 30, [0, 0, 0], [-1, 0, 1], 0, [], [])
        text = " ".join(text)
        self.assertIn("45 degrees to the right", text)
        self.assertIn("left hand touched the table for 0.5 s", text)
        self.assertLessEqual(len(text.split()), motion_summary.WORDS)

    def test_nested_faults_across_checks(self):
        surface = dict(part="left-hand", surface="missing", startFrame=0, endFrame=10)
        args = dict(poses=[dict(frame=0), dict(frame=9)], surfaceChecks=[surface, surface],
                    taskChecks=dict(places=[dict(object="ball", position=[0, 1, 0], frame=i) for i in (20, 30)]))
        with self.assertRaises(ValueError) as caught:
            plugin.motion_keys.validate(args)
        for name in ("surfaceChecks[0]", "surfaceChecks[1]", "taskChecks.places[0]", "taskChecks.places[1]"):
            self.assertIn(name, str(caught.exception))

    def test_id_in_submissions_and_pinned_paths(self):
        ident = "dba987"+"e"*26
        (self.jobs/ident).mkdir()
        jobs = plugin.motion_inputs.Jobs(self.jobs)
        for key in ("samePersonAs", "verifyOnlyId"):
            self.assertEqual(jobs.expand({key: ident[:6]}, []), {key: ident})
        path = "jobs/"+ident+"/motion.npz"
        short = path.replace(ident, ident[:6])
        for key in ("previous", "next", "approved", "source"):
            self.assertEqual(jobs.expand({key: short}, []), {key: path})
        with self.assertRaisesRegex(ValueError, "duplicate source"):
            plugin.call("kimodo_review", dict(source=short, expectedSources={short: "a"*64, path: "b"*64}))

    def test_named_retry(self):
        key = "key-pickup-draft1"
        with patch.object(plugin, "submit", return_value=dict(state="running")) as submit:
            plugin.call("motion_keyframe", dict(poses=[dict(frame=0)], frames=30, idempotencyKey=key))
            self.assertEqual(submit.call_args.args[3], self.jobs/plugin.job_id(key))

    def test_all_schema_faults(self):
        with self.assertRaises(ValueError) as caught:
            plugin.call("motion_keyframe", dict(poses=[dict(frame=-2, wrong=1), dict(frame=-5)], frames=-2))
        for field in ("poses[0].frame", "wrong", "poses[1].frame", "frames"):
            self.assertIn(field, str(caught.exception))

    def test_mixed_refusal_in_the_short_client(self):
        arms = dict(position=[0, 1, 0], thumb=[0, 0, 1], wristDegrees=1)
        poses = [dict(frame=0, wrong=1), dict(frame=10, leftHand=arms), dict(frame=25, rightHand=arms)]
        with self.assertRaises(ValueError) as caught:
            plugin.call("motion_keyframe", dict(poses=poses))
        text = plugin.shorter().refused("motion_keyframe", caught.exception)
        for phrase in ("wrong", "poses[1].leftHand", "poses[2].rightHand"):
            self.assertIn(phrase, text)

    def test_all_contradictions(self):
        hand = dict(position=[0, 1, 0], palm=[0, 0, 1], wristDegrees=1)
        with self.assertRaises(ValueError) as caught:
            plugin.motion_keys.validate(dict(poses=[dict(frame=0, leftHand=hand), dict(frame=10, rightHand=hand)]))
        for field in ("poses[0].leftHand", "poses[1].rightHand"):
            self.assertIn(field, str(caught.exception))

    def test_verdict(self):
        ident = "abcdef"+"a"*26
        (self.jobs/ident).mkdir()
        keys = dict(passed=True, task=dict(declaredPassed=True))
        status = dict(id=ident, state="done", result=dict(keys=keys), rlink=dict(operation="motion_keyframe"))
        with patch.object(plugin, "dispatch", return_value=status):
            answer = plugin.call("kimodo_status", dict(id=ident))
            self.assertEqual(next(iter(answer)), "verdict")
            # What was checked, and that it is not the request. Of 25 first takes that passed, 6 were something else.
            for words in ("The body is sound", ident, "Not checked: whether this is what was asked", "Compare the lines"):
                self.assertIn(words, answer["verdict"])
            self.assertNotIn("balance", answer["verdict"])
            keys["interaction"] = dict(scores=dict(support=100), worst=[dict(text="The torso stays stiff for 0.9 s.", fix="Let the trunk take part.")])
            answer = plugin.call("kimodo_status", dict(id=ident))
            self.assertIn("balance", answer["verdict"])
            self.assertEqual(answer["advice"], "Not needed if the lines fit: The torso stays stiff for 0.9 s. Let the trunk take part.")
            keys["task"]["declaredPassed"] = False
            self.assertNotIn("verdict", plugin.call("kimodo_status", dict(id=ident)))
            keys.update(draft=True, task={})
            self.assertNotIn("verdict", plugin.call("kimodo_status", dict(id=ident)))

    def test_book_on_one_thigh(self):
        import motion_summary
        import numpy as np
        from motion_solids import Solid
        book = Solid(dict(name="cover", boxMin=[-.1, .6, 0], boxMax=[.1, .64, .3]))
        points = [np.array([[.08, .599, .2]]), np.array([[-.16, .6, .2]])]
        gaps = motion_summary.thigh_gaps(book, np.eye(3), np.zeros(3), points)
        words = motion_summary.ending("book", [0, .62, .15], [], gaps)
        self.assertIn("on the left thigh", words)
        self.assertIn("6 cm from the right thigh", words)
        self.assertIn("both thighs", motion_summary.ending("book", [0, .62, .15], [], [0., .001]))
        self.assertNotIn("thigh", motion_summary.ending("book", [0, .62, .15], ["desk"], []))

    def test_measured_only(self):
        import motion_summary
        import math
        yaw = math.radians(-35)
        keys = dict(contacts=[dict(joint="right-hand", object="drawer", passed=True, startFrame=10, endFrame=55),
                              dict(joint="left-hand", object="key", passed=False, startFrame=0, endFrame=30)])
        keys["task"] = dict(checks=dict(places=[dict(object="cup", frame=40, passed=True)], touches=[dict(joint="left-hand", object="key", passed=False)]))
        lines = motion_summary.describe(keys, 30, [0, 1, 0], [1.9*math.sin(yaw), 1, 1.9*math.cos(yaw)], -35, ["right", "left"], [])
        words = " ".join(lines)
        for phrase in ("1.9 m straight ahead", "35 degrees to the right", "right hand", "drawer", "1.5 s", "frames 10 to 54", "right, left",
                       "Of your taskChecks 1 of 2 held. Missed: touches left-hand on key."):
            self.assertIn(phrase, words)
        self.assertNotIn("The left hand tracked", words)
        self.assertLessEqual(len(motion_summary.describe(keys, 30, None, None, 0, [], ["The cup ends at home."]*200)), motion_summary.WORDS//5)

    def told(self, **args):
        """The lines of a take that is solved here."""
        import engine
        import motion_keys
        job = self.jobs/("c"*32)
        shutil.rmtree(job, ignore_errors=True)
        job.mkdir()
        with patch.object(engine, "HOME", self.jobs.parent):
            return motion_keys.keyframe(job, motion_keys.prepared(args), lambda stage: None)["measured"]

    def test_what_nobody_wrote_is_told_first(self):
        hands = {side+"Hand": dict(position=[x, .25, .42]) for side, x in (("left", .15), ("right", -.15))}
        low = dict(frame=30, way="squat", **hands)
        own, *_ = self.told(poses=[dict(frame=0), low, dict(frame=45, **hands), dict(frame=80)], frames=81)
        self.assertRegex(own, r"^You left the trunk to me: the back is bent \d\d degrees forward and the knees \d+ from frame \d+ to \d+\.$")
        said, *_ = self.told(poses=[dict(frame=0), dict(frame=30, pelvis=dict(position=[0, .8, -.1], pitchDegrees=35), spine=dict(leanDegrees=30)), dict(frame=80)], frames=81)
        self.assertRegex(said, r"^The back is bent \d\d degrees forward")

    def test_the_end_and_the_seat_are_measured(self):
        stand = dict(pelvis=dict(position=[0, 1., 0]), spine=dict(leanDegrees=0))
        lines = self.told(poses=[dict(frame=0, **stand), dict(frame=20, head=dict(yawDegrees=20)), dict(frame=40, **stand)], frames=41, alive=0)
        self.assertRegex(" ".join(lines), r"The last pose is (the first again|[\d.]+ cm away from the first \([a-z ]+\), hips [\d.]+ cm, although both are written alike)\.")
        seat = dict(pelvis=dict(position=[0, .52, 0]), support=["pelvis@stool", "left-foot@ground", "right-foot@ground"],
                    leftFoot=dict(position=[.12, 0, .42]), rightFoot=dict(position=[-.12, 0, .42]))
        lines = self.told(poses=[dict(frame=0, **seat), dict(frame=30, **seat)], frames=31,
                          obstacles=[dict(name="stool", kind="seat", boxMin=[-.2, 0, -.25], boxMax=[.2, .45, .2])])
        self.assertRegex(" ".join(lines), r"They sit on the stool, 0\.45 m high, and sink \d+\.\d cm into it\.")
