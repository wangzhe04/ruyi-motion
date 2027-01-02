"""Agent requests reduced to the fields that caused a retry. No workers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jsonschema import ValidationError
import numpy as np

import plugin
import motion_cast
import motion_findings
import motion_quality


class Answers(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(plugin, "HOME", self.home))
        self.submit = self.enterContext(patch.object(plugin, "submit", return_value=dict(state="running")))
        self.ident = "abc123"+"0"*26
        self.job = self.home/"jobs"/self.ident
        self.job.mkdir(parents=True)
        self.source = "jobs/"+self.ident+"/motion.npz"

    def test_loop(self):
        # Feet go backwards on a treadmill. No two velocity labels need be true.
        n = 136
        sk = SimpleNamespace(left_foot_joint_idx=[1, 2], right_foot_joint_idx=[3, 4], hip_joint_idx=[5, 6])
        xyz = np.zeros((n, 7, 3))
        xyz[:, 5, 0] = -.1
        xyz[:, 6, 0] = .1
        xyz[20:40, 1:3, 0] = np.linspace(0, .041, 20)[:, None]
        xyz[20:40, 1:3, 2] = np.linspace(.3, -.3, 20)[:, None]
        data = dict(posed_joints=xyz, root_positions=xyz[:, 0], foot_contacts=np.zeros((n, 4)),
                    local_rot_mats=np.tile(np.eye(3), (n, 7, 1, 1)))
        loop = motion_quality.cycle_evidence(data, sk, 30, "inPlace")
        for name in ("motion_loop", "motion_perform", "motion_analyze"):
            status = dict(id=self.ident, state="done", result=dict(loop=dict(after=loop) if name=="motion_loop" else loop),
                          rlink=dict(operation=name))
            with patch.object(plugin, "dispatch", return_value=status):
                result = plugin.call("kimodo_status", dict(id=self.ident))
                self.assertEqual(next(iter(result)), "verdict")
                self.assertIn("4.1 cm", result["verdict"])
                self.assertIn("0.0 degrees", result["verdict"])
                self.assertNotIn("Hand in", result["verdict"])
        xyz[:, :, 0] *= .5
        loop.update(motion_quality.cycle_evidence(data, sk, 30, "inPlace"))
        with patch.object(plugin, "dispatch", return_value=status):
            self.assertIn("Passed.", plugin.call("kimodo_status", dict(id=self.ident))["verdict"])
        xyz[-1, 5, 1] = .045
        loop.update(motion_quality.cycle_evidence(data, sk, 30, "inPlace"))
        with patch.object(plugin, "dispatch", return_value=status):
            self.assertIn("4.5 cm", plugin.call("kimodo_status", dict(id=self.ident))["verdict"])

    def test_all_scene_faults(self):
        poses = [dict(frame=i*10, way=way) for i, way in enumerate(("stand", "bend", "squat", "stand"))]
        args = dict(performers=dict(d=dict(poses=poses), b=dict(poses=[dict(frame=0, head=dict(lookAt="envelope"))])),
                    touches=[dict(who="d.right-hand", on="b.head", startFrame=i, endFrame=i+1) for i in (4, 9)])
        with self.assertRaises(ValueError) as caught:
            plugin.call("motion_scene", args)
        for field in ("pelvis", "spine", "b.poses[0].head.lookAt", "touches[0]", "touches[1]",
                      *(f"d.poses[{i}].way" for i in range(4))):
            self.assertIn(field, str(caught.exception))
        poses[0]["misspelled"] = 1
        with self.assertRaises(ValueError) as mixed:
            plugin.call("motion_scene", args)
        for field in ("misspelled", "d.poses[3].way", "b.poses[0].head.lookAt", "touches[1]"):
            self.assertIn(field, str(mixed.exception))

    def test_two_unknown_partners(self):
        args = dict(performers={key: dict(poses=[dict(frame=0)]) for key in ("a", "b")},
                    touches=[dict(who=name+".right-hand", on="b.head", startFrame=i, endFrame=i+1)
                             for i, name in enumerate(("c", "d"))])
        self.submit.side_effect = lambda name, sent, *rest: motion_cast.validate(sent)
        with self.assertRaises(ValueError) as caught:
            plugin.call("motion_scene", args)
        for field in ("touches[0].who", "touches[1].who", "touches[1] needs endFrame"):
            self.assertIn(field, str(caught.exception))

    def test_soft(self):
        import motion_readback
        from test_motion_clearance import body, SK
        # Put the feet 32 mm below the top of the requested stool. The note
        # reports total depth, even when the normal clearance test allows it.
        tracks = body(4, at=(-.34, 1.3313, 0))
        stool = dict(name="stool", kind="seat", boxMin=[-.52, 0, -.18], boxMax=[-.16, .35, .18], soft=.02)
        before = motion_readback.clearance(tracks, SK, [stool])
        rows, depths = motion_readback.clearance(tracks, SK, [stool], report_soft=True)
        self.assertEqual(rows, before)
        self.assertAlmostEqual(depths["stool"], .032, delta=.002)
        rows, depths = motion_readback.clearance(tracks, SK, [dict(stool, soft=.04)], report_soft=True)
        self.assertFalse(rows)
        self.assertAlmostEqual(depths["stool"], .032, delta=.002)
        status = dict(id=self.ident, state="done", result=dict(keys=dict(passed=True), softDepths=depths))
        with patch.object(plugin, "dispatch", return_value=status):
            reply = plugin.call("kimodo_status", dict(id=self.ident))
        self.assertEqual(reply["soft"], "He sinks 3.2 cm into the stool because you wrote soft.")
        self.assertIn("Passed", reply["verdict"])

    def test_finished_bend(self):
        import engine
        both = ["left-foot@ground", "right-foot@ground"]
        hand = dict(position=[.33, .5, .16], palm="inward", fingers="relaxed")
        right = dict(position=[-.17, .055, .21], palm="down", wristDegrees=10,
                     fingers=dict(shape="relaxed", thumb=.65, index=.65, middle=.3, ring=.2, pinky=.2))
        poses = [dict(frame=0, support=both, pelvis=dict(position=[0, 1.008, 0], pitchDegrees=0, yawDegrees=0),
                      spine=dict(leanDegrees=2), head=dict(pitchDegrees=0, yawDegrees=0), leftHand=dict(relax=True),
                      rightHand=dict(position=[-.22, .81, .12], fingers="relaxed")),
                 dict(frame=20, support=both, pelvis=dict(position=[0, .68, -.1], pitchDegrees=53),
                      spine=dict(leanDegrees=49), rightHand=right, head=dict(lookAt=[-.17, .01, .21]),
                      leftHand=hand, ease="hold")]
        plugin.call("motion_keyframe", dict(poses=poses, frames=48, flow=dict(end=True, start=True),
                                            offsets=[dict(part="head", frames=2)]))
        with patch.object(engine, "HOME", self.home):
            result = plugin.motion_keys.keyframe(self.job, self.submit.call_args.args[1], lambda stage: None)
        status = dict(id=self.ident, state="done", result=result, rlink=dict(operation="motion_keyframe"))
        note = next(row for row in motion_findings.build(status)["findings"] if row["code"] == "idle_elbow")
        self.assertEqual(note["args"]["part"], "left-elbow")
        self.assertIn("relax", note["fix"])

    def test_idle(self):
        sk = SimpleNamespace(bone_order_names=["LeftArm","LeftForeArm","LeftHand","RightArm","RightForeArm","RightHand"])
        points = np.zeros((20,6,3))
        points[17,1,1], points[18,1,1], points[16,4,1] = .14, .26, .08
        points[5,1:3,1] = [.3,.31]
        args = dict(poses=[dict(frame=17, leftHand=dict(position=[.25,.5,.18], fingers="relaxed"))],
                    objects=[dict(held=[dict(joint="left-hand", startFrame=18, endFrame=20)])])
        notes = motion_findings.idle_hands(points, sk, args, {})
        one, = notes
        self.assertEqual((one["frame"], one["part"]), (17, "left-elbow"))
        self.assertIn("14.0 cm", one["text"])
        self.assertIn("relax", one["fix"])
        args["contacts"] = [dict(joint="left-hand", startFrame=17, endFrame=18)]
        self.assertEqual(motion_findings.idle_hands(points, sk, args, {}), [])

    def test_craft(self):
        reply = plugin.call("motion_analyze", dict(source=self.source, craft=dict(types=["everyday","interaction"], cueFrame=10, keyFrame=32)))
        self.assertIn("functional", self.submit.call_args.args[1]["craft"]["types"])
        self.assertIn("functional", str(reply["readAs"]))
        plugin.call("motion_analyze", dict(source=self.source, craft=dict(cueFrame=10, effector="left-hand")))
        self.assertEqual(self.submit.call_args.args[1]["craft"]["types"], ["burst"])
        for field, value, owners in (("effector","left-hand","burst or multi"), ("cueFrame",10,"functional or burst")):
            with self.assertRaisesRegex(ValueError, owners):
                plugin.call("motion_analyze", dict(source=self.source, craft={field:value}))

    def test_pose_controls(self):
        hand = dict(position=[.207,.9,.217], palm=[-1,.26,.12], wristDegrees=-5, wristSideDegrees=0)
        head = dict(lookAt=[0,1,1], pitchDegrees=24, rollDegrees=6)
        reply = plugin.call("motion_keyframe", dict(poses=[dict(frame=0,leftHand=hand,head=head)],frames=30))
        sent = self.submit.call_args.args[1]
        plugin.motion_keys.validate(sent)
        pose = sent["poses"][0]
        self.assertEqual(pose["head"], dict(lookAt=[0,1,1],rollDegrees=6))
        self.assertEqual(pose["leftHand"], dict(position=hand["position"],palm=hand["palm"]))
        self.assertIn("wristDegrees", str(reply["readAs"]))

    def test_take(self):
        poses = [dict(frame=i, leftHand=dict(position=[0,1,.2],fingers="open")) for i in (0,108,112)]
        args = dict(frames=140, performers=dict(a=dict(poses=poses), b=dict(place=dict(position=[0,0,1]),poses=[dict(frame=0)])),
                    objects=[dict(name="envelope", origin=[0,1,.2], held=[
                        dict(joint="a.left-hand", startFrame=0,endFrame=104),
                        dict(joint="b.left-hand", startFrame=104,endFrame=140)])],
                    touches=[dict(who="b.left-hand", on="envelope", startFrame=96, endFrame=112)])
        reply = plugin.call("motion_scene", args)
        sent = self.submit.call_args.args[1]
        motion_cast.validate(sent)
        self.assertIn("touches[0]", str(reply["readAs"]))
        self.assertEqual(["position" in p["leftHand"] for p in sent["performers"]["a"]["poses"]], [True, False, True])

    def test_repeat_and_retry(self):
        key = "small-light-box-low-shelf-v1"
        reply = plugin.call("motion_compose", dict(clips=[dict(source=self.source,speed=.6,repeat=1,blendFrames=3)], idempotencyKey=key))
        self.assertEqual(self.submit.call_args.args[1]["clips"], [dict(source=self.source,speed=.6)])
        for word in ("repeat", "blendFrames", plugin.job_id(key)):
            self.assertIn(word, str(reply["readAs"]))

    def test_role(self):
        reply = plugin.call("motion_plan", dict(poses=[dict(frame=0,role="accent",support=[])]))
        self.assertIn("accent", str(reply["readAs"]))

    def test_review(self):
        (self.job/"motion.npz").touch()
        (self.job/"edit.json").write_text('{"frames":181}')
        frames = [0,20,34,50,56,64,80,96,120,140,158,185]
        reply = plugin.call("kimodo_review",dict(source=self.source.replace("motion.npz","scene.json"),
                            views=["side","left-hand","right-hand","front"],frames=frames,quick=True,problems=True))
        sent = self.submit.call_args.args[1]
        self.assertEqual(sent["source"], self.source)
        self.assertEqual((len(sent["frames"]),sent["frames"][-1]), (9,180))
        for field in ("motion.npz","180","36"):
            self.assertIn(field, str(reply["readAs"]))

    def test_scene_sheet_fits(self):
        (self.job/"scene.json").write_text('{"frames":181}')
        reply = plugin.call("kimodo_review", dict(source=self.source.replace("motion.npz", "scene.json"),
                                                  frames=list(range(18))))
        frames = self.submit.call_args.args[1]["frames"]
        self.assertEqual((len(frames), frames[0], frames[-1]), (16, 0, 17))
        self.assertIn("16 evenly spaced", str(reply["readAs"]))

    def test_fallback_does_not_guess_between_takes(self):
        for number in ("01", "02"):
            (self.job/number).mkdir()
            (self.job/number/"motion.npz").touch()
        with self.assertRaisesRegex(ValueError, "several takes"):
            plugin.call("kimodo_review", dict(source=self.source.replace("motion.npz","scene.json")))
        self.submit.assert_not_called()

    def test_samples(self):
        args = dict(sourceFps=60, fps=30, frames=[0,1,2,60])
        self.assertEqual(plugin.check_sheet_frames(args,60), [0,1,29])
        self.assertEqual(args["frames"], [0,2,58])

    def test_speech(self):
        speech = dict(gestures=.1,startSeconds=.2,words=[dict(text="Welcome",startMs=250,endMs=700,stress=.8)])
        with self.assertRaisesRegex(ValueError,"face.*true.*quotes"):
            plugin.call("motion_plan",dict(frames=390,face="true",poses=[dict(frame=0,role="start")],speech=json.dumps(speech)))
        with self.assertRaisesRegex(ValueError,r"speech.words\[0\]"):
            plugin.call("motion_plan",dict(speech=dict(words=["Welcome"]),poses=[dict(frame=0,word="Welcome")]))

    def test_every_field_with_wrong_shapes(self):
        # Include borrowed pose/clock fields that the planner advertises by reference.
        def visit(rule, path=()):
            yield path, rule
            for choice in rule.get("anyOf", ()):
                yield from visit(choice, path)
            for key, child in rule.get("properties", {}).items():
                yield from visit(child, (*path, key))
            for key, item in (("items", 0), ("additionalProperties", "a")):
                if isinstance(rule.get(key), dict):
                    yield from visit(rule[key], (*path, item))

        def wrapped(path, value):
            for key in reversed(path):
                value = [value] if key == 0 else {key:value}
            return value

        from jsonschema import Draft202012Validator
        tools = {name: spec["inputSchema"] for name, spec in plugin.TOOLS.items()}
        tools["motion_scene"] = motion_cast.FULL
        cases = 0
        # Exercise the planner through timing and readback as well. The remaining
        # tools stop before dispatch so no malformed input can start a job.
        dispatch = plugin.dispatch
        def offline(name, *args, **kwargs):
            if name == "motion_plan":
                return dispatch(name, *args, **kwargs)
            return {}

        with patch.object(plugin, "dispatch", offline), patch.object(plugin, "ready_models", return_value=[]):
            for name, schema in tools.items():
                seen = set()
                fields = list(visit(schema))
                if name == "motion_plan":
                    fields.extend((path, rule) for path, rule in visit(tools["motion_keyframe"])
                                  if path and path[0] in schema["properties"])
                for path, rule in fields:
                    if path in seen:
                        continue
                    seen.add(path)
                    validator = Draft202012Validator(rule)
                    for value in ("text", 7, None, [[]], {}):
                        if validator.is_valid(value):
                            continue
                        cases += 1
                        try:
                            request = wrapped(path, value)
                            if name == "motion_plan" and isinstance(request, dict):
                                request.setdefault("poses", [dict(frame=0, support=[])])
                                for _, pose in plugin.motion_inputs.rows(request["poses"]):
                                    pose.setdefault("frame", 0)
                            plugin.call(name, request)
                        except (ValidationError, ValueError) as exc:
                            self.assertNotIn("indices must be", str(exc))
                        except Exception as exc:
                            self.fail(f"{name} {path} {value!r}: {exc}")
        self.assertGreater(cases, 1000)
