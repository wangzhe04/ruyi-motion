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
                self.assertNotIn("FINAL", result["verdict"])
        xyz[:, :, 0] *= .5
        loop.update(motion_quality.cycle_evidence(data, sk, 30, "inPlace"))
        with patch.object(plugin, "dispatch", return_value=status):
            self.assertIn("The loop closes", plugin.call("kimodo_status", dict(id=self.ident))["verdict"])
        xyz[-1, 5, 1] = .045
        loop.update(motion_quality.cycle_evidence(data, sk, 30, "inPlace"))
        with patch.object(plugin, "dispatch", return_value=status):
            self.assertIn("4.5 cm", plugin.call("kimodo_status", dict(id=self.ident))["verdict"])

    def test_a_walk_goes_along_its_own_line_and_not_along_the_hips(self):
        n = 60
        sk = SimpleNamespace(left_foot_joint_idx=[1, 2], right_foot_joint_idx=[3, 4], hip_joint_idx=[5, 6])

        def drift(degrees, slip=0.):
            """A walk in place: each foot goes back .6 m on the floor and forward in the air. The hips point straight ahead."""
            xyz, t = np.zeros((n, 7, 3)), np.arange(n//2)/(n//2-1)
            xyz[:, 5, 0], xyz[:, 6, 0] = -.1, .1
            way, side = (np.array([f(np.radians(a)) for f in (np.sin, lambda _: 0., np.cos)]) for a in (degrees, degrees+90.))
            for first, two, out in ((0, [1, 2], slip), (n//2, [3, 4], -slip)):
                down, up = np.arange(first, first+n//2), np.arange(first+n//2, first+n) % n
                for joint in two:
                    xyz[down, joint] = np.outer(.3-.6*t, way)+np.outer(out*t, side)
                    xyz[up, joint] = np.outer(-.3+.6*t, way)+np.outer(out*(1-t), side)+[0., .1, 0.]
            data = dict(posed_joints=xyz, root_positions=np.zeros((n, 3)), foot_contacts=np.zeros((n, 4)), local_rot_mats=np.tile(np.eye(3), (n, 7, 1, 1)))
            return motion_quality.cycle_evidence(data, sk, 30, "inPlace")["sidewaysDriftMetres"]
        # Recordings of plain walks go 0 to 30 degrees beside the hips, a side step 85.
        for degrees in (0, 6, 30, 90, 180):
            with self.subTest(degrees=degrees):
                self.assertLess(drift(degrees), .001)
        # Each foot leaves the line to its own side.
        self.assertAlmostEqual(drift(6, .045), .045, delta=.002)

    def made(self, ident, name, **args):
        job = self.home/"jobs"/(ident*32)
        job.mkdir(parents=True)
        (job/"request.json").write_text(json.dumps(dict(name=name, args=args)))
        return f"jobs/{job.name}/motion.npz"

    def test_only_a_closed_take_is_judged_as_a_loop(self):
        from motion_origin import loop_mode
        bow = self.made("1", "motion_keyframe", poses=[dict(frame=0)])
        tired = self.made("2", "motion_perform", source=bow)
        walk = self.made("3", "motion_loop", source=bow, loopMode="travel")
        proud = self.made("4", "motion_perform", source=self.made("5", "motion_perform", source=walk))
        self.assertEqual([loop_mode(s) for s in (bow, tired, walk, proud, "inbox/a.npz")], [None, None, "travel", "travel", None])
        # A performer of a looped scene, whose own request has no mode.
        scene = self.home/"jobs"/("3"*32)
        (scene/"scene.json").write_text(json.dumps(dict(performers=[dict(name="a")])))
        (scene/"01").mkdir()
        self.assertEqual(loop_mode(f"jobs/{'3'*32}/01/motion.npz"), "travel")
        # The verdict of a performance on a loop stands beside its receipt, not in the field that makes a file play as a loop.
        even = dict(mode="travel", rootGapMetres=0., footGapMetres=0., rotationGapDegrees=0., sidewaysDriftMetres=.01)
        said = plugin.motion_inputs.answer(dict(id=self.ident, state="done", result=dict(loopCheck=even), rlink=dict(operation="motion_perform")))
        self.assertIn("The loop closes", said["verdict"])

    def test_a_walk_that_goes_forward_is_measured_as_one(self):
        from compose import skeleton
        sk = skeleton(77)
        n = 40
        xyz = np.zeros((n, 77, 3))
        xyz[:, sk.hip_joint_idx[1], 0] = .1
        xyz[:, :, 2] += np.linspace(0, 1.2, n)[:, None]
        data = dict(posed_joints=xyz, root_positions=xyz[:, 0], foot_contacts=np.zeros((n, 4)), local_rot_mats=np.tile(np.eye(3), (n, 77, 1, 1)))
        with patch("motion_craft.review", return_value={}), patch("motion_craft.accents", return_value=[]), patch("motion_craft.finish", return_value={}):
            loop = motion_quality.analyze_tracks(data, sk, 30, dict(source="inbox/a.npz", craft=dict(types=["loop"])), 0)["loop"]
        self.assertEqual((loop["mode"], loop["poseGapMetres"]), ("travel", 0.))

    def test_a_malformed_scene_gets_no_faults_of_its_own_making(self):
        def told(**change):
            args = dict(performers=dict(a=dict(place=dict(position=[0, 0, -.5]), poses=[dict(frame=0), dict(frame=60)]),
                                        b=dict(place=dict(position=[0, 0, .5], yawDegrees=180), poses=[dict(frame=0), dict(frame=60)])),
                        touches=[dict(who="a.right-hand", on="b.right-hand", startFrame=10, endFrame=40, **{"as": "shake"})])
            for path, value in change.items():
                *way, last = path.split("__")
                row = args
                for key in way:
                    row = row[int(key) if key.isdigit() else key]
                row[last] = value
            with self.assertRaises(ValueError) as caught:
                plugin.call("motion_scene", args)
            return str(caught.exception).splitlines()
        self.submit.side_effect = lambda name, sent, *rest: motion_cast.validate(sent)
        self.assertEqual(len(told(performers__a=7)), 1)
        line, = told(performers__a__place=dict(position=[0, 0]))
        self.assertIn("place.position", line)
        line, = told(touches__0__as="wave")
        self.assertIn("touches[0].as", line)
        line, = told(touches__0__who="c.right-hand")
        self.assertIn("no performer 'c'", line)
        line, = told(performers__a__poses=[dict(frame=0, leftHand=dict(position=[0, "rim", 0]))])
        self.assertIn("names a place of a kit", line)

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
        # A declared support used to allow 10 cm even on a hard stool.
        import motion_rules
        standing = [dict(frame=0, support=["left-foot@stool", "right-foot@stool"])]
        with motion_rules.by(63):
            self.assertEqual(motion_readback.clearance(tracks, SK, [dict(stool, soft=.04)], standing, report_soft=True), ([], {}))
        self.assertEqual(motion_readback.clearance(tracks, SK, [dict(stool, soft=.04)], standing, report_soft=True), ([], depths))
        status = dict(id=self.ident, state="done", result=dict(keys=dict(passed=True), softDepths=depths))
        with patch.object(plugin, "dispatch", return_value=status):
            reply = plugin.call("kimodo_status", dict(id=self.ident))
        self.assertEqual(reply["soft"], "The body sinks 3.2 cm into the stool because you wrote soft.")
        self.assertIn("The body is sound", reply["verdict"])

    def test_finished_bend(self):
        import engine
        both = ["left-foot@ground", "right-foot@ground"]
        hand = dict(position=[.33, .5, .16], palm="inward", fingers="open")          # An idle one would hang by itself.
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

    def test_a_raised_elbow_is_not_nothing(self):
        row = dict(text="At frame 20 the left elbow is 14.5 cm above the shoulder.", fix="Let it hang.")
        for rows in ([], [row]):
            status = dict(id=self.ident, state="done", result=dict(keys=dict(passed=True), **({"idleHands": rows} if rows else {})))
            with patch.object(plugin, "dispatch", return_value=status):
                reply = plugin.call("kimodo_status", dict(id=self.ident))
            self.assertEqual(("advice" in reply, "posture" in reply), (not rows, bool(rows)))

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

    def test_one_sentence_for_all_poses_and_the_request_of_the_caller_stays_as_it_is(self):
        hand = dict(position=[.2, .9, .2], palm=[-1, .2, .1], wristDegrees=-5)
        args = dict(poses=[dict(frame=10*i, leftHand=hand) for i in range(12)])
        before = json.dumps(args)
        said = plugin.call("motion_keyframe", args)["readAs"]
        self.assertEqual(len(said), 1)
        self.assertIn("poses[11].leftHand", said[0])
        self.assertEqual(json.dumps(args), before)
        self.submit.reset_mock()
        with self.assertRaises(ValueError) as caught:
            plugin.call("motion_scene", dict(performers={key: dict(place=dict(position=[0, 0, z]), poses=[dict(frame=10*i, way="auto") for i in range(12)]) for key, z in (("a", 0), ("b", 1))}))
        self.assertEqual(len(str(caught.exception).splitlines()), 1)

    def test_a_plan_for_one_person_of_a_scene(self):
        plugin.call("motion_plan", dict(poses=[dict(frame=0, support=[], head=dict(lookAt="courier.head"))]))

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

    def test_a_frame_of_the_clip_is_never_replaced_by_another(self):
        (self.job/"motion.npz").touch()
        (self.job/"edit.json").write_text('{"frames":300}')
        reply = plugin.call("kimodo_review", dict(source=self.source, frames=[10, 258]))
        sent = self.submit.call_args.args[1]
        self.assertEqual((sent["seconds"], sent["frames"]), (10, [10, 258]))
        self.assertIn("258", str(reply["readAs"]))
        # Where the caller chose the film, or the clip is longer than any film, the caller decides.
        (self.job/"edit.json").write_text('{"frames":301}')
        for more in (dict(), dict(seconds=2)):
            with self.assertRaisesRegex(ValueError, "Frame 258 is not in the film"):
                plugin.call("kimodo_review", dict(source=self.source, frames=[10, 258], **more))
        plugin.call("kimodo_review", dict(source=self.source, frames=[258], start=8, seconds=1))
        self.assertEqual(self.submit.call_args.args[1]["frames"], [258])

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
