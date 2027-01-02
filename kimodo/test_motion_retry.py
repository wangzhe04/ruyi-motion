"""Reduced requests in refusal order. Replay through admission with an offline studio and no worker."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import plugin
from jsonschema import ValidationError

JOB = "a"*32
SOURCE = f"jobs/{JOB}/motion.npz"
SCENE = f"jobs/{JOB}/scene.json"
POINT = [.1, 1, .2]
FEET = ["left-foot@ground", "right-foot@ground"]


def example(i):
    def take(**kw):
        return "motion_keyframe", dict(dict(poses=[dict(frame=0)], frames=120), **kw)

    def plan(poses, **kw):
        return "motion_plan", dict(poses=poses, **kw)

    def review(**kw):
        return "kimodo_review", dict(dict(source=SOURCE), **kw)

    def box(name, **more):
        return dict(name=name, boxMin=[0, 0, 0], boxMax=[.5, .5, .5], **more)

    def rows(n):
        return [dict(frame=f*6) for f in range(n)]

    def at(n, **extra):
        return [*rows(n), dict(frame=n*6, **extra)]

    def hold(a, b, **extra):
        return dict(joint="right-hand", startFrame=a, endFrame=b, **extra)

    def item(**more):
        return dict(name="cup", origin=POINT, **more)

    def key(f, **more):
        return dict(frame=f, position=POINT, **more)

    if i in (1, 7, 36):
        times = {1: [0, 9, 19, 29, 35, 37, 40, 47, 55, 65, 75, 81], 7: [0, 13, 30, 47, 61, 70, 196, 211, 221, 233, 246, 250],
                 36: [0, 92, 118, 136, 154, 172, 192, 214, 280, 324, 332, 340]}[i]
        return plan([dict(frame=f, leftFoot=[.1, 0, 0], rightFoot=[-.1, 0, 0]) if i == 1 else dict(frame=f) for f in times])
    if i in (2, 71, 79, 90):
        by = dict(by=[0, .02, 0])
        edit = {2: dict(head=dict(yawDegrees=5), spine=dict(leanDegrees=4)),
                71: dict(head=dict(yawDegrees=5), rightHand=dict(position=POINT)), 79: {},
                90: dict(leftHand=dict(by=POINT, fingers="grip"), rightHand=dict(by=POINT, fingers="open"))}[i]
        more = {2: dict(layers=dict(alive=.5)), 71: dict(taskChecks=dict(places=[key(5)])), 79: dict(face=True)}.get(i, {})
        poses = [dict(frame=f, pelvis=by, **edit) for f in (0, 15, 30)]
        if i == 90:
            poses[0] = dict(frame=0, pelvis=by)
        return take(base=dict(source=SOURCE), poses=poses, **more)
    if i in (3, 19):
        return take(draft=True, glb=True)
    if i == 4:
        return take(frames=58, objects=[dict(name=name, keys=[key(f) for f in (0, 5, 10, 15, 20, 25, 136)]) for name in ("cup", "box")])
    if i in (5, 35, 39, 73):
        poses = [dict(p, support=FEET) for p in rows(7)]
        if i == 5:
            poses[3].update(leftHand=None, rightHand=None)
        if i == 35:
            poses[0].update(pelvisYawIgnored=True)
        if i == 39:
            poses[2]["support"] = [FEET[0], "right"]
            poses[3]["style"] = "slow"
        if i == 73:
            poses[6]["rightHand"] = dict(fingers="relaxed}}, {")
        return plan(poses)
    if i in (6, 25, 81, 93):
        return review(source=SCENE, **{6: dict(quick=True), 25: dict(quick=True, views=["side", "top"]),
                                       81: dict(quick=True, views=["left-hand"]), 93: dict(views=["front"])}[i])
    if i in (8, 68, 78):
        return "motion_analyze", dict(source=SOURCE, craft=dict(effector="right-hand"))
    if i == 9:
        return "motion_guide", dict(contract="motion_keyframe", fields=["objects.position"])
    if i in (10, 58):
        return "motion_contract", dict(tool="motion_loop", fields=["loopBlendFrames"])
    if i in (11, 13, 14, 15, 16, 17):
        keys = {11: [(12, 16), (10, 18)], 13: [(12, 31)], 14: [(25, 43)], 15: [(12, 20), (15, 30)],
                16: [(40, 15)], 17: [(20, 20)]}[i]
        return "motion_compose", dict(clips=[dict(source=SOURCE)], groundMetres=0, expectedSources={SOURCE: "a"*64},
                                      timeMap=dict(startFrame=0, endFrame=61, keys=[dict(frame=f, sourceFrame=y) for f, y in keys]))
    if i == 12:
        return "motion_audition", dict(motions=[SOURCE], groundMetres=0, suggestTimeMap=dict(startFrame=0, endFrame=61, maxRootOffsetMetres=.1))
    if i == 18:
        return take(objects=[item(held=[hold(22, 45), dict(hold(22, 45), joint="left-hand")])])
    if i == 20:
        return review(quick=True)
    if i == 21:
        return take(taskChecks=dict(places=[key(9, joint=s+"-foot") for s in ("right", "left")]))
    if i in (22, 23, 27, 28, 29, 30, 31, 32, 33, 83):
        a, b = rows(17), rows(17)
        people = dict(a=dict(poses=a), b=dict(poses=b, place=dict(position=[0, 0, 1])))
        if i == 22:
            b[11].update(support=["left-foot", "left-hand", "right-hand", "rightFoot@ground"])
            b[16].update(positionNote="unused")
        if i == 23:
            a[10].update(support=["left-foot", "right"])
        if i == 27:
            b[2].update(rightFoot=dict(position=[0, 0, 0], pitchChange=3))
            a[10].update(pelvis=dict(pitch=7))
        if i in (28, 31):
            del people["b"]
            if i == 28:
                a[7].update(leftFootDummy=True)
            else:
                for p in a:
                    p.update(head=dict(lookAt="b.head"))
        if i == 29:
            b[7].update(leftHand_ignore=True, leftHand=None)
        if i == 30:
            b[5].update(frame=24, head=dict(pitchDegrees=2))
        if i == 32:
            a[5].update(rightFoot=dict(dummy=True))
        if i == 33:
            people = {}
        if i == 83:
            people["b"].update(source=SOURCE, ballistic=[dict(startFrame=5, endFrame=18)])
        return "motion_scene", dict(performers=people, frames=120)
    if i == 24:
        return "motion_analyze", dict(source=SCENE)
    if i in (26, 45, 57):
        return review(source="jobs/bbbbbb/motion.npz")
    if i == 34:
        return "kimodo_generate", dict(segments=[dict(text="Stand.", seconds=2)])
    if i == 37:
        return take(objects=[item(held=[hold(30, 60, gripApproach="pinch")])])
    if i in (38, 72):
        n, obj, a, b = (4, "coin", 30, 60) if i == 38 else (5, "keys", 33, 96)
        return take(poses=[*rows(n), dict(frame=42, rightHand=dict(position=[0, 0, 0], space=obj))],
                    objects=[dict(name=obj, origin=POINT, held=[hold(a, b)])])
    if i in (40, 49, 56):
        return take(**{{40: "taskEvidence", 49: "obstaclesDummy", 56: "obstructionDummy"}[i]: True})
    if i == 41:
        return take(objects=[item(keys=[key(0), key(5), key(10, eases="smooth")])])
    if i == 42:
        return take(taskChecks=dict(supports=[dict(object="cup", surface="ground", startFrame=0, endFrame=121)],
                                    touches=[dict(hold(3, 121), object="cup") for _ in range(2)],
                                    places=[key(120, joint=part) for part in ("pelvis", "right-hand")]))
    if i == 43:
        return take(poses=at(0, leftHand=None), taskChecks=dict(tasks=[]), taskChecksDummy=True)
    if i in (44, 46):
        return "kimodo_status", dict(id="bbbbbb") if i == 44 else dict(id=JOB, placeholder=True)
    if i == 47:
        return take(poses=at(3, spine=dict(leanDegreesFix=3)),
                    taskChecks=dict(touches=[dict(hold(3, 45), object="cup", on="rim") for _ in range(2)]))
    if i == 48:
        return take(taskChecks=dict(places=[]))
    if i == 50:
        return take(poses=at(0, spine=dict(theta=30)))
    if i in (51, 52):
        keys = [key(f) for f in range(4)]
        if i == 51:
            return take(poses=at(0, spine=dict(lean=4)), objects=[item(keys=[*keys, key(4), dict(frameX=5, position=[": 0, "])])])
        return take(objects=[item(keys=[*keys, dict(frame=4, pos=POINT)])])
    if i == 53:
        return take(obstacles=[box("wall", object="box")])
    if i == 54:
        return take(poses=at(1, leftHand=dict(position=POINT, swivel=6), rightHand=[0]))
    if i == 55:
        return take(poses=at(3, right=POINT))
    if i in (59, 85, 88):
        kits = [dict(preset="chair", name="chair")]
        if i == 85:
            kits.append(dict(preset="house-door", name="door"))
        poses = at(0, pelvis=dict(anchor="seat"), support=["pelvis@chair-seat"])
        return take(kits=kits, poses=poses) if i == 59 else plan(poses, kits=kits)
    if i == 60:
        return take(objects=[dict(name="cup")])
    if i in (61, 74, 75, 76, 89):
        more = {}
        if i == 61:
            checks = [dict(part=side+"-foot", surface="ground", startFrame=0, endFrame=10) for side in ("left", "right")]
            checks.extend([dict(c, surface="seat", support=True) for c in checks])
            more["obstacles"] = [box("seat")]
        elif i == 89:
            checks = [dict(part=s+"-hand", solid="armrest-"+s, surface="top", face="top", support=True,
                           startFrame=45, endFrame=255, toleranceMetres=.035) for s in ("left", "right")]
            more["obstacles"] = [box(c["solid"]) for c in checks]
        else:
            checks = [dict(part=s+"-foot", surface="seat", startFrame=34, endFrame=220, toleranceMetres=.025) for s in ("right", "left")]
            if i == 74:
                checks = [dict(c, solid="stool", support=True) for c in checks]
                more["obstacles"] = [box("seat")]
            if i == 75:
                checks = [dict(c, support=True) for c in checks]
                more.update(obstacles=[box("seat")], taskChecks=dict(places=[key(10)]), layers=dict(protectTouches=True))
        return take(frames=270, surfaceChecks=checks, **more)
    if 62 <= i <= 67:
        expected = {SOURCE: "UNPINNED"} if i == 67 else {f"inbox/source{i}.npz": "a"*64}
        return "motion_loop", dict(source=SOURCE, loopMode="travel", expectedSources=expected)
    if i == 69:
        return take(poses=[*rows(7), *(dict(frame=6*f, rightHand=dict(position=POINT, thumb=[0, 1, 0], wristDegrees=5)) for f in range(7, 11))])
    if i in (70, 77):
        extra = dict(base=dict(source=SOURCE), contacts=[hold(0, 5), hold(10, 15), hold(21, 22)]) if i == 70 else {}
        return take(between=dict(text="Stand."), **extra)
    if i == 80:
        return "motion_keyframe", dict(base=dict(source=SOURCE, startFrame=220, endFrame=290), poses=[dict(frame=270)])
    if i == 82:
        return review(source=SCENE, fps=30, seconds=10)
    if i == 84:
        return take(taskChecks=dict(relative=[dict(space="start", direction="front", startFrame=0, endFrame=60)]))
    if i == 86:
        return take(layers=dict(protectTouches=True))
    if i == 87:
        return review(views=[dict(position=POINT, yawDegrees=15)])
    if i in (91, 92):
        return "motion_keyframe", dict(poses=[dict(frame=0)])
    if i == 94:
        return review(frames=[302], seconds=10, fps=30)
    if i == 95:
        return "motion_loop", dict(source=SCENE, loopMode="travel", craft=dict(types=["loop"]), lockFeet=True, repair=True)
    raise AssertionError(i)


def replay():
    import motion_cast_files
    import motion_keys_solve
    import numpy as np
    from contextlib import ExitStack

    class Admitted(Exception):
        pass

    submit = plugin.submit

    def offline(name, args, expected, job, *more):
        try:
            submit(name, args, expected, job, *more)
        except Admitted:
            if args.get("base", {}).get("startFrame") == 220:
                base = np.zeros((70, 77, 3, 3)), np.zeros((70, 3))
                with patch.object(motion_keys_solve, "read_base", return_value=(base, dict(frames=70))):
                    plugin.motion_keys.keyframe(job, args, lambda *_: None)
            return dict(state="running")

    with TemporaryDirectory() as root, ExitStack() as stack:
        home = Path(root).resolve()
        folder = home/"jobs"/JOB
        (folder/"01").mkdir(parents=True)
        for path in (folder/"motion.npz", folder/"01"/"motion.npz", folder/"scene.json"):
            path.write_bytes(b"fixture")
        plugin.save(folder/"status.json", dict(id=JOB, state="running"))
        plugin.save(folder/"report.json", dict(frames=360))
        stack.enter_context(patch.object(plugin, "HOME", home))
        stack.enter_context(patch.object(plugin, "submit", offline))
        stack.enter_context(patch.object(plugin, "ready_models", return_value=[]))
        stack.enter_context(patch.object(plugin, "MODELS", []))
        stack.enter_context(patch.object(plugin.motion_credits, "gather", side_effect=Admitted))
        stack.enter_context(patch.object(plugin.subprocess, "Popen", side_effect=AssertionError("no worker")))
        stack.enter_context(patch.object(motion_cast_files, "opened", return_value=(folder, dict(frames=360, touches=[]))))
        for i in range(1, 96):
            tool, args = example(i)
            try:
                reply = plugin.shorter().contract(args) if tool == "motion_contract" else plugin.call(tool, args)
                lines = reply.get("readAs", [])
                yield i, tool, "told" if lines else "done", " ".join(lines)
            except (ValueError, ValidationError) as exc:
                detail = exc.message if isinstance(exc, ValidationError) else str(exc)
                yield i, tool, "refused", " ".join(detail.splitlines())


class Replay(unittest.TestCase):
    def test_ninety_five(self):
        from motion_time_map import segments
        done = {5, 21, 48}
        told = {1, 2, 3, 6, 9, 10, 19, 20, 22, 25, 27, 29, 30, 32, 35, 40, 41, 42, 43, 46, 47, 49,
                50, 52, 55, 56, 58, 59, 61, 67, 69, 74, 81, 85, 88, 89, 93}
        replies = list(replay())
        self.assertEqual(len(replies), 95)
        for i, tool, outcome, answer in replies:
            with self.subTest(case=i, tool=tool):
                self.assertEqual(outcome, "done" if i in done else "told" if i in told else "refused", answer)
                self.assertNotIn("is valid under each of", answer)
                if 62 <= i <= 66:
                    # Pinned to another file than the one that is used. Which of the two was meant only the author knows.
                    self.assertIn(f"inbox/source{i}.npz", answer)
                if 13 <= i <= 16:
                    self.assertRegex(answer, r"Between frames \d+ and \d+ .*x .*at least \d+ frame")
                    segments(json.loads(answer.split(" Try ")[1])["timeMap"])
                if i == 31:
                    self.assertEqual(answer.count("lookAt"), 1)
                    self.assertIn("performers.b", answer)
                if i in (7, 36):
                    self.assertEqual(answer.count("poses["), 1)
                if i == 27:
                    self.assertIn("nearest pitchDegrees", answer)
                if i == 81:
                    self.assertIn("performer 01", answer)

    def sent(self, **more):
        with patch.object(plugin, "submit", return_value=dict(state="running")) as submit:
            result = plugin.call("motion_keyframe", dict(dict(frames=50, poses=[dict(frame=0)]), **more))
        return submit.call_args.args[1], result.get("readAs", [])

    def test_duplicates_and_local_spelling(self):
        rows = [dict(frame=3, leftHand=dict(pos=POINT, swivel=7), leftFoot=None, spine=dict(lean=8)),
                dict(frame=3, head=dict(PITCH=3), spine=dict(twist=2)), dict(frame=20, head=dict(yaw=4)),
                dict(frame=20, head=dict(yaw=8), rightHand=[], rightFoot={})]
        args, said = self.sent(poses=rows)
        self.assertEqual(args["poses"], [dict(frame=3, leftHand=dict(position=POINT, swivelDegrees=7),
                                              spine=dict(leanDegrees=8, twistDegrees=2), head=dict(pitchDegrees=3)),
                                         dict(frame=20, head=dict(yawDegrees=8))])
        self.assertIn("later", str(said))
        self.assertIn("pos", rows[0]["leftHand"])
        self.assertIn("Merged", str(said))

    def test_request_stays_bound_to_the_written_fields(self):
        for pose in (dict(frame=0, leftHand=POINT), dict(frame=0, leftHand=None)):
            request = dict(frames=50, poses=[pose])
            with patch.object(plugin, "submit", return_value=dict(state="running")) as submit:
                result = plugin.call("motion_keyframe", request)
            self.assertEqual(submit.call_args.args[-1], plugin.rlink.request_digest("motion_keyframe", request))
            self.assertNotIn("readAs", result)
            if pose["leftHand"]:
                self.assertEqual(submit.call_args.args[1], plugin.motion_keys.prepared(request))
            else:
                self.assertEqual(submit.call_args.args[1]["poses"], [dict(frame=0)])

    def test_empty_and_unknown_fields(self):
        args, told = self.sent(poses=[dict(frame=f, leftHand_ignore=True, pelvisYawIgnored=5, rightHand=None,
                                          leftFoot=dict(dummy=0)) for f in range(20)], taskEvidence=True)
        self.assertEqual(len(told), 2)
        self.assertIn("nearest", told[1])
        self.assertEqual(args["poses"], [dict(frame=f) for f in range(20)])
        with self.assertRaisesRegex(ValueError, "no kit has a place"):
            plugin.call("motion_plan", dict(poses=[dict(frame=0, pelvis=dict(anchor="seat"), support=FEET)],
                                            kits=[dict(preset="chair", name=s) for s in ("one", "two")]))

    def test_surface_subject_and_ground_support(self):
        wall = dict(name="wall", boxMin=[0, 0, 0], boxMax=[1, 1, 1])
        check = dict(surface="ground", part="left-knee", startFrame=2, endFrame=51)
        args, said = self.sent(surfaceChecks=[check])
        self.assertEqual(args["surfaceChecks"], [dict(check, support=True, endFrame=50)])
        self.assertIn("support=true", str(said))
        with self.assertRaisesRegex(ValueError, "separate checks"):
            self.sent(obstacles=[wall], surfaceChecks=[dict(check, solid="wall")])
        args, said = self.sent(obstacles=[wall], surfaceChecks=[dict(check, solid="wall", part="box")])
        self.assertNotIn("part", args["surfaceChecks"][0])
        self.assertIn("only the obstacle", str(said))

    def test_only_an_independent_world_key_can_locate_a_snapped_origin(self):
        item = dict(name="coin", points=[0, .04, 0], keys=[dict(frame=30, position=POINT)],
                    held=[dict(joint="right-hand", snap=True, startFrame=5, endFrame=46)])
        args, told = self.sent(objects=[item], poses=[dict(frame=30, rightHand=dict(space="coin", position=[0, 0, 0]))])
        plugin.motion_keys.validate(args)
        self.assertEqual(args["poses"][0]["rightHand"], dict(space="world", position=POINT))
        self.assertNotIn("keys", args["objects"][0])
        self.assertIn("world key", str(told))

    def test_speed_suggestion_fits_even_with_several_bad_stretches(self):
        from motion_time_map import segments, validate
        keys = [dict(frame=f, sourceFrame=y) for f, y in [(2, 20), (30, 21), (32, 49)]]
        spec = dict(startFrame=0, endFrame=61, keys=keys)
        with self.assertRaisesRegex(ValueError, "Between frames") as error:
            segments(spec)
        segments(json.loads(plugin.reason(error.exception).split("Try ")[1])["timeMap"])
        with self.assertRaisesRegex(ValueError, "shortest length is 31"):
            validate(dict(timeMap=spec, expectedFrames=25, clips=[dict(source=SOURCE)], groundMetres=0))

    def test_scene_sheet_asks_for_every_named_camera(self):
        import motion_cast_picture as picture
        import numpy as np
        views = ["top", "side", "front"]
        with TemporaryDirectory() as root, patch.object(picture, "Shown") as shown, patch.object(
                picture.Cells, "draw", return_value="fixture"), patch.object(
                picture.Cells, "picture", side_effect=lambda _: np.zeros((80, 80, 3), dtype=np.uint8)):
            plan = dict(folder=root, sheet=[4, 18], view=views[0], views=views, film=[], closeups=[])
            picture.draw(plan, Path(root))
            self.assertEqual([call.args[0] for call in shown.return_value.eye.call_args_list], views)
            self.assertTrue((Path(root)/"sheet.png").is_file())

    def test_measured_feet(self):
        from motion_around import Stage
        from motion_task import _place
        from motion_keys_solve import points
        from test_motion_clearance import body, SK
        tracks = body(4)
        stage = Stage(tracks, SK, size=1.3)
        for joint in ("left-foot", "right-foot"):
            at = points(tracks, SK, joint)[2]*stage.size
            row = _place(stage, dict(frame=2, joint=joint, position=at.tolist()))
            self.assertTrue(row["passed"])
            self.assertEqual(row["errorMetres"], 0.)

    def test_real_geometry_allowed_touch(self):
        from motion_clearance import Limbs
        import motion_readback
        from test_motion_clearance import body, SK
        tracks = body(4)
        crown = float(Limbs(tracks, SK, motion_readback._BODY, 1.).spots("head", [0])[0, :, 1].max())
        for depth in (.003, .018, .03):
            wall = dict(name="wall", boxMin=[-1, crown-depth, -1], boxMax=[1, crown+.5, 1])
            brushes = []
            rows = motion_readback.clearance(tracks, SK, [wall], brushes=brushes)
            self.assertEqual(bool(rows), depth > .02)
            self.assertEqual(bool(brushes), depth == .018)
            if brushes:
                self.assertIn("touches by 1.8 cm (allowed)", max(brushes)[1])

    def test_last_verified_sound_take(self):
        import os
        import time
        import motion_summary
        import motion_hyperlink as link
        from motion_inputs import Jobs
        with TemporaryDirectory() as root:
            jobs = Jobs(Path(root).resolve()/"jobs")

            def make(n, count, age, passed=True, reach=.4):
                job = jobs.folder/(str(n)*32)
                job.mkdir(parents=True)
                path = f"jobs/{job.name}/motion.npz"
                (job/"motion.npz").write_bytes(b"measured")
                artifact = dict(path=path, **link.fingerprint(job, path))
                where = dict(frame=[60], rightHand=[[0, 1-.04*n, 0]], pelvis=[[0, 1+.02*n, 0]])
                status = dict(id=job.name, state="done", files=[path],
                              result=dict(keys=dict(passed=passed, where=where, interaction=dict(counts=dict(warning=count)))),
                              rlink=dict(schema=link.SCHEMA, profile="motion", operation="motion_keyframe", artifacts=[artifact]))
                poses = [dict(frame=0), dict(frame=60, rightHand=dict(position=[-.3, 1.-.04*n, reach])), dict(frame=90, rightHand=dict(relax=True))]
                if reach != .4:
                    poses = [dict(frame=10, leftHand=dict(position=[reach, 1.5, .1])), dict(frame=75, leftHand=dict(relax=True))]
                plugin.save(job/"request.json", dict(name="motion_keyframe", args=dict(poses=poses, layers=dict(alive=.6), face=True)))
                plugin.save(job/"status.json", status)
                plugin.save(job/"delivery.json", dict(sha256=link.delivery_digest(status)))
                then = time.time()-age
                os.utime(job/"status.json", (then, then))
                return status
            old = make(1, 1, 180)
            now = make(2, 0, 0)
            make(3, 2, 60, False)
            invalid = make(4, 0, 120)
            (jobs.folder/invalid["id"]/"motion.npz").write_bytes(b"changed")
            other = make(5, 1, 30, reach=.7)                     # Newer and sound, but another movement in the same inbox.
            answer = motion_summary.answer(now, jobs)
            for part in (old["id"], "3 minutes ago", "right hand 4 cm lower at frame 60", "hips 2 cm higher", "1 finding fewer"):
                self.assertIn(part, answer["comparison"])
            self.assertEqual(answer["advice"], "Nothing is left to mend.")
            self.assertNotIn("comparison", motion_summary.answer(old, jobs))
            self.assertNotIn("comparison", motion_summary.answer(other, jobs))

    def test_a_wish_that_was_left_out_stays_with_the_take(self):
        """The line stood only on the receipt. The finished take was called sound, with nothing left to mend."""
        import motion_summary
        from motion_inputs import Jobs
        with TemporaryDirectory() as root, patch.object(plugin, "HOME", Path(root).resolve()):
            ident = "a"*32
            (plugin.HOME/"jobs"/ident).mkdir(parents=True)
            with patch.object(plugin, "submit", lambda *_, **__: dict(id=ident, state="running")):
                plugin.call("motion_keyframe", dict(loop=True, poses=[dict(frame=0), dict(frame=30, chest=dict(leanDegrees=40)), dict(frame=60)]))
            status = dict(id=ident, state="done", result=dict(keys=dict(passed=True, interaction=dict(counts=dict(warning=0)))))
            answer = motion_summary.answer(status, Jobs(plugin.HOME/"jobs"))
            self.assertIn("is missing in it", answer["verdict"])
            self.assertIn("poses[1].chest", answer["verdict"])
            self.assertIn("loop", answer["verdict"])
            self.assertNotIn("advice", answer)

    def test_a_palm_by_word_keeps_its_wrist(self):
        """Only a direction says all of the hand. "down" and a bent wrist go together, and every request that wrote both lost the wrist."""
        for palm, kept in (("down", True), ("inward", True), ([0, -1, 0], False)):
            args, told = self.sent(poses=[dict(frame=0), dict(frame=30, leftHand=dict(position=POINT, palm=palm, wristDegrees=25, wristSideDegrees=-5))])
            with self.subTest(palm=palm):
                self.assertEqual("wristDegrees" in args["poses"][1]["leftHand"], kept)
                self.assertEqual("wristSideDegrees" in args["poses"][1]["leftHand"], kept)
                self.assertEqual("left out wristDegrees" in str(told), not kept)
        args, told = self.sent(poses=[dict(frame=0), dict(frame=30, leftHand=dict(position=POINT, palm="down", thumb=[0, 1, 0], wristDegrees=25))])
        self.assertIn("Used thumb and left out wristDegrees", str(told))

    def test_a_pin_is_left_out_only_where_nothing_is_lost(self):
        """A pin for another file than the one that is used was left out, and the file came into the solver unchecked."""
        import motion_fields
        other, used, pin = "inbox/other.npz", "inbox/walk.npz", "a"*64
        for base, expected, kept in ((used, {other: pin}, {other: pin}), (used, {used: pin, other: pin}, {used: pin}), (None, {other: pin}, None)):
            args = dict(poses=[dict(frame=0)], expectedSources=dict(expected), **(dict(base=dict(source=base)) if base else {}))
            said = []
            motion_fields.pins(args, said)
            with self.subTest(base=base, expected=sorted(expected)):
                self.assertEqual(args.get("expectedSources"), kept)
                self.assertEqual(bool(said), kept != expected)

    def test_what_changes_a_project_takes_no_unknown_or_empty_field(self):
        """verifyOnlyId null was left out, and a request that was only to look became an import."""
        for name, more in (("motion_editor_import", dict(project="show", source="jobs/"+"a"*32+"/motion.npz", expectedRevision="a"*64, expectedSources={}, verifyOnlyId=None)),
                           ("motion_editor_import", dict(executable="rogue")), ("kimodo_cancel", dict(id="a"*32, scope="masters")), ("motion_compose", dict(clips=[], unknownField=1))):
            with self.subTest(name), patch.object(plugin, "submit", side_effect=AssertionError("submitted")), self.assertRaises((ValidationError, ValueError)):
                plugin.call(name, more)

    def test_names_that_everybody_uses_are_read(self):
        sent = dict(poses=[dict(frame=0, easing="hold"), dict(frame=30, hips=dict(position=[0, .8, 0]), leftFeet=dict(position=[.2, 0, .1]))])
        with patch.object(plugin, "submit", lambda name, args, *_, **__: dict(id="b"*32, state="running", args=args)):
            got = plugin.call("motion_keyframe", sent)["args"]["poses"]
        self.assertEqual(got[0]["ease"], "hold")
        self.assertEqual((got[1]["pelvis"]["position"], got[1]["leftFoot"]["position"]), ([0, .8, 0], [.2, 0, .1]))


if __name__ == "__main__":
    totals = Counter()
    for n, tool, state, answer in replay():
        totals[state] += 1
        print(n, tool, state, answer)
    print(totals)
