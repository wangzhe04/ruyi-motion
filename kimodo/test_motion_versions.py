"""Checks for several performances made from one request."""
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import uuid

import motion_keys
import motion_versions as versions
import plugin


def beach():
    shell, bag = [0, .1, .53], [0, .94, .41]
    down = dict(pelvis=dict(position=[0, .51, -.12], pitchDegrees=33), spine=dict(leanDegrees=49),
                head=dict(pitchDegrees=12), leftHand=[.39, .45, .27],
                rightHand=dict(position=shell, swivelDegrees=25, fingers=dict(thumb=.6, index=.6)))
    stand = dict(pelvis=dict(position=[0, 1.008, 0], pitchDegrees=0), spine=dict(leanDegrees=0), head=dict(yawDegrees=0),
                 rightHand=[-.23, .92, .18], leftHand=[.31, 1.0, .18])
    opening = [0, 1.08, .41]
    return dict(versions=dict(count=4, seed=1, loop=True), glb=True, poses=[
        dict(frame=0, **stand), dict(frame=22, name="Bend", **dict(stand, head=dict(pitchDegrees=42))),
        dict(frame=52, name="Pick up", **down), dict(frame=59, **down),
        dict(frame=92, name="Look", pelvis=dict(position=[0, 1.008, 0], pitchDegrees=0), spine=dict(leanDegrees=0),
             rightHand=[-.14, 1.35, .38], head=dict(lookAt=[-.14, 1.35, .38])),
        dict(frame=116, name="Put into the bag", leftHand=opening, rightHand=bag, spine=dict(leanDegrees=19), head=dict(lookAt=bag)),
        dict(frame=124, leftHand=opening, rightHand=bag, spine=dict(leanDegrees=19), head=dict(lookAt=bag)),
        dict(frame=147, **stand), dict(frame=169, **stand)],
        contacts=[dict(joint="right-hand", startFrame=52, endFrame=60)],
        # Once inside, the shell moves with the hand holding the bag.
        objects=[dict(name="shell", origin=shell, held=[dict(joint="right-hand", startFrame=59, endFrame=125),
                                                      dict(joint="left-hand", startFrame=125, endFrame=170, hangs=True)]),
                 dict(name="bag", origin=opening, held=[dict(joint="left-hand", startFrame=0, endFrame=170, hangs=True, snap=True)])],
        obstacles=[dict(name="rim", object="bag", shape="ring", center=bag, axis=[0, 1, 0], radius=.115, thickness=.015, ghost=True),
                   dict(name="pouch", object="bag", boxMin=[-.115, .72, .32], boxMax=[.115, .93, .5], ghost=True)],
        taskChecks=dict(places=[dict(object="shell", frame=124, position=bag, toleranceMetres=.03)]))


class Versions(unittest.TestCase):
    def setUp(self):
        import engine
        engine.light_package()
        self.home = Path(tempfile.gettempdir()).resolve()/uuid.uuid4().hex
        self.home.mkdir()
        self.addCleanup(shutil.rmtree, self.home)
        self.jobs = self.home/"jobs"
        self.jobs.mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))

    def job(self, name="a"):
        folder = self.jobs/(name*32)
        folder.mkdir()
        return folder

    def test_schema_and_short_list(self):
        import motion_short
        menu = plugin.shorter().shown
        self.assertLess(motion_short.size(list(menu.values())), 80500)
        self.assertIn("versions", menu["motion_keyframe"]["inputSchema"]["properties"])
        for wrong in (None, 3, True, {}, {"count": 1}, {"count": 9}, {"count": 2.5},
                      dict(count=2, loop=1), dict(count=4, seed=True), dict(count=2, vary=["size"]),
                      dict(count=4, vary=["tempo", "tempo"]), dict(count=3, extra={})):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError) as caught:
                plugin.call("motion_keyframe", dict(poses=[dict(frame=30)], versions=wrong))
            self.assertEqual(str(caught.exception), versions.HELP)

    def test_side_is_not_permission_to_move_a_prop_or_rewrite_a_check(self):
        a = motion_keys.prepared(beach())
        self.assertTrue(versions.can_swap(a))
        for field in ("name", "purpose", "role"):
            self.assertFalse(versions.can_swap(dict(a, poses=[dict(frame=0, **{field: "right-handed"})])))
        self.assertFalse(versions.can_swap(dict(a, objects=[dict(name="tray", origin=[.2, 0, 0])])))
        self.assertFalse(versions.can_swap(dict(a, obstacles=[dict(boxMin=[-2, 0, 1], boxMax=[-1, 1, 2])])))
        self.assertFalse(versions.can_swap(dict(a, surfaceChecks=[dict(part="left-hand")])))
        a["taskChecks"]["holds"] = [dict(object="shell", joint="right-hand", startFrame=59, endFrame=125)]
        for i in range(4):
            request, changes = versions.variation(a, i, 0, 1)
            self.assertNotIn("mirrored", changes)
            self.assertEqual(request["objects"][0]["held"][0]["joint"], "right-hand")
            hold = request["taskChecks"]["holds"][0]
            self.assertEqual(hold["endFrame"], request["objects"][0]["held"][0]["endFrame"])
            self.assertEqual(hold["endFrame"], request["taskChecks"]["places"][0]["frame"]+1)

    def test_a_place_and_a_way_are_not_mirrored(self):
        def swaps(*poses, **more):
            return versions.can_swap(motion_keys.prepared(dict(versions=dict(count=2), poses=list(poses), **more)))
        hand = dict(frame=30, rightHand=[-.25, 1.2, .4])
        self.assertTrue(swaps(dict(frame=0), hand))
        self.assertTrue(swaps(dict(frame=0, pelvis=dict(position=[.03, 1, 0], yawDegrees=10)), dict(hand, head=dict(lookAt=[-.25, 1.2, .4]))))
        for what, pose in dict(stands=dict(pelvis=dict(position=[1.5, 1, 0])), goes=dict(move="walk", pelvis=dict(position=[-2, 1, 0])),
                               turns=dict(pelvis=dict(yawDegrees=-90)), looks=dict(head=dict(lookAt=[-3, 1.6, 4]))).items():
            with self.subTest(what):
                self.assertFalse(swaps(dict(frame=0), dict(pose, frame=90)))
        with self.assertRaisesRegex(ValueError, "fixes the side"):
            versions.validate(dict(versions=dict(count=2, vary=["side"]), poses=[dict(frame=0), dict(frame=30, pelvis=dict(yawDegrees=-90))]))

    def test_music_keeps_its_beat(self):
        a = motion_keys.prepared(dict(versions=dict(count=4), tempo=dict(bpm=120), poses=[dict(beat=1), dict(beat=5), dict(beat=9)]))
        for i in range(4):
            self.assertEqual([p["frame"] for p in versions.variation(a, i, 0, 1)[0]["poses"]], [p["frame"] for p in a["poses"]])

    def test_admission_keeps_sides_named_in_a_plan(self):
        with patch.object(plugin, "submit", return_value=dict(state="running")) as submit:
            plugin.call("motion_keyframe", dict(beach(), action="A right-handed beachcomber."))
        self.assertNotIn("side", submit.call_args.args[1]["versions"]["vary"])

    def test_limit_changes_and_tempo(self):
        a = motion_keys.prepared(beach())
        a["versions"].update(count=8, vary=["tempo"])
        seen = set()
        for i in range(8):
            b, notes = versions.variation(a, i, 0, 1, seen)
            self.assertEqual(notes, [])
            n = motion_keys.length(b)-1
            self.assertTrue(.88 <= 169/n <= 1.15)
            self.assertNotIn(n, seen)
            seen.add(n)
            for p, q in zip(a["poses"], b["poses"]):
                self.assertEqual(dict(p, frame=q["frame"]), q)
        a = dict(versions=dict(count=2, vary=["poses"]), poses=[
            dict(frame=0), dict(frame=10, spine=dict(leanDegrees=5)), dict(frame=20)])
        b, _ = versions.variation(a, 0, 1, 1)
        self.assertEqual(b["poses"][1]["ease"], "hold")
        self.assertEqual(b["poses"][2:], a["poses"][2:])

    def test_placement_and_phase_do_not_count_as_differences(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        def sample(frames, angle, origin):
            r = np.tile(np.eye(3), (frames, 77, 1, 1))
            r[:, 0] = Rotation.from_euler("y", angle).as_matrix()
            p = np.linspace([0, 0, 0], [1, .1, .2], frames) @ r[0, 0].T+origin
            return versions.aligned(dict(root_positions=p, local_rot_mats=r))

        self.assertLess(versions.distance(sample(20, 0, [0, 0, 0]), sample(35, 1.8, [1, 2, 3])), .0001)

    def test_retry_and_one_bad_take(self):
        import numpy as np
        a = motion_keys.prepared(beach())
        a["versions"].update(count=3, loop=False)
        attempts = []

        def solve(folder, args, loop):
            i = int(folder.name)
            attempts.append(i)
            return np.zeros((2, 77, 3)), "failed reach" if i == 2 else "", motion_keys.length(args)

        with patch.object(versions, "solve", solve):
            made = versions._draw(self.job(), a, lambda stage: None, None)
        self.assertEqual(attempts, [1, 2, 3, 2, 3, 2, 3, 2, 3])
        self.assertTrue(made[0][0]["passed"])
        self.assertEqual(made[1][0]["reason"], "failed reach")
        self.assertIn("0.00 cm", made[2][0]["reason"])

    def test_capacity(self):
        import motion_cpu_slots as slots
        self.assertFalse(slots._eligible(dict(name="motion_keyframe", args=beach())))
        with patch.dict(os.environ, RUYI_MOTION_CPU_SLOTS="4", RUYI_MOTION_CPU_PARALLEL="1"), \
                patch.object(slots, "_cores", return_value=6), patch.object(slots, "_available", return_value=10 << 30):
            self.assertLessEqual(versions.workers(8), 3)
            with patch.dict(os.environ, RUYI_MOTION_CPU_PARALLEL="0"):
                self.assertEqual(versions.workers(8), 1)

    def test_bad_take_does_not_hide_its_neighbour(self):
        import engine
        args = motion_keys.prepared(dict(versions=dict(count=2), poses=[dict(frame=0), dict(frame=14)]))
        original = versions.variation

        def unreachable(request, index, *rest):
            take, notes = original(request, index, *rest)
            if index == 1:
                take["poses"][0]["rightHand"] = dict(position=[-3., 1., 0.])
            return take, notes

        job = self.job()
        with patch.object(versions, "variation", unreachable):
            result = engine.execute(job, "motion_keyframe", args, lambda stage: None)
        self.assertEqual(result["passed"], 1)
        self.assertTrue(result["takes"][0]["passed"])
        self.assertEqual(result["takes"][1]["rounds"], 4)
        self.assertIn("reason", result["takes"][1])
        checks = plugin.rlink.describe(job, "motion_keyframe", args, result, {})["checks"]
        self.assertTrue(any(c["status"] == "failed" and c["candidate"] == 2 for c in checks))

    def test_beach(self):
        import engine
        import motion_glb
        from jsonschema import validate
        raw = beach()
        validate(raw, plugin.TOOLS["motion_keyframe"]["inputSchema"])
        args = motion_keys.prepared(raw)
        motion_keys.validate(args)
        folder = self.job()
        plugin.save(folder/"request.json", dict(name="motion_keyframe", args=args))
        result = engine.execute(folder, "motion_keyframe", args, lambda stage: None)
        self.assertEqual(result["passed"], 4, result["versions"])
        self.assertEqual(len(result["distances"]), 6)
        self.assertGreaterEqual(min(r["cm"] for r in result["distances"]), 4)
        periods = [r["frames"]-1 for r in result["takes"]]
        self.assertEqual(len(set(periods)), 4)
        self.assertEqual(result["repeatFrames"], math.lcm(*periods))
        receipt = plugin.rlink.describe(folder, "motion_keyframe", args, result, {})
        masters = [r for r in receipt["artifacts"] if r["role"] == "master"]
        self.assertEqual(len(masters), 4)
        self.assertTrue(all(r["keys"]["failedContacts"] == 0 and r["keys"]["contacts"] for r in masters))
        status = dict(id=folder.name, state="done", result=result, rlink=receipt,
                      files=[r["path"] for r in receipt["artifacts"]])
        plugin.save(folder/"delivery.json", dict(sha256=plugin.rlink.delivery_digest(status)))
        self.assertEqual(plugin.rlink.checked_status(folder, status)["state"], "done")
        self.assertEqual(len(plugin.rlink.checked_status(folder, status, masters=True)["files"]), 4)
        said = plugin.motion_inputs.answer(status)
        self.assertEqual(list(said)[:3], ["verdict", "versions", "measured"])
        for words in ("Never in step", "At each repeat shell jumps back", "Not checked: whether this is what was asked"):
            self.assertIn(words, said["verdict"])
        self.assertRegex(said["measured"][0], "^Take 1: ")
        self.assertEqual(len(plugin.image_blocks(status)), 1)
        self.assertEqual(len(list(plugin.rlink.outputs("motion_keyframe", args, result))), len(status["files"])-4)
        doc, _ = motion_glb.read((folder/"motion.glb").read_bytes())
        self.assertEqual(len(doc["animations"]), 4)
        for row in result["takes"]:
            self.assertTrue((self.home/row["glb"]).is_file())
            edit = plugin.read((self.home/row["path"]).with_name("edit.json"))
            self.assertTrue(edit["keys"]["task"]["declaredPassed"])
            self.assertLess(row["gapCm"], .001)
            self.assertLess(edit["loop"]["after"]["angularVelocityGapDegreesPerSecond"], .01)
            self.assertIn("shell", row["resetProps"])

    def test_same_files_serial_and_parallel(self):
        import engine
        args = motion_keys.prepared(dict(versions=dict(count=2, seed=7, vary=["side"]),
                                         poses=[dict(frame=0, rightHand=[-.25, 1.2, .4]),
                                                dict(frame=18, rightHand=[-.25, 1.6, .45])], glb=True))
        def render(folder, slots):
            with patch.object(versions, "workers", return_value=slots):
                result = engine.execute(folder, "motion_keyframe", args, lambda stage: None)
            self.assertEqual(result["passed"], 2, result["versions"])
            return {p.relative_to(folder): plugin.rlink.sha256(p) for p in folder.rglob("*") if p.is_file()}

        parallel, serial = render(self.job(), 2), render(self.job("b"), 1)
        self.assertEqual(parallel.keys(), serial.keys())
        for name in parallel:
            self.assertEqual(parallel[name], serial[name], name)

