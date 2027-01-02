"""Hand-held objects on the delivered tracks, including both editable guide examples."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from jsonschema import validate
from scipy.spatial.transform import Rotation

import motion_findings
import motion_interaction as judge
import motion_keys
import motion_keys_solve as solver
import motion_plan
import motion_rules
import test_motion_interaction as fixtures
from motion_around import of_scene


class Held(unittest.TestCase):
    def take(self, end=30, *, shaped=True, level=False, **more):
        hold = dict(joint="right-hand", startFrame=0, endFrame=end)
        if level:
            hold["level"] = True
        row = dict(name="thing", held=[hold], **more)
        at = np.tile([0., 1.2, .5], (30, 1))
        spin = Rotation.from_euler("x", [[0]]*12+[[44]]+[[0]]*17, degrees=True).as_matrix()
        boxes = [dict(name="base", object="thing", boxMin=[-.1, -.1, -.1], boxMax=[.1, .05, .1])] if shaped else []
        boxes += [dict(name="shelf", boxMin=[-.5, .8, .25], boxMax=[.5, .9, .75]),
                  dict(name="beside", boxMin=[.25, .8, .25], boxMax=[.5, 1.1, .75])]
        stage = fixtures.stage(*fixtures.standing(30), objects=[row], obstacles=boxes, moving=dict(thing=(spin, at)), homes=dict(thing=np.zeros(3)))
        stage.palms["right"] = (at.copy(), stage.palms["right"][1])
        return stage

    def rows(self, stage, kind):
        return [one for one in judge.report(stage, every=True)["findings"] if one["kind"] == kind]

    def release(self, *, joint="right-hand", keys=None, boxes=(), shaped=True, top=.05):
        spot = [-.24, 1., .34]
        hold = dict(joint=joint, startFrame=0, endFrame=20, level=True)
        if joint.endswith("-hand"):
            hold["hangs"] = True
        thing = dict(name="bag", origin=spot, held=[hold])
        if keys:
            thing["keys"] = keys
        obstacles = list(boxes)
        if shaped:
            obstacles.append(dict(name="body", object="bag", boxMin=[-.34, .87+top, .24], boxMax=[-.14, 1.+top, .44]))
        poses = [fixtures.pose(f, [0, 1., 0], rightHand=dict(position=spot, fingers="grip")) for f in (0, 19, 39)]
        if joint == "pelvis":
            poses[1]["pelvis"]["pitchDegrees"] = 15
        else:
            poses[1]["spine"] = dict(leanDegrees=25)
        request = dict(frames=40, poses=poses, objects=[thing], obstacles=obstacles)
        return fixtures.Interaction().take(request)[0]

    def test_hanging_bag_gripped_at_origin(self):
        stage = self.release(top=-.08)
        np.testing.assert_allclose(stage.palms["right"][0][:20], stage.moving["bag"][1][:20], atol=.001)
        self.assertFalse(self.rows(stage, "held_hand_off"))
        hook = dict(name="hook", boxMin=[-.27, .99, .33], boxMax=[-.21, 1., .35])
        self.assertFalse(self.rows(self.release(top=-.08, boxes=[hook]), "released_in_air"))

    def test_keyed_drop_and_stationary_release(self):
        drop = self.release(keys=[dict(frame=20, position=[-.24, 1., .34]), dict(frame=34, position=[-.24, .08, .34])])
        self.assertAlmostEqual(drop.moving["bag"][1][34, 1], .08)
        self.assertFalse(self.rows(drop, "released_in_air"))
        self.assertTrue(self.rows(self.release(keys=[dict(frame=34, position=[-.24, 1., .34])]), "released_in_air"))

    def test_slightly_sunk_or_supported_from_the_side(self):
        stove = dict(name="stove", boxMin=[-.5, .6, .1], boxMax=[0., .934, .6])
        peg = dict(name="peg", boxMin=[-.42, .975, .31], boxMax=[-.345, .99, .32])
        rail = dict(name="rail", boxMin=[-.42, .975, .1], boxMax=[-.345, .99, .6])
        for box in (stove, peg, rail):
            with self.subTest(box=box["name"]):
                self.assertFalse(self.rows(self.release(boxes=[box]), "released_in_air"))
        self.assertTrue(self.rows(self.release(boxes=[dict(peg, ghost=True)]), "released_in_air"))

    def test_worn_objects_have_tilt_and_need_a_shape(self):
        for joint, degrees in (("chest", 25), ("pelvis", 15)):
            with self.subTest(joint=joint):
                stage = self.release(joint=joint, shaped=False)
                report = judge.report(stage, every=True)
                self.assertIn("held_no_shape", fixtures.kinds(report["findings"]))
                fact, = report["heldTilt"]
                self.assertEqual((fact["joint"], fact["degrees"], fact["frame"]), (joint, degrees, 19))
                self.assertIn("held_tilt", fixtures.kinds(report["findings"]))
                self.assertNotIn("held_hand_off", fixtures.kinds(report["findings"]))

    def test_analysis_window_must_cover_real_frames(self):
        stage = self.release()
        wish = dict(all=True, scene=dict(objects=stage.objects, obstacles=stage.obstacles))
        data = dict(local_rot_mats=stage.local, root_positions=stage.root)
        for a, b in ((40, 46), (12, 12), (35, 45), (0, 41)):
            with self.subTest(window=(a, b)), self.assertRaisesRegex(ValueError, "40 frames"):
                judge.of_file("bag.npz", data, dict(interaction=wish, startFrame=a, endFrame=b))
        report = judge.of_file("bag.npz", data, dict(interaction=wish, startFrame=5, endFrame=40))
        self.assertEqual(report["heldTilt"][0]["frames"], [5, 20])

    def test_shape_once_per_object(self):
        stage = self.take(15, shaped=False)
        stage.objects[0]["held"].append(dict(joint="right-hand", startFrame=15, endFrame=30))
        row, = self.rows(stage, "held_no_shape")
        self.assertIn("obstacles", row["fix"])
        self.assertFalse(self.rows(self.take(shaped=False, points=[0, .1, 0]), "held_no_shape"))
        self.assertFalse(self.rows(self.take(), "held_no_shape"))

    def test_release_uses_underside_and_only_the_surface_below(self):
        stage = self.take(20)
        row, = self.rows(stage, "released_in_air")
        self.assertEqual((row["frame"], row["value"], row["unit"]), (20, .2, "m"))
        self.assertIn("shelf", row["text"])
        stage.moving["thing"][1][20:, 1] = 1.
        self.assertFalse(self.rows(stage, "released_in_air"))
        stage.moving["thing"][1][20:, 0] = 2.
        self.assertEqual(self.rows(stage, "released_in_air")[0]["value"], .9)
        self.assertFalse(self.rows(self.take(20, flights=[dict(startFrame=20)]), "released_in_air"))
        stage.objects[0]["held"].append(dict(joint="left-hand", startFrame=20, endFrame=30))
        self.assertFalse(self.rows(stage, "released_in_air"))

    def test_release_tracks_the_shelf(self):
        stage = self.take(20)
        stage.moving["thing"][1][20:, 1] = 1.
        shift = np.zeros((30, 3))
        stage.moving["drawer"] = (np.tile(np.eye(3), (30, 1, 1)), shift)
        stage.homes["drawer"] = np.zeros(3)
        stage.obstacles[1]["object"] = "drawer"
        stage.placed = type(stage.placed)(stage.obstacles, stage.moving, stage.homes)
        shift[:19, 0] = 1.
        judge.KNOWN.clear()
        with patch.object(judge, "_surface_gap", wraps=judge._surface_gap) as gap:
            self.assertFalse(self.rows(stage, "released_in_air"))
            self.assertEqual(gap.call_count, 1)
        for away, expected in (([(24, 30)], [[24, 30]]), ([(20, 24)], [[20, 24]]),
                               ([(20, 23), (25, 30)], [[20, 23], [25, 30]]), ([(20, 22), (29, 30)], [])):
            with self.subTest(away=away):
                shift[20:] = 0.
                for a, b in away:
                    shift[a:b, 0] = 1.
                rows = self.rows(stage, "released_in_air")
                self.assertEqual(sorted(row["frames"] for row in rows), expected)
                for row in rows:
                    self.assertEqual((row["frame"], row["value"]), (row["frames"][0], .9))
        self.assertFalse(self.rows(self.take(28), "released_in_air"))

    def test_release_still_before_a_drop(self):
        stage = self.take(20)
        stage.moving["thing"][1][24:, 1] = np.linspace(1.1, 1., 6)
        row, = self.rows(stage, "released_in_air")
        self.assertEqual(row["frames"], [20, 24])

    def test_release_hook_support_after_release(self):
        stage = self.take(20)
        stage.objects[0]["held"][0]["hangs"] = True
        stage.obstacles[0].update(boxMax=[.1, -.05, .1])
        stage.obstacles.append(dict(name="hook", boxMin=[-.02, 1.2, .48], boxMax=[.02, 1.25, .52]))
        stage.placed = type(stage.placed)(stage.obstacles, stage.moving, stage.homes)
        self.assertEqual(judge._surface_gap(stage, stage.objects[0], [stage.placed.solids[0]], 24, .01), (0., "hook"))

    def test_another_performer_takes_the_object(self):
        stage = self.take(20)
        first = dict(stage.objects[0]["held"][0], joint="a.right-hand")
        second = dict(joint="b.left-hand", startFrame=20, endFrame=30)
        saved = dict(objects=[dict(name="thing", origin=[0, 0, 0], held=[first, second])])
        me = dict(name="a", characterScale=1., keys={})
        scene = dict(performers=[me], frames=30, groundMetres=0.)
        origin = SimpleNamespace(performer=scene, me=me, file="objects.json", job=None, operation="motion_scene",
                                 request=dict(args=dict(performers=dict(a={}))))
        with patch("compose_objects.tracks", return_value=(saved, stage.moving)), patch("motion_around.windows", return_value=[]):
            stage.objects = of_scene(origin, stage.tracks, stage.sk)["objects"]
        self.assertFalse(self.rows(stage, "released_in_air"))

    def test_warning_only_during_the_measured_gap(self):
        stage = self.take()
        stage.palms["right"][0][4:8, 0] += .3
        self.assertEqual(self.rows(stage, "held_hand_off")[0]["frames"], [4, 8])
        late = judge.report(stage, every=True, window=(10, 25))
        self.assertNotIn("held_hand_off", fixtures.kinds(late["findings"]))

    def test_tilt_is_a_fact_unless_requested(self):
        stage = self.take()
        self.assertFalse(self.rows(stage, "held_tilt"))
        fact, = judge.report(stage)["heldTilt"]
        self.assertEqual((fact["degrees"], fact["frame"], fact["object"]), (44, 12, "thing"))
        row, = self.rows(self.take(level=True), "held_tilt")
        self.assertEqual((row["severity"], row["value"], row["frame"]), ("warning", 44, 12))
        self.assertEqual(judge.report(stage, window=(14, 22))["heldTilt"][0]["degrees"], 0)
        for requested in (False, True):
            report = judge.report(self.take(level=requested))
            left = motion_findings.Left()
            rows = motion_findings.interaction(report, left)
            fact, = [r for r in rows if r["code"] == "held_tilt"]
            self.assertEqual(fact["status"], "warning" if requested else "fact")
            self.assertFalse(left.missing)
        with motion_rules.by(5):
            old = judge.report(self.take(20, level=True, shaped=False), every=True)
        self.assertNotIn("heldTilt", old)
        self.assertFalse({"held_tilt", "held_no_shape", "released_in_air"} & fixtures.kinds(old["findings"]))

    def test_hand_leaves_late_or_relaxes_during_hold(self):
        stage = self.take()
        stage.poses = [dict(frame=23, rightHand=dict(relax=True))]
        stage.palms["right"][0][21:, 0] += .25
        row, = self.rows(stage, "held_hand_off")
        self.assertEqual((row["frame"], row["value"]), (21, .15))
        self.assertIn("relax", row["fix"])
        stage.objects[0]["held"][0]["endFrame"] = 21
        self.assertFalse(self.rows(stage, "held_hand_off"))

    def test_relax_even_if_the_solver_keeps_the_prop_attached(self):
        spot = [-.24, 1., .34]
        hold = dict(joint="right-hand", startFrame=0, endFrame=45, hangs=True)
        request = dict(frames=45, objects=[dict(name="bag", origin=spot, held=[hold])], poses=[
            fixtures.pose(0, [0, 1., 0], rightHand=dict(position=spot, fingers="grip")),
            fixtures.pose(22, [0, 1., 0], rightHand=dict(relax=True)),
            fixtures.pose(44, [0, 1., 0])])
        stage, keys = fixtures.Interaction().take(request)
        warning, = self.rows(stage, "held_hand_off")
        self.assertEqual(warning["frame"], 22)
        self.assertIn("relax", warning["text"])
        self.assertLess(keys["interaction"]["scoreV2"], keys["interaction"]["score"])


class Examples(unittest.TestCase):
    def test_examples(self):
        for name, words in (("pick-up-cup", "pick up a cup from the floor"), ("pot-to-stove", "carry a pot to the stove")):
            with self.subTest(name=name):
                example = motion_plan.guide(dict(example=name))["example"]
                for label in (words, example["title"]):
                    self.assertEqual(motion_plan.guide(dict(actions=[label]))["examples"][name], example)
                request = example["request"]
                validate(request, dict(type="object", properties=motion_keys.PROPERTIES, additionalProperties=False))
                request = motion_keys.prepared(request)                 # As a job gets it, with the breath and the sway.
                stage, keys = fixtures.Interaction().take(request)
                result, data = fixtures.Interaction.solved[repr(request)]
                self.assertTrue(motion_keys.verify(data, request, result, new=True)["passed"])
                self.assertTrue(keys["passed"], keys["warnings"])
                self.assertFalse(keys["warnings"])
                self.assertFalse([r["text"] for r in fixtures.found(stage) if r["severity"] != "note"])
                self.assertLess(keys["interaction"]["heldTilt"][0]["degrees"], 1)
                (thing, joint, a, b, hold), = stage.holds()
                self.assertTrue(hold["level"])
                self.assertEqual(joint, "right-hand")
                self.assertGreater(b-a, 30)
                spin, at = stage.moving[thing]
                shapes = {s.name: s for s in stage.placed}
                bottom = shapes["pan" if thing == "pot" else "body"].a
                base = at+spin @ (bottom-stage.homes[thing])
                for side in ("left", "right"):
                    if side == "right" or thing == "pot":
                        handle = shapes[side+"Grip" if thing == "pot" else "grip"]
                        spot = at+spin @ (handle.middle-stage.homes[thing])
                        self.assertLess(judge.norm(stage.palms[side][0][a:b]-spot[a:b]).max(), .01)
                    elbow = stage.joint(side.capitalize()+"ForeArm")-stage.joint("Chest")
                    self.assertGreater((stage.turn("Chest")[:, :, 2]*elbow).sum(axis=1).min(), -.1)
                    foot = solver.points(stage.tracks, stage.sk, side+"-foot")
                    contacts = [c for c in keys["contacts"] if c["joint"] == side+"-foot"]
                    self.assertEqual(len(contacts), 2 if thing == "pot" else 1)
                    for c in contacts:
                        stance = foot[c["startFrame"]:c["endFrame"]]
                        self.assertLess(judge.norm(stance-stance[0]).max(), .01)
                    if thing == "pot":
                        self.assertGreater(judge.norm(foot[b]-foot[a]), .3)
                        self.assertGreater(judge.norm(stage.palms[side][0][-1]-spot[-1]), .15)
                if thing == "pot":
                    low, high = shapes["stove"].bounds
                    self.assertEqual(high[1], .9)
                    self.assertTrue(np.all((base[b:, [0, 2]] > low[[0, 2]]) & (base[b:, [0, 2]] < high[[0, 2]])))
                    self.assertLess(abs(base[b:, 1]-.9).max(), .01)
                else:
                    self.assertEqual(b, stage.n)
                    self.assertLess(abs(base[a, 1]), .01)
                    self.assertGreater(base[-1, 1], .9)
                    self.assertGreater(stage.root[-1, 1]-stage.root[a, 1], .3)


if __name__ == "__main__":
    unittest.main()
