"""Advice about the drawing is not a pass, a load test or an animation edit."""
import unittest
from copy import deepcopy

import motion_scene_layout as draw
import motion_rules
import motion_keys
import motion_kit
import plugin


def chair(x=0., h=0., size=1., yaw=0.):
    return dict(groundMetres=h, characterScale=size, poses=[
        dict(frame=f, name="sit", support=["pelvis@base"], pelvis=dict(position=[x,h+.56*size,0.]))
        for f in (0, 26)], obstacles=[dict(name="base", kind="seat", turn=[0.,yaw,0.],
        boxMin=[x-.28*size, h+.4*size, -.24*size], boxMax=[x+.28*size,h+.45*size,.24*size])])


class Seats(unittest.TestCase):
    def test_kit_frame_is_in_local_metres_including_raised_mirrored_seats(self):
        for preset, count in (("chair", 8), ("stool", 5)):
            spec = dict(preset=preset, name="oak", position=[-1., .7, 2.], side="right", yawDegrees=37.)
            req = dict(kits=[spec], groundMetres=.7, characterScale=1.4, poses=[
                dict(frame=f, name="sit", support=["pelvis@oak-seat"], pelvis=dict(anchor="oak-seat")) for f in (0, 26)])
            saved = deepcopy(req)
            with motion_rules.by(37):
                old = motion_kit.expand(req)
            now = motion_kit.expand(req)
            self.assertEqual(req, saved)
            self.assertEqual(old["poses"], now["poses"])
            self.assertTrue(draw.advice(old))
            self.assertFalse(draw.advice(now))
            self.assertEqual(len(now["obstacles"]), count)
            legs = [r for r in now["obstacles"] if r["name"].startswith("oak-leg-")]
            self.assertEqual(len(legs), 4)
            for r in legs:
                self.assertEqual(r["boxMin"][1], .7)
                self.assertEqual(r["boxMax"][1], now["obstacles"][0]["boxMin"][1])
                self.assertEqual(r["turn"], [0.,37.,0.])

    def test_custom_solids_posts_and_separate_chairs(self):
        def frames(spec, *others):
            kit, = motion_kit.Scene(dict(kits=[dict(preset="chair", **spec)], obstacles=others)).kits
            return [r["name"] for r in kit.solids if r.get("kind") == "frame"]
        leg = dict(name="base", boxMin=[-.1,0.,-.1], boxMax=[.1,.4,.1], kind="frame")
        self.assertEqual(frames(dict(solids=[leg])), ["base"])
        self.assertEqual(frames({}, leg), [])
        self.assertEqual(len(frames(dict(position=[1.,0.,0.]), leg)), 6)
        self.assertEqual(len(frames({}, dict(leg, ghost=True))), 6)
        self.assertEqual(len(frames({}, dict(leg, boxMin=[-2.,-.2,-2.], boxMax=[2.,0.,2.]))), 6)
        self.assertFalse(frames(dict(without=["seat"])))
        self.assertEqual(len(frames(dict(without=["seat-back"]))), 4)
        self.assertEqual(len(frames(dict(measures=dict(armrests=1)))), 10)
        info = motion_kit.guide("chair")
        self.assertEqual(info["frameSolids"], frames({}))
        self.assertFalse(frames(dict(without=info["frameSolids"])))
        with motion_rules.by(37):
            self.assertNotIn("frameSolids", motion_kit.guide("chair"))

    def test_visible_connection_is_deliberately_inconclusive(self):
        for s, yaw in ((.4,0), (1.,37), (2.5,-87)):
            a = chair(-1., .7, s, yaw)
            note, = draw.advice(a)
            self.assertEqual((note["frame"], note["seat"]), (0, "base"))
            a["obstacles"].append(dict(name="strut", shape="cylinder", **{"from":[-1.,.7+.2*s,0.]},
                                       to=[-1.,.7+.4*s,0.], radius=.03*s))
            self.assertTrue(draw.advice(a))
            a["obstacles"].append(dict(name="block", boxMin=[-1.1,.7,-.1], boxMax=[-.9,.7+.2*s,.1]))
            self.assertFalse(draw.advice(a))
            a["obstacles"][-1]["ghost"] = True
            self.assertTrue(draw.advice(a))

    def test_abstain_on_unplanned_or_unknown_geometry(self):
        a = chair()
        for row in (dict(ghost=True), dict(object="lift"), dict(kind="back"), dict(boxMin=[]), dict(shape="invalid")):
            self.assertFalse(draw.advice(dict(a, obstacles=[dict(a["obstacles"][0], **row)])))
        for row in (dict(poses=[]), dict(kits=[{}]), dict(poses=[dict(support=["right-foot@base"])])):
            self.assertFalse(draw.advice(dict(a, **row)))

    def test_signed_pitch_yaw_roll_bound_matches_real_solid(self):
        import numpy as np
        import motion_solids
        for yaw in (-180., -55., 87.):
            row = chair(-.2,.41,1.2,yaw)["obstacles"][0]
            row["turn"] = [20., yaw, -14.]
            vertices = motion_solids.Solid(row).corners
            np.testing.assert_allclose(draw._bounds(row), [vertices.min(axis=0), vertices.max(axis=0)], atol=1.e-8)

    def test_planner_and_replay_leave_input_and_score_alone(self):
        a = chair()
        old = deepcopy(a)
        expected = draw.advice(a)
        self.assertEqual(plugin.call("motion_plan", a)["sceneNotes"], expected)
        for version in (29,30):
            with motion_rules.by(version):
                keys = dict(passed=True)
                motion_keys.surface_advice(a, keys)
                self.assertEqual(keys, dict(passed=True, sceneNotes=expected) if version==30 else dict(passed=True))
        self.assertEqual(a, old)


if __name__ == "__main__":
    unittest.main()
