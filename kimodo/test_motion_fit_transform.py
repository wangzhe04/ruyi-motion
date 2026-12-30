"""Coordinates, anatomical sides and half-open checks when a performance moves as one."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import motion_fit
import motion_fit_solve as fit
import motion_grasp_fit
import motion_grasp_offset
import motion_keys
import motion_mirror
import motion_rules
import motion_task
from test_motion_fit import fitted, sitting
from test_motion_grasp_offset import rotated, shifted
from test_motion_keys import SK


def goals():
    binding = dict(object="left-box", joint="left-hand", startFrame=0, endFrame=42)
    return dict(frames=101, groundMetres=.06, poses=[
        dict(frame=0, pelvis=dict(position=[0., 1., 0.], yawDegrees=10.),
             leftHand=dict(position=[.2, 1.1, .4]), way="auto"), dict(frame=100)],
        objects=[dict(name="left-box", origin=[.2, 1.1, .4], held=[
            dict(joint="left-hand", startFrame=0, endFrame=42, gripOffsetMetres=[.012, 0., .016]),
            dict(joint="right-hand", startFrame=42, endFrame=101)])],
        contacts=[dict(joint="left-foot", startFrame=0, endFrame=42)],
        surfaceChecks=[dict(part="left-foot", surface="ground", startFrame=0, endFrame=42),
                       dict(part="left-hand", surface="right-wall", startFrame=1, endFrame=42),
                       dict(part="either-knee", surface="ground", startFrame=42, endFrame=43),
                       dict(solid="left-box", surface="ground", startFrame=85, endFrame=101)],
        taskChecks=dict(
            solids=["left-box", "right-wall"], holds=[binding, dict(binding, joint="right-hand", startFrame=42, endFrame=101)],
            touches=[dict(binding, startFrame=39)],
            supports=[dict(object="left-box", surface="ground", via=["left-stand"], startFrame=42, endFrame=101)],
            places=[dict(joint="left-hand", frame=42, position=[.2, 1.1, .4]),
                    dict(object="left-box", frame=100, position=[-.4, 1., .5])],
            facing=[dict(frame=42, yawDegrees=75.)], steps=[dict(startFrame=0, endFrame=101, count=3, evidence="travel")]))


def looks(pace):
    return [SimpleNamespace(names=["Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot"],
                            xyz=np.linspace(0., far, 101)[:, None, None]*np.ones((1, 5, 1))*[1., 0., 0.])
            for far in (5., 5.*pace)]


def span(row):
    return row["startFrame"], row["endFrame"]


class Scene(unittest.TestCase):
    def setUp(self):
        self.enterContext(motion_rules.by(20))

    def test_side_names_belong_to_limbs_only_and_mirroring_twice_is_exact(self):
        request = goals()
        kept = deepcopy(request)
        seen = motion_fit.mirror(request)
        self.assertEqual(motion_mirror.request(request), seen)
        self.assertEqual(motion_fit.mirror(seen), kept)
        self.assertEqual(request, kept)
        self.assertEqual(seen["poses"][0]["way"], "auto")
        self.assertEqual([r.get("part") for r in seen["surfaceChecks"]], ["right-foot", "right-hand", "either-knee", None])
        self.assertEqual(seen["surfaceChecks"][1]["surface"], "right-wall")
        self.assertEqual(seen["surfaceChecks"][3]["solid"], "left-box")
        checks = seen["taskChecks"]
        for field in ("supports", "solids", "steps"):
            self.assertEqual(checks[field], request["taskChecks"][field])
        for field in ("holds", "touches", "places"):
            self.assertEqual(checks[field][0]["joint"], "right-hand")
        self.assertEqual(checks["places"][1]["position"], [.4, 1., .5])
        self.assertEqual(checks["facing"][0]["yawDegrees"], -75.)
        self.assertEqual(seen["objects"][0]["held"][0]["gripOffsetMetres"], [-.012, 0., .016])

    def test_world_places_and_facing_follow_the_scene_while_the_grip_is_a_vector(self):
        request = goals()
        kept = deepcopy(request)
        moved = motion_fit.moved(request, [2., .35, -.2], 90.)
        self.assertEqual(request, kept)
        self.assertEqual(moved["groundMetres"], .41)
        self.assertEqual(moved["taskChecks"]["places"][0]["position"], [2.4, 1.45, -.4])
        self.assertEqual(moved["taskChecks"]["facing"][0]["yawDegrees"], 165.)
        self.assertEqual(moved["surfaceChecks"], request["surfaceChecks"])
        self.assertEqual(moved["poses"][0]["way"], "auto")
        np.testing.assert_allclose(moved["objects"][0]["held"][0]["gripOffsetMetres"], [.016, 0., -.012], atol=1.e-12)
        restored = motion_fit.homeward(moved, dict(position=[2., .35, -.2], yawDegrees=90.))
        self.assertEqual(restored["taskChecks"], kept["taskChecks"])
        for yaw in (32., -48., 199.):
            after = motion_fit.moved(request, [0., 0., 0.], yaw)
            delta = after["objects"][0]["held"][0]["gripOffsetMetres"]
            self.assertAlmostEqual(np.linalg.norm(delta), .02, places=13)

    def test_a_turned_prop_keeps_its_track_and_its_adjustment_changes_axes_once(self):
        source = rotated()
        source["layers"] = dict(alive=0.)
        delta = [.007, -.002, .004]
        reference = None
        for yaw, mirror in ((0., False), (57., False), (-35., True)):
            rotation = Rotation.from_euler("y", yaw, degrees=True).as_matrix() @ np.diag([-1. if mirror else 1., 1., 1.])

            def transform(x):
                return motion_fit.moved(motion_fit.mirror(x) if mirror else x, [.3, .12, -.1], yaw)

            before, after = [motion_grasp_fit._Take(transform(x), SK).stage for x in (source, shifted(source, delta))]
            motion_grasp_offset._drift(before, after)
            side = "right" if mirror else "left"
            actual = after.palms[side][0]-before.palms[side][0]
            spin = before.moving["load"][0]
            np.testing.assert_allclose(actual[7:17], spin[7:17] @ (rotation @ delta), atol=2.e-6)
            if reference is None:
                reference = actual[7]
            np.testing.assert_allclose(actual[7], rotation @ reference, atol=2.e-6)

    def test_a_world_goal_does_not_move_to_hide_the_effect_of_a_different_seat(self):
        request = sitting(taskChecks=dict(places=[dict(joint="pelvis", frame=36, position=[.15, .55, .2])]),
                          surfaceChecks=[dict(part="right-foot", surface="ground", startFrame=0, endFrame=60)])
        spec = dict(preset="chair", measures=dict(seatHeight=.56), side="right", position=[1., .3, 2.], yawDegrees=90.)
        new = fitted(request, spec, rounds=0, retime=False).finished()
        self.assertEqual(new["taskChecks"]["places"][0]["position"], [1.2, .85, 2.15])
        self.assertEqual(new["surfaceChecks"][0]["part"], "left-foot")

    def test_windows_follow_handoffs_isolated_releases_and_single_frames(self):
        request = goals()
        kept = deepcopy(request)
        now, told = fit.retimed(request, *looks(1.6))
        self.assertEqual(request, kept)
        self.assertEqual(told, dict(before=101, after=136))
        task = now["taskChecks"]
        motion_task.validate(now, 136)
        self.assertEqual([span(row) for row in task["holds"]], [(0, 57), (57, 136)])
        self.assertEqual(task["touches"][0]["endFrame"], 57)
        self.assertEqual(span(task["supports"][0]), (57, 136))
        self.assertEqual(span(task["steps"][0]), (0, 136))
        self.assertEqual([r["frame"] for r in task["places"]], [57, 135])
        self.assertEqual(task["facing"][0]["frame"], 57)
        checks = now["surfaceChecks"]
        self.assertEqual(span(checks[0]), span(now["contacts"][0]))
        self.assertEqual(checks[0]["endFrame"], 56)
        self.assertEqual(checks[1]["endFrame"], now["objects"][0]["held"][0]["endFrame"])
        self.assertEqual(span(checks[2]), (57, 58))
        self.assertEqual(checks[3]["endFrame"], 136)
        self.assertEqual(task["steps"][0]["evidence"], "travel")
        self.assertEqual(task["steps"][0]["count"], 3)

    def test_compression_cannot_merge_distinct_samples(self):
        request = goals()
        request["taskChecks"]["places"][0]["frame"] = 3
        request["taskChecks"]["facing"][0]["frame"] = 4
        now, told = fit.retimed(request, *looks(.5))
        self.assertIs(now, request)
        self.assertEqual(told, {})

    def test_a_filled_way_and_its_check_move_together(self):
        point = [-.17, .20, .35]
        request = dict(poses=[dict(frame=0), dict(frame=45, way="kneel", rightHand=dict(position=point)),
                              dict(frame=90, way="stand")],
                       taskChecks=dict(places=[dict(frame=45, joint="right-hand", position=point)]))
        expanded = fit.whole(request)
        self.assertFalse(any("way" in row for row in expanded["poses"]))
        self.assertTrue(any("pelvis" in row for row in expanded["poses"]))
        seen = motion_fit.moved(motion_fit.mirror(expanded), [1., 0., 2.], 90.)
        result, told = fit.retimed(seen, *looks(1.4))
        self.assertTrue(told)
        check = result["taskChecks"]["places"][0]
        hand = next(pose["leftHand"] for pose in result["poses"] if pose["frame"] == check["frame"])
        self.assertEqual(check["joint"], "left-hand")
        self.assertEqual(check["position"], hand["position"])
        self.assertEqual(check["position"], [1.35, .20, 1.83])

    def test_compression_cannot_move_a_lock_into_a_grip_ramp(self):
        request = shifted(rotated(), [.006, -.002, .001])
        request["contacts"] = [dict(joint="left-hand", startFrame=0, endFrame=2)]
        motion_grasp_offset.validate(request)
        result, told = fit.retimed(request, *looks(.5))
        self.assertIs(result, request)
        self.assertEqual(told, {})

    def test_legacy_rules_do_not_rewrite_promises(self):
        request = goals()
        with motion_rules.by(19):
            flipped = motion_fit.mirror(request)
            for row in (flipped, motion_mirror.request(request), motion_fit.moved(request, [1., .2, 0.], 30.),
                        fit.retimed(request, *looks(1.6))[0]):
                for key in ("surfaceChecks", "taskChecks"):
                    self.assertEqual(row[key], request[key])
                self.assertEqual(row["objects"][0]["held"][0]["gripOffsetMetres"], [.012, 0., .016])


if __name__ == "__main__":
    unittest.main()
