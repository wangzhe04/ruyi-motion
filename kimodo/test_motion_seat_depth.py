"""Seat contact does not grant immunity to excessive depth. No changes to animation or earlier scores."""
from copy import deepcopy
import json
import unittest

from jsonschema import validate
import numpy as np
from scipy.spatial.transform import Rotation

from motion_around import Stage
import motion_focus
import motion_fit_solve
import motion_keys
import motion_mirror
import motion_picture_issues
import motion_rules
import motion_seat_depth as depth
import motion_seat_support as support
import motion_task
from test_motion_keys import KeyTests
from test_motion_focus import job
from test_motion_seat_support import seated, shelf


def seat(**kwargs):
    return dict(shelf(.45, kind="seat", soft=.02, boxMin=[-.23, .4, -.22]), **kwargs)


def check(a=0, b=20, name="stool"):
    return dict(solid=name, startFrame=a, endFrame=b)


def run(stage, *goals):
    return depth.inspect_seats(stage, goals or [check()], scan=True)


class SeatGeometry(unittest.TestCase):
    def test_touch_event_is_not_the_depth_check(self):
        s = seated(seat())
        self.assertTrue(support.measure(s).seated.all())
        (row,), (alert,) = run(s)
        self.assertFalse(row["passed"])
        self.assertEqual((row["measuredFrames"], row["throughFrames"], row["deepFrames"], row["withinFrames"]), (20, 20, 20, 0))
        self.assertEqual((alert["startFrame"], alert["endFrame"], alert["throughFrames"]), (0, 20, 20))
        self.assertEqual(row["peak"]["signedMetres"], alert["signedMetres"])
        self.assertAlmostEqual(alert["excessMetres"], -alert["signedMetres"]-.025)
        sheet, = motion_picture_issues.seats(s)
        self.assertEqual(sheet["frame"], row["frame"])
        self.assertIn("past underside", sheet["text"])
        self.assertAlmostEqual(sheet["seatTop"][1], .45)
        self.assertAlmostEqual((sheet["at"]-sheet["seatTop"])[1], alert["signedMetres"], places=5)
        with motion_rules.by(39):
            self.assertEqual(motion_picture_issues.seats(s), [])

    def test_too_deep_clean_and_too_high_do_not_cancel_each_other(self):
        lift = np.r_[np.full(3, .056), np.full(12, .085), np.full(5, .15)]
        s = seated(seat(), lift=lift)
        tests, review = run(s, check(3, 15), check(3, 16), check(), check(1, 2))
        good, high, all_rows, one = tests
        self.assertTrue(good["passed"])
        self.assertEqual(good["withinFrames"], 12)
        self.assertEqual((high["passed"], high["missedFrames"], high["frame"]), (False, 1, 15))
        self.assertGreater(high["thirdMetres"], .005)
        self.assertEqual((all_rows["deepFrames"], all_rows["throughFrames"], all_rows["missedFrames"]), (3, 0, 5))
        self.assertEqual((one["frame"], one["measuredFrames"]), (1, 1))
        self.assertEqual((review[0]["startFrame"], review[0]["endFrame"]), (0, 3))
        json.dumps(tests, allow_nan=False)

    def test_a_soft_layer_cannot_hide_a_thin_board(self):
        (thin,), _ = run(seated(seat(soft=.12)))
        (thick,), _ = run(seated(seat(soft=.12, boxMin=[-.23, .27, -.22])))
        self.assertFalse(thin["passed"])
        self.assertEqual(thin["throughFrames"], 20)
        self.assertTrue(thick["passed"])

    def test_a_patch_completely_through_a_board_is_not_lost_to_the_contact_band(self):
        stage = seated(seat(soft=0, boxMin=[-.04, .449, -.04], boxMax=[.04, .45, .04]))
        with motion_rules.by(41):
            (before,), old = run(stage)
            self.assertEqual((before["throughFrames"], old), (20, []))
        (after,), (risk,) = run(stage)
        self.assertEqual(before, after)
        self.assertEqual(risk["throughFrames"], 20)
        self.assertEqual(risk["signedMetres"], after["peak"]["signedMetres"])
        self.assertEqual(depth.inspect_seats(stage, [], scan=True)[1], [risk])
        self.assertEqual(depth.inspect_seats(stage, [check()], scan=False), ([after], []))

    def test_off_seat_underneath_and_ghost(self):
        for shape in [seat(boxMin=[.42, .4, -.2], boxMax=[.6, .45, .2]), seat(boxMin=[-.2, .8, -.2], boxMax=[.2, .85, .2])]:
            (row,), review = run(seated(shape))
            self.assertEqual((row["missedFrames"], row["throughFrames"], review), (20, 0, []))
        for s in [seated(), seated(seat(ghost=True)), seated(seat(), seat()), seated(seat(object="missing"))]:
            (row,), review = run(s)
            self.assertEqual((row["passed"], row["measuredFrames"], review), (None, 0, []))

    def test_both_ends_of_a_cylinder_and_an_unknown_cap(self):
        cylinder = dict(shape="cylinder", radius=.25, name="stool", soft=.02, kind="seat")
        for a, b in [(.4, .45), (.45, .4)]:
            shape = dict(cylinder, **{"from": [0, a, 0], "to": [0, b, 0]})
            (sinks,), (issue,) = run(seated(shape))
            self.assertEqual(sinks["throughFrames"], 20)
            self.assertAlmostEqual(issue["thicknessMetres"], .05)
            (ok,), review = run(seated(shape, height=.635))
            self.assertTrue(ok["passed"])
            self.assertFalse(review)
        cross = dict(cylinder, **{"from": [-.2, .2, 0], "to": [.2, .2, 0]})
        (row,), _ = run(seated(cross))
        self.assertIsNone(row["passed"])

    def test_normal_distance_in_a_moving_scaled_frame(self):
        base = seated()
        for size in (.7, 1.4):
            t = np.linspace(0., 1., base.n)
            turn = Rotation.from_euler("yx", np.stack([t*125, t*12], axis=1), degrees=True).as_matrix()
            origin = np.array([2.1, -.3, .7])
            translation = np.stack([.3*t, -.4*t, t*.2], axis=1)
            p = (base.xyz*size) @ turn.swapaxes(1, 2)+translation[:, None]
            tracks = dict(posed_joints=p/size, global_rot_mats=turn[:, None] @ base.turned)
            shape = seat(object="lift", boxMin=(np.array([-.23, .4, -.22])*size+origin).tolist(),
                         boxMax=(np.array([.23, .45, .17])*size+origin).tolist(), soft=.02*size)
            s = Stage(tracks, base.sk, size=size, obstacles=[shape], moving={"lift": (turn, translation)}, homes={"lift": origin})
            (row,), _ = run(s)
            self.assertEqual(row["throughFrames"], 20)
            contact, top = depth.locate(s, s.placed.solids[0], 19)
            self.assertAlmostEqual(((top-translation[-1]) @ turn[-1])[1], .45*size)
            self.assertAlmostEqual((top-contact) @ turn[-1, :, 1], -row["peak"]["signedMetres"], places=5)

    def test_explicit_window_only_no_automatic_scoring(self):
        s = seated(seat())
        with motion_rules.by(40):
            automatic = motion_task.report(s, {"passed": True}, {}, {}, scan_seats=True)
        self.assertIsNone(automatic["declaredPassed"])
        self.assertTrue(automatic["geometryPassed"])
        self.assertEqual(automatic["review"][0]["kind"], "seatDepth")
        wish = dict(taskChecks=dict(seats=[check(5, 13)]))
        result = {}
        motion_task.independently(s, wish, result, 5, 13)
        self.assertEqual(result["task"]["checks"]["seats"][0]["throughFrames"], 8)
        with self.assertRaisesRegex(ValueError, "analysis window"):
            motion_task.independently(s, wish, {}, 6, 13)

    def test_requests_and_shared_boundaries(self):
        rows = [check(0, 3, "left-side"), check(3, 5, "left-side")]
        checks = dict(seats=rows)
        validate(checks, motion_task.SCHEMA)
        request = dict(taskChecks=checks)
        motion_task.validate(request, 5)
        mirrored = motion_mirror.request(dict(request, poses=[dict(frame=0)]))
        self.assertEqual(mirrored["taskChecks"], checks)
        self.assertIsNot(mirrored["taskChecks"]["seats"], rows)
        with motion_rules.by(39), self.assertRaisesRegex(ValueError, "40"):
            motion_task.validate(request, 5)
        for bad in [[], [dict(check(), solid=" ")], [dict(check(), solid=2)], [check(0, 0)], [check(1, 21)], [check()]*9]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                motion_task.validate(dict(taskChecks=dict(seats=bad)), 20)
        result = deepcopy(request)
        self.assertTrue(motion_fit_solve._checks(result, request, lambda f: 2*f, 10))
        self.assertEqual(result["taskChecks"]["seats"], [check(0, 6, "left-side"), check(6, 9, "left-side")])

    def test_focus_keeps_pelvis_constraints_and_names_the_failed_solid(self):
        s = seated(seat())
        goals = dict(places=[dict(joint="pelvis", frame=8, position=s.root[8].tolist())], seats=[check(7, 10)])
        status = job()
        task = motion_task.report(s, {"passed": True}, goals, {}, scan_seats=True)
        status["result"]["keys"].update(task=task, rules=40)
        source = deepcopy(status)
        answer = motion_focus.show(status, "focus")
        self.assertEqual(status, source)
        self.assertEqual(answer["seatHint"]["pelvisPlaceFrames"], [8])
        self.assertTrue(answer["geometryPassed"])
        self.assertFalse(answer["task"]["declaredPassed"])
        self.assertIn("stool", [r.get("part") for r in answer["failed"] if r["code"] == "task_seats"])
        self.assertLessEqual(motion_focus.size(answer), motion_focus.LIMIT)


class SeatReceipts(KeyTests):
    def test_replay_and_no_motion_change(self):
        inputs = dict(poses=[dict(frame=0, pelvis=dict(position=[0., .55, 0.]), pose=dict(preset="seated"),
                                  leftFoot=dict(position=[.12, 0., .30]), rightFoot=dict(position=[-.12, 0., .30]))],
                      frames=20, layers=dict(alive=0), obstacles=[seat()])
        with motion_rules.by(39):
            legacy, original, _ = self.author(**inputs)
        motion_keys.verify(original, inputs, legacy)
        self.assertFalse(any(r.get("kind") == "seatDepth" for r in legacy["keys"]["task"].get("review", ())))
        asked = dict(inputs, taskChecks=dict(seats=[check()]))
        result, data, _ = self.author(**asked)
        for field in ("local_rot_mats", "root_positions", "foot_contacts"):
            np.testing.assert_array_equal(data[field], original[field])
        keys = result["keys"]
        self.assertEqual(legacy["keys"]["interaction"], keys["interaction"])
        self.assertFalse(keys["task"]["declaredPassed"])
        self.assertEqual(keys["task"]["checks"]["seats"][0]["throughFrames"], 20)
        motion_keys.verify(data, asked, result, new=True)
        result["keys"]["task"]["checks"]["seats"][0]["throughFrames"] -= 1
        with self.assertRaises(ValueError):
            motion_keys.verify(data, asked, result, new=True)
