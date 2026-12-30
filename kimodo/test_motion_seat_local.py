"""The local seat correction may not silently change the earlier walk or arm movement."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import motion_seat_local as local


class Locality(TestCase):
    def test_do_not_replan_a_completed_walk_or_cut_a_turn(self):
        seat = SimpleNamespace(first=45, touch=55)
        poses = [dict(frame=f) for f in (0, 20, 40, 51, 68)]
        def plan(pitch):
            return dict(poses=poses, gait=[dict(startFrame=a, endFrame=b, feet=[pitch])
                                         for a, b in ((0, 20), (20, 40), (40, 51))])
        old, new = plan(22), plan(24)
        retained = local.retain_journeys(old, new, seat, [dict(frame=51)])
        self.assertEqual([g["feet"] for g in retained["gait"]], [[22], [22], [24]])
        self.assertEqual([g["feet"] for g in new["gait"]], [[24]]*3)
        edge = local.retain_journeys(old, new, seat, [dict(frame=20)])
        self.assertEqual(edge, new)
        changed = dict(new, poses=poses[1:])
        self.assertIs(local.retain_journeys(old, changed, seat, []), changed)
        new["gait"][0]["endFrame"] = 21
        self.assertIs(local.retain_journeys(old, new, seat, []), new)

    def test_at_every_joint_scaled_and_end_exclusive(self):
        old = SimpleNamespace(xyz=np.zeros((70, 77, 3)), size=.8, names=list(map(str, range(77))))
        new = SimpleNamespace(xyz=old.xyz.copy())
        seat = SimpleNamespace(first=35, touch=44)
        new.xyz[29:, 0, 1] = .075
        new.xyz[28, 51, 0] = .008
        self.assertEqual(local.approach(old, new, seat), dict(approachEndFrame=29, approachPeakMetres=.008))
        new.xyz[2, 33, 2] = .0081
        r = local.approach(old, new, seat)
        self.assertEqual((r["why"], r["frame"], r["joint"]), ("approach", 2, "33"))
        new.xyz[1, 51, 0] = np.nan
        self.assertEqual(local.approach(old, new, seat), dict(why="numeric"))
        self.assertEqual(local.approach(old, new, SimpleNamespace(first=0, touch=5)), {})

    def test_cross_space_path_changes_are_cancelled_and_written_key_is_preserved(self):
        stage = SimpleNamespace(poses=[dict(frame=0, rightHand=dict(position=[.2, .2, .1], space="pelvis")),
                                      dict(frame=52, rightHand=dict(position=[.25, .6, .3]))],
                                size=1.2, n=60, xyz=np.zeros((60, 77, 3)), root=np.zeros((60, 3)), tracks={})
        seat = SimpleNamespace(first=37, touch=46)
        with patch("motion_keys_solve.Solver") as clock, patch("motion_seat_advice._path") as path:
            clock.return_value.arrival.return_value = 2
            path.side_effect = [{"right": np.zeros((60, 3))}, {"right": np.zeros((60, 3))+[.03, 0., 0.]}]
            old = dict(_panelReach={"left": np.full((60, 3), .003)})
            revised, notes = local.localize({}, old, stage, seat)
        self.assertEqual(notes, [dict(joint="right-hand", peakMetres=.036)])
        self.assertNotIn("right", old["_panelReach"])
        np.testing.assert_array_equal(revised["_panelReach"]["left"], old["_panelReach"]["left"])
        a = revised["_panelReach"]["right"]
        self.assertTrue(np.all(a[2] == 0))
        self.assertTrue(np.all(a[3:32, 0] == -.03))
        self.assertTrue(np.all(np.diff(a[31:47, 0]) > 0))
        self.assertTrue(np.all(a[46:] == 0))
