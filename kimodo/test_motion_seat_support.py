"""Physical seat support, distinct from leaning against something and an unfulfilled authorship hint."""
import unittest
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

import motion_interaction as interaction
import motion_rules
import motion_seat_support as support
from motion_around import Stage
from test_motion_interaction import stage


def shelf(top=.46, **changes):
    return dict(dict(name="stool", boxMin=[-.23, top-.09, -.22], boxMax=[.23, top, .17]), **changes)


@lru_cache(maxsize=1)
def sitting():
    from motion_keys_solve import solve
    pose = dict(frame=0, pelvis=dict(position=[0., .55, 0.]), pose=dict(preset="seated"),
                leftFoot=dict(position=[.12, 0., .30]), rightFoot=dict(position=[-.12, 0., .30]))
    return solve(dict(poses=[pose], layers=dict(alive=0)), None, 20, {})[:2]


def seated(*obstacles, height=.55, poses=(), lift=0., size=1.):
    r, root = sitting()
    p = root.copy()
    p[:, 1] += lift+height-.55
    return stage(r, p, obstacles=list(obstacles), poses=list(poses), size=size)


def mask(what, version=17):
    with motion_rules.by(version):
        scene = interaction.Scene(what)
        carrying = scene.carried()[1]
        return carrying, scene.seat_support


class Chairs(unittest.TestCase):
    def test_a_low_stool_a_soft_sofa_and_a_high_back_keep_the_seat(self):
        back = dict(name="back", boxMin=[-.26, .4, -.2], boxMax=[.26, 1.4, -.095], kind="back")
        for what in (seated(shelf(.26), height=.35), seated(shelf(.51, soft=.08)), seated(shelf(), back),
                     seated(dict(name="bench", kind="seat", shape="cylinder", **{"from": [0., .34, 0.], "to": [0., .46, 0.], "radius": .2}))):
            row, physical = mask(what)
            self.assertTrue(row.all(), physical.state)
            self.assertTrue((physical.state == support.SEATED).all())

    def test_a_wall_or_only_a_backrest_has_no_seat_surface(self):
        for solid in (dict(name="back", boxMin=[-.26, .4, -.2], boxMax=[.26, 1.4, -.095], kind="back"),
                      dict(name="door", boxMin=[.09, .0, -.3], boxMax=[.16, 1.6, .3], kind="panel")):
            what = seated(solid)
            self.assertTrue(mask(what, 16)[0].all())
            self.assertFalse(mask(what)[0].any())

    def test_a_false_seat_declaration_does_not_hold_the_pelvis_up(self):
        hint = [dict(frame=0, support=["pelvis@stool"])]
        for what in (seated(shelf(), poses=hint, lift=.30), seated(shelf(ghost=True), poses=hint), seated(poses=hint)):
            self.assertTrue(mask(what, 16)[0].all())
            self.assertFalse(mask(what)[0].any())
        self.assertTrue((mask(seated(poses=hint))[1].state == support.UNKNOWN).all())

    def test_moving_turned_seat_and_body_agree_in_scene_space(self):
        for size in (.7, 1.4):
            box = shelf(.46*size, object="platform", turn=[0., 20., 0.])
            what = seated()
            t = np.linspace(0., 1., what.n)
            turn = Rotation.from_euler("y", t[:, None]*125., degrees=True).as_matrix()
            shift = np.stack([.5*t, .4*t, -.8*t], axis=1)
            xyz = what.xyz @ turn.swapaxes(1, 2)+shift[:, None]/size
            tracks = dict(posed_joints=xyz, global_rot_mats=turn[:, None] @ what.turned)
            ride = Stage(tracks, what.sk, size=size, obstacles=[box], moving={"platform": (turn, shift)}, homes={"platform": np.zeros(3)})
            self.assertTrue(support.measure(ride).seated.all())
            shift[:, 1] -= .25
            self.assertFalse(support.measure(ride).seated.any())

    def test_borderline_contact_can_bridge_a_short_gap_but_cannot_extend_a_sit(self):
        level = seated(shelf())
        p = support.patch().points_at(level.turned[:1], level.xyz[:1])[0]
        h = .46+.026-p[:, 1].min()
        lift = np.zeros(level.n)
        lift[:3] = lift[-3:] = lift[8:10] = h
        what = seated(shelf(), lift=lift)
        measured = support.measure(what)
        self.assertTrue((measured.state[lift != 0] == support.UNKNOWN).all(), measured.state)
        self.assertTrue(measured.seated[3:-3].all())
        self.assertFalse(measured.seated[:3].any() or measured.seated[-3:].any())

    def test_a_nearby_step_may_hold_the_knee_without_holding_the_pelvis(self):
        step = shelf(.45, name="step", kind="floor", boxMin=[-.25, .36, .30], boxMax=[.25, .45, .55])
        what = seated(step)
        self.assertTrue(mask(what, 16)[0].all())
        self.assertFalse(mask(what)[0].any())


if __name__ == "__main__":
    unittest.main()
