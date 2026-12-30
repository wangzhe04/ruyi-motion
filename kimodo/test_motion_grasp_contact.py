"""Measured opposition and palm orientation without inferring that any grip bears weight."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_grasp
import motion_grasp_contact as evidence
import motion_keys_solve as solver
import motion_rules
import motion_solids
from test_motion_interaction import stage, standing


def rod(moving=True, ghost=False):
    """Turn the entire hand and handle together, away from the world origin."""
    n = 12
    local, root = standing(n)
    bends = dict(shape="grip", thumb=[1., .5, .3], index=[.45, 1., .65], middle=[.45, 1., .95],
                 ring=[1., .75, .4875], pinky=[.45, 1., .65])
    ids = solver.SIDES["right"]["fingers"]
    local[:, ids.start:ids.stop] = solver.finger_joints("right", bends)
    first = stage(local, root)
    hand = first.turn("RightHand")[0]
    origin = first.palms["right"][0][0]-hand @ [-.01164, .01552, 0.]
    direction = hand[:, 2]*.052
    solid = dict(name="rod", object="load", kind="handle", shape="capsule", radius=.011, ghost=ghost,
                 to=(origin+direction).tolist(), **{"from": (origin-direction).tolist()})
    t = np.arange(n)*float(moving)
    turn = Rotation.from_rotvec(t[:, None]*[.12, -.34, .05]).as_matrix()
    local[:, 0] = turn @ local[:, 0]
    root += t[:, None]*[.04, .02, -.01]
    at = root+turn @ (origin-root[0])
    return stage(local, root, moving={"load": (turn, at)}, homes={"load": origin},
                 objects=[dict(name="load", held=[dict(joint="right-hand", startFrame=0, endFrame=n)])],
                 obstacles=[solid])


def sample(boxes, points, normals, regions, spin=None, valid=True):
    spin = np.eye(3) if spin is None else spin
    owner = np.repeat(regions, 3)
    n = len(owner)
    points = np.repeat(np.asarray(points), 3, axis=0)
    points[:, 2] = np.tile([-.002, 0., .002], n//3)
    points = (points @ spin.T)[None]
    normals = (np.repeat(np.asarray(normals, float), 3, axis=0) @ spin.T)[None]
    st = SimpleNamespace(turned=spin[None, None])
    skin = SimpleNamespace(normals_at=lambda _: normals)
    local = points @ spin
    gaps = np.stack([piece.distance(local) for piece in boxes])
    with patch.object(evidence, "_regions", return_value=owner), patch.object(evidence.motion_skin, "_every", return_value=skin):
        return evidence.collect(st, "left-hand", slice(None), boxes, spin[None], local, gaps.min(axis=0),
                                gaps.argmin(axis=0), np.array([valid])).T


def box(a, b):
    return motion_solids.Solid(dict(name="block", boxMin=[a, -.01, -.01], boxMax=[b, .01, .01]))


class Contact(unittest.TestCase):
    def test_origin_solid_is_at_authored_home_even_on_a_distant_carrier(self):
        s = rod()
        turn, at = s.moving["load"]
        # At frame 5 the moving origin is inside the *written* position of
        # the decoy. Both solids actually move, so the rod remains at origin.
        at += [100., 0., 0.]
        decoy = dict(object="load", name="tip", boxMin=(at[5]-.04).tolist(), boxMax=(at[5]+.04).tolist())
        s.obstacles = [decoy, *s.obstacles]
        s.placed = motion_solids.Placed(s.obstacles, s.moving, s.homes)
        study = motion_grasp.Study(s, window=(5, 9))
        self.assertEqual([p.name for p in study.measure("load", "right-hand")["parts"]], ["tip", "rod"])
        row = evidence.observe(study)[0]
        self.assertEqual(row["originSolid"], "rod")
        self.assertAlmostEqual(row["originMetres"], -.011)
        for solid in s.placed:
            local = s.placed.local(solid, at[:, None])[:, 0]
            np.testing.assert_allclose(local, np.tile(s.homes["load"], (len(at), 1)))

    def test_real_rotating_hand_keeps_its_prop_local_evidence(self):
        usual, moving = (evidence.observe(motion_grasp.Study(rod(mode), window=(2, 11)))[0] for mode in (False, True))
        self.assertEqual(usual, moving)
        self.assertEqual((moving["startFrame"], moving["endFrame"]), (2, 11))
        self.assertEqual(moving["originSolid"], "rod")
        self.assertAlmostEqual(moving["originMetres"], -.011)
        self.assertAlmostEqual(np.linalg.norm(moving["palmOffsetMetres"]), .0194, places=5)
        self.assertEqual(moving["handleNearFrames"], 9)
        self.assertEqual(moving["opposed120Frames"], 9)
        self.assertEqual(moving["opposed150Frames"], 9)
        self.assertGreaterEqual(moving["maxOpposingDigits"], 2)

    def test_different_parts_and_deep_skin_are_not_opposition(self):
        points = [[-.022, 0., 0.], [.022, 0., 0.]]
        normals = [[1., 0., 0.], [-1., 0., 0.]]
        broad = [box(-.02, .02)]
        split = [box(-.02, -.012), box(.012, .02)]
        self.assertEqual(sample(broad, points, normals, [1, 2])[3][0], 1)
        self.assertEqual(sample(split, points, normals, [1, 2])[2][0], 0)
        self.assertEqual(sample(broad, points, normals, [1, 2], valid=False)[2][0], 0)
        self.assertEqual(sample(broad, points, normals[::-1], [1, 2])[2][0], 0)
        self.assertEqual(sample(broad, points, normals, [0, 2])[2][0], 0)

    def test_upward_palm_is_distinct_from_a_hand_on_top(self):
        args = [box(-.02, .02)], [[0., -.012, 0.]], [[0., 1., 0.]], [0]
        self.assertTrue(sample(*args)[4][0])
        self.assertFalse(sample(*args, spin=Rotation.from_euler("x", 180, degrees=True).as_matrix())[4][0])
        self.assertFalse(sample(*args, valid=False)[4][0])

    def test_ghost_does_not_prove_contact(self):
        self.assertIn("unmeasured", evidence.observe(motion_grasp.Study(rod(ghost=True)))[0])

    def test_explicit_touch_can_have_no_attachment(self):
        scene = rod()
        scene.objects[0].pop("held")
        touch = dict(object="load", joint="right-hand", startFrame=2, endFrame=12)
        with motion_rules.by(18):
            self.assertIsNone(motion_grasp.Study(scene, [touch], collect=True).report())
        with motion_rules.by(19):
            self.assertIsNone(motion_grasp.Study(scene, [touch]).report())
            study = motion_grasp.Study(scene, [touch, touch], window=(1, 9), collect=True)
            with patch.object(motion_grasp, "_points", wraps=motion_grasp._points) as sampled:
                result = study.report()
                self.assertEqual(study.test(touch)["withinFrames"], 10)
                sampled.assert_called_once()
            self.assertFalse(result["holds"])
            self.assertEqual(len(result["contacts"]), 1)
            self.assertEqual(result["contacts"][0]["opposed150Frames"], 7)

    def test_patch_failure_cannot_damage_basic_measurements(self):
        scene = rod()
        with motion_rules.by(19):
            before = motion_grasp.Study(scene).report()
            with patch.object(evidence, "collect", side_effect=ValueError("no normals")):
                after = motion_grasp.Study(scene, collect=True).report()
        self.assertIn("unmeasured", after.pop("contacts")[0])
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
