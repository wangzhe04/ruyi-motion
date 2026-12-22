import unittest

import numpy as np

import motion_solids
from motion_solids import Placed, Solid

ROWS = dict(
    box=dict(name="b", boxMin=[-.2, .1, -.4], boxMax=[.3, .5, .1]),
    turned=dict(name="t", boxMin=[-.2, .1, -.4], boxMax=[.3, .5, .1], turn=[20, 35, -10]),
    capsule=dict(name="c", shape="capsule", radius=.07, **{"from": [0, .1, 0], "to": [.3, .8, .2]}),
    cylinder=dict(name="y", shape="cylinder", radius=.2, **{"from": [0, .1, 0], "to": [.1, .5, .1]}),
    ring=dict(name="r", shape="ring", center=[0, 1, 0], axis=[0, .5, 1], radius=.19, thickness=.03),
    convex=dict(name="h", shape="convex", points=[[0, 0, 0], [.4, 0, 0], [0, 0, .5], [.4, 0, .5], [.1, .6, .1], [.3, .6, .2]]))


def crowd(solid, count=900, seed=1):
    low, high = solid.bounds
    spots = np.random.default_rng(seed).uniform(low-.15, high+.15, (count, 3))
    # Farther away than this the distance of a hull is only a lower bound.
    return spots[solid.distance(spots) < .29]


class SolidsTest(unittest.TestCase):
    def test_distances_agree_with_the_surface_that_is_drawn(self):
        import trimesh
        for name, row in ROWS.items():
            with self.subTest(name):
                solid = Solid(row)
                points, faces = solid.mesh()
                triangles = [[face[0], face[k], face[k+1]] for face in faces for k in range(1, len(face)-1)]
                mesh = trimesh.Trimesh(points, triangles, process=True)
                self.assertTrue(mesh.is_watertight and mesh.volume > 0, name)      # closed, and its faces look outwards
                spots = crowd(solid)
                near, far, _ = trimesh.proximity.closest_point(mesh, spots)
                inside = _inside(mesh, spots)
                gap = solid.distance(spots)
                real = np.where(inside, -far, far)
                # Round things are drawn with flat sides, so the drawing lies a little inside of them.
                self.assertLess(np.abs(gap-real).max(), .008 if solid.shape in ("capsule", "cylinder", "ring") else 1e-6)

    def test_the_way_out_ends_on_the_surface(self):
        for name, row in ROWS.items():
            with self.subTest(name):
                solid = Solid(row)
                spots = crowd(solid, seed=2)
                at, gap = solid.surface(spots), solid.distance(spots)
                self.assertLess(np.abs(solid.distance(at)).max(), 1e-6)
                self.assertLess(np.abs(np.linalg.norm(at-spots, axis=1)-np.abs(gap)).max(), 1e-6)
                away = spots+solid.out(spots)*.01
                self.assertTrue((solid.distance(away) > gap+.0099-1e-6).mean() > .97)

    def test_a_turned_box_turns_as_a_pelvis_does(self):
        import motion_keys_solve as solver
        row = ROWS["turned"]
        pitch, yaw, roll = row["turn"]
        self.assertLess(np.abs(motion_solids.turned(row["turn"])-solver.body(yaw, pitch, roll)).max(), 1e-9)
        straight, same = Solid(ROWS["box"]), Solid(dict(ROWS["box"], turn=[0, 0, 0]))
        self.assertLess(np.abs(straight.corners-same.corners).max(), 1e-12)
        self.assertLess(np.abs(straight.bounds[0]-ROWS["box"]["boxMin"]).max(), 1e-12)

    def test_moved_carries_every_shape_along(self):
        for name, row in ROWS.items():
            with self.subTest(name):
                there = Solid(motion_solids.moved(row, (.5, 0., -1.), 40.))
                spots = crowd(Solid(row))
                spun = spots @ motion_solids.turned((0., 40., 0.)).T+(.5, 0., -1.)
                self.assertLess(np.abs(there.distance(spun)-Solid(row).distance(spots)).max(), 1e-5)

    def test_a_carried_solid_is_asked_where_it_is(self):
        row = dict(ROWS["box"], object="door")
        turn = motion_solids.turned((0., 90., 0.))
        placed = Placed([row], dict(door=(np.array([np.eye(3), turn]), np.array([[0., 0, 0], [1., 0, 0]]))), dict(door=np.zeros(3)))
        spots = crowd(Solid(row), 50)
        both = np.stack([spots, spots @ turn.T+(1., 0, 0)])
        gap = placed.solids[0].distance(placed.local(placed.solids[0], both))
        self.assertLess(np.abs(gap[0]-gap[1]).max(), 1e-9)

    def test_what_has_no_volume_or_foreign_fields_is_refused_in_words(self):
        for row, words in ((dict(shape="convex", points=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]), "one plane"),
                           (dict(shape="capsule", radius=.1), "needs from, to"), (dict(ROWS["box"], radius=1), "has no radius"),
                           (dict(ROWS["capsule"], turn=[0, 0, 0]), "has no turn"), (dict(ROWS["ring"], thickness=.5), "thickness"),
                           (dict(ROWS["ring"], axis=[0, 0, 0]), "axis"), (dict(ROWS["cylinder"], to=[0, .1, 0]), "length"),
                           (dict(boxMin=[0, 0, 0], boxMax=[0, 1, 1]), "smaller than boxMax"), ({}, "needs boxMin, boxMax")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                motion_solids.validate(dict(row, name="x"), "obstacles[0]")
        for row in ROWS.values():
            motion_solids.validate(row, "obstacles[0]")

    def test_the_schema_takes_every_shape_and_nothing_else(self):
        from jsonschema import ValidationError, validate
        import motion_readback
        validate(list(ROWS.values())+[dict(ROWS["box"], soft=.06, kind="seat", ghost=True, object="door")], motion_readback.OBSTACLES)
        for row in (dict(ROWS["box"], shape="blob"), dict(ROWS["box"], soft=2), dict(ROWS["box"], colour="red"), dict(boxMin=[0]*3, boxMax=[1]*3)):
            with self.assertRaises(ValidationError):
                validate([row], motion_readback.OBSTACLES)


def _inside(mesh, points):
    """Winding number of a closed mesh around each point. Needs no ray library."""
    a, b, c = (mesh.triangles[None, :, k]-points[:, None] for k in range(3))
    la, lb, lc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
    top = np.einsum("nki,nki->nk", a, np.cross(b, c))
    low = la*lb*lc+(a*b).sum(-1)*lc+(b*c).sum(-1)*la+(c*a).sum(-1)*lb
    return (2*np.arctan2(top, low)).sum(axis=1) > 2*np.pi


if __name__ == "__main__":
    unittest.main()
