"""Read back the moving load itself. A clear hand does not imply a clear object."""
from copy import deepcopy
import itertools
import re
import unittest

import numpy as np

import motion_findings
import motion_keys
import motion_keys_solve as solver
from motion_load_clearance import collisions, grave, said
import motion_rules
from motion_solids import turned
from test_motion_keys import KeyTests, NAMES, older_legs
from test_motion_way_path import pull


def box(name, center=(0., 0., 0.), half=.05, **options):
    return dict(name=name, boxMin=(np.array(center)-half).tolist(), boxMax=(np.array(center)+half).tolist(), **options)


def motion(x=(0., 0.), yaw=None):
    angles = [0.]*len(x) if yaw is None else yaw
    return np.array([turned((0., y, 0.)) for y in angles]), np.array([[t, 0., 0.] for t in x])


def scene(*obstacles):
    hold = dict(joint="left-hand", startFrame=0, endFrame=2)
    return dict(objects=[dict(name="load", held=[hold])], obstacles=list(obstacles))


class Sweep(unittest.TestCase):
    def test_a_single_frame_window_keeps_the_absolute_frame_and_no_neighbours(self):
        args = scene(box("case", object="load"), box("rail"))
        args["objects"][0]["held"][0].update(startFrame=1, endFrame=6)
        moving = {"load": motion([0., -.3, 0., 0., .3, -.3])}
        row, = collisions(args, moving, 6, window=[3, 4])
        self.assertEqual((row["startFrame"], row["peakFrame"], row["endFrame"]), (3, 3, 4))
        self.assertNotIn("betweenFrames", row)
        self.assertFalse(collisions(args, moving, 6, window=[4, 5]))
        self.assertFalse(collisions(args, moving, 6, window=[3, 3]))

    def test_a_window_never_checks_the_intervals_outside_its_endpoints(self):
        args = scene(box("case", object="load", half=.02), box("rail", half=.02))
        args["objects"][0]["held"][0].update(endFrame=5)
        moving = {"load": motion([-.2, .2, .2, -.2, -.2])}
        self.assertFalse(collisions(args, moving, 5, window=(1, 3)))
        row, = collisions(args, moving, 5, window=(2, 4))
        self.assertEqual((row["startFrame"], row["endFrame"], row["betweenFrames"]), (2, 4, [2, 3]))
        self.assertEqual(row["fraction"], .5)

    def test_translation_across_two_obstacles_between_clear_frames(self):
        args = scene(box("case", object="load", half=.035), box("post", [-.08, 0, 0], .01), box("rail", [.08, 0, 0], .01))
        rows = collisions(args, {"load": motion([-.24, .24])}, 2)
        self.assertEqual([r["obstacle"] for r in rows], ["post", "rail"])
        self.assertEqual([r["fraction"] for r in rows], [.3333, .6667])
        for row in rows:
            self.assertEqual((row["startFrame"], row["endFrame"], row["peakFrame"]), (0, 2, 0))
            self.assertEqual(row["betweenFrames"], [0, 1])
            self.assertEqual(row["depthMetres"], .045)
            self.assertIn(row["obstacle"], row["fix"])

    def test_rotating_tip_at_a_stationary_grip_and_nonzero_origin(self):
        blade = box("blade", [3.2, 0, 0], [.20, .015, .014], object="load")
        args = scene(blade, box("post", [.35, 0., 0.], .02))
        args["objects"][0]["origin"] = [3., 0., 0.]
        self.assertFalse(collisions(args, {"load": motion(yaw=[-55., -55.])}, 2))
        row, = collisions(args, {"load": motion(yaw=[-55., 55.])}, 2)
        self.assertEqual(row["fraction"], .5)
        self.assertGreater(row["depthMetres"], .03)

    def test_moving_solid_uses_its_own_track_and_two_holds_only_count_once(self):
        args = scene(box("tray", object="load"), box("lid", object="other"))
        args["objects"].append(dict(name="other"))
        moving = {"load": motion([-.2, .2]), "other": motion([.2, -.2])}
        original, = collisions(args, moving, 2)
        self.assertEqual((original["otherObject"], original["fraction"]), ("other", .5))
        args["objects"][1]["held"] = [dict(joint="right-hand", startFrame=0, endFrame=2)]
        self.assertEqual(collisions(args, moving, 2), [original])
        args["objects"][1]["held"][0].update(startFrame=1, snap=True)
        self.assertFalse(collisions(args, moving, 2))

    def test_opposite_motion_can_double_the_closing_speed(self):
        args = scene(box("tip", object="load", half=.01), box("tab", object="other", half=.01))
        args["objects"].append(dict(name="other"))
        moving = {"load": motion([-.05, .05]), "other": motion([.05, -.05])}
        row, = collisions(args, moving, 2)
        self.assertEqual((row["fraction"], row["depthMetres"]), (.5, .02))

    def test_limit_keeps_the_deepest_crossings_even_if_late_in_the_scene(self):
        args = scene(box("tray", object="load"), *(box(str(i), [.08-i*.001, 0., 0.]) for i in range(60)))
        rows = collisions(args, {"load": motion()}, 2)
        self.assertEqual([int(r["obstacle"]) for r in rows], list(range(59, 35, -1)))

    def test_a_hold_ends_exclusively_and_an_unheld_path_is_ignored(self):
        args = scene(box("load", object="load"), box("shelf"))
        args["objects"][0]["held"][0].update(startFrame=1, endFrame=3)
        self.assertFalse(collisions(args, {"load": motion([0., .2, .2, 0.])}, 4))
        row, = collisions(args, {"load": motion([0., 0., 0., 0.])}, 4)
        self.assertEqual((row["startFrame"], row["endFrame"]), (1, 3))
        self.assertIn("pickup", row["fix"])

    def test_softness_ghosts_same_object_and_contact_are_not_crossings(self):
        args = scene(box("load", object="load"), box("handle", object="load"), box("guide", ghost=True),
                     box("floor", [0., -.1, 0.]), box("touch", [.095, 0., 0.]), box("pad", [0., 0., .08], soft=.016))
        moving = {"load": motion()}
        self.assertFalse(collisions(args, moving, 2))
        args["obstacles"][-1]["soft"] = .01
        args["obstacles"].pop(1)
        row, = collisions(args, moving, 2)
        self.assertEqual((row["obstacle"], row["depthMetres"], row["toleranceMetres"]), ("pad", .02, .015))

    def test_round_material_can_clear_a_corner_inside_its_bounding_box(self):
        cylinder = {"shape": "cylinder", "name": "drum", "from": [0., -.2, 0.], "to": [0., .2, 0.], "radius": .1}
        for piece, post in ((cylinder, box("post")), (box("post"), cylinder)):
            with self.subTest(load=piece["name"]):
                def test(offset):
                    args = scene(dict(piece, object="load"), post)
                    turn, pos = motion()
                    return collisions(args, {"load": (turn, pos+[offset, 0., offset])}, 2)
                self.assertFalse(test(.13))
                row, = test(.11)
                self.assertAlmostEqual(row["depthMetres"], .1-.06*np.sqrt(2), places=5)

    def test_ring_has_a_hole_and_a_material_rim(self):
        ring = dict(shape="ring", name="rim", object="load", radius=.2, axis=[0., 1., 0.], center=[0., 0., 0.], thickness=.04)
        bar = {"shape": "capsule", "name": "bar", "from": [0., -.2, 0.], "to": [0., .2, 0.], "radius": .02}
        args = scene(ring, bar)
        self.assertFalse(collisions(args, {"load": motion()}, 2))
        row, = collisions(args, {"load": motion([.18, .18])}, 2)
        self.assertAlmostEqual(row["depthMetres"], .02)

    def test_a_held_sheet_does_not_slip_through_a_pane_between_two_samples(self):
        """Where no sample had the two in each other, nothing was asked of the way between them."""
        for shift in np.linspace(0, .04, 8, endpoint=False):
            with self.subTest(shift=shift):
                sheet = box("sheet", [-.6+shift, 0, 0], np.array([.001, .1, .15]), object="load")
                args = scene(sheet, box("pane", half=np.array([.002, .5, .5])))
                args["objects"][0].update(origin=[-.6+shift, 0, 0])
                args["objects"][0]["held"][0].update(endFrame=31)
                row, = collisions(args, {"load": motion(np.linspace(-.6, .6, 31)+shift)}, 31)
                self.assertTrue(row["through"] and grave(row, args))
                with motion_rules.by(63):
                    self.assertFalse([r for r in collisions(args, {"load": motion(np.linspace(-.6, .6, 31)+shift)}, 31) if "through" in r])

    def test_a_held_ladle_that_is_stuck_in_the_wall_of_a_pot(self):
        """Held askew, it pokes out on both sides of a thin wall and goes back the way it came. No point of it is ever deep in the wall."""
        cup = dict(name="cup", object="load", shape="cylinder", radius=.048, **{"from": [0, 0, 0], "to": [0, .03, 0]})
        args = scene(cup, box("wall", [.3, 0, 0], [.01, .12, .2]))
        args["objects"][0]["held"][0]["endFrame"] = 21
        moving = {"load": (np.tile(turned((35., 0., 20.)), (21, 1, 1)), motion([.02*min(k, 20-k)+.1 for k in range(21)])[1])}
        row, = collisions(args, moving, 21)
        self.assertEqual(row["peakFrame"], 10)
        self.assertGreater(row["depthMetres"], .03)
        self.assertTrue(grave(row, args))
        self.assertIn("The take fails for it.", said([row], args)[0])
        with motion_rules.by(63):
            rows = collisions(args, moving, 21)
        self.assertLess(max(row["depthMetres"] for row in rows), .0111)

    def test_a_hand_that_puts_a_thing_into_the_top_of_a_table_is_told_how_much_higher(self):
        mug = [box("body", [0, .05, 0], [.04, .05, .04], object="load"), box("grip", [.06, .05, 0], [.01, .02, .01], object="load")]
        args = scene(*mug, box("table", [0, -.02, 0], [.5, .02, .5]))
        args["objects"][0].update(origin=[0., 0., 0.])
        args["objects"][0]["held"][0].update(joint="right-hand", endFrame=40)
        heights = np.interp(np.arange(40), [0, 15, 25, 39], [.3, -.045, -.045, .3])
        moving = {"load": (np.tile(np.eye(3), (40, 1, 1)), np.stack([0*heights, heights, 0*heights], axis=1))}
        place = lambda f, y, **more: dict(frame=f, rightHand=dict(position=[.1, y, .2], **more))  # noqa: E731
        args["poses"] = [place(0, .4), place(15, .055), place(25, .055), place(39, .4)]
        rows = collisions(args, moving, 40)
        self.assertEqual({row["solid"] for row in rows}, {"body", "grip"})
        # All parts of it say the same.
        self.assertEqual({row["fix"] for row in rows}, {"The hand puts it 0.04 m too low for table. Write rightHand.position [0.10, 0.11, 0.20] at 15, 25."})
        with motion_rules.by(63):
            self.assertIn("past the edge of table", collisions(args, moving, 40)[0]["fix"])
        # Who follows it has it on the table.
        higher = {"load": (moving["load"][0], moving["load"][1]+[0., .055, 0.]*((heights < 0)[:, None]))}
        self.assertFalse([row for row in collisions(args, higher, 40) if grave(row, args)])
        args["poses"] = [place(0, .4), place(15, .055, space="chest"), place(25, .055), place(39, .4)]
        self.assertEqual(collisions(args, moving, 40)[0]["fix"], "The hand puts it 0.04 m too low for table. Raise rightHand.position by that much at 15 and 25.")
        # On the way past, or far under the top, it is another fault.
        args["poses"] = [place(0, .4), place(39, .4)]
        self.assertIn("past the edge of table", collisions(args, moving, 40)[0]["fix"])
        args["poses"] = [place(0, .4), place(15, .055), place(25, .055), place(39, .4)]
        deep = {"load": (moving["load"][0], moving["load"][1]-[0., .1, 0.]*((heights < 0)[:, None]))}
        self.assertNotIn("too low", " ".join(row["fix"] for row in collisions(args, deep, 40)))

    def test_a_round_or_a_thin_thing_is_put_down_as_high_as_a_box(self):
        """A mug was sent too high by its radius and hung over the table, and a phone that was wholly in it was told to go around."""
        table = dict(name="table", boxMin=[-.5, 0, -.5], boxMax=[.5, .08, .5])
        for name, solid, high in (("mug", {"shape": "cylinder", "from": [.1, .05, .2], "to": [.1, .17, .2], "radius": .04}, .07), ("plate", {"shape": "cylinder", "from": [.1, .05, .2], "to": [.1, .07, .2], "radius": .11}, .07),
                                  ("phone", dict(boxMin=[.06, .05, .13], boxMax=[.14, .06, .27]), .07)):
            at = np.array([[.1, .4, .2]]*15+[[.1, .07, .2]]*11+[[.1, .4, .2]]*14)
            args = dict(objects=[dict(name="thing", origin=[.1, .07, .2], held=[dict(joint="right-hand", startFrame=5, endFrame=35)])], obstacles=[table, dict(solid, name=name, object="thing")],
                        poses=[dict(frame=f, rightHand=dict(position=at[f].tolist())) for f in (5, 15, 25, 34)])
            with self.subTest(name):
                rows = collisions(args, {"thing": (np.array([np.eye(3)]*40), at)}, 40)
                self.assertEqual({row["fix"] for row in rows}, {"The hand puts it 0.03 m too low for table. Write rightHand.position [0.10, 0.11, 0.20] at 15, 25."})

    def test_turning_boxes_can_have_overlapping_bounds_without_touching(self):
        piece = box("blade", half=[.24, .03, .03], object="load")
        args = scene(piece, box("other", [.07, 0., .07], [.24, .03, .03], turn=[0., 45., 0.]))
        self.assertFalse(collisions(args, {"load": motion(yaw=[45., 45.])}, 2))
        row, = collisions(args, {"load": motion(yaw=[-45., -45.])}, 2)
        self.assertAlmostEqual(row["depthMetres"], .06)


def carried(*keys, half=(.2, .14, .12), **more):
    """A box on keys of its own: (frame, x, y, z, degrees). Its solid is written where it stands first."""
    first = keys[0][1:4]
    return dict(objects=[dict(dict(name="box", origin=list(first), keys=[dict(frame=f, position=[x, y, z], degrees=turn) for f, x, y, z, turn in keys]), **more)],
                obstacles=[box("crate", first, np.array(half), object="box")])


def gone(args, frames, *others, **more):
    args = dict(args, obstacles=[*args["obstacles"], *others])
    return collisions(args, solver.tracks_of(args, frames, None), frames, **more)


TABLE = box("table", [0., .73, .6], np.array([.5, .02, .25]))
OTHER = dict(TABLE, name="other", boxMin=[-.5, .81, -2.3], boxMax=[.5, .85, -1.8])


def followed(args, fix, frames):
    """The request after somebody did to the letter what the advice says: places at frames, or a height from one frame to another."""
    args = deepcopy(args)
    row = args["objects"][0]
    at = solver.tracks_of(args, frames, None)["box"][1]
    if named := re.findall(r"position \[([^]]*)\](?: (?:there|at frame (\d+)))|and \[([^]]*)\] at frame (\d+)", fix):
        places = {int(f or g or re.search(r"Its place at frame (\d+)", fix)[1]): [float(v) for v in (a or b).split(",")] for a, f, b, g in named}
    else:
        height, first, last = re.search(r"height of ([\d.]+) or more.* from frame (\d+) to (\d+)", fix).groups()
        places = {int(f): [float(at[int(f), 0]), float(height), float(at[int(f), 2])] for f in (first, last)}
        row["keys"] = [key for key in row["keys"] if not int(first) < key["frame"] < int(last)]
    keys = {key["frame"]: key for key in row["keys"]}
    if early := re.search(r"be at that height from frame (\d+) on", fix):
        f, (spot,) = int(early[1]), places.values()
        places[f] = [float(at[f, 0]), spot[1], float(at[f, 2])]
    for f, spot in places.items():
        keys[f] = dict(keys.get(f, {}), frame=f, position=spot)
    row["keys"] = [keys[f] for f in sorted(keys)]
    # The solid is written where the thing stands at first, and goes along with it.
    way = np.array(row["keys"][0]["position"])-row["origin"]
    row["origin"] = row["keys"][0]["position"]
    args["obstacles"][0].update({k: (np.array(args["obstacles"][0][k])+way).tolist() for k in ("boxMin", "boxMax")})
    return args


class OwnWay(unittest.TestCase):
    """Rule 64: a thing that goes by its own keys, without anybody who holds it."""

    def test_the_advice_helps_who_follows_it_to_the_letter(self):
        side, bench, post = box("wall", [1, 1.25, 0], np.array([.1, 1.25, 5.])), box("bench", [.4, .125, 0], np.array([.2, .125, .6])), box("post", [0, .5, 0], np.array([.05, .5, .05]))
        for title, way, thing in (("set down in the side of a bench", ((0, -.6, .8, 0, 0), (40, .05, .14, 0, 0)), bench), ("set down in a wall", ((0, 0, 1.4, 0, 0), (40, .76, 1, .2, 0)), side),
                                  ("along a wall", ((0, .8, 1, -2, 0), (90, .8, 1, 2, 0)), side), ("free at first, then in the wall", ((0, .6, 1, -2, 0), (20, .8, 1, -1, 0), (90, .8, 1, 2, 0)), side),
                                  ("sunk in a table", ((0, 0, .60, .6, 0), (30, 0, 1.4, .6, 0)), box("table", [0, .375, .6], np.array([.6, .375, .4]))),
                                  ("level into a post", ((0, -.8, 1, 0, 0), (60, .8, 1, 0, 0)), post), ("a key in the middle", ((0, -.8, 1.2, 0, 0), (30, 0, 1, 0, 0), (60, .8, 1.3, 0, 0)), post)):
            with self.subTest(title):
                args = carried(*way)
                rows = gone(args, 100, thing)
                self.assertEqual(len(rows), 1)
                self.assertTrue(grave(rows[0], args), rows)
                self.assertEqual([row for row in gone(followed(args, rows[0]["fix"], 100), 100, thing) if grave(row, args)], [], rows[0]["fix"])

    def test_what_goes_deep_into_something_solid_is_no_drawer(self):
        """A box that ended half or more inside a solid once passed, and one that ended a third inside failed."""
        cabinet = box("cabinet", [0, 1.2, .88], np.array([.22, .4, .32]))
        for end in (.55, .62, .70, .9):
            with self.subTest(end=end):
                row, = gone(carried((10, 0, 1, .42, 0), (40, 0, 1, end, 0), half=(.16, .1, .1)), 50, cabinet)
                self.assertTrue(grave(row, {}))
        # It ends with its front far behind the face of it. No mechanism makes that right, so none is offered.
        self.assertIn("If cabinet is hollow, as a shelf, a bin, an oven or a cup is, write it as boards and not as one solid.", row["fix"])
        self.assertNotIn("mechanism", row["fix"])
        # A drawer that is never shut in the take says so by its mechanism.
        half_open = carried((10, 0, 1, .55, 0), (40, 0, 1, .45, 0), half=(.16, .1, .2))
        row, = gone(half_open, 50, cabinet)
        self.assertIn('write it as boards and not as one solid. If box is a drawer of it, give box mechanism {"kind":"slider"}.', row["fix"])
        half_open["objects"][0]["mechanism"] = dict(kind="slider")
        self.assertEqual(gone(half_open, 50, cabinet), [])

    def test_a_slider_opens_its_cabinet_and_nothing_else(self):
        """With a mechanism everything that it touched at first once let it pass, as far as it went."""
        def pulled(way, **more):
            args = carried((0, 0, .5, .76, 0), (10, 0, .5, .76, 0), (40, 0, .5, .76+way, 0), half=(.27, .1, .26), axis=[0, 0, 1], **more)
            return [row["obstacle"] for row in gone(args, 50, box("cabinet", [0, .4, .8], np.array([.3, .4, .3])), box("fridge", [0, .85, .18], np.array([.3, .85, .3]))) if grave(row, args)]
        slider = dict(mechanism=dict(kind="slider"))
        for more in ({}, slider):
            with self.subTest(**more):
                # The fridge stands 2 cm before the cabinet.
                self.assertEqual(pulled(-.4, **more), ["fridge"])
                # The wrong sign: out at the back.
                self.assertEqual(pulled(.4, **more), ["cabinet"])
        # A board is no cabinet. What is written inside a shelf is not taken out of it like a drawer.
        row, = gone(carried((10, 0, .74, .52, 0), (40, 0, .74, .3, 0), half=(.12, .0075, .12)), 50, box("shelf", [0, .74, .6], np.array([.5, .01, .2])))
        self.assertIn("in each other from the start", row["fix"])

    def test_a_solid_with_slanted_sides_is_measured_by_its_faces(self):
        """Only its corners and its middle were once looked for in the other thing."""
        ramp = np.array([[-.15, -.1, -.1], [.15, -.1, -.1], [-.15, -.1, .1], [.15, -.1, .1], [-.15, .1, .1], [.15, .1, .1]])
        tent = np.array([[-.15, -.1, -.12], [.15, -.1, -.12], [-.15, -.1, .12], [.15, -.1, .12], [-.15, .1, 0], [.15, .1, 0]])
        def taken(points, *keys):
            args = carried(*keys)
            args["obstacles"] = [dict(name="hull", object="box", shape="convex", points=(points+keys[0][1:4]).round(4).tolist())]
            return args
        for name, points in dict(ramp=ramp, tent=tent).items():
            with self.subTest(name):
                row, = gone(taken(points, (0, .25, 1.2, .55, 0), (40, .25, .4, .55, 0)), 50, box("shelf", [0, .8, .6], np.array([.6, .01, .25])))
                self.assertTrue(row["through"] and grave(row, {}))
                # 8 cm too low in the top of a table of 4 cm.
                row, = gone(taken(points, (0, .25, 1.1, .55, 0), (40, .25, .77, .55, 0)), 50, TABLE)
                self.assertAlmostEqual(row["depthMetres"], .08, places=3)
                self.assertTrue(grave(row, {}))
                self.assertEqual(gone(taken(points, (0, .25, 1.1, .55, 0), (40, .25, .85, .55, 0)), 50, TABLE), [])
        # Over its slanted side there is room, where a box would be in the way.
        ball = dict(name="rail", shape="capsule", **{"from": [-.5, 1.06, .53], "to": [.5, 1.06, .53]}, radius=.02)
        self.assertEqual(gone(taken(ramp, (0, -.4, 1, .6, 0), (40, .4, 1, .6, 0)), 50, ball), [])

    def test_the_depth_of_slanted_solids_is_exact(self):
        """The shortest way out of each other is that from the middle of the difference of the two to its surface."""
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation
        from motion_load_clearance import Body, deep
        from motion_solids import Solid
        rng, board = np.random.default_rng(5), np.array([[x, y, z] for x in (-.3, .3) for y in (-.01, .01) for z in (-.2, .2)])
        met = 0
        for n in range(40):
            one, two = rng.uniform(-.2, .2, (rng.integers(4, 14), 3)), board if n % 2 else rng.uniform(-.2, .2, (rng.integers(4, 14), 3))
            turns, places = Rotation.from_rotvec(rng.uniform(-3, 3, (12, 3))).as_matrix(), rng.uniform(-.2, .2, (12, 3))
            a, b = Solid(dict(name="a", object="o", shape="convex", points=one.tolist())), Solid(box("b", half=np.array([.3, .01, .2])) if n % 4 == 1 else dict(name="b", shape="convex", points=two.tolist()))
            depth = deep(Body(a, {"o": (turns, places)}), Body(b, {}), np.arange(12))
            for k in range(12):
                apart = ((one @ turns[k].T+places[k])[:, None]-two[None]).reshape(-1, 3)
                truth = -ConvexHull(apart).equations[:, 3].max()
                met += truth > 0
                self.assertAlmostEqual(max(depth[k], 0), max(truth, 0), places=4)
        self.assertGreater(met, 150)

    def test_only_the_edge_at_its_axis_turns_into_the_frame(self):
        """The 8 cm of play at a hinge once held for the whole leaf, and for everything that turns on the spot."""
        def turn(half, middle, origin, axis, degrees, *others, **more):
            args = carried((0, *origin, 0), (10, *origin, 0), (40, *origin, degrees), axis=axis, **more)
            args["obstacles"] = [box("leaf", middle, np.array(half), object="box")]
            return [row["obstacle"] for row in gone(args, 50, *others) if grave(row, args)]
        counter = box("counter", [0, .45, .6], np.array([.6, .45, .4]))
        self.assertEqual(turn([.2, .01, .15], [0, .93, .6], [0, .93, .6], [0, 0, 1], 30, counter), ["counter"])
        self.assertEqual(turn([.2, .01, .15], [0, 1.02, .6], [0, 1.02, .6], [0, 0, 1], 30, counter), [])
        for mechanism in ({}, dict(mechanism=dict(kind="hinge"))):
            for thick in (.01, .02, .04):
                with self.subTest(thick=thick, **mechanism):
                    # A shower door past the pane at its side.
                    pane = box("pane", [0, 1, .55], np.array([thick/2, .95, .5]))
                    self.assertEqual(turn([.4, .9, .01], [.4, 1, 0], [0, 0, 0], [0, 1, 0], -120, pane, **mechanism), ["pane"])
                    self.assertEqual(turn([.4, .9, .01], [.4, 1, 0], [0, 0, 0], [0, 1, 0], 120, pane, **mechanism), [])

    def test_a_door_that_stands_in_its_sill_is_known_by_its_shape(self):
        """The car of the first published example: a leaf 4 cm in the sill, without a word about a hinge."""
        sill, pillar = box("sill", [-.07, .305, .25], np.array([.05, .055, .7])), box("pillar", [-.07, .925, .99], np.array([.03, .075, .04]))
        def swung(half, middle, origin, degrees=-43):  # noqa: E301
            args = carried((16, *origin, 0), (38, *origin, degrees), (133, *origin, degrees), (144, *origin, 0), axis=[0, 1, 0])
            args["obstacles"] = [box("leaf", middle, np.array(half), object="box")]
            return sorted({row["obstacle"] for row in gone(args, 150, sill, pillar) if grave(row, args)})
        self.assertEqual(swung([.02, .265, .7], [-.04, .585, .25], [-.02, 0, .97]), [])
        # As deep in it, a box that turns about its middle or about its end is no door.
        self.assertEqual(swung([.1, .265, .1], [-.04, .585, .25], [-.04, 0, .25]), ["sill"])
        self.assertEqual(swung([.1, .265, .2], [-.04, .585, .77], [-.04, 0, .97]), ["sill"])
        # And a board that goes round in its middle, as a turnstile does, has no frame there.
        self.assertEqual(swung([.02, .265, .6], [-.04, .585, .25], [-.04, 0, .25]), ["sill"])

    def hinged(self, half, middle, origin, axis, *degrees, others=(), **more):
        """The names of what a leaf fails at that turns from one angle to the next."""
        args = dict(objects=[dict(name="door", origin=origin, axis=axis, keys=[dict(frame=10*(k > 0)+30*k, degrees=angle) for k, angle in enumerate(degrees)], **more)],
                    obstacles=[box("leaf", middle, np.array(half), object="door"), *others])
        return sorted({row["obstacle"] for row in gone(args, 50) if grave(row, args)})

    def test_a_small_lid_does_not_turn_through_its_box(self):
        """All of it lay within 15 cm of its axis, so nothing of it counted: with the wrong sign it went through the box and the table and passed."""
        for deep_ in (.1, .13, .2):
            others = box("table", [0, .735, .5], np.array([.5, .025, .35])), box("case", [0, .795, .5], np.array([.1, .035, deep_/2]))
            leaf = [.1, .003, deep_/2], [0, .833, .5], [0, .83, .5+deep_/2], [1, 0, 0]
            for more in ({}, dict(mechanism=dict(kind="hinge"))):
                with self.subTest(deep=deep_, **more):
                    self.assertEqual(self.hinged(*leaf, 0, 100, others=others, **more), [])
                    self.assertIn("case", self.hinged(*leaf, 0, -90, others=others, **more))
                    self.assertIn("case", self.hinged(*leaf, 0, -25, others=others, **more))

    def test_where_a_leaf_comes_to_rest(self):
        """Up to 8 cm in a wall were free at the end, along the whole leaf and for its handle."""
        leaf, wall = ([.4, 1, .02], [.4, 1, 0], [0, 0, -.02], [0, 1, 0]), box("side", [-.12, 1.25, -1.], np.array([.1, 1.25, 1.]))
        for more in ({}, dict(mechanism=dict(kind="hinge"))):
            with self.subTest(**more):
                self.assertEqual(self.hinged(*leaf, 0, 90, others=[wall], **more), [])
                self.assertEqual(self.hinged(*leaf, 0, 97, others=[wall], **more), ["side"])
                # The handle of a cupboard in a corner.
                handle = box("handle", [-.05, 1.15, .43], np.array([.01, .06, .05]), object="door")
                self.assertEqual(self.hinged([.198, .34, .01], [-.2, 1.15, .49], [-.4, 0, .48], [0, 1, 0], 0, 90, others=[handle, box("side", [-.52, 1.25, 0], np.array([.1, 1.25, 1.]))], **more), ["side"])
                # A lid that shuts too far goes through the sides of its chest, which are no thicker than it is.
                sides = [box(name, [x, .2, .6], np.array([.01, .2, .25])) for name, x in (("left", .39), ("right", -.39))]
                lid = [.4, .01, .25], [0, .411, .6], [0, .4, .85], [1, 0, 0]
                self.assertEqual(self.hinged([.4, .01, .25], [0, .411, .6], [0, .4, .85], [1, 0, 0], 100, 0, others=[]), [])
                turned_ = [dict(frame=0, degrees=0), dict(frame=10, degrees=100), dict(frame=40, degrees=-15)]
                args = dict(objects=[dict(name="lid", origin=lid[2], axis=lid[3], keys=turned_, **more)], obstacles=[box("leaf", lid[1], np.array(lid[0]), object="lid"), *sides])
                self.assertEqual(sorted({row["obstacle"] for row in gone(args, 50) if grave(row, args)}), ["left", "right"])
                args["objects"][0]["keys"][2]["degrees"] = 0
                self.assertEqual(gone(args, 50), [])

    def test_what_stands_near_a_hinge_and_is_no_frame(self):
        """The room that a leaf has at its axis held for a pipe a hand's breadth beside it, for a step that the door was opened over and for a tube under a lid."""
        door = [.45, 1, .018], [2.45, 1.01, 0], [2, 0, 0], [0, 1, 0]
        pipe = lambda radius: {"name": "pipe", "shape": "cylinder", "from": [2.1, 0, -.1], "to": [2.1, 2.3, -.1], "radius": radius}  # noqa: E731
        jamb, sill = box("jamb", [1.96, 1.02, 0], np.array([.04, 1.02, .055])), box("sill", [2.45, .03, .04], np.array([.5, .03, .06]))
        step, post = box("step", [2.15, .035, -.42], np.array([.18, .035, .36])), box("post", [2.115, 1.2, -.063], np.array([.055, 1.2, .012]))
        lid, tube = ([.35, .015, .3], [2, .81, -.3], [2, .81, 0], [1, 0, 0]), {"name": "tube", "shape": "cylinder", "from": [2.2, .79, -.07], "to": [2.2, .79, -.67], "radius": .03}
        for more in ({}, dict(mechanism=dict(kind="hinge"))):
            for name, leaf, degrees, others in (("pipe", door, (0, 90), [jamb, pipe(.043)]), ("pipe", door, (0, 90), [jamb, pipe(.03)]), ("post", door, (0, 90), [jamb, post]), ("step", door, (0, 79), [jamb, step]),
                                                ("", door, (0, 90), [jamb, sill]), ("", door, (0, 90, 0), [jamb, sill])):
                with self.subTest(name=name, degrees=degrees, **more):
                    self.assertEqual(self.hinged(*leaf, *degrees, others=others, **more), [name] if name else [])
            args = dict(objects=[dict(name="lid", origin=lid[2], axis=lid[3], keys=[dict(frame=0, degrees=95), dict(frame=40, degrees=0)], **more)], obstacles=[box("leaf", lid[1], np.array(lid[0]), object="lid"), tube])
            with self.subTest("lid", **more):
                self.assertEqual({row["obstacle"] for row in gone(args, 50) if grave(row, args)}, {"tube"})

    def test_where_a_leaf_ends_is_not_always_where_it_shuts(self):
        """The room of a leaf in its sill and its cabinet held for any box that it ended in: a landing that the door opens over, a square rail and a shelf under a lid, a wall beside the door."""
        cuboid = lambda name, low, high: box(name, (np.array(low)+high)/2+[2, 0, 0], (np.array(high)-low)/2)  # noqa: E731
        door, lid = ([.45, 1.02, .02], [2.45, 1.03, 0], [2, 0, 0], [0, 1, 0]), ([.35, .015, .3], [2, .81, -.3], [2, .81, 0], [1, 0, 0])
        flap, thin = ([.4, .02, .325], [2.4, .8, -.325], [2, .8, 0], [1, 0, 0]), ([.45, 1.02, .015], [2.45, 1.03, 0], [2, 0, 0], [0, 1, 0])
        sash, pipe = ([.18, .45, .02], [2.18, 1.35, 0], [2, .9, 0], [0, 1, 0]), {"name": "pipe", "shape": "cylinder", "from": [2.06, 0, -.06], "to": [2.06, 2.2, -.06], "radius": .03}
        step, landing = cuboid("step", [-.18, 0, -.88], [.05, .07, -.06]), cuboid("landing", [-.85, 0, -1.03], [.06, .05, -.06])
        for more in ({}, dict(mechanism=dict(kind="hinge"))):
            for name, leaf, degrees, other in (("step", door, (0, 90), step), ("step", door, (90, 0), step), ("landing", door, (0, 90), landing), ("pipe", door, (0, 65), pipe),
                                               ("rail", lid, (95, 0), cuboid("rail", [.17, .76, -.67], [.23, .82, -.07])), ("shelf", flap, (95, 0), cuboid("shelf", [0, .73, -.59], [.8, .82, -.06])),
                                               ("wall", thin, (0, 98), cuboid("wall", [-.16, 0, -1.03], [0, 2.25, .03])), ("", sash, (0, 95), cuboid("reveal", [-.3, .82, -.11], [0, 1.9, .11]))):
                with self.subTest(name=name, degrees=degrees, **more):
                    self.assertEqual(self.hinged(*leaf, *degrees, others=[other], **more), [name] if name else [])

    def test_a_frame_that_does_not_begin_at_the_hinge(self):
        """Who hangs a door writes its sill or its cabinet a few centimetres beside the hinge. A bar that stands before the hinge, or behind it, is no frame."""
        cuboid = lambda name, low, high: box(name, (np.array(low)+high)/2+[2, 0, 0], (np.array(high)-low)/2)  # noqa: E731
        door, lid = ([.45, 1.02, .02], [2.45, 1.03, 0], [2, 0, 0], [0, 1, 0]), ([.4, .02, .25], [2, .8, -.25], [2, .8, 0], [1, 0, 0])
        front, sash = ([.225, .5, .02], [2.225, .9, 0], [2, 0, 0], [0, 1, 0]), ([.18, .45, .02], [2.18, 1.25, 0], [2, .8, 0], [0, 1, 0])
        sill, cabinet, chest = cuboid("sill", [.03, 0, -.06], [.9, .055, .06]), cuboid("cabinet", [.03, .35, -.01], [.47, 1.45, .6]), cuboid("chest", [-.4, .23, -.5], [.4, .812, -.035])
        tube = lambda x, z, radius: {"name": "tube", "shape": "cylinder", "from": [2+x, .6, z], "to": [2+x, 2, z], "radius": radius}  # noqa: E731
        bar = cuboid("bar", [-.4, .855, -.025], [.4, .92, .025])
        for more in ({}, dict(mechanism=dict(kind="hinge"))):
            for leaf, degrees, other in ((door, (90, 0), sill), (door, (0, 90), sill), (door, (0, -90), cuboid("sill", [-.06, 0, .03], [.06, .055, .9])),
                                         (front, (90, 0), cabinet), (lid, (85, 0), chest), (lid, (45, 0), chest)):
                with self.subTest("own", degrees=degrees, other=other["name"], **more):
                    self.assertEqual(self.hinged(*leaf, *degrees, others=[other], **more), [])
            tail = [.25, .4, .02], [2.11, 1.2, 0], [2, .8, 0], [0, 1, 0]
            for leaf, degrees, other in ((sash, (0, 90, 0), tube(0, -.1, .033)), (tail, (90, 0), tube(-.095, 0, .035)), (([.25, .015, .16], [2, .8, -.16], [2, .8, 0], [1, 0, 0]), (0, 90), bar)):
                with self.subTest("other", degrees=degrees, other=other["name"], **more):
                    self.assertEqual(self.hinged(*leaf, *degrees, others=[other], **more), [other["name"]])

    def test_what_only_meets_the_middle_of_a_leaf_is_no_frame(self):
        """A door passed that opened 6 cm into a radiator, a cupboard that shut on a drawer, and a chest that shut on a rail, because they began as near to the hinge as a sill does."""
        cuboid = lambda name, low, high: box(name, (np.array(low)+high)/2+[2, 0, 0], (np.array(high)-low)/2)  # noqa: E731
        door, lid, front = ([.45, 1.02, .02], [2.45, 1.03, 0], [2, 0, 0], [0, 1, 0]), ([.4, .02, .25], [2, .8, -.25], [2, .8, 0], [1, 0, 0]), ([.225, .5, .02], [2.225, .9, 0], [2, 0, 0], [0, 1, 0])
        post, sill = cuboid("post", [.91, 0, -.06], [1.04, 2.1, .06]), cuboid("sill", [-.06, 0, -.9], [.06, .055, -.03])
        for more in ({}, dict(mechanism=dict(kind="hinge"))):
            for leaf, degrees, other in ((door, (0, 90), cuboid("radiator", [-.14, .25, -.86], [.02, .95, -.04])), (door, (0, 90), cuboid("shelf", [-.18, 1.1, -.87], [.015, 1.2, -.05])),
                                         (door, (0, 90), cuboid("step", [-.18, 0, -.88], [.05, .05, -.04])), (front, (90, 0), cuboid("drawer", [.04, .82, -.02], [.44, 1., .28])),
                                         (front, (90, 0), cuboid("drawer", [0, .82, -.02], [.44, 1., .28])), (lid, (85, 0), cuboid("rail", [.17, .7, -.45], [.23, .82, -.04]))):
                with self.subTest("other", other=other["name"], **more):
                    self.assertEqual(self.hinged(*leaf, *degrees, others=[other, post], **more), [other["name"]])
            # A floor and a ceiling say nothing of where a door is shut, a thin one has a sill too, and one that turns a little before its edge has its post behind that.
            thin, inset = ([.45, 1.02, .0075], [2.45, 1.03, 0], [2, 0, 0], [0, 1, 0]), ([.4675, 1.02, .03], [2.4325, 1.03, 0], [2, 0, 0], [0, 1, 0])
            for leaf, degrees, others in ((door, (0, 90), [sill, cuboid("floor", [-3, 0, -3], [3, .005, 3]), cuboid("ceiling", [-3, 2.9, -3], [3, 3, 3])]),
                                          (thin, (90, 0), [cuboid("sill", [.052, 0, -.06], [.9, .055, .06])]), (inset, (0, 110), [cuboid("jamb", [-.14, 0, -.09], [-.04, 2.1, .09])])):
                with self.subTest("own", others=[other["name"] for other in others], **more):
                    self.assertEqual(self.hinged(*leaf, *degrees, others=others, **more), [])

    def test_a_wheel_that_leaves_its_axle(self):
        wheel = {"name": "wheel", "object": "wheel", "shape": "cylinder", "from": [2, .3, -.06], "to": [2, .3, .06], "radius": .3}
        axle = {"name": "axle", "shape": "cylinder", "from": [2, .3, -.2], "to": [2, .3, .2], "radius": .04}
        args = dict(objects=[dict(name="wheel", origin=[2, .3, 0], axis=[0, 0, 1], mechanism=dict(kind="hinge"), keys=[dict(frame=0, position=[2, .3, 0], degrees=0), dict(frame=20, position=[2, .3, 0], degrees=135)])],
                    obstacles=[wheel, axle])
        self.assertEqual(gone(args, 41), [])
        args["objects"][0]["keys"].append(dict(frame=40, position=[2.8, .3, 0], degrees=0))
        self.assertTrue([row for row in gone(args, 41) if grave(row, args)])

    def test_a_pause_on_the_way_hides_nothing(self):
        """Two panels changed sides with three frames of rest in between, and neither half of the way had both sides in it."""
        for pause in (0, 1, 3, 9):
            for one, two in (("a", "b"), ("b", "a")):
                args = dict(objects=[dict(name=one, keys=[dict(frame=0, position=[2, 1, -.1]), dict(frame=20, position=[2, 1, 0])]), dict(name=two, keys=[dict(frame=20+pause, position=[2, 1, 0]), dict(frame=40, position=[2, 1, -.1])])],
                            obstacles=[box("first", [2, 1, -.1], np.array([.26, .17, .0015]), object=one), box("second", [2, 1, 0], np.array([.25, .23, .0015]), object=two)])
                with self.subTest(pause=pause, one=one):
                    self.assertTrue([row for row in gone(args, 50) if grave(row, args)])
        # One that rests in the middle of a pane.
        args = carried((0, 0, 1, -.1, 0), (20, 0, 1, 0, 0), (26, 0, 1, 0, 0), (40, 0, 1, .1, 0), half=(.1, .1, .0015))
        self.assertTrue([row for row in gone(args, 50, box("pane", [0, 1, 0], np.array([.3, .3, .002]))) if grave(row, args)])

    def test_a_hull_with_tiny_edges(self):
        corners = [[sign[k]*(.14 if k == long else .14-4e-8) for k in range(3)] for sign in itertools.product((1, -1), repeat=3) for long in range(3)]
        args = dict(objects=[dict(name="block", keys=[dict(frame=0, position=[2, .85, 0]), dict(frame=25, position=[2.5, .85, 0])])],
                    obstacles=[dict(name="chamfer", object="block", shape="convex", points=(np.array(corners)+[2, .85, 0]).tolist()), box("post", [2.5, .85, 0], np.array([.05, .5, .05]))])
        self.assertEqual([row["obstacle"] for row in gone(args, 40)], ["post"])

    def test_a_wheel_turns_where_it_is(self):
        """The square around it has corners that a wheel does not have."""
        for name, other in (("car", box("car", [0, .9, 1.2], np.array([2., .55, .8]))), ("trough", box("trough", [0, .1, .51], np.array([.6, .2, .3])))):
            args = dict(objects=[dict(name="wheel", origin=[0, .3, .5], axis=[0, 0, 1], keys=[dict(frame=0, degrees=0), dict(frame=40, degrees=360)])],
                        obstacles=[{"name": "tyre", "shape": "cylinder", "from": [0, .3, .42], "to": [0, .3, .6], "radius": .3, "object": "wheel"}, other])
            with self.subTest(name):
                self.assertEqual(gone(args, 50), [])
        # One that rolls into something is in there.
        args["objects"][0]["keys"][1]["position"] = [.9, .3, .5]
        args["obstacles"][1] = box("car", [1.2, .4, .5], np.array([.3, .4, .3]))
        self.assertEqual([row["obstacle"] for row in gone(args, 50)], ["car"])

    def test_a_drawer_of_boards_in_a_cabinet_that_is_one_block(self):
        """Its back is no thicker than a board is, and with the slider that the guide asks for it failed where it passed without."""
        boards = [box("front", [0, .6, .5], np.array([.27, .09, .008]), object="drawer"), box("back", [0, .6, 1.03], np.array([.25, .07, .008]), object="drawer"),
                  box("bottom", [0, .53, .77], np.array([.27, .008, .27]), object="drawer")]
        for start in (0., -.15):
            args = dict(objects=[dict(name="drawer", origin=[0, 0, start], axis=[0, 0, 1], mechanism=dict(kind="slider"), keys=[dict(frame=0, position=[0, 0, start]), dict(frame=40, position=[0, 0, -.4])])],
                        obstacles=[box("cabinet", [0, .4, .8], np.array([.3, .4, .3])), *(dict(row, boxMin=(np.array(row["boxMin"])+[0, 0, start]).tolist(), boxMax=(np.array(row["boxMax"])+[0, 0, start]).tolist())
                                                                                     for row in boards)])
            with self.subTest(start=start):
                self.assertEqual(gone(args, 50), [])
        # In a thin table top it needs the slider, and the note says so.
        args = dict(objects=[dict(name="drawer", origin=[0, 0, 0], axis=[0, 0, 1], keys=[dict(frame=10, position=[0, 0, 0]), dict(frame=40, position=[0, 0, -.2])])],
                    obstacles=[box("slab", [0, .72, .6], np.array([.5, .015, .3])), box("tray", [0, .72, .55], np.array([.2, .013, .245]), object="drawer")])
        row, = gone(args, 50)
        self.assertIn('give drawer mechanism {"kind":"slider"}', row["fix"])
        args["objects"][0]["mechanism"] = dict(kind="slider")
        self.assertEqual(gone(args, 50), [])

    def test_a_way_through_that_begins_with_one_and_ends_with_the_other(self):
        """A post rises, a board goes through it, and the post stops in the middle of it. Neither of the two saw all of it, and which one was asked went by their names."""
        for post, board in (("a", "b"), ("z", "a")):
            args = dict(objects=[dict(name=post, keys=[dict(frame=0, position=[.095, .69, .65]), dict(frame=30, position=[.095, .99, .65])]),
                                 dict(name=board, keys=[dict(frame=10, position=[.059, .838, .437]), dict(frame=40, position=[.059, .838, .737])])],
                        obstacles=[dict(name="post", object=post, boxMin=[.085, .39, .64], boxMax=[.105, .99, .66]), dict(name="board", object=board, boxMin=[-.041, .538, .427], boxMax=[.159, 1.138, .447])])
            with self.subTest(post=post):
                self.assertTrue([row for row in gone(args, 50) if grave(row, args)])

    def test_a_block_that_should_be_hollow_may_be_a_thing_of_its_own(self):
        """A carton that somebody carries off later. 'Move it past the carton at another time' helps nobody who puts something into it."""
        args = carried((0, 0, .8, .5, 0), (40, 0, .1, .5, 0), half=(.1, .015, .075))
        args["objects"].append(dict(name="carton", origin=[0, 0, .5], keys=[dict(frame=50, position=[0, 0, .5]), dict(frame=70, position=[0, .4, .5])]))
        row = gone(args, 49, box("carton-body", [0, .15, .5], np.array([.2, .15, .15]), object="carton"))[0]
        self.assertIn("If carton-body is hollow, as a shelf, a bin, an oven or a cup is, write it as boards", row["fix"])
        self.assertNotIn("at another time", row["fix"])

    def test_it_does_not_matter_what_things_are_called(self):
        """A drawer that opens while its cabinet still rolls. Of two things that move at once the first in the alphabet was once judged, here as a cabinet that runs into a drawer."""
        for cart, drawer in (("a-cart", "drawer"), ("cart", "a-drawer")):
            with self.subTest(cart=cart):
                args = dict(objects=[dict(name=cart, origin=[0, 0, 0], keys=[dict(frame=0, position=[0, 0, 0]), dict(frame=40, position=[.5, 0, 0])]),
                                     dict(name=drawer, origin=[0, 0, 0], axis=[0, 0, -1], mechanism=dict(kind="slider"),
                                          keys=[dict(frame=0, position=[0, 0, 0]), dict(frame=20, position=[.25, 0, 0]), dict(frame=40, position=[.5, 0, -.4])])],
                            obstacles=[box("body", [0, .4, .8], np.array([.3, .4, .3]), object=cart), box("tray", [0, .5, .76], np.array([.27, .1, .26]), object=drawer)])
                self.assertEqual(gone(args, 50), [])

    def test_what_is_in_something_from_the_start_is_not_free_to_stay_there(self):
        table = box("table", [0, .375, .6], np.array([.6, .375, .4]))
        for deep in (.05, .13, .15, .2):
            row, = gone(carried((0, 0, .89-deep, .6, 0), (30, 0, 1.4, .6, 0)), 40, table)
            self.assertTrue(grave(row, {}))
            self.assertIn("in each other from the start", row["fix"])
        # Something that only trembles where it stands goes nowhere.
        self.assertEqual(gone(carried((0, 0, .74, .6, 0), (30, .001, .74, .6, 0)), 40, table), [])

    def test_a_thin_thing_through_a_thin_board(self):
        """Two of them are never two centimetres in each other. What comes out on the other side went through."""
        shelf, tray = box("shelf", [0, .73, .6], np.array([.5, .01, .3])), (.16, .007, .12)
        for more in ({}, dict(degrees=20)):
            row, = gone(carried((0, 0, 1.1, .6, 0), (30, 0, .4, .6, more.get("degrees", 0)), half=tray), 40, shelf)
            self.assertLess(row["depthMetres"], .02)
            self.assertTrue(row["through"] and grave(row, {}))
            self.assertIn("Take box past the edge of shelf first and change its height there", row["fix"])
            self.assertIn(", and comes out on the other side. It goes through", said([row], {})[0])
        # Laid on it, taken off it, or down past its edge with a scratch, it does not.
        for way in (((0, 0, 1.1, .6, 0), (30, 0, .738, .6, 0)), ((0, 0, .738, .6, 0), (30, 0, 1.1, .6, 0)), ((0, 0, 1.1, .19, 0), (30, 0, .4, .19, 0))):
            self.assertFalse([row for row in gone(carried(*way, half=tray), 40, shelf) if grave(row, {})])
        # The same in a hand.
        args = carried((0, 0, 1.1, .6, 0), (30, 0, .4, .6, 0), half=tray)
        moving = solver.tracks_of(args, 40, None)
        args["objects"][0].update(held=[dict(joint="left-hand", startFrame=0, endFrame=40)])
        args["obstacles"].append(shelf)
        row, = collisions(args, moving, 40)
        self.assertTrue(row["through"] and grave(row, {}) and row["joint"] == "left-hand")
        with motion_rules.by(63):
            self.assertNotIn("through", collisions(args, moving, 40)[0])
        # A spoon goes into a cup, which is written as a block.
        args = carried((0, 0, 1.2, 0, 0), (15, 0, 1., 0, 0), (30, 0, 1.2, 0, 0), half=(.003, .08, .003))
        moving = solver.tracks_of(args, 40, None)
        args["objects"][0].update(held=[dict(joint="left-hand", startFrame=0, endFrame=40)])
        args["obstacles"].append(box("cup", [0, .95, 0], np.array([.04, .05, .04])))
        row, = collisions(args, moving, 40)
        self.assertTrue(grave(row, args))
        self.assertIn("If cup is hollow, as a shelf, a bin, an oven or a cup is, write it as boards", row["fix"])
        with motion_rules.by(63):
            self.assertNotIn("hollow", collisions(args, moving, 40)[0]["fix"])

    def test_no_plate_slips_through_a_board_between_two_samples(self):
        """It depended on the height at which the plate began: half of them passed."""
        shelf, pane = box("shelf", [0, .73, .6], np.array([.5, .01, .3])), box("pane", [0, 1., 0], np.array([.5, .5, .004]))
        for thick in (.004, .01, .015):
            for step in range(12):
                with self.subTest(thick=thick, step=step):
                    row, = gone(carried((0, 0, 1.1+.004*step, .6, 0), (12, 0, .4, .6, 0), half=(.12, thick/2, .12)), 20, shelf)
                    self.assertTrue(row["through"] and grave(row, {}))
                    row, = gone(carried((0, 0, 1., -.5-.004*step, 0), (20, 0, 1., .5, 0), half=(.12, .12, thick/2)), 30, pane)
                    self.assertTrue(row["through"] and grave(row, {}))

    def test_rods_and_trays_in_a_board(self):
        """They are too thin to be two centimetres in it, so nothing was told."""
        shelf = box("shelf", [0, .73, .6], np.array([.5, .01, .3]))
        way = (0, 0, 1.1, .6, 0), (30, 0, .4, .6, 0)
        for turn in (0, 35):
            staff = carried(*((*key[:4], turn) for key in way))
            staff["obstacles"] = [{"name": "staff", "object": "box", "shape": "cylinder", "from": [-.8, 1.1, .6], "to": [.8, 1.1, .6], "radius": .012}]
            row, = gone(staff, 40, shelf)
            self.assertTrue(row["through"] and grave(row, {}))
        for half in ((.3, .005, .005), (.4, .003, .014), (.01, .01, .01)):
            row, = gone(carried(*way, half=half), 40, shelf)
            self.assertTrue(row["through"] and grave(row, {}), half)
        # Pushed into its front edge, to the middle of it or out at the back.
        for end in (.6, 1.4):
            row, = gone(carried((0, 0, .73, 0, 0), (30, 0, .73, end, 0), half=(.16, .0075, .12)), 40, shelf)
            self.assertTrue(row["swallowed"] and grave(row, {}))
            self.assertIn(", where hardly anything of it is left to see. ", said([row], {})[0])
        # Down past the edge of it with a scratch, and a ball that touches a slanted pole.
        for z in (.177, .188):
            self.assertFalse([row for row in gone(carried((0, 0, 1.1, z, 0), (40, 0, .4, z, 0), half=(.12, .005, .12)), 60, shelf) if grave(row, {})])
        ball = carried((0, -.5, 1., .075, 0), (40, .5, 1., .075, 0))
        ball["obstacles"] = [{"name": "ball", "object": "box", "shape": "capsule", "from": [-.5, 1., .075], "to": [-.5, 1.001, .075], "radius": .05}]
        self.assertFalse([row for row in gone(ball, 50, {"name": "pole", "shape": "cylinder", "from": [-.4, .6, 0.], "to": [.4, 1.4, 0.], "radius": .03}) if grave(row, {})])

    def test_a_mechanism_opens_no_other_solid(self):
        """A drawer that said it was one could end in any wall."""
        cabinet, slider = box("cabinet", [0, .45, .28], np.array([.35, .45, .28])), dict(mechanism=dict(kind="slider"))
        wall = box("wall", [0, 1.25, -1.2], np.array([2, 1.25, 1.05]))
        for more in ({}, slider):
            rows = gone(carried((0, 0, .5, .25, 0), (30, 0, .5, -.15, 0), half=(.3, .1, .25), **more), 40, cabinet, wall)
            self.assertEqual({row["obstacle"] for row in rows if grave(row, {})}, {"wall"})
        self.assertNotIn("mechanism", gone(carried((0, 0, .5, .25, 0), (30, 0, .5, -.15, 0), half=(.3, .1, .25), **slider), 40, cabinet, wall)[0]["fix"])
        block = box("block", [0, 1, .8], np.array([1, 1, .74]))
        self.assertTrue(grave(gone(carried((0, 0, .3, -1, 0), (40, 0, .3, .36, 0), half=(.2, .3, .3), **slider), 50, block)[0], {}))
        # A crate that is pushed into a wall until it is flush was never in it before.
        self.assertTrue(grave(gone(carried((0, 0, .3, -.24, 0), (40, 0, .3, .36, 0), half=(.2, .3, .3)), 50, block)[0], {}))
        # A sliding door that begins at the wall into which it goes stops anywhere in it.
        side = box("side", [-.92, 1.2, 0], np.array([.5, 1.2, .1]))
        for far in (-.35, -.8):
            self.assertEqual(gone(carried((0, 0, 1, 0, 0), (30, far, 1, 0, 0), half=(.4, 1., .02), **slider), 40, side), [])
        # So does a door that shuts in a wall without an opening. The wrong way into a cupboard stays wrong.
        hinge = dict(mechanism=dict(kind="hinge"))
        door = lambda turns, **more: dict(objects=[dict(name="door", origin=[.4, 0, 0], keys=[dict(frame=30*k, degrees=turn) for k, turn in enumerate(turns)], **more)],  # noqa: E731
                                          obstacles=[box("leaf", [0, 1, .02], np.array([.4, 1, .02]), object="door")])
        whole, cupboard = box("whole", [0, 1.2, .05], np.array([2, 1.2, .15])), box("cupboard", [0, 1, -.31], np.array([.42, 1, .3]))
        self.assertEqual(gone(door((0, -90)), 40, whole), [])
        row, = gone(door((-90, 0)), 40, whole)
        self.assertIn('give door mechanism {"kind":"hinge"}', row["fix"])
        self.assertEqual(gone(door((-90, 0), **hinge), 40, whole), [])
        for turns in ((0, -90), (-90, 0)):
            for more in ({}, hinge):
                row, = gone(door(turns, **more), 40, cupboard)
                self.assertTrue(grave(row, {}))
                self.assertNotIn("mechanism", row["fix"])

    def test_the_advice_leads_down_as_well_and_into_nothing_else(self):
        """It knew only up and aside, and sent a book through the board above it."""
        upper, lower = box("upper", [0, 1.2, .6], np.array([.5, .01, .3])), box("lower", [0, .8, .6], np.array([.5, .01, .3]))
        ceiling, top = box("ceiling", [0, 2.55, 0], np.array([3, .05, 3])), box("top", [0, .73, .6], np.array([.6, .02, .4]))
        for title, way, half, things in (("a book between two boards", ((0, 0, 1.1, 0, 0), (30, 0, 1.105, .6, 0)), (.1, .12, .08), (upper, lower)),
                                         ("a cup from below", ((0, 0, .9, .6, 0), (30, 0, 1.18, .6, 0)), (.04, .05, .04), (upper, lower)),
                                         ("a box under a table", ((0, 0, .55, -.3, 0), (30, 0, .55, .6, 0)), (.2, .2, .2), (top,)),
                                         ("a box at the ceiling", ((0, 0, 1.5, 0, 0), (30, 0, 2.35, 0, 0)), (.2, .2, .2), (ceiling,))):
            with self.subTest(title):
                args = carried(*way, half=half)
                row, = gone(args, 40, *things)
                self.assertTrue(grave(row, args))
                self.assertIn(" too high for ", row["fix"])
                self.assertEqual([r for r in gone(followed(args, row["fix"], 40), 40, *things) if grave(r, args)], [], row["fix"])

    def test_a_cup_that_is_put_into_a_drawer_goes_in_with_it(self):
        """What it did before it lay there spoiled it: 'cup 0.24 m in cabinet'."""
        cabinet = box("cabinet", [0, .45, .28], np.array([.35, .45, .28]))
        args = carried((0, 0, .5, -.1, 0), (40, 0, .5, -.1, 0), (70, 0, .5, .25, 0), half=(.3, .1, .25))
        args["obstacles"] = [box("bottom", [0, .43, -.1], np.array([.3, .01, .25]), object="box"), box("front", [0, .5, -.36], np.array([.3, .1, .01]), object="box")]
        for ways, tall in (([(0, [0, .9, -.2]), (30, [0, .5, -.2]), (40, [0, .5, -.2]), (70, [0, .5, .15])], .05), ([(0, [0, .9, -.2]), (30, [0, .5, -.2]), (40, [0, .5, -.2]), (70, [0, .5, .14])], .05),
                           ([(0, [0, 1.1, -.2]), (30, [0, .7, -.2]), (40, [0, .7, -.2]), (70, [0, .7, .15])], .25)):
            cup = dict(name="cup", origin=ways[0][1], keys=[dict(frame=f, position=spot) for f, spot in ways])
            both = dict(args, objects=[*args["objects"], cup], obstacles=[*args["obstacles"], box("mug", ways[0][1], np.array([.04, tall, .04]), object="cup")])
            rows = [row for row in gone(both, 80, cabinet) if grave(row, both)]
            self.assertEqual([row["object"] for row in rows], ["cup"] if tall > .1 else [], rows)

    def test_a_load_a_little_inside_is_a_small_fault(self):
        """The poses still get their drawing. A sentence that only repeats a measured row counted as 9 metres."""
        from motion_between_request import SMALL, faults
        args = carried((0, 0, 1.2, 0, 0), (30, 0, 1.2, .4, 0), (50, 0, .86, .6, 0))
        rows = gone(args, 60, TABLE)
        fault, = faults(dict(loadClearance=rows, warnings=said(rows, args)))
        self.assertAlmostEqual(fault[1], .03)
        self.assertLess(fault[1], SMALL)
        thin = dict(rows[0], through=True)
        self.assertGreater(max(size for _, size, _ in faults(dict(loadClearance=[thin], warnings=said([thin], args)))), SMALL)

    def test_other_shapes_and_things_that_stand_still(self):
        """A ring that met something once ended the whole job with an IndexError."""
        wall = box("wall", [0, 1.2, 1.3], np.array([1, 1.2, .1]))
        shapes = dict(ring=dict(center=[0, 1, .45], axis=[0, 0, 1], radius=.1, thickness=.02), cylinder={"from": [0, .95, .45], "to": [0, 1.05, .45], "radius": .1},
                      capsule={"from": [0, .95, .45], "to": [0, 1.05, .45], "radius": .1}, convex=dict(points=[[x, 1+y, .45+z] for x in (-.1, .1) for y in (-.1, .1) for z in (-.1, .1)]))
        for shape, form in shapes.items():
            with self.subTest(shape):
                args = carried((0, 0, 1, .45, 0), (30, .2, 1.1, 1.3, 0))
                args["obstacles"] = [dict(name="crate", object="box", shape=shape, **form)]
                self.assertEqual([row["obstacle"] for row in gone(args, 40, wall)], ["wall"])
        # What has a name of its own and never moves is furniture.
        args = carried((0, 0, 1.2, 0, 0), (30, 0, 1.2, .4, 0), (50, 0, .84, .6, 0))
        args["objects"].append(dict(name="stool", origin=[0, 0, .6]))
        row, = gone(args, 60, dict(TABLE, object="stool"))
        self.assertIn("Its place at frame 50 is 0.05 m too low", row["fix"])

    def test_a_box_that_goes_through_the_edge_of_a_table(self):
        way = (0, 0, .89, .6, 0), (22, 0, 1.08, .42, 0), (44, .4, .98, -.08, 90), (66, 0, .98, -.52, 180), (114, 0, .98, -1.72, 180), (136, 0, .99, -2.02, 180)
        row, = gone(carried(*way), 140, TABLE, OTHER)
        self.assertEqual((row["object"], row["solid"], row["obstacle"], row["by"]), ("box", "crate", "other", "keys"))
        self.assertNotIn("joint", row)
        self.assertAlmostEqual(row["depthMetres"], .01, delta=.002)
        way = *way[:3], (66, 0, .90, -.52, 180), (114, 0, .90, -1.72, 180), way[-1]
        row, = gone(carried(*way), 140, TABLE, OTHER)
        self.assertGreater(row["depthMetres"], .07)
        self.assertEqual(gone(followed(carried(*way), row["fix"], 140), 140, TABLE, OTHER), [])
        with motion_rules.by(63):
            self.assertEqual(gone(carried(*way), 140, TABLE, OTHER), [])

    def test_a_place_that_is_too_low_and_one_that_is_wrong_from_the_start(self):
        row, = gone(carried((0, 0, 1.2, 0, 0), (30, 0, 1.2, .4, 0), (50, 0, .84, .6, 0)), 60, TABLE)
        self.assertIn("Its place at frame 50 is 0.05 m too low for table. Write position [0.00, 0.89, 0.60]", row["fix"])
        self.assertEqual(gone(carried((0, 0, 1.2, 0, 0), (30, 0, 1.2, .4, 0), (50, 0, .89, .6, 0)), 60, TABLE), [])
        row, = gone(carried((10, 0, .84, .6, 0), (30, 0, 1.1, .4, 0), (50, 0, 1.1, 0, 0)), 60, TABLE)
        self.assertIn("in each other from the start", row["fix"])
        self.assertEqual(row["startFrame"], 10)

    def test_what_is_too_high_to_lift_over_and_a_way_between_two_frames(self):
        pillar = box("pillar", [0., 1.2, 0.], np.array([.05, 1.2, .05]))
        row, = gone(carried((0, -.8, 1, 0, 0), (40, .8, 1.1, 0, 45)), 50, pillar)
        self.assertIn("Take box around pillar", row["fix"])
        row, = gone(carried((0, -.8, 1, 0, 0), (1, .8, 1.3, 0, 45), half=(.05, .05, .05)), 3, pillar)
        self.assertEqual(row["betweenFrames"], [0, 1])

    def test_a_drawer_in_its_cabinet(self):
        block = [box("cabinet", [0, .45, .28], np.array([.35, .45, .28]))]
        # Drawn a little too tight: a centimetre in its board, half of one in a side.
        boards = [box("board", [0, .385, .28], np.array([.33, .025, .28])), box("side", [-.31, .45, .28], np.array([.015, .45, .28])), box("lid", [0, .63, .28], np.array([.33, .02, .28]))]
        shut, out = (0, .5, .25, 0), (0, .5, -.1, 0)
        for cabinet in (block, boards):
            for way in ([(10, *shut), (30, *out)], [(10, *out), (30, *shut)], [(10, *shut), (25, *out), (45, *shut)]):
                with self.subTest(cabinet=cabinet[0]["name"], way=way):
                    self.assertEqual(gone(carried(*way, half=(.3, .1, .25)), 50, *cabinet), [])
        # What it carries comes along, and what stands in its way is told.
        args = carried((10, *shut), (30, *out), half=(.3, .1, .25))
        args["objects"].append(dict(args["objects"][0], name="cup", origin=[0, .5, .2], keys=[dict(frame=10, position=[0, .5, .2]), dict(frame=30, position=[0, .5, -.15])]))
        args["obstacles"].append(box("mug", [0, .5, .2], .04, object="cup"))
        self.assertEqual(gone(args, 50, *block), [])
        chair = box("chair", [0, .45, -.3], np.array([.2, .45, .1]))
        rows = gone(args, 50, *block, chair)
        self.assertEqual({row["obstacle"] for row in rows}, {"chair"})
        self.assertIn("Write position [0.00, 0.50, 0.05] there", rows[0]["fix"])
        # A box that is pushed along a table is no drawer.
        row, = gone(carried((10, 0, .85, .6, 0), (30, .2, .85, .6, 0)), 50, TABLE)
        self.assertAlmostEqual(row["depthMetres"], .04)

    def test_every_door_and_drawer_of_the_kits_opens_and_shuts(self):
        import motion_drive
        import motion_kit
        from motion_kits import PRESETS
        parts, wrong = 0, {}
        for preset in PRESETS:
            kit = motion_kit.Kit(dict(preset=preset))
            for name in kit.parts:
                for share in (1., .5):
                    row = kit.part(name)
                    wide = share*abs(row["mechanism"]["limit"])
                    for way in ((0., wide), (wide, 0.), (0., wide, 0.)):
                        parts += 1
                        args = dict(objects=[dict(row, keys=[motion_drive._key(row, 20*k, q) for k, q in enumerate(way)])], obstacles=[kit.solid(solid) for solid in kit.solids])
                        # A door keeps its size, whoever opens it.
                        for size in (.5, 1., 2.):
                            with self.subTest(preset=preset, part=name, way=way, size=size):
                                self.assertEqual(gone(dict(args, characterScale=size), 50), [])
                if row["mechanism"]["kind"] == "hinge":
                    args["objects"][0]["keys"][1]["degrees"] *= -1
                    wrong[preset] = [row["fix"] for row in gone(args, 50)]
        self.assertGreater(parts, 50)
        # The wrong sign of degrees turns a car door into the seat and that of a cupboard into its shelves. A house door has room on both sides.
        self.assertEqual([preset for preset, rows in wrong.items() if not rows], ["house-door"])
        self.assertTrue(all("the other way" in text for rows in wrong.values() for text in rows))

    def test_a_door_that_is_only_written_as_a_box(self):
        door = dict(objects=[dict(name="door", origin=[.4, 0, 0], keys=[dict(frame=5, degrees=0), dict(frame=35, degrees=95)])], obstacles=[box("leaf", [0, 1, .02], np.array([.4, 1, .02]), object="door")])
        wall, latch = box("wall", [.95, 1.2, .1], np.array([.54, 1.2, .1])), box("latch", [-.95, 1.2, .1], np.array([.54, 1.2, .1]))
        self.assertEqual(gone(door, 40, wall, latch), [])
        for middle in ([.35, .4, .6], [.35, .4, -.6]):
            table = box("table", middle, np.array([.1, .4, .1]))
            seen = [row["obstacle"] for row in gone(door, 40, wall, latch, table)]
            back = dict(door, objects=[dict(door["objects"][0], keys=[dict(frame=5, degrees=0), dict(frame=35, degrees=-95)])])
            self.assertEqual(sorted([*seen, *(row["obstacle"] for row in gone(back, 40, wall, latch, table))]), ["table"])

    def test_who_moves_and_what_was_held_before(self):
        # Two that meet are told once, two that go together never.
        first, second = carried((0, -.6, 1, 0, 0), (30, .6, 1.2, 0, 0), half=(.05,)*3), carried((0, .6, 1, 0, 0), (30, -.6, 1.2, 0, 0), half=(.05,)*3)
        second["objects"][0]["name"], second["obstacles"][0]["object"], second["obstacles"][0]["name"] = "ball", "ball", "skin"
        both = dict(objects=first["objects"]+second["objects"], obstacles=first["obstacles"]+second["obstacles"])
        row, = gone(both, 40)
        self.assertEqual({row["object"], row["otherObject"]}, {"box", "ball"})
        again = deepcopy(both)
        again["objects"][1]["keys"] = deepcopy(again["objects"][0]["keys"])
        for key in again["objects"][1]["keys"]:
            key["position"][0] += .02
        again["objects"][1]["origin"] = [-.58, 1, 0]
        again["obstacles"][1].update(boxMin=[-.63, .95, -.05], boxMax=[-.53, 1.05, .05])
        self.assertEqual(gone(again, 40), [])
        # While a hand holds it, the hand is what the row names. A partner's thing is the partner's.
        args = carried((0, -.6, 1, 0, 0), (30, .6, 1.2, 0, 0))
        post = box("post", [0., 1., 0.], np.array([.02, 1., .02]))
        self.assertEqual(len(gone(args, 40, post)), 1)
        track = solver.tracks_of(args, 40, None)["box"]
        self.assertEqual(gone(dict(args, objects=[dict(args["objects"][0], track=track)]), 40, post), [])

    def test_a_window_knows_the_whole_way(self):
        block = box("cabinet", [0, .45, .28], np.array([.35, .45, .28]))
        args = carried((10, 0, .5, .25, 0), (40, 0, .5, -.3, 0), half=(.3, .1, .25))
        for window in ((0, 50), (15, 20), (20, 50), (45, 50)):
            self.assertEqual(gone(args, 50, block, window=window), [])
        way = carried((0, -.8, 1, 0, 0), (40, .8, 1.1, 0, 45))
        pillar = box("pillar", [0., 1.2, 0.], np.array([.05, 1.2, .05]))
        row, = gone(way, 50, pillar)
        part, = gone(way, 50, pillar, window=(20, 50))
        self.assertEqual((part["startFrame"], part["endFrame"]), (20, row["endFrame"]))
        self.assertEqual(gone(way, 50, pillar, window=(40, 50)), [])


class OwnWayOfATake(KeyTests):
    def test_the_take_fails_and_the_advice_mends_it(self):
        hands = {f"{side}Hand": dict(space="box", position=[x, .06, 0], palm=[-np.sign(x), 0, 0], fingers="open") for side, x in (("left", .18), ("right", -.18))}
        args = dict(carried((10, -.22, 1.0, .42, 0), (40, .22, 1.0, .42, 0), half=(.15, .1, .1)), frames=60, layers=dict(alive=0),
                    poses=[dict(frame=0, way="auto", **hands), dict(frame=10, **hands), dict(frame=40, **hands), dict(frame=59, **hands)])
        # A post between the two places. It is 6 cm higher than the bottom of the box.
        args["obstacles"].append(box("post", [0., .48, .5], np.array([.03, .48, .03])))
        old = dict(args, obstacles=args["obstacles"][:1])
        result, data, _ = self.author(**args)
        keys = result["keys"]
        row, = keys["loadClearance"]
        self.assertGreater(row["depthMetres"], .04)
        self.assertFalse(keys["passed"])
        told, = [text for text in keys["warnings"] if text.startswith("'crate' on 'box' is ")]
        self.assertTrue(told.endswith(motion_keys.motion_readback.FAILS))
        self.assertIn(row["peakFrame"], keys["reviewFrames"])
        motion_keys.verify(data, args, result, new=True)
        found = motion_findings.poses(keys, motion_findings.Left())
        one, = [item for item in found if item["code"] in ("load_overlap", "load_inside")]
        self.assertEqual((one["code"], one["status"]), ("load_overlap", "failed"))
        clear, _, _ = self.author(**old)
        self.assertTrue(clear["keys"]["passed"], clear["keys"]["warnings"])
        self.assertNotIn("loadClearance", clear["keys"])
        height, start, end = re.search(r"take box over it at a height of ([\d.]+) or more, the second number of position, from frame (\d+) to (\d+): add a key at each\.", told).groups()
        first, last = args["objects"][0]["keys"]
        lifted = [dict(first, frame=int(f), position=[row["position"][0], float(height), .42]) for f, row in ((start, first), (end, last))]
        for key in lifted:
            key["position"][0] = round(-.22+.44*(key["frame"]-10)/30, 3)
        mended, _, _ = self.author(**dict(args, objects=[dict(args["objects"][0], keys=[first, *lifted, last])]))
        self.assertTrue(mended["keys"]["passed"], mended["keys"]["warnings"])
        # By the rules that older works were made with it still passes.
        with motion_rules.by(63):
            before, data, _ = self.author(**args)
            self.assertTrue(before["keys"]["passed"], before["keys"]["warnings"])
            self.assertNotIn("loadClearance", before["keys"])
        motion_keys.verify(data, args, before)


class Feedback(KeyTests):
    @staticmethod
    def request():
        # A shorter first pull leaves the pot below the board even though the grip has already cleared its lip.
        args = pull()
        args["poses"][3]["rightHand"]["position"][2] = .27
        return args

    def test_a_clear_hand_and_a_buried_load_trigger_a_verified_second_route(self):
        args = self.request()
        original = deepcopy(args)
        with motion_rules.by(11):
            old, first, _ = self.author(**args)
        self.assertTrue(old["keys"]["passed"])
        self.assertNotIn("loadClearance", old["keys"])
        self.assertNotIn("path", old["keys"]["wayRequests"][0])
        motion_keys.verify(first, args, old)
        result, data, _ = self.author(**args)
        self.assertEqual(args, original)
        keys = result["keys"]
        self.assertTrue(keys["passed"])
        self.assertFalse(keys.get("loadClearance"))
        report = keys["wayRequests"][0]["path"]
        self.assertTrue(report["done"])
        self.assertIn("hand cleared", report["why"])
        self.assertGreater(report["clearanceMetres"], .005)
        self.assertGreaterEqual(keys["interaction"]["scoreV2"], old["keys"]["interaction"]["scoreV2"])
        self.assertFalse(np.array_equal(first["local_rot_mats"], data["local_rot_mats"]))
        motion_keys.verify(data, args, result, new=True)

    @older_legs()
    def test_a_named_action_keeps_its_motion_but_the_load_is_still_checked(self):
        args = self.request()
        args["poses"][3]["way"] = "bend"
        with motion_rules.by(11):
            old, first, _ = self.author(**args)
        result, data, _ = self.author(**args)
        keys = result["keys"]
        # The free left arm hangs differently since rule 64.
        names = NAMES
        rest = [i for i, name in enumerate(names) if not name.startswith("Left") or name in ("LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase")]
        np.testing.assert_array_equal(first["root_positions"], data["root_positions"])
        np.testing.assert_allclose(first["local_rot_mats"][:, rest], data["local_rot_mats"][:, rest], atol=1e-9)
        self.assertEqual(keys["wayRequests"], old["keys"]["wayRequests"])
        # From rule 64 on a load this deep inside something fails the take. Until then it was only listed.
        self.assertEqual((keys["passed"], old["keys"]["passed"]), (False, True))
        with motion_rules.by(63):
            listed, _, _ = self.author(**args)
        self.assertTrue(listed["keys"]["passed"])
        # They measure the same. The new ones also tell that the cup came up through the front of the board.
        self.assertEqual(listed["keys"]["loadClearance"], [{key: value for key, value in row.items() if key != "through"} for row in keys["loadClearance"]])
        row = keys["loadClearance"][0]
        self.assertTrue(row["through"])
        self.assertEqual((row["solid"], row["obstacle"], row["joint"]), ("vessel", "upper", "right-hand"))
        self.assertGreater(row["depthMetres"], .04)
        self.assertIn("upper", row["fix"])
        motion_keys.verify(data, args, result, new=True)
        for change in ("remove", "alter"):
            wrong = deepcopy(result)
            if change == "remove":
                wrong["keys"].pop("loadClearance")
            else:
                wrong["keys"]["loadClearance"][0]["depthMetres"] = 0.
            with self.assertRaises(ValueError):
                motion_keys.verify(data, args, wrong, new=True)


if __name__ == "__main__":
    unittest.main()
