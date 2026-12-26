"""Bodies and things in the air: gravity on the mass, free turns, throws, catches, bounces."""
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import motion_flight
import motion_keys
import motion_keys_solve as solver
from test_motion_keys import KeyTests

BOTH = ["left-foot@ground", "right-foot@ground"]
FALL = 9.81/30**2


def flip(**window):
    """A back somersault from the ground, tucked in the middle."""
    feet = lambda y, z, pitch=0: {k: dict(space="pelvis", position=[x, y, z], pitchDegrees=pitch) for k, x in (("leftFoot", .1), ("rightFoot", -.1))}  # noqa: E731
    down = {k: dict(position=[x, 0, 0]) for k, x in (("leftFoot", .1), ("rightFoot", -.1))}
    hands = lambda y, z: {k: dict(space="pelvis", position=[x, y, z]) for k, x in (("leftHand", .2), ("rightHand", -.2))}  # noqa: E731
    back = {k: dict(position=[x, 0, -.7]) for k, x in (("leftFoot", .1), ("rightFoot", -.1))}
    return dict(frames=60, poses=[
        dict(frame=0, support=BOTH, pelvis=dict(position=[0, .75, 0], pitchDegrees=10), **down, **hands(.1, -.3)),
        dict(frame=10, support=BOTH, pelvis=dict(position=[0, 1.02, -.05], pitchDegrees=-8), **down, **hands(.95, .15)),
        dict(frame=19, support=[], pelvis=dict(position=[0, 1.3, -.3], pitchDegrees=-160), spine=dict(leanDegrees=35), **feet(-.35, .3), **hands(-.1, .42)),
        dict(frame=30, support=BOTH, pelvis=dict(position=[0, .9, -.65], pitchDegrees=-345), spine=dict(leanDegrees=10), **back, **hands(.3, .4)),
        dict(frame=40, support=BOTH, pelvis=dict(position=[0, .7, -.7], pitchDegrees=-340), **back, **hands(.3, .4)),
        dict(frame=59, support=BOTH, pelvis=dict(position=[0, .98, -.7], pitchDegrees=-360), **back)],
        ballistic=[dict(startFrame=10, endFrame=30, **window)])


def falls(way):
    """Largest distance of a path (n, 3) from one that gravity gives."""
    t = np.arange(len(way), dtype=float)
    free = way+.5*FALL*(t*t)[:, None]*[0, 1, 0]
    line = np.stack([np.polyval(np.polyfit(t, v, 1), t) for v in free.T], axis=1)
    return float(np.linalg.norm(free-line, axis=1).max())


class BodyTests(KeyTests):
    def test_the_mass_flies_on_the_curve_and_the_hips_about_it(self):
        result, _, tracks = self.author(**flip())
        mass = motion_flight.mass(tracks["posed_joints"])
        self.assertLess(falls(mass[10:31]), .006)
        self.assertGreater(falls(tracks["root_positions"][10:31]), .03)
        # No jerk where the feet leave and touch the ground.
        step = np.diff(mass, axis=0)
        self.assertLess(np.linalg.norm(step[10]-step[9]), .04)
        self.assertEqual(result["keys"]["ballistic"][0]["pelvis"][0][0], 10)
        _, _, tracks = self.author(**flip(about="pelvis"))
        self.assertLess(falls(tracks["root_positions"][10:31]), .002)

    def test_a_free_body_keeps_its_angular_momentum(self):
        def drive(**window):
            result, _, tracks = self.author(**flip(**window))
            turned = tracks["global_rot_mats"][10:31, 0]
            seen = np.einsum("nji,nkj->nki", turned, tracks["posed_joints"][10:31]-tracks["root_positions"][10:31, None])
            return result, tracks, motion_flight.momentum(turned, seen)[1:-1, 0]
        result, tracks, free = drive(turn="free")
        # It was .145 up to 2.3.1, with feet that turned over by 105 degrees in one frame, and is .166 with feet that go along with the body.
        self.assertLess(np.ptp(free), .18*np.abs(free).mean())
        for side in ("left", "right"):
            _, knee, ankle = solver.SIDES[side]["leg"]
            foot, shin = tracks["global_rot_mats"][8:35, ankle].astype(float), tracks["global_rot_mats"][8:35, knee].astype(float)
            self.assertLess(np.degrees(np.linalg.norm(solver.vector(solver.inv(foot[:-1]) @ foot[1:]), axis=1)).max(), 55)
            self.assertLess(np.degrees(np.linalg.norm(solver.vector(solver.inv(shin) @ foot), axis=1)).max(), 60)
        self.assertLess(free.mean(), 0)
        asked, _, keyed = drive()
        self.assertGreater(np.ptp(keyed), .5*np.abs(keyed).mean())
        self.assertTrue(any('"turn": "free"' in w for w in asked["keys"]["warnings"]))
        # Once round, and it lands as it was asked to.
        pitch = Rotation.from_matrix(tracks["global_rot_mats"][[10, 30], 0]).as_euler("YXZ", degrees=True)[:, 1]
        np.testing.assert_allclose(pitch, [-8, 15], atol=1.)
        way = np.degrees(solver.vector(solver.inv(tracks["global_rot_mats"][10:30, 0]) @ tracks["global_rot_mats"][11:31, 0]))[:, 0].sum()
        self.assertAlmostEqual(way, -337, delta=4)


class FlipTests(KeyTests):
    def flip(self, turn=None, down=-342, middle=()):
        both, tuck = ["left-foot@ground", "right-foot@ground"], dict(space="pelvis", position=[.1, -.34, .26])
        poses = [dict(frame=0, support=both), dict(frame=20, support=both, move="jump", pelvis=dict(position=[0, 1.03, 0], pitchDegrees=-8)),
                 dict(frame=31, support=[], leftFoot=tuck, rightFoot=dict(tuck, position=[-.1, -.34, .26]), spine=dict(leanDegrees=30), move="jump"), *middle,
                 dict(frame=44, support=both, pelvis=dict(position=[0, .9, -.5], pitchDegrees=down)), dict(frame=60, support=both, pelvis=dict(pitchDegrees=down-18 if down < -300 else down))]
        result, _, tracks = self.author(poses=sorted(poses, key=lambda row: row["frame"]), ballistic=[dict(startFrame=20, endFrame=44, **({"turn": turn} if turn else {}))])
        return result, np.degrees(np.unwrap(np.arctan2(tracks["global_rot_mats"][:, 0, 1, 2], tracks["global_rot_mats"][:, 0, 1, 1]))), tracks

    def test_a_free_flip_needs_only_its_ends(self):
        result, tilt, tracks = self.flip("free")
        self.assertAlmostEqual(abs(tilt[44]-tilt[20]), 334, delta=12)
        self.assertLess(tracks["global_rot_mats"][28:38, 0, 1, 1].min(), -.9)      # Upside down on the way.
        self.assertAlmostEqual(result["keys"]["ballistic"][0]["turnsDegrees"], 334, delta=25)
        # Half a turn and more than one count as they are written too.
        _, tilt, _ = self.flip("free", down=-702)
        self.assertAlmostEqual(abs(tilt[44]-tilt[20]), 694, delta=20)

    def test_a_flip_that_takes_the_short_way_is_told(self):
        result, tilt, _ = self.flip()
        self.assertLess(abs(tilt[44]-tilt[20]), 60)                                # What a request without the word always meant.
        self.assertTrue(any("-342" in w and "short way" in w for w in result["keys"]["warnings"]), result["keys"]["warnings"])


class ThingTests(KeyTests):
    def things(self):
        return {row["name"]: (np.array(row["positions"]), Rotation.from_quat(row["quaternions"]).as_matrix()) for row in json.loads(
            (self.home/"jobs"/f"{self.count:032x}"/"objects.json").read_text("utf8"))["objects"]}

    def toss(self, **flight):
        hand = lambda y, z=.4, x=-.2: dict(position=[x, y, z], palm="up", fingers="open")  # noqa: E731
        poses = [dict(frame=0, rightHand=hand(1.05)), dict(frame=8, rightHand=hand(.95)), dict(frame=14, rightHand=hand(1.3), head=dict(lookAt="ball")), dict(frame=17, rightHand=hand(1.5)),
                 dict(frame=26, head=dict(lookAt="ball")), dict(frame=36, leftHand=hand(1.1, .4, .2), rightHand=hand(1.0)), dict(frame=50, leftHand=hand(1.0, .4, .2))]
        return self.author(poses=poses, objects=[dict(name="ball", origin=[-.2, 1.09, .4], held=[
            dict(joint="right-hand", startFrame=0, endFrame=14), dict(joint="left-hand", startFrame=36, endFrame=51)], flights=[dict(startFrame=14, endFrame=36, radiusMetres=.035, **flight)])])

    def test_a_ball_is_tossed_from_one_hand_and_caught_with_the_other(self):
        result, _, tracks = self.toss()
        ball = self.things()["ball"][0]
        self.assertLess(falls(ball[14:36]), 1e-4)
        palm = solver.points(tracks, solver.skeleton(77), "left-hand")
        self.assertLess(np.linalg.norm(ball[36:]-palm[36:], axis=1).max(), .05)
        # The hand throws it: it has nearly the speed of the ball when that leaves.
        row = result["keys"]["flights"][0]
        self.assertGreater(row["handMetresPerSecond"], .6*row["leavesMetresPerSecond"])
        self.assertLess(row["handOffDegrees"], 25)
        # The eyes go up with it.
        up = tracks["global_rot_mats"][:, 6, 1, 2]
        self.assertGreater(up[24:28].max(), up[8]+.3)

    def test_what_is_let_go_falls_bounces_and_lies(self):
        poses = [dict(frame=0, rightHand=dict(position=[-.3, 1.2, .5], palm="down")), dict(frame=90, rightHand=dict(position=[-.3, 1.2, .5], palm="down"))]
        ball = dict(name="ball", origin=[-.3, 1.15, .5], held=[dict(joint="right-hand", startFrame=0, endFrame=5)], flights=[dict(startFrame=5, radiusMetres=.05, bounce=.6)])
        _, _, _ = self.author(poses=poses, objects=[ball])
        way = self.things()["ball"][0]
        self.assertGreater(way[:, 1].min(), .049)
        low = [t for t in range(6, 60) if way[t, 1] <= min(way[t-1, 1], way[t+1, 1]) and way[t, 1] < .12]
        self.assertGreater(way[low[0]:low[0]+20, 1].max(), .25)
        self.assertAlmostEqual(way[-1, 1], .05, delta=.005)
        # On a table it stays up there.
        self.author(poses=poses, objects=[dict(ball, flights=[dict(startFrame=5, radiusMetres=.05, bounce=0)])], obstacles=[dict(name="table", boxMin=[-1, .7, .2], boxMax=[1, .74, 1])])
        self.assertAlmostEqual(self.things()["ball"][0][-1, 1], .79, delta=.005)

    def test_a_hand_finds_what_flew_there_at_any_size(self):
        """Lengths of a scene are real, whoever plays in it. The palm of the delivered motion is on the ball of the delivered objects."""
        for size in (.6, .8, 1., 1.6):
            at = lambda x, y, z: [round(v*size, 4) for v in (x, y, z)]  # noqa: B023, E731
            stand = lambda f, **more: dict(frame=f, support=["left-foot@ground", "right-foot@ground"], pelvis=dict(position=at(0, 1, 0)), **more)  # noqa: B023, E731
            pick = [stand(0), stand(30, rightHand=dict(position=[0, 0, 0], space="ball", palm="inward")), stand(46, rightHand=dict(position=at(-.3, 1.2, .4)))]
            held = [dict(joint="right-hand", startFrame=30, endFrame=47)]
            table = dict(name="table", boxMin=at(-.6, .0, .15), boxMax=at(.3, .86, .8))
            for name, flight, more in (("to", dict(startFrame=2, endFrame=14, to=at(-.1, .9, .3), stick=True), {}),
                                       ("table", dict(startFrame=2, endFrame=24, velocity=[0., 0., 0.], radiusMetres=.04, bounce=0.), dict(obstacles=[table])),
                                       ("light", dict(startFrame=2, endFrame=26, to=at(-.1, .9, .3), gravity=2., stick=True), {})):
                with self.subTest(size=size, flight=name):
                    ball = dict(name="ball", origin=at(-.1, 1., 1.2) if name != "table" else at(-.1, 1., .3), flights=[flight], held=held)
                    result, _, tracks = self.author(frames=48, poses=pick, objects=[ball], characterScale=size, layers=dict(alive=0), face=False, **more)
                    palm, there = solver.points(tracks, solver.skeleton(77), "right-hand")*size, self.things()["ball"][0]
                    self.assertLess(np.linalg.norm(palm-there, axis=1)[30:46].max(), .012, result["keys"]["warnings"])
                    if name == "table":
                        self.assertAlmostEqual(there[29, 1], .86*size+.04, delta=.004)

    def test_a_throw_takes_its_speed_from_the_hand_at_any_size(self):
        for size in (.7, 1.4):
            at = lambda x, y, z: [round(v*size, 4) for v in (x, y, z)]  # noqa: B023, E731
            stand = lambda f, *place: dict(frame=f, support=["left-foot@ground", "right-foot@ground"], pelvis=dict(position=at(0, 1, 0)), rightHand=dict(position=at(*place), palm="up"))  # noqa: B023, E731
            poses = [stand(0, -.2, .95, .35), stand(8, -.2, .9, .33), stand(14, -.2, 1.15, .45), stand(17, -.2, 1.3, .52), stand(30, -.2, 1.0, .35)]
            ball = dict(name="ball", origin=at(-.2, .97, .35), held=[dict(joint="right-hand", startFrame=0, endFrame=14)], flights=[dict(startFrame=14, endFrame=40, to=at(-.2, 1., 1.8), radiusMetres=.03)])
            result = self.author(frames=48, poses=poses, objects=[ball], characterScale=size, layers=dict(alive=0), face=False)[0]
            row = result["keys"]["flights"][0]
            self.assertGreater(row["handMetresPerSecond"], .53*row["leavesMetresPerSecond"], (size, row))
            self.assertLess(row["handOffDegrees"], 20)

    def test_a_spear_flies_point_first_and_sticks(self):
        poses = [dict(frame=0, rightHand=dict(position=[-.3, 1.7, -.3], thumb=[0, 0, -1], fingers="grip")), dict(frame=10, rightHand=dict(position=[-.3, 1.95, .35], thumb=[0, -.2, -1], fingers="grip")),
                 dict(frame=13, rightHand=dict(position=[-.2, 1.6, .6]))]
        spear = dict(name="spear", points=[0, .9, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=10, snap=True)],
                     flights=[dict(startFrame=10, endFrame=40, to=[-.3, 1.3, 8], turning="along", stick=True)])
        self.author(poses=poses, frames=60, objects=[spear])
        at, turned = self.things()["spear"]
        way = np.diff(at, axis=0)
        ahead = np.sum(-turned[16:39, :, 1]*way[16:39]/np.linalg.norm(way[16:39], axis=1, keepdims=True), axis=1)
        self.assertGreater(ahead.min(), .995)
        self.assertLess(np.linalg.norm(at[40]-[-.3, 1.3, 8]), .01)
        self.assertLess(np.linalg.norm(np.diff(at[52:], axis=0), axis=1).max(), .01)
        self.assertGreater(np.linalg.norm(turned[41]-turned[40]), .005)

    def test_a_thing_stays_where_it_is_until_it_is_taken(self):
        poses = [dict(frame=0), dict(frame=20, rightHand=dict(position=[0, 0, 0], space="stick", thumb=[0, 1, 0])), dict(frame=30, rightHand=dict(position=[-.3, 1.3, .4]))]
        self.author(poses=poses, frames=50, objects=[dict(name="stick", points=[0, .5, 0], keys=[dict(frame=0, position=[-.4, 1., .3], degrees=0), dict(frame=45, position=[-1, .3, 2], degrees=90)],
                                                          held=[dict(joint="right-hand", startFrame=20, endFrame=31)])])
        self.assertLess(np.ptp(self.things()["stick"][0][:20], axis=0).max(), 1e-6)

    def test_what_cannot_fly_is_refused(self):
        held = [dict(joint="right-hand", startFrame=0, endFrame=10)]
        for change, text in ((dict(flights=[dict(startFrame=5)]), "holds"), (dict(flights=[dict(startFrame=10, endFrame=20)]), "nothing says where"), (dict(flights=[dict(startFrame=10, to=[0, 1, 2])]), "needs endFrame"),
                             (dict(flights=[dict(startFrame=10, endFrame=11, to=[0, 1, 2])]), "2 frames"), (dict(flights=[dict(startFrame=10)], keys=[dict(frame=0, position=[0, 1, 0]), dict(frame=30, position=[0, 1, 0])]), "during its flight")):
            with self.subTest(text=text):
                row = dict(dict(name="ball", origin=[-.3, 1, .3], held=held), **change)
                with self.assertRaisesRegex(ValueError, text):
                    motion_keys.validate(dict(poses=[dict(frame=0), dict(frame=40)], objects=[row]))



class FloorTests(KeyTests):
    def thing(self, row, frames=51, **more):
        result, _, _ = self.author(frames=frames, poses=[dict(frame=0), dict(frame=frames-1)], objects=[row], **more)
        saved = __import__("json").loads((self.home/"jobs"/f"{self.count:032x}"/"objects.json").read_text("utf8"))["objects"][0]
        return result["keys"], np.array(saved["positions"])

    def test_what_starts_a_little_in_the_floor_comes_out_of_it(self):
        ball = dict(name="ball", origin=[.6, .01, .45], flights=[dict(startFrame=12, velocity=[0, 0, 4])])
        keys, way = self.thing(ball)
        self.assertGreater(way[:, 1].min(), 0.)
        self.assertAlmostEqual(way[-1, 1], .04, delta=.005)
        self.assertLess(np.abs(np.diff(way[:, 1])).max(), .015)               # Not in one jump.
        self.assertGreater(way[-1, 2], 1.5)
        self.assertTrue(keys["passed"], keys["warnings"])
        for low in (.005, -.03):
            keys, way = self.thing(dict(ball, origin=[.6, low, .45]))
            self.assertGreaterEqual(way[-1, 1], .035)

    def test_a_cup_let_go_in_a_table_top_ends_on_it(self):
        table = dict(name="table", boxMin=[.4, 0, .2], boxMax=[1.2, .7, .9])
        keys, way = self.thing(dict(name="cup", origin=[.8, .71, .5], flights=[dict(startFrame=5, velocity=[0, 0, 0])]), obstacles=[table])
        self.assertAlmostEqual(way[-1, 1], .74, delta=.006)
        # Under a table it falls to the floor and not up.
        table.update(boxMin=[.4, .68, .2])
        _, way = self.thing(dict(name="cup", origin=[.8, .5, .5], flights=[dict(startFrame=5, velocity=[0, 0, 0])]), obstacles=[table])
        self.assertAlmostEqual(way[-1, 1], .04, delta=.006)

    def test_what_ends_below_the_floor_fails_the_take(self):
        keys, way = self.thing(dict(name="ball", origin=[.6, 1., .4], flights=[dict(startFrame=5, endFrame=20, to=[.6, -.6, 1.], stick=True)]))
        self.assertLess(way[-1, 1], -.5)
        self.assertFalse(keys["passed"])
        self.assertTrue(any("'ball'" in w and "below the floor" in w for w in keys["warnings"]), keys["warnings"])


class ExampleTests(KeyTests):
    def test_the_stunts_of_the_guide_pass_as_they_are_written(self):
        import plugin
        for name, flights, hits in (("sword-combo-three-hits", 0, 3), ("backflip-off-box", 0, 0), ("ball-behind-back-spear-throw", 2, 0)):
            with self.subTest(name):
                request = plugin.call("motion_guide", dict(example=name))["example"]["request"]
                keys = self.author(**request)[0]["keys"]
                self.assertTrue(keys["passed"], keys["warnings"])
                self.assertEqual((len(keys.get("flights", ())), len(keys.get("hits", ()))), (flights, hits))
                if hits:
                    self.assertTrue(all(row["speedMetresPerSecond"] > 20 for row in keys["hits"]), keys["hits"])
                if name.startswith("backflip"):
                    self.assertGreater(keys["ballistic"][0]["turnsDegrees"], 300)
                if name.startswith("vault"):
                    self.assertGreater(len(keys["steps"]), 4)

if __name__ == "__main__":
    unittest.main()
