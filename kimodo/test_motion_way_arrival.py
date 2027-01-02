"""Automatic approaches, measured from the delivered skeleton."""
import numpy as np

import motion_keys
import motion_keys_solve as solver
from test_motion_keys import KeyTests, SK


def box(name, low, high):
    return dict(name=name, boxMin=low, boxMax=high)


def scene(point, frame, side, *obstacles):
    hand = side+"Hand"
    poses = [dict(frame=0, way="auto", rightHand=dict(relax=True), leftHand=dict(relax=True)),
             dict(frame=frame, **{hand: dict(position=point)}),
             dict(frame=frame+30, **{hand: dict(relax=True)})]
    return dict(poses=poses, **(dict(obstacles=list(obstacles)) if obstacles else {}))


def scenes():
    for side, sign in (("left", 1), ("right", -1)):
        x = sign*.17
        yield "round", scene([x, .94, 3.64], 188, side,
                             box("screen", [-1.3+.26*sign, 0, 1.25], [1.3+.26*sign, 1.62, 2.31]),
                             box("rack", [-.73, .77, 3.5], [.73, .83, 4.21]))
        yield "low", scene([x, .09 if sign > 0 else .27, 2.55], 126, side)
        yield "short", scene([x, .12, 2.55], 57, side)
        width = .29+.02*sign
        yield "gap", scene([x, .93, 3.37], 176, side,
                           box("port", [-2.4, 0, .82], [-width, 2., 2.2]),
                           box("starboard", [width, 0, .82], [2.4, 2., 2.2]))
        yield "wall", scene([sign*.72, .91, 4.1], 168, side,
                            box("wall", [min(sign*.24, sign*1.27), 0, .67], [max(sign*.24, sign*1.27), 1.75, 3.13]))
        counter = box("counter", [-2.45, 0, .48], [2.45, .8, 1.1])
        a = scene([sign*1.56, .9, .61], 182, side, counter)
        a["poses"][1:1] = [dict(frame=48, **{side+"Hand": dict(position=[x, .9, .61])}),
                            dict(frame=78, **{side+"Hand": dict(relax=True)})]
        yield "along", a
        a = scene([x, .88, -1.79], 220, side)
        a["poses"].insert(1, dict(frame=39, **{side+"Hand": dict(position=[x, .93, .49])}))
        a["contacts"] = [dict(joint=side+"-hand", startFrame=39, endFrame=88)]
        yield "hold", a
        yield "edge", scene([x, .23, 2.2], 123, side, box("ledge", [-1, .61, 2.12], [1, .99, 2.74]))
        a = scene([x, .89, .54], 40, side)
        a["objects"] = [dict(name="flask", origin=[x, .8, .12], held=[dict(joint=side+"-hand", startFrame=0, endFrame=66)])]
        yield "busy", a


def palms(tracks):
    return np.stack([tracks["posed_joints"][:, j]+tracks["global_rot_mats"][:, j] @ solver.SIDES[side]["palm"]
                     for side, j in (("left", 14), ("right", 42))], axis=1)


class ArrivalTests(KeyTests):
    def test_one_hand_already_carrying_something(self):
        for side in ("left", "right"):
            a = scene([0., 0., 0.], 54, side)
            a["poses"][1][side+"Hand"].update(space="notebook", fingers="grip")
            hold = dict(joint=side+"-hand", startFrame=2, endFrame=76)
            a["objects"] = [dict(name="cup", origin=[.2, .76, .11], held=[hold]),
                            dict(name="notebook", origin=[.03, .96, .55])]
            _, rows = motion_keys.chosen(a)
            self.assertIn(f"At frame 54 the {side} hand still holds 'cup'. Put it down first or carry it with the other hand.", rows[0]["why"])
            hold["endFrame"] = 54
            self.assertNotIn("still holds", str(motion_keys.chosen(a)[1]))

    def test_turn_and_walk_along_a_long_counter(self):
        counter = box("counter", [-3.9, .64, .48], [1.2, .8, 1.08])
        a = scene([-3.37, .9, .61], 264, "right", counter)
        a["poses"][1:1] = [dict(frame=48, rightHand=dict(position=[-.17, .9, .61])),
                            dict(frame=78, rightHand=dict(relax=True))]
        filled, _ = motion_keys.chosen(a)
        stepped, notes, _ = motion_keys.walked(filled, None, 295)
        self.assertFalse(notes)
        before, walk, after = stepped["gait"]
        self.assertLessEqual(sum(len(g["falls"]) for g in (before, walk, after)), 12)
        self.assertLess(max(walk["heading"]), -50.)
        landings = [walk["feet"][foot][frame-walk["startFrame"]] for foot, frame in walk["falls"]]
        stride = np.linalg.norm(np.diff(np.array(landings[:-1])[:, [0, 2]], axis=0), axis=1)
        self.assertTrue(.5 <= stride.mean() <= .7, stride)

    def test_tight_passage(self):
        for width in (.48, .50, .55):
            with self.subTest(width=width):
                a = scene([.16, .87, 3.08], 245, "left",
                          box("left", [width/2, 0, .81], [2.8, 1.82, 1.94]),
                          box("right", [-2.8, 0, .81], [-width/2, 1.82, 1.94]))
                _, rows = motion_keys.chosen(a)
                self.assertTrue(rows[0]["done"], rows)
                _, _, tracks = self.author(**a, draft=True)
                self.assertLess(abs(tracks["root_positions"][:, 0]).max(), .08)
                self.assertGreater(tracks["root_positions"][-1, 2], 2.4)
                self.assertEqual(abs(tracks["global_rot_mats"][:, 0, 0, 2]).max() > .9, width < .50)
                self.assertFalse(motion_keys.overlaps(a, tracks, SK))

    def test_no_time_after_release(self):
        for side in ("right", "left"):
            a = scene([0., .88, -1.46], 113, side)
            a["poses"].insert(1, dict(frame=41, **{side+"Hand": dict(position=[0., .92, .49])}))
            a["contacts"] = [dict(joint=side+"-hand", startFrame=41, endFrame=106)]
            filled, rows = motion_keys.chosen(a)
            self.assertFalse(rows[-1]["done"])
            self.assertIn("106", rows[-1]["why"])
            self.assertFalse(any("move" in p for p in filled["poses"] if p["frame"] >= 41))

    def test_automatic_approaches(self):
        for kind, args in scenes():
            target = args["poses"][-2]
            i = int("rightHand" in target)
            hand = ("leftHand", "rightHand")[i]
            with self.subTest(kind=kind, hand=hand):
                filled, rows = motion_keys.chosen(args)
                if kind == "busy":
                    self.assertIn("still holds 'flask'", rows[0]["why"])
                    continue
                if kind == "short":
                    self.assertFalse(rows[0]["done"])
                    self.assertIn("more", rows[0]["why"])
                    continue
                self.assertTrue(all(row["done"] for row in rows), rows)
                poses = filled["poses"]
                moves = [k for k, p in enumerate(poses) if p.get("move")]
                start, end = poses[moves[0]]["frame"], poses[moves[-1]+1]["frame"]
                _, _, tracks = self.author(**args, draft=True)
                rot = tracks["global_rot_mats"]
                xyz, hands = tracks["posed_joints"], palms(tracks)
                f, goal = target["frame"], target[hand]["position"]
                way = xyz[start:end+1, 0][:, [0, 2]]
                steps = np.linalg.norm(np.diff(way, axis=0), axis=1)
                direction = (goal-xyz[f, 0])[[0, 2]]
                facing = rot[f, 0, [0, 2], 2]
                self.assertGreater(facing @ direction, np.cos(np.radians(30))*np.linalg.norm(direction)*np.linalg.norm(facing))
                self.assertLess(np.linalg.norm(hands[f, i]-goal), .05)
                if kind == "gap":
                    self.assertLess(steps.sum(), 3.)
                if kind == "along":
                    self.assertGreater(np.abs(rot[start:end, 0, 0, 2]).max(), .9)
                if kind == "hold":
                    error = hands[39:88, i]-args["poses"][1][hand]["position"]
                    self.assertLess(np.linalg.norm(error, axis=1).max(), .025)
                    yaw = np.degrees(np.arctan2(rot[:, :, 0, 2], rot[:, :, 2, 2]))
                    self.assertLess(np.abs((yaw[:, [69, 74]]-yaw[:, :1]+180) % 360-180).max(), 46.)
                if kind in ("edge", "wall"):
                    obj = args["obstacles"][0]
                    points = xyz[:, 6] if kind == "edge" else hands[:end]
                    gap = np.maximum(obj["boxMin"]-points, points-obj["boxMax"]).max(axis=-1)
                    self.assertGreater(gap.min(), .09 if kind == "edge" else .035)
                self.assertLess(30*steps.max(), 1.62)
                self.assertGreater(rot[start:end+1, 3, 1, 1].min(), np.cos(np.radians(10)))
                self.assertLess(np.linalg.norm(np.diff(hands, axis=0), axis=2).max()*30, 2.5)
                if kind == "low":
                    self.assertTrue(2.8 <= (end-start)/30 <= 5.1)
                    self.assertGreater(np.ptp(hands[20:end-10, i, 2]-xyz[20:end-10, 0, 2]), .15)
