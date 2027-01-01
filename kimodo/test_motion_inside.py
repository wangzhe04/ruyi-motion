"""A hand in a carton, a bin or a jar is told to come in through the opening (rules 64)."""
from copy import deepcopy
import re
import unittest

import numpy as np

import motion_inside
from motion_inside import opening
import motion_keys
import motion_rules
from motion_solids import Placed, turned
from test_motion_keys import KeyTests


def boards(name, middle, wide, low, high, wall=.015, yaw=0., **more):
    """An open box of five boards, standing at `low`."""
    (x, z), (a, b) = middle, wide
    spin, rows = turned((0., yaw, 0.)), []
    for part, (u, v), (p, q), (bottom, top) in (("bottom", (0, 0), (a, b), (low, low+wall)), ("left", (a-wall/2, 0), (wall/2, b), (low, high)), ("right", (wall/2-a, 0), (wall/2, b), (low, high)),
                                                ("far", (0, b-wall/2), (a, wall/2), (low, high)), ("near", (0, wall/2-b), (a, wall/2), (low, high))):
        at = np.array([x, 0., z])+spin @ [u, 0., v]
        rows.append(dict(name=f"{name}-{part}", boxMin=[round(float(at[0]-p), 5), bottom, round(float(at[2]-q), 5)], boxMax=[round(float(at[0]+p), 5), top, round(float(at[2]+q), 5)],
                         **(dict(turn=[0., yaw, 0.]) if yaw else {}), **more))
    return rows


TABLE = dict(name="table", boxMin=[-.7, .57, .22], boxMax=[.5, .6, .78])
CARTON = boards("carton", (.05, .5), (.2, .17), .6, .86)


def carton(**hand):
    """A hand that goes level into an open carton on a table and out again."""
    at = lambda y, z=.5: dict(position=[-.03, y, z], palm=[1, 0, 0], thumb=[0, 1, 0], **hand)  # noqa: E731
    body = dict(pelvis=dict(position=[0, .88, -.04], pitchDegrees=22), spine=dict(leanDegrees=18))
    return dict(frames=76, obstacles=[TABLE, *CARTON], poses=[
        dict(frame=0, rightHand=at(1.04), **body), dict(frame=25, rightHand=at(.74), **body), dict(frame=45, rightHand=at(.74), **body), dict(frame=75, rightHand=at(1.04), **body)])


class Opening(unittest.TestCase):
    def look(self, rows, spot, moving=None, homes=None, **more):
        return opening(Placed(rows, moving or {}, homes or {}), np.array(spot, float), 0, **more)

    def test_a_carton_is_open_at_the_top(self):
        found = self.look([TABLE, *CARTON], [-.03, .74, .5])
        self.assertEqual((found["axis"], found["sign"], found["bottom"]), (1, 1, "carton-bottom"))
        self.assertEqual(found["walls"], ["carton-far", "carton-left", "carton-near", "carton-right"])
        self.assertAlmostEqual(found["rim"], .12, 3)
        self.assertAlmostEqual(found["deep"], .125, delta=.01)

    def test_one_that_stands_askew_and_one_that_is_carried(self):
        found = self.look(boards("crate", (0., .6), (.2, .15), 0., .4, yaw=30.), [0., .2, .6])
        self.assertEqual((found["axis"], found["sign"], len(found["walls"])), (1, 1, 4))
        rows = boards("crate", (0., .6), (.2, .15), 0., .4, object="crate")
        moving = {"crate": (turned((0., 40., 0.))[None], np.array([[1., .8, 2.]]))}
        self.assertEqual(self.look(rows, [1., 1., 2.], moving, {"crate": [0., 0., .6]})["walls"], ["crate-far", "crate-left", "crate-near", "crate-right"])
        self.assertIsNone(self.look(rows, [0., .2, .6], moving, {"crate": [0., 0., .6]}))

    def test_a_round_jar_of_eight_boards(self):
        rows = [dict(name="bottom", shape="cylinder", **{"from": [0, .76, .5], "to": [0, .77, .5]}, radius=.1)]
        for k in range(8):
            x, z = .095*np.sin(k*np.pi/4), .5+.095*np.cos(k*np.pi/4)
            rows.append(dict(name=f"wall-{k}", boxMin=[x-.04, .76, z-.006], boxMax=[x+.04, 1.03, z+.006], turn=[0, 45.*k, 0]))
        found = self.look(rows, [0., .9, .5])
        self.assertEqual(found["walls"], [f"wall-{k}" for k in range(8)])
        self.assertAlmostEqual(found["rim"], .13, 3)

    def test_a_niche_is_open_at_the_front(self):
        rows = [dict(name="left", boxMin=[.3, 0, .6], boxMax=[.32, 1.8, 1.]), dict(name="right", boxMin=[-.32, 0, .6], boxMax=[-.3, 1.8, 1.]), dict(name="back", boxMin=[-.3, 0, .98], boxMax=[.3, 1.8, 1.]),
                dict(name="shelf", boxMin=[-.3, 1., .6], boxMax=[.3, 1.02, .98]), dict(name="upper", boxMin=[-.3, 1.4, .6], boxMax=[.3, 1.42, .98])]
        found = self.look(rows, [0., 1.15, .8])
        self.assertEqual((found["axis"], found["sign"], found["bottom"]), (2, -1, "back"))

    def test_no_opening_on_a_table_in_a_corner_in_a_block_and_in_the_open(self):
        wall, side = dict(name="wall", boxMin=[-2, 0, .8], boxMax=[2, 2.5, .9]), dict(name="side", boxMin=[.5, 0, -2], boxMax=[.6, 2.5, .8])
        self.assertIsNone(self.look([TABLE], [0., .7, .5]))
        self.assertIsNone(self.look([TABLE, wall, side], [.3, .7, .6]))
        self.assertIsNone(self.look([dict(name="block", boxMin=[-.2, .6, .3], boxMax=[.2, .9, .7])], [0., .7, .5]))
        self.assertIsNone(self.look([], [0., .7, .5]))
        self.assertIsNone(self.look([TABLE, *CARTON], [-.03, 1.9, .5]))
        # What is taken out of there is no wall of it, and one that is only drawn is none either.
        rows = [TABLE, *CARTON, dict(name="cup", object="cup", boxMin=[.1, .62, .35], boxMax=[.12, .84, .65])]
        self.assertNotIn("carton-left", self.look(rows, [-.03, .74, .5])["walls"])
        self.assertIn("carton-left", self.look(rows, [-.03, .74, .5], without={"cup"})["walls"])
        self.assertIsNone(self.look([TABLE, *(dict(row, ghost=True) for row in CARTON)], [-.03, .74, .5]))

    def test_palm_and_thumb_of_a_hand_that_points_down(self):
        down = np.array([0., -1., 0.])
        for side, palm, thumb in (("right", [1, 0, 0], [0, 0, 1]), ("left", [-1, 0, 0], [0, 0, 1]), ("right", [0, 0, -1], [1, 0, 0]), ("left", [0, 0, -1], [-1, 0, 0]), ("right", [0, -1, 0], [0, 0, 1])):
            found = motion_inside.fingers(side, np.array(palm, float), down)
            np.testing.assert_allclose(found[1], thumb, atol=1e-9)
            self.assertAlmostEqual(float(found[0] @ down), 0.)


class Takes(KeyTests):
    def walls(self, args, rules=64):
        with motion_rules.by(rules):
            result = self.author(**deepcopy(args))[0]
        return [text for text in result["keys"]["warnings"] if "'carton-" in text and "'carton-bottom'" not in text]

    def test_who_follows_the_advice_is_out_of_the_walls(self):
        args = carton()
        told = self.walls(args)
        first = told[0]
        self.assertIn("rightHand reaches into something open at the top, so let it come in there with the fingers ahead. Write rightHand.thumb [0.00, 0.00, 1.00] and palm [1.00, 0.00, 0.00] "
                      "in every pose from 25 to 45, and a pose before and after at [-0.03, 1.02, 0.50].", first)
        self.assertNotIn("goes around", first)
        self.assertFalse([text for text in told if "Move its target to this side" in text or "Raise or move its target" in text])
        # A wrong side of the carton was what rules 63 named. Saved works keep their sentences.
        self.assertFalse([text for text in self.walls(args, 63) if "reaches into" in text])
        thumb, palm = ([float(v) for v in re.search(name+r" \[(.+?)\]", first)[1].split(", ")] for name in ("thumb", "palm"))
        for pose in args["poses"]:
            pose["rightHand"].update(thumb=thumb, palm=palm)
        self.assertEqual(self.walls(args), [])

    def test_the_advice_is_in_the_space_of_the_hand(self):
        args = carton()
        # The same carton as a thing that stands turned by 90 degrees, and the hand in its space.
        args["objects"] = [dict(name="carton", keys=[dict(frame=0, position=[.05, .6, .5], degrees=90)])]
        args["obstacles"] = [TABLE, *boards("carton", (.05, .5), (.17, .2), .6, .86, object="carton")]
        for pose in args["poses"]:
            x, y, z = pose["rightHand"]["position"]
            pose["rightHand"] = dict(space="carton", position=[round(.5-z, 4), round(y-.6, 4), round(x-.05, 4)], palm=[0, 0, 1], thumb=[0, 1, 0])
        told = self.walls(args)
        found = re.search(r"Write rightHand.thumb \[(.+?)\] and palm \[(.+?)\] in every pose from 25 to 45, and a pose before and after at \[(.+?)\] in space 'carton'", told[0])
        thumb, palm, over = ([float(v) for v in text.split(", ")] for text in found.groups())
        np.testing.assert_allclose([*thumb, *palm], [-1, 0, 0, 0, 0, 1], atol=.01)
        np.testing.assert_allclose(over, [0., .42, -.08], atol=.011)
        for pose in args["poses"]:
            pose["rightHand"].update(thumb=thumb, palm=palm)
        self.assertEqual(self.walls(args), [])

    def test_who_points_in_already_is_told_about_the_shoulder(self):
        """It once said to write the very palm and thumb that were written."""
        args = carton()
        args["obstacles"] = [TABLE, *boards("carton", (.18, .5), (.09, .09), .6, .9)]
        for pose, y in zip(args["poses"], (1.1, .72, .72, 1.1)):
            pose["rightHand"] = dict(position=[.18, y, .5], palm=[1, 0, 0], thumb=[0, 0, 1], fingers="open")
        told = [text for text in self.walls(args) if "reaches into" in text]
        self.assertEqual(len(told), 1)
        self.assertNotIn("rightHand.thumb", told[0])
        side, step = re.search(r"Bring the shoulder over the opening: it is ([\d.]+) m to the side of it at frame 25\. Move pelvis and feet by \[([\d.]+), 0\.00, -?0\.00\] there, and lean over it, "
                               r"let the palm stay within 0\.15 m of the rim, where it is 0\.18 m now", told[0]).groups()
        self.assertEqual(side, step)
        self.assertGreater(float(step), .15)

    def test_a_hand_that_only_passes_is_told_where_it_gets_over_the_wall(self):
        """It hangs beside the body at first and goes straight through the near side. To move its target helps nobody who wants it in there."""
        down = lambda y: dict(position=[-.15, y, .5], palm=[1, 0, 0], thumb=[0, 0, 1])  # noqa: E731
        args = dict(frames=121, layers=dict(alive=0), obstacles=[dict(TABLE, boxMin=[-.7, .7, .25], boxMax=[.7, .74, .85]), *boards("carton", (-.15, .5), (.17, .15), .74, 1.)])
        args["poses"] = [dict(frame=0, way="auto"), dict(frame=40, rightHand=down(.9)), dict(frame=70, rightHand=down(.9)), dict(frame=120, rightHand=dict(relax=True))]
        told = self.walls(args)
        places = [(int(f), [float(v) for v in at.split(", ")]) for f, at in re.findall(r"It is only on its way there: add a pose at (\d+) with rightHand\.position \[(.+?)\], above its edge, or go around it\.", " ".join(told))]
        self.assertEqual(len(places), 2, told)
        self.assertFalse([text for text in self.walls(args, 63) if "only on its way" in text])
        for frame, at in places:
            self.assertAlmostEqual(at[1], 1.+.16, delta=.011)
            self.assertLess(at[2], .35)                       # Before the wall, on the side from which it comes.
            args["poses"].append(dict(frame=frame, rightHand=dict(position=at)))
        args["poses"].sort(key=lambda pose: pose["frame"])
        self.assertEqual(self.walls(args), [])

    def test_a_wall_between_two_places_of_the_hand(self):
        """With one pose before it the hand came down through the wall a little later."""
        for top in (1.07, 1.25):
            args = dict(frames=55, layers=dict(alive=0), obstacles=[dict(name="carton-divider", boxMin=[-.25, .77, .34], boxMax=[-.23, top, .58])],
                        poses=[dict(frame=0, rightHand=dict(position=[-.48, 1.04, .43], fingers="grip")), dict(frame=54, rightHand=dict(position=[0, 1.04, .43], fingers="grip"))])
            with self.subTest(top=top):
                told = " ".join(self.walls(args))
                places = re.findall(r"at (\d+) with rightHand\.position \[(.+?)\]", re.search(r"It is only on its way there: add poses (.+), above its edge, or go around it\.", told)[1])
                self.assertEqual(len(places), 2)
                args["poses"][1:1] = [dict(frame=int(f), rightHand=dict(position=[float(v) for v in at.split(", ")])) for f, at in places]
                self.assertEqual(self.walls(args), [])

    def test_a_hand_that_comes_over_the_front_of_a_niche(self):
        args = dict(carton(), frames=121)
        args["obstacles"] = [dict(name=f"carton-{name}", boxMin=low, boxMax=high) for name, low, high in (
            ("bottom", [-.45, .95, .45], [.15, .97, .85]), ("top", [-.45, 1.28, .45], [.15, 1.3, .85]), ("far", [-.45, .97, .83], [.15, 1.28, .85]),
            ("left", [.13, .97, .45], [.15, 1.28, .83]), ("right", [-.45, .97, .45], [-.43, 1.28, .83]))]
        flat = lambda at: dict(position=at, palm=[0, -1, 0], thumb=[1, 0, 0])  # noqa: E731
        args["poses"] = [dict(frame=0), dict(frame=25, rightHand=flat([-.15, 1.5, .35])), dict(frame=45, rightHand=flat([-.15, 1.1, .62])), dict(frame=70, rightHand=flat([-.15, 1.1, .62])),
                         dict(frame=90, rightHand=flat([-.15, 1.5, .35]))]
        told = self.walls(args)
        at = re.search(r"open at the -Z side, but on its way there or back it goes through a wall\. Add a pose before frame 45 and one after 70, both at \[(.+?)\], which is in front of the opening\.", told[0])[1]
        args["poses"] += [dict(frame=f, rightHand=flat([float(v) for v in at.split(", ")])) for f in (35, 80)]
        args["poses"].sort(key=lambda pose: pose["frame"])
        self.assertEqual(self.walls(args), [])

    def test_how_far_a_hand_reaches_is_read_from_its_fingers(self):
        bent = dict(index=.9, middle=.9, ring=.9, pinky=.9)
        for fingers, shut in (("open", False), ("relaxed", False), ("point", False), ("grip", True), (dict(shape="open"), False), (dict(spread=.5), False), (dict(shape="grip", thumb=.2), True),
                              (bent, True), (dict(bent, index=0.), False), (dict(shape="grip", middle=[0., .1, 0.]), False)):
            with self.subTest(fingers=fingers):
                self.assertIs(motion_inside._shut(fingers), shut)

    def test_how_deep_an_open_hand_and_a_fist_go(self):
        args = carton()
        for fingers, said in (("open", "Keep the palm 0.12 m from carton-bottom while the fingers are open"), ("grip", None)):
            for pose in args["poses"]:
                pose["rightHand"]["fingers"] = fingers
                if 0 < pose["frame"] < 75:
                    pose["rightHand"]["position"][1] = .68
            text = next(text for text in self.walls(args) if "reaches into" in text)
            with self.subTest(fingers):
                self.assertIn(said or "Write rightHand.thumb", text)
                self.assertEqual("Keep the palm" in text, said is not None)

    def test_a_carton_that_is_written_as_one_block(self):
        args = carton()
        args["obstacles"][1:] = [dict(name="carton-solid", boxMin=[-.15, .6, .33], boxMax=[.25, .86, .67])]
        told = self.walls(args)
        self.assertIn("If carton-solid is hollow, as a carton, a bin or a cup is, write it as boards and not as one solid.", " ".join(told))
        # The place for the hand, if it is none, is named as before.
        self.assertRegex(" ".join(told), r"Write rightHand\.position \[.+?\] at 25 and 45\. If carton-solid is hollow")


del KeyTests

if __name__ == "__main__":
    unittest.main()
