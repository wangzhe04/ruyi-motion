"""What breaks no limit and is odd all the same: a hand forgotten in the air over the lap, and a cup that never comes to the lips (rules 64)."""
import re
import unittest

import numpy as np

import motion_keys
import motion_reminders as reminders
import motion_rules
from test_motion_keys import KeyTests

CHAIR = dict(name="chair", boxMin=[-.25, 0, -.35], boxMax=[.25, .45, .1])


class Words(unittest.TestCase):
    def test_who_drinks(self):
        """Drink is a thing as well: who carries drinks on a tray once heard that the tray does not come to the lips."""
        for text in ("Tip the head back and drink", "A person drinks from a cup.", "She takes a long drink", "takes a sip", "He lifts the mug and sips.", "picks up the drink and drinks", "Pick up the glass, then drink",
                     "Hold the cup and drink", "Stands up and does not spill, drinks", "Take a sip of spring water", "Sip water from a cup by the river", "Drink from the glass in the hand",
                     "喝一口", "端杯喝水", "慢慢喝", "不停地喝", "给自己倒杯水喝", "抿一口", "饮茶", "喝完这杯水", "把水喝完"):
            self.assertTrue(reminders.drinks(dict(poses=[dict(frame=0, name="Stand"), dict(frame=9, name=text)])), text)
        for text in ("puts the drink down", "a drink on the table", "takes a drink from the tray", "picks up a drinking glass", "does not drink", "before drinking", "before she drinks", "stops drinking", "does not want to drink",
                     "don't take a long drink", "drinks through a straw", "drinks from the fountain", "Drink from a small stream", "shrinks back", "Carry drinks on a tray", "Pick up drink", "Put down drink",
                     "A waiter serves drinks", "pours drinks", "gives the child a drink", "不喝", "喝完放下杯子", "拿饮料", "走到饮水机", "大喝一声", "喝彩", "用吸管喝", "不要喝水", "没有喝水", "不想喝", "停止喝水",
                     "从河里喝水", "给客人倒茶喝", "喂孩子喝水"):
            self.assertIsNone(reminders.drinks(dict(poses=[dict(frame=0, name=text)])), text)
        self.assertEqual(reminders.drinks(dict(poses=[dict(frame=0)], between=dict(text="A person drinks tea."))), "drinks")
        self.assertEqual(reminders.drinks(dict(poses=[dict(frame=0)], between=dict(text=[dict(frame=0, text="A person reaches."), dict(frame=40, text="A person sips.")]))), "sips")


def cup(up=(-.06, .20, .24), said="Drink", yaw=0):
    """A cup that goes from the belly to a place in front of the chest. The place is written in the axes of the chest."""
    hand = lambda *place: dict(space="chest", position=list(place), fingers="grip")  # noqa: E731
    return dict(frames=70, layers=dict(alive=0), objects=[dict(name="cup", points=[0, .05, 0], held=[dict(joint="right-hand", startFrame=0, endFrame=70, snap=True)])],
                obstacles=[dict(name="mug", object="cup", kind="body", boxMin=[-.04, -.05, -.04], boxMax=[.04, .05, .04])],
                poses=[dict(frame=f, pelvis=dict(yawDegrees=yaw), rightHand=hand(*spot), **more) for f, spot, more in ((0, (-.12, .0, .3), {}), (35, up, dict(name=said)), (55, up, {}))])


def sitting(over=.05, **more):
    """Somebody on a chair with the hands `over` metres above the thighs."""
    pose = lambda f: dict(frame=f, pelvis=dict(position=[0, .648, -.1]), support=["pelvis@chair", "left-foot@ground", "right-foot@ground"],  # noqa: E731
                          leftFoot=dict(position=[.12, 0, .38]), rightFoot=dict(position=[-.12, 0, .38]),
                          leftHand=dict(position=[.12, .64+over, .2], palm=[0, -1, 0], fingers="open"), rightHand=dict(position=[-.12, .64+over, .2], palm=[0, -1, 0], fingers="open"))
    return dict(dict(frames=70, layers=dict(alive=0), obstacles=[CHAIR], poses=[pose(0), pose(69)]), **more)


def told(result, start):
    return [text for text in result["keys"]["warnings"] if text.startswith(start)]


class Takes(KeyTests):
    def test_a_cup_that_stays_away_from_the_lips(self):
        args = cup()
        result, data, _ = self.author(**args)
        text, = told(result, "The request says 'Drink', but 'cup' comes no nearer than")
        self.assertTrue(result["keys"]["passed"], "It is a reminder and no fault.")
        motion_keys.verify(data, args, result, new=True)
        # What it adds brings the cup there, also where the person faces the other way.
        for yaw in (0, 180):
            text, = told(self.author(**cup(yaw=yaw))[0], "The request says")
            way = re.search(r"Add \[(.*?)\] to rightHand\.position, which is written in chest space, at frame (?:35|55)\.", text)[1]
            near = tuple((np.array([-.06, .20, .24])+[float(v) for v in way.split(",")]).round(3))
            self.assertEqual(told(self.author(**cup(near, yaw=yaw))[0], "The request says"), [])
        self.assertEqual(told(self.author(**cup(said="Show the cup"))[0], "The request says"), [])
        with motion_rules.by(63):
            self.assertEqual(told(self.author(**args)[0], "The request says"), [])

    def test_which_hand_has_the_cup_then_and_when_it_is_nobodys(self):
        """The cup passes from the right hand to the left one, and the left one brings it nearest. Before it is taken it stands at the height of the lips, which is no drinking."""
        args = cup()
        hand = lambda x, y, z: dict(space="chest", position=[x, y, z], fingers="grip")  # noqa: E731
        args["objects"][0]["held"] = [dict(joint="right-hand", startFrame=0, endFrame=30, snap=True), dict(joint="left-hand", startFrame=30, endFrame=70)]
        args["poses"] = [dict(frame=0, rightHand=hand(-.12, 0, .3)), dict(frame=30, rightHand=hand(-.03, .02, .32), leftHand=dict(space="cup", position=[.03, 0, 0], fingers="grip")),
                         dict(frame=40, rightHand=dict(relax=True)), dict(frame=55, name="Drink", leftHand=hand(.06, .20, .24))]
        text, = told(self.author(**args)[0], "The request says 'Drink', but 'cup' comes no nearer than")
        self.assertRegex(text, r"Add \[.*\] to leftHand\.position, which is written in chest space, at frame 55\.$")
        # On keys of its own the cup takes the hands along, so it is the cup that has to go nearer.
        both = {side+"Hand": dict(space="cup", position=[x, 0, 0], fingers="grip") for side, x in (("left", .05), ("right", -.05))}
        free = dict(cup(), objects=[dict(name="cup", origin=[0, 1.45, .15], keys=[dict(frame=10, position=[0, 1.45, .15]), dict(frame=30, position=[0, 1.1, .4])])], poses=[dict(frame=0), dict(frame=30, **both), dict(frame=69, name="Drink", **both)])
        text, = told(self.author(**free)[0], "The request says 'Drink', but 'cup' comes no nearer than")
        self.assertRegex(text, r"The nearest is frame (3\d|[4-6]\d), .* Add \[.*\] to the position of cup in its keys there\.$")

    def test_something_that_comes_by_for_a_moment(self):
        """A ball that touches the hand once ended the note for the whole time."""
        ball = dict(name="ball", object="toy", boxMin=[.08, .67, 1.16], boxMax=[.16, .75, 1.24])
        toy = dict(name="toy", origin=[.12, .71, 1.2], keys=[dict(frame=2, position=[.12, .71, 1.2]), dict(frame=8, position=[.12, .71, .2]), dict(frame=14, position=[1.2, .71, .2])])
        result, _, _ = self.author(**sitting(frames=100, obstacles=[CHAIR, ball], objects=[toy]))
        left, right = sorted(text for text in result["keys"]["warnings"] if "m over the thigh in frames" in text)
        self.assertRegex(left, r"^The left hand .* in frames 1\d to 99 while")
        self.assertRegex(right, r"^The right hand .* in frames 0 to 99 while")

    def test_a_hand_that_hangs_over_the_lap(self):
        args = sitting()
        result, data, _ = self.author(**args)
        rows = [text for text in result["keys"]["warnings"] if "m over the thigh in frames" in text]
        self.assertEqual(len(rows), 2, result["keys"]["warnings"])
        self.assertAlmostEqual(float(re.search(r"stays ([\d.]+) m", rows[0])[1]), .05, delta=.025)
        self.assertIn("the palm would be at [0.12, 0.64, 0.20]", rows[0])
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"])
        motion_keys.verify(data, args, result, new=True)
        with motion_rules.by(63):
            self.assertFalse([text for text in self.author(**args)[0]["keys"]["warnings"] if "over the thigh" in text])

    def test_a_hand_that_lies_or_has_something_to_do(self):
        table = dict(name="table", boxMin=[-.4, .62, .1], boxMax=[.4, .66, .6])
        # The hands are 7 cm over the thighs and 4 cm over a book that lies on them. To lower them would push them through it.
        book = dict(name="book", boxMin=[-.2, .645, .1], boxMax=[.2, .67, .35])
        moving = sitting()
        moving["poses"].insert(1, dict(frame=20, leftHand=dict(position=[.3, 1.1, .3]), rightHand=dict(position=[-.3, 1.1, .3])))
        moving["poses"].insert(2, dict(frame=45, leftHand=dict(position=[.1, .9, .4]), rightHand=dict(position=[-.1, .9, .4])))
        for name, args in dict(lies=sitting(0.), high=sitting(.25), table=sitting(.06, obstacles=[CHAIR, table]), book=sitting(.07, obstacles=[CHAIR, book]), moving=moving).items():
            with self.subTest(name):
                result, _, _ = self.author(**args)
                self.assertFalse([text for text in result["keys"]["warnings"] if "over the thigh" in text])


if __name__ == "__main__":
    unittest.main()
