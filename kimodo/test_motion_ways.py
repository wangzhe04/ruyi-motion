"""The way that a body would take: the table of changes, what stays silent, and the poses to paste in the real solver."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np

import motion_findings
import motion_fixes
import motion_keys
import motion_rules
import motion_ways as ways
from test_motion_keys import KeyTests, older_legs

SHOULDER = 1.429                                # metres of the reference skeleton in a stand


def at(ahead, high, seconds, step=True, **more):
    """One hand at one place, with every footing on the way there."""
    shifts = [0., *(round(x, 2) for x in np.arange(.15, ahead-.19, .05))] if step else [0.]
    places = [dict(shift=x, turn=0.) for x in shifts]
    found = ways.choose([[ahead-x for x in shifts]], [high], seconds, places=places, **more)
    if found["way"] is None:
        return dict(way=None, short=found["short"])
    way, k = found["path"][0]
    q = dict(zip(ways.PARTS, found["found"][way]["posture"][0, k]))
    return dict(way=way, step=shifts[k], trunk=q["pelvis"]+q["back"], q=q, price=found["price"], found=found)


def reach(x, y, z, seconds=1., start=45, **more):
    """A hand goes somewhere, stays there and lets go. Nothing about the body."""
    end = start+round(30*seconds)
    hand = dict(rightHand=dict(position=[x, y, z]))
    return dict(poses=[dict(frame=0), dict(frame=start, **hand), dict(frame=end, **hand), dict(frame=end+60, rightHand=dict(relax=True))], **more)


def advice(**args):
    args = motion_keys.prepared(args)
    return ways.advise(motion_keys.fit(args), args.get("characterScale", 1.))


class Table(unittest.TestCase):
    """docs/plan-2.5-body-sense.md, part three."""

    def test_the_changes_of_the_plan(self):
        for ahead, high, seconds, way, step, trunk in (
                (.5, SHOULDER, 1, "stand", False, (-5, 5)), (.7, SHOULDER, 1, "stand", False, (15, 32)), (.9, SHOULDER, 1, "stand", True, (-8, 10)),
                (.35, .5, 1, "bend", False, (60, 90)), (.35, .2, 1, "bend", False, (100, 125)), (.35, .2, 12, "kneel", False, (30, 65))):
            with self.subTest(ahead=ahead, high=high, seconds=seconds):
                got = at(ahead, high, seconds)
                self.assertEqual((got["way"], got["step"] > 0), (way, step))
                self.assertTrue(trunk[0] <= got["trunk"] <= trunk[1], got["trunk"])
        high, higher, beyond = (at(.3, y, 1, step=False) for y in (1.9, 2.1, 2.4))
        self.assertEqual((high["way"], higher["way"], beyond["way"]), ("stand", "tiptoe", None))
        self.assertGreater(high["q"]["collarUp"], 4)                # The shoulder shrugs.
        self.assertGreater(beyond["short"], .1)

    def test_a_deep_bend_is_shared_as_measured(self):
        """People: 121 degrees, of which 60 the back and 53 the pelvis."""
        q = at(.35, .2, 1)["q"]
        self.assertAlmostEqual(q["back"], 60, delta=5)
        self.assertAlmostEqual(q["pelvis"], 53, delta=7)

    def test_where_the_eyes_go(self):
        side, behind, long = ways.gaze(90, 1), ways.gaze(150, 1), ways.gaze(75, 10)
        self.assertEqual((side["feet"], behind["feet"], long["feet"]), (0, 90, 75))
        self.assertEqual((ways.gaze(75, 1)["feet"], ways.gaze(30, 20)["feet"]), (0, 0))
        self.assertGreater(side["turned"]["neck"], side["turned"]["eyes"])
        self.assertAlmostEqual(sum(side["turned"].values()), 90, delta=.1)

    def test_a_shelf_that_goes_down_and_up_changes_the_way_once_each(self):
        shelves = np.arange(.45, .09, -.01).round(2)
        def went(heights, last):                                       # noqa: E306
            seen = []
            for high in heights:
                last = at(.35, high, 2., step=False, load=8., hands=2, last=last)["way"]
                seen.append(last)
            changes = [k for k in range(1, len(seen)) if seen[k] != seen[k-1]]
            self.assertEqual(len(changes), 1, seen)
            return heights[changes[0]], seen
        (down, first), (up, second) = went(shelves, "bend"), went(shelves[::-1], "squat")
        self.assertEqual((first[0], first[-1], second[-1]), ("bend", "squat", "bend"))
        self.assertTrue(.03 <= up-down <= .08, (down, up))         # 5 cm on people.

    def test_the_same_place_again_and_again_gets_a_lower_body(self):
        taken = []
        for times in (1, 3, 8):                                       # Between 6 and 7 times squat and knee cost the same.
            found = ways.choose(np.full((times, 1), .35), [.2]*times, 1.*times)
            self.assertEqual(len({way for way, _ in found["path"]}), 1)
            taken.append(found["way"])
        self.assertEqual(taken, ["bend", "squat", "kneel"])

    def test_a_hand_that_goes_away_steadily_makes_one_step(self):
        ahead, shifts = np.arange(.25, 1.41, .05), [0., *np.arange(.15, 1.21, .05).round(2)]
        places = [dict(shift=float(x), turn=0.) for x in shifts]
        found = ways.choose(ahead[:, None]-np.array(shifts), [1.2]*len(ahead), 4., places=places)
        stood = [places[k]["shift"] for _, k in found["path"]]
        self.assertEqual(sum(a != b for a, b in zip(stood, stood[1:]))+(stood[0] != 0), 1, stood)
        bodies = np.array([found["found"][way]["posture"][m, k] for m, (way, k) in enumerate(found["path"])])
        still = [m for m in range(1, len(stood)) if stood[m] == stood[m-1] and found["path"][m][0] == found["path"][m-1][0]]
        self.assertLess(np.abs(np.diff(bodies, axis=0))[np.array(still)-1].max(), 5*5)  # degrees for 5 cm

    def test_a_load_and_a_pull(self):
        light, heavy = at(.45, .8, 1), at(.45, .8, 1, load=12.)
        self.assertEqual((light["step"], heavy["step"] > 0), (0, True))
        self.assertLess(heavy["trunk"], light["trunk"])
        q = np.array([[5, 4, 3, 5, 0, 2, 6, 40, 60.]])
        weight, same = (ways.costs(q, False, force, 1, np.ones(1))[0] for force in ((0., -ways.G*5), (0, -49.05)))
        np.testing.assert_allclose(weight, same, atol=1e-9)
        body = ways.points(q, False)
        still, pulled = (ways.balance(body, force, 1)[0] for force in ((0., 0.), (60., 0.)))
        self.assertGreater(pulled, still+.05)                      # What pulls ahead tips ahead, and the feet have to answer for it.

    def test_the_same_question_has_the_same_answer(self):
        one, two = (json.dumps(advice(**reach(-.17, .3, .5, 3.))) for _ in range(2))
        self.assertEqual(one, two)
        ways.spread.cache_clear()
        self.assertEqual(one, json.dumps(advice(**reach(-.17, .3, .5, 3.))))

    def test_the_table_stays_inside_the_limits_of_the_judge(self):
        """Whoever takes the way must not be told off for it."""
        for mine, theirs in (("elbow", "elbow"), ("back", "spineBend"), ("knee", "knee"), ("ankle", "ankle")):
            low, high = motion_rules.JOINTS[theirs]["limit"]
            self.assertTrue(low <= ways.JOINTS[mine]["low"] and ways.JOINTS[mine]["high"] <= high, mine)


class Requests(unittest.TestCase):
    """What is written is not questioned."""

    def test_who_writes_the_body_hears_nothing(self):
        low = [-.17, .3, .4]
        for more in (dict(pelvis=dict(position=[0, .6, 0])), dict(pelvis=dict(pitchDegrees=30.)), dict(spine=dict(leanDegrees=20.)), dict(pose=dict(preset="crouch")),
                     dict(support=["pelvis@seat"]), dict(leftHand=dict(position=[.2, .3, .4]))):
            with self.subTest(more=more):
                self.assertIsNone(advice(poses=[dict(frame=0), dict(frame=40, rightHand=dict(position=low), **more), dict(frame=70)]))
        self.assertIsNone(advice(poses=[dict(frame=0, pose=dict(preset="seated")), dict(frame=40, rightHand=dict(position=low))]))
        self.assertIsNone(advice(poses=[dict(frame=0, move="walk", pelvis=dict(position=[0, 1, 0])), dict(frame=30, rightHand=dict(position=[-.2, 1, .9])),
                                        dict(frame=60, pelvis=dict(position=[0, 1, 2]))]))
        self.assertIsNone(advice(poses=[dict(frame=0), dict(frame=20, rightHand=dict(position=low)), dict(frame=40)], ballistic=[dict(startFrame=10, endFrame=30)]))
        self.assertIsNone(advice(poses=[dict(frame=0), dict(frame=40, rightHand=dict(position=[-.1, .3, .3], space="chest")), dict(frame=70)]))
        self.assertIsNone(advice(draft=True, **reach(*low)))
        with motion_rules.by(7):
            self.assertIsNone(advice(**reach(*low)))

    def test_who_stands_a_little_lower_comes_up_to_that(self):
        hand = dict(rightHand=dict(position=[-.17, .4, .35]))
        row, = advice(poses=[dict(frame=0, pelvis=dict(position=[0, .97, 0])), dict(frame=45, **hand), dict(frame=65, **hand), dict(frame=120, rightHand=dict(relax=True))])
        self.assertEqual(row["write"][-1]["pelvis"]["position"], [0, .97, 0])

    def test_a_hand_lies_on_the_floor(self):
        """Only where nothing says how it lies."""
        for more, lies in ((dict(), True), (dict(palm="inward"), False), (dict(thumb=[0, 1, 0]), False)):
            hand = dict(rightHand=dict(position=[-.2, .05, .36], **more))
            row, = advice(poses=[dict(frame=0), dict(frame=55, **hand), dict(frame=355, **hand)])
            self.assertEqual((row["way"], row["write"][-1].get("rightHand")), ("kneel", dict(palm=[0, -1, 0]) if lies else None))

    def test_what_was_written_answers_for_what_follows(self):
        low = dict(rightHand=dict(position=[-.17, .3, .4]))
        leans = [dict(frame=0), dict(frame=20, spine=dict(leanDegrees=30)), dict(frame=45, **low), dict(frame=75)]
        self.assertIsNone(advice(poses=leans))
        upright = [*leans[:2], dict(frame=35, spine=dict(leanDegrees=0)), *leans[2:]]
        self.assertEqual(advice(poses=upright)[0]["way"], "bend")

    def test_written_feet_stay(self):
        feet = dict(leftFoot=dict(position=[.1, 0, 0]), rightFoot=dict(position=[-.1, 0, 0]))
        row, = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, 1.3, .9]), **feet), dict(frame=75)])
        self.assertNotIn("steps", row)
        far, = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, 1.3, 1.4]), **feet), dict(frame=75)])
        self.assertEqual(far["way"], "none")
        self.assertIn("was not tried", far["why"])
        self.assertNotIn("write", far)

    def test_feet_that_are_held_stay(self):
        far = dict(rightHand=dict(position=[-.17, 1.43, .9]))
        held = [dict(joint=side+"-foot", startFrame=0, endFrame=46) for side in ("left", "right")]
        grounds = dict(support=["left-foot@ground", "right-foot@ground"])
        for args in (dict(poses=[dict(frame=0), dict(frame=45, **far)], contacts=held), dict(poses=[dict(frame=0, **grounds), dict(frame=45, **far, **grounds)])):
            row, = advice(**args)
            self.assertNotIn("steps", row)
        behind = dict(head=dict(lookAt=[1, 1, -2]))
        self.assertEqual(advice(poses=[dict(frame=0), dict(frame=45, **behind)])[0]["way"], "turn")
        self.assertEqual(advice(poses=[dict(frame=0), dict(frame=45, **behind)], contacts=held)[0]["way"], "look")

    def test_the_poses_to_paste_never_say_again_what_is_written(self):
        """Then what is pasted is what was tried."""
        wide = {side+"Foot": dict(position=[x, 0, 0]) for side, x in (("left", .15), ("right", -.15))}
        up, = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, 2.1, .3]), **wide)])
        self.assertEqual({key: value for key, value in up["write"][0].items() if "Foot" in key}, {side+"Foot": dict(pitchDegrees=29) for side in ("left", "right")})
        before, = advice(poses=[dict(frame=0, **wide), dict(frame=45, rightHand=dict(position=[-.17, 2.1, .3]))])
        self.assertEqual(before["write"][0]["leftFoot"], dict(position=[.15, 0, 0], pitchDegrees=29))
        bent, = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, .5, .35])), dict(frame=90, rightHand=dict(relax=True), spine=dict(leanDegrees=15))])
        self.assertNotIn("spine", bent["write"][-1])
        turned, = advice(poses=[dict(frame=0, pelvis=dict(yawDegrees=720)), dict(frame=45, head=dict(lookAt=[1, 1, -2]))])
        self.assertNotIn("write", turned)

    def test_no_time_for_a_step(self):
        quick = [dict(frame=0), dict(frame=8, rightHand=dict(position=[-.17, 1.3, .85])), dict(frame=40)]
        self.assertNotIn("steps", advice(poses=quick)[0])
        far, = advice(poses=[quick[0], dict(frame=8, rightHand=dict(position=[-.17, 1.3, 1.4])), quick[2]])
        self.assertEqual((far["steps"], "write" in far), (1, False))
        self.assertGreater(far["needsSeconds"], 8/30)
        self.assertIn("so there is no time. Write the hand at frame ", far["why"])
        later = int(far["why"].split("at frame ")[1].split(" ")[0])
        row, = advice(poses=[quick[0], dict(frame=later, rightHand=dict(position=[-.17, 1.3, 1.4])), dict(frame=later+40)])
        self.assertIn("write", row)
        start, = advice(poses=[dict(frame=0, rightHand=dict(position=[-.17, 1.3, 1.1])), dict(frame=40)])
        self.assertEqual(start["write"][0]["frame"], 0)             # Where a clip starts the body may stand anywhere.
        self.assertNotIn("move", start["write"][0])

    def test_two_pieces_of_advice_fit_together(self):
        """Whoever pastes them, in whatever order, gets the poses that were tried."""
        args = motion_keys.prepared(dict(poses=[dict(frame=0), dict(frame=60, head=dict(lookAt=[1, 1, -2])), dict(frame=130, head=dict(lookAt=[-1, 1, -2])), dict(frame=200, rightHand=dict(position=[-.17, .3, .4])),
                                                dict(frame=230), dict(frame=290, rightHand=dict(relax=True)), dict(frame=360, rightHand=dict(position=[0, 1.2, 1.3])), dict(frame=400)]))
        rows = ways.advise(motion_keys.fit(args))
        self.assertGreater(sum("write" in row for row in rows), 2)
        self.assertEqual(ways.applied(args, rows), ways.applied(args, rows[::-1]))
        faces = {pose["frame"]: pose["pelvis"]["yawDegrees"] for pose in ways.applied(args, rows)["poses"] if "yawDegrees" in pose.get("pelvis", {})}
        self.assertEqual((faces[0], faces[60]), (0, 90))
        self.assertNotEqual(faces[130], faces[60])

    def test_a_hand_on_a_thing_that_moves_goes_along(self):
        box = dict(name="box", keys=[dict(frame=30, position=[-.17, 1.3, .4]), dict(frame=90, position=[-.17, 1.3, 1.6])])
        row, = advice(poses=[dict(frame=0), dict(frame=30, rightHand=dict(position=[0, 0, 0], space="box")), dict(frame=90)], objects=[box])
        self.assertEqual((row["frame"], row["steps"]), (90, 2))

    def test_the_change_that_has_no_time_is_the_one_that_is_told(self):
        near, far = dict(position=[-.17, 1.3, .4]), dict(position=[-.17, 1.3, 1.8])
        late, = advice(poses=[dict(frame=0), dict(frame=45, rightHand=near), dict(frame=48, rightHand=far), dict(frame=60)])
        self.assertGreater(late["needsSeconds"], .3)
        frame = int(late["why"].split("at frame ")[1].split(" ")[0])
        self.assertGreater(frame, 48)
        self.assertNotIn("needsSeconds", advice(poses=[dict(frame=0), dict(frame=45, rightHand=near), dict(frame=frame, rightHand=far), dict(frame=frame+20)])[0])
        self.assertIn("needsSeconds", advice(poses=[dict(frame=0), dict(frame=45, rightHand=near), dict(frame=frame-10, rightHand=far), dict(frame=frame+20)])[0])
        look, = advice(poses=[dict(frame=0), dict(frame=3, head=dict(lookAt=[1, 1, -2])), dict(frame=60)])
        self.assertIn("Write the look at frame", look["why"])
        self.assertNotIn("write", look)

    def test_a_hand_stays_only_where_two_poses_say_so(self):
        """So does the engine: a hand that a pose leaves out is on its way to the next pose that has it."""
        hand, off = dict(rightHand=dict(position=[-.17, .2, .35])), dict(rightHand=dict(relax=True))
        touched, = advice(poses=[dict(frame=0), dict(frame=45, **hand), dict(frame=405), dict(frame=465, **off)])
        self.assertEqual((touched["way"], touched["assumed"], touched["endFrame"]), ("bend", dict(seconds=1), 46))
        kept, = advice(poses=[dict(frame=0), dict(frame=45, **hand), dict(frame=405, **hand), dict(frame=465, **off)])
        self.assertEqual((kept["way"], kept["endFrame"]), ("kneel", 406))
        last, = advice(poses=[dict(frame=0), dict(frame=45, **hand)], frames=406)
        self.assertEqual((last["way"], last["endFrame"]), ("kneel", 406))
        held, = advice(poses=[dict(frame=0), dict(frame=45, **hand), dict(frame=465, **off)], contacts=[dict(joint="right-hand", startFrame=45, endFrame=406)])
        self.assertEqual((held["way"], held["endFrame"]), ("kneel", 406))
        self.assertIn(405, [row["frame"] for row in held["write"]])  # The body stays as long as the contact.

    def test_a_body_that_waits_is_written_where_it_starts(self):
        row, = advice(poses=[dict(frame=0), dict(frame=150), dict(frame=200, rightHand=dict(position=[-.17, .2, .35])), dict(frame=240)])
        self.assertEqual((row["write"][0]["frame"], row["write"][0]["pelvis"]["position"]), (150, [0, 1, 0]))

    def test_a_free_hand_hangs_and_a_busy_one_stays(self):
        low = dict(rightHand=dict(position=[-.17, .5, .35]))
        free, = advice(poses=[dict(frame=0), dict(frame=45, **low), dict(frame=75, **low)])
        self.assertEqual(free["write"][0]["leftHand"], dict(relax=True))
        for more in (dict(leftHand=dict(position=[.25, .05, .37], space="chest")), dict(leftHand=dict(fingers="grip"))):
            busy, = advice(poses=[dict(frame=0, **more), dict(frame=45, **low), dict(frame=75, **low)])
            self.assertNotIn("leftHand", busy["write"][0])

    def test_no_new_pose_ends_a_hold_earlier(self):
        """ease hold waits for a share of the time to the next pose, so a pose in between would change it."""
        low = dict(rightHand=dict(position=[-.17, .2, .35]))
        row, = advice(poses=[dict(frame=0), dict(frame=45, ease="hold", **low), dict(frame=645, rightHand=dict(relax=True))])
        self.assertEqual((row["way"], row["endFrame"]), ("kneel", 45+360+1))
        self.assertFalse([patch["frame"] for patch in row["write"] if 45 < patch["frame"] < 645])

    def test_a_support_of_two_poses_holds_the_hand(self):
        row, = advice(poses=[dict(frame=0), dict(frame=45, support=["right-hand@table"], rightHand=dict(position=[-.17, .2, .35])), dict(frame=405, support=["right-hand@table"]),
                             dict(frame=465, rightHand=dict(relax=True))])
        self.assertEqual((row["way"], row["endFrame"]), ("kneel", 406))
        self.assertIn("pelvis", next(patch for patch in row["write"] if patch["frame"] == 405))

    def test_one_hand_goes_on_where_the_other_ends(self):
        first, second = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, .5, .35])), dict(frame=105, rightHand=dict(relax=True), leftHand=dict(position=[.17, .5, .35])), dict(frame=140)])
        self.assertEqual((first["way"], second["way"]), ("bend", "bend"))
        self.assertGreater(next(patch for patch in second["write"] if patch["frame"] == 105)["spine"]["leanDegrees"], 30)
        self.assertNotIn(105, [patch["frame"] for patch in first["write"]])
        # Where nobody goes on, the body comes up.
        poses = [dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, .5, .35])), dict(frame=105, rightHand=dict(relax=True), leftHand=dict(position=[.17, 3, .35])), dict(frame=140)]
        first, none = advice(poses=poses)
        self.assertEqual((none["way"], first["write"][-1]["spine"]), ("none", dict(leanDegrees=0)))

    def test_no_more_poses_than_a_request_may_have(self):
        hand = dict(rightHand=dict(position=[-.17, .2, .35]))
        row, = advice(poses=[*(dict(frame=k) for k in range(156)), dict(frame=202, **hand), dict(frame=562, **hand), dict(frame=640, rightHand=dict(relax=True))])
        self.assertNotIn("write", row)
        self.assertIn("more than 160 poses", row["why"])

    def test_a_thing_goes_on_after_the_last_pose(self):
        box = dict(name="box", keys=[dict(frame=30, position=[-.17, 1.3, .4]), dict(frame=90, position=[-.17, 1.3, 1.6])])
        row, = advice(poses=[dict(frame=0), dict(frame=30, rightHand=dict(position=[0, 0, 0], space="box"))], objects=[box], frames=91)
        self.assertEqual((row["frame"], row["steps"]), (90, 2))

    def test_the_own_ear_is_reached_where_one_stands(self):
        """Ear and mouth lie in the body as far as the floor plan goes; the arm goes there alone."""
        for spot in ([-.17, 1.56, .12], [-.04, 1.52, .14]):
            hand = dict(rightHand=dict(position=spot))
            rows = advice(poses=[dict(frame=0), dict(frame=45, **hand), dict(frame=80, **hand), dict(frame=130, rightHand=dict(relax=True))])
            self.assertEqual([(row["way"], row.get("steps")) for row in rows], [("stand", None)])

    def test_a_heading_that_is_written_stays(self):
        row, = advice(poses=[dict(frame=0), dict(frame=60, head=dict(lookAt=[1, 1, -2]), pelvis=dict(yawDegrees=0))])
        self.assertEqual(row["way"], "look")
        row, = advice(poses=[dict(frame=0), dict(frame=60, rightHand=dict(position=[.6, .8, -.3]), pelvis=dict(yawDegrees=0)), dict(frame=90)])
        self.assertNotIn("turnDegrees", row)

    def test_nobody_steps_into_a_table(self):
        hand = dict(rightHand=dict(position=[-.17, .87, 1.72]))
        poses = [dict(frame=0), dict(frame=90, **hand), dict(frame=120, **hand), dict(frame=180, rightHand=dict(relax=True))]
        wrote = lambda rows, frame: next(pose for pose in rows[0]["write"] if pose["frame"] == frame)  # noqa: E731
        far = lambda rows: wrote(rows, 90)["pelvis"]["position"][2]  # noqa: E731
        free, table = advice(poses=poses), advice(poses=poses, obstacles=[dict(name="table", boxMin=[-.6, .78, 1.5], boxMax=[.6, .82, 2.2])])
        self.assertGreater(far(free), 1.3)
        self.assertLessEqual(far(table), 1.5-ways.ROOM+.001)
        self.assertGreater(wrote(table, 81)["rightHand"]["position"][1], .95)     # The hand comes down on it from above, not up through its edge.
        self.assertEqual(wrote(table, 90)["leftHand"]["space"], "pelvis")         # A hanging arm would swing into it.
        self.assertEqual(table[0]["write"][-1]["leftHand"], dict(relax=True))
        wall = dict(name="wall", boxMin=[-3, 0, .6], boxMax=[3, 1, .7])
        self.assertNotIn("steps", advice(poses=poses, obstacles=[wall])[0])
        self.assertIn("steps", advice(poses=poses, obstacles=[dict(wall, ghost=True)])[0])
        up = [dict(pose, rightHand=dict(position=[-.17, 2.87, 1.72])) if "position" in pose.get("rightHand", {}) else pose for pose in poses]
        raised = dict(wall, boxMin=[-3, 2, .6], boxMax=[3, 3, .7])
        self.assertIn("steps", advice(poses=up, groundMetres=2)[0])
        self.assertNotIn("steps", advice(poses=up, groundMetres=2, obstacles=[raised])[0])
        inside = dict(name="box", boxMin=[-1, 0, -.1], boxMax=[1, 1, 1.3])
        self.assertNotIn("steps", advice(poses=poses, obstacles=[inside])[0])

    def test_a_foot_is_free_when_its_contact_is_over(self):
        poses = [dict(frame=0), dict(frame=30, rightHand=dict(position=[-.17, 1.3, .4])), dict(frame=90, rightHand=dict(position=[-.17, 1.3, 1.6]))]
        for end, way in ((31, "stand"), (91, "none")):
            row, = advice(poses=poses, contacts=[dict(joint="left-foot", startFrame=0, endFrame=end)])
            self.assertEqual(row["way"], way)

    def test_a_preset_stands_up_where_the_body_is(self):
        row, = advice(poses=[dict(frame=0, pelvis=dict(position=[0, 1, 2])), dict(frame=30, pose=dict(preset="stand")), dict(frame=60, rightHand=dict(position=[-.17, .5, 2.35])), dict(frame=90)])
        self.assertEqual((row["way"], "steps" in row), ("bend", False))

    def test_what_is_missing_is_the_least_that_can_be_missing(self):
        row, = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, 1.3, .4])), dict(frame=165, rightHand=dict(position=[-.17, 2.5, 3.]))])
        self.assertEqual((row["way"], row["frame"]), ("none", 165))
        self.assertTrue(.2 < row["shortMetres"] < .35, row["shortMetres"])
        held = [dict(joint="left-foot", startFrame=0, endFrame=46)]
        self.assertEqual(row["shortMetres"], advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, 1.3, .4])), dict(frame=165, rightHand=dict(position=[-.17, 2.5, 3.]))], contacts=held)[0]["shortMetres"])

    def test_less_time_makes_another_way(self):
        quick, calm = (advice(**reach(.6, .8, -.3, start=start))[0] for start in (45, 60))
        self.assertEqual((quick["way"], "steps" in quick, calm["way"], calm["steps"]), ("bend", False, "stand", 1))

    def test_hands_that_change_all_the_time_cost_little(self):
        poses = [{"frame": k, ("left" if k % 2 else "right")+"Hand": dict(position=[.2 if k % 2 else -.2, 1, .5]), ("right" if k % 2 else "left")+"Hand": dict(relax=True)} for k in range(160)]
        self.assertEqual(sum(row["way"] != "none" for row in advice(poses=poses)), ways.MOST)

    def test_an_arm_alone_says_no_more_than_that(self):
        row, = advice(**reach(-.2, 1.2, .4))
        self.assertEqual(row.keys(), {"part", "frame", "startFrame", "endFrame", "way", "price"})
        self.assertEqual(row["way"], "stand")

    def test_later_reaches_start_where_the_last_step_ended(self):
        first, second = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, 1.2, 1.1])), dict(frame=75, rightHand=dict(relax=True)),
                                      dict(frame=120, rightHand=dict(position=[-.17, 1.2, 1.15])), dict(frame=150, rightHand=dict(relax=True))])
        self.assertEqual(first["steps"], 1)
        self.assertNotIn("steps", second)

    def test_what_was_guessed_is_said(self):
        row, = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, .4, .4]))],
                      objects=[dict(name="cup", origin=[-.17, .4, .4], held=[dict(joint="right-hand", startFrame=45, endFrame=46)])])
        self.assertEqual(row["assumed"], dict(seconds=1, kilograms=0))

    def test_a_place_on_a_thing_and_a_body_that_faces_elsewhere(self):
        there = advice(poses=[dict(frame=0, pelvis=dict(position=[2, 1, 3], yawDegrees=90)), dict(frame=45, rightHand=dict(position=[0, .1, 0], space="box")), dict(frame=75)],
                       objects=[dict(name="box", origin=[2.4, .4, 3.17], keys=[dict(frame=0, degrees=0)])])
        here = advice(poses=[dict(frame=0), dict(frame=45, rightHand=dict(position=[-.17, .5, .4])), dict(frame=75)])
        self.assertEqual((there[0]["way"], there[0]["price"]), (here[0]["way"], here[0]["price"]))
        x, y, z = there[0]["write"][0]["pelvis"]["position"]
        dx, dy, dz = here[0]["write"][0]["pelvis"]["position"]
        np.testing.assert_allclose([x-2, y, 3-z], [dz, dy, dx], atol=.011)

    def test_a_child_does_the_same_with_smaller_numbers(self):
        big, small = advice(**reach(-.17, .5, .4))[0], advice(characterScale=.6, **reach(-.17*.6, .5*.6, .4*.6))[0]
        self.assertEqual((big["way"], big["price"]), (small["way"], small["price"]))
        self.assertAlmostEqual(small["write"][0]["pelvis"]["position"][1], .6*big["write"][0]["pelvis"]["position"][1], delta=.011)
        grown, child = advice(**reach(-.17, 1.5, .3)), advice(characterScale=.6, **reach(-.17, 1.5, .3))
        self.assertEqual((grown[0]["way"], child[0]["way"]), ("stand", "none"))

    def test_what_is_written_wins_when_the_poses_are_pasted(self):
        args = dict(poses=[dict(frame=0, name="start"), dict(frame=10, spine=dict(sideDegrees=5.))])
        pasted = ways.applied(args, [dict(write=[dict(frame=0, move="walk", name="no"), dict(frame=5, spine=dict(leanDegrees=9)), dict(frame=10, spine=dict(sideDegrees=1, leanDegrees=20))])])
        self.assertEqual(pasted["poses"], [dict(frame=0, name="start", move="walk"), dict(frame=5, spine=dict(leanDegrees=9)), dict(frame=10, spine=dict(sideDegrees=5., leanDegrees=20))])
        self.assertEqual(args["poses"][1], dict(frame=10, spine=dict(sideDegrees=5.)))


class Takes(KeyTests):
    """The poses to paste, in the real solver."""

    def pasted(self, args):
        """The take as asked, and the one with the advice in it."""
        with patch.object(motion_fixes, "monotonic", lambda: 0):
            result, data, _ = self.author(**args)
        rows = result["keys"]["ways"]
        better, _, _ = self.author(**ways.applied(args, rows))
        return result, data, rows, better["keys"]

    def holds(self, args, way):
        # By leaning on, the trunk could make up for a few centimetres. Here the way has to do it.
        result, _, rows, better = self.pasted(dict(args, layers=dict(args.get("layers", {}), reachLean=False)))
        row, = rows
        self.assertEqual(row["way"], way)
        self.assertFalse(result["keys"]["passed"])
        self.assertGreater(row["tried"]["from"], .03)
        self.assertLessEqual(row["tried"]["to"], .02)
        self.assertTrue(better["passed"], better["warnings"][:3])
        self.assertGreaterEqual(better["interaction"]["scoreV2"], result["keys"]["interaction"]["scoreV2"]-10)
        self.assertFalse([text for text in better["warnings"] if "never stands up" in text])
        return row

    def test_bend(self):
        args = reach(-.17, .5, .35)
        result, data, rows, better = self.pasted(args)
        self.assertEqual(rows[0]["way"], "bend")
        self.assertTrue(better["passed"])
        motion_keys.verify(data, args, result, new=True)
        for change, words in ((lambda row: row.update(way="squat"), "Ways"), (lambda row: row["write"][0]["pelvis"].update(pitchDegrees=1), "Ways"),
                              (lambda row: row["tried"].update(to=.5), "Ways"),
                              (lambda row: row.update(tried={"from": 99, "to": 1, "unit": "m"}), "Ways"), (lambda row: row.update(why="Because."), "Ways")):
            forged = copy.deepcopy(result)
            change(forged["keys"]["ways"][0])
            with self.assertRaisesRegex(ValueError, words):
                motion_keys.verify(data, args, forged)
        found = motion_findings.build(dict(result=result, rlink=dict(operation="motion_keyframe", artifacts=[], checks=[])))
        short = next(one for one in found["findings"] if one["code"] == "out_of_reach")
        self.assertIn("A person bends down.", short["fix"])

    @older_legs()
    def test_the_motion_is_the_same_with_and_without_advice(self):
        args = reach(-.17, .5, .35)
        with patch.object(ways, "advise", lambda *_: None):
            quiet, plain, _ = self.author(**args)
        with motion_rules.by(7):
            old, before, _ = self.author(**args)
        told, data, _ = self.author(**args)
        self.assertNotIn("ways", quiet["keys"])
        self.assertNotIn("ways", old["keys"])
        for name in data:
            np.testing.assert_array_equal(data[name], plain[name])
            np.testing.assert_array_equal(data[name], before[name])
        motion_keys.verify(before, args, old)
        self.assertEqual({k: v for k, v in told["keys"].items() if k not in ("ways", "pins", "fewerPins")}, {k: v for k, v in quiet["keys"].items() if k not in ("pins", "fewerPins")})

    def test_step(self):
        self.assertEqual(self.holds(reach(-.17, 1.43, .9), "stand")["steps"], 1)

    def test_squat(self):
        self.holds(reach(-.17, .2, .35, 4.), "squat")

    def test_kneel(self):
        self.holds(reach(-.17, .2, .35, 12.), "kneel")

    def test_toes(self):
        self.holds(reach(-.17, 2.1, .3), "tiptoe")

    def test_pick_up_and_put_down_elsewhere(self):
        """One stretch with two ways: down to the thing, up with the hand close to the body, over to the table."""
        low, table = (dict(rightHand=dict(position=place)) for place in ([-.17, .1, .4], [-.17, .85, 1.7]))
        row = self.holds(dict(poses=[dict(frame=0), dict(frame=50, **low), dict(frame=65, **low), dict(frame=160, **table), dict(frame=180, **table), dict(frame=230, rightHand=dict(relax=True))]), "squat")
        self.assertIn(dict(position=[-.18, -.12, .3], space="chest"), [pose.get("rightHand") for pose in row["write"]])

    def test_turn_for_a_table_behind(self):
        self.assertGreater(abs(self.holds(reach(.6, .8, -.3, start=60), "stand")["turnDegrees"]), 90)

    def test_poses_that_make_it_worse_are_not_offered(self):
        args = reach(-.17, .5, .35)
        with patch.object(motion_fixes, "monotonic", lambda: 0), patch.object(motion_fixes, "safer", lambda *_, **__: False):
            result, data, _ = self.author(**args)
        row, = result["keys"]["ways"]
        self.assertNotIn("write", row)
        self.assertTrue(row["why"].endswith(ways.REFUSED))
        motion_keys.verify(data, args, result)


class Auto(KeyTests):
    """A pose that leaves its body to the engine."""

    def test_it_is_the_advice_pasted(self):
        args = reach(-.17, .1, .4, .5, start=50)
        args["poses"][3:] = [dict(frame=160, rightHand=dict(position=[-.17, .85, 1.7])), dict(frame=180, rightHand=dict(position=[-.17, .85, 1.7])), dict(frame=230, rightHand=dict(relax=True))]
        with patch.object(motion_fixes, "monotonic", lambda: 0):
            told, _, _ = self.author(**args)
        pasted, one, _ = self.author(**ways.applied(args, told["keys"]["ways"]))
        asked = copy.deepcopy(args)
        asked["poses"][0]["way"] = "auto"
        result, data, _ = self.author(**asked)
        for name in data:
            np.testing.assert_array_equal(data[name], one[name])
        row, = result["keys"]["ways"]
        self.assertEqual((row["way"], row["done"], row["wrote"]), ("squat", True, told["keys"]["ways"][0]["write"]))
        self.assertFalse({"write", "tried"} & row.keys())
        self.assertTrue(result["keys"]["passed"], result["keys"]["warnings"][:3])
        self.assertEqual(result["keys"]["interaction"]["scoreV2"], pasted["keys"]["interaction"]["scoreV2"])
        motion_keys.verify(data, asked, result, new=True)
        for change in (lambda row: row["wrote"][0]["pelvis"].update(pitchDegrees=1), lambda row: row.update(done=False), lambda row: row.pop("wrote")):
            forged = copy.deepcopy(result)
            change(forged["keys"]["ways"][0])
            with self.assertRaisesRegex(ValueError, "Ways"):
                motion_keys.verify(data, asked, forged)

    def test_older_rules_know_no_way(self):
        args = reach(-.17, .5, .35)
        asked = copy.deepcopy(args)
        asked["poses"][0]["way"] = "auto"
        with motion_rules.by(7):
            old, before, _ = self.author(**args)
            same, data, _ = self.author(**asked)
        np.testing.assert_array_equal(before["local_rot_mats"], data["local_rot_mats"])
        self.assertNotIn("ways", same["keys"])

    def test_a_draft_has_the_body_too(self):
        args = reach(-.17, .5, .35)
        args["poses"][0]["way"] = "auto"
        result, data, _ = self.author(draft=True, **args)
        self.assertEqual((result["keys"]["ways"][0]["way"], result["keys"]["ways"][0]["done"]), ("bend", True))
        motion_keys.verify(data, dict(args, draft=True), result)
        bare, _, _ = self.author(draft=True, **reach(-.17, .5, .35))
        self.assertNotIn("ways", bare["keys"])

    def chosen(self, poses, **more):
        args = motion_keys.prepared(dict(poses=poses, **more))
        motion_keys.validate(args)
        return motion_keys.chosen(args)

    def test_auto_goes_on_and_a_named_way_does_not(self):
        low, up, off = dict(rightHand=dict(position=[-.17, .4, .35])), dict(rightHand=dict(position=[-.17, .4, .35])), dict(rightHand=dict(relax=True))
        def request(**first):                                       # noqa: E306
            return [dict(frame=0), dict(frame=50, **low, **first), dict(frame=70, **low), dict(frame=130, **off), dict(frame=190, **up), dict(frame=210, **up), dict(frame=270, **off)]
        _, rows = self.chosen(request(way="auto"))
        self.assertEqual([(row["way"], row.get("done")) for row in rows], [("bend", True), ("bend", True)])
        filled, rows = self.chosen(request(way="squat"))
        self.assertEqual([(row["way"], row.get("done")) for row in rows], [("squat", True), ("bend", None)])
        self.assertIn("write", rows[1])                              # The second one is advice, and nothing is done.
        self.assertFalse({"pelvis", "spine"} & next(pose for pose in filled["poses"] if pose["frame"] == 190).keys())
        self.assertTrue(all("write" in row or "wrote" in row for row in rows))

    def test_what_is_written_still_counts(self):
        hand = dict(rightHand=dict(position=[-.17, .3, .4]))
        filled, rows = self.chosen([dict(frame=0, way="auto"), dict(frame=45, pelvis=dict(position=[0, .7, 0], pitchDegrees=20.), **hand), dict(frame=75, **hand)])
        self.assertEqual((rows[0]["part"], rows[0]["done"]), ("body", False))
        self.assertEqual(filled["poses"][1]["pelvis"], dict(position=[0, .7, 0], pitchDegrees=20.))
        filled, rows = self.chosen([dict(frame=0, way="auto", leftFoot=dict(position=[.2, 0, 0]), rightFoot=dict(position=[-.2, 0, 0])), dict(frame=45, **hand), dict(frame=165, **hand)])
        self.assertTrue(rows[0]["done"])
        self.assertEqual(filled["poses"][0]["leftFoot"], dict(position=[.2, 0, 0]))
        with self.assertRaisesRegex(ValueError, "With base write pelvis or spine yourself"):
            motion_keys.validate(dict(base=dict(source="inbox/a.npz"), poses=[dict(frame=3, way="auto", **hand)]), 30)

    def test_no_way_is_said_and_nothing_is_done(self):
        for hand, word in (([-.17, 2.6, .4], "none"), ([-.17, 1.2, 2.5], "stand")):
            filled, (row,) = self.chosen([dict(frame=0, way="auto"), dict(frame=20, rightHand=dict(position=hand)), dict(frame=60)])
            self.assertEqual((row["way"], row["done"]), (word, False))
            self.assertEqual([pose.keys() & {"pelvis", "spine", "move"} for pose in filled["poses"]], [set()]*3)
        _, (idle,) = self.chosen([dict(frame=0, way="auto"), dict(frame=60)])
        self.assertIn("way has nothing to do", idle["why"])

    def test_a_hand_change_without_time(self):
        """The first hand is down there and the other one is wanted far away at once."""
        for draft in ({}, dict(draft=True)):
            args = dict(poses=[dict(frame=0, way="auto", rightHand=dict(position=[-.17, .4, .35])), dict(frame=11, rightHand=dict(relax=True), leftHand=dict(position=[.17, 1.3, .9]))], **draft)
            result, data, _ = self.author(**args)
            self.assertFalse(result["keys"]["ways"][1]["done"])
            self.assertIn("so there is no time", result["keys"]["ways"][1]["why"])
            motion_keys.verify(data, args, result)

    def test_a_way_holds_from_its_pose_on(self):
        near = dict(rightHand=dict(position=[-.17, .4, .35]))
        filled, rows = self.chosen([dict(frame=0, **near), dict(frame=45, way="squat", **near), dict(frame=75, **near), dict(frame=120, rightHand=dict(position=[-.17, .5, .4]))])
        self.assertEqual([(row["frame"], row["way"], row.get("done")) for row in rows], [(0, "bend", None), (45, "squat", True), (120, "bend", None)])
        self.assertNotIn("pelvis", filled["poses"][0])
        self.assertTrue(all("pelvis" in pose for pose in filled["poses"] if pose["frame"] in (45, 75)))
        walk = [dict(frame=0, move="walk", pelvis=dict(position=[0, 1, 0])), dict(frame=20, way="auto"), dict(frame=45, pelvis=dict(position=[0, 1, .9])), dict(frame=90, rightHand=dict(position=[-.17, .4, 1.25])), dict(frame=120)]
        _, rows = self.chosen(walk)
        self.assertEqual([(row["way"], row["done"]) for row in rows], [("bend", True)])

    def test_advice_beside_it_changes_nothing(self):
        filled, rows = self.chosen([dict(frame=0, way="squat", rightHand=dict(position=[-.17, .4, .35])), dict(frame=45, rightHand=dict(relax=True), leftHand=dict(position=[.17, 1.3, .35])), dict(frame=90)])
        self.assertEqual((rows[0]["way"], rows[0]["done"]), ("squat", True))
        self.assertEqual(next(pose for pose in filled["poses"] if pose["frame"] == 45)["pelvis"]["position"][1], 1)

    def test_a_support_that_two_poses_share_outlasts_a_new_pose(self):
        rail = dict(support=["left-hand@rail"])
        filled, rows = self.chosen([dict(frame=0, **rail), dict(frame=45, way="kneel", rightHand=dict(position=[-.17, .2, .35]), **rail), dict(frame=90)])
        self.assertTrue(rows[0]["done"])
        between = [pose for pose in filled["poses"] if 0 < pose["frame"] < 45]
        self.assertTrue(between and all(pose["support"] == ["left-hand@rail"] for pose in between))

    def test_success_is_only_said_where_it_is(self):
        low = dict(rightHand=dict(position=[-.17, .2, .35]))
        many, = [row for row in self.chosen([dict(frame=0, way="auto"), *(dict(frame=k) for k in range(1, 158)), dict(frame=204, **low), dict(frame=564, **low)])[1] if row["part"] == "right-hand"]
        self.assertEqual((many["done"], "wrote" in many), (False, False))
        self.assertIn("more than 160 poses", many["why"])
        feet = [dict(joint="left-foot", startFrame=0, endFrame=91)]
        _, (held,) = self.chosen([dict(frame=0), dict(frame=45, way="kneel", **low), dict(frame=90)], contacts=feet)
        self.assertEqual((held["way"], held["done"]), ("kneel", False))
        self.assertIn("while a foot is held", held["why"])
        _, (short,) = self.chosen([dict(frame=0), dict(frame=45, way="stand", **low), dict(frame=90)])
        self.assertEqual((short["way"], short["done"]), ("none", False))
        self.assertIn("try auto", short["why"])

    def test_many_looks_leave_room_for_a_reach(self):
        _, rows = self.chosen([*(dict(frame=k, head=dict(lookAt=[1, 1, 1+.01*k])) for k in range(24)), dict(frame=68, way="auto", rightHand=dict(position=[-.17, .4, .35]))])
        self.assertEqual([(row["way"], row["done"]) for row in rows if row["part"] == "right-hand"], [("bend", True)])
        hands = [{"frame": k, ("left" if k % 2 else "right")+"Hand": dict(position=[.2 if k % 2 else -.2, 1, .5]), ("right" if k % 2 else "left")+"Hand": dict(relax=True)} for k in range(60)]
        _, rows = self.chosen([dict(hands[0], way="auto"), *hands[1:]])
        self.assertEqual(sum(row["done"] for row in rows), ways.MOST)
        self.assertIn("Only the first 24", rows[-1]["why"])

    def test_a_scene_and_a_fit(self):
        import motion_cast
        import motion_fit_solve
        self.assertNotIn("way", motion_cast._pose()["properties"])
        request = motion_keys.prepared(dict(poses=[dict(frame=0, way="auto"), dict(frame=45, rightHand=dict(position=[-.17, .5, .35])), dict(frame=75, rightHand=dict(position=[-.17, .5, .35]))]))
        written = motion_fit_solve.whole(request)
        self.assertFalse([pose for pose in written["poses"] if "way" in pose])
        self.assertIn("pelvis", written["poses"][1])

    def test_the_plan_asks_for_no_more(self):
        import motion_plan
        plan = motion_plan.plan(dict(poses=[dict(frame=0, way="auto"), dict(frame=45, rightHand=dict(position=[-.17, .5, .35])), dict(frame=75, rightHand=dict(position=[-.17, .5, .35]))]))
        self.assertTrue(plan["ready"])
        self.assertFalse([pose for pose in plan["poses"] if "support" in pose])        # It would hold the feet.
        self.assertIn("way auto finds pelvis, spine and feet", plan["next"])
        with self.assertRaisesRegex(ValueError, r"poses\[0\]\.support \(frame 0\).*poses\[1\]\.support \(frame 45\).*pelvis@seat"):
            motion_plan.plan(dict(poses=[dict(frame=0), dict(frame=45)]))
        manual = motion_plan.plan(dict(poses=[dict(frame=f, support=["left-foot@ground", "right-foot@ground"]) for f in (0, 45)]))
        self.assertTrue(manual["ready"])


if __name__ == "__main__":
    unittest.main()
