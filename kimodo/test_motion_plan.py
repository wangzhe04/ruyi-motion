import unittest

import motion_plan
import plugin

GROUND = ["left-foot@ground", "right-foot@ground"]
SEATED = ["pelvis@seat", "left-foot@car", "right-foot@car"]


def pose(frame, name, support, **extra):
    return dict(frame=frame, name=name, support=support, **extra)


def plan(poses, **extra):
    return plugin.call("motion_plan", dict(poses=poses, **extra))


def kinds(report):
    return [row["kind"] for row in report["gaps"]]


CAR = [pose(0, "stand", GROUND, pelvis=[.45, .98, .05]),
       pose(45, "right foot in, head ducked", ["left-foot@ground", "right-foot@car"], pelvis=[.12, .84, -.02]),
       pose(75, "hips on seat", ["pelvis@seat", "left-foot@ground", "right-foot@car"], pelvis=[-.34, .62, -.08]),
       pose(105, "legs in", SEATED, pelvis=[-.5, .6, -.08])]


class PlanTest(unittest.TestCase):
    def test_first_and_last_pose_alone_are_not_a_plan(self):
        report = plan([CAR[0], CAR[-1]], types=["interaction"], frames=150)
        self.assertFalse(report["ready"])
        self.assertIn("support_jump", kinds(report))
        self.assertIn("long_travel", kinds(report))
        gap = report["gaps"][0]
        self.assertTrue(0 < gap["suggestedFrame"] < 105)
        self.assertIn("motion_plan again", report["next"])

    def test_poses_in_between_complete_it(self):
        report = plan(CAR, types=["interaction", "transition"], frames=150)
        self.assertEqual((report["ready"], report["gaps"]), (True, []))
        self.assertEqual(report["method"]["use"], "hybrid")
        self.assertEqual(report["method"]["objects"], ["car", "seat"])
        self.assertEqual(set(report["accept"]), {"interaction", "transition"})

    def test_order_of_support_matters(self):
        lost = plan([pose(0, "left", ["left-foot@ground"]), pose(20, "right", ["right-foot@ground"])])
        self.assertIn("support_jump", kinds(lost))
        shifted = plan([pose(0, "left", ["left-foot@ground"]), pose(10, "both", GROUND),
                        pose(20, "right", ["right-foot@ground"])])
        self.assertTrue(shifted["ready"])
        moved = plan([pose(0, "a", ["left-foot@ground"]), pose(20, "b", ["left-foot@step"])])
        self.assertIn("no_support_left", kinds(moved))

    def test_steps_and_flight_are_not_missing_poses(self):
        walk = plan([pose(0, "a", GROUND, pelvis=[0, 1, 0], move="walk"), pose(60, "b", GROUND, pelvis=[0, 1, 2])])
        self.assertTrue(walk["ready"])
        self.assertEqual(walk["method"]["use"], "text")
        jump = plan([pose(0, "crouch", GROUND, pelvis=[0, .6, 0], move="jump"), pose(10, "top", [], pelvis=[0, 1.3, 0]),
                     pose(20, "land", GROUND, pelvis=[0, .7, 0])])
        self.assertTrue(jump["ready"], jump["gaps"])

    def test_height_turn_and_contact_switch(self):
        report = plan([pose(0, "a", GROUND, pelvis=[0, 1, 0], yawDegrees=0, contacts=["left-hand@outer-handle"]),
                       pose(30, "b", GROUND, pelvis=[0, .5, 0], yawDegrees=90, contacts=["left-hand@inner-handle"])])
        self.assertEqual(set(kinds(report)), {"height_jump", "big_turn", "contact_switch"})

    def test_hurried_changes_are_advice_only(self):
        report = plan([pose(0, "a", GROUND), pose(2, "b", GROUND, contacts=["right-hand@cup"])], types=["interaction"])
        self.assertTrue(report["ready"])
        self.assertEqual(kinds(report), ["contact_lead"])

    def test_burst_loop_and_interaction_need_their_beats(self):
        hit = plan([pose(0, "guard", GROUND), pose(20, "punch", GROUND, role="peak")], types=["burst"])
        self.assertEqual(kinds(hit), ["missing_anticipation", "missing_settle"])
        self.assertEqual(kinds(plan([CAR[0], CAR[1]], types=["loop"])), ["open_loop"])
        self.assertIn("missing_contact", kinds(plan([pose(0, "a", GROUND), pose(9, "b", GROUND)], types=["interaction"])))

    def test_bad_input_is_refused_with_a_short_reason(self):
        for poses, extra, text in (
                ([pose(5, "a", GROUND), pose(5, "b", GROUND)], {}, "time order"),
                ([pose(0, "a", GROUND), pose(40, "b", GROUND)], dict(frames=30), "below frames"),
                ([pose(0, "a", ["left-hand@cup"], contacts=["left-hand@door"])], {}, "two places")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                plan(poses, **extra)
        for support in (["tail@ground"], ["left-foot@Über"], ["left-foot@ground\n"]):
            with self.subTest(support), self.assertRaises(Exception):
                plan([pose(0, "a", support)])

    def test_read_only_deterministic_and_never_approval(self):
        self.assertEqual(plan(CAR), plan(CAR))
        self.assertTrue(plan(CAR)["readOnly"])
        self.assertIn("never that it will look good", motion_plan.plan.__doc__)

    def test_single_pose_needs_company_unless_additive(self):
        self.assertIn("single_pose", kinds(plan([CAR[0]])))
        self.assertNotIn("single_pose", kinds(plan([CAR[0]], types=["additive"])))

    def test_guide_ships_and_is_bounded(self):
        from runtime_payload import RUNTIME
        listed = plugin.call("motion_guide", {})["topics"]
        self.assertEqual([row["topic"] for row in listed], list(motion_plan.TOPICS))
        self.assertEqual({"guide/"+t+".json" for t in motion_plan.TOPICS}, {n for n in RUNTIME if n.startswith("guide/")})
        self.assertEqual({p.stem for p in motion_plan.GUIDE.iterdir()}, set(motion_plan.TOPICS))
        for topic in motion_plan.TOPICS:
            row = plugin.call("motion_guide", dict(topics=[topic]))["topics"][0]
            with self.subTest(topic):
                self.assertEqual(set(row), {"topic", "title", "when", "entries"})
                self.assertEqual(row["topic"], topic)
                self.assertTrue(8 <= len(row["entries"]) <= 16)
                self.assertLess((motion_plan.GUIDE/(topic+".json")).stat().st_size, 9300)
                self.assertTrue(all({"id", "do", "check"} <= set(e) for e in row["entries"]))
                self.assertNotRegex(str(row), r"bpy|kit\.|shot_pass|\.blend|https?:")

    def test_plan_names_topics_to_read(self):
        self.assertEqual(plan(CAR, types=["interaction"])["read"], ["vehicle", "keyframing", "contact"])
        hit = plan([pose(0, "guard", GROUND), pose(20, "punch", GROUND, role="peak")], types=["burst"])
        self.assertEqual(hit["read"][0], "burst")


if __name__ == "__main__":
    unittest.main()
