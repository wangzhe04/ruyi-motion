"""Support evidence is separate from the interaction score and from key pose acceptance."""
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import motion_interaction as judge
import motion_keys
import motion_prop_support as support
import motion_rules
import motion_skin
from motion_solids import Placed
import test_motion_interaction as fixtures


def hold(first, end, **more):
    return dict(joint="left-hand", startFrame=first, endFrame=end, **more)


def box(name, low, high, **more):
    return dict(name=name, boxMin=low, boxMax=high, **more)


def refresh(stage):
    stage.placed = Placed(stage.obstacles+stage._bars(), stage.moving, stage.homes)
    return stage


def findings(stage, kind="prop_unsupported", **options):
    return [r for r in support.report(stage, **options).get("findings", ()) if r["kind"] == kind]


class Props(unittest.TestCase):
    def take(self, *, start=15, end=24, size=1., ground=0., **more):
        # A block slides across a ledge. Its origin is not in the scene's origin.
        n = 24
        pos = np.tile([.4, 1., .5], (n, 1))
        pos[3:, 0] += np.minimum(.2, np.arange(n-3)*.05)
        spin = np.tile(np.eye(3), (n, 1, 1))
        item = dict(name="parcel", held=[hold(start, end)], **more)
        obstacles = [box("shell", [.3, .95, .46], [.5, 1.05, .54], object="parcel", kind="body"),
                     box("ledge", [-.1, .91, .2], [.47, .95, .9])]
        return fixtures.stage(*fixtures.standing(n), size=size, ground=ground, objects=[item], obstacles=obstacles,
                              moving={"parcel": (spin, pos)}, homes={"parcel": pos[0].copy()})

    def touch(self, stage, away):
        """Place the body's extreme vertex at the block's left face. The rest stays outside."""
        vertices = motion_skin.vertices(stage.turned[:1], stage.xyz[:1], stage.size)[0]
        point = vertices[np.argmax(vertices[:, 0])]
        delta = stage.moving["parcel"][1]-point
        delta[:, 0] -= .1+np.asarray(away)
        stage.xyz += delta[:, None, :]

    def interrupted(self):
        stage = self.take()
        distance = np.zeros(stage.n)
        distance[9:12] = [.015, .028, .020]
        self.touch(stage, distance)
        return stage

    def test_push_then_take_is_not_a_missing_grip(self):
        stage = self.take()
        self.touch(stage, 0.)
        report = support.report(stage)
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["objects"][0]["motionBeforeHold"], dict(frames=[3, 8], travelMetres=.2))

    def test_stationary_separation_from_body_and_ledge(self):
        stage = self.interrupted()
        row, = support.report(stage)["findings"]
        self.assertEqual((row["kind"], row["phase"], row["severity"]), ("prop_unsupported", "beforeHold", "warning"))
        self.assertEqual((row["frames"], row["frame"]), ([9, 12], 10))
        self.assertEqual(row["value"], .028)
        self.assertEqual([s["bodyGapLowerBound"] for s in row["samples"]], [.015, .028, .020])
        self.assertEqual([s["sceneGapLowerBound"] for s in row["samples"]], [.03]*3)
        self.assertEqual([s["surface"] for s in row["samples"]], ["ledge"]*3)
        self.assertIn("9", row["fix"])
        self.assertEqual(row, json.loads(json.dumps(row, allow_nan=False)))
        self.assertEqual(findings(stage, window=(10, 11))[0]["frames"], [10, 11])
        self.assertFalse(findings(stage, window=(0, 9)))
        self.assertFalse(findings(stage, window=(12, 24)))
        stage.xyz[10, :, 0] += .028
        self.assertFalse(findings(stage))

    def test_early_slide_after_rest_but_never_a_push_or_a_ride(self):
        stage = self.take()
        self.touch(stage, .2)
        stage.obstacles[1]["boxMax"][0] = .9
        row, = support.report(refresh(stage))["findings"]
        self.assertEqual((row["kind"], row["frames"], row["value"]), ("prop_moves_early", [3, 8], .2))
        self.assertGreater(row["bodyGapLowerBound"], .05)
        stage.xyz[2, :, 0] += .2
        self.assertFalse(support.report(stage)["findings"])
        stage.xyz[2, :, 0] -= .2
        stage.obstacles[1]["object"] = "cart"
        stage.moving["cart"] = stage.moving["parcel"]
        self.assertFalse(support.report(refresh(stage))["findings"])

    def test_initial_suspension_no_release_and_short_release(self):
        stage = self.take(end=22)
        stage.moving["parcel"][1][:] = [.6, 1., .5]
        with patch.object(support, "_skin_gap", side_effect=AssertionError("irrelevant skin query")):
            self.assertFalse(findings(stage))
            self.assertEqual(support.report(stage)["objects"][0]["initialSceneGapLowerBound"], .03)
            stage.objects[0]["held"][0]["startFrame"] = 0
            self.assertFalse(findings(stage))

    def test_release_stationary_then_set_down(self):
        stage = self.take(start=0, end=13)
        self.touch(stage, .3)
        at = stage.moving["parcel"][1]
        at[17:, 1] = np.linspace(.8, .05, 5)[np.minimum(np.arange(7), 4)]
        row, = findings(stage)
        self.assertEqual((row["frames"], row["phase"]), ([13, 17], "afterRelease"))
        release, = support.report(stage)["objects"][0]["releases"]
        self.assertEqual(release["frame"], 13)
        self.assertEqual(release["rest"], dict(frame=21, surface="ground", sceneGapLowerBound=0.))
        at[13:17, 1] = np.linspace(.99, .81, 4)
        self.assertFalse(findings(stage))

    def test_ground_and_scale_and_body(self):
        for scale, gap, expected in ((1.5, .014, False), (.6, .008, True), (.6, .005, False)):
            stage = self.take(start=0, end=13, size=scale, ground=.95-gap)
            self.touch(stage, .3)
            self.assertEqual(bool(findings(stage)), expected)
        stage = self.take(start=0, end=13)
        self.touch(stage, 0.)
        self.assertFalse(findings(stage))

    def test_moving_support_and_ghost(self):
        stage = self.take(start=0, end=13)
        self.touch(stage, .2)
        support_box = stage.obstacles[1]
        support_box.update(object="table", boxMax=[.7, .95, .9])
        shift = np.zeros((stage.n, 3))
        shift[16:20, 1] -= .04
        stage.moving["table"] = (stage.moving["parcel"][0], shift)
        self.assertEqual(findings(refresh(stage))[0]["frames"], [16, 20])
        support_box.update(ghost=True)
        self.assertEqual(findings(refresh(stage))[0]["frames"], [13, 24])

    def test_hanging_handle_on_a_hook(self):
        stage = self.take(start=0, end=13)
        self.touch(stage, .3)
        stage.obstacles[0].update(boxMin=[.3, .7, .46], boxMax=[.5, .8, .54])
        stage.obstacles.append(box("hook", [.59, .99, .49], [.61, 1.01, .51]))
        self.assertTrue(findings(refresh(stage)))
        stage.objects[0]["held"][0].update(hangs=True)
        self.assertFalse(findings(stage))

    def test_handover_flight_external_or_no_hand(self):
        for reason in ("flight", "passed", "next", "partner", "qualified", "foreign", "powered", "track", "worn", "mechanism"):
            with self.subTest(reason=reason):
                stage = self.take(start=0, end=13)
                self.touch(stage, .3)
                obj = stage.objects[0]
                if reason == "flight":
                    obj["flights"] = [dict(startFrame=13)]
                elif reason == "passed":
                    obj["held"][0].update(passed=True)
                elif reason == "next":
                    obj["held"].append(dict(joint="right-hand", startFrame=13, endFrame=24))
                elif reason == "partner":
                    stage.partners = {"other": stage}
                elif reason == "qualified":
                    obj["held"][0]["joint"] = "other.left-hand"
                elif reason == "foreign":
                    obj["foreign"] = True
                elif reason == "powered":
                    obj["mechanism"] = dict(powered=True)
                elif reason == "track":
                    obj["track"] = stage.moving["parcel"]
                elif reason == "worn":
                    obj["held"][0]["joint"] = "pelvis"
                else:
                    obj.pop("held")
                self.assertFalse(findings(stage))

    def test_only_explicit_solids_count_for_collision(self):
        for geometry in ("missing", "points", "ghost"):
            with self.subTest(geometry=geometry):
                stage = self.take()
                if geometry == "ghost":
                    stage.obstacles[0]["ghost"] = True
                else:
                    stage.obstacles.pop(0)
                if geometry == "points":
                    stage.objects[0]["points"] = [0., .25, .1]
                report = support.report(refresh(stage))
                obj, = report["objects"]
                note, = report["findings"]
                self.assertEqual((obj["geometry"], obj["collision"]), (geometry, False))
                self.assertEqual((note["kind"], note["severity"]), ("prop_geometry", "note"))
                self.assertEqual(report.get("ignoredObstacles", []), ["shell"] if geometry == "ghost" else [])

    def test_disconnected_handle_with_and_without_a_stem(self):
        stage = self.take()
        stage.obstacles.append(box("grip", [.38, 1.13, .46], [.42, 1.14, .54], object="parcel", kind="handle"))
        row, = findings(refresh(stage), "prop_handle_gap")
        self.assertEqual((row["value"], row["part"]), (.08, "grip"))
        stage.obstacles.append(box("stem", [.38, 1.05, .46], [.42, 1.13, .54], object="parcel"))
        self.assertFalse(findings(refresh(stage), "prop_handle_gap"))

    def test_oriented_boxes_with_overlapping_world_bounds(self):
        stage = self.take(start=0, end=13)
        self.touch(stage, .5)
        spin, at = stage.moving["parcel"]
        spin[:] = Rotation.from_euler("y", 20, degrees=True).as_matrix()
        stage.obstacles[0].update(turn=[0., 25., 0.])
        normal = Rotation.from_euler("y", 45, degrees=True).apply([0., 0., 1.])
        for distance, expected in ((.11, True), (.08, False)):
            other = at[-1]+normal*distance
            stage.obstacles[1] = box("ledge", other-[.1, .05, .04], other+[.1, .05, .04], turn=[0, 45, 0])
            rows = findings(refresh(stage))
            self.assertEqual(bool(rows), expected)
            if rows:
                self.assertEqual(rows[0]["samples"][0]["sceneGapLowerBound"], .03)

    def test_skin_culling_is_conservative(self):
        stage = self.interrupted()
        stage.moving["parcel"][0][:] = Rotation.from_euler("z", np.arange(stage.n)[:, None]*5., degrees=True).as_matrix()
        bound = support._bounds(stage, stage.placed.solids[0])
        frames = np.array([3, 7, 9, 10, 11, 12, 18])
        estimates = support._skin_gap(stage, frames, [bound], .05)
        for f, estimate in zip(frames, estimates):
            triangles = ((stage.skin(f)-bound.center[f]) @ bound.axes[f])[motion_skin.body()["faces"]]
            outside = np.maximum(triangles.min(axis=1), -triangles.max(axis=1))-bound.radii
            direct = np.linalg.norm(np.maximum(0., outside), axis=1).min()
            self.assertLessEqual(estimate, direct+1e-9)
            if estimate <= .05:
                self.assertAlmostEqual(estimate, direct)

    def test_interaction_compatibility_and_cached_result(self):
        stage = self.interrupted()
        judge.KNOWN.clear()
        with motion_rules.by(9):
            old = judge.report(stage)
        self.assertNotIn("propSupport", old)
        # Version 10 introduced support without changing version 9 scores.
        # Compare those two versions directly. Later versions add independent findings.
        with motion_rules.by(10), patch.object(support, "report", wraps=support.report) as check:
            current = judge.report(stage)
            measured = current.pop("propSupport")
            self.assertEqual(current, old)
            measured["findings"].clear()
            self.assertTrue(judge.report(stage, every=True, category="grip")["propSupport"]["findings"])
            self.assertNotIn("propSupport", judge.report(stage, every=True, category="feet"))
            self.assertEqual(check.call_count, 1)

    def test_keyframe_receipt_checks_measurements_and_still_accepts_rule_nine(self):
        req = dict(frames=32, poses=[fixtures.pose(f, [0., 1., 0.]) for f in (0, 31)],
                   objects=[dict(name="parcel", origin=[.4, 1., .6], held=[hold(13, 32)])],
                   obstacles=[box("model", [.35, .95, .55], [.45, 1.05, .65], object="parcel", ghost=True)])
        fixtures.Interaction().take(req)
        result, data = fixtures.Interaction.solved[repr(req)]
        self.assertIn("propSupport", result["keys"]["interaction"])
        verified = motion_keys.verify(data, req, result, new=True)
        changed = copy.deepcopy(result)
        changed["keys"]["interaction"]["propSupport"]["objects"][0]["collision"] = True
        with self.assertRaisesRegex(ValueError, "Interaction"):
            motion_keys.verify(data, req, changed, new=True)
        # Reconstruct the original report without reusing the current fixture's
        # request-only cache. Relabelling a modern report leaves extra measurements.
        with patch.object(fixtures.Interaction, "solved", {}), motion_rules.by(9):
            fixtures.Interaction().take(req)
            old, data9 = fixtures.Interaction.solved[repr(req)]
        self.assertEqual(old["keys"]["rules"], 9)
        self.assertNotIn("propSupport", old["keys"]["interaction"])
        self.assertNotIn("task", old["keys"])
        again = motion_keys.verify(data9, req, old)
        self.assertEqual(dict(again, maxContactDriftMetres=None), dict(verified, maxContactDriftMetres=None))      # Straighter legs since rules 64.
        with self.assertRaisesRegex(ValueError, "older engine"):
            motion_keys.verify(data9, req, old, new=True)


if __name__ == "__main__":
    unittest.main()
