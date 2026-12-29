"""Numerical and worker checks for capsules, swept paths, rooms and fixed-anchor reach."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jsonschema import ValidationError, validate
import numpy as np
from scipy.optimize import minimize_scalar

import engine
import motion_hyperlink as link
from motion_quality import pose_tracks, target_points
import motion_scene
import motion_space as space
import plugin
from test_motion_ik import pose
from test_motion_scene import contact


def box(**extra):
    return dict(dict(joint="pelvis", mode="avoid", radiusMetres=.05,
                     boxMin=[-1., -1., -1.], boxMax=[1., 1., 1.]), **extra)


def translate(z=(-1., 1.)):
    sk, _, _ = pose(22)
    xyz = np.zeros((len(z), 22, 3))
    xyz[:, :, 2] = np.asarray(z)[:, None]
    xyz[:, 19, 0] = .5   # right elbow
    xyz[:, 21, 0] = .9   # right wrist
    return dict(posed_joints=xyz, root_positions=xyz[:, 0], global_rot_mats=np.tile(np.eye(3), (len(z), 22, 1, 1))), sk


class Geometry(unittest.TestCase):
    def test_hand_guard_needs_the_palm_even_when_the_wrist_stays_put(self):
        before, sk = translate((0., 0.))
        after, _ = translate((0., 0.))
        after["global_rot_mats"][:, 21] = np.diag([-1., -1., 1.])
        wall = box(joint="right-hand", boxMin=[.97, -.1, -.1], boxMax=[1., .1, .1])
        self.assertEqual(space.guard(before, after, sk, [wall]), "space_conflict")
        del after["global_rot_mats"]
        self.assertEqual(space.guard(before, after, sk, [wall]), "space_inconclusive")

    def test_segment_witnesses_against_independent_convex_minimization(self):
        rng = np.random.default_rng(20261217)
        lo, hi = np.array([-.4, -.5, -.6]), np.array([.1, .15, .9])
        a, b = rng.normal(size=(2, 192, 3))
        a[:40, 0] = b[:40, 0]
        b[40:64] = a[40:64]
        a[-3:], b[-3:] = lo, hi

        def sdf(point):
            q = np.abs(point-(lo+hi)/2)-(hi-lo)/2
            return np.linalg.norm(np.maximum(q, 0.), axis=-1) + np.minimum(q.max(axis=-1), 0.)

        distances, times = space._segment_distance(a, b, lo, hi)
        self.assertTrue(((times >= 0) & (times <= 1)).all())
        np.testing.assert_allclose(sdf(a+(b-a)*times[:, None]), distances, atol=1e-12)
        for x, y, actual in zip(a, b, distances):
            check = minimize_scalar(lambda t: sdf(x+t*(y-x)), bounds=(0., 1.), method="bounded",
                                    options=dict(xatol=1e-12))
            self.assertAlmostEqual(actual, min(sdf(x), sdf(y), check.fun), delta=1e-7)

    def test_schema_and_admission_require_explicit_geometry(self):
        valid = [box(joint="body"), box(joint="right-leg", mode="inside"),
                 dict(joint="left-hand", mode="reach", position=[0., 1., 0.])]
        validate(valid, space.SPACE)
        space.validate(valid)
        for operation in ("motion_analyze", "kimodo_generate", "motion_loop", "motion_compose"):
            self.assertEqual(plugin.TOOLS[operation]["inputSchema"]["properties"]["space"], space.SPACE)
        for r in (box(mode="contact"), box(joint="wings"), box(mode="reach"), box(radiusMetres=0.),
                  box(radiusMetres=.501), box(toleranceMetres=-.1), box(startFrame=True),
                  box(boxMin=[2., 1.]), box(boxMax=[1., 2., 10001.]), box(position=[0., 0., 0.]),
                  dict(joint="head", mode="reach", position=[0., 0., 0.]), box(filename="not allowed")):
            with self.subTest(r=r):
                with self.assertRaises(ValidationError):
                    validate([r], space.SPACE)
                with self.assertRaises(ValueError):
                    space.validate([r])
        for rows in ([], [box()]*25, [box(boxMin=[1., 0., 0.])], [box(boxMax=[1., float("nan"), 1.])],
                     [box(startFrame=2, endFrame=2)]):
            with self.assertRaises(ValueError):
                space.validate(rows)

    def test_sphere_corner_tangency_and_true_signed_depth(self):
        data, sk = translate((0., 0., 0.))
        data["posed_joints"][:, 0] = [[1.03, 1.04, 0.], [1.024, 1.032, 0.], [0., 0., 0.]]
        rows = [box(startFrame=i, endFrame=i+1) for i in range(3)]
        rows.append(dict(rows[1], toleranceMetres=.01))
        a, b, c, d = space.measure(data, sk, rows)["constraints"]
        self.assertEqual(a["status"], "passed")
        self.assertAlmostEqual(b["maxPenetrationMetres"], .01)
        self.assertAlmostEqual(c["maxPenetrationMetres"], 1.05)
        self.assertEqual(d["status"], "passed")

    def test_preflight_rejects_only_incompatible_static_requests(self):
        room = box(mode="inside", joint="head", radiusMetres=.1, boxMin=[0., 0., 0.], boxMax=[.2, .2, .2])
        next_room = dict(room, boxMin=[.1, 0., 0.], boxMax=[.3, .2, .2], startFrame=4)
        space.generation_preflight([dict(room, endFrame=4), next_room], plugin.DEFAULT)
        space.generation_preflight([dict(room, joint="pelvis"), next_room], plugin.DEFAULT)
        space.generation_preflight([dict(room, toleranceMetres=.05, radiusMetres=.15)], plugin.DEFAULT)
        with self.assertRaisesRegex(ValueError, "Disjoint"):
            space.generation_preflight([room, next_room], plugin.DEFAULT)
        with self.assertRaisesRegex(ValueError, "too small"):
            space.generation_preflight([dict(room, radiusMetres=.11)], plugin.DEFAULT)
        with self.assertRaisesRegex(ValueError, "G1"):
            space.generation_preflight([room], "Kimodo-G1-v1")
        space.generation_preflight([dict(room, joint="pelvis")], "Kimodo-G1-v1")

    def test_mid_bone_collision_without_either_endpoint_in_the_box(self):
        data, sk = translate((0., 0.))
        barrier = box(joint="right-arm", boxMin=[.225, -.03, -.03], boxMax=[.275, .03, .03], radiusMetres=.02)
        arm, wrist, pelvis = space.measure(data, sk, [barrier, dict(barrier, joint="right-hand"),
                                                      dict(barrier, joint="pelvis")])["constraints"]
        self.assertEqual([arm["status"], wrist["status"], pelvis["status"]], ["failed", "passed", "passed"])
        self.assertEqual(arm["peakSegment"], [17, 19])
        self.assertAlmostEqual(arm["maxPenetrationMetres"], .045)

    def test_thin_barrier_between_good_samples_detected_with_source_coordinates(self):
        data, sk = translate()
        sphere = box(boxMin=[-.1, -.1, .123], boxMax=[.1, .1, .124], radiusMetres=.0001)
        arm = box(joint="right-arm", boxMin=[.24, -.03, .118], boxMax=[.26, .03, .119], radiusMetres=.002)
        report = space.measure(data, sk, [sphere, arm, dict(arm, joint="body")], offset=71)
        self.assertEqual(report["failedCount"], 3)
        for row in report["constraints"]:
            self.assertEqual((row["peakFrame"], row["violatedFrames"], row["violatedIntervals"]), (71, 0, 1))
            self.assertTrue(.55 < row["peakFraction"] < .57)
        self.assertAlmostEqual(report["constraints"][0]["peakFraction"], .56175)
        self.assertEqual([i["frames"] for i in space.issues(report)], [[71, 73]]*3)
        json.dumps(report, allow_nan=False)
        # No sweep connects two distinct requested windows or crosses the exclusive end.
        limited = space.measure(data, sk, [dict(arm, endFrame=72), dict(sphere, startFrame=72)], offset=71)
        self.assertEqual(limited["status"], "passed")

    def test_no_false_collisions_or_pass_at_precision_limit(self):
        data, sk = translate()
        # The swept AABB intersects, but the diagonal bone stays clear of this corner.
        data["posed_joints"][:, 19, 1] = .5
        data["posed_joints"][:, 21, 1] = .9
        barrier = box(joint="right-arm", boxMin=[.01, .42, -.01], boxMax=[.03, .45, .01])
        self.assertEqual(space.measure(data, sk, [barrier])["status"], "passed")
        with patch.object(space, "_MAX_PROBES", 0):
            result = space.measure(data, sk, [barrier])
        row = result["constraints"][0]
        self.assertEqual(row["status"], "inconclusive")
        self.assertEqual(row["unresolvedIntervals"], 1)
        self.assertEqual(row["reason"], "sweep_uncertain")
        self.assertIsNone(list(space.issues(result))[0]["value"])

    def test_random_swept_capsules_do_not_skip_constructed_intersections(self):
        rng = np.random.default_rng(9989)
        data, sk = translate()
        for _ in range(64):
            bones = rng.normal(size=(2, 2, 3))
            data["posed_joints"][:, (17, 19)] = bones
            data["posed_joints"][:, 21] = bones[:, 1]
            time, part = rng.uniform(.01, .99, 2)
            u, v = (1-time)*bones[0] + time*bones[1]
            center = u+(v-u)*part
            hit = box(joint="right-arm", boxMin=(center-.0001).tolist(), boxMax=(center+.0001).tolist(),
                      radiusMetres=.002)
            row = space.measure(data, sk, [hit])["constraints"][0]
            self.assertEqual(row["status"], "failed", row)
            self.assertGreater(row["maxPenetrationMetres"], 0.)

    def test_containment_and_too_small_box(self):
        data, sk = translate()
        wall = box(mode="inside", joint="body", boxMin=[-.1, -.1, -1.05], boxMax=[.95, .1, 1.05])
        tight = dict(wall, boxMax=[.94, .1, 1.05])
        impossible = dict(wall, boxMax=[.95, -.05, 1.05])
        a, b, c = space.measure(data, sk, [wall, tight, impossible])["constraints"]
        self.assertEqual(a["status"], "passed")
        self.assertEqual(b["status"], "failed")
        self.assertAlmostEqual(b["maxPenetrationMetres"], .01)
        self.assertEqual(c["reason"], "box_too_small")

    def test_reach_annulus_and_box_surface_are_independent_of_actual_contact(self):
        data, sk = translate((0., 0.))
        data["posed_joints"][:, 21, 0] -= np.hypot(.085, .02)  # 0.9 m total reach including the palm
        reach = dict(joint="right-hand", mode="reach")
        rows = [dict(reach, position=[x, 0., 0.]) for x in (0., .6, 1.)]
        rows += [dict(reach, boxMin=[-2.]*3, boxMax=[2.]*3),
                 dict(reach, boxMin=[.5, -.1, -.1], boxMax=[.6, .1, .1])]
        a, b, c, d, e = space.measure(data, sk, rows)["constraints"]
        self.assertEqual([row["status"] for row in (a, b, c, d, e)],
                         ["failed", "passed", "failed", "failed", "passed"])
        self.assertAlmostEqual(a["minReachMetres"], .1)
        self.assertAlmostEqual(c["maxReachMetres"], .9)
        self.assertAlmostEqual(d["maxReachErrorMetres"], 1.1)
        actual = motion_scene.measure(data, sk, [dict(rows[1], mode="contact")])
        self.assertEqual(actual["status"], "failed")

    def test_reach_sweeps_inner_radius_and_deep_box_centers(self):
        data, sk = translate((-.25, .5))
        data["posed_joints"][:, 21, 0] -= np.hypot(.085, .02)
        req = dict(joint="right-hand", mode="reach")
        point = dict(req, position=[0., 0., 0.])
        small = dict(req, boxMin=[-.01]*3, boxMax=[.01]*3)
        large = dict(req, boxMin=[-1.]*3, boxMax=[1.]*3)
        report = space.measure(data, sk, [point, small, large, dict(point, endFrame=12),
                                           dict(point, toleranceMetres=.1)], offset=11)
        self.assertTrue(link.capabilities()["capabilities"]["reachSweep"])
        self.assertEqual(report["failedCount"], 3)
        for row, error in zip(report["constraints"][:3], [.1, .1-np.sqrt(3.)*.01, .1]):
            self.assertEqual((row["status"], row["reason"]), ("failed", "out_of_reach"))
            self.assertEqual((row["violatedFrames"], row["violatedIntervals"], row["peakFrame"]), (0, 1, 11))
            self.assertAlmostEqual(row["peakFraction"], 1./3.)
            self.assertAlmostEqual(row["maxReachErrorMetres"], error)
        self.assertEqual([i["frames"] for i in space.issues(report)], [[11, 13]]*3)
        self.assertTrue(all(row["status"] == "passed" for row in report["constraints"][3:]))
        safe, _ = translate((.25, .5))
        self.assertEqual(space.guard(safe, data, sk, [point]), "space_conflict")

    def test_reach_does_not_interpolate_across_gaps_or_changing_bone_length(self):
        req = dict(joint="right-hand", mode="reach", position=[0., 0., 0.])
        data, sk = translate((-.25, 0., .25))
        data["posed_joints"][1, 19] = np.nan
        row = space.measure(data, sk, [req])["constraints"][0]
        self.assertEqual((row["status"], row["missingFrames"], row["violatedIntervals"]), ("inconclusive", 1, 0))
        data, sk = translate((-.25, .25))
        data["posed_joints"][1, 19, 0] += .01
        row = space.measure(data, sk, [req])["constraints"][0]
        self.assertEqual((row["status"], row["unresolvedIntervals"], row["reason"]),
                         ("inconclusive", 1, "sweep_uncertain"))

    def test_reach_corner_projection_agrees_with_independent_convex_minimization(self):
        rng = np.random.default_rng(317)
        a, b = rng.normal(size=(2, 240, 3))
        a[:40, 2] = b[:40, 2]
        b[40:64] = a[40:64]
        lo, hi = np.array([-.13, -.37, -.08]), np.array([.15, .17, .3])
        distances, times = space._nearest_farthest_corner(a, b, lo, hi)
        for x, y, actual, t in zip(a, b, distances, times):
            def far(at):
                p = x*(1.-at) + y*at
                return np.linalg.norm(np.maximum(np.abs(lo-p), np.abs(hi-p)))
            numeric = minimize_scalar(far, method="bounded", bounds=(0., 1.), options=dict(xatol=1e-12))
            self.assertAlmostEqual(actual, far(t), places=10)
            self.assertAlmostEqual(actual, min(far(0.), far(1.), numeric.fun), delta=1e-7)

    def test_gaps_do_not_create_a_fictitious_crossing_or_hide_known_failure(self):
        data, sk = translate((-1., 0., 1.))
        data["posed_joints"][1, 0] = np.nan
        check = box(boxMin=[-.1]*3, boxMax=[.1]*3)
        a, b, c = space.measure(data, sk, [check, box(), dict(check, startFrame=8, endFrame=10)])["constraints"]
        self.assertEqual(a["status"], "inconclusive")
        self.assertEqual((a["measuredFrames"], a["missingFrames"], a["violatedIntervals"]), (2, 1, 0))
        self.assertEqual(b["status"], "failed")
        self.assertEqual(c["reason"], "window_outside_motion")
        self.assertIsNone(c["violatedFrames"])
        missing = space.measure(dict(root_positions=data["root_positions"]), sk, [check])
        self.assertEqual(missing["status"], "inconclusive")

    def test_named_chains_from_real_skeletons_and_unsupported_robot_head(self):
        for count, edges in ((22, 21), (30, 22), (77, 25), (34, None)):
            sk, r, p = pose(count, frames=5)
            data = pose_tracks(r, p, sk, 30)
            old = data["posed_joints"].copy()
            rows = [box(joint=j, mode="inside", boxMin=[-4.]*3, boxMax=[4.]*3) for j in space.JOINTS]
            report = space.measure(data, sk, rows)
            np.testing.assert_array_equal(data["posed_joints"], old)
            if edges:
                self.assertEqual(report["status"], "passed")
                self.assertEqual(len(space._edges(sk, "body")), edges)
            else:
                self.assertEqual(report["status"], "inconclusive")
                self.assertEqual({a["joint"] for a in report["constraints"] if a["status"] != "passed"},
                                 {"body", "head"})

    def test_contact_repair_does_not_create_a_new_space_violation(self):
        sk, r, p = pose(77)
        data = pose_tracks(r, p, sk, 30)
        goal = contact(data, sk)
        palm = target_points(data, sk, "right-hand")[15]
        small = box(joint="right-hand", mode="inside", radiusMetres=.001,
                    boxMin=(palm-.002).tolist(), boxMax=(palm+.002).tolist())
        large = dict(small, boxMin=(palm-.1).tolist(), boxMax=(palm+.1).tolist())
        self.assertEqual(space.measure(data, sk, [small])["status"], "passed")
        rejected, report = motion_scene.repair_scene(r, p, sk, dict(scene=[goal], space=[small]))
        self.assertEqual(report["status"], "rejected", report)
        self.assertEqual(report["reason"], "space_conflict")
        np.testing.assert_array_equal(rejected, r)
        # Another, unchanged limb can have a pre-existing violation. A new
        # contact is still permitted where the moving geometry has clearance.
        unrelated = dict(small, joint="left-hand")
        actual, report = motion_scene.repair_scene(r, p, sk, dict(scene=[goal], space=[large, unrelated]))
        self.assertEqual(report["status"], "applied", report)
        fixed = pose_tracks(actual, p, sk, 30)
        self.assertEqual(motion_scene.measure(fixed, sk, [goal])["status"], "passed")
        self.assertEqual(space.measure(fixed, sk, [large])["status"], "passed")

    def test_repair_guard_checks_changed_intervals_and_unresolved_paths(self):
        moving, sk = translate()
        old, _ = translate((-1., -1.))
        thin = box(joint="right-arm", boxMin=[.24, -.03, .118], boxMax=[.26, .03, .119], radiusMetres=.002)
        self.assertEqual(space.guard(old, moving, sk, [thin]), "space_conflict")
        with patch.object(space, "_MAX_PROBES", 0):
            self.assertEqual(space.guard(old, moving, sk, [thin]), "space_inconclusive")
        self.assertIsNone(space.guard(old, moving, sk, [dict(thin, startFrame=0, endFrame=1)]))

    def test_saved_master_rechecks_match_and_audition_filters_whole_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            for folder in ("inbox", "jobs"):
                (home/folder).mkdir()
            self.enterContext(patch.object(plugin, "HOME", home))
            self.enterContext(patch.object(engine, "HOME", home))
            sk, r, p = pose(77)
            stay, leave = "inbox/stay.npz", "inbox/leave.npz"
            np.savez(home/stay, local_rot_mats=r, root_positions=p)
            p[:, 0] = np.linspace(0., 2., len(p))
            np.savez(home/leave, local_rot_mats=r, root_positions=p)
            original = {name: link.sha256(home/name) for name in (stay, leave)}

            def work(i, name, **args):
                job = home/"jobs"/f"{i:032x}"
                job.mkdir()
                expected = {key: link.sha256(home/key) for key in link.sources(args)}
                plugin.save(job/"request.json", dict(name=name, args=args, expectedSources=expected))
                engine.work(job)
                status = plugin.call("kimodo_status", dict(id=job.name))
                self.assertEqual(status["state"], "done", status)
                self.assertEqual(status["timing"]["modelLoadMs"], 0.)
                self.assertEqual(status["rlink"]["sourceHashes"], expected)
                self.assertEqual({key: link.sha256(home/key) for key in original}, original)
                return status

            room = box(mode="inside", joint="body", boxMin=[-1.2, -.5, -1.2], boxMax=[1.2, 2.5, 1.2])
            edited = work(1, "motion_compose", clips=[dict(source=leave)], space=[room], unreal=False, blender=False)
            expected = dict(name="space_constraints", status="failed")
            self.assertIn(expected, edited["rlink"]["checks"])
            masters = plugin.call("kimodo_status", dict(id=edited["id"], scope="masters"))
            self.assertIn(expected, masters["rlink"]["checks"])
            item = masters["rlink"]["artifacts"][0]
            analysis = work(2, "motion_analyze", source=item["path"], space=[room])
            self.assertEqual(analysis["result"]["space"], item["space"])
            self.assertEqual(analysis["result"]["status"], "failed")
            shortlist = work(3, "motion_audition", motions=[leave, stay], space=[room])["result"]
            self.assertEqual(shortlist["eligibleCount"], 1)
            self.assertEqual(shortlist["recommendedIndex"], 2)
            self.assertEqual([c["checks"]["space"] for c in shortlist["candidates"]], ["passed", "failed"])
            # A valid open-ended constraint can lie wholly outside one candidate.
            # Continue checking the remaining clip instead of losing the shortlist.
            short = "inbox/short.npz"
            np.savez(home/short, local_rot_mats=r[:6], root_positions=p[:6])
            for i, key in enumerate(("space", "scene"), 4):
                probe = box(joint="pelvis", mode="avoid", startFrame=9, boxMin=[4.]*3, boxMax=[5.]*3)
                mixed = work(i, "motion_audition", motions=[short, stay], **{key: [probe]})["result"]
                self.assertEqual((mixed["recommendedIndex"], mixed["eligibleCount"]), (2, 1))
                self.assertEqual(mixed["candidates"][1]["status"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
