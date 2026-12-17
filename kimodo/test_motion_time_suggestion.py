"""Budget, evidence and replay checks for opt-in timing advice. No generative model."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import jsonschema
import numpy as np
from scipy.spatial.transform import Rotation

import engine
import motion_audition as audition
import motion_biomechanics as bio
import motion_hyperlink as link
import motion_quality as quality
import motion_time_suggestion as advice
import plugin
from test_motion_intent import clip


NAME = "inbox/approach.npz"


def request():
    return dict(motions=[NAME], groundMetres=0.,
                phases=[dict(startFrame=0, endFrame=60, intent="stop"),
                        dict(startFrame=60, endFrame=90, criteria=dict(framesMin=30))],
                suggestTimeMap=dict(startFrame=0, endFrame=90, maxRootOffsetMetres=.5))


def approach(size=22, yaw=0., onset=.12):
    """A synthetic deceleration and landing with a short settling motion."""
    sk, r, p = clip(joints=size, frames=90)
    keys = np.arange(len(p))
    t = keys/60.

    def smooth(x):
        x = np.clip(x, 0., 1.)
        return x*x*(3.-2.*x)

    speed = (1.8+4.2*(1.-smooth((keys-onset*60)/6.)))*(1.-smooth((keys-50)/9.))
    speed[57:] = 0.
    speed[57:61] = [.145, .14, .085, .05]
    p[:, 2] = np.cumsum(np.r_[0., speed[:-1]])/30.
    p[:, 1] = 1.+.04*np.sin(np.pi*t*6.)*(1.-smooth((t-.42)/.3))
    for limb, sign in (("leftThigh", 1.), ("rightThigh", -1.)):
        angle = sign*.34*np.sin(2*np.pi*t*4.5)*(1.-smooth((t-.03)/.255))
        r[:, bio._references(sk)[limb][0]] = Rotation.from_euler("x", angle[:, None]).as_matrix()
    turn = Rotation.from_euler("y", yaw, degrees=True)
    p = turn.apply(p)
    r[:, 0] = turn.as_matrix()
    feet, _ = quality.contact_tracks(quality.pose_tracks(r, p, sk, 30., 0.), sk)
    p[:, 1] -= feet[..., 1].min()-.008
    return r, p


class SuggestionAdmission(unittest.TestCase):
    def test_only_one_stop_on_one_30fps_source_can_be_authorized(self):
        self.assertTrue(link.capabilities()["capabilities"]["suggestTimeMap"])
        schema = plugin.TOOLS["motion_audition"]["inputSchema"]
        good = request()
        audition.validate(good)
        pinned = {NAME: "1"*64}
        advice.validate(good, pinned)
        jsonschema.validate(dict(good, expectedSources=pinned), schema)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(good, schema)
        with self.assertRaises(ValueError):
            advice.validate(good, {})
        with self.assertRaises(ValueError):
            advice.validate(dict(good, reference="inbox/ref.npz"), pinned)
        auth = good["suggestTimeMap"]
        first, second = good["phases"]
        for change in [
                dict(motions=[NAME, "inbox/other.npz"]), dict(sourceFps=24), dict(groundMetres=None),
                dict(phases=[]), dict(phases=[dict(first, intent="run"), second]),
                dict(phases=[first, dict(second, intent="stop")]), dict(suggestTimeMap={}),
                dict(suggestTimeMap=dict(auth, maxRootOffsetMetres=0.)), dict(suggestTimeMap=dict(auth, maxRootOffsetMetres=True)),
                dict(suggestTimeMap=dict(auth, maxRootOffsetMetres=1.01)), dict(suggestTimeMap=dict(auth, endFrame=241)),
                dict(suggestTimeMap=dict(auth, startFrame=1)), dict(suggestTimeMap=dict(auth, endFrame=60))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                audition.validate(dict(good, **change))

    def test_missing_and_ambiguous_support_are_not_grounded_evidence(self):
        from compose import skeleton
        sk = skeleton(22)
        data = quality.pose_tracks(*approach(), sk, 30., 0.)
        self.assertEqual(advice._anchor(data, sk, 0., 60), 57.5)
        self.assertIsNone(advice._anchor(data, sk, 2., 60))
        data["foot_contacts"][60:63] = False
        self.assertIsNone(advice._anchor(data, sk, 0., 60))
        data["foot_contacts"][:, 2:] = False
        self.assertIsNone(advice._anchor(data, sk, 0., 60))


class AdviceWorker(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.counter = 0
        for path in ("inbox", "jobs", "motions"):
            (self.home/path).mkdir()
        for module in (plugin, engine):
            self.enterContext(patch.object(module, "HOME", self.home))
        self.publish(*approach())

    def publish(self, r, p):
        np.savez(self.home/NAME, local_rot_mats=r, root_positions=p)
        self.sha = link.sha256(self.home/NAME)

    def work(self, args):
        self.counter += 1
        job = self.home/"jobs"/f"{self.counter:032x}"
        job.mkdir()
        expected = {name: link.sha256(self.home/name) for name in link.sources(args)}
        plugin.save(job/"request.json", dict(name="motion_audition", args=args, expectedSources=expected))
        with patch.object(quality, "pose_tracks", wraps=quality.pose_tracks) as fk, \
                patch.object(engine, "generate", side_effect=AssertionError("Unexpected model")):
            engine.work(job)
        state = plugin.call("kimodo_status", dict(id=job.name))
        self.assertEqual(state["state"], "done", state)
        self.assertEqual(state["timing"]["modelLoadMs"], 0)
        self.assertEqual(state["files"], [f"jobs/{job.name}/audition.json"])
        self.assertFalse((job/"motion.npz").exists())
        self.assertEqual(link.sha256(self.home/NAME), self.sha)
        self.assertEqual(state["result"], state["rlink"]["audition"])
        row = state["result"].get("timeMapSuggestion")
        self.assertEqual(fk.call_count, 1+int("reference" in args)+(row["trialCount"] if row else 0))
        return state["result"]

    def test_proposal_preserves_original_audition_and_requires_full_recheck(self):
        args = request()
        args["phases"][0]["criteria"] = dict(endSpeedMax=.55)
        plain = deepcopy(args)
        del plain["suggestTimeMap"]
        baseline = self.work(plain)
        result = self.work(args)
        cue = result.pop("timeMapSuggestion")
        self.assertEqual(result, baseline)
        self.assertEqual((result["status"], result["recommendedIndex"]), ("failed", None))
        self.assertEqual((cue["status"], cue["reason"], cue["trialStatus"]), ("proposed", "improved_stop", "passed"))
        self.assertTrue(cue["rechecked"] and cue["advisoryOnly"] and cue["reviewRequired"])
        self.assertEqual((cue["sourceSha256"], cue["phaseIndex"]), (self.sha, 1))
        self.assertEqual((cue["holdSourceFrame"], cue["holdFrames"]), (57.5, 6))
        self.assertEqual(cue["after"]["status"], "supported")
        self.assertLessEqual(cue["after"]["endSpeedMetresPerSecond"], .55)
        self.assertLessEqual(cue["maxRootOffsetMetres"], .5)
        self.assertLessEqual(cue["trialCount"], 6)
        for change in (dict(phaseIndex=2), dict(advisoryOnly=False), dict(sourceSha256="0"*64),
                       dict(trialCount=7), dict(rechecked=False), dict(timeMap=dict(cue["timeMap"], startFrame=1)),
                       dict(after=cue["before"]), dict(maxRootOffsetMetres=1.)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                advice.verify(args, result["candidates"][0], dict(cue, **change))

    def test_rechecks_original_path_on_both_global_and_local_constraints(self):
        _, p = approach()
        waypoint = dict(frame=48, x=0., z=float(p[48, 2]))
        route = dict(trajectoryXZ=dict(mode="keys", points=[waypoint], toleranceMetres=.001))
        for local in (True, False):
            args = request()
            (args["phases"][0] if local else args)["criteria"] = route
            result = self.work(args)
            self.assertEqual(result["status"], "passed")
            cue = result["timeMapSuggestion"]
            self.assertEqual((cue["status"], cue["reason"], cue["rechecked"]),
                             ("unavailable", "constraints_unmet", True))
            self.assertNotIn("timeMap", cue)

    def test_missing_phase_source_or_another_conflict_avoids_trials(self):
        for case, reason in (("other", "other_conflict"), ("missing", "window_outside_motion"),
                             ("short", "insufficient_room"), ("targets", "other_conflict"),
                             ("unsupported", "unsupported_source"), ("budget", "budget_exceeded")):
            args = request()
            r, p = approach()
            if case == "other":
                args["phases"][1]["intent"] = "run"
            if case == "missing":
                r, p = r[:89], p[:89]
            if case == "short":
                args["suggestTimeMap"]["endFrame"] = 62
            if case == "targets":
                args["targets"] = [dict(frame=120, joint="left-hand", position=[0., 0., 0.])]
            if case == "unsupported":
                _, r, p = clip(joints=34, frames=90)
            if case == "budget":
                _, r, p = clip(frames=601)
            self.publish(r, p)
            cue = self.work(args)["timeMapSuggestion"]
            self.assertEqual((cue["reason"], cue["trialCount"], cue["rechecked"]), (reason, 0, False), case)
            self.assertNotIn("timeMap", cue)

    def test_offset_limit_and_regressed_kinematics_give_no_mapping(self):
        args = request()
        args["suggestTimeMap"]["maxRootOffsetMetres"] = .005
        limited = self.work(args)["timeMapSuggestion"]
        self.assertEqual(limited["reason"], "offset_limit")
        self.publish(*approach(onset=.31))
        guarded = self.work(request())["timeMapSuggestion"]
        self.assertEqual(guarded["reason"], "guard_rejected")
        for cue in (limited, guarded):
            self.assertEqual(cue["status"], "unavailable")
            self.assertTrue(1 <= cue["trialCount"] <= 6)
            self.assertNotIn("timeMap", cue)

    def test_stationary_and_no_stop_clips_do_not_trigger_trials(self):
        for speed, cycles in ((0., 0), (1.5, 2), (4., 4)):
            _, r, p = clip(speed, cycles=cycles, frames=90)
            self.publish(r, p)
            cue = self.work(request())["timeMapSuggestion"]
            self.assertEqual((cue["reason"], cue["trialCount"]), ("insufficient_braking", 0))


if __name__ == "__main__":
    unittest.main()
