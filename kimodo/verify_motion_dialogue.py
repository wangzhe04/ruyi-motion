"""Reproduce one hand-authored SOMA 77 dialogue edit in an isolated, fresh directory.

Use the Motion interpreter with --source <270-frame original.npz> --output <new directory>.
The source is bound by SHA-256. The chosen pose windows, stance and hand timing are
specific to this performance. No prompt, actor profile or model weights are needed.
"""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import compose
import motion_edit
import motion_footprint
import motion_intent
import motion_quality as quality
from motion_time_map import sample
from runtime_payload import RUNTIME
from verify_editor_showcase import Session, digest
from verify_motion_five import require, save

SOURCE = "6228c5c540cbce762834fa2aa9f9e3088c0f3385e9ee20ef70e4cfcd2052b965"
FRAMES = np.arange(270)
CUES = (45, 99, 144)
# Output frame -> source frame. All three tracks cover the full, uncut shot.
LOWER = [(0, 0), (38, 38), (45, 45), (51, 48), (58, 51), (65, 54), (73, 58), (81, 62),
         (89, 65), (94, 66), (269, 66)]
ARM = [(0, 0), (40, 40), (45, 45), (92, 65), (105, 71), (114, 76), (125, 82), (133, 85), (140, 86), (269, 86)]
SETTLE = [(0, 249), (85, 249), (130, 253), (208, 263), (269, 269)]


def read(path):
    with np.load(path, allow_pickle=False) as item:
        return item["local_rot_mats"].astype(float), item["root_positions"].astype(float)


def time_curve(keys):
    return PchipInterpolator(*np.array(keys, dtype=float).T)(FRAMES)


def ease(a, b):
    t = np.clip((FRAMES-a)/(b-a), 0., 1.)
    return t**3*(10.+t*(6.*t-15.))


def blend(a, b, weight):
    if a.ndim in (3, 4):
        return compose.mix(a, b, weight.reshape((len(weight),)+(1,)*(a.ndim-2)))
    return a+(b-a)*weight[:, None]


def held(pose):
    return np.repeat(pose[None], len(FRAMES), axis=0)


def soften(rotations, sigma):
    # Filter rotation vectors relative to an anchor, preserving valid rotations.
    anchor = held(rotations[0])
    vectors = smooth(compose.rotation_delta(anchor, rotations), sigma, axis=0)
    return anchor @ Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(anchor.shape)


def foot_goals(rig, sk, q):
    """Reuse the first swing, preparing a stable staggered stance at each end."""
    feet, _ = quality.contact_tracks(rig, sk)
    rest = sk.neutral_joints.numpy().astype(float)
    joint = sk.bone_order_names.index
    world = rig["global_rot_mats"]
    right = joint("RightFoot")
    path = feet[:, 2]
    initial = np.median(path[:36], axis=0) - [0., 0., .105]
    target = np.array([.7*initial[0], path[70, 1], .57])
    track = np.stack([np.interp(q, FRAMES, s) for s in path.T], axis=-1)
    fraction = np.clip((track[:, 2]-path[52, 2])/(path[65, 2]-path[52, 2]), 0., 1.)
    fraction = smooth(fraction, .7)
    active = ease(50, 60)*(1.-ease(82, 92))
    anchor = blend(held(initial), held(target), fraction)
    anchor[:, 0] += (track[:, 0]-(path[52, 0]+fraction*(path[65, 0]-path[52, 0])))*active
    anchor[:, 1] += (track[:, 1]-path[52, 1]*(1.-fraction)-path[65, 1]*fraction)*active
    anchor = blend(held(initial), anchor, ease(50, 60))
    anchor = blend(anchor, held(target), ease(82, 92))
    orientation = sample(world, rig["root_positions"], q)[0][:, right]
    goal = blend(held(world[22, right]), orientation, ease(48, 60))
    goal = soften(blend(goal, held(world[70, right]), ease(82, 92)), .9)
    toe = goal @ (rest[joint("RightToeBase")]-rest[right])
    anchor[:, 1] += np.maximum(.014-(anchor[:, 1]+toe[:, 1]), 0.)
    anchor = smooth(anchor, .85, axis=0)
    # Keep the toe anchored as the heel rises. Settle before the next line.
    anchor = blend(anchor[0]+toe[0]-toe, anchor, ease(57, 64))
    anchor = blend(anchor, held(anchor[-1]), ease(82, 88))
    goal = blend(goal, held(goal[-1]), ease(82, 88))
    # Restore toe clearance during the heel roll. The last 3 mm of early
    # lift came from measuring the demonstration character's shoe in Godot.
    anchor[:, 1] += .003*ease(59, 64)*(1.-ease(65, 70))
    anchor[:, 1] += (.008*ease(54, 63)+.021*ease(63, 70))*(1.-ease(69, 81))
    left = np.median(feet[:36, 0], axis=0) + [0., 0., .105]
    return {"Left": (held(left), held(world[22, joint("LeftFoot")])), "Right": (anchor, goal)}


def solve(r, p, sk, goals, rest_pose):
    """Lower the pelvis only as needed for both IK targets to remain reachable."""
    rest = sk.neutral_joints.numpy().astype(float)
    joint = sk.bone_order_names.index
    rig = quality.pose_tracks(r, p, sk, 30.)
    caps = []
    for side, (target, orientation) in goals.items():
        hip, knee, ankle = [joint(side+k) for k in ("Leg", "Shin", "Foot")]
        r[:, ankle] = rig["global_rot_mats"][:, knee].transpose(0, 2, 1) @ orientation
        r[:, joint(side+"ToeBase")] = rest_pose[joint(side+"ToeBase")]
        pos = rig["posed_joints"][:, hip]
        length = np.linalg.norm(rest[knee]-rest[hip])+np.linalg.norm(rest[ankle]-rest[knee])
        horizontal = np.sum((target[:, [0, 2]]-pos[:, [0, 2]])**2, axis=1)
        cap = target[:, 1]+np.sqrt(np.maximum((length-.004)**2-horizontal, 1.e-8))+(p[:, 1]-pos[:, 1])
        caps.append(cap)
    top = np.min(caps, axis=0)
    y = -np.logaddexp(-p[:, 1]*180., -top*180.)/180.
    p[:, 1] = np.minimum(smooth(y, 1.25), top)
    rig = quality.pose_tracks(r, p, sk, 30.)
    for side, (target, _) in goals.items():
        delta = target-rig["posed_joints"][:, joint(side+"Foot")]
        clamped = motion_edit.solve_limb(r, rig, sk, side.lower()+"-foot", delta)
        require(not clamped.any(), "Unreachable "+side+" ankle")
    toe = joint("RightToeBase")
    goal = goals["Right"][1]
    counter = goal.transpose(0, 2, 1) @ (goal[0] @ rest_pose[toe])
    r[:, toe] = blend(r[:, toe], counter, ease(46, 55)*(1.-ease(66, 80)))


def revise(src, sk, destination):
    r, p = read(src)
    q = time_curve(LOWER)
    u, v = sample(r, p, q)
    late, tail = sample(r, p, time_curve(SETTLE))
    # Use the original closing double support for the resting posture and small sway.
    end = held(np.array([.02, 1., .32]))
    end += (tail-tail[0])*[.35, .45, .10]
    v = smooth(blend(v, end, ease(77, 101)), 1., axis=0)
    # Preserve the head performance. Fade out gait-related spine and left arm sway.
    for ids, weight in [(slice(0, 4), .25), (slice(4, 11), 1.), (slice(11, 39), .05)]:
        overlay = blend(late[:, ids], soften(r[:, ids], 2.5), np.full(len(r), weight))
        u[:, ids] = blend(u[:, ids], overlay, ease(87, 143))
    arm = slice(39, 67)
    u[:, arm] = blend(sample(r[:, arm], p, time_curve(ARM))[0], late[:, arm], ease(128, 163))
    solve(u, v, sk, foot_goals(quality.pose_tracks(r, p, sk, 30.), sk, q), r[24])
    u[:, 39:43] = blend(u[:, 39:43], soften(u[:, 39:43], 2.), ease(0, 5)*(1.-ease(133, 158)))
    motion = compose.complete_motion_dict(compose.torch.tensor(u, dtype=compose.torch.float32),
                                          compose.torch.tensor(v, dtype=compose.torch.float32), sk, 30.)
    compose.save_kimodo_npz(str(destination), motion)


def diagnostics(path, sk):
    """Independent FK checks on the serialized clip, including every frame outside the step."""
    r, p = read(path)
    data = quality.pose_tracks(r, p, sk, 30., 0.)
    feet, mask = quality.contact_tracks(data, sk)
    double = mask[:, :2].any(axis=1) & mask[:, 2:].any(axis=1)
    spans = [[a, b] for _, a, b in quality.support_runs(double[:, None])]
    contact = quality.evidence(data, sk, ground=0.)
    angular = np.linalg.norm(compose.rotation_delta(r[:-1], r[1:]), axis=2)*30.*180./np.pi
    joints = {}
    for name, group in (("rightShoulder", slice(39, 41)), ("rightElbow", slice(41, 42)),
                        ("rightWrist", slice(42, 43)), ("legs", slice(67, 77))):
        speeds = angular[:, group].max(axis=1)
        joints[name] = dict(peak=float(speeds.max()), boundary=[float(speeds[i-1]) for i in CUES])
    axis = quality.heading_tracks(data, sk)[0]
    centers = feet.reshape(270, 2, 2, 3).mean(axis=2)[..., [0, 2]]
    left, right = [sk.bone_order_names.index(k+"Shin") for k in ("Left", "Right")]
    knees = data["posed_joints"][:, [left, right]][..., [0, 2]]
    return dict(sha256=digest(path), events=motion_intent.step_events(data, sk), bothSupported=spans,
                footClearance=motion_footprint.measure(data, sk, ground=0.),
                rootTravelMetres=float(np.linalg.norm((p[-1]-p[0])[[0, 2]])), rootRiseMetres=float(p[-1, 1]-p[0, 1]),
                leftFootDriftMetres=float(np.linalg.norm(feet[:, :2]-feet[0, :2], axis=-1).max()),
                rightToeLiftMetres=float(feet[60:86, 3, 1].max()-feet[0, 3, 1]),
                minFootWidthMetres=float(((centers[:, 1]-centers[:, 0])*axis).sum(axis=1).min()),
                minKneeWidthMetres=float(((knees[:, 1]-knees[:, 0])*axis).sum(axis=1).min()),
                localDegreesPerSecond=joints, **{k: contact[k] for k in
                    ("maxRootStepMetres", "maxRootAcceleration", "maxPenetrationMetres", "maxContactDriftMetres")})


def guard(before, after):
    require(before["footClearance"]["maxPenetrationMetres"] > 0.
            and after["footClearance"]["maxPenetrationMetres"] == 0., "Check independent toe ends")
    require(before["events"]["steps"] == 15 and after["events"]["stepFrames"] == [86]
            and after["events"]["steps"] == 1 and after["bothSupported"] == [[0, 64], [86, 270]]
            and after["leftFootDriftMetres"] < .00001 and after["rightToeLiftMetres"] > .03
            and min(after["minKneeWidthMetres"], after["minFootWidthMetres"]) > 0., "Foot evidence differs")
    for metric in ("maxRootStepMetres", "maxRootAcceleration", "maxPenetrationMetres", "maxContactDriftMetres"):
        require(after[metric] <= before[metric], "Regression in "+metric)
    for key, old in before["localDegreesPerSecond"].items():
        new = after["localDegreesPerSecond"][key]
        require(new["peak"] <= old["peak"] and max(new["boundary"]) <= max(old["boundary"]),
                "Rotation speed regression in "+key)


def plan(activity):
    return [dict(startFrame=0, endFrame=45, gesture="stop-hand", hand="right", criteria=dict(framesMin=45)),
            dict(startFrame=45, endFrame=99, intent=activity, criteria=dict(stepsMin=1, stepsMax=1)),
            dict(startFrame=99, endFrame=144, gesture="lower-hand", hand="right", criteria=dict(framesMin=45)),
            dict(startFrame=144, endFrame=270, gesture="look-up", criteria=dict(framesMin=126))]


def verify(source, output):
    require(digest(source) == SOURCE, "This hand-authored proof requires the original 270-frame dialogue master")
    output.mkdir(parents=True, exist_ok=False)
    stage = output/"stage"
    inbox = stage/"studio"/"inbox"
    inbox.mkdir(parents=True)
    for filename in (*RUNTIME, "models.json"):
        if filename.endswith((".py", ".gd", ".json")):
            (stage/filename).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/filename, stage/filename)
    original, selected = inbox/"original.npz", inbox/"selected.npz"
    shutil.copyfile(source, original)
    require(digest(original) == SOURCE, "Source changed during copy")
    sk = compose.skeleton(77)
    revise(original, sk, selected)
    before, after = diagnostics(original, sk), diagnostics(selected, sk)
    guard(before, after)
    summary = dict(before=before, after=after, fps=30, boundaryFrames=list(CUES), handAuthored=True,
                   timeCurves=dict(lower=LOWER, rightArm=ARM, settle=SETTLE), jobs={})
    hashes = {"inbox/"+p.name: digest(p) for p in (original, selected)}
    legacy = dict(motions=list(hashes), expectedSources=hashes, criteria=dict(framesMin=270, framesMax=270),
                  phases=plan("walk"), biomechanics=dict(activity="general", style="neutral"))
    strict = dict(legacy, phases=plan("step"), groundMetres=0.,
                  criteria=dict(legacy["criteria"], stepsMin=1, stepsMax=1, maxSixPointPenetrationMetres=0.))
    server = Session(stage)

    def run(label, request, tool="motion_audition"):
        state = server.operation(tool, **request)
        save(output/(label+".json"), dict(request=request, status=state))
        require(state["timing"]["modelLoadMs"] == state["timing"]["gpuQueueMs"] == 0
                and state["rlink"]["sourceHashes"] == request["expectedSources"], "Invalid CPU source receipt")
        summary["jobs"][label] = state["id"]
        if tool == "motion_compose":
            return next(r for r in state["rlink"]["artifacts"] if r["role"] == "master")
        result = state["rlink"]["audition"]
        require(result == state["result"] and result["reviewRequired"]
                and result["recommendedIndex"] == len(request["motions"]), "Unexpected audition recommendation")
        return sorted(result["candidates"], key=lambda row: row["index"])

    try:
        caps = server.tool("kimodo_info")["rlink"]["capabilities"]
        require(caps["singleStepIntent"] and caps["phaseGestures"] and caps["footClearance"],
                "Dialogue evidence unavailable")
        old, draft = run("legacy", legacy)
        require(old["status"] == "failed" and old["phases"][1]["metrics"]["steps"] == 3
                and old["phaseGestureStatus"] == "conflict" and draft["phaseIntentStatus"] == "weak",
                "Unexpected continuous-walk evidence")
        bad, good = run("strict", strict)
        require(bad["metrics"]["footClearance"] == before["footClearance"]
                and good["metrics"]["footClearance"] == after["footClearance"], "Unexpected foot clearance")
        require(bad["metrics"]["steps"] == 15 and bad["status"] == "failed"
                and good["status"] == "passed" and good["phaseIntentStatus"] == good["phaseGestureStatus"] == "supported"
                and good["metrics"]["steps"] == 1 and good["phases"][1]["metrics"]["stepFrames"] == [86],
                "Unexpected shot or phase evidence")
        cue = good["phases"][1]["intent"]
        signals = cue["signals"]
        require((signals["stepFoot"], signals["takeoffFrame"], signals["landingFrame"]) == ("right", 64, 86),
                "Wrong side or step window")
        name = "inbox/selected.npz"
        master = run("compose", dict(clips=[dict(source=name)], expectedFrames=270, groundMetres=0.,
                                     expectedSources={name: hashes[name]}, blender=False, unreal=False), "motion_compose")
        require(master["sha256"] == hashes[name] and digest(stage/"studio"/master["path"]) == hashes[name],
                "Re-export changed the master")
        final, = run("review", dict(strict, motions=[master["path"]], expectedSources={master["path"]: hashes[name]}))
        require(final["phases"] == good["phases"] and final["status"] == good["status"]
                and final["metrics"] == good["metrics"], "Re-export changed review evidence")
        summary.update(master=master["path"], cue=cue, status=final["status"], reviewRequired=True)
    finally:
        server.close()
    require(digest(source) == digest(original) == SOURCE and digest(selected) == after["sha256"], "Input changed")
    save(output/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.source.resolve(strict=True), args.output.resolve())
