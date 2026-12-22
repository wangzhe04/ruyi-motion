"""Audit the five-action example, then verify three native cycles each for Idle, Walk and Run.

Use an intact local output of verify_motion_five.py. Only the new stage gets an editor grant.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from motion_hyperlink import checked_status
from motion_quality import contact_drift, contact_evidence, support_runs
from verify_editor_showcase import PYTHON, Session, digest, run
from verify_motion_five import (NAMES, bound, check_engine, deliver, master,
                                require, revision, save, snapshot)
from verify_motion_route import source_yaw
from verify_motion_selection import MASTER, direct

MODES = {"Idle": "inPlace", "Walk": "travel", "Run": "travel"}
FPS, LAPS = 30, 3
FEET = ("LeftFoot", "LeftToes", "RightFoot", "RightToes")
LOOP_OPTIONS = dict(searchFrames=6, blendFrames=10, repair=True, groundMetres=0., blender=True, unreal=False)
LIMITS = dict(rootGapMetres=.0001, footGapMetres=.0001, rootVelocityGapMetresPerSecond=.001,
              rotationGapDegrees=.05, angularVelocityGapDegreesPerSecond=.05, maxRootTrajectoryErrorMetres=.0001,
              positionRepeatErrorMetres=.0001, rotationRepeatErrorDegrees=.001)
SPEED, HEIGHT = .15, .03


def read(path):
    return json.loads(direct(path).read_text("utf8"))


def audit(source):
    """Bind published names, saved traces, selected masters and the original stage."""
    source = direct(source, directory=True)
    report = read(source / "Godot" / "verification.json")
    delivery = read(source / "staged-proof.json")
    review = read(source / "Godot" / "review.json")
    require(review["names"] == list(NAMES) and review["fps"] == FPS and
            digest(direct(source / "Godot" / "Actions.tscn")) == delivery["final"]["sha256"] == review["sha256"]
            and all(report[k] == v for k, v in delivery["proof"].items()), "Mismatched showcase or readback")
    tracks = report["nativeTracks"]
    result, jobs = {}, {}
    for name, item, clip in zip(NAMES, delivery["masters"], review["clips"], strict=True):
        match = MASTER.fullmatch(item["path"])
        require(match and not match[2] and name == clip["name"], "Invalid action order or master path")
        job = direct(source / "stage" / "studio" / "jobs" / match[1], directory=True)
        status = checked_status(job, read(job / "status.json"))
        require(status["state"] == "done", "Original delivery receipt changed")
        actual = master(status)
        require(all(item[k] == actual[k] for k in ("path", "sha256", "frames")) and
                actual["sha256"] == report["updatedMasters"][name] == clip["sourceDigest"] and
                actual["fps"] == FPS and actual["frames"] == clip["frames"], "Stale or swapped source")
        operation = status["rlink"]["operation"]
        changed = report["originalMasters"][name] != item["sha256"]
        require(changed == (tracks["before"][name]["sha256"] != tracks["after"][name]["sha256"]) ==
                (operation == "motion_loop") == (name == "Walk"), "Unexpected edit to the first delivery")
        require(operation in ("motion_loop", "motion_compose") and not status["result"]["seams"],
                "Expected one independent source per action")
        result[name] = dict(operation=operation, before=tracks["before"][name], after=tracks["after"][name],
                            originalSha256=report["originalMasters"][name], sha256=item["sha256"])
        if name in MODES:
            jobs[name] = (job, status)
    return result, jobs


def copy_job(job, status, studio):
    target = studio / "jobs" / job.name
    target.mkdir(parents=True)
    allowed = {"motion.npz", "edit.json", "skeleton.json", "full.blend", "source.fbx"}
    if f"jobs/{job.name}/view.json" in status["files"]:
        allowed.add("view.json")
    require(set(status["files"]) == {"jobs/" + job.name + "/" + name for name in allowed},
            "Expected the validated five-action master with its native export companions")
    for name in sorted(allowed | {"status.json", "delivery.json"}):
        shutil.copyfile(direct(job / name), target / name)
    require(checked_status(target, read(target / "status.json")) == status, "Source job changed on copy")


def produce(source, root, godot):
    initial, jobs = audit(source)
    stage, clips = root / "stage", root / "Clips"
    game = stage / "game"
    root.mkdir(parents=True)
    game.mkdir(parents=True)
    clips.mkdir()
    save(root / "original.json", initial)
    for pattern in ("*.py", "*.gd", "models.json"):
        for path in BASE.glob(pattern):
            shutil.copyfile(path, stage / path.name)
    for job, status in jobs.values():
        copy_job(job, status, stage / "studio")
    character = direct(source / "Godot" / "Walker.tscn")
    staged = direct(source / "stage" / "game" / "Walker.tscn")
    require(digest(staged) == digest(character), "Character differs from its native source")
    protected = snapshot([character, staged] + [job / "motion.npz" for job, _ in jobs.values()])
    shutil.copyfile(character, game / "Walker.tscn")
    shutil.copyfile(character, clips / "Walker.tscn")
    marker = game / "project.godot"
    marker.write_text('config_version=5\n[application]\nconfig/name="Ruyi Cycles"\n', "utf8")
    run([*PYTHON, stage / "motion_editor.py", "grant", "show", "godot", marker, "--editor", godot,
         "--character", "res://Walker.tscn", "--trust-and-write"], stage)
    session = Session(stage)
    rows = {}
    try:
        for name, mode in MODES.items():
            _, previous = jobs[name]
            if name == "Walk":
                loop = previous
            else:
                loop = session.operation("motion_loop", **bound(master(previous)), **LOOP_OPTIONS,
                                         loopMode=mode, rootMotion=mode)
            item = master(loop)
            closure = loop["result"]["loop"]
            require(closure["terminalClosureKey"] and closure["periodFrames"] == item["frames"]-1 and
                    closure["after"]["mode"] == mode, f"{name} period is not explicitly closed")
            analysis = session.operation("motion_analyze", **bound(item), loopMode=mode, groundMetres=0.)["result"]
            task = deliver(session, item)
            report = task["rlink"]["editor"]
            require(digest(game / "Walker.tscn") == protected[character][0], "Imported character changed")
            asset = direct(game / "RuyiMotion" / (report["asset"] + ".tscn"))
            shutil.copyfile(asset, clips / (name + ".tscn"))
            require(digest(clips / (name + ".tscn")) == report["sha256"], "Animation changed during export")
            rows[name] = dict(mode=mode, source=item["path"], sha256=item["sha256"],
                              reused=name == "Walk", nativeSha256=report["sha256"], closure=closure,
                              readback=analysis["loop"], contact=analysis["metrics"]["contactEvidence"],
                              targetRig=report["targetRig"])
            save(root / "initial.json", rows)
            print(name, rows[name]["readback"], rows[name]["contact"], flush=True)
    finally:
        session.close()
    require(snapshot(protected) == protected and audit(source)[0] == initial, "Original review changed")
    return rows


def corrected(root, godot, rows):
    """Use a second grant and project. Reuse the exact three exported masters."""
    stage, clips = root / "cycle-stage", root / "Verified"
    game = stage / "game"
    game.mkdir(parents=True)
    clips.mkdir()
    baseline = snapshot((root / "Clips").glob("*.tscn"))
    for pattern in ("*.py", "*.gd", "models.json"):
        for path in BASE.glob(pattern):
            shutil.copyfile(path, stage / path.name)
    character = root / "Clips" / "Walker.tscn"
    shutil.copyfile(character, game / "Walker.tscn")
    shutil.copyfile(character, clips / "Walker.tscn")
    marker = game / "project.godot"
    marker.write_text('config_version=5\n[application]\nconfig/name="Ruyi Cycle Verification"\n', "utf8")
    run([*PYTHON, stage / "motion_editor.py", "grant", "closed", "godot", marker, "--editor", godot,
         "--character", "res://Walker.tscn", "--cycle-closure", "--trust-and-write"], stage)
    session = Session(stage)
    output, evidence = {}, {}
    try:
        for name, row in rows.items():
            job = (root / "stage" / "studio" / row["source"]).parent
            task = checked_status(job, read(job / "status.json"))
            require(task["state"] == "done" and master(task)["sha256"] == row["sha256"], "Loop changed")
            copy_job(job, task, stage / "studio")
            created = deliver(session, master(task), "closed")
            report = created["rlink"]["editor"]
            rig = report["targetRig"]
            require(row["targetRig"]["profile"] != rig["profile"], "Cycle profile was not distinct")
            native = game / "RuyiMotion" / (report["asset"] + ".tscn")
            frozen = snapshot((game / "RuyiMotion").glob("*.tscn"))
            retry = session.operation("motion_editor_import", project="closed",
                                      expectedRevision=revision(session, "closed"), verifyOnlyId=created["id"],
                                      **bound(master(task)))["rlink"]["editor"]
            require(retry["reloaded"] and retry["targetRig"] == rig and retry["sha256"] == report["sha256"] and
                    snapshot((game / "RuyiMotion").glob("*.tscn")) == frozen, "Read-only verification changed a clip")
            shutil.copyfile(native, clips / (name + ".tscn"))
            require(digest(clips / (name + ".tscn")) == report["sha256"], "Reloaded animation changed on copy")
            output[name] = dict(row, targetRig=rig, nativeSha256=report["sha256"])
            evidence[name] = dict(frames=master(task)["frames"], targetRig=rig)
            save(root / "cycle-evidence.json", evidence)
            print(name, rig["cycleClosure"], flush=True)
    finally:
        session.close()
    require(baseline == snapshot(baseline), "Second authorization changed the original native assets")
    save(root / "corrected.json", output)
    return output


def master_data(root, row):
    match = MASTER.fullmatch(row["source"])
    require(match and not match[2], "Expected a standalone loop master")
    path = direct(root / "stage" / "studio" / row["source"])
    require(digest(path) == row["sha256"], "Modified loop master")
    p = row["closure"]["periodFrames"]
    with np.load(path, allow_pickle=False) as source:
        roots = source["root_positions"].astype(float)
        labels = source["foot_contacts"]
    require(roots.shape == (p+1, 3) and np.isfinite(roots).all() and
            labels.shape in ((p+1, 4), (p+1, 6)) and np.isfinite(labels).all(), "Invalid loop data")
    mask = labels > .5
    if mask.shape[1] == 6:
        mask = mask[:, [0, 1, 3, 4]]
    require(np.array_equal(mask[0], mask[-1]), "Contact mismatch across the terminal key")
    return roots-roots[0], mask[:-1], source_yaw(direct(path.with_name("skeleton.json")))


def supporting(mask, phase):
    # Four velocity intervals spanning the join, two on each side.
    return np.flatnonzero(mask[(phase + np.arange(-2, 2)) % len(mask)].all(axis=0))


def start_phase(mask):
    if len(supporting(mask, 0)) or contact_evidence(mask, "master")["status"] != "estimated":
        return 0
    runs = [(a, b) for _, a, b in support_runs(mask) if b-a >= 4]
    if not runs:
        return 0
    a, b = max(runs, key=lambda window: window[1]-window[0])
    return (a+b)//2


def capture(root, editor, rows, folder, label):
    """Re-open the three scenes in a clean project. Godot never runs inside the source example."""
    spec, data = {}, {}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        game = Path(tmp)
        (game / "project.godot").write_text('config_version=5\n[application]\nconfig/name="Ruyi Cycles"\n', "utf8")
        character = direct(root / folder / "Walker.tscn")
        require(digest(character) == digest(root / "Clips" / "Walker.tscn"), "Changed cycle character")
        shutil.copyfile(character, game / "Walker.tscn")
        for name, mode in MODES.items():
            row = rows[name]
            data[name] = master_data(root, row)
            mask = data[name][1]
            spec[name] = dict(period=len(mask), mode=mode, phase=start_phase(mask), nativeSha256=row["nativeSha256"])
            shutil.copyfile(direct(root / folder / (name + ".tscn")), game / (name + ".tscn"))
        save(game / "cycles.json", spec)
        check_engine(editor, game, ["--script", BASE / "test_motion_cycles.gd"], "Native three-lap trace")
        report = read(game / "trace.json")
        shutil.copyfile(game / "trace.json", root / (label + ".json"))
    return report, data


def peak(values):
    return float(np.linalg.norm(values, axis=-1).max())


def relative(a, b):
    return Rotation.from_quat(a.reshape(-1, 4)).inv() * Rotation.from_quat(b.reshape(-1, 4))


def angles(a, b):
    return np.degrees(relative(a, b).magnitude()).reshape(a.shape[:-1])


def native_points(trace):
    points = np.asarray([sample["points"] for sample in trace["samples"]])
    q = np.asarray([sample["rotations"] for sample in trace["samples"]])
    n = LAPS*trace["period"] + 3
    require(points.shape == (n, 5, 3) and q.shape == (n, 21, 4) and np.isfinite(points).all()
            and np.isfinite(q).all() and np.max(np.abs(np.linalg.norm(q, axis=2)-1)) < .0001,
            "Incomplete or invalid native trace")
    return points, q


def geometry(trace, data, row):
    roots, mask, yaw = data
    p = len(mask)
    require(p == trace["period"] and len(trace["terminal"]) == LAPS, "Wrong native playback interval")
    points, q = native_points(trace)
    terminal = np.array([pose["points"] for pose in trace["terminal"]])
    final_q = np.array([pose["rotations"] for pose in trace["terminal"]])
    joins = np.arange(1, LAPS+1)*p
    steps = np.diff(points[:, 0], axis=0)*FPS
    angular = relative(q[:-1], q[1:]).as_rotvec().reshape(len(q)-1, 21, 3)
    times = np.arange(len(points))
    raw = roots[times % p] + (times // p)[:, None]*roots[-1]
    expected = Rotation.from_euler("y", trace["targetYaw"]-yaw).apply(raw)*row["targetRig"]["scale"]
    delta = np.asarray(trace["delta"])
    measured = dict(rootGapMetres=peak(points[joins, 0]-terminal[:, 0]),
                    footGapMetres=peak(points[joins, 1:]-terminal[:, 1:]),
                    rootVelocityGapMetresPerSecond=peak(steps[joins]-steps[joins-1]),
                    rotationGapDegrees=float(angles(q[joins], final_q).max()),
                    angularVelocityGapDegreesPerSecond=float(np.degrees(peak(angular[joins]-angular[joins-1]))*FPS),
                    maxRootTrajectoryErrorMetres=peak(points[:, 0]-points[0, 0]-expected),
                    positionRepeatErrorMetres=peak(points[p:]-points[:-p]-delta),
                    rotationRepeatErrorDegrees=float(angles(q[p:], q[:-p]).max()))
    failed = [key for key, limit in LIMITS.items() if not 0 <= measured[key] <= limit]
    if not (peak(delta) >= .1 if row["mode"] == "travel" else peak(delta) <= .0001):
        failed.append("travel")
    reset = peak(terminal[0, 0]-trace["naive"]["points"][0])
    return dict(status="failed" if failed else "passed", failed=failed, measurements=measured,
                periodFrames=p, displayedFrames=p*LAPS, joinFrames=joins.tolist(), travelVectorMetres=delta.tolist(),
                resetWithoutAccumulationMetres=reset)


def contact_data(points, rest):
    # Independent velocity/height estimate relative to this fixture's calibrated rest landmarks.
    speed = np.linalg.norm(np.diff(points[:, 1:], axis=0), axis=2)*FPS
    height = np.abs(points[:-1, 1:, 1] - rest[None, 1:, 1])
    return speed, height, (speed < SPEED) & (height <= HEIGHT)


def join_support(points, mask, phase, rest):
    channels = supporting(mask, phase)
    if not len(channels) or contact_evidence(mask, "master")["status"] != "estimated":
        return dict(phase=phase, status="inconclusive", channels=[])
    speed, height, native = contact_data(points, rest)
    joins = np.arange(1, LAPS+1)*len(mask)
    indices = (joins[:, None] + np.arange(-2, 2)).ravel()
    selected = np.ix_(indices, channels)
    return dict(phase=phase, status="supported" if native[selected].all() else "failed",
                channels=[FEET[i] for i in channels], checkedIntervals=len(indices),
                peakStepMetres=float(speed[selected].max())/FPS, peakHeightErrorMetres=float(height[selected].max()))


def contacts(trace, mask):
    p = len(mask)
    rest = np.asarray(trace["rest"])
    points = native_points(trace)[0]
    native = contact_data(points, rest)[2]
    n = p*LAPS
    labels = np.tile(mask, (LAPS, 1))
    shared = labels & native[:n]
    result = dict(master=contact_evidence(mask, "master"), native=contact_evidence(native[:p], "native"),
                  shared=contact_evidence(shared[:p], "shared"), defaultJoin=join_support(points, mask, 0, rest),
                  driftDuringSourceSupport=contact_drift(points[:n, 1:], labels, 0) or None)
    phase = start_phase(mask)
    require(phase == trace["phase"], "The phase must be selected from the source alone")
    if phase:
        shifted = np.asarray(trace["shifted"])
        ends = np.asarray(trace["phaseTerminal"])
        require(shifted.shape == points.shape and ends.shape == (LAPS, 5, 3), "Missing phase playback")
        frames = np.arange(len(points))+phase
        reference = points[frames % p] + (frames // p)[:, None, None]*np.asarray(trace["delta"])
        probe = join_support(shifted, mask, phase, rest)
        probe["repeatErrorMetres"] = peak(shifted-reference)
        probe["resetErrorMetres"] = peak(shifted[np.arange(1, LAPS+1)*p]-ends)
        if not (probe["repeatErrorMetres"] <= LIMITS["positionRepeatErrorMetres"]
                and probe["resetErrorMetres"] <= LIMITS["footGapMetres"]):
            probe["status"] = "failed"
        result["phaseJoin"] = probe
    return result


def difference(initial, updated, proof):
    """Measure actual native edits across all three laps, independently of the editor report."""
    before, a = native_points(initial)
    after, b = native_points(updated)
    p = initial["period"]
    require(p == updated["period"] and initial["tracks"] == updated["tracks"], "Changed native track layout")
    errors = angles(a, b)
    changed = np.argwhere(errors > 1e-6)
    tracks = sorted(set(initial["tracks"][j] for _, j in changed))
    keys = sorted(set(int(i % p) for i, _ in changed))
    applied = proof["status"] == "applied"
    require(set(tracks) <= {"Spine", "Spine2", "Chest", "Neck", "Neck2", "Head"}
            and len(tracks) == proof["adjustedTracks"] and bool(tracks) == applied
            and set(keys) <= {1, p-1} and errors.max() <= .01 and peak(after-before) <= .000001,
            "Unexpected native changes outside the bounded cycle correction")
    return dict(changedTracks=tracks, changedKeyFrames=keys, maxRotationChangeDegrees=float(errors.max()),
                maxRootOrFootChangeMetres=peak(after-before))


def finish(source, root, editors, rows, updated):
    original = read(root / "original.json")
    require(audit(source)[0] == original, "Five-action example changed")
    receipt = dict(schema="ruyi.motion.three-cycles.v1", fps=FPS, laps=LAPS, limits=LIMITS,
                   contactLimits=dict(speedMetresPerSecond=SPEED, restHeightMetres=HEIGHT, intervalsPerJoin=4),
                   original=original, loops={}, engines=[])
    for name, row in rows.items():
        closed = updated[name]
        require(row["sha256"] == closed["sha256"] and row["closure"] == closed["closure"] and
                row["mode"] == MODES[name] == row["readback"]["mode"], "Cycle comparison used different masters")
        require(row["readback"]["contactMismatchChannels"] == 0 and
                all(row["readback"][k] <= v for k, v in LIMITS.items() if k in row["readback"]),
                "Loop master failed independent boundary checks")
        receipt["loops"][name] = dict(mode=row["mode"], masterSha256=row["sha256"], reused=row["reused"],
                                      selection=row["closure"]["search"], sourceReadback=row["readback"],
                                      initialSha256=row["nativeSha256"], correctedSha256=closed["nativeSha256"],
                                      cycleClosure=closed["targetRig"]["cycleClosure"])
    for index, editor in enumerate(editors):
        first, data = capture(root, editor, rows, "Clips", f"initial-native-{index}")
        summary = dict(version=first["Idle"]["engine"], initial={}, corrected={}, changes={}, contacts={})
        receipt["engines"].append(summary)
        for name in MODES:
            summary["initial"][name] = geometry(first[name], data[name], rows[name])
        save(root / "receipt.json", receipt)
        second, data = capture(root, editor, updated, "Verified", f"corrected-native-{index}")
        for name in MODES:
            require(second[name]["engine"] == first[name]["engine"] == summary["version"], "Changed engine")
            summary["corrected"][name] = geometry(second[name], data[name], updated[name])
            summary["contacts"][name] = contacts(second[name], data[name][1])
            proof = receipt["loops"][name]["cycleClosure"]
            summary["changes"][name] = difference(first[name], second[name], proof)
        save(root / "receipt.json", receipt)
    failures, no_support = [], []
    for engine in receipt["engines"]:
        for name, check in engine["corrected"].items():
            evidence = engine["contacts"][name]
            status = evidence.get("phaseJoin", evidence["defaultJoin"])["status"]
            if check["failed"] or status == "failed":
                failures.append(name)
            if status == "inconclusive":
                no_support.append(name)
    receipt.update(failed=sorted(set(failures)), inconclusiveContact=sorted(set(no_support)))
    save(root / "receipt.json", receipt)
    require(not failures, "Native cycle check failed. See receipt.json")
    require(audit(source)[0] == original, "Original example changed during readback")
    print("Geometry passed. Inconclusive contact:", receipt["inconclusiveContact"], flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--showcase", type=Path, required=True, help="Trusted, intact output of verify_motion_five")
    parser.add_argument("--editor", type=Path, action="append", required=True, help="Godot 4. Repeat to compare builds")
    parser.add_argument("--output", type=Path, required=True, help="New directory for local projects and receipts")
    args = parser.parse_args()
    source = direct(args.showcase, directory=True)
    editors = [direct(path) for path in args.editor]
    root = args.output.absolute()
    if (root.exists() or root.resolve() != root or root.anchor.startswith(("//", "\\\\"))
            or any(":" in part for part in root.parts[1:]) or root.is_relative_to(BASE) or root.is_relative_to(source)):
        parser.error("Use a new local output directory outside the engine and source")
    rows = produce(source, root, editors[0])
    updated = corrected(root, editors[0], rows)
    finish(source, root, editors, rows, updated)


if __name__ == "__main__":
    main()
