"""Native comparison of a generated clip, a timeMap result and an optional shared-height review.

For a trusted local Motion studio and the original test_motion_editor_character fixture only.
Never grant access to a live project or change any existing export or registration.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from engine import arrays
import motion_editor_rig as character
from motion_editor_comparison import Comparison
from motion_hyperlink import checked_status
from motion_time_map import curve
from verify_editor_showcase import digest
from verify_motion_five import check_engine, master, require, save, snapshot
from verify_motion_patch import FPS, NAMES, produce, rotation_delta
from verify_motion_selection import MASTER, SCHEMA, SHA256, Selection, direct, unique

TRIAL = "Adjusted"
MAX_REFERENCE_SHIFT = .001
CONTACT_HEIGHT, CONTACT_SPEED = .03, .15


def read(path):
    return json.loads(direct(path).read_text("utf8"), object_pairs_hook=unique)


def height_plan(original, patched, rig, fixed):
    """Restore the original median before float32 conversion. Only the stable, upright fixture is supported."""
    left, right = [row["targetRig"] for row in (original, patched)]
    require(left["profile"] == right["profile"] == rig["profile"] and rig["metresPerUnit"] == 1.
            and left["rootMotion"] == right["rootMotion"] == "travel" and not rig.get("footLock")
            and not rig.get("cycleClosure") and min(left["supportFrames"], right["supportFrames"]) >= 1
            and left["scale"] == right["scale"] and np.allclose(character.playback_axes(rig)["up"], [0, 1, 0])
            and all(unit == 1. for unit in rig["scales"]), "Unsupported or mismatched ground reference")
    shift = left["heightOffsetMetres"]-right["heightOffsetMetres"]
    require(abs(shift) <= MAX_REFERENCE_SHIFT, "Shared reference differs by more than 1 mm")
    unedited = np.array(original["origin"], float)
    edited = np.array(patched["origin"], float)
    require(unedited.shape == edited.shape == (len(fixed), 3) and np.isfinite(unedited).all()
            and np.isfinite(edited).all(), "Invalid origin tracks")
    adjusted = edited.copy()
    adjusted[:, 1] += shift
    require(np.allclose(unedited[fixed], adjusted[fixed], atol=1.e-10, rtol=0.),
            "Reference is not a constant vertical shift at pinned keys")
    adjusted[fixed] = unedited[fixed]
    return dict(origin=adjusted.tolist(), original=original["origin"], patched=patched["origin"])


def exported(root, row):
    path = row["master"]["path"]
    match = MASTER.fullmatch(path)
    require(match and not match[2], "Expected a local export")
    studio = root / "stage" / "studio"
    job = studio / "jobs" / match[1]
    task = checked_status(job, read(job / "status.json"))
    require(task["state"] == "done" and master(task) == row["master"] and
            "jobs/"+match[1]+"/skeleton.json" in task["files"], "Changed export")
    return arrays(direct(studio / path)), read(job / "skeleton.json")


def populate(game, project, hashes):
    (game / "project.godot").write_text('config_version=5\n[application]\nconfig/name="Timing review"\n', "utf8")
    for name, expected in hashes.items():
        dest = game / (name+".tscn")
        shutil.copyfile(direct(project / dest.name), dest)
        require(digest(dest) == expected, "Changed native resource")


def reference(root, rows, editor, hashes, fixed):
    """Re-probe and reconstruct both imports independently, without loading any grant."""
    project = root / "Godot"
    with tempfile.TemporaryDirectory(dir=root) as folder:
        game = Path(folder)
        populate(game, project, hashes)
        for name in ("motion_editor_rig.gd", "test_motion_retime_reference.gd"):
            shutil.copyfile(BASE / name, game / name)
        script = ["--script", "res://test_motion_retime_reference.gd"]
        check_engine(editor, game, script, "Probed retiming fixture")
        rig = character.profile(game / "project.godot", "res://Walker.tscn", read(game / "probe.json"), {}, "travel")
        actual, comparisons = [], {}
        for name in NAMES:
            data, sk = exported(root, rows[name])
            result = character.retarget(data, sk, rig, [])
            info = rows[name]["report"]["targetRig"]
            require(all(info[k] == result["targetRig"][k] for k in ("scale", "profile", "rootMotion", "supportFrames"))
                    and abs(info["heightOffsetMetres"]-result["targetRig"]["heightOffsetMetres"]) < 1.e-10,
                    "Reconstructed rig differs from verified import")
            actual.append(result)
            comparisons[name] = Comparison(data, sk, rig, result)
        plan = height_plan(*actual, rig, fixed)
        comparisons[TRIAL] = Comparison(data, sk, rig, dict(actual[1], origin=plan["origin"]))
        save(game / "reference.json", dict(plan, sha256=hashes))
        check_engine(editor, game, script, "Saved separate ground reference review")
        candidate = direct(game / "Adjusted.tscn")
        return rig, comparisons, candidate.read_bytes()


def capture(editor, root, spec, hashes, candidate=None):
    with tempfile.TemporaryDirectory(dir=root) as folder:
        game = Path(folder)
        populate(game, root / "Godot", hashes)
        if candidate is not None:
            path = game / "Adjusted.tscn"
            path.write_bytes(candidate)
            hashes = dict(hashes, Adjusted=digest(path))
        for name in ("test_motion_patch.gd", "test_motion_retime.gd"):
            shutil.copyfile(BASE / name, game / name)
        save(game / "patch.json", dict(spec, sha256=hashes, details=True))
        check_engine(editor, game, ["--script", "res://test_motion_retime.gd"], "Native patch trace")
        return read(game / "trace.json")


def runs(mask):
    boundary = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return np.column_stack([np.flatnonzero(boundary == 1), np.flatnonzero(boundary == -1)]).tolist()


def receipt(studio, job_id, operation):
    require(re.fullmatch("[0-9a-f]{32}", job_id), "Use a local job id")
    job = direct(studio / "jobs" / job_id, directory=True)
    direct(job / "delivery.json")
    task = checked_status(job, read(job / "status.json"), masters=operation == "kimodo_generate")
    require(task["state"] == "done" and task["rlink"]["operation"] == operation, "Changed or incorrect delivery")
    return task


def lineage(studio, path, source, expected, disposition):
    match = MASTER.fullmatch(path)
    require(match and not match[2], "Use an independent full-length timeMap delivery")
    task = receipt(studio, match[1], "motion_compose")
    link = task["rlink"]
    item = master(task)
    settings = link["settings"]
    report = task["result"]["timeMap"]
    require(item["path"] == path and item["fps"] == FPS and not task["result"]["seams"]
            and link["sources"] == [source] and link["sourceHashes"] == {source: expected}
            and report["status"] == disposition and report["schema"] == "ruyi.motion.time-map.v1"
            and report["startFrame"] == settings["timeMap"]["startFrame"]
            and report["endFrame"] == settings["timeMap"]["endFrame"],
            "Time map belongs to a different source or disposition")
    return item, settings["timeMap"], report


def select(root, studio, source, timed, reverted=None, audition=None):
    original = MASTER.fullmatch(source)
    require(original and original[2], "Use a generated candidate")
    task = receipt(studio, original[1], "kimodo_generate")
    matches = [a for a in task["rlink"]["artifacts"] if a["path"] == source and a["role"] == "master"]
    require(len(matches) == 1 and matches[0]["candidate"] == int(original[2]), "Missing source candidate")
    expected = matches[0]["sha256"]
    item, spec, applied = lineage(studio, timed, source, expected, "applied")
    rows = [matches[0], item]
    labels = list(NAMES)
    report = dict(timeMap=spec, guard=applied)
    if reverted:
        backup, other, rejected = lineage(studio, reverted, source, expected, "reverted")
        rows.append(backup)
        labels.append("Reverted")
        report.update(revertedTimeMap=other, revertedGuard=rejected)
    require(all((a["fps"], a["joints"], a["frames"]) == (FPS, item["joints"], item["frames"]) for a in rows),
            "Unexpected change to frame rate, skeleton or duration")
    if audition:
        study = receipt(studio, audition, "motion_audition")
        link, result = study["rlink"], study["result"]
        require(link["sources"] == [r["path"] for r in rows]
                and link["sourceHashes"] == {r["path"]: r["sha256"] for r in rows},
                "Audition does not compare these sources in order")
        candidates = sorted(result["candidates"], key=lambda c: c["index"])
        require([(c["index"], c["sha256"]) for c in candidates] ==
                [(i, row["sha256"]) for i, row in enumerate(rows, 1)], "Mismatched audition candidate")
        report["audition"] = dict(recommendedIndex=result["recommendedIndex"], reviewRequired=result["reviewRequired"],
                                  phases={name: c["phases"] for name, c in zip(labels, candidates)})
    root.mkdir(parents=True)
    path = root / "selection.json"
    save(path, dict(schema=SCHEMA, actions=[dict(name=name, path=row["path"], sha256=row["sha256"])
                                          for name, row in zip(labels, rows)]))
    selection = Selection(path, studio, tuple(labels))
    return selection, report


def differences(before, after):
    require(before.shape == after.shape and before.dtype == after.dtype and np.isfinite(before).all()
            and np.isfinite(after).all(), "Missing or invalid motion channel")
    a, b = [np.ascontiguousarray(x).view(np.uint8).reshape(len(x), -1) for x in (before, after)]
    return (a != b).any(axis=1)


def source_review(data, q):
    """Check signed-zero-sensitive protected frames, independent SO(3) interpolation and actual rollback."""
    original, timed = data[:2]
    fixed = q == np.arange(len(q))
    report = {}
    for name in ("local_rot_mats", "root_positions", "global_rot_mats", "posed_joints"):
        left, right = original[name], timed[name]
        changed = differences(left, right)
        require(len(left) == len(q) and not changed[fixed].any(), "Changed original keys in "+name)
        report[name] = dict(changedFrames=int(changed.sum()), changedWindows=runs(changed))
        if len(data) == 3:
            require(not differences(left, data[2][name]).any(), "Rollback changed "+name)
            report[name]["rollbackEqual"] = True
    low, high = np.floor(q).astype(int), np.ceil(q).astype(int)
    weight = (q-low)[:, None]
    p = original["root_positions"].astype(float)
    expected = p[low]+(p[high]-p[low])*weight
    require(np.array_equal(expected.astype(timed["root_positions"].dtype), timed["root_positions"]),
            "Root trajectory does not follow the time map")
    r = original["local_rot_mats"].astype(float)
    relative = np.swapaxes(r[low], -1, -2) @ r[high]
    axis = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(len(q), -1, 3)
    expected = r[low] @ Rotation.from_rotvec((axis*weight[:, None]).reshape(-1, 3)).as_matrix().reshape(r.shape)
    require(np.allclose(expected, timed["local_rot_mats"], atol=1.e-6, rtol=0.),
            "Rotations do not follow the time map")
    for name in sorted((original.keys() | timed.keys()) - report.keys()):
        a, b = original.get(name), timed.get(name)
        report[name] = dict(auxiliary=True, sourceShape=list(a.shape) if a is not None else None,
                            outputShape=list(b.shape) if b is not None else None)
        if a is not None and b is not None and a.shape == b.shape and a.dtype == b.dtype:
            report[name]["changedOnPinnedFrames"] = int(differences(a, b)[fixed].sum())
    return report


def foot_data(scene, n):
    rest = scene["footMesh"]["rest"]
    rows = scene["footMesh"]["samples"]
    count = [rest[k]["vertices"] for k in ("LeftFoot", "RightFoot")]
    neutral = np.array([rest[k]["lowestY"] for k in ("LeftFoot", "RightFoot")])
    y = np.array([[foot["lowestY"] for foot in row] for row in rows])
    speed = np.array([[foot["speed"] for foot in row] for row in rows[:-1]])
    require(min(count) > 0 and y.shape == (n, 2) and speed.shape == (n-1, 2) and np.isfinite(y).all()
            and np.isfinite(speed).all() and (speed >= 0).all() and np.isfinite(neutral).all(),
            "Missing foot vertex evidence")
    near = np.abs(y) <= CONTACT_HEIGHT
    return y, speed, near[:-1] & near[1:] & (speed < CONTACT_SPEED), neutral, count


def window(scene, xyz, start, end):
    hips = xyz[start:end, scene["names"].index("Hips")]
    distances = np.linalg.norm(np.diff(hips[:, [0, 2]], axis=0), axis=1)
    y, speed, support, rest, count = foot_data(scene, len(xyz))
    values, pairing = y[start:end], support[start:end-1]
    frame, side = np.unravel_index(values.argmin(), values.shape)
    span = np.linspace(0., len(distances), 6)
    means = np.diff(np.interp(span, np.arange(len(hips)), np.r_[0., np.cumsum(distances)]))*5*FPS/len(distances)
    return dict(startFrame=start, endFrame=end, elapsedIntervals=end-start-1, verticesPerFoot=count,
                horizontalPathMetres=float(distances.sum()), peakHorizontalSpeed=float(distances.max()*FPS),
                startSpeed=float(means[0]), endSpeed=float(means[-1]),
                brakingFraction=float(np.clip(1-means[-1]/means[0], 0., 1.)) if means[0] > 1.e-6 else None,
                peakPoseExcursionMetres=float(np.linalg.norm(xyz[start:end]-xyz[start], axis=-1).max()),
                anySupportIntervals=int(pairing.any(axis=1).sum()), bothSupportIntervals=int(pairing.all(axis=1).sum()),
                neutralLowestY=rest.tolist(), minimumY=values.min(axis=0).tolist(),
                minimumRelativeToRest=(values-rest).min(axis=0).tolist(), lowestFrame=int(start+frame),
                lowestFoot=("left", "right")[side], maxPenetrationMetres=float(max(0., -values.min())),
                peakLowestVertexSpeed=speed[start:end-1].max(axis=0).tolist())


def native_channels(original, scene, fixed, *, root_shift):
    require(original["names"] == scene["names"] and len(set(scene["names"])) == 21
            and original["channels"].keys() == scene["channels"].keys() == set(scene["names"]) | {"RootPosition"},
            "Inconsistent character tracks")
    result = {}
    for name, left in original["channels"].items():
        right = scene["channels"][name]
        a, b = left["frameHashes"], right["frameHashes"]
        require(len(a) == len(b) == len(fixed) and left["interpolation"] == right["interpolation"]
                and all(SHA256.fullmatch(h) for h in a+b), "Missing native key or interpolation evidence")
        changed = np.array(a) != np.array(b)
        if name != "RootPosition" or not root_shift:
            require(not changed[fixed].any(), "Edited a pinned key in "+name)
        result[name] = dict(changedFrames=int(changed.sum()), changedWindows=runs(changed),
                            changedOnPinnedFrames=int(changed[fixed].sum()))
    p, q = [np.array(clip["rootPositions"], float) for clip in (original, scene)]
    require(p.shape == q.shape == (len(fixed), 3) and np.isfinite(q).all()
            and np.array_equal(p[fixed][:, [0, 2]], q[fixed][:, [0, 2]])
            and np.max(np.abs((q[fixed, 1]-p[fixed, 1])-root_shift)) < 1.e-6,
            "Unexpected native displacement outside the time map")
    return result


def audit_playback(trace, rig, comparisons, report, q):
    spec = report["timeMap"]
    a, b, n = spec["startFrame"], spec["endFrame"], len(q)
    unchanged = q == np.arange(n)
    holds = [(l, r+1) for l, r in runs(np.diff(q) == 0)]
    phases = report.get("audition", {}).get("phases", {}).get("Original", [])
    windows = {"complete": (0, n), "timeMap": (a, b)}
    moved = np.flatnonzero(~unchanged)
    if moved[-1] > moved[0]:
        windows["changedSpan"] = (int(moved[0]), int(moved[-1])+1)
    for phase in phases:
        if phase.get("intent", {}).get("activity") == "stop":
            windows["stop"] = (phase["startFrame"], phase["endFrame"])
    stats = {}
    original = trace["Original"]
    for name in (*NAMES, *([TRIAL] if TRIAL in trace else [])):
        scene = trace[name]
        xyz = np.asarray([x["points"] for x in scene["samples"]])
        local = np.asarray([x["rotations"] for x in scene["samples"]])
        require(xyz.shape == (n, 22, 3) and local.shape == (n, 21, 4) and np.isfinite(xyz).all()
                and np.isfinite(local).all() and abs(np.linalg.norm(local, axis=-1)-1).max() < .0001,
                "Invalid native sample")
        stats[name] = {k: window(scene, xyz, l, r) for k, (l, r) in windows.items()}
        stats[name]["heldIntervals"] = [window(scene, xyz, l, r) for l, r in holds]
        if comparisons:
            comparison = comparisons[name]
            ids = [scene["names"].index(rig["names"][j]) for j in comparison.bones]
            stats[name]["comparison"] = comparison.report(xyz[:, ids])
        if name == "Original":
            original_xyz, original_local = xyz, local
            continue
        is_trial = name == TRIAL
        shift = 0. if is_trial else report["independentHeightShiftMetres"]
        stats[name]["channels"] = native_channels(original, scene, unchanged, root_shift=shift)
        if is_trial:
            applied = trace["Patched"]
            require(applied["rootWithoutY"] == scene["rootWithoutY"] and
                    all(scene["channels"][joint] == applied["channels"][joint] for joint in scene["names"]),
                    "Height review changed non-vertical data")
            require(np.max(np.abs(np.array(scene["rootPositions"])[:, 1]-np.array(applied["rootPositions"])[:, 1]
                                  + report["independentHeightShiftMetres"])) < 1.e-6,
                    "Height review was not a constant adjustment")
        delta = xyz-original_xyz
        angles = rotation_delta(original_local, local)
        require(angles[unchanged].max() < .0001
                and np.linalg.norm(delta[unchanged]-[0., shift, 0.], axis=-1).max() < .000002,
                "Protected native pose changed beyond the measured constant ground offset")
        for l, r in holds:
            require(np.linalg.norm(xyz[l:r]-xyz[l], axis=-1).max() < .00001
                    and rotation_delta(local[l:r], np.broadcast_to(local[l], local[l:r].shape)).max() < .001,
                    "Held source sample moved at native playback")
        if b < n:
            wrist = scene["names"].index("RightHand")
            root = scene["names"].index("Hips")
            stats[name]["tail"] = dict(startFrame=b, frames=n-b, rotationDegrees=float(angles[b:].max()),
                                       maxPositionMetres=float(np.linalg.norm(delta[b:], axis=-1).max()),
                                       wristRelativeToRootMetres=float(np.linalg.norm(
                                           delta[b:, wrist]-delta[b:, root], axis=-1).max()))
    result = dict(version=trace["engine"], clips=stats)
    if TRIAL in stats:
        baseline, adjusted = stats["Patched"], stats[TRIAL]
        result["heightReview"] = dict(
            deltaPenetrationFromDefaultMetres=adjusted["complete"]["maxPenetrationMetres"]-
            baseline["complete"]["maxPenetrationMetres"],
            deltaPenetrationFromOriginalMetres=adjusted["complete"]["maxPenetrationMetres"]-
            stats["Original"]["complete"]["maxPenetrationMetres"],
            calibratedSupportP95Metres=adjusted["comparison"]["supportHeightP95Metres"],
            defaultSupportP95Metres=baseline["comparison"]["supportHeightP95Metres"])
    return result


def finish(root, selection, report, editors, rows, compare_height):
    selection.check()
    n = selection.evidence["actions"][0]["frames"]
    q, held, summary = curve(report["timeMap"], n)
    require(all(report["guard"][key] == value for key, value in summary.items()), "Time-map evidence differs")
    hashes = {k: rows[k]["report"]["sha256"] for k in NAMES}
    hashes["Walker"] = digest(direct(root / "Godot" / "Walker.tscn"))
    staged = root / "stage" / "studio" / "inbox"
    sources = []
    for item in selection.evidence["actions"]:
        path = direct(staged / (item["name"]+".npz"))
        require(item["sha256"] == digest(path), "Staged source differs")
        sources.append(arrays(path))
    frozen = snapshot([root / "Godot" / (name+".tscn") for name in hashes])
    left, right = [rows[k]["report"]["targetRig"] for k in NAMES]
    report.update(schema="ruyi.motion.time-review.v1", selection=selection.evidence, fps=FPS, frames=n,
                  sha256=hashes, source=source_review(sources, q), engines=[],
                  contactLimits=dict(maxSpeedMetresPerSecond=CONTACT_SPEED, maxAbsLowestY=CONTACT_HEIGHT),
                  independentHeightShiftMetres=right["heightOffsetMetres"]-left["heightOffsetMetres"],
                  originalHeightMetres=left["heightOffsetMetres"], mappedHeightMetres=right["heightOffsetMetres"])
    fixed = q == np.arange(n)
    rig, comparisons, candidate = (reference(root, rows, editors[0], hashes, fixed)
                                   if compare_height else (None, None, None))
    if candidate is not None:
        report.update(sha256=dict(hashes, Adjusted=hashlib.sha256(candidate).hexdigest()),
                      heightReference="Original", sharedHeightLimitMetres=MAX_REFERENCE_SHIFT)
    for i, editor in enumerate(editors):
        data = capture(editor, root, dict(report["timeMap"], frames=n), hashes, candidate)
        save(root / f"native-{i}.json", data)
        stats = audit_playback(data, rig, comparisons, report, q)
        report["engines"].append(stats)
        print(stats["version"], "hold intervals", sum(v["elapsedIntervals"] for v in
              stats["clips"]["Patched"]["heldIntervals"]), "held keys", int(held.sum()), flush=True)
    selection.check()
    require(snapshot(frozen) == frozen, "Base scene changed")
    if candidate is not None:
        with (root / "Godot" / "Adjusted.tscn").open("xb") as output:
            output.write(candidate)
    save(root / "receipt.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Trusted local Motion studio")
    parser.add_argument("--source", required=True, help="Original generated jobs/<id>/<candidate>/motion.npz")
    parser.add_argument("--timed", required=True, help="Accepted jobs/<id>/motion.npz")
    parser.add_argument("--reverted", help="Optional rejected timeMap jobs/<id>/motion.npz to check rollback")
    parser.add_argument("--audition", help="Optional matching audition job id with phase checks")
    parser.add_argument("--compare-height", action="store_true", help="Also test the original character height baseline")
    parser.add_argument("--editor", type=Path, action="append", required=True, help="Godot executable, repeatable")
    parser.add_argument("--output", type=Path, required=True, help="New local directory")
    args = parser.parse_args()
    studio = direct(args.source_root, directory=True)
    editors = [direct(p) for p in args.editor]
    root = args.output.absolute()
    if (root.exists() or root.resolve() != root or ".." in root.parts or root.anchor.startswith(("//", "\\\\"))
            or any(":" in p for p in root.parts[1:]) or root.is_relative_to(BASE) or root.is_relative_to(studio)):
        parser.error("Use a new local output directory outside the engine and source")
    selection, report = select(root, studio, args.source, args.timed, args.reverted, args.audition)
    rows = produce(root, selection, dict(frames=selection.evidence["actions"][0]["frames"]), editors[0])
    finish(root, selection, report, editors, rows, args.compare_height)


if __name__ == "__main__":
    main()
