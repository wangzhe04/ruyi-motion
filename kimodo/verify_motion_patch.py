"""Trace one generated right-arm replacement to two native imports of the same disposable Godot character."""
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
from engine import arrays
from motion_hyperlink import checked_status
from verify_editor_showcase import PYTHON, Session, digest, run
from verify_motion_five import bound, check_engine, deliver, master, require, revision, save, snapshot
from verify_motion_selection import MASTER, SCHEMA, SHA256, Selection, direct, unique

NAMES = ("Original", "Patched")
ARM = ("RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand")
FPS, LATE = 30, 240


def candidate(studio, path):
    match = MASTER.fullmatch(path)
    require(match and match[2], "Use a numbered jobs/<id>/<candidate>/motion.npz")
    job = direct(studio / "jobs" / match[1], directory=True)
    direct(job / "delivery.json")
    status = json.loads(direct(job / "status.json").read_text("utf8"), object_pairs_hook=unique)
    receipt = checked_status(job, status, masters=True)
    require(receipt["state"] == "done" and receipt.get("scope") == "masters"
            and receipt["rlink"]["operation"] == "kimodo_generate", "Missing or changed generation receipt")
    link = receipt["rlink"]
    items = [x for x in link["artifacts"] if x["path"] == path]
    require(len(items) == 1 and items[0]["candidate"] == int(match[2]), "Candidate differs from the receipt")
    require(link.get("replaceRange") == status["result"].get("replaceRange"), "Patch evidence changed")
    return items[0], link


def check_span(source, patch, link, late):
    spec = link.get("replaceRange")
    require(isinstance(spec, dict) and spec.get("bodyPart") == "right-arm" and spec.get("source") == source["path"]
            and link["sources"] == [source["path"]] and link["sourceHashes"] == {source["path"]: source["sha256"]}
            and patch["sha256"] != source["sha256"], "Expected a distinct patch of the exact original SHA-256")
    n = source["frames"]
    a, b, blend, strength = spec["startFrame"], spec["endFrame"], spec.get("blendFrames", 6), spec.get("strength", 1.)
    require(all(type(v) is int for v in (n, a, b, blend)) and 0 <= a < b <= n and 2 <= blend <= (b-a)//2
            and type(strength) in (int, float) and .01 <= strength <= 1 and spec["generatedFrames"] == b-a
            and spec["preservedFrames"] == n-(b-a) and source["fps"] == FPS
            and all(source[k] == patch[k] for k in ("frames", "fps", "joints", "skeleton"))
            and (not late or b-2 >= LATE), "Invalid right-arm patch window, duration, skeleton or late-frame request")
    return dict(bodyPart="right-arm", startFrame=a, endFrame=b, strength=strength, blendFrames=blend, frames=n)


def select(studio, source, patch, root, late=False):
    left, original = candidate(studio, source)
    right, changed = candidate(studio, patch)
    spec = check_span(left, right, changed, late)
    root.mkdir(parents=True)
    manifest = root / "selection.json"
    save(manifest, dict(schema=SCHEMA, actions=[
        dict(name=name, path=item["path"], sha256=item["sha256"]) for name, item in zip(NAMES, (left, right))]))
    selection = Selection(manifest, studio, NAMES)
    require([a["originDigest"] for a in selection.evidence["actions"]] ==
            [original["originDigest"], changed["originDigest"]], "Delivery changed during candidate selection")
    return selection, spec


def produce(root, selection, spec, godot):
    stage, release = root / "stage", root / "Godot"
    game = stage / "game"
    game.mkdir(parents=True)
    release.mkdir()
    inputs, _ = selection.stage(stage)
    for pattern in ("*.py", "*.gd", "models.json"):
        for path in BASE.glob(pattern):
            shutil.copyfile(path, stage / path.name)
    marker = game / "project.godot"
    marker.write_text('config_version=5\n[application]\nconfig/name="Ruyi Arm Review"\n', "utf8")
    run([godot, "--headless", "--path", game, "--script", stage / "test_motion_editor_character.gd"], game)
    run([*PYTHON, stage / "motion_editor.py", "grant", "show", "godot", marker,
         "--editor", godot, "--character", "res://Walker.tscn", "--trust-and-write"], stage)
    for filename in ("Walker.tscn", "project.godot"):
        shutil.copyfile(game / filename, release / filename)
    native = game / "RuyiMotion"
    protected = snapshot([marker, game / "Walker.tscn", *(stage / "studio" / path for path in inputs)])
    session = Session(stage)
    rows = {}
    try:
        for name in NAMES:
            path = "inbox/" + name + ".npz"
            exported = session.operation("motion_compose", clips=[dict(source=path)],
                                         expectedSources={path: inputs[path]}, blender=True, unreal=False)
            item = master(exported)
            require(exported["rlink"]["sourceHashes"] == {path: inputs[path]} and item["frames"] == spec["frames"]
                    and item["fps"] == FPS and not exported["result"]["seams"], "Unexpected export")
            original = arrays(stage / "studio" / path)
            saved = arrays(stage / "studio" / item["path"])
            for channel in ("local_rot_mats", "root_positions"):
                require(np.array_equal(original[channel], saved[channel]), "Export changed " + channel)
            task = deliver(session, item)
            info = task["rlink"]["editor"]
            scene = native / (info["asset"] + ".tscn")
            require(digest(scene) == info["sha256"] and snapshot(protected) == protected,
                    "Import touched the source, target or original asset")
            protected.update(snapshot([scene, stage / "studio" / item["path"]]))
            shutil.copyfile(scene, release / (name + ".tscn"))
            rows[name] = dict(master=item, report=info, importId=task["id"])
        prior = rows["Original"]
        require(prior["report"]["targetRig"]["profile"] == rows["Patched"]["report"]["targetRig"]["profile"],
                "Different character profiles")
        rollback = session.operation("motion_editor_import", project="show", expectedRevision=revision(session),
                                     verifyOnlyId=prior["importId"], **bound(prior["master"]))["rlink"]["editor"]
        require(snapshot(protected) == protected and rollback["asset"] == prior["report"]["asset"]
                and rollback["reloaded"] and rollback["sha256"] == prior["report"]["sha256"]
                and rollback["targetRig"] == prior["report"]["targetRig"] and len(list(native.glob("*.tscn"))) == 2,
                "Failed to recover the original animation without rewriting")
    finally:
        session.close()
    selection.check()
    save(root / "staged-proof.json", rows)
    return rows


def capture(root, editor, spec, rows, index):
    """Re-open exactly the three exported scenes in a project with no prior Godot cache."""
    project = root / "Godot"
    hashes = {name: rows[name]["report"]["sha256"] for name in NAMES}
    require(digest(project / "Walker.tscn") == digest(root / "stage" / "game" / "Walker.tscn"),
            "Character changed before native playback")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        game = Path(tmp)
        for filename in ("project.godot", "Walker.tscn", "Original.tscn", "Patched.tscn"):
            shutil.copyfile(direct(project / filename), game / filename)
        save(game / "patch.json", dict(spec, sha256=hashes))
        check_engine(editor, game, ["--script", BASE / "test_motion_patch.gd"], "Native patch trace")
        output = direct(game / "trace.json")
        shutil.copyfile(output, root / f"native-{index}.json")
        return json.loads(output.read_text("utf8"))


def subtree(names, parents):
    # Independently walk the ancestry rather than trusting the replacement mask.
    anchor = names.index("right_collar" if "right_collar" in names else "RightShoulder")
    def belongs(j):
        for _ in names:
            if j == anchor:
                return True
            if j < 0:
                return False
            j = parents[j]
        raise ValueError("Invalid arm hierarchy")
    return np.array([belongs(j) for j in range(len(names))])


def channel_changes(old, new, masks, spec):
    n, a, b = spec["frames"], spec["startFrame"], spec["endFrame"]
    require(old.keys() == new.keys() and {"local_rot_mats", "root_positions"} <= old.keys(),
            "Source channel layout changed")
    result = {}
    for key, left in old.items():
        right = new[key]
        require(left.shape == right.shape and left.dtype == right.dtype and len(left) == n
                and np.isfinite(left).all() and np.isfinite(right).all(), "Changed or invalid channel: " + key)
        joint = key in ("local_rot_mats", "global_rot_mats", "posed_joints", "posed_joints_norootpos")
        width = left.shape[1] if joint else 1
        before, after = [np.ascontiguousarray(x).view(np.uint8).reshape(n, width, -1) for x in (left, right)]
        changed = (before != after).any(axis=-1)
        allowed = masks[width] if joint else np.zeros(1, bool)
        require(not (changed[:a].any() or changed[b:].any() or changed[:, ~allowed].any()),
                "Protected bytes changed in " + key)
        anchors = [a, b-1]
        boundary = float(np.abs(left[anchors].astype(float)-right[anchors].astype(float)).max())
        if key == "local_rot_mats":
            require(changed.any() and not changed[anchors].any(), "Missing edit or changed rotation anchors")
        frames = np.flatnonzero(changed.any(axis=-1))
        result[key] = dict(protectedBytesEqual=True, anchorsEqual=not changed[anchors].any().item(),
                           firstInnerKeyEqual=not bool(changed[a+1].any()),
                           lastInnerKeyEqual=not bool(changed[b-2].any()),
                           maxAnchorComponentDelta=boundary, changedFrames=len(frames),
                           changedWindow=[int(frames[0]), int(frames[-1])+1] if len(frames) else None,
                           changedJointIndices=np.flatnonzero(changed.any(axis=0)).tolist())
    return result


def rotation_delta(a, b):
    step = Rotation.from_quat(a.reshape(-1, 4)).inv() * Rotation.from_quat(b.reshape(-1, 4))
    return np.degrees(step.magnitude()).reshape(a.shape[:-1])


def peak_angle(delta, names):
    i, j = map(int, np.unravel_index(delta.argmax(), delta.shape))
    return dict(frame=i, joint=names[j], degrees=float(delta[i, j]))


def displacement(a, b):
    distances = np.linalg.norm(a-b, axis=-1)
    f = int(distances.argmax())
    return dict(frame=f, metres=float(distances[f]), beforeXYZ=a[f].tolist(), afterXYZ=b[f].tolist())


def window_peaks(q, wrist, spec):
    """Report the largest speed and frame-to-frame velocity change across the whole edit and its seams."""
    start = max(0, spec["startFrame"]-1)
    end = min(len(q), spec["endFrame"]+1)
    rotations = q[start:end]
    relative = (Rotation.from_quat(rotations[:-1].reshape(-1, 4)).inv()
                * Rotation.from_quat(rotations[1:].reshape(-1, 4)))
    omega = np.degrees(relative.as_rotvec()).reshape(len(rotations)-1, -1, 3)*FPS
    linear = np.diff(wrist[start:end], axis=0)*FPS
    report = dict(startFrame=start, endFrame=end)
    for name, values, unit in (("armAngular", omega, "DegreesPerSecond"), ("wrist", linear, "MetresPerSecond")):
        for suffix, samples, frames in (("Speed", values, 2), ("VelocityGap", np.diff(values, axis=0), 3)):
            size = np.linalg.norm(samples, axis=-1).reshape(len(samples), -1).max(axis=1)
            i = int(size.argmax())
            report[name+suffix+unit] = float(size[i])
            report[name+suffix+"Frames"] = [start+i, start+i+frames]
    return report


def compact_indices(names):
    """SOMA 30 retains only thumb and middle endpoints below each wrist, omitting head and toe ends."""
    indices = [i for i, name in enumerate(names)
               if name != "HeadEnd" and not name.endswith("ToeEnd")
               and ("Hand" not in name or name.endswith(("Hand", "HandThumbEnd", "HandMiddleEnd")))]
    require(len(names) == 77 and len(indices) == 30, "Unknown compact SOMA channel layout")
    return indices


def source_check(root, spec, rows):
    # The two validated exports already carry the rig definition. Loading the model
    # runtime and torch again only to identify arm channels would retain unnecessary RAM.
    studio = root / "stage" / "studio"
    skeletons, inputs = [], []
    for name in NAMES:
        item = rows[name]["master"]
        match = MASTER.fullmatch(item["path"])
        require(match and not match[2], "Expected a verified export")
        job = direct(studio / "jobs" / match[1], directory=True)
        checked = checked_status(job, json.loads(direct(job / "status.json").read_text("utf8")))
        path = "inbox/" + name + ".npz"
        staged = direct(studio / path)
        require(checked["state"] == "done" and master(checked) == item
                and item["path"].removesuffix("motion.npz")+"skeleton.json" in checked["files"]
                and checked["rlink"]["sourceHashes"] == {path: digest(staged)}, "Changed export or staged input")
        skeletons.append(json.loads(direct(job / "skeleton.json").read_text("utf8")))
        inputs.append(arrays(staged))
    require(skeletons[0] == skeletons[1], "Changed source skeleton")
    old, new = inputs
    width = old["local_rot_mats"].shape[1]
    sk = skeletons[0]
    names = sk["names"]
    require(len(set(names)) == len(names) == width == len(sk["parents"]), "Invalid skeleton dimensions")
    masks = {width: subtree(names, sk["parents"])}
    if width == 77 and "posed_joints_norootpos" in old and old["posed_joints_norootpos"].shape[1] == 30:
        masks[30] = masks[77][compact_indices(names)]
    channels = channel_changes(old, new, masks, spec)
    quats = [Rotation.from_matrix(x["local_rot_mats"].reshape(-1, 3, 3)).as_quat().reshape(-1, width, 4)
             for x in (old, new)]
    report = dict(channels=channels, peakLocalRotation=peak_angle(rotation_delta(*quats), names))
    if "posed_joints" in old:
        hand = names.index("right_wrist" if width == 22 else "RightHand")
        report["wrist"] = displacement(old["posed_joints"][:, hand], new["posed_joints"][:, hand])
        report["windowPeaks"] = {label: window_peaks(q[:, masks[width]], data["posed_joints"][:, hand].astype(float),
                                                   spec) for label, q, data in zip(NAMES, quats, (old, new))}
    return report


def seam(q, xyz, arm, wrist, frame):
    def step(i):
        if i < 0 or i+1 >= len(q):
            return None
        d = xyz[i+1]-xyz[i]
        return dict(pair=[i, i+1], peakArmDegrees=float(rotation_delta(q[i, arm], q[i+1, arm]).max()),
                    wristMetres=float(np.linalg.norm(d[wrist])), palmMetres=float(np.linalg.norm(d[-1])))
    velocity_gap = None
    if 0 < frame < len(q)-1:
        velocity_gap = float(np.linalg.norm(xyz[frame+1, wrist] - 2*xyz[frame, wrist] + xyz[frame-1, wrist])*FPS)
    return dict(anchorFrame=frame, incoming=step(frame-1), outgoing=step(frame),
                wristVelocityGapMetresPerSecond=velocity_gap)


def native_check(trace, spec, late=False):
    n, a, b = spec["frames"], spec["startFrame"], spec["endFrame"]
    original, patched = [trace[name] for name in NAMES]
    names = original["names"]
    require(names == patched["names"] and len(set(names)) == len(names) == 21 and set(ARM) <= set(names)
            and set(original["channels"]) == set(patched["channels"]) == set(names) | {"RootPosition"},
            "Native channel layout changed")
    changes, hashes = [], {}
    for key, x in original["channels"].items():
        y = patched["channels"][key]
        require(all(SHA256.fullmatch(record[k]) for record in (x, y) for k in ("all", "protected"))
                and x["protected"] == y["protected"] and x["interpolation"] == y["interpolation"],
                "Changed raw key or interpolation at an anchor or outside the window: " + key)
        hashes[key] = dict(before=x["all"], after=y["all"], protected=x["protected"])
        if x["all"] != y["all"]:
            require(key in ARM, "Changed native channel: " + key)
            changes.append(key)
    arm = [names.index(j) for j in ARM]
    wrist = names.index("RightHand")
    frozen = [i for i in range(len(names)) if i not in arm]
    data, seams, peaks = [], {}, {}
    for label, scene in zip(NAMES, (original, patched)):
        xyz = np.array([s["points"] for s in scene["samples"]])
        q = np.array([s["rotations"] for s in scene["samples"]])
        require(xyz.shape == (n, 22, 3) and q.shape == (n, 21, 4) and np.isfinite(xyz).all()
                and np.isfinite(q).all() and np.abs(np.linalg.norm(q, axis=2)-1).max() <= .0001,
                "Invalid native playback evidence")
        data.append((xyz, q))
        seams[label] = [seam(q, xyz, arm, wrist, f) for f in (a, b-1)]
        peaks[label] = window_peaks(q[:, arm], xyz[:, wrist], spec)
    (x, r), (y, s) = data
    distance = np.linalg.norm(x-y, axis=-1)
    angle = rotation_delta(r, s)
    protected = np.r_[0:a+1, b-1:n]
    changed = np.flatnonzero(angle[:, arm].max(axis=1) > .0001)
    require(changes and len(changed) and a < changed[0] and changed[-1] < b-1 and (not late or changed[-1] >= LATE),
            "Missing or out-of-window right-arm movement")
    require(angle[:, frozen].max() < .0001 and angle[protected].max() < .0001
            and distance[:, frozen].max() < .000001 and distance[protected].max() < .000001,
            "Protected native playback changed")
    after = None
    if n > LATE:
        after = dict(startFrame=LATE, framesChecked=n-LATE, editedFrames=int((changed >= LATE).sum()),
                     maxArmDegrees=float(angle[LATE:, arm].max()), maxWristMetres=float(distance[LATE:, wrist].max()),
                     protectedRotationDegrees=float(angle[LATE:, frozen].max()),
                     protectedPositionMetres=float(distance[LATE:, frozen].max()))
    channels = {name: dict(maxRotationDegrees=float(angle[:, i].max()), maxPositionMetres=float(distance[:, i].max()))
                for i, name in enumerate(names)}
    # Expose a steep blend even when the two endpoint keys were copied exactly.
    differences = []
    for f, neighbour in ((a, a+1), (b-1, b-2)):
        dv = ((y[neighbour]-y[f])-(x[neighbour]-x[f]))*FPS
        differences.append(dict(anchorFrame=f, interiorFrame=neighbour,
                                wristVelocityChangeMetresPerSecond=float(np.linalg.norm(dv[wrist])),
                                palmVelocityChangeMetresPerSecond=float(np.linalg.norm(dv[-1])),
                                maxInteriorArmChangeDegrees=float(angle[neighbour, arm].max())))
    return dict(version=trace["engine"], framesChecked=n, changedTracks=sorted(changes),
                changedWindow=[int(changed[0]), int(changed[-1])+1], changedFrames=len(changed),
                protectedTracks=sorted(set(original["channels"])-set(changes)), protectedKeyHashesEqual=True,
                trackHashes=hashes, seamChanges=differences, windowPeaks=peaks,
                maxOutsideOrAnchorDegrees=float(angle[protected].max()),
                maxOutsideOrAnchorMetres=float(distance[protected].max()), perBone=channels,
                peakLocalRotation=peak_angle(angle, names), wrist=displacement(x[:, wrist], y[:, wrist]),
                palmMarker=displacement(x[:, -1], y[:, -1]), seams=seams, after8Seconds=after)


def finish(root, editors, selection, spec, rows, late=False):
    selection.check()
    receipt = dict(schema="ruyi.motion.arm-review.v1", fps=FPS, selection=selection.evidence,
                   replaceRange=spec, rollbackScene="Original.tscn", originalVerifiedWithoutRewrite=True,
                   characterSha256=digest(root / "Godot" / "Walker.tscn"), stages={}, engines=[])
    for name, record in rows.items():
        report = record["report"]
        receipt["stages"][name] = dict(masterSha256=record["master"]["sha256"], nativeSha256=report["sha256"],
                                       framesChecked=report["targetRig"]["comparison"]["framesChecked"],
                                       profile=report["targetRig"]["profile"])
    for i, editor in enumerate(editors):
        trace = capture(root, editor, spec, rows, i)
        evidence = native_check(trace, spec, late)
        receipt["engines"].append(evidence)
        print(evidence["version"], evidence["changedWindow"], evidence["peakLocalRotation"],
              "wrist delta (m)", evidence["wrist"]["metres"], "seams", evidence["seamChanges"], flush=True)
    receipt["source"] = source_check(root, spec, rows)
    selection.check()
    save(root / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Local Motion studio directory")
    parser.add_argument("--source", required=True, help="Original jobs/<id>/<candidate>/motion.npz")
    parser.add_argument("--patch", required=True, help="Right-arm replacement jobs/<id>/<candidate>/motion.npz")
    parser.add_argument("--require-after-8s", action="store_true", help="Require native movement at frame 240 or later")
    parser.add_argument("--refine-arm", action="store_true", help="Separately review restoring adjacent arm keys")
    parser.add_argument("--solver-steps", type=int, default=0, help="Optional iterations per edge with --refine-arm")
    parser.add_argument("--editor", type=Path, action="append", required=True, help="Godot 4. Repeat for other builds")
    parser.add_argument("--output", type=Path, required=True, help="New independent directory for this review")
    args = parser.parse_args()
    if not 0 <= args.solver_steps <= 80 or args.solver_steps and not args.refine_arm:
        parser.error("Use 1 to 80 solver steps only with --refine-arm")
    studio = direct(args.source_root, directory=True)
    editors = [direct(editor) for editor in args.editor]
    root = args.output.absolute()
    if (root.exists() or root.resolve() != root or root.anchor.startswith(("//", "\\\\"))
            or any(":" in part for part in root.parts[1:]) or root.is_relative_to(BASE) or root.is_relative_to(studio)):
        parser.error("Use a new local output directory outside the engine and source")
    selection, spec = select(studio, args.source, args.patch, root, args.require_after_8s)
    rows = produce(root, selection, spec, editors[0])
    finish(root, editors, selection, spec, rows, args.require_after_8s)
    if args.refine_arm:
        from refine_motion_patch import exercise
        exercise(root, root / "ArmRefinement", editors, args.solver_steps, integrated=True)
        selection.check()


if __name__ == "__main__":
    main()
