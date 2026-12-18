"""Offline rigid-sole review on the bundled Walker fixture.

A numerical sample is converted to a fixed scene layout in a new project.
No project, grant, script, scene or resource path comes from that sample.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import motion_sole as sole
from motion_sole import BONES, SIDES, Rejected, require


HERE = Path(__file__).resolve().parent
SCRIPTS = ("test_motion_editor_character.gd", "test_motion_patch.gd", "test_motion_retime.gd",
           "motion_sole.gd")
NAMES = {"Hips", "Spine", "Chest", "Neck", "Head"} | {
    side+name for side in SIDES for name in (*BONES, "Shoulder", "UpperArm", "LowerArm", "Hand")}
TRACKS = NAMES | {"RootPosition"}
EDITABLE = {side+name for side in SIDES for name in BONES[:3]}
SCHEMA = "ruyi.motion.sole-sample.v1"
SHA = re.compile(r"[a-f0-9]{64}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))+"\n",
                    "utf-8")


def load(path):
    return json.loads(path.read_text("utf-8"))


def scene_text(sample):
    """Only approved names and finite float32 arrays can reach the scene builder."""
    n = sample["frames"]
    require(sample["schema"] == SCHEMA and type(n) is int and 4 <= n <= sole.MAX_FRAMES
            and sample["fps"] == 30, "invalid sample header")
    for key in ("masterSha256", "sceneSha256"):
        require(SHA.fullmatch(sample[key]), "missing source fingerprint")
    require(set(sample["hashes"]) == TRACKS and all(SHA.fullmatch(k) for k in sample["hashes"].values()),
            "expected original channel hashes")
    require(len(sample["tracks"]) == len(TRACKS), "wrong channel count")
    lines = ['[gd_scene load_steps=4 format=3]', '',
             '[ext_resource type="PackedScene" path="res://Walker.tscn" id="1_character"]', '',
             '[sub_resource type="Animation" id="Animation_clip"]',
             f'length = {(n-1)/30:.9f}']
    seen = set()
    for i, track in enumerate(sample["tracks"]):
        key = track["name"]
        require(key in TRACKS and key not in seen, "unknown or duplicate track")
        seen.add(key)
        pos = key == "RootPosition"
        target = "Hips" if pos else key
        kind = "position_3d" if pos else "rotation_3d"
        keys = np.asarray(track["keys"])
        require(keys.dtype.kind in "iuf" and keys.shape == (n, 5 if pos else 6)
                and np.isfinite(keys).all() and np.max(np.abs(keys)) <= 50., "invalid keys")
        require(np.max(np.abs(keys[:, 0]*30-np.arange(n))) < .001 and np.all(keys[:, 1] == 1.),
                "invalid sampling time or transition")
        if not pos:
            require(np.max(np.abs(np.linalg.norm(keys[:, 2:], axis=-1)-1.)) < 1.e-5, "invalid rotation")
        payload = ", ".join(format(float(x), ".9g") for x in keys.astype(np.float32).ravel())
        lines.extend((f'tracks/{i}/type = "{kind}"', f'tracks/{i}/imported = false',
                      f'tracks/{i}/enabled = true', f'tracks/{i}/path = NodePath("Body/CharacterRig:{target}")',
                      f'tracks/{i}/interp = 1', f'tracks/{i}/loop_wrap = true',
                      f'tracks/{i}/keys = PackedFloat32Array({payload})'))
    lines.extend(('', '[sub_resource type="AnimationLibrary" id="Library_clips"]',
                  '_data = {&"RuyiMotion": SubResource("Animation_clip")}', '',
                  '[node name="SoleReview" type="Node3D"]', '',
                  '[node name="Character" parent="." instance=ExtResource("1_character")]', '',
                  '[node name="RuyiMotionPlayer" type="AnimationPlayer" parent="."]',
                  'root_node = NodePath("../Character")', 'libraries = {&"": SubResource("Library_clips")}', ''))
    return "\n".join(lines)


def make_sample(scene, master, trace, claimed_scene, claimed_master):
    """Extract numbers from a trusted Walker replay. Never instantiate the supplied file."""
    require(digest(scene) == claimed_scene and digest(master) == claimed_master, "source changed")
    text = scene.read_text("utf-8")
    n = len(trace["samples"])
    tracks = []
    for i in range(22):
        def field(name):
            match = re.findall(rf"^tracks/{i}/{name} = (.+)$", text, re.M)
            require(len(match) == 1, "unsupported track")
            return match[0]
        path = re.fullmatch(r'NodePath\("Body/CharacterRig:([a-zA-Z]+)"\)', field("path"))
        values = re.fullmatch(r'PackedFloat32Array\(([-+0-9.eE, ]+)\)', field("keys"))
        require(path and values and field("interp") == "1" and field("enabled") == "true",
                "unsupported Walker track")
        pos = field("type") == '"position_3d"'
        require((pos and path[1] == "Hips") or (not pos and field("type") == '"rotation_3d"'),
                "unexpected key type")
        rows = np.array(values[1].split(","), dtype=float).reshape(n, 5 if pos else 6)
        tracks.append(dict(name="RootPosition" if pos else path[1], keys=rows.tolist()))
    with np.load(master, allow_pickle=False) as data:
        channels = data["foot_contacts"]
        require(channels.shape in ((n, 4), (n, 6)) and np.isfinite(channels).all(),
                "missing master foot labels")
        labels = (channels.reshape(n, 2, -1) > .5).any(axis=2).tolist()
    sample = dict(schema=SCHEMA, frames=n, fps=30, masterSha256=claimed_master, sceneSha256=claimed_scene,
                  tracks=tracks, hashes={name: row["all"] for name, row in trace["channels"].items()},
                  sourceContacts=labels)
    scene_text(sample)
    return sample


def run(editor, folder, script, marker):
    args = [editor, "--headless", "--path", folder, "--script", "res://"+script]
    result = subprocess.run(args, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=120, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    require(result.returncode == 0 and marker in result.stdout and "ERROR:" not in result.stdout,
            "Godot review failed: "+result.stdout[-640:])


def prepare(game, editor, sample):
    (game/"project.godot").write_text(
        'config_version=5\n[application]\nconfig/name="Ruyi sole review"\n'
        '[threading]\nworker_pool/max_threads=1\n', "utf-8")
    (game/"Original.tscn").write_text(scene_text(sample), "utf-8")
    for name in SCRIPTS:
        shutil.copyfile(HERE/name, game/name)
    run(editor, game, SCRIPTS[0], "Godot Engine")
    require((game/"Walker.tscn").is_file(), "missing calibrated character")
    return {name: digest(game/(name+".tscn")) for name in ("Walker", "Original")}


def command(folder, editor, hashes, n, name, start, end, replacements=None):
    source = name if replacements is None else "Original"
    spec = dict(name=name, sha256=hashes[source], walker=hashes["Walker"], frames=n,
                details=True, startFrame=start, endFrame=end)
    if replacements is not None:
        spec["replacements"] = replacements
    save(folder/"sole.json", spec)
    run(editor, folder, "motion_sole.gd", "Sole review "+name)
    if replacements is not None:
        hashes[name] = digest(folder/(name+".tscn"))
    else:
        return load(folder/"trace.json")


def calibration(trace, labels):
    ids = np.array([[trace["names"].index(side+key) for key in BONES] for side in SIDES])
    samples = trace["samples"]
    surface = trace["surface"]
    feet = trace["footMesh"]["samples"]
    return sole.calibrate(
        fps=30, joints=np.array([f["points"] for f in samples])[:, ids],
        leg_rotations=np.array([f["rotations"] for f in samples])[:, ids[:, :3]],
        parent_rotations=[f["parents"] for f in surface["samples"]],
        top_y=[f["top"] for f in surface["samples"]], foot_vertices=surface["local"],
        eighths=surface["eighths"],
        lowest_y=[[p["lowestY"] for p in row] for row in feet],
        point_speed=[[p["speed"] for p in row] for row in feet[:-1]], source_contacts=labels)


def replacements(local, mask):
    q = sole.quaternions(local)
    return {side+part: [[int(f), *q[f, s, j].tolist()] for f in np.flatnonzero(mask[:, s])]
            for s, side in enumerate(SIDES) for j, part in enumerate(BONES[:3])}


def check_keys(before, after, changes):
    require(before["names"] == after["names"] and before["rootPositions"] == after["rootPositions"],
            "root or mapping changed")
    modified = {}
    for name in TRACKS:
        a, b = before["channels"][name], after["channels"][name]
        require(a["interpolation"] == b["interpolation"], "changed interpolation")
        allowed = {row[0] for row in changes.get(name, [])}
        diff = np.flatnonzero(np.array(a["frameHashes"]) != np.array(b["frameHashes"])).tolist()
        require(set(diff).issubset(allowed), "changed unrequested keys on "+name)
        if diff:
            modified[name] = diff
    require(set(modified).issubset(EDITABLE), "changed protected channel")
    return modified


def native_support(trace):
    samples = trace["footMesh"]["samples"]
    height = np.array([[item["lowestY"] for item in row] for row in samples])
    speed = np.array([[item["speed"] for item in row] for row in samples[:-1]])
    return (np.abs(height[:-1]) <= .03) & (np.abs(height[1:]) <= .03) & (speed < .15)


def compare(before, after, calibration0, actual, selection, plan, start, end, control):
    name = "roundTrip" if control else "adjusted"
    modified = check_keys(before, after, selection)
    metrics = sole.readback(calibration0, actual, start, end, unchanged=control)
    expected = calibration0.pose if control else plan.solved
    position_error = float(np.linalg.norm(actual.pose.joints-expected.joints, axis=-1).max())
    angle_error = float(sole.angles(actual.pose.local, expected.local).max())
    require(position_error <= sole.READ_METRES and angle_error <= sole.READ_DEGREES,
            name+" pose differs from solution")
    original_low, current_low = native_support(before), native_support(after)
    require(not (original_low & ~current_low).any(), name+" lost native support")
    other_bottom = min(item["otherBottom"] for item in after["surface"]["samples"])
    require(other_bottom >= 0., name+" non-foot collision")
    points = np.array([s["points"] for s in before["samples"]])
    changed = np.array([s["points"] for s in after["samples"]])
    names = before["names"]
    protected = [i for i, k in enumerate(names) if k not in EDITABLE and not k.endswith("Toes")]
    require(np.array_equal(points[:, protected], changed[:, protected]), name+" non-leg pose changed")
    if not control:
        outside = np.r_[0:start, end:len(points)]
        require(modified and np.array_equal(points[outside], changed[outside]),
                "no change or motion outside window")
        # A pause in the source must remain a pause, including the foot shells.
        held = np.abs(np.diff(points, axis=0)).max(axis=(1, 2)) == 0.
        require(np.all(np.abs(np.diff(changed, axis=0))[held] <= sole.READ_METRES), "moved a hold")
    return dict(metrics, changedKeys=sum(map(len, modified.values())), channels=modified,
                maxSolutionErrorMetres=position_error, maxSolutionErrorDegrees=angle_error,
                nativeLowSpeedBefore=original_low.sum(axis=0).tolist(),
                nativeLowSpeedAfter=current_low.sum(axis=0).tolist(), otherMeshMinMetres=other_bottom)


def review(sample, editors, game, start, end, *, reserve_eighths=False, require_clear=False):
    n = sample["frames"]
    require(type(start) is int and type(end) is int and 0 <= start < end <= n, "invalid window")
    hashes = prepare(game, editors[0], sample)
    result = dict(schema="ruyi.motion.sole-review.v1", frames=n, fps=30,
                  masterSha256=sample["masterSha256"], suppliedSceneSha256=sample["sceneSha256"],
                  startFrame=start, endFrame=end, versions=[], status="kept",
                  reserveEighths=reserve_eighths, requireClearEighths=require_clear,
                  readPrecision=dict(metres=sole.READ_METRES, degrees=sole.READ_DEGREES,
                                     metresPerSecond=sole.READ_SPEED, degreesPerSecond=sole.READ_ANGULAR_SPEED))
    for i, editor in enumerate(editors):
        before = command(game, editor, hashes, n, "Original", start, end)
        require(all(before["channels"][k]["all"] == sample["hashes"][k] for k in TRACKS),
                "rebuilt source channel hash mismatch")
        cal = calibration(before, sample["sourceContacts"])
        current = dict(engine=before["engine"], minYBeforeMetres=float(cal.pose.floor[start:end].min()))
        result["versions"].append(current)
        if not i:
            # Re-save every leg rotation, without changing any sampled pose.
            control = replacements(cal.pose.local, np.ones((n, 2), dtype=bool))
            command(game, editor, hashes, n, "Control", 0, n, control)
        zero = command(game, editor, hashes, n, "Control", start, end)
        current["control"] = compare(before, zero, cal, calibration(zero, sample["sourceContacts"]),
                                     control, None, start, end, True)
        if not i:
            try:
                plan = sole.solve(cal, start, end, reserve_eighths=reserve_eighths)
            except Rejected as error:
                result["reason"] = str(error)
                continue
            result["prediction"] = plan.measurements
            changes = replacements(plan.solved.local, plan.lift > 0.)
            command(game, editor, hashes, n, "Adjusted", start, end, changes)
        if result.get("reason"):
            continue
        edited = command(game, editor, hashes, n, "Adjusted", start, end)
        # A calibration anomaly on the saved candidate is an error, not a rejected edit.
        edited_cal = calibration(edited, sample["sourceContacts"])
        try:
            current["adjusted"] = compare(before, edited, cal, edited_cal, changes, plan, start, end, False)
        except Rejected as error:
            result["reason"] = str(error)
    if require_clear and not result.get("reason") and any(
            v["adjusted"]["eighths"]["after"]["minYMetres"] < 0. for v in result["versions"]):
        result["reason"] = "penetration remains at fractional samples"
    if not result.get("reason"):
        result["status"] = "reviewed"
        result["scenes"] = {name: hashes[name] for name in ("Original", "Walker", "Adjusted")}
    for key, value in hashes.items():
        require(digest(game/(key+".tscn")) == value, "review file changed")
    return result


def execute(sample_path, expected, editors, start, end, output, *,
            reserve_eighths=False, require_clear=False):
    require(editors and all(p.is_file() for p in editors), "expected Godot 4 executable")
    require(not output.exists() and output.parent.is_dir(), "choose a new review directory")
    require(not sample_path.is_symlink() and sample_path.is_file()
            and sample_path.stat().st_size < 4_000_000, "expected a local numeric sample")
    raw = sample_path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "sample digest mismatch")
    sample = json.loads(raw)
    with tempfile.TemporaryDirectory() as folder:
        game = Path(folder)
        report = review(sample, editors, game, start, end, reserve_eighths=reserve_eighths,
                        require_clear=require_clear)
        require(digest(sample_path) == expected, "input changed during review")
        report["sampleSha256"] = expected
        output.mkdir()
        if report["status"] == "reviewed":
            # Publish only after the last engine passes. Never copy scripts, grants or input projects.
            for key, sha in report["scenes"].items():
                name = key+".tscn"
                with (output/name).open("xb") as stream:
                    stream.write((game/name).read_bytes())
                require(digest(output/name) == sha, "published scene hash mismatch")
            with (output/"project.godot").open("xb") as stream:
                stream.write((game/"project.godot").read_bytes())
        with (output/"review.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--godot", type=Path, required=True)
    parser.add_argument("--check-godot", type=Path)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reserve-eighths", action="store_true",
                        help="Try extra clearance using the original animation's measured interpolation")
    parser.add_argument("--require-clear-eighths", action="store_true",
                        help="Keep the original if any in-window eighth-frame sample still penetrates")
    args = parser.parse_args()
    engines = [p.resolve() for p in (args.godot, args.check_godot) if p]
    try:
        report = execute(args.sample, args.sha256, engines, args.start, args.end, args.output,
                         reserve_eighths=args.reserve_eighths, require_clear=args.require_clear_eighths)
    except (ValueError, KeyError, TypeError, OSError, subprocess.TimeoutExpired) as error:
        parser.error(str(error))
    print(report["status"], report.get("reason", ""), args.output/"review.json")
    return 0 if report["status"] == "reviewed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
