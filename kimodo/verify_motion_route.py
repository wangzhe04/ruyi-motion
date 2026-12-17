"""Compare two existing 60-frame walks using three CPU auditions and a fresh native Godot project."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from verify_editor_showcase import PYTHON, Session, digest, run
from verify_motion_five import bundle_project, check_engine, deliver, master, require, save, snapshot

FPS, COUNT, LENGTH, TOLERANCE = 30, 60, 2., .10
KEYS = [dict(frame=0, x=0., z=0.), dict(frame=COUNT-1, x=0., z=LENGTH)]
MODES = ("ordinary", "keys", "linear")


def measure(path):
    with np.load(path, allow_pickle=False) as motion:
        roots = motion["root_positions"].astype(float)
    require(roots.shape == (COUNT, 3) and np.isfinite(roots).all(), "Expected 60 finite root keys")
    xz = roots[:, [0, 2]]
    intended = np.column_stack([np.zeros(COUNT), np.linspace(0, LENGTH, COUNT)])
    error = np.linalg.norm(xz-intended, axis=1)
    t = np.arange(COUNT)
    a, b = np.maximum(0, t-2), np.minimum(COUNT-1, t+2)
    speed = np.linalg.norm(xz[b]-xz[a], axis=1)*FPS/(b-a)
    return dict(sourceSha256=digest(path), xz=xz.tolist(), speed=speed.tolist(), errorMetres=error.tolist(),
                peakFrame=int(error.argmax()), peakMetres=float(error.max()),
                endpointMaxMetres=float(max(error[0], error[-1])), excessFrames=int((error > TOLERANCE).sum()),
                startSpeed=float(np.linalg.norm(xz[6]-xz[0])*FPS/6))


def source_yaw(skeleton):
    """The source neutral hip line need not be exactly aligned with the world X axis."""
    from motion_editor_rig import autodetect, frame, indices
    sk = json.loads(skeleton.read_text("utf8"))
    roles = indices(sk["names"], sk["parents"], autodetect(sk["names"]))
    axes, _ = frame(np.asarray(sk["rest"], float), roles)
    return float(np.arctan2(axes[0, 2], axes[2, 2]))


def evaluate(session, files, clips):
    hashes = {"inbox/" + path.name: clip["sourceSha256"] for path, clip in zip(files, clips)}
    decisions = {}
    for mode in MODES:
        criteria = dict(framesMin=COUNT, framesMax=COUNT)
        if mode != "ordinary":
            criteria["trajectoryXZ"] = dict(points=KEYS, mode=mode, toleranceMetres=TOLERANCE)
        report = session.operation("motion_audition", motions=list(hashes), expectedSources=hashes,
                                   criteria=criteria, biomechanics=dict(activity="walk", style="neutral"),
                                   intent="walk")["result"]
        decisions[mode] = dict(recommendedIndex=report["recommendedIndex"], candidates=[])
        ordered = sorted(report["candidates"], key=lambda item: item["index"])
        for index, (row, clip) in enumerate(zip(ordered, clips, strict=True), 1):
            require(index == row["index"] and clip["sourceSha256"] == row["sha256"] and
                    row["fps"] == FPS and row["frames"] == COUNT, "Mismatched audition candidate")
            metrics = row["metrics"]
            if mode != "ordinary":
                expected = clip["peakMetres" if mode == "linear" else "endpointMaxMetres"]
                require(metrics["trajectoryMeasuredFrames"] == (COUNT if mode == "linear" else 2)
                        and abs(metrics["trajectoryErrorMetres"] - expected) < 1e-7 and
                        (mode != "linear" or metrics["trajectoryPeakFrame"] == clip["peakFrame"]) and
                        row["eligible"] == (expected <= TOLERANCE), "Trajectory gate differs from source keys")
            decisions[mode]["candidates"].append(dict(
                index=index, eligible=row["eligible"], status=row["status"], score=row["score"],
                sourceSha256=row["sha256"], metrics={k: v for k, v in metrics.items() if k.startswith("trajectory")}))
        print(mode, decisions[mode], flush=True)
    require([decision["recommendedIndex"] for decision in decisions.values()] == [1, 1, 2] and
            clips[0]["excessFrames"] > 0 and not clips[1]["excessFrames"] and
            all(clip["peakMetres"] <= .30 for clip in clips),
            "This demonstration needs two walks with a verified change in selection")
    return decisions


def produce(root, editor):
    stage = root / "stage"
    game = stage / "game"
    files = [stage / "studio" / "inbox" / f"{index:02}.npz" for index in (1, 2)]
    initial = snapshot(files)
    clips = [measure(path) for path in files]
    game.mkdir()
    for pattern in ("*.py", "*.gd", "models.json"):
        for path in BASE.glob(pattern):
            shutil.copyfile(path, stage / path.name)
    marker = game / "project.godot"
    marker.write_text('config_version=5\n[application]\nconfig/name="Ruyi Route"\n', "utf8")
    run([editor, "--headless", "--path", game, "--script", stage / "test_motion_editor_character.gd"], game)
    run([*PYTHON, stage / "motion_editor.py", "grant", "show", "godot", marker, "--editor", editor,
         "--character", "res://Walker.tscn", "--trust-and-write"], stage)
    session = Session(stage)
    try:
        decisions = evaluate(session, files, clips)
        for i, (path, clip) in enumerate(zip(files, clips), 1):
            source = "inbox/" + path.name
            task = session.operation("motion_compose", clips=[dict(source=source)], blender=True, unreal=False,
                                     expectedSources={source: clip["sourceSha256"]})
            item = master(task)
            clip["sourceYaw"] = source_yaw(stage / "studio" / "jobs" / task["id"] / "skeleton.json")
            with np.load(stage / "studio" / item["path"], allow_pickle=False) as output:
                require(np.array_equal(output["root_positions"][:, [0, 2]], clip["xz"]),
                        "Single-clip export changed source XZ")
            info = deliver(session, item)["rlink"]["editor"]
            scene = game / "RuyiMotion" / (info["asset"] + ".tscn")
            require(info["targetRig"]["comparison"]["framesChecked"] == COUNT and
                    digest(scene) == info["sha256"], "Did not verify all target frames")
            clip.update(scale=info["targetRig"]["scale"], sceneSha256=info["sha256"], masterSha256=item["sha256"])
            shutil.copyfile(scene, root / f"Take{i}.tscn")
    finally:
        session.close()
    require(initial == snapshot(files), "Source file changed on disk")
    operations = [json.loads(path.read_text("utf8"))["rlink"]["operation"]
                  for path in (stage / "studio" / "jobs").glob("*/status.json")]
    require(sorted(operations) == ["motion_audition"]*3 + ["motion_compose"]*2 + ["motion_editor_import"]*2,
            "Unexpected job or duplicate worker")
    result = dict(schema="ruyi.motion.route-review.v1", frames=COUNT, fps=FPS, points=KEYS,
                  toleranceMetres=TOLERANCE, operations=sorted(operations), clips=clips, decisions=decisions)
    save(root / "route.json", result)


def package(root, editors):
    project = root / "Godot"
    project.mkdir()
    templates = ("project.godot", "main.tscn", "route.gd", "hud.gd", "README.md")
    for name in templates:
        shutil.copyfile(BASE / "route-showcase" / name, project / name)
    shutil.copyfile(root / "stage" / "game" / "Walker.tscn", project / "Walker.tscn")
    assets = ("Take1.tscn", "Take2.tscn", "route.json")
    for name in assets:
        shutil.copyfile(root / name, project / name)
    data = json.loads((project / "route.json").read_text("utf8"))
    for i, clip in enumerate(data["clips"], 1):
        require(digest(project / f"Take{i}.tscn") == clip["sceneSha256"], "Native clip changed after readback")
    bundle = root / "Ruyi-Motion-2.0-Route-Godot.zip"
    bundle_project(project, templates + assets + ("Walker.tscn",), bundle)
    with zipfile.ZipFile(bundle) as archive:
        require(archive.testzip() is None, "Invalid route bundle")
        for editor in editors:
            with tempfile.TemporaryDirectory(prefix="Ruyi 路线 ") as directory:
                game = Path(directory)
                archive.extractall(game)
                check_engine(editor, game, ["--import"])
                check_engine(editor, game, ["--quit-after", "12"], "Ruyi route loaded")
                check_engine(editor, game, ["--script", BASE / "test_motion_route.gd"], "Route comparison verified")
    print(bundle.name, digest(bundle), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", type=Path, action="append", required=True, help="Godot 4 executable")
    parser.add_argument("--output", type=Path, required=True, help="Fresh isolated directory for the comparison")
    parser.add_argument("motions", type=Path, nargs=2, help="Two 30 fps masters in their original audition order")
    args = parser.parse_args()
    editors = [editor.resolve(strict=True) for editor in args.editor]
    sources = [path.resolve(strict=True) for path in args.motions]
    root = args.output.resolve()
    if root.exists() or root.is_relative_to(BASE) or any(root.is_relative_to(p.parent) for p in sources):
        parser.error("Choose a new output outside the sources and engine")
    inbox = root / "stage" / "studio" / "inbox"
    inbox.mkdir(parents=True)
    for i, path in enumerate(sources, 1):
        dest = inbox / f"{i:02}.npz"
        shutil.copyfile(path, dest)
        require(digest(path) == digest(dest), "Source changed during copy")
    produce(root, editors[0])
    package(root, editors)


if __name__ == "__main__":
    main()
