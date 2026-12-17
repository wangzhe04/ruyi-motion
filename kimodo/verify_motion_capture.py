"""Calibrated 2D pose evaluation on an original Godot character. No 3D depth claims."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from verify_editor_showcase import HIDDEN, Session, digest
from verify_motion_five import require, save

LANDMARKS = ("hips chest head shoulder.L elbow.L wrist.L shoulder.R elbow.R wrist.R "
             "hip.L knee.L ankle.L hip.R knee.R ankle.R").split()
VIEWS = dict(front=0, oblique=44, side=88)
SIZE = (960, 540)


def score(truth, motion):
    """Evaluate the published 15-point estimate, including low-confidence filled samples.

    The review worker normalizes video coordinates around hips and ankles and uses an
    arbitrary median torso length. Remove 2D hip translation per frame and calibrate
    one projected torso scale per clip. Never optimize rotation, labels or frame delay.
    """
    count = truth["frames"]
    target = np.array(truth["points"], float, copy=True)
    got = np.asarray(motion["positions"], float)
    conf = np.asarray(motion["confidence"], float)
    size = np.asarray(truth["size"], float)
    require(motion["source"] == "video" and motion["joints"] == LANDMARKS and motion["start"] == 0
            and motion["fps"] == truth["fps"] == 30 and target.shape == (count, 15, 2)
            and got.shape == (count, 15, 3) and conf.shape == (count, 15)
            and np.isfinite(target).all() and np.isfinite(got).all() and np.isfinite(conf).all()
            and conf.min() >= 0 and conf.max() <= 1 and size.shape == (2,) and (size > 0).all()
            and (target >= 0).all() and (target < size).all(), "Incompatible calibrated comparison")
    target *= SIZE / size
    pred = got[..., [0, 2]] * [1., -1.]

    def torso(x):
        return float(np.median(np.linalg.norm(x[:, 1]-x[:, 0], axis=1)))

    length, measured = torso(target), torso(pred)
    require(min(length, measured) > 1e-6, "Cannot calibrate collapsed shoulder-to-hip tracks")
    pred = (pred-pred[:, :1]) * (length/measured) + target[:, :1]
    errors = np.linalg.norm(pred-target, axis=-1)
    # The root is used for alignment. Including that forced zero would inflate scores.
    scored, certain = errors[:, 1:], conf[:, 1:] >= .35
    shoulder, hip = (target[:, a, 0]-target[:, b, 0] for a, b in ((3, 6), (9, 12)))
    facing = (np.abs(shoulder) > .15*length) & (np.abs(hip) > .1*length) & (shoulder*hip > 0)
    reversed_sides = ((pred[:, 3, 0]-pred[:, 6, 0])*shoulder < 0) & ((pred[:, 9, 0]-pred[:, 12, 0])*hip < 0)
    worst = np.unravel_index(scored.argmax(), scored.shape)
    return dict(frames=count, points=int(scored.size), torsoPx=length, estimatedScalePx=length/measured,
                meanErrorPx=float(scored.mean()), errorP95Px=float(np.percentile(scored, 95)),
                meanWristErrorPx=float(errors[:, [5, 8]].mean()), meanAnkleErrorPx=float(errors[:, [11, 14]].mean()),
                pck20Torso=float(np.mean(scored <= length*.2)), confidentFraction=float(certain.mean()),
                confidentErrorPx=float(scored[certain].mean()) if certain.any() else None,
                sideComparableFrames=int(facing.sum()), reversedFrames=int((facing & reversed_sides).sum()),
                peakFrame=int(worst[0]), peakLandmark=LANDMARKS[worst[1]+1], peakErrorPx=float(scored[worst]))


def render(root, showcase, editor, ffmpeg, view):
    """Run with the original local five-clip example, without the HUD or tracking guides."""
    scene, frames = root / view, root / (view + "Frames")
    scene.mkdir()
    frames.mkdir()
    template = BASE / "editor-showcase"
    for name in ("Walker.tscn", "Actions.tscn", "review.json"):
        shutil.copyfile(showcase / name, scene / name)
    for name in ("project.godot", "review.gd", "hud.gd"):
        shutil.copyfile(template / name, scene / name)
    shutil.copyfile(BASE / "test_motion_capture.gd", scene / "capture.gd")
    main = (template / "main.tscn").read_text("utf8").replace("res://review.gd", "res://capture.gd")
    (scene / "main.tscn").write_text(main, "utf8")
    save(scene / "shot.json", dict(action="Walk", degrees=VIEWS[view]))
    review = json.loads((scene / "review.json").read_text("utf8"))
    count = next(row["frames"] for row in review["clips"] if row["name"] == "Walk")
    require(3 <= count <= 240 and digest(scene / "Actions.tscn") == review["sha256"], "Invalid Walk action")
    startup = None
    if sys.platform == "win32":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
    with (frames / "render.log").open("wb") as log:
        subprocess.run([editor, "--path", scene, "--single-window", "--audio-driver", "Dummy",
                        "--write-movie", frames / "shot.png", "--resolution", "960x540", "--fixed-fps", "30",
                        "--disable-vsync", "--quit-after", str(count), "--", "--capture"],
                       cwd=scene, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                       creationflags=HIDDEN, startupinfo=startup, check=True, timeout=300)
    require(len(list(frames.glob("shot*.png"))) == count and (scene / "truth.json").is_file(),
            "Missing render or ground truth")
    subprocess.run([ffmpeg, "-v", "error", "-framerate", "30", "-i", frames / "shot%08d.png", "-frames:v",
                    str(count), "-an", "-map_metadata", "-1", "-c:v", "libx264", "-preset", "medium",
                    "-threads", "3", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    root / (view + ".mp4")], stdin=subprocess.DEVNULL, creationflags=HIDDEN, check=True, timeout=120)


def evaluate(root, stage, view, facing, result):
    video = root / (view + ".mp4")
    row = dict(view=view, degrees=VIEWS[view], facing=facing, videoSha256=digest(video), state=result["state"])
    if result["state"] == "failed":
        reason = json.loads(result.get("error", "{}")).get("error")
        require(reason in ("occluded_body", "person_not_tracked"), "Unexpected video job failure")
        return dict(row, reason=reason)
    require(result["state"] == "done"
            and result["rlink"]["sourceHashes"] == {"inbox/" + video.name: row["videoSha256"]},
            "Unverified capture or incomplete review")
    truth = json.loads((root / view / "truth.json").read_text("utf8"))
    require(truth["shot"] == dict(action="Walk", degrees=VIEWS[view]), "Calibration view mismatch")
    clip = json.loads((stage / "studio" / "motions" / result["id"] / "motion.json").read_text("utf8"))
    summary = result["result"]
    return dict(row, **score(truth, clip), sideCorrections=summary["sideCorrections"],
                silhouetteIoU=summary["silhouetteIoU"], blenderFitPx=summary["afterPx"])


def review(root):
    stage = root / "stage"
    (stage / "studio" / "inbox").mkdir(parents=True)
    for pattern in ("*.py", "*.gd", "models.json"):
        for path in BASE.glob(pattern):
            shutil.copyfile(path, stage / path.name)
    results = []
    session = Session(stage)
    try:
        for view, facing in [(v, "auto") for v in VIEWS] + [("front", "front")]:
            video = root / (view + ".mp4")
            source = "inbox/" + video.name
            shutil.copyfile(video, stage / "studio" / source)
            truth = json.loads((root / view / "truth.json").read_text("utf8"))
            options = dict(source=source, expectedSources={source: digest(video)}, seconds=truth["frames"]/30,
                           fps=30, step=6, passes=2, facing=facing, idempotencyKey=uuid.uuid4().hex)
            task = session.tool("kimodo_review", **options)
            start = time.monotonic()
            while task["state"] == "running" and time.monotonic()-start < 900:
                task = session.tool("kimodo_status", id=task["id"], wait=5)
            if task["state"] == "done":
                require(session.tool("kimodo_review", **options) == task, "Video receipt replay changed")
            row = evaluate(root, stage, view, facing, task)
            print(view, facing, row, flush=True)
            results.append(row)
            save(root / "metrics.json", results)
    finally:
        session.close()
    require(any(row["state"] == "done" for row in results), "No successful video comparisons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--showcase", type=Path, required=True, help="Trusted local Godot example from verify_motion_five")
    parser.add_argument("--editor", type=Path, required=True, help="Godot 4 executable")
    parser.add_argument("--ffmpeg", type=Path, required=True, help="Local FFmpeg with libx264")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for the benchmark")
    args = parser.parse_args()
    showcase = args.showcase.resolve(strict=True)
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(BASE) or output.is_relative_to(showcase):
        parser.error("Use a new directory outside the engine and source project")
    output.mkdir(parents=True)
    for view in VIEWS:
        render(output, showcase, args.editor.resolve(strict=True), args.ffmpeg.resolve(strict=True), view)
    review(output)


if __name__ == "__main__":
    main()
