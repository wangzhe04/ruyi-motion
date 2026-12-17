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
EXTRA = dict(back=180, turnsharp=-10, turnback=110)
SIZE = (960, 540)


def shot(view):
    # Sample a brisk turn at twice the source playback speed. Both the actor
    # and the independent projection truth use the same original action time.
    if view in ("turnsharp", "turnback"):
        return dict(action="Turn", degrees=EXTRA[view], stride=2)
    return dict(action="Walk", degrees=(VIEWS | EXTRA)[view])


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
    switches = facing[:-1] & facing[1:] & (reversed_sides[:-1] != reversed_sides[1:])
    # Measure displacement and acceleration *residuals*, never raw speed.
    # A perfectly captured fast turn should have zero temporal error.
    residual = (pred - target)[:, 1:]

    def temporal(order):
        if len(residual) <= order:
            return None
        return float(np.linalg.norm(np.diff(residual, n=order, axis=0), axis=-1).mean())

    worst = np.unravel_index(scored.argmax(), scored.shape)
    return dict(frames=count, points=int(scored.size), torsoPx=length, estimatedScalePx=length/measured,
                meanErrorPx=float(scored.mean()), errorP95Px=float(np.percentile(scored, 95)),
                meanWristErrorPx=float(errors[:, [5, 8]].mean()), meanAnkleErrorPx=float(errors[:, [11, 14]].mean()),
                pck20Torso=float(np.mean(scored <= length*.2)), confidentFraction=float(certain.mean()),
                confidentErrorPx=float(scored[certain].mean()) if certain.any() else None,
                sideComparableFrames=int(facing.sum()), reversedFrames=int((facing & reversed_sides).sum()),
                identitySwitches=int(switches.sum()), velocityErrorPxPerFrame=temporal(1),
                accelerationErrorPxPerFrame2=temporal(2),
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
    spec = shot(view)
    save(scene / "shot.json", spec)
    review = json.loads((scene / "review.json").read_text("utf8"))
    count = next(row["frames"] for row in review["clips"] if row["name"] == spec["action"])
    stride = spec.get("stride", 1)
    count = (count + stride - 1) // stride
    require(3 <= count <= 240 and digest(scene / "Actions.tscn") == review["sha256"], "Invalid capture action")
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
    row = dict(view=view, degrees=shot(view)["degrees"], facing=facing, videoSha256=digest(video), state=result["state"])
    if result["state"] == "failed":
        reason = json.loads(result.get("error", "{}")).get("error")
        require(reason in ("occluded_body", "person_not_tracked"), "Unexpected video job failure")
        return dict(row, reason=reason)
    require(result["state"] == "done"
            and result["rlink"]["sourceHashes"] == {"inbox/" + video.name: row["videoSha256"]},
            "Unverified capture or incomplete review")
    truth = json.loads((root / view / "truth.json").read_text("utf8"))
    require(truth["shot"] == shot(view), "Calibration view mismatch")
    path = stage / "studio" / "motions" / result["id"] / "motion.json"
    clip = json.loads(path.read_text("utf8"))
    summary = result["result"]
    if "facingEvidence" in summary or "facingEvidence" in clip:
        require(summary.get("facingEvidence") == clip.get("facingEvidence")
                and summary["facingEvidence"]["correctionFrames"] == summary["sideCorrections"] == clip["sideCorrections"],
                "Inconsistent identity evidence")
        row["facingEvidence"] = summary["facingEvidence"]
    return dict(row, **score(truth, clip), motionSha256=digest(path), sideCorrections=summary["sideCorrections"],
                silhouetteIoU=summary["silhouetteIoU"], blenderFitPx=summary["afterPx"])


def cases(extended):
    plan = [(v, "auto", 1) for v in VIEWS] + [("front", "front", 1)]
    if extended:
        plan += [(v, "auto", 1) for v in EXTRA] + [("front", "auto", 2)]
    return plan


def review(root, *, extended=False):
    stage = root / "stage"
    (stage / "studio" / "inbox").mkdir(parents=True)
    for pattern in ("*.py", "*.gd", "models.json"):
        for path in BASE.glob(pattern):
            shutil.copyfile(path, stage / path.name)
    results = []
    session = Session(stage)
    try:
        jobs = set()
        for view, facing, trial in cases(extended):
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
            require(task["id"] not in jobs, "Capture trial reused a previous job")
            jobs.add(task["id"])
            suffix = "-repeat" if trial == 2 else "-facing-" + facing if facing != "auto" else ""
            save(root / (view + suffix + "-result.json"), task)
            row = evaluate(root, stage, view, facing, task)
            row["trial"] = trial
            print(view, facing, row, flush=True)
            results.append(row)
            save(root / "metrics.json", results)
    finally:
        session.close()
    require(any(row["state"] == "done" for row in results), "No successful video comparisons")
    return results


def compare(baseline, candidate):
    """Regression contract for the same original six clips and two extra requests."""
    expected = set(cases(True))

    def index(rows):
        by_case = {(r["view"], r["facing"], r["trial"]): r for r in rows}
        require(len(rows) == len(by_case) and set(by_case) == expected, "Incomplete or duplicate calibration cases")
        first, repeat = (by_case["front", "auto", n] for n in (1, 2))
        require(first["state"] == repeat["state"] == "done"
                and first["videoSha256"] == repeat["videoSha256"] == by_case["front", "front", 1]["videoSha256"]
                and first["motionSha256"] == repeat["motionSha256"], "Independent extraction was not repeatable")
        return by_case

    old, new = index(baseline), index(candidate)
    for key in expected:
        before, after = old[key], new[key]
        view, facing, _ = key
        require(before["videoSha256"] == after["videoSha256"] and before["degrees"] == after["degrees"]
                == shot(view)["degrees"], f"Source mismatch for {key}")
        if view == "side":
            require(all(row["state"] == "failed" and row["reason"] in
                        ("occluded_body", "person_not_tracked") for row in (before, after)),
                    "A sustained occlusion was silently filled")
            continue
        require(before["state"] == after["state"] == "done" and before["points"] == after["points"]
                == after["frames"] * 14 and before["sideComparableFrames"] == after["sideComparableFrames"]
                >= after["frames"] / 3, f"Missing comparable frames for {key}")
        require(after["reversedFrames"] == after["identitySwitches"] == 0, f"Side reversal for {key}")
        require(after["meanErrorPx"] <= before["meanErrorPx"] + 1 and after["pck20Torso"] >= before["pck20Torso"] - .03,
                f"Spatial tracking regressed for {key}")
        for metric in ("velocityErrorPxPerFrame", "accelerationErrorPxPerFrame2"):
            require(0 <= after[metric] < before[metric], f"Temporal tracking regressed for {metric}, {key}")
        evidence = after["facingEvidence"]
        turn = shot(view)["action"] == "Turn"
        expected_side = "back" if view in ("back", "turnback") else "front"
        require(evidence["requested"] == facing and evidence["initialFacing"] == expected_side
                and evidence["projectionCrossings"] == int(turn), f"Unexpected orientation for {key}")
        if view == "front":
            require(evidence["status"] == ("guided" if facing == "front" else "ambiguous")
                    and evidence["reviewRequired"] is True, f"Missing ambiguity disclosure for {key}")
        if turn:
            require(evidence["reviewRequired"] is True, f"Missing turn disclosure for {key}")
    first = ("front", "auto", 1)
    require(new[first]["meanErrorPx"] <= .6 * old[first]["meanErrorPx"]
            and new[first]["pck20Torso"] >= old[first]["pck20Torso"] + .25,
            "No material front-view improvement over the original detector")


def reuse(source, output):
    """Use identical encoded bytes across versions. Never copy or run the old stage."""
    def local(relative, limit):
        path = (source / relative).resolve(strict=True)
        require(path.is_relative_to(source) and path.is_file() and 0 < path.stat().st_size <= limit,
                "Expected a bounded local calibration file")
        return path

    rows = json.loads(local("metrics.json", 512 * 1024).read_text("utf8"))
    expected = set(cases(True))
    require(len(rows) == len(expected) and {(r["view"], r["facing"], r["trial"]) for r in rows} == expected,
            "Use a complete extended baseline")
    for view in VIEWS | EXTRA:
        video = local(view + ".mp4", 128 * 1024**2)
        raw = local(Path(view) / "truth.json", 2 * 1024**2)
        truth = json.loads(raw.read_text("utf8"))
        require(truth["shot"] == shot(view) and truth["fps"] == 30 and type(truth["frames"]) is int
                and 3 <= truth["frames"] <= 240 and truth["frames"] == len(truth["points"]),
                "Unexpected calibration truth")
        copied = output / (view + ".mp4")
        shutil.copyfile(video, copied)
        fingerprint = digest(copied)
        require(all(row["videoSha256"] == fingerprint for row in rows if row["view"] == view),
                "Baseline video digest mismatch")
        (output / view).mkdir()
        save(output / view / "truth.json", truth)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--showcase", type=Path, help="Trusted local Godot example from verify_motion_five")
    parser.add_argument("--editor", type=Path, help="Godot 4 executable")
    parser.add_argument("--ffmpeg", type=Path, help="Local FFmpeg with libx264")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for the benchmark")
    parser.add_argument("--extended", action="store_true", help="Also capture a back view, two turns and an independent repeat")
    parser.add_argument("--baseline", type=Path, help="Reuse an extended 0.1.0 capture directory and check for regressions")
    args = parser.parse_args()
    rendering = [args.showcase, args.editor, args.ffmpeg]
    if args.baseline and any(rendering) or not args.baseline and not all(rendering):
        parser.error("Choose --baseline or supply --showcase, --editor and --ffmpeg together")
    source = (args.baseline or args.showcase).resolve(strict=True)
    output = args.output.resolve()
    if not source.is_dir() or output.exists() or output.is_relative_to(BASE) or output.is_relative_to(source):
        parser.error("Use a new directory outside the engine and source project")
    output.mkdir(parents=True)
    if args.baseline:
        baseline = reuse(source, output)
        compare(baseline, review(output, extended=True))
        print("Repeated captures, bilateral identity, body turns, spatial errors and temporal residuals verified.")
    else:
        for view in (VIEWS | EXTRA if args.extended else VIEWS):
            render(output, source, args.editor.resolve(strict=True), args.ffmpeg.resolve(strict=True), view)
        review(output, extended=args.extended)


if __name__ == "__main__":
    main()
