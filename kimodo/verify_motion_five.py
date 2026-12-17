"""Exercise five ordered promptBatch clips or a verified selection on a fresh Godot character project.

Run with the Motion Python runtime. Only the generated zip is intended for distribution.
The local stage holds an editor grant, task logs and the five source copies.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from motion_hyperlink import checked_status
from verify_editor_showcase import HIDDEN, PYTHON, Session, digest, run

NAMES = ("Idle", "Walk", "Run", "Stop", "Turn")
OVERLAP = 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf8")


def staged_batch(job, stage):
    status = checked_status(job, json.loads((job / "status.json").read_text("utf8")))
    require(status["state"] == "done" and status["rlink"]["operation"] == "kimodo_generate",
            "Use a complete promptBatch job with intact delivery evidence")
    batch = status["rlink"]["promptBatch"]
    masters = [a for a in status["rlink"]["artifacts"] if a["role"] == "master"]
    require(batch["count"] == len(masters) == len(NAMES) and batch["modelLoads"] == 1 and batch["reuses"] == 4
            and len({item["generationFingerprint"] for item in masters}) == len(NAMES),
            "Expected five distinct prompts sharing one model load")
    inbox = stage / "studio" / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    sources = {}
    for i, (name, item) in enumerate(zip(NAMES, masters), 1):
        require(item["candidate"] == i and item["batch"] == 1 and item["batchSize"] == len(NAMES)
                and item["fps"] == 30
                and item["frames"] == batch["frames"][i-1]
                and item["path"] == f"jobs/{job.name}/{i:02}/motion.npz",
                "Expected ordered 30 fps generated masters")
        dest = inbox / f"{name}.npz"
        shutil.copyfile(job / f"{i:02}" / "motion.npz", dest)
        require(digest(dest) == item["sha256"], "Batch changed during copy")
        sources["inbox/" + dest.name] = item["sha256"]
    return sources, {k: batch[k] for k in ("count", "modelLoads", "reuses", "frames")}


def master(task):
    return next(x for x in task["rlink"]["artifacts"] if x["role"] == "master")


def bound(item):
    return dict(source=item["path"], expectedSources={item["path"]: item["sha256"]})


def revision(session, project="show"):
    return session.tool("motion_editor_inspect", project=project)["revision"]


def deliver(session, item, project="show"):
    task = session.operation("motion_editor_import", project=project, expectedRevision=revision(session, project),
                             **bound(item))
    info = task["rlink"]["editor"]
    require(info["reloaded"] and info["frames"] == item["frames"] and info["targetRig"]["mapped"] == 21
            and info["targetRig"]["comparison"]["framesChecked"] == item["frames"],
            "Target rig or frame count mismatch")
    return task


def assemble(session, clips, project="show"):
    actions, expected = [], {}
    for name, task in zip(NAMES, clips):
        link = task["rlink"]
        report = link["artifacts"][0]
        actions.append(dict(name=name, source=report["path"], asset=link["editor"]["asset"]))
        expected[report["path"]] = report["sha256"]
    result = session.operation("motion_editor_playback", project=project, expectedRevision=revision(session, project),
                               actions=actions, expectedSources=expected, blendFrames=OVERLAP)
    info = result["rlink"]["editor"]
    check = session.tool("motion_editor_inspect", project=project, asset=info["asset"])
    frames = sum(t["rlink"]["editor"]["frames"] for t in clips) - OVERLAP * (len(clips) - 1)
    require(info["reloaded"] and info["names"] == list(NAMES) and info["framesChecked"] == frames
            and check["verifiedCollection"]["sha256"] == info["sha256"], "Playback readback mismatch")
    return info


def snapshot(paths):
    return {p: (digest(p), p.stat().st_mtime_ns) for p in paths}


def execute(session, sources, batch):
    studio = session.stage / "studio"
    native = session.stage / "game" / "RuyiMotion"
    room = dict(mode="inside", joint="body", boxMin=[-.48, -.10, -.70], boxMax=[.48, 1.9, 4.20], radiusMetres=.05)
    diagnostic = session.operation("motion_audition", motions=list(sources), space=[room],
                                   expectedSources=sources)["result"]
    require(sorted(c["index"] for c in diagnostic["candidates"]) == list(range(1, 6)) and
            all(c["sha256"] == list(sources.values())[c["index"]-1] for c in diagnostic["candidates"]),
            "Audition candidate mismatch")
    clips, masters = [], []
    for i, (path, sha) in enumerate(sources.items()):
        item = master(session.operation("motion_compose", clips=[dict(source=path)], expectedSources={path: sha},
                                        blender=True, unreal=False))
        if "selection" in batch:
            chosen = batch["selection"]["actions"][i]
            require(chosen["name"] == NAMES[i] and sha == chosen["sha256"] and
                    all(item[key] == chosen[key] for key in ("frames", "fps", "joints")),
                    "Selected clip no longer matches its input order, SHA-256, frame count or skeleton")
        clips.append(deliver(session, item))
        masters.append(item)
    original = assemble(session, clips)
    frozen = snapshot([studio / item["path"] for item in masters] + [studio / path for path in sources]
                      + list(native.glob("*.tscn")) + [session.stage / "game" / "Walker.tscn"])
    require(len(frozen) == 17, "Expected five NPZ pairs, five imports, one set and the character")

    mode = dict(loopMode="travel", groundMetres=0.)
    before = session.operation("motion_analyze", **bound(masters[1]), **mode)["result"]["loop"]
    loop = session.operation("motion_loop", **bound(masters[1]), **mode, searchFrames=6, blendFrames=10,
                             repair=True, blender=True, unreal=False)
    changed = master(loop)
    after = session.operation("motion_analyze", **bound(changed), **mode)["result"]["loop"]
    closure = loop["result"]["loop"]
    require(closure["terminalClosureKey"] and closure["periodFrames"] == changed["frames"] - 1
            and changed["sha256"] != masters[1]["sha256"] and after["rotationGapDegrees"] < .05
            and after["rootGapMetres"] < .0001 and after["rootVelocityGapMetresPerSecond"] < .001
            and after["angularVelocityGapDegreesPerSecond"] < .05 and after["footGapMetres"] < .0001,
            "Walk closure could not be confirmed on the exported master")
    updated = clips.copy()
    updated[1] = deliver(session, changed)
    final = assemble(session, updated)
    full = snapshot(native.glob("*.tscn"))
    require(final["asset"] != original["asset"] and len(full) == 8 and frozen == snapshot(frozen),
            "Single-clip update changed an old source or wrote an unrelated asset")
    retry = assemble(session, updated)
    require(retry["asset"] == final["asset"] and snapshot(native.glob("*.tscn")) == full,
            "Repeated assembly changed files")
    evidence = []
    for i, (name, task) in enumerate(zip(NAMES, updated)):
        item = changed if i == 1 else masters[i]
        report = task["rlink"]["editor"]
        evidence.append(dict(name=name, sourceDigest=item["sha256"],
                             **{k: report[k] for k in ("frames", "sampledFrames", "targetRig")}))
    for task in clips + [updated[1]]:
        require(session.tool("kimodo_status", id=task["id"]) == task, "Stale editor import receipt")
    provenance = batch if "selection" in batch else {"batch": batch}
    proof = dict(**provenance, inputDigests=dict(zip(NAMES, sources.values())),
                 originalMasters=dict(zip(NAMES, (item["sha256"] for item in masters))),
                 updatedMasters={item["name"]: item["sourceDigest"] for item in evidence},
                 narrowRoomDiagnostic=dict(volume=room, passed=[NAMES[row["index"]-1]
                     for row in diagnostic["candidates"] if row["eligible"]],
                     results={NAMES[row["index"]-1]: row["status"] for row in diagnostic["candidates"]}),
                 walk=dict(before=before, after=after, periodFrames=closure["periodFrames"],
                           search=closure["search"], originalFilesUnchanged=True, retryFilesUnchanged=True))
    masters[1] = changed
    return dict(original=original, final=final, clips=evidence, proof=proof,
                masters=[{k: item[k] for k in ("path", "frames", "sha256")} for item in masters])


def produce(job, root, godot, *, selection=None):
    stage = root / "stage"
    game = stage / "game"
    root.mkdir(parents=True)
    game.mkdir(parents=True)
    sources, batch = staged_batch(job, stage) if selection is None else selection.stage(stage)
    for pattern in ("*.py", "*.gd", "models.json"):
        for file in BASE.glob(pattern):
            shutil.copyfile(file, stage / file.name)
    marker = game / "project.godot"
    marker.write_text('config_version=5\n[application]\nconfig/name="Ruyi Five"\n', "utf8")
    run([godot, "--headless", "--path", game, "--script", stage / "test_motion_editor_character.gd"], game)
    run([*PYTHON, stage / "motion_editor.py", "grant", "show", "godot", marker,
         "--editor", godot, "--character", "res://Walker.tscn", "--trust-and-write"], stage)
    session = Session(stage)
    try:
        delivery = execute(session, sources, batch)
    finally:
        session.close()
    save(root / "staged-proof.json", delivery)
    return delivery


def check_engine(editor, game, args, expected=""):
    # Godot can return zero after an import or script error. Check its console as well.
    completed = subprocess.run([editor, "--headless", "--path", game, *args], cwd=game, creationflags=HIDDEN,
                               timeout=120, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace")
    output = completed.stdout
    require(not completed.returncode and "ERROR:" not in output and expected in output, output[-2000:])
    print(editor.name, next((line for line in output.splitlines() if expected and expected in line),
                            "clean import"), flush=True)


def verify_archive(bundle, editors, frames):
    with zipfile.ZipFile(bundle) as archive:
        require(archive.testzip() is None, "Invalid archive")
        for editor in editors:
            # Each launch starts without an editor cache, grant, original model or NPZ.
            with tempfile.TemporaryDirectory(prefix="Ruyi Godot 角色 ") as directory:
                unpacked = Path(directory)
                archive.extractall(unpacked)
                check_engine(editor, unpacked, ["--import"])
                check_engine(editor, unpacked, ["--script", BASE / "test_motion_editor_binding.gd"],
                             "Character skin binding verified")
                check_engine(editor, unpacked, ["--quit-after", "12"],
                             f"Ruyi motion review loaded {frames} native frames, 5 actions")
                check_engine(editor, unpacked, ["--script", BASE / "test_motion_editor_showcase.gd"],
                             "Interactive review verified")


def finish(root, editors, delivery):
    game = root / "stage" / "game"
    original, final = delivery["original"], delivery["final"]
    paths = [f'RuyiMotion/{report["asset"]}.tscn' for report in (original, final)]
    for report, path in zip((original, final), paths):
        require(digest(game / path) == report["sha256"], "Native asset changed before verification")
    readback = None
    for editor in editors:
        check_engine(editor, game, ["--script", BASE / "test_motion_five.gd", "--",
                                    *("res://" + path for path in paths)], "Native animation hashes verified")
        result = json.loads((game / "readback.json").read_text("utf8"))
        if readback is None:
            readback = result
        require(all(result[version][name]["sha256"] == readback[version][name]["sha256"]
                    for version in ("before", "after") for name in (*NAMES, "RuyiSequence")),
                "Unexpected animation hash difference between Godot versions")
    proof = dict(delivery["proof"], nativeTracks=readback)
    for report, key in zip((original, final), ("before", "after")):
        require(readback[key]["RuyiSequence"]["frames"] == report["framesChecked"], "Wrong native frame count")
    review = dict(fps=30, loopAction="Walk", clips=delivery["clips"], **{k: final[k] for k in (
        "names", "framesChecked", "transitions", "seams", "blendFrames", "maxRootStepMetres",
        "rootPeakFrame", "peakRotationDegrees", "rotationPeakFrame", "sha256", "skinnedMeshes")})

    output = root / "Godot"
    output.mkdir()
    templates = ("project.godot", "main.tscn", "review.gd", "hud.gd", "README.md")
    for name in templates:
        shutil.copyfile(BASE / "editor-showcase" / name, output / name)
    shutil.copyfile(game / "Walker.tscn", output / "Walker.tscn")
    shutil.copyfile(game / paths[1], output / "Actions.tscn")
    save(output / "review.json", review)
    save(output / "verification.json", proof)
    selected = "selection" in proof
    origin = "一份已核验的五动作选片清单" if selected else "一个批任务的五个独立动作"
    details = "选片清单、原始交付和候选的摘要" if selected else "批量复用计数"
    with (output / "README.md").open("a", encoding="utf8") as guide:
        guide.write(f"""
## 五段动作与局部修订

本次验收从{origin}开始。先导出完整动作集，再单独修订 Walk。待机、跑步、急停、转身的命名动作保留原始关键帧。连续播放的 RuyiSequence 重新组合了全部片段，每次重叠 {OVERLAP} 帧。

Walk 做了首尾姿势和速度闭合，保留水平行进位移。其周期为 {proof['walk']['periodFrames']} 帧，另有一帧闭合键。独立循环使用时要累计每周期位移，并让播放器只采一次边界帧。审片场景只顺播一次 Walk，结束后从待机重放整段。

`verification.json` 保存{details}、原件与修订母片哈希、Walk 闭合误差和 Godot 命名动作的关键帧哈希。另做了一次 0.96 米宽盒内的候选检查，结果见 narrowRoomDiagnostic。该检查独立于画面中的开阔舞台，只针对原始动画，在源骨架上评估。
""")
    names = templates + ("Walker.tscn", "Actions.tscn", "review.json", "verification.json")
    require(digest(output / "Actions.tscn") == final["sha256"], "Export changed on copy")
    bundle = root / "Ruyi-Motion-2.0-Five-Godot.zip"
    bundle_project(output, names, bundle)
    verify_archive(bundle, editors, review["framesChecked"])
    print(bundle.name, digest(bundle), review["framesChecked"], "frames", flush=True)
    return bundle


def bundle_project(output, names, bundle):
    """Share the dependency and local-data checks across the standard and A/B archives."""
    for name in names:
        content = (output / name).read_text("utf8")
        require(not re.search(r"(?i)(?:\b[a-z]:[\\/]|file:/|/users/|/home/|/tmp/|\.exe\b|\.safetensors\b|"
                              r"api[_-]?key|authorization|generationFingerprint|/studio/jobs/)", content),
                f"Potential local reference in {name}")
        for target in re.findall(r'res://([^"]+)"', content):
            require(target in names, f"Undeclared resource dependency in {name}")
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(output / name, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", type=Path, action="append", required=True,
                        help="Godot executable. Repeat for additional fresh-install readback tests.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--batch", type=Path, help="Finished job in Idle Walk Run Stop Turn order")
    source.add_argument("--selection", type=Path, help="Read-only ruyi.motion.selection.v1 JSON manifest")
    parser.add_argument("--source-root", type=Path, help="Local Motion studio folder containing jobs/")
    parser.add_argument("--foot-lock", action="store_true", help="Also build and compare a second local profile")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the stage and release files")
    args = parser.parse_args()
    editors = [editor.resolve(strict=True) for editor in args.editor]
    if bool(args.selection) != bool(args.source_root):
        parser.error("--selection and --source-root must be supplied together")
    if args.output.anchor.startswith(("//", "\\\\")) or any(":" in p for p in args.output.absolute().parts[1:]):
        parser.error("Use a new local output directory")
    root = args.output.resolve()
    if args.output.absolute() != root or root.exists() or root.is_relative_to(BASE):
        parser.error("Use a fresh output directory outside the engine and source job")
    selection, job = None, None
    if args.selection:
        from verify_motion_selection import Selection
        selection = Selection(args.selection, args.source_root, NAMES)
        if args.foot_lock and any(item["fidelity"] == "contains_estimated_pose"
                                  for item in selection.evidence["actions"]):
            parser.error("Foot-lock comparison requires original motion without estimated video poses")
        input_root = selection.root
    else:
        job = args.batch.resolve(strict=True)
        input_root = job
    if root.is_relative_to(input_root):
        parser.error("The output must be outside the read-only source")
    delivery = produce(job, root, editors[0], selection=selection)
    if selection:
        selection.check()
    finish(root, editors, delivery)
    if args.foot_lock:
        from verify_editor_foot_lock import exercise
        exercise(root, editors, delivery)
    if selection:
        selection.check()


if __name__ == "__main__":
    main()
