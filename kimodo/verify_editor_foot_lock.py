"""Independent native A/B checks for verify_motion_five.py --foot-lock."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

from verify_editor_showcase import PYTHON, Session, digest, run
from verify_motion_five import (BASE, NAMES, assemble, bound, bundle_project, check_engine, deliver,
                                require, revision, save, snapshot, verify_archive)


def exercise(root, editors, delivery):
    stage = root / "stage"
    game = stage / "game"
    native = game / "RuyiMotion"
    masters = delivery["masters"]
    initial = snapshot([stage / "studio" / m["path"] for m in masters] + list(native.glob("*.tscn"))
                       + [game / "Walker.tscn"])
    run([*PYTHON, stage / "motion_editor.py", "grant", "locked", "godot", game / "project.godot",
         "--editor", editors[0], "--character", "res://Walker.tscn", "--root-motion", "travel",
         "--foot-lock", "--trust-and-write"], stage)
    clips, measurements = [], {}
    session = Session(stage)
    try:
        for name, item in zip(NAMES, masters):
            task = deliver(session, item, "locked")
            report = task["rlink"]["editor"]
            rig = report["targetRig"]
            require(rig["footLock"]["schema"] == "ruyi.motion.foot-lock.v1" and
                    rig["profile"] != delivery["final"]["profile"], "Wrong foot-lock authorization")
            frozen = snapshot(native.glob("*.tscn"))
            check = session.operation("motion_editor_import", project="locked",
                                      expectedRevision=revision(session, "locked"),
                                      verifyOnlyId=task["id"], **bound(item))["rlink"]["editor"]
            require(check["reloaded"] and check["targetRig"] == rig and check["asset"] == report["asset"] and
                    check["sha256"] == report["sha256"] and snapshot(native.glob("*.tscn")) == frozen,
                    f"Verification changed a native file or its measurement for {name}")
            clips.append(task)
            measurements[name] = rig
        final = assemble(session, clips, "locked")
        require(initial == snapshot(initial), "Foot lock changed an input, character or previous native asset")
    finally:
        session.close()
    package(root, editors, final, measurements, masters)


def support_mask(source, item, report):
    frames = item["frames"]
    require(digest(source) == item["sha256"], "Source master changed before contact verification")
    with np.load(source, allow_pickle=False) as data:
        labels = data.get("foot_contacts")
        mask = np.zeros((frames, 2), bool)
        if labels is not None:
            require(labels.shape in ((frames, 4), (frames, 6)), "Unexpected contact evidence")
            mask = (labels.reshape(frames, 2, -1)[:, :, :2] > .5).any(axis=-1)
    return dict(frames=frames, adjustedFrames=report["adjustedFrames"], Left=mask[:, 0].tolist(),
                Right=mask[:, 1].tolist())


def package(root, editors, final, measurements, masters):
    before = root / "Godot"
    stage = root / "stage"
    output = root / "GodotFootLock"
    output.mkdir()
    templates = ("project.godot", "main.tscn", "review.gd", "hud.gd", "README.md")
    for name in templates:
        shutil.copyfile(BASE / "editor-showcase" / name, output / name)
    shutil.copyfile(before / "Walker.tscn", output / "Walker.tscn")
    shutil.copyfile(before / "Actions.tscn", output / "Baseline.tscn")
    shutil.copyfile(stage / "game" / "RuyiMotion" / (final["asset"] + ".tscn"), output / "Actions.tscn")
    old = json.loads((before / "review.json").read_text("utf8"))
    require(digest(output / "Walker.tscn") == digest(stage / "game" / "Walker.tscn") and
            digest(output / "Baseline.tscn") == old["sha256"] and digest(output / "Actions.tscn") == final["sha256"],
            "Changed character or native playback")
    for key in ("names", "framesChecked", "transitions", "blendFrames", "skinnedMeshes"):
        require(old[key] == final[key], f"Mismatched playback metadata {key}")
    old["footLockView"] = False
    data = copy.deepcopy(old)
    data.update(footLockView=True, baselineScene="res://Baseline.tscn", baselineReview="res://baseline.json")
    for key in ("seams", "maxRootStepMetres", "rootPeakFrame", "peakRotationDegrees", "rotationPeakFrame", "sha256"):
        data[key] = final[key]
    masks = {}
    for name, item, clip in zip(NAMES, masters, data["clips"], strict=True):
        rig = measurements[name]
        require(name == clip["name"] and item["sha256"] == clip["sourceDigest"] and
                rig["comparison"]["framesChecked"] == item["frames"] == clip["frames"] and
                rig["profile"] == final["profile"], "A/B clip evidence mismatch")
        lock = rig["footLock"]
        before_drift = clip["targetRig"]["comparison"]["targetDriftMetres"]
        measured = lock["beforeDriftMetres"]
        require(before_drift == measured or (measured is not None and before_drift is not None and
                                              abs(before_drift - measured) < 1e-5),
                "Pre-correction drift differs from independent native readback")
        require(rig["comparison"]["targetDriftMetres"] == lock["afterDriftMetres"],
                "Post-correction drift differs from native readback")
        clip["targetRig"] = rig
        masks[name] = support_mask(stage / "studio" / item["path"], item, lock)
        print(name, lock, flush=True)
    save(output / "review.json", data)
    save(output / "baseline.json", old)
    save(output / "support.json", masks)
    with (output / "README.md").open("a", encoding="utf8") as guide:
        guide.write("""
## 目标脚锁前后对照

按 L 在同一帧切换脚锁版和原版。可先暂停，再拖动至 Walk 或 Turn，观察脚踝并对照右侧单动作读数。脚锁版只有在支撑证据充分且修正能降低漂移时才调整。没有足够证据或修正超限的动作保留原关键帧。这个开关只切换项目内的原生动画，不写文件。

两份动作都来自相同的五个母片，使用同一个角色。Walk 已在两版中做过循环闭合。原版动作和报告分别存放在 `Baseline.tscn` 与 `baseline.json`。脚锁版见 `Actions.tscn` 和 `review.json`。其中 `targetRig.footLock` 记录修正前估算与修正后原生回读结果。独立回读的原版数值可从原版报告的 `targetRig.comparison` 核对。

`support.json` 保存各命名动作的左右脚接触标记和修正帧数。校验程序逐帧核对原生动作，确保仅支持期腿部旋转变化，并检查脚踝和脚趾的高度、朝向与位移上限。连续播放时会额外混合片段边界。右侧面板报告独立动作，不能推断混合后的支撑效果。
""")
    names = templates + ("Walker.tscn", "Actions.tscn", "Baseline.tscn", "review.json", "baseline.json",
                         "support.json")
    proof = json.loads((before / "verification.json").read_text("utf8"))
    if "selection" in proof:
        save(output / "selection.json", {k: proof[k] for k in ("selection", "inputDigests", "updatedMasters")})
        names += ("selection.json",)
    bundle = root / "Ruyi-Motion-2.0-Foot-Lock-Godot.zip"
    bundle_project(output, names, bundle)
    verify_archive(bundle, editors, data["framesChecked"])
    with zipfile.ZipFile(bundle) as archive:
        for editor in editors:
            with tempfile.TemporaryDirectory(prefix="Ruyi 脚锁对照 ") as directory:
                game = Path(directory)
                archive.extractall(game)
                check_engine(editor, game, ["--script", BASE / "test_motion_editor_foot_lock.gd"],
                             "Native foot corrections verified")
    print(bundle.name, digest(bundle), data["framesChecked"], "frames", flush=True)
    return bundle
