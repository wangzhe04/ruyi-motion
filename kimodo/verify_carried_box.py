"""Reproduce the 60-frame forward walk door test without loading a model or editor grant."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from verify_editor_showcase import Session, digest
from verify_motion_five import check_engine, require, save


def measure(root, source):
    stage = root / "stage"
    target = stage / "studio" / "inbox" / "walk.npz"
    target.parent.mkdir(parents=True)
    for pattern in ("*.py", "*.gd", "*.json"):
        for file in BASE.glob(pattern):
            shutil.copyfile(file, stage / file.name)
    fingerprint = digest(source)
    shutil.copyfile(source, target)
    require(digest(target) == fingerprint, "Source changed")
    doors = [dict(boxMin=[-.95, 0., 1.75], boxMax=[-.23, 2.1, 1.95]),
             dict(boxMin=[.73, 0., 1.75], boxMax=[1.45, 2.1, 1.95])]
    space = [dict(joint="body", mode="avoid", radiusMetres=.05, **post) for post in doors]
    grip = dict(distanceMetres=.62, toleranceMetres=.09, startFrame=2, endFrame=58)
    results = []
    session = Session(stage)
    try:
        require(session.tool("kimodo_info")["rlink"]["capabilities"]["carriedBox"], "Missing box capability")
        for width, status in ((.6, "passed"), (1.18, "failed")):
            carried = dict(anchor="both-hands", sizeMetres=[width, .28, .36], offsetMetres=[0., 0., .3],
                           startFrame=2, endFrame=58, obstacles=doors)
            item = session.operation("motion_audition", motions=["inbox/walk.npz"], space=space,
                                     criteria=dict(grip=grip, carriedBox=carried),
                                     expectedSources={"inbox/walk.npz": fingerprint})
            task = item["result"]
            candidate, = task["candidates"]
            m = candidate["metrics"]
            require(item["timing"]["modelLoadMs"] == 0 and item["timing"]["gpuQueueMs"] == 0
                    and candidate["sha256"] == digest(target) == fingerprint
                    and candidate["frames"] == 60 and candidate["fps"] == 30
                    and candidate["checks"]["space"] == "passed" and m["gripErrorMetres"] <= grip["toleranceMetres"]
                    and m["carriedBoxMeasuredFrames"] == 56 and task["status"] == candidate["status"] == status,
                    "Source does not reproduce the expected walking example")
            if status == "failed":
                require(task["recommendedIndex"] is None and candidate["issues"][0]["action"] == "review_carried_box"
                        and m["carriedBoxPenetrationMetres"] > .1 and 0 < m["carriedBoxPeakFraction"] < 1,
                        "Expected an independently witnessed crossing between two source frames")
            else:
                require(task["recommendedIndex"] == 1 and m["carriedBoxPenetrationMetres"] == 0,
                        "Compact prop did not fit")
            results.append(dict(box=carried, status=status, metrics={k: v for k, v in m.items()
                                if k.startswith(("carriedBox", "grip", "space"))}))
    finally:
        session.close()
    # Derive the visual proof from the source rotations. Never trust a supplied joint cache.
    import numpy as np
    from compose import skeleton
    from motion_quality import pose_tracks, target_points
    from motion_space import _edges
    sk = skeleton(77)
    with np.load(target, allow_pickle=False) as data:
        tracks = pose_tracks(data["local_rot_mats"], data["root_positions"], sk, 30)
    fk = tracks["posed_joints"]
    # Where the engine measures a hand: the palm. Between two frames the box and the grip follow these points in a straight line.
    hands = np.stack([target_points(tracks, sk, joint) for joint in ("left-hand", "right-hand")], axis=1)
    edges = _edges(sk, "body")
    nodes = sorted({i for edge in edges for i in edge})
    proof = dict(sha256=fingerprint, fps=30, sourceFrames=len(fk), grip=grip, radiusMetres=space[0]["radiusMetres"],
                 edges=[[nodes.index(a), nodes.index(b)] for a, b in edges],
                 hands=hands.tolist(),
                 points=fk[:, nodes].tolist(), scenarios=results)
    save(root / "proof.json", proof)
    return proof


def package(root, editors):
    game = root / "Godot"
    game.mkdir()
    shutil.copyfile(root / "proof.json", game / "proof.json")
    shutil.copyfile(BASE / "test_motion_carried_box.gd", game / "review.gd")
    template = (BASE / "editor-showcase" / "project.godot").read_text("utf8")
    (game / "project.godot").write_text(template.replace("Character Review", "Carried Box"), "utf8")
    (game / "main.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://review.gd" id="1"]\n'
        '[node name="DoorTest" type="Node3D"]\nscript = ExtResource("1")\n', "utf8")
    (game / "README.md").write_text("""# Ruyi Motion 双手道具过门测试

用 Godot 4.5.1 或 4.7.2 导入 project.godot 并运行。空格暂停，左右键逐帧，Home 回到起点。

左右分别是 60 cm 和 118 cm 宽的道具，两者使用同一条真实生成的 30 fps 走路轨迹。门洞净宽 96 cm。源骨架用半径 5 cm 的分段胶囊表示，双掌间距允许 62 ± 9 cm。两种宽度下身体和腕距检查均通过。

道具是固定世界朝向的轴对齐盒，中心位于双掌中点沿世界 Z 轴前移 30 cm 处。只检测源帧 [2,58) 及其内部相邻帧之间的平移。红色标记表示道具与门框重叠，深度是将盒子移出该门框所需的最小平移。手腕连线演示定位关系。这里没有模拟手指抓握、自动旋转、布料或网格碰撞。

proof.json 包含源文件摘要、由局部旋转重新计算的身体路径、检测条件和两次 motion_audition 的测量结果。播放器以四分之一速度播放并短暂停在最大碰撞位置。使用 --headless --path . -- --verify 可独立回读。
""", "utf8")
    bundle = root / "Ruyi-Motion-2.0-Carried-Box-Godot.zip"
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("main.tscn", "project.godot", "review.gd", "proof.json", "README.md"):
            archive.write(game / name, name)
    with zipfile.ZipFile(bundle) as archive:
        for editor in editors:
            with tempfile.TemporaryDirectory(prefix="Ruyi 双手过门 ") as temp:
                folder = Path(temp)
                archive.extractall(folder)
                check_engine(editor, folder, ["--import"])
                check_engine(editor, folder, ["--quit-after", "18"], "Carried box loaded")
                check_engine(editor, folder, ["--quit-after", "18", "--", "--verify"], "Independent check passed")
    print(bundle.name, digest(bundle))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original 60-frame SOMA 77 forward walk NPZ")
    parser.add_argument("--editor", type=Path, action="append", required=True, help="Godot executable")
    parser.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    editors = [item.resolve(strict=True) for item in args.editor]
    if output.exists() or output.is_relative_to(BASE) or output.is_relative_to(source.parent):
        parser.error("Provide a new directory outside the engine and source job")
    output.mkdir(parents=True)
    measure(output, source)
    package(output, editors)
