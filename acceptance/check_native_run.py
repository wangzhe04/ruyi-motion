"""Independent check of a disposable native half-speed run. Use trusted test projects only."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_asset_run import read, require, sha


def check_blender(output, asset, names, expected):
    import bpy
    status = bpy.ops.wm.open_mainfile(filepath=str(output), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    require("FINISHED" in status and (scene.frame_start, scene.frame_end) == (1, 61)
            and scene.render.fps / scene.render.fps_base == 30, "Wrong scene range or rate")
    require("Actor" in scene.objects and {"Raise", "Lower"} <= set(bpy.data.actions.keys()), "Original contents missing")
    rig = scene.objects[asset]
    require(len(rig.pose.bones) == 77 and tuple(rig.animation_data.action.frame_range) == (1, 61), "Wrong action")
    peak = 0.
    for i, row in enumerate(expected):
        scene.frame_set(i+1)
        xyz = np.array([tuple(rig.matrix_world @ rig.pose.bones[n].head) for n in names])
        error = float(np.linalg.norm(xyz-row[:, [0, 2, 1]]*[1, -1, 1], axis=1).max())
        require(error <= .0002, "Native Blender pose mismatch")
        peak = max(peak, error)
    return dict(maxPositionErrorMetres=peak, framesChecked=61, originalActions=["Raise", "Lower"],
                newAction=rig.animation_data.action.name)


def check_ue(project, editor, package, source, receipt):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kimodo"))
    from motion_asset_ue import invoke
    from motion_join import worst_feet
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "reloaded.ruyi.json"
        invoke(editor, project / "Arena.uproject", assets=[package], outputs=[dest])
        data = read(dest)
    require(data["meta"]["rootMotion"] and data["meta"]["tracks"] == 85 and data["fps"] == 30
            and len(data["frames"]) == 91 and data["meta"]["rateScale"] == 1, "Wrong UE settings")
    def path(d):
        xy = np.array(d["frames"])[:, d["names"].index("root"), :2]
        return (xy-xy[0])*[1, -1]
    a, b = path(source), path(data)
    expected = np.empty_like(b)
    expected[::2], expected[1::2] = a, (a[:-1]+a[1:])/2
    np.testing.assert_allclose(a[-1], [0, 4.5], atol=1e-5)
    error = float(np.linalg.norm(b-expected, axis=1).max())
    require(error <= .001, "UE path drift exceeds 1 mm")
    np.testing.assert_allclose(receipt["rootReadback"]["deltaXYMetres"], b[-1], atol=.00001)
    names = ["foot_l", "ball_l", "foot_r", "ball_r"]
    feet = np.array(data["frames"])[:, [data["names"].index(n) for n in names], :3]
    metrics = worst_feet(feet[..., [0, 2, 1]].reshape(91, 2, 2, 3), 30)
    require(metrics == receipt["nativeFeet"], "Native foot report mismatch")
    return dict(maxPathErrorMetres=error, framesChecked=len(b), deltaXYMetres=b[-1].tolist(), nativeFeet=metrics)


def movie_check(movie, frames):
    v = cv2.VideoCapture(str(movie))
    try:
        require(abs(v.get(cv2.CAP_PROP_FPS)-30) < .01, "Wrong preview rate")
        count, hashes = 0, set()
        while True:
            ok, image = v.read()
            if not ok:
                break
            hashes.add(hash(image.tobytes()))
            count += 1
        require(count == frames and len(hashes) > 1, "Incomplete or frozen preview")
        return dict(decodedFrames=count, uniqueFrames=len(hashes), sha256=sha(movie))
    finally:
        v.release()


def check(run, editor):
    studio = run / "RuyiMotion/studio"
    project = run / "project"
    ue = (project / "Arena.uproject").is_file()
    before = read(run / "before.json")
    frames, travel, take = (91, 4.5, "MF_Unarmed_Walk_Fwd") if ue else (61, 1.25, "Raise")
    jobs = []
    for job in (studio / "jobs").iterdir():
        if not (job / "request.json").is_file():
            continue
        request, state = read(job / "request.json"), read(job / "status.json")
        if state["state"] == "done":
            for item in state["rlink"]["artifacts"]:
                path = (studio / item["path"]).resolve(strict=True)
                require(path.is_relative_to(studio) and sha(path) == item["sha256"], "Stale artifact")
            jobs.append((job, request["name"], request["args"], state["result"]))

    def hits(name):
        return [(p, a, r) for p, n, a, r in jobs if n == name]

    writes = [(a, r) for p, a, r in hits("motion_editor_import") if "verifyOnlyId" not in a]
    require(len(writes) == 1, "Expected one native write")
    args, receipt = writes[0]
    require(receipt["reloaded"] and receipt["frames"] == frames and receipt["fps"] == 30
            and receipt["tracks"] == (85 if ue else 77), "Invalid native receipt")
    master = studio / args["source"]
    digest = sha(master)
    edit, clip, report = next((p, a["clips"][0], r) for p, a, r in hits("motion_compose")
                              if len(a["clips"]) == 1 and a["clips"][0].get("speed") == .5
                              and sha(p / "motion.npz") == digest)
    original = studio / clip["source"]
    inp, imported = next((a, r) for p, a, r in hits("motion_asset_import") if p == original.parent)
    require(imported["asset"]["meta"]["action"] == take and imported["fps"] == report["fps"] == 30, "Wrong input")
    if ue:
        require(any(p == (studio / inp["source"]).parent and a["alias"] == "walk-fwd"
                    for p, a, r in hits("motion_asset_ue")), "Wrong UE source")
    else:
        require(inp["source"] == "inbox/rehearsal.blend" and hits("motion_asset_inspect"), "Wrong blend")
    with np.load(original, allow_pickle=False) as a, np.load(master, allow_pickle=False) as b:
        x, y = a["root_positions"], b["root_positions"]
        u, v = a["local_rot_mats"], b["local_rot_mats"]
        require(v.shape == (frames, 77, 3, 3) and len(x)*2-1 == frames, "Wrong frame or joint count")
        np.testing.assert_allclose(y[::2], x, atol=1e-5, rtol=0)
        np.testing.assert_allclose(y[1::2], (x[:-1]+x[1:])/2, atol=1e-5, rtol=0)
        np.testing.assert_allclose(v[::2], u, atol=1e-5, rtol=0)
        turn = Rotation.from_matrix((u[:-1].swapaxes(-1, -2) @ u[1:]).reshape(-1, 3, 3))
        half = Rotation.from_rotvec(turn.as_rotvec()/2).as_matrix().reshape(u[:-1].shape)
        np.testing.assert_allclose(v[1::2], u[:-1] @ half, atol=1e-5, rtol=0)
        distance = float(np.linalg.norm((y[-1]-y[0])[[0, 2]]))
        require(abs(distance-travel) < .0001, "Wrong travel")
        posed = b["posed_joints"]
    metrics = next(r["metrics"] for p, a, r in hits("motion_analyze") if sha(studio / a["source"]) == digest)
    preview = next(p for p, a, r in hits("kimodo_review") if r["sourceSha256"] == digest and r["frameCount"] == frames)
    movie = movie_check(studio / "motions" / preview.name / "review.mp4", frames)
    proof = report["exportReadback"]
    require(proof["framesChecked"] == frames and proof["joints"] == 77 and proof["masterSha256"] == digest,
            "Export master mismatch")
    for name in ("full.blend", "source.fbx"):
        info = proof["files"][name]
        require(sha(edit / name) == info["sha256"] and info["maxPositionErrorMetres"] <= .0002, "Stale export")
    asset = receipt["asset"]
    if ue:
        package = "/Game/RuyiMotion/" + asset
        output = project / "Content/RuyiMotion" / (asset + ".uasset")
        require(receipt["package"] == package and editor, "Missing UE editor or package")
        result = check_ue(project, editor, package, read(studio / inp["source"]), receipt)
    else:
        output = project / "RuyiMotion" / (asset + ".blend")
        require(output == project / receipt["projectRelativePath"], "Wrong Blender filename")
        result = check_blender(output, asset, read(edit / "skeleton.json")["names"], posed)
    require(sha(output) == receipt["sha256"], "Changed native file")
    require(all(sha(run / path) == value for path, value in before.items()), "Changed source files")
    content = project / "Content" if ue else project
    added = {f for f in content.rglob("*") if f.is_file() and f.relative_to(run).as_posix() not in before}
    require(added == {output}, "Unexpected project files")
    return dict(take=take, originalFilesChecked=len(before), native=output.relative_to(run).as_posix(),
                frames=frames, fps=30, spanSeconds=(frames-1)/30, masterTravelMetres=distance,
                footSlideMetres=metrics["footSlideMetres"], footSlideFrames=metrics["footSlideFrames"],
                contactCoverage=metrics["contactEvidence"]["coverage"], preview=movie, readback=result,
                nativeSha256=sha(output), exportReadback=proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--editor", type=Path)
    args = parser.parse_args()
    result = check(args.run.resolve(strict=True), args.editor)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False), "utf8")
    print("PASS", result["take"], result["frames"], result["readback"])
