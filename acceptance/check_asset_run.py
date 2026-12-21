"""Offline judge for the blind Raise half-speed task. Never calls agent tools or creates motion jobs."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def compare(studio, fixture):
    """Use a fresh studio per agent and the untouched original multi-take FBX as fixture."""
    studio = studio.resolve(strict=True)
    source = "inbox/rehearsal.fbx"
    require(sha(studio / source) == sha(fixture), "Original FBX changed")
    runs = []
    for job in (studio / "jobs").iterdir():
        if not (job / "request.json").exists():
            continue
        request = read(job / "request.json")
        require(not request["name"].startswith("motion_editor_"), "Unexpected editor operation")
        state = read(job / "status.json")
        if state["state"] == "done":
            for artifact in state["rlink"]["artifacts"]:
                path = (studio / artifact["path"]).resolve(strict=True)
                require(path.is_relative_to(studio) and sha(path) == artifact["sha256"], "Stale artifact")
            runs.append((job, request["name"], request["args"], state["result"]))

    def one(operation, predicate):
        hits = [(p, r) for p, name, a, r in runs if name == operation and predicate(a, r)]
        require(len(hits) == 1, f"Expected one matching {operation}, got {len(hits)}")
        return hits[0]

    one("motion_asset_inspect", lambda a, r: a["source"] == source)
    original, imported = one("motion_asset_import", lambda a, r: a["source"] == source and
                             r["asset"]["meta"].get("take") == "Actor|Raise")
    raw = (original / "motion.npz").relative_to(studio).as_posix()
    edited, report = one("motion_compose", lambda a, r: len(a["clips"]) == 1 and
                         a["clips"][0]["source"] == raw and a["clips"][0].get("speed") == .5)
    target = (edited / "motion.npz").relative_to(studio).as_posix()
    _, analysis = one("motion_analyze", lambda a, r: a["source"] == target and r["frames"] == 61)
    preview, review = one("kimodo_review", lambda a, r: a["source"] == target and r["frameCount"] == 61)
    require(imported["fps"] == report["fps"] == review["fps"] == 30, "Unexpected sampling rate")
    with np.load(studio / raw, allow_pickle=False) as a, np.load(studio / target, allow_pickle=False) as b:
        x, y = a["root_positions"], b["root_positions"]
        require(x.shape == (31, 3) and y.shape == (61, 3), "Wrong clip length")
        np.testing.assert_allclose(y[::2], x, atol=1e-5, rtol=0)
        np.testing.assert_allclose(y[1::2], (x[1:] + x[:-1]) / 2, atol=1e-5, rtol=0)
        u, v = a["local_rot_mats"], b["local_rot_mats"]
        require(v.shape == (61, 77, 3, 3), "Expected SOMA 77")
        np.testing.assert_allclose(v[::2], u, atol=1e-5, rtol=0)
        turn = Rotation.from_matrix((u[:-1].swapaxes(-1, -2) @ u[1:]).reshape(-1, 3, 3))
        half = Rotation.from_rotvec(turn.as_rotvec() / 2).as_matrix().reshape(u[:-1].shape)
        np.testing.assert_allclose(v[1::2], u[:-1] @ half, atol=1e-5, rtol=0)
        distance = float(np.linalg.norm((y[-1] - y[0])[[0, 2]]))
        require(abs(distance - 1.25) < .0001, "Unexpected travel or scale")
    proof = report["exportReadback"]
    master = sha(studio / target)
    require(master == proof["masterSha256"] == review["sourceSha256"], "Wrong preview or export source")
    require(proof["framesChecked"] == 61 and proof["joints"] == 77, "Missing reload samples")
    for filename in ("full.blend", "source.fbx"):
        info = proof["files"][filename]
        require(sha(edited / filename) == info["sha256"] and info["maxPositionErrorMetres"] <= .0002,
                "Export readback mismatch")
    movie = studio / "motions" / preview.name / "review.mp4"
    video = cv2.VideoCapture(str(movie))
    try:
        require(abs(video.get(cv2.CAP_PROP_FPS) - 30) < .01, "Wrong video fps")
        count, unique = 0, set()
        while True:
            ok, pixels = video.read()
            if not ok:
                break
            count += 1
            unique.add(hashlib.sha256(pixels.tobytes()).digest())
        require(count == 61 and len(unique) > 1, "Preview incomplete or frozen")
    finally:
        video.release()
    metrics = analysis["metrics"]
    require(metrics["footSlideMetres"] > 1 and metrics["contactEvidence"]["coverage"] < .2,
            "Expected sparse slow contacts and a long low-foot slide")
    return dict(take="Actor|Raise", frames=61, fps=30, spanSeconds=2, travelMetres=distance,
                decodedFrames=count, distinctVideoFrames=len(unique), exportReadback=proof,
                footSlideMetres=metrics["footSlideMetres"], slideFramesExclusive=metrics["footSlideFrames"],
                supportCoverage=metrics["contactEvidence"]["coverage"], plantedDriftMetres=metrics["maxContactDriftMetres"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: check_asset_run.py <isolated studio> <original fixture.fbx>")
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False))
