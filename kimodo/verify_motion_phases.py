"""Replay the 282-frame idle/walk/run/stop/turn fixture over isolated stdio with the Motion runtime.

Use --source <motion.npz> --output <new local directory>. The directory keeps a
copy of the test motion, requests, workers and receipts. No model is sampled.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from motion_phases import digest as plan_digest
from runtime_payload import RUNTIME
from verify_editor_showcase import Session, digest
from verify_motion_five import require, save


def recipe(root):
    points = [dict(frame=i, x=float(root[i, 0]), z=float(root[i, 2])) for i in (56, 82, 106)]
    route = dict(mode="linear", points=points, toleranceMetres=.35)
    return [
        dict(startFrame=0, endFrame=56, intent="idle", criteria=dict(speedMax=.16, stepsMax=0)),
        dict(startFrame=56, endFrame=107, intent="walk",
             criteria=dict(speedMin=1., forwardMinFraction=.6, stepsMin=2, stepsMax=4, trajectoryXZ=route)),
        dict(startFrame=107, endFrame=159, intent="run", criteria=dict(speedMin=3., forwardMinFraction=.6)),
        dict(startFrame=159, endFrame=226, intent="stop", criteria=dict(brakingMinFraction=.7, endSpeedMax=1.)),
        dict(startFrame=226, endFrame=282, intent="turn", criteria=dict(turnMaxDegrees=-75.))]


def verify(source, output):
    require(source.is_file() and source.suffix.lower() == ".npz" and source.stat().st_size < 128*1024**2,
            "Supply a local Motion NPZ")
    output.mkdir(parents=True, exist_ok=False)
    stage = output/"stage"
    name = "inbox/sequence.npz"
    target = stage/"studio"/name
    target.parent.mkdir(parents=True)
    for filename in (*RUNTIME, "models.json"):
        if filename.endswith((".py", ".gd", ".json")):
            (stage/filename).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/filename, stage/filename)
    fingerprint = digest(source)
    shutil.copyfile(source, target)
    require(digest(target) == fingerprint, "Source changed during the copy")
    with np.load(target, allow_pickle=False) as data:
        root = data["root_positions"]
        require(root.shape == (282, 3), "Expected the 282-frame five-action example")
        plan = recipe(root)
    cases = {key: deepcopy(plan) for key in ("accepted", "rejected", "sparse", "short", "conflict")}
    cases["rejected"][1]["criteria"]["trajectoryXZ"]["points"][1]["x"] += 2.
    cases["rejected"][4]["criteria"] = dict(turnMinDegrees=75.)
    cases["sparse"][2]["criteria"]["stepsMin"] = 0
    cases["short"][4]["endFrame"] = 283
    cases["conflict"][2]["intent"] = "idle"
    summary = dict(sha256=fingerprint, frames=282, cases={})
    session = Session(stage)
    try:
        caps = session.tool("kimodo_info")["rlink"]["capabilities"]
        require(all(caps[key] for key in ("stepEvents", "directionalTravel", "motionPhases")),
                "Missing multi-phase audition capabilities")
        for case, phases in cases.items():
            request = dict(motions=[name], expectedSources={name: fingerprint}, groundMetres=0., phases=phases)
            job = session.operation("motion_audition", **request)
            report = job["rlink"]["audition"]
            row, = report["candidates"]
            timing = job["timing"]
            require(timing["modelLoadMs"] == timing["gpuQueueMs"] == 0 and job["result"] == report
                    and report["phasesSha256"] == plan_digest(phases) and report["phaseCount"] == 5
                    and job["rlink"]["sourceHashes"] == request["expectedSources"]
                    and row["sha256"] == fingerprint and row["frames"] == 282 and row["fps"] == 30
                    and job["files"] == [f"jobs/{job['id']}/audition.json"], "Invalid CPU receipt")
            require(report["recommendedIndex"] == (1 if case == "accepted" else None), "Unexpected selection")
            stages = row["phases"]
            if case == "accepted":
                require(report["status"] == "passed" and row["phaseIntentStatus"] == "supported"
                        and stages[1]["metrics"]["stepFrames"] == [60, 69, 85], "Check the five-action fixture")
            elif case == "rejected":
                require(report["status"] == "failed" and stages[1]["issues"][0]["frames"] == [82, 83]
                        and stages[4]["status"] == "failed", "Route or direction failure missed")
            elif case == "sparse":
                require(report["status"] == "inconclusive" and stages[2]["metrics"]["steps"] is None
                        and stages[2]["metrics"]["stepSupportStatus"] == "sparse", "Sparse events became zero")
            elif case == "short":
                require(report["status"] == "inconclusive" and stages[4]["issues"][0]["metric"] == "phaseWindow",
                        "Missing frame treated as success")
            else:
                require(report["status"] == "passed" and row["eligible"] and row["phaseIntentStatus"] == "conflict",
                        "A soft conflict must block selection without changing technical eligibility")
            save(output/(case+".json"), dict(request=request, status=job))
            summary["cases"][case] = dict(status=report["status"], recommendedIndex=report["recommendedIndex"],
                                           phaseIntentStatus=row["phaseIntentStatus"], job=job["id"])
    finally:
        session.close()
    require(digest(source) == digest(target) == fingerprint, "Source changed")
    require(len(list((stage/"studio"/"jobs").iterdir())) == len(cases), "Unexpected duplicate job")
    save(output/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    verify(options.source.resolve(strict=True), options.output.resolve())
