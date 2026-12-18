"""Replay CPU auditions of the continuous 300-frame wave and right-arm stop revision.

Pass --source <original NPZ> --revision <revised NPZ> --output <fresh directory>.
The measured clips and every request and receipt stay under the output directory.
"""
import argparse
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


def recipe(gesture, *, hand="right", with_intent=False, edges=(0, 60, 120, 180, 240, 300)):
    criteria = [dict(stepsMin=2, stepsMax=2), dict(speedMin=3.),
                dict(brakingMinFraction=.7), dict(turnMinDegrees=75.)]
    plan = []
    for i, intent in enumerate(("walk", "run", "stop", "turn")):
        stage = dict(startFrame=edges[i], endFrame=edges[i+1], criteria=criteria[i])
        if with_intent:
            stage["intent"] = intent
        plan.append(stage)
    plan.append(dict(startFrame=edges[4], endFrame=edges[5], gesture=gesture, hand=hand))
    return plan


def verify(source, revision, output):
    output.mkdir(parents=True, exist_ok=False)
    stage = output/"stage"
    inbox = stage/"studio"/"inbox"
    inbox.mkdir(parents=True)
    for filename in (*RUNTIME, "models.json"):
        if filename.endswith((".py", ".gd", ".json")):
            (stage/filename).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/filename, stage/filename)
    names = ["inbox/sequence.npz", "inbox/revision.npz"]
    hashes = {}
    files = [source, revision]
    for path, name in zip(files, names):
        require(path.is_file() and path.suffix.lower() == ".npz" and path.stat().st_size < 128*1024**2,
                "Supply the original 300-frame example and its right-arm revision")
        hashes[name] = digest(path)
        dest = stage/"studio"/name
        shutil.copyfile(path, dest)
        require(digest(dest) == hashes[name], "Source changed during copy")
    with np.load(inbox/"sequence.npz", allow_pickle=False) as a, np.load(inbox/"revision.npz", allow_pickle=False) as b:
        for key in ("root_positions", "local_rot_mats"):
            require(len(a[key]) == len(b[key]) == 300 and np.array_equal(a[key][:246], b[key][:246])
                    and np.array_equal(a[key][294:], b[key][294:]), "Revision changed outside frames [246,294)")
    session = Session(stage)
    summary = dict(sources=hashes, cases={})

    def check(label, phases, status, recommendation):
        request = dict(motions=names, expectedSources=hashes, groundMetres=0., phases=phases)
        job = session.operation("motion_audition", **request)
        report = job["rlink"]["audition"]
        require(job["timing"]["modelLoadMs"] == job["timing"]["gpuQueueMs"] == 0
                and report == job["result"] and job["rlink"]["sourceHashes"] == hashes
                and report["phasesSha256"] == plan_digest(phases) and report["phaseCount"] == len(phases)
                and len(report["candidates"]) == 2 and report["status"] == status
                and report["recommendedIndex"] == recommendation, "Unexpected result for "+label)
        for candidate in report["candidates"]:
            require(candidate["sha256"] == hashes[names[candidate["index"]-1]]
                    and candidate["frames"] == 300 and candidate["fps"] == 30, "Incorrect candidate")
        save(output/(label+".json"), dict(request=request, status=job))
        summary["cases"][label] = dict(job=job["id"], status=status, recommendedIndex=recommendation)
        return report["candidates"]

    try:
        caps = session.tool("kimodo_info")["rlink"]["capabilities"]
        require(caps["phaseGestures"] and caps["phaseStepContext"], "Missing phase capabilities")
        for kind, index in (("wave", 1), ("stop-hand", 2)):
            rows = check(kind, recipe(kind), "passed", index)
            require(rows[0]["index"] == index and rows[0]["phaseGestureStatus"] == "supported"
                    and rows[1]["phaseGestureStatus"] != "supported", "Unresolved gesture")
            opposite = check(kind+"_left", recipe(kind, hand="left"), "passed", None)
            require(all(row["phaseGestureStatus"] == "conflict" for row in opposite), "Wrong arm selected")
        strict = check("full_intent", recipe("wave", with_intent=True), "passed", None)
        for row in strict:
            brake = row["phases"][2]
            require(brake["status"] == "passed" and brake["intent"]["status"] == "conflict"
                    and "still_moving" in brake["intent"]["reasons"], "Braking mistaken for a complete stop")
        cut = check("short", recipe("wave", edges=(0, 60, 120, 180, 240, 301)), "inconclusive", None)
        require(all(row["phases"][-1]["gesture"]["reason"] == "window_outside_motion" for row in cut),
                "Missing final frame accepted")
        steps = [dict(startFrame=a, endFrame=b, criteria=dict(stepsMin=0)) for a, b in [(0, 26), (26, 51), (51, 60)]]
        for row in check("boundaries", steps, "passed", 1):
            require([p["metrics"]["stepFrames"] for p in row["phases"]] == [[], [26], [51]]
                    and all(p["metrics"]["stepContext"] == "source_2off_2on_v1" for p in row["phases"]),
                    "Lost or duplicated support event")
    finally:
        session.close()
    require(len(list((stage/"studio"/"jobs").iterdir())) == len(summary["cases"]), "Duplicate worker")
    for name, path in zip(names, files):
        require(hashes[name] == digest(path) == digest(stage/"studio"/name), "Input changed")
    save(output/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--source", "--revision", "--output"):
        parser.add_argument(flag, type=Path, required=True)
    options = parser.parse_args()
    verify(options.source.resolve(strict=True), options.revision.resolve(strict=True), options.output.resolve())
