"""Replay optional stop advice and an explicit compose on the continuous 300-frame wave master.

Use Motion Python with --source <original-job/01/motion.npz> --output <fresh directory>.
The original, advisory, retimed and verification receipts all stay in the isolated stage.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from runtime_payload import RUNTIME
from verify_editor_showcase import Session, digest
from verify_motion_five import require, save
from verify_motion_time_map import prepare


def phases():
    return [dict(startFrame=0, endFrame=60, intent="walk", criteria=dict(stepsMin=2, stepsMax=2)),
            dict(startFrame=60, endFrame=120, intent="run"),
            dict(startFrame=120, endFrame=180, intent="stop"),
            dict(startFrame=180, endFrame=240, intent="turn", criteria=dict(turnMinDegrees=65., turnMaxDegrees=105.)),
            dict(startFrame=240, endFrame=300, gesture="wave", hand="right")]


def verify(source, output):
    output.mkdir(parents=True, exist_ok=False)
    stage = output/"stage"
    stage.mkdir()
    for filename in (*RUNTIME, "models.json"):
        if filename.endswith((".py", ".gd", ".json")):
            (stage/filename).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/filename, stage/filename)
    name, fingerprint = prepare(stage, source)
    original = dict(motions=[name], groundMetres=0., phases=phases(), expectedSources={name: fingerprint})
    auth = dict(startFrame=120, endFrame=240, maxRootOffsetMetres=.35)
    session = Session(stage)
    summary = dict(source=name, sha256=fingerprint, jobs={})

    def run(label, request, tool="motion_audition"):
        state = session.operation(tool, **request)
        require(state["timing"]["modelLoadMs"] == state["timing"]["gpuQueueMs"] == 0
                and state["rlink"]["sourceHashes"] == request["expectedSources"], "Invalid CPU source receipt")
        save(output/(label+".json"), dict(request=request, status=state))
        summary["jobs"][label] = state["id"]
        if tool == "motion_audition":
            require(state["files"] == [f"jobs/{state['id']}/audition.json"]
                    and state["rlink"]["audition"] == state["result"], "Advice must not write an animation")
        return state["rlink"]

    try:
        caps = session.tool("kimodo_info")["rlink"]["capabilities"]
        require(caps["timeMap"] and caps["suggestTimeMap"], "Timing advice unavailable")
        proposed = run("proposal", dict(original, suggestTimeMap=auth))["audition"]
        hint = proposed["timeMapSuggestion"]
        require(hint["status"] == "proposed" and hint["phaseIndex"] == 3 and hint["advisoryOnly"]
                and hint["sourceSha256"] == fingerprint and hint["authorization"] == auth
                and hint["rechecked"] and 1 <= hint["trialCount"] <= 6 and proposed["recommendedIndex"] is None,
                "A hypothetical retiming must not override the original audition")
        for label, reason in (("tight", "offset_limit"), ("left", "other_conflict"), ("turn", "constraints_unmet")):
            req = deepcopy(dict(original, suggestTimeMap=auth))
            if label == "tight":
                req["suggestTimeMap"]["maxRootOffsetMetres"] = .02
            elif label == "left":
                req["phases"][-1]["hand"] = "left"
            else:
                req["phases"][3]["criteria"]["turnMaxDegrees"] = 97.3
            unavailable = run(label, req)["audition"]["timeMapSuggestion"]
            require(unavailable["status"] == "unavailable" and unavailable["reason"] == reason
                    and unavailable["rechecked"] == (label == "turn") and "timeMap" not in unavailable,
                    "Invalid rejection of "+label)
        compose = dict(clips=[dict(source=name)], expectedSources={name: fingerprint}, expectedFrames=300,
                       timeMap=hint["timeMap"], groundMetres=0., blender=False, unreal=False)
        manifest = run("applied", compose, "motion_compose")
        master, = [row for row in manifest["artifacts"] if row["role"] == "master"]
        checks = {row["name"]: row["status"] for row in manifest["checks"]}
        require(checks["time_map_guard"] == checks["outside_unchanged"] == "passed"
                and master["timeMap"]["status"] == "applied" and master["sourceSha256"] == fingerprint
                and master["timeMap"]["maxRootOffsetMetres"] == hint["maxRootOffsetMetres"], "Advice not reproducible")
        new = dict(original, motions=[master["path"]], expectedSources={master["path"]: master["sha256"]})
        checked = run("review", new)["audition"]
        row, = checked["candidates"]
        brake = row["phases"][2]["intent"]
        require(checked["phasesSha256"] == proposed["phasesSha256"] and checked["recommendedIndex"] == 1
                and checked["reviewRequired"] and row["status"] == hint["trialStatus"] == "passed"
                and row["phaseGestureStatus"] == hint["phaseGestureStatus"] == "supported"
                and row["phaseIntentStatus"] == hint["phaseIntentStatus"] == "weak"
                and brake["status"] == hint["after"]["status"] == "supported" and brake["score"] == hint["after"]["score"]
                and brake["signals"]["endSpeedMetresPerSecond"] == hint["after"]["endSpeedMetresPerSecond"]
                and brake["signals"]["brakingFraction"] == hint["after"]["brakingFraction"],
                "Replayed motion differs from the predicted stop")
        summary.update(before=hint["before"], after=hint["after"], finalStatus=row["status"],
                       phaseIntentStatus=row["phaseIntentStatus"], phasesSha256=checked["phasesSha256"])
    finally:
        session.close()
    require(digest(source) == digest(stage/"studio"/name) == fingerprint, "Original changed")
    require(len(list((stage/"studio"/"jobs").iterdir())) == 1+len(summary["jobs"]), "Unexpected duplicate job")
    save(output/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    verify(options.source.resolve(strict=True), options.output.resolve())
