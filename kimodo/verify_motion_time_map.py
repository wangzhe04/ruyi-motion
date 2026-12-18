"""Replay a time map and a rejected edit on the 300-frame continuous wave master.

Use Motion Python with --source <original-job/01/motion.npz> --output <fresh directory>.
Only copies the verified master and its receipt. The original job is never edited.
"""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from motion_hyperlink import checked_status
from runtime_payload import RUNTIME
from verify_editor_showcase import Session, digest
from verify_motion_five import require, save
from verify_motion_gestures import recipe


def spec(keys):
    return dict(startFrame=120, endFrame=240, keys=[dict(frame=x, sourceFrame=y) for x, y in keys])


def prepare(stage, source):
    import json
    origin = source.parents[1]
    require(origin.parent.name == "jobs" and source.name == "motion.npz" and source.parent.name == "01",
            "Supply the generated master under jobs/<id>/01/motion.npz")
    status = json.loads((origin/"status.json").read_text("utf8"))
    receipt = checked_status(origin, status, masters=True)
    name = source.relative_to(origin.parent.parent).as_posix()
    require(receipt["state"] == "done" and receipt["rlink"]["operation"] == "kimodo_generate"
            and len(receipt["rlink"]["artifacts"]) == 1, "Expected a verified one-sample generation")
    item = receipt["rlink"]["artifacts"][0]
    require(item["path"] == name and item["frames"] == 300 and item["fps"] == 30 and item["joints"] == 77,
            "Expected the 300-frame SOMA77 continuous fixture")
    copy = stage/"studio"/name
    copy.parent.mkdir(parents=True)
    for path in (source, origin/"status.json", origin/"delivery.json"):
        shutil.copyfile(path, stage/"studio"/path.relative_to(origin.parent.parent))
    require(checked_status(copy.parents[1], status, masters=True) == receipt, "Copy changed")
    return name, item["sha256"]


def verify(source, output):
    stage = output/"stage"
    output.mkdir(parents=True, exist_ok=False)
    stage.mkdir()
    for filename in (*RUNTIME, "models.json"):
        if filename.endswith((".py", ".gd", ".json")):
            (stage/filename).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE/filename, stage/filename)
    name, fingerprint = prepare(stage, source)
    session = Session(stage)
    summary = dict(source=name, sha256=fingerprint, cases={})
    accepted = [(130, 130), (131, 131), (137, 137.4), (145, 145.6), (155, 156.25),
                (162, 165), (169, 174), (176, 178.5), (181, 178.5), (205, 205)]
    rejected = [(151, 151), (156, 158), (169, 177), (184, 181), (205, 205)]
    motions = {name: fingerprint}
    try:
        require(session.tool("kimodo_info")["rlink"]["capabilities"]["timeMap"], "Missing timeMap")
        for label, keys, guard in (("applied", accepted, "passed"), ("reverted", rejected, "failed")):
            request = dict(clips=[dict(source=name)], timeMap=spec(keys), expectedFrames=300,
                           expectedSources={name: fingerprint}, groundMetres=0., blender=False, unreal=False)
            result = session.operation("motion_compose", **request)
            manifest = result["rlink"]
            master, = [item for item in manifest["artifacts"] if item["role"] == "master"]
            report = master["timeMap"]
            checks = {c["name"]: c["status"] for c in manifest["checks"]}
            require(result["timing"]["modelLoadMs"] == result["timing"]["gpuQueueMs"] == 0
                    and checks["outside_unchanged"] == "passed" and checks["time_map_guard"] == guard
                    and manifest["settings"]["timeMap"] == spec(keys) and manifest["sourceHashes"] == {name: fingerprint}
                    and master["sourceSha256"] == fingerprint and master["frames"] == 300
                    and report == result["result"]["timeMap"] and report["status"] == label,
                    "Incorrect mapping receipt")
            limited = session.tool("kimodo_status", id=result["id"], scope="masters")
            require(limited["rlink"]["artifacts"] == [master]
                    and {c["name"]: c["status"] for c in limited["rlink"]["checks"]}["time_map_guard"] == guard,
                    "Master-only check lost the trial disposition")
            with np.load(source, allow_pickle=False) as a, np.load(stage/"studio"/master["path"], allow_pickle=False) as b:
                for key in ("local_rot_mats", "root_positions"):
                    require(np.array_equal(a[key][:121], b[key][:121]) and np.array_equal(a[key][239:], b[key][239:])
                            and (np.array_equal(a[key], b[key]) == (guard == "failed")), "Outside or reverted poses changed")
                    if guard == "passed":
                        require(np.all(b[key][176:182] == b[key][176]), "Missing fractional-frame hold")
            if guard == "passed":
                require(report["trial"]["doubleSupportFrames"] > report["before"]["doubleSupportFrames"]
                        and report["holdFrames"] == 6 and not report["regressions"], "No support gain")
            else:
                require("maxPenetrationMetres" in report["regressions"], "Deeper penetration was missed")
            motions[master["path"]] = master["sha256"]
            summary["cases"][label] = dict(job=result["id"], status=guard, motion=master["path"])
            save(output/(label+".json"), dict(request=request, status=result))
        request = dict(motions=list(motions), expectedSources=motions, groundMetres=0.,
                       phases=recipe("wave", with_intent=True))
        result = session.operation("motion_audition", **request)
        audition = result["rlink"]["audition"]
        require(audition["recommendedIndex"] == 2 and audition["eligibleCount"] == 3,
                "Original, improved and reverted candidates were not distinguished")
        states = []
        for row in sorted(audition["candidates"], key=lambda r: r["index"]):
            stages = row["phases"]
            require([(p["startFrame"], p["endFrame"]) for p in stages]
                    == [(0, 60), (60, 120), (120, 180), (180, 240), (240, 300)]
                    and stages[0]["metrics"]["steps"] == 2 and stages[4]["gesture"]["status"] == "supported"
                    and row["status"] == "passed", "Timing edit broke the fixed plan")
            brake = stages[2]["intent"]
            states.append(dict(index=row["index"], phaseIntentStatus=row["phaseIntentStatus"], brake=brake["status"],
                               endSpeed=brake["signals"]["endSpeedMetresPerSecond"], score=brake["score"]))
        require([s["brake"] for s in states] == ["conflict", "supported", "conflict"], "Braking cue mismatch")
        save(output/"audition.json", dict(request=request, status=result))
        summary["audition"] = dict(job=result["id"], candidates=states, recommendedIndex=2)
    finally:
        session.close()
    require(digest(source) == digest(stage/"studio"/name) == fingerprint, "Master changed")
    require(len(list((stage/"studio"/"jobs").iterdir())) == 4, "Duplicate job on replay")
    save(output/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    verify(options.source.resolve(strict=True), options.output.resolve())
