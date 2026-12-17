"""Build an isolated, redistributable-by-owner Godot test project from authorized local NPZ inputs.

Use the installed Motion runtime. The destination and staging directory must be new.
Neither the model nor the machine's grants are copied into the Godot project.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid


BASE = Path(__file__).resolve().parent
PYTHON = [sys.executable, "-I", "-B", "-X", "utf8"]
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(command, cwd):
    subprocess.run(command, cwd=cwd, creationflags=HIDDEN, timeout=600, stdin=subprocess.DEVNULL, check=True)


class Session:
    """Black-box MCP requests against a clean source stage with local editor grants only."""
    def __init__(self, stage):
        self.stage = stage
        self.server = subprocess.Popen([*PYTHON, stage / "plugin.py", "serve"], cwd=stage,
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8",
                                       creationflags=HIDDEN, env={**os.environ, "OMP_NUM_THREADS": "2",
                                                                  "MKL_NUM_THREADS": "2"})
        self.rpc("initialize", protocolVersion="2025-11-25")

    def close(self):
        self.server.stdin.close()
        self.server.wait(timeout=60)
        self.server.stdout.close()

    def rpc(self, method, **params):
        self.server.stdin.write(json.dumps(dict(id=1, jsonrpc="2.0", method=method, params=params)) + "\n")
        self.server.stdin.flush()
        response = json.loads(self.server.stdout.readline())["result"]
        if response.get("isError"):
            raise ValueError(response["content"][0]["text"])
        return response.get("structuredContent", response)

    def tool(self, name, **args):
        return self.rpc("tools/call", name=name, arguments=args)

    def operation(self, name, **args):
        start = time.monotonic()
        args["idempotencyKey"] = uuid.uuid4().hex
        task = self.tool(name, **args)
        while task["state"] == "running" and time.monotonic() - start < 900:
            task = self.tool("kimodo_status", id=task["id"], wait=5)
        print(name, task["id"], task["state"], round(time.monotonic() - start, 2), flush=True)
        if task["state"] != "done":
            raise RuntimeError(task.get("error", "Check the staged job log"))
        if self.tool(name, **args) != task:
            raise RuntimeError("Retry did not bind the original task")
        return task

    def import_clip(self, path, source_digest):
        name = "inbox/" + source_digest + ".npz"
        shutil.copyfile(path, self.stage / "studio" / name)
        clip = self.operation("motion_compose", clips=[dict(source=name)], expectedSources={name: source_digest},
                              blender=True, unreal=False)
        master = next(x for x in clip["rlink"]["artifacts"] if x["role"] == "master")
        state = self.tool("motion_editor_inspect", project="show")
        return self.operation("motion_editor_import", project="show", source=master["path"],
                              expectedSources={master["path"]: master["sha256"]}, expectedRevision=state["revision"])

    def collection(self, entries, blend):
        unique, actions, expected, evidence = {}, [], {}, []
        for name, path in entries:
            print("Clip", name, flush=True)
            key = digest(path)
            if key not in unique:
                unique[key] = self.import_clip(path, key)
            item = unique[key]["rlink"]
            report, artifact = item["editor"], item["artifacts"][0]
            actions.append(dict(name=name, asset=report["asset"], source=artifact["path"]))
            expected[artifact["path"]] = artifact["sha256"]
            evidence.append(dict(name=name, frames=report["frames"], sampledFrames=report["sampledFrames"],
                                 targetRig=report["targetRig"], sourceDigest=key))
        state = self.tool("motion_editor_inspect", project="show")
        result = self.operation("motion_editor_playback", project="show", actions=actions, blendFrames=blend,
                                expectedSources=expected, expectedRevision=state["revision"])
        report = result["rlink"]["editor"]
        current = self.tool("motion_editor_inspect", project="show", asset=report["asset"])
        if current["verifiedCollection"]["sha256"] != report["sha256"] or current["count"] != len(unique):
            raise RuntimeError("Unexpected collection or duplicated source")
        return report, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", required=True, type=Path)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--blend-frames", type=int, default=8)
    parser.add_argument("clips", nargs="+", metavar="Name=path.npz")
    args = parser.parse_args()
    entries = []
    for item in args.clips:
        label, sep, value = item.partition("=")
        if not sep or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,47}", label) or label == "RuyiSequence":
            parser.error("Give each action a short, unique name")
        path = Path(value).resolve(strict=True)
        if path.suffix.lower() != ".npz" or not path.is_file():
            parser.error("Use a full local NPZ motion")
        entries.append((label, path))
    if len({a for a, _ in entries}) != len(entries) or not 2 <= len(entries) <= 24:
        parser.error("Use 2–24 unique action labels")
    stage, output = args.stage.resolve(), args.output.resolve()
    if output.exists() or stage.exists() or stage.is_relative_to(output) or output.is_relative_to(stage):
        parser.error("Use separate, new staging and output directories")
    godot = args.editor.resolve(strict=True)
    stage.mkdir(parents=True)
    for pattern in ("*.py", "*.gd", "models.json"):
        for file in BASE.glob(pattern):
            shutil.copyfile(file, stage / file.name)
    game = stage / "game"
    game.mkdir()
    marker = game / "project.godot"
    marker.write_text('config_version=5\n[application]\nconfig/name="Ruyi Test"\n', "utf8")
    run([godot, "--headless", "--path", game, "--script", stage / "test_motion_editor_character.gd"], game)
    run([*PYTHON, stage / "motion_editor.py", "grant", "show", "godot", marker,
         "--editor", godot, "--character", "res://Walker.tscn", "--trust-and-write"], stage)
    session = Session(stage)
    try:
        report, evidence = session.collection(entries, args.blend_frames)
    finally:
        session.close()
    scene = game / "RuyiMotion" / (report["asset"] + ".tscn")
    if digest(scene) != report["sha256"]:
        raise RuntimeError("Collection changed before copy")
    output.mkdir(parents=True)
    source = BASE / "editor-showcase"
    for name in ("project.godot", "main.tscn", "review.gd", "hud.gd", "README.md"):
        shutil.copyfile(source / name, output / name)
    shutil.copyfile(game / "Walker.tscn", output / "Walker.tscn")
    shutil.copyfile(scene, output / "Actions.tscn")
    data = dict(fps=30, clips=evidence, **{name: report[name] for name in (
        "names", "framesChecked", "transitions", "seams", "blendFrames", "maxRootStepMetres",
        "rootPeakFrame", "peakRotationDegrees", "rotationPeakFrame", "sha256", "skinnedMeshes")})
    (output / "review.json").write_text(json.dumps(data, indent=2) + "\n", "utf8")
    run([godot, "--headless", "--path", output, "--script", stage / "test_motion_editor_showcase.gd"], output)
    print(json.dumps(data, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
