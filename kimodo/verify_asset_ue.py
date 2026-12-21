"""Optional UE 5.9 native regression. Uses the local high-quality character template in a disposable project."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion_asset_ue import invoke

WALK = "/Game/Characters/Mannequins/Anims/Unarmed/Walk"
FWD, BWD = WALK + "/MF_Unarmed_Walk_Fwd", WALK + "/MF_Unarmed_Walk_Bwd"
MESH = "/Game/Characters/Mannequins/Meshes/SKM_Manny_Simple"


def fingerprints(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(path, count, fps):
    data = json.loads(path.read_text("utf8"))
    names, frames, parents = data["names"], data["frames"], data["parents"]
    require(len(set(names)) == len(names) == len(parents), "Bad hierarchy")
    require(len(frames) == count and data["fps"] == fps, "Sample timing changed")
    require(parents[names.index("pelvis")] == names.index("root"), "Missing root")
    require(parents[names.index("hand_l")] == names.index("lowerarm_l"), "Missing hand parent")
    require(data["rest"][names.index("hand_l")][0] > data["rest"][names.index("hand_r")][0], "Handedness")
    for pose in [data["rest"], *frames]:
        require(len(pose) == len(names), "Incomplete pose")
        for row in pose:
            require(len(row) == 7 and abs(math.hypot(*row[3:])-1) < .001, "Invalid rotation")
    return data


def verify(editor, root):
    template = editor.parents[3] / "Templates/TemplateResources/High/Characters/Content/Mannequins"
    if not template.is_dir():
        raise ValueError("Install UE 5.9 Templates and Feature Packs for this regression.")
    project = root / "AssetCheck.uproject"
    project.write_text(json.dumps(dict(FileVersion=3, EngineAssociation="", Plugins=[
        dict(Name=name, Enabled=True) for name in ("PythonScriptPlugin", "EditorScriptingUtilities")])), "utf8")
    content = root / "Content"
    shutil.copytree(template, content / "Characters/Mannequins")
    before = fingerprints(content)
    marker = project.read_bytes()

    names = invoke(editor, project, folder=WALK)
    require(FWD in names and BWD in names and all("/BS_" not in s for s in names), "Unexpected asset list")
    native = root / "native.ruyi.json"
    result = invoke(editor, project, assets=[FWD], outputs=[native])
    full = check(native, 46, 30)
    require(full["meta"]["forceRootLock"] and full["meta"]["rootMotion"], "Root canary flags changed")
    root_index = full["names"].index("root")
    travel = [row[root_index] for row in full["frames"]]
    require(math.dist(travel[0][:3], [0, 0, 0]) < .001
            and math.dist(travel[-1][:3], [0, -4.5, 0]) < .001, "Root travel lost or wrong unit/axis")

    clips = [root / f"clip{i}.ruyi.json" for i in range(2)]
    result.extend(invoke(editor, project, assets=[FWD, BWD], mesh=MESH,
                         start=2, end=17, fps=60, outputs=clips))
    for path in clips:
        data = check(path, 29, 60)
        require(data["meta"]["mesh"] == MESH and len(data["names"]) < len(full["names"]), "Mesh not used")
    sliced = json.loads(clips[0].read_text("utf8"))
    for i, row in enumerate(sliced["frames"][::2]):
        require(math.dist(row[sliced["names"].index("root")][:3], travel[2+i][:3]) < .001, "Crop drift")

    bad = root / "bad.ruyi.json"
    try:
        invoke(editor, project, assets=[MESH], outputs=[bad])
    except ValueError as exc:
        require("Animation Sequence" in str(exc), str(exc))
    else:
        raise AssertionError("Accepted a mesh as an animation")
    require(not bad.exists() and fingerprints(content) == before and project.read_bytes() == marker,
            "Source project assets changed or incomplete output published")
    return dict(assetsFound=len(names), rootTravelMetres=4.5, inputUnchanged=True, samples=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", type=Path, required=True)
    with tempfile.TemporaryDirectory(prefix="ruyi-ue-verify-") as temp:
        print(json.dumps(verify(parser.parse_args().editor.resolve(strict=True), Path(temp)), indent=2))
