"""In-place Windows installer. Offline and relocatable. Run via the included Python."""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version as installed_version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from plugin import BASE, HOME, HUB, LOCK, MODELS, VERSION, offline, ready_models

REGISTRY = Path(os.environ.get("RUYI_TOOLBOX_HOME") or Path.home() / ".ruyi-toolbox") / "components"
REFERENCE_VERSION = "0.3.6"


def selfcheck():
    offline()
    if installed_version("ruyi-motion-reference") != REFERENCE_VERSION:
        raise RuntimeError("Ruyi Motion Reference " + REFERENCE_VERSION + " required. Prepare this release again.")
    if Path(sys.executable).resolve() != BASE / "runtime/python.exe":
        raise RuntimeError("Run using the bundled runtime")
    if ready_models() != MODELS:
        raise RuntimeError("Incomplete Kimodo weights")
    if os.name == "nt":
        import ctypes
        try:
            for name in ("msvcp140.dll", "msvcp140_2.dll"):
                ctypes.WinDLL(name)
        except OSError:
            raise RuntimeError("Install VC_redist.x64.exe from RuyiMotion, then retry on this PC.") from None
    if not MODELS:
        return without_models()
    print("Checking local model hashes. This can take a few minutes...", flush=True)
    for repo, item in LOCK.items():
        if repo.startswith("meta-llama/"):
            continue
        name = repo.replace("NousResearch/", "meta-llama/")
        model = HUB / ("models--" + name.replace("/", "--"))
        rev = (model / "refs" / item.get("tag", "main")).read_text("utf8").strip()
        if rev != item["rev"]:
            raise ValueError(f"{repo}: wrong revision")
        for file, (size, expected) in item["files"].items():
            path = model / "snapshots" / rev / file
            if path.stat().st_size != size:
                raise ValueError(f"Incomplete file: {path}")
            with path.open("rb") as stream:
                digest = (hashlib.file_digest(stream, "sha256") if len(expected) == 64 else
                          hashlib.sha1(f"blob {size}\0".encode() + stream.read()))
            if digest.hexdigest() != expected:
                raise ValueError(f"Corrupt file: {path}")
    import torch
    import jsonschema
    import motion_correction  # noqa: F401 - native module smoke test
    import viser
    import compose  # noqa: F401
    for script in ("bake.py", "unreal_import.py"):
        compile((BASE / script).read_bytes(), script, "exec")
    from kimodo.demo import Demo  # noqa: F401 - check the frontend dependencies
    from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel  # noqa: F401
    from huggingface_hub import snapshot_download
    from plugin import TOOLS
    for tool in TOOLS.values():
        jsonschema.Draft202012Validator.check_schema(tool["inputSchema"])
    for model in MODELS:
        snapshot_download("nvidia/" + model, local_files_only=True)
    if not (Path(viser.__file__).parent / "client/build/index.html").exists():
        raise FileNotFoundError("Viser frontend")
    if torch.cuda.is_available():
        print("CUDA", torch.cuda.get_device_name(), torch.ones(1, device="cuda").item())
    else:
        print("CUDA unavailable. CPU inference will be slower.")
    subprocess.run([sys.executable, "-I", "-m", "ruyi_motion_reference", "selfcheck"], check=True)
    for sub in ("jobs", "inbox", "motions"):
        (HOME / sub).mkdir(parents=True, exist_ok=True)
    print("Ruyi Motion Engine offline runtime OK:", len(MODELS), "models.")


def without_models():
    """The installation for people who only solve and export: everything that a job of theirs loads has to be there."""
    import bvhio  # noqa: F401 - this one, glm and SpatialTransform write BVH
    import cv2  # noqa: F401
    import glm  # noqa: F401
    import imageio_ffmpeg
    import jsonschema
    import scipy  # noqa: F401
    import SpatialTransform  # noqa: F401
    import torch  # noqa: F401
    import compose  # noqa: F401
    import motion_correction  # noqa: F401 - native module smoke test
    from kimodo.skeleton import registry  # noqa: F401
    from plugin import TOOLS
    if not Path(imageio_ffmpeg.get_ffmpeg_exe()).is_file():
        raise FileNotFoundError("ffmpeg")
    for tool in TOOLS.values():
        jsonschema.Draft202012Validator.check_schema(tool["inputSchema"])
    # Blender runs in processes of its own, here too.
    subprocess.run([sys.executable, "-I", "-c", "import bpy; print('Blender', bpy.app.version_string)"], check=True)
    for sub in ("jobs", "inbox", "motions"):
        (HOME / sub).mkdir(parents=True, exist_ok=True)
    print("Ruyi Motion Engine offline runtime OK, without models.")


def licences(mcp):
    """What stands in NOTICE.md and LICENSING.md, as rows for the settings page of a workbench. Weights are named only where they are installed."""
    row = lambda part, name, licence: dict(part=part, name=name, licence=licence)  # noqa: E731
    if not mcp:
        return [row("code", "Ruyi Motion Reference", "Apache-2.0"), row("library", "Blender (bpy), MediaPipe, OpenCV, FFmpeg", "Their own licences, see NOTICE.md")]
    models = ready_models()
    rows = [row("code", "Ruyi Motion Engine", "Business Source License 1.1, see LICENSE"), row("library", "Kimodo (NVIDIA)", "Apache-2.0"),
            row("library", "PyTorch, Blender (bpy), OpenCV, FFmpeg and others", "Their own licences, see NOTICE.md and the notices folder")]
    skeletons = [name for name in ("SOMA", "G1") if any(model.startswith("Kimodo-"+name) for model in models)]
    open_ = ([f"Kimodo for the {' and '.join(skeletons)} skeleton{'s' if len(skeletons) > 1 else ''}"] if skeletons else [])+["TMR"]*any(model.startswith("TMR") for model in models)
    if open_:
        rows.append(row("weights", f"{', '.join(open_)} (NVIDIA)", "NVIDIA Open Model License"))
    if any("SMPLX" in name for name in models):
        rows.append(row("weights", "Kimodo-SMPLX-RP-v1 (NVIDIA)", "Non-commercial research only: NVIDIA Internal Scientific Research and Development Model License"))
    if models:
        rows.append(row("weights", "Meta Llama 3 8B Instruct with LLM2Vec adapters", "Meta Llama 3 Community License. Built with Meta Llama 3"))
    return rows


def statement(mcp):
    """What a component says about itself, see "Rules every component states" of the Ruyi workbench. Workbenches before 3.2 skip these fields.

    storesText: a job keeps its request, and that holds the sentences and the words to be spoken. sendsOut: nothing here opens a connection, and offline()
    tells the libraries to stay offline too. An editor that an import starts is a program of the user's own. needs: only the contract. The oldest
    workbench is left out on purpose, because naming one would stop the whole engine there. The reference component does not speak HyperLink."""
    return dict(storesText=True, sendsOut=False, **({"needs": dict(contract=[1, 1])} if mcp else {}), licences=licences(mcp), **(calling() if mcp else {}))


def calling():
    """Which words call this engine, the short rules that a model gets with it, and the tools that only read. The format is registration-v2 of the workbench.

    Ruyi 3.4 and later use them instead of what they have built in, older ones skip them. The words are ordinary ones: somebody walks, sits, picks something up,
    a foot slides. The first tools go by what is asked for: a file, an export, a change of a clip, a loop, or else a new motion. test_registration has the
    sentences that they were chosen for, `node dev/words.js` tries them with a workbench of your own."""
    return json.loads((BASE/"registration.json").read_text(encoding="utf-8"))


def entries():
    # Without models there is no MediaPipe either, which the component for videos needs.
    for mcp in (True, False) if MODELS else (True,):
        name = "kimodo" if mcp else "motion-reference"
        args = ["-I", "-X", "utf8"] + ([str(BASE / "plugin.py"), "serve"] if mcp else
                                       ["-m", "ruyi_motion_reference", "run"])
        item = dict(schema=1, id=name, kind="mcp" if mcp else "worker",
                    name="如意动作引擎 · Ruyi Motion Engine" if mcp else "参考动作 · Blender",
                    version=VERSION if mcp else REFERENCE_VERSION,
                    run=dict(command=sys.executable, args=args, cwd=str(BASE), env={}),
                    registeredAt=datetime.now(timezone.utc).isoformat())
        if mcp:
            item["mcp"] = {"transport": "stdio"}
        else:
            item["protocol"] = "ruyi.motion.v1"
        item.update(statement(mcp))
        yield REGISTRY / (name + ".json"), item


def register(remove=False):
    if not remove:
        import preflight
        # Before minutes of checking the models.
        if found := preflight.occupied(BASE):
            raise SystemExit("\n" + "\n\n".join(found))
        selfcheck()
        REGISTRY.mkdir(exist_ok=True, parents=True)
    planned = []
    for path, item in entries():
        if path.exists():
            try:
                old = json.loads(path.read_text(encoding="utf-8-sig"))
                command = Path(old["run"]["command"])
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid existing registration: {path}") from exc
            if command.resolve() != Path(sys.executable).resolve() and (remove or command.exists()):
                if item["id"] == "kimodo" and not remove:
                    raise RuntimeError(f"Existing Kimodo registration: {path}. Unregister that copy first.")
                print("Keeping existing registration", path)
                continue
        if path.exists() or not remove:
            planned.append((path, item))
    for path, item in planned:
        if remove:
            path.unlink()
            print("Removed", path)
        else:
            with tempfile.NamedTemporaryFile("w", dir=REGISTRY, delete=False, encoding="utf8", newline="\n") as f:
                json.dump(item, f, ensure_ascii=False, indent=2)
            os.replace(f.name, path)
            print("Registered", path)


if __name__ == "__main__":
    {"register": register, "unregister": lambda: register(True), "check": selfcheck}[sys.argv[1]]()
