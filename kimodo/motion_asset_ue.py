"""Local UE animation reader. Supply trusted editor and project explicitly on the CLI."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(BASE))
import motion_child


def asset_name(path):
    if not isinstance(path, str) or not re.fullmatch(r"/Game(?:/[\w-]+)+", path):
        raise ValueError("Expected /Game/.../Name without extension or object suffix")
    return path


def _command(editor, project, root, request, progress=None):
    """Returns the result and whether the project logged errors.

    UE splits -script at spaces even in quoted paths. Keep paths out of Python source.
    """
    command = [editor, project, "-run=pythonscript",
               "-script=__import__('runpy').run_path(__import__('os').environ['RUYI_ASSET_UE_SCRIPT'],run_name='__main__')",
               "-nullrhi", "-unattended", "-nosplash", "-nop4", "-NoSound", "-nosourcecontrol"]
    path = root / "request.json"
    path.write_text(json.dumps(request, allow_nan=False), encoding="utf8")
    env = motion_child.environment(RUYI_ASSET_UE_REQUEST=str(path),
                                   RUYI_ASSET_UE_SCRIPT=str(BASE / "motion_asset_unreal.py"))
    noisy = False
    try:
        try:
            motion_child.run(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, shared_helpers=True, timeout=900, progress=progress,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.CalledProcessError:
            # UE exits with 1 after any logged error, also one that has nothing to do with this read.
            # The worker writes the response last, so a readable one is complete.
            if not (root / "response.json").is_file():
                raise
            noisy = True
        response = json.loads((root / "response.json").read_text(encoding="utf8"))
        if not isinstance(response, dict) or not response.keys() & {"result", "error"}:
            raise ValueError("Incomplete response")
    except InterruptedError:
        raise
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        raise RuntimeError("UE commandlet failed. Check PythonScriptPlugin, EditorScriptingUtilities, "
                           "project version and Saved/Logs.") from exc
    if "error" in response:
        raise ValueError("UE animation reader: " + response["error"])
    return response["result"], noisy


def invoke(editor, project, *, assets=(), mesh=None, start=0, end=None, fps=None, folder=None, outputs=(), progress=None):
    """Extract one or more named sequences into new files, or list a package folder."""
    editor = Path(editor).resolve(strict=True)
    project = Path(project).resolve(strict=True)
    if not (editor.is_file() and editor.name.lower() == "unrealeditor-cmd.exe"
            and project.is_file() and project.suffix.lower() == ".uproject"):
        raise ValueError("Choose UnrealEditor-Cmd.exe and a .uproject")
    if folder is not None:
        if folder != "/Game":
            asset_name(folder)
        if assets or outputs or mesh is not None or start or end is not None or fps is not None:
            raise ValueError("--list takes no asset, sampling or output arguments")
    elif not 1 <= len(assets) <= 32 or len(assets) != len(outputs):
        raise ValueError("Supply 1–32 assets, each with an output path")
    if mesh is not None:
        asset_name(mesh)
    if (type(start) is not int or start < 0 or end is not None and (type(end) is not int or end <= start)
            or fps is not None and (type(fps) not in (float, int) or not 1 <= fps <= 240)):
        raise ValueError("Expected a zero-based source key range [start,end) and 1–240 output fps")
    request = dict(assets=[asset_name(name) for name in assets], mesh=mesh, start=start, end=end, fps=fps, list=folder)
    paths = [Path(path).absolute() for path in outputs]
    if len(set(paths)) != len(paths):
        raise ValueError("Two assets have the same output name. Extract them separately.")
    for path in paths:
        if not path.name.lower().endswith(".ruyi.json") or os.path.lexists(path):
            raise ValueError("Choose a new .ruyi.json output file")
    # Helpers of a cancelled editor can hold the folder for a moment.
    with tempfile.TemporaryDirectory(prefix="ruyi-ue-read-", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        result, noisy = _command(editor, project, root, request, progress)
        if folder is not None:
            return result
        if [row["asset"] for row in result] != request["assets"]:
            raise RuntimeError("Unexpected UE animation response")
        if noisy:
            for row in result:
                row["warnings"].append(motion_child.PROJECT_ERRORS)
        files = [root / f"{i}.json" for i in range(len(paths))]
        for file in files:
            if file.resolve(strict=True) != file or not file.is_file() or not 0 < file.stat().st_size <= 128 * 1024**2:
                raise ValueError("Invalid UE output or exceeds 128 MiB. Try a shorter window.")
        for file, path in zip(files, paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            with file.open("rb") as source, path.open("xb") as destination:
                shutil.copyfileobj(source, destination)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editor", required=True)
    parser.add_argument("--project", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--asset", action="append", help="/Game/.../Name, repeat for a batch")
    inputs.add_argument("--list", help="list Animation Sequences recursively under /Game/Folder")
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument("--output", help="new .ruyi.json file for one asset")
    destinations.add_argument("--directory", type=Path, help="write <Name>.ruyi.json for each asset")
    parser.add_argument("--mesh", help="optional /Game/.../Mesh sharing the animation skeleton")
    parser.add_argument("--start-frame", type=int, default=0, help="zero-based source key index")
    parser.add_argument("--end-frame", type=int, help="exclusive source key index")
    parser.add_argument("--fps", type=float, help="sample at this rate instead of native cadence")
    args = parser.parse_args()
    if args.list and (args.output or args.directory):
        parser.error("--list prints to stdout")
    assets = args.asset or []
    paths = [args.output] if args.output else []
    try:
        if args.directory:
            paths = [args.directory / (asset_name(name).split("/")[-1] + ".ruyi.json") for name in assets]
        result = invoke(args.editor, args.project, assets=assets, mesh=args.mesh, start=args.start_frame,
                        end=args.end_frame, fps=args.fps, folder=args.list, outputs=paths)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, str(exc) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
