"""setup.py <bench> [--engine] : make a clean acceptance bench, or put the committed engine into an existing one.

Machine paths come from bench.json next to this file (copy bench.example.json). Standard library only, so the Python of the Motion runtime is enough.
A bench has its own sessions, jobs, grants, registry and game projects. Nothing outside it is written.
"""
import json, re, shutil, subprocess, sys, tarfile, io
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CHARACTERS = "Templates/TemplateResources/High/Characters/Content/Mannequins"
MESH = "/Game/Characters/Mannequins/Meshes/SKM_Manny_Simple"


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def previewer():
    """The preview component belongs to the runtime, not to the engine. An older one loses a figure that walks far away."""
    cfg = json.loads((HERE / "bench.json").read_text("utf8"))
    wanted = re.search(r'^version = "(.+)"', (REPO / "motion-reference/pyproject.toml").read_text("utf8"), re.M)[1]
    runtime = cfg.get("python") or Path(cfg["motion"]) / "runtime/python.exe"
    found = subprocess.run([str(runtime), "-I", "-c", "from importlib.metadata import version; print(version('ruyi-motion-reference'))"],
                           capture_output=True, text=True).stdout.strip()
    if found != wanted:
        print(f"WARNING: {runtime} has motion-reference {found or 'missing'}, this engine needs {wanted}. See README, previews.")


def engine(bench):
    previewer()
    if git("status", "--short", "--", "kimodo").strip():
        sys.exit("The engine has uncommitted changes. Commit them first, so the run can be repeated.")
    home = bench / "kimodo"
    home.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(home / "guide", ignore_errors=True)
    for old in [*home.glob("*.py"), *home.glob("*.gd"), *home.glob("*.md")]:
        old.unlink()
    with tarfile.open(fileobj=io.BytesIO(git("archive", "HEAD", "kimodo"))) as tar:
        for row in tar.getmembers():
            part = Path(row.name).relative_to("kimodo").parts
            if part and not part[0].startswith(("test_", "verify_", "editor-", "route-")):
                tar.extract(row, bench, filter="data")
    commit = git("rev-parse", "--short", "HEAD").decode().strip()
    (bench / "out").mkdir(exist_ok=True)
    (bench / "out/engine.txt").write_text(commit + "\n")
    for name in ("host.js", "turn.js", "steer.js", "answer.js", "film.py", "view/view.gd", "view/ue_view.py"):
        target = bench / {"view/view.gd": "view/godot/view.gd"}.get(name, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / name, target)
    shutil.copy(HERE / "bench.json", bench / "bench.json")
    print("engine", commit)


def unreal_project(folder, characters):
    (folder / "Config").mkdir(parents=True)
    (folder / "Config/DefaultEngine.ini").write_text("")
    (folder / "RuyiUE.uproject").write_text(json.dumps(dict(
        FileVersion=3, EngineAssociation="5.9", Category="", Description="Isolated Ruyi Motion delivery test",
        Plugins=[dict(Name=n, Enabled=True) for n in ("PythonScriptPlugin", "EditorScriptingUtilities", "ControlRig", "FullBodyIK")]), indent=1))
    shutil.copytree(characters, folder / "Content/Characters/Mannequins")
    (folder / "Content/RuyiMotion").mkdir()


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cfg = json.loads((HERE / "bench.json").read_text("utf8"))
    bench = Path(cfg["benches"]) / sys.argv[1]
    if "--engine" in sys.argv:
        if not (bench / "kimodo").is_dir():
            sys.exit(f"no bench at {bench}")
        return engine(bench)
    motion, python = Path(cfg["motion"]), Path(cfg.get("python") or Path(cfg["motion"]) / "runtime/python.exe")
    characters = Path(cfg["unreal"]) / CHARACTERS
    for need in (python, motion / "models", Path(cfg["godot"]), characters):
        if not need.exists():
            sys.exit(f"missing: {need}")
    if bench.exists():
        sys.exit(f"{bench} exists")
    for part in ("out/shots", "work", "data", "home", "compute", "registry/components", "game",
                 "view/godot/RuyiMotion", "kimodo/studio/inbox", "kimodo/studio/jobs", "kimodo/editor-projects"):
        (bench / part).mkdir(parents=True)
    engine(bench)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(bench / "kimodo/models"), str(motion / "models")], check=True, stdout=subprocess.DEVNULL)
    for game in ("game", "view/godot"):
        shutil.copy(HERE / "view/Walker.tscn", bench / game)
        (bench / game / "project.godot").write_text('config_version=5\n[application]\nconfig/name="Ruyi Hero"\n')
    shutil.copy(HERE / "view/view.tscn", bench / "view/godot")
    # The viewer has its own project: filming must not touch the game the agent delivers to.
    for folder in ("RuyiUE", "view/ue"):
        unreal_project(bench / folder, characters)
    home = str(bench / "kimodo")
    (bench / "registry/components/kimodo.json").write_text(json.dumps(dict(
        schema=1, kind="mcp", id="kimodo", name="Ruyi Motion Engine", version="2.5.0-preview.1",
        run=dict(command=str(python), args=["-I", "-B", "-X", "utf8", str(bench / "kimodo/plugin.py"), "serve"], cwd=home,
                 env=dict(RUYI_COMPUTE_HOME=str(bench / "compute"))))), encoding="utf8")
    grant = f"""
import sys; sys.path.insert(0, {home!r})
from pathlib import Path
import motion_editor as e
e.bind("hero", "godot", Path({str(bench / "game/project.godot")!r}), binary=Path({cfg["godot"]!r}), writable=True, character="res://Walker.tscn", root_motion="travel")
e.bind("unreal", "ue", Path({str(bench / "RuyiUE/RuyiUE.uproject")!r}), binary=Path({cfg["unreal"]!r}) / "Engine/Binaries/Win64/UnrealEditor-Cmd.exe", mesh={MESH!r}, writable=True)
"""
    subprocess.run([str(python), "-I", "-B", "-X", "utf8", "-c", grant], check=True)
    print("bench", bench, "grants", sorted(p.stem for p in (bench / "kimodo/editor-projects").glob("*.json")))


main()
