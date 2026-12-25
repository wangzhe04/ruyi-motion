"""Records an engine's answers to the frozen jobs, to jobs about what is new in 2.3 and to finished film jobs; writes OUT and a copy of its studio beside it.
Call: python record.py ENGINE OUT.json FILMS|- [ENGINE23]  (FILMS: the --keep folder of motion_bench_film.py; ENGINE23: whose test_motion_frozen.py records).
Needs: a Python with the engine's dependencies; no GPU."""
import importlib.util, json, shutil, sys, time, traceback
from pathlib import Path

if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
engine_dir, out, films = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
test = Path(sys.argv[4] if len(sys.argv) > 4 else sys.argv[1]).resolve()/"test_motion_frozen.py"      # the recording code of the test of 2.3
sys.path.insert(0, str(engine_dir))
spec = importlib.util.spec_from_file_location("frozen", test)
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
import numpy as np

plain = dict(blender=False, unreal=False)
fast = dict(source="inbox/walk.npz", sourceFps=60)
extra = {
    "new: fast clip": ("motion_compose", dict(plain, clips=[fast])),
    "new: fast clip, old length": ("motion_compose", dict(plain, clips=[fast], expectedFrames=30)),
    "new: fast join": ("motion_compose", dict(plain, clips=[fast, dict(source="inbox/stand.npz", sourceFps=60)], blendFrames=8)),
    "new: teleport joined": ("motion_compose", dict(plain, clips=[dict(source="inbox/leap.npz")])),
    "new: teleport measured": ("motion_analyze", dict(source="inbox/leap.npz")),
}
rows = {}


def write(version):
    out.write_text(json.dumps(dict(engine=version, answers=rows), ensure_ascii=False, indent=1), "utf8")


def film_jobs(studio, ask):
    import motion_follow as follow
    import motion_follow_solve as solver
    from motion_hyperlink import sha256

    def never(*_, **__):
        raise RuntimeError("a shot would be fitted again")
    solver.solve = never                                   # a finished answer is only told again

    def told(name, readings, previous):
        """The request whose answer the finished job holds: the same notes, cameras and proportions."""
        with np.load(studio.home/previous) as data:
            asked, facts = [json.loads(str(row)) for row in data["asked"]], [json.loads(str(row)) for row in data["facts"]]
            numbers = [int(row[0]) for row in data["shots"]]
        notes = []
        for row in asked:
            notes += [note for note in row["notes"] if note not in notes]
        cameras = [dict(row["camera"], shot=k) for k, row in zip(numbers, asked) if row["camera"]]
        args = dict(source=readings, previous=previous, **{key: value for key, value in dict(notes=notes, cameras=cameras, proportions=asked[0]["proportions"]).items() if value})
        if any(row.get("effort") == "draft" for row in facts):
            args["effort"] = "draft"
        try:
            ask(name, "motion_follow", args)
        except Exception as error:
            print(name, "NOT RECORDED:", str(error)[:300], flush=True)

    for case in sorted(Path(films).iterdir()):
        previous = f"inbox/film-{case.name}-previous.npz"
        shutil.copyfile(case/"inbox/film.npz", studio.home/f"inbox/film-{case.name}.npz")
        shutil.copyfile(case/"jobs"/("0"*31+"1")/"solution.npz", studio.home/previous)
        told("film: "+case.name, f"inbox/film-{case.name}.npz", previous)
    # The finished answer of the walking film again, with a camera that pans by 20 degrees.
    with np.load(Path(films)/"walk/inbox/film.npz") as data:
        readings = {key: data[key] for key in data.files}
    count, f = len(readings["frames"]), float(max(readings["size"]))
    push = np.tile(np.eye(3), (count, 1, 1))
    push[:, 0, 2] = f*np.tan(np.radians(np.linspace(0, 20, count)))
    readings["steady"] = push @ readings["steady"] if "steady" in readings else push
    np.savez(studio.home/"inbox/pan.npz", **readings)
    source = Path(films)/"walk/jobs"/("0"*31+"1")/"solution.npz"
    with np.load(source) as data:
        old = str(data["readings"])
    answers, asked = follow.load_answers(source, old, follow.load(Path(films)/"walk/inbox/film.npz")["shots"])
    follow.save_answers(studio.home/"inbox/pan-previous.npz", sha256(studio.home/"inbox/pan.npz"), answers, asked)
    told("film: walk, camera pans", "inbox/pan.npz", "inbox/pan-previous.npz")


failed = False
with frozen.Studio(engine_dir) as studio:
    data = frozen.clip(speed=.9, cycles=2)
    data["root_positions"][30:, 2] += .8                    # the character teleports
    np.savez(studio.home/"inbox/leap.npz", **data)

    def ask(name, tool, args):
        began = time.monotonic()
        answer = frozen.still(studio.ask(name, tool, args))
        rows[name] = dict(tool=tool, answer=answer)
        write(studio.plugin.VERSION)
        print(name, answer.get("state"), answer.get("error", "")[:200] if answer.get("state") != "done" else "", f"{time.monotonic()-began:.1f}s", flush=True)
    for name, (tool, args) in {**frozen.requests(), **extra}.items():
        ask(name, tool, args)
    if films != "-":
        try:
            film_jobs(studio, ask)
        except Exception:
            traceback.print_exc()
            failed = True
    print("engine", studio.plugin.VERSION, Path(studio.plugin.__file__).parent, len(rows), "answers")
    keep = out.with_name("engine-"+out.stem.split("-")[1])/"studio"      # the files of the jobs
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(studio.home, keep)
raise SystemExit(failed)
