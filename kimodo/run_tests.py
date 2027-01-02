"""Run the tests of the engine and its neighbours, several files side by side. No model, no graphics card, nothing registered.

  python run_tests.py                 the fast group, what every push runs
  python run_tests.py slow --part 1/4 a quarter of the slow group
  python run_tests.py all --jobs 4    everything
  python run_tests.py motion_fit      the files with this text in their name

Every unit is a process of its own, because the tests replace the folder of the studio. A slow file is split into its classes.
"""
import argparse
import ast
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
MOST = 4
# Files that solve many takes, with the seconds they took on a busy desktop with four files side by side. None of the others needed 100.
SLOW = dict(test_motion_keys=1978, test_motion_cast=814, test_motion_gait=778, test_motion_follow=412, test_motion_follow_room_fit=650, test_motion_film=380, test_motion_fit=360, test_motion_interaction=335,
            test_motion_speech=245, test_motion_craft=194, test_motion_surface=172, test_motion_flight=150, test_motion_run=130, test_motion_through=124,
            test_motion_alive=120, test_motion_on_clip=110, test_motion_pipeline=106)
# Tests beside this folder: where they run, and how.
BESIDE = {"reference": (HERE.parent/"motion-reference", ["-m", "unittest", "discover", "-s", "tests"]), "prepare": (HERE/"public", ["-m", "unittest", "test_prepare"]),
          "hyperlink": (HERE.parent/"hyperlink/public", ["-m", "unittest", "test_workbench_motion"])}


def units(group, names=()):
    """(name, folder, arguments of python), what takes longest first."""
    files = sorted(HERE.glob("test_*.py"), key=lambda path: (-SLOW.get(path.stem, 0), path.name))
    rows = []
    for path in files:
        slow = path.stem in SLOW
        if group != "all" and slow != (group == "slow") or path.stem == "test_offline":
            continue                                           # test_offline needs a prepared copy with its models.
        parts = [path.stem]
        if slow:
            parts = [f"{path.stem}.{node.name}" for node in ast.parse(path.read_text("utf8")).body if isinstance(node, ast.ClassDef) and any(
                isinstance(f, ast.FunctionDef) and f.name.startswith("test") for f in node.body)]
        rows += [(part, HERE, ["-m", "unittest", part]) for part in parts]
    # The reference component needs Blender and MediaPipe, so it is asked for by name or with everything.
    rows += [(name, *row) for name, row in BESIDE.items() if group == "all" or group == "fast" and name != "reference"]
    return [row for row in rows if not names or any(text in row[0] for text in names)]


def environment():
    return dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", RUYI_TOOLBOX_HOME=str(Path(tempfile.gettempdir())/"motion-test-registry"))


def run(name, folder, command):
    begun = time.monotonic()
    done = subprocess.run([sys.executable, "-B", "-X", "utf8", *command], cwd=folder, env=environment(), capture_output=True, text=True, encoding="utf8", errors="replace")
    said = done.stderr+done.stdout
    count, skipped = re.search(r"Ran (\d+) test", said), re.search(r"skipped=(\d+)", said)
    return dict(name=name, seconds=round(time.monotonic()-begun, 1), tests=int(count[1]) if count else 0, skipped=int(skipped[1]) if skipped else 0,
                failed=done.returncode != 0 or not count, said=said)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("group", nargs="*", default=["fast"], help="fast, slow, all, or texts of file names")
    cli.add_argument("--jobs", type=int, default=MOST)
    cli.add_argument("--part", help="1/4: the first of four parts")
    cli.add_argument("--times", type=Path, help="write the seconds of every unit to this file")
    args = cli.parse_args()
    sys.stdout.reconfigure(errors="backslashreplace")      # A runner on GitHub prints in cp1252, and a fault is told in the words of any library.
    known = args.group[0] if args.group[0] in ("fast", "slow", "all") else None
    chosen = units(known or "all", args.group[1:] if known else args.group)
    if args.part:
        k, n = map(int, args.part.split("/"))
        chosen = chosen[k-1::n]
    rows, begun = [], time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max(1, min(MOST, args.jobs))) as pool:
        for done in concurrent.futures.as_completed([pool.submit(run, *row) for row in chosen]):
            rows.append(row := done.result())
            print(f"{len(rows)}/{len(chosen)} {'FAILED' if row['failed'] else 'ok':6} {row['seconds']:6.1f} s {row['tests']:4} tests  {row['name']}"+"".join(f"\n    {text}" for text in re.findall(r"(?m)^(?:FAIL|ERROR): (.+)$", row["said"])[:8] if row["failed"]), flush=True)
    for row in rows:
        if row["failed"]:
            print(f"\n{'='*20} {row['name']}\n{row['said'][-6000:]}")
    if args.times:
        args.times.write_text(json.dumps({row["name"]: {k: row[k] for k in ("seconds", "tests", "skipped", "failed")} for row in rows}, indent=1), "utf8")
    failed = [row["name"] for row in rows if row["failed"]]
    print(f"\n{sum(row['tests'] for row in rows)} tests, {sum(row['skipped'] for row in rows)} skipped, {len(failed)} of {len(rows)} units failed, {time.monotonic()-begun:.0f} s"+(
        ": "+", ".join(failed) if failed else ""))
    raise SystemExit(bool(failed) or not rows)


if __name__ == "__main__":
    main()
