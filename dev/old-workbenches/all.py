"""Every step of the comparison that needs Python: records the answers of the engine under test and of 2.2.0, and builds both registrations.
Call: python all.py ENGINE ENGINE22 OUT  (ENGINE and ENGINE22 are kimodo folders); run.sh calls it. FILMS / FILMS22 name folders of finished film jobs.
Needs: a Python with the engine's dependencies. SKIP23=1 or SKIP22=1 leaves one recording out."""
import os, subprocess, sys
from pathlib import Path
if len(sys.argv) != 4 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit(__doc__)
NEW, OLD, OUT = (str(Path(p).resolve()) for p in sys.argv[1:4])
HERE = Path(__file__).resolve().parent
run = lambda name, *args: subprocess.run([sys.executable, "-B", "-X", "utf8", str(HERE/name), *args]).returncode
out = lambda name: str(Path(OUT)/name)
codes = [] if os.environ.get("SKIP23") else [run("record.py", NEW, out("answers-2.3.json"), os.environ.get("FILMS") or "-")]
if not os.environ.get("SKIP22"):
    codes.append(run("record.py", OLD, out("answers-2.2.json"), os.environ.get("FILMS22") or "-", NEW))
codes += [run("reg_build.py", OLD, out("reg-2.2")), run("reg_build.py", NEW, out("reg-2.3"))]
print("exit codes", codes)
raise SystemExit(any(codes))
