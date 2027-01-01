#!/usr/bin/env bash
# Builds the public Motion ZIP from an export of the engine source and checks it. Offline, Git Bash on Windows.
# Call: bash build-motion.sh <engine source folder> <new or empty output folder> <public 1.2.0 ZIP used as seed> <python 3.11>
# Needs: uv (only as a build front end), python on PATH, and that Python 3.11 with setuptools >= 68. UV_CACHE_DIR may be set.
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: bash build-motion.sh <source> <output> <seed zip> <python 3.11>"; exit 2; }
SRC=$(cygpath -m "$1"); OUT=$(cygpath -m "$2"); SEED=$(cygpath -m "$3"); PY311=$(cygpath -m "$4")
export PYTHONDONTWRITEBYTECODE=1
# The checks must not see the engine that is registered on this computer. A folder of our own, as in run_tests.py.
RUYI_TOOLBOX_HOME=$(cygpath -m "$(mktemp -d)"); export RUYI_TOOLBOX_HOME
trap 'rm -rf "$RUYI_TOOLBOX_HOME"' EXIT
[ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ] && { echo "$OUT is not empty"; exit 1; }
[ "$(sha256sum "$SEED" | cut -d' ' -f1)" = 9d2f93dfea3cd99511d248ac94781b975fa4885e9885f46000c368c897f20256 ] || { echo "wrong seed"; exit 1; }
uv build "$SRC/motion-reference" --wheel --offline --no-build-isolation -p "$PY311" -o "$OUT/wheels" -q
python -X utf8 "$SRC/kimodo/public/build.py" "$OUT" --verified-seed "$SEED"
python -X utf8 - "$SRC" "$OUT" <<'P'
import ast, hashlib, sys, zipfile
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(src / "kimodo"))
import runtime_payload as r
package = out / f"RuyiMotionEngine-{r.version()}-Windows-x64.zip"
z = zipfile.ZipFile(package)
names = z.namelist()
for name in r.RUNTIME:
    if name != "README.md" and z.read("RuyiMotion/" + name) != (src / "kimodo" / name).read_bytes():
        sys.exit("differs from the source: " + name)
modules = {p.stem for p in (src / "kimodo").glob("*.py")}
shipped = {n[:-3] for n in r.RUNTIME if n.endswith(".py")}
for name in sorted(shipped):
    for node in ast.walk(ast.parse((src / "kimodo" / (name + ".py")).read_text("utf8"))):
        used = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
        for module in used:
            if module.split(".")[0] in modules - shipped:
                sys.exit(f"{name}.py needs {module}, which the package does not hold: add it to RUNTIME in runtime_payload.py")
loose = [p.relative_to(src / "kimodo").as_posix() for p in (src / "kimodo/guide").rglob("*.json") if p.relative_to(src / "kimodo").as_posix() not in r.RUNTIME]
print("guide files left out of the package:", loose or "none")
bad = [n for n in names if n.startswith(("RuyiMotion/models/", "RuyiMotion/runtime/", "RuyiMotion/studio/", "RuyiMotion/library/", "gated/"))]
if bad: sys.exit("private or heavy payload: " + bad[0])
sha = hashlib.sha256(package.read_bytes()).hexdigest()
print("OK", package.name, package.stat().st_size, len(names), "entries", sha)
P
(cd "$SRC/kimodo/public" && "$PY311" -I -B -X utf8 test_prepare.py 2>&1 | tail -3)
(cd "$SRC/kimodo" && "$PY311" -I -B -X utf8 -c "import sys,unittest; sys.path[:0]=['.','public']; unittest.main(module='test_motion_distribution')" 2>&1 | tail -3)
cat "$OUT/SHA256SUMS.txt"
