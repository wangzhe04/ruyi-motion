#!/bin/bash
# Gives recorded answers of the engine under test and of 2.2.0 to older workbench versions and writes summary.txt.
# Call: bash run.sh ENGINE ENGINE22 OUT WORKBENCH...  (ENGINE, ENGINE22: kimodo folders; WORKBENCH: exports, see README.md)
# Needs: Node.js and a Python with the engine's dependencies (PYTHON, default python). Optional FILMS, FILMS22: finished film jobs.
set -u
[ $# -ge 4 ] || { echo "usage: bash run.sh ENGINE ENGINE22 OUT WORKBENCH..."; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
NEW=$1; OLD=$2; OUT=$3; shift 3
mkdir -p "$OUT/tmp"; OUT=$(cd "$OUT" && pwd); export TMPDIR="$OUT/tmp"
# Windows programs need Windows paths.
if command -v cygpath >/dev/null; then export TEMP=$(cygpath -m "$OUT/tmp") TMP=$(cygpath -m "$OUT/tmp"); fi
# The films are the finished film jobs of benchmark runs; nothing is fitted again.
"${PYTHON:-python}" -B -X utf8 "$HERE/all.py" "$NEW" "$OLD" "$OUT" || exit 1
names=()
for w in "$@"; do node "$HERE/compare.js" "$w" "$NEW" "$OUT" && names+=("$(basename "$w")"); done
node "$HERE/summary.js" "$OUT" "${names[@]}" > "$OUT/summary.txt"; echo "differences: $OUT/summary.txt"
