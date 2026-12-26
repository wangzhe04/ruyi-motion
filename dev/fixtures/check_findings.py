"""Holds every row of findings-rows.json against the limits of the protocol for lists of findings.
Call: python check_findings.py [FILE]   (FILE: by default the findings-rows.json beside this file).
Needs: Python 3 only. Prints what breaks a limit, ends with 1 if anything does."""
import json
import math
import re
import sys
from pathlib import Path

ROWS, BYTES = 64, 24 * 1024
CODE = re.compile(r"[a-z][a-z0-9_.-]{0,47}")
STATUS = {"passed", "failed", "inconclusive", "measured"}


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def line(value, most):
    return isinstance(value, str) and len(value) <= most and value.splitlines() in ([], [value])


def index(value, items):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(items)


def wrong(row, answer):
    """The names of the limits that one row breaks."""
    out = []
    if not (isinstance(row.get("code"), str) and CODE.fullmatch(row["code"])):
        out.append("code")
    if row.get("status") not in STATUS:
        out.append("status")
    if "level" in row and (row["level"] not in ("warning", "note") or row.get("status") != "measured"):
        out.append("level")
    if not line(row.get("text"), 300):
        out.append("text")
    if "of" in row and "source" in row:
        out.append("of and source")
    for key, list_name in (("of", "artifacts"), ("source", "sources")):
        if key in row and not index(row[key], answer.get(list_name, [])):
            out.append(key)
    frames = row.get("frames")
    if "frames" in row:
        if not ("of" in row or "source" in row):
            out.append("frames without of or source")
        if not (isinstance(frames, list) and len(frames) == 2 and all(isinstance(f, int) and f >= 0 for f in frames) and frames[0] <= frames[1]):
            out.append("frames")
            frames = None
    if "at" in row and not (frames and isinstance(row["at"], int) and frames[0] <= row["at"] <= frames[1]):
        out.append("at")
    out += [key for key in ("value", "limit", "before") if key in row and not number(row[key])]
    if "unit" in row and not line(row["unit"], 12):
        out.append("unit")
    args = row.get("args", {})
    if not (isinstance(args, dict) and len(args) <= 6 and all(number(v) or line(v, 80) for v in args.values())):
        out.append("args")
    if "fix" in row and not line(row["fix"], 300):
        out.append("fix")
    return out


def main(path):
    answers = json.loads(Path(path).read_text("utf8"))["answers"]
    rows, broken = 0, []
    for answer in answers:
        found = answer.get("findings", [])
        rows += len(found)
        size = len(json.dumps(found, ensure_ascii=False, separators=(",", ":")).encode("utf8"))
        if len(found) > ROWS or size > BYTES:
            broken.append(f"{answer['job']}: {len(found)} rows, {size} bytes")
        for number_, row in enumerate(found):
            for name in wrong(row, answer):
                broken.append(f"{answer['job']} row {number_}: {name}")
    print(len(answers), "lists,", rows, "rows,", len(broken), "broken")
    for text in broken[:40]:
        print(" ", text)
    return bool(broken)


if __name__ == "__main__":
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
        raise SystemExit(0)
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("findings-rows.json")))
