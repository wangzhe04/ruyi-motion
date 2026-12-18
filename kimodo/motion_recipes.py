"""Everyday action recipes: editable key-pose lists with the common sense a person takes for granted."""
import json
import re
from functools import lru_cache
from pathlib import Path

import motion_plan

FOLDER = Path(__file__).with_name("guide") / "actions"
GROUPS = ("home", "carry", "terrain", "combat", "social")
VERSION = "ruyi.motion.recipe.v1"
_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_FIELDS = {"id", "title", "aliases", "types", "frames", "needs", "objects", "poses", "after", "mistakes", "variants"}


def check(row):
    """Return problems of one recipe. A shipped recipe has none."""
    out = []
    if set(row)-_FIELDS or not _FIELDS-{"variants"} <= set(row):
        return [f"fields must be {sorted(_FIELDS)}"]
    if not _ID.fullmatch(row["id"]):
        out.append("id must be kebab-case")
    for name, low, high, size in (("aliases", 2, 8, 40), ("needs", 2, 6, 90), ("mistakes", 2, 6, 90), ("variants", 0, 4, 90)):
        rows = row.get(name, [])
        if not low <= len(rows) <= high or any(not isinstance(t, str) or not 0 < len(t) <= size for t in rows):
            out.append(f"{name}: {low}-{high} texts of at most {size} characters")
    if any(set(o) != {"name", "size", "height"} for o in row["objects"]) or len(row["objects"]) > 5:
        out.append("objects: at most 5 of {name, size, height}")
    places = {t.partition("@")[2] for p in row["poses"] for t in p["support"]+p.get("contacts", [])}-{"ground", ""}
    if places-{o["name"] for o in row["objects"]}:
        out.append(f"places without an object: {sorted(places-{o['name'] for o in row['objects']})}")
    if any("pelvis" not in p for p in row["poses"]):
        out.append("every pose needs pelvis")
    try:
        from jsonschema import validate
        args = {k: row[k] for k in ("frames", "types", "poses")}
        validate(args, dict(type="object", properties=motion_plan.SCHEMA))
        report = motion_plan.plan(args)
        out += [f"plan: {g['kind']} {g['between']}" for g in report["gaps"] if g["must"]]
    except Exception as error:
        out.append("plan: "+str(error).split("\n")[0][:160])
    for p in row["poses"]:
        seated = "pelvis@" in " ".join(p["support"])
        if not seated and {"left-foot@ground", "right-foot@ground"} & set(p["support"]) and p.get("pelvis", [0, 0])[1] > 1.06:
            out.append(f"pose {p['name']}: pelvis above a standing adult")
    return out


@lru_cache(maxsize=1)
def recipes():
    rows = [row for g in GROUPS if (FOLDER/(g+".json")).is_file()
            for row in json.loads((FOLDER/(g+".json")).read_text("utf8"))["recipes"]]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Recipe ids repeat")
    return rows


def _words(text):
    text = text.lower()
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]+", text))
    return set(re.findall(r"[a-z]{3,}", text)) | {chinese[i:i+2] for i in range(len(chinese)-1)}


def find(text, count=3):
    """Deterministic overlap of an action sentence with titles and aliases, best first."""
    asked, rows = _words(text), []
    for row in recipes():
        names = [row["title"], *row["aliases"], row["id"].replace("-", " ")]
        best = max(len(asked & _words(n))/max(1, len(_words(n))) for n in names)
        total = len(asked & set().union(*map(_words, names)))
        if best >= .5 or total >= 3:
            rows.append((-best, -total, row["id"], row))
    return [r[3] for r in sorted(rows, key=lambda r: r[:3])[:count]]
