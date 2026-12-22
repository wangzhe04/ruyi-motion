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
_FIELDS = {"id", "title", "aliases", "types", "frames", "needs", "objects", "poses", "after", "mistakes", "variants", "example"}


def check(row):
    """Return problems of one recipe. A shipped recipe has none."""
    out = []
    if set(row)-_FIELDS or not _FIELDS-{"variants", "example"} <= set(row):
        return [f"fields must be {sorted(_FIELDS)}"]
    if not _ID.fullmatch(row["id"]):
        out.append("id must be kebab-case")
    for name, low, high, size in (("aliases", 2, 8, 40), ("needs", 2, 6, 90), ("mistakes", 2, 6, 90), ("variants", 0, 4, 90)):
        rows = row.get(name, [])
        if not low <= len(rows) <= high or any(not isinstance(t, str) or not 0 < len(t) <= size for t in rows):
            out.append(f"{name}: {low}-{high} texts of at most {size} characters")
    if any(set(o) != {"name", "size", "height"} for o in row["objects"]) or len(row["objects"]) > 5:
        out.append("objects: at most 5 of {name, size, height}")
    if "example" in row and not (FOLDER.parent / "examples" / (row["example"]+".json")).is_file():
        out.append("example file is missing")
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
        out += [f"plan: {g['kind']} {g['between']}" for g in report["gaps"] if g["must"] or g["kind"] == "even_timing"]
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


_SMALL = {"left", "right", "the", "and", "with", "from", "into", "onto", "then", "his", "her", "its", "their", "for", "person", "someone", "while", "several", "few"}


def _stem(word):
    """walks, walked and walking are one word, and so are carries and carrying."""
    for end in ("ing", "ied", "ies", "ed", "es", "s"):
        if word.endswith(end) and len(word)-len(end) >= 3 and not word.endswith("ss"):
            word = word[:-len(end)]+("y" if end in ("ied", "ies") else "")
            if len(word) > 3 and word[-1] == word[-2] not in "ls":
                word = word[:-1]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def _words(text):
    text = text.lower()
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]+", text))
    return {_stem(w) for w in re.findall(r"[a-z]{3,}", text) if w not in _SMALL} | {chinese[i:i+2] for i in range(len(chinese)-1)}


@lru_cache(maxsize=1)
def _named():
    return [(row, [_words(n) for n in (row["title"], *row["aliases"], row["id"].replace("-", " "))]) for row in recipes()]


def find(text, count=3, near=False):
    """First sieve only: a recipe id, or word overlap with titles and aliases. The caller picks from the index.

    near asks for the recipes that share the rarest words if none is really about this action. One shared word in a long name says nothing:
    a dance step is no way to step into trousers.
    """
    known = {row["id"]: row for row in recipes()}
    if text in known:
        return [known[text]]
    asked, rows = _words(text), []
    for row, names in _named():
        # The added one keeps a short alias with a single hit below a longer name with several.
        best = max(len(asked & n)/(len(n)+1) for n in names)
        if best >= .36:
            rows.append((-best, -len(asked & set().union(*names)), row["id"], row))
    if not rows and near:
        every = [(row, set().union(*names)) for row, names in _named()]
        rare = {w: 1/hits for w in asked if (hits := sum(w in words for _, words in every))}
        close = {row["id"] for row, names in _named() if any(len(asked & n) >= 2 or n and n <= asked for n in names)}
        rows = [(-sum(rare[w] for w in asked & words), len(words), row["id"], row) for row, words in every if asked & words and row["id"] in close]
    return [r[3] for r in sorted(rows, key=lambda r: r[:3])[:count]]


def examples():
    return sorted(p.stem for p in (FOLDER.parent / "examples").glob("*.json"))


def example(name):
    """One complete request that was rendered and looked at. Without `tool` in it, it is for motion_keyframe."""
    path = FOLDER.parent / "examples" / (name+".json")
    if not _ID.fullmatch(name) or not path.is_file():
        known = ", ".join(examples())
        recipe = "" if not any(row["id"] == name for row in recipes()) else (
            f" {name} is a recipe without a whole request: read it with motion_guide {{\"actions\": [\"{name}\"]}} and write the poses from it.")
        raise ValueError(f"No example called {name!r}.{recipe} Known: {known}")
    return json.loads(path.read_text("utf8"))


def index():
    return [f"{row['id']}: {row['title']}" for row in recipes()]
