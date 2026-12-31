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


def examples():
    return sorted(p.stem for p in (FOLDER.parent / "examples").glob("*.json"))


# What an action without an example of its own can be built like: the example that shows the same contact or the same body.
_NEAREST = {name: example for example, names in {
    "floor-to-table": "pick-up-small-item-floor carry-bucket-one-hand fridge-take-bottle open-chest-and-loot",
    "box-to-other-table": "lift-light-box push-heavy-crate push-cart-and-stop pull-heavy-object-backward",
    "lift-heavy-box-to-shelf": "put-box-down-floor carry-plank-on-shoulder",
    "cup-pick-drink-return": "eat-with-spoon pour-from-kettle",
    "read-bad-news": "type-then-answer-phone",
    "ground-slide": "tie-shoelaces",
    "enter-driver-seat-car": "pull-door-through-and-close",
    "climb-through-window": "wall-vault-one-hand mantle-chest-high-ledge",
    "get-on-bicycle": "get-on-motorbike",
    "turn-with-cape": "turn-around-while-walking",
    "combat-roll-forward": "trip-fall-forward-and-get-up",
    "slip-hook-stagger": "punch-straight dodge-sidestep-left",
    "sword-combo-three-hits": "sword-thrust-one-hand hammer-nail",
    "draw-sword-from-back": "draw-sword chop-wood-axe",
    "present-three-things": "call-wave-point-far listen-react-talk",
    "handshake-pass-cup": "hug-person",
    "pull-up-from-bench": "comfort-hand-on-shoulder",
}.items() for name in names.split()}


def nearest(name):
    """The example to look at for an action that has none of its own, or None where none comes near."""
    return _NEAREST.get(name)


def example(name):
    """One complete request that was rendered and looked at. Without `tool` in it, it is for motion_keyframe."""
    path = FOLDER.parent / "examples" / (name+".json")
    if not _ID.fullmatch(name) or not path.is_file():
        known = ", ".join(examples())
        hint = ""
        if recipe := next((row for row in recipes() if row["id"] == name), None):
            if "example" in recipe:
                hint = f' For {name}, call motion_guide {{"example":"{recipe["example"]}"}}.'
            else:
                hint = f' Adapt the poses from motion_guide {{"actions":["{name}"]}}.'
                if near := nearest(name):
                    hint += f' The nearest example is {near}.'
        raise ValueError(f"No example called {name!r}.{hint} Known: {known}")
    return json.loads(path.read_text("utf8"))


@lru_cache(maxsize=1)
def _whole():
    return [example(name) for name in examples()]


@lru_cache(maxsize=1)
def _names():
    # A shared id selects the editable recipe. example=id always selects the whole request.
    rows = _whole() + recipes()
    return {label.casefold(): row for row in rows for label in (row["id"], row["title"], *row.get("aliases", ()))}


def find(text, count=3):
    """Only a complete name can select poses or supply a duration."""
    if text and count and (row := _names().get(text.strip().casefold())):
        return [row]
    return []


# Group by the action to perform. The same object can occur in several groups.
_SECTIONS = {
    "上车、坐下（座高低于 0.30 m 无现成进法，supercar 为 0.28 m）":
        "enter-driver-seat-car enter-low-car-sit-first enter-high-car-climb-in enter-tight-gap "
        "get-on-bicycle get-on-motorbike sit-down-on-chair low-sofa-sit-and-rise",
    "下车、起身（皮卡踏板示例不适用于需三点支撑的驾驶室爬梯）":
        "exit-driver-seat-car exit-low-car-both-feet exit-high-car-climb-down exit-high-car-to-rear stand-up-from-chair",
    "上下车全程": "car-full-cycle car-full-cycle-low car-full-cycle-high ride-together",
    "上下、翻越": "ladder-climb-up ladder-climb-down stairs-up-and-down wall-vault-one-hand "
                  "mantle-chest-high-ledge climb-through-window gap-jump-running drop-from-2m jump-vertical-land backflip-off-box",
    "门与抽屉（铰链门绕轴，抽屉沿轨道）": "pull-door-through-and-close push-door-enter-light kick-door-open "
                                     "fridge-take-bottle open-low-drawer open-chest-and-loot",
    "拿、搬、放": "pick-up-small-item-floor lift-light-box lift-heavy-box-to-shelf carry-bucket-one-hand "
                  "carry-plank-on-shoulder carry-crate-together put-box-down-floor grip-lift pick-up-cup pot-to-stove floor-to-table box-to-other-table",
    "推拉、工具": "push-heavy-crate pull-heavy-object-backward push-cart-and-stop dig-with-shovel "
                  "chop-wood-axe hammer-nail turn-valve-wheel pull-lever",
    "吃喝、穿戴": "cup-pick-drink-return pour-from-kettle eat-with-spoon wash-hands put-on-trousers-standing "
                  "put-on-backpack put-on-jacket tie-shoelaces",
    "起居、等候": "lie-down-on-bed get-up-from-bed lean-on-wall-and-leave standing-idle-natural wait-impatiently "
                  "type-then-answer-phone read-bad-news-at-desk read-bad-news",
    "走跑、转身、拉伸": "walk-loop run-loop sneak-loop sprint-start-and-stop turn-around-while-walking turn-with-cape "
                       "balance-beam-walk ankle-stretch ankle-wrap",
    "地面、跌倒": "ground-slide crawl-under-low-bar trip-fall-forward-and-get-up slip-backwards get-up-from-floor combat-roll-forward",
    "双人、交接": "handshake hand-item-to-someone receive-item-from-someone handshake-pass-cup hug-person "
                  "comfort-hand-on-shoulder help-someone-up-from-ground pull-up-from-bench drag-unconscious-person",
    "交流、表演": "call-wave-point-far listen-react-talk bow-greeting-east-asian present-and-count present-three-things "
                  "look-over-shoulder-sound startled-by-noise sadness-sink-down-to-sit victory-celebration-jump dance-two-eights",
    "格斗、受击": "punch-straight punch-hook-uppercut kick-front-standing-target shield-block-recoil dodge-sidestep-left "
                  "hit-reaction-light-front knockback-fall-heavy slip-hook-stagger",
    "武器、投掷": "draw-sword draw-sword-from-back sword-slash-two-hand-diagonal sword-thrust-one-hand sword-combo-three-hits "
                  "bow-draw-release rifle-shoulder-aim-recoil spell-cast-two-hand throw-ball-overhand ball-behind-back-spear-throw",
}


def index():
    titles = {r["id"]: r["title"] for r in recipes()}
    for row in _whole():
        name, title = row["id"], row["title"]
        if name in titles and titles[name] != title:
            title = titles[name] + "/" + title
        titles[name] = title + "*"
    return [group + "：" + " · ".join(name + " " + titles[name] for name in ids.split()) for group, ids in _SECTIONS.items()]
