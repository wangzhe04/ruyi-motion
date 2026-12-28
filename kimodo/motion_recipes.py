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


# Keep particles here, before stemming. In 车上下来 the first 上 is a location,
# and in 关上 it completes the verb. Neither means climbing aboard.
_RIDE = r"(?=(?:[^上下，。 ]{0,3}车(?!门)|马|皮卡|巴士|公交|驾驶室|床))"
_OPPOSITES = (
    (("in", r"\b(?:(?:get|got|go|climb|step|walk|jump|hop|slide|sit)\w* in|into|enter(?:s|ed|ing)?|board(?:s|ed|ing)?)\b|进|登车"),
     ("out", r"\b(?:out|exit(?:s|ed|ing)?|leave|leaves|leaving|alight\w*)\b|出[来去门]|[走跨爬驶]出|离开|出"+_RIDE)),
    (("up", r"\b(?:up|upstairs|ascend\w*)\b|往上|向上|上去|上来|爬上|登上|上楼|上梯|上台阶"),
     ("down", r"\b(?:down|downstairs|descend\w*)\b|往下|向下|下去|下来|下到|爬下|走下|下楼|下梯|下台阶")),
    (("on", r"\b(?:on|onto|mount(?:s|ed|ing)?)\b|[跨坐骑穿背]上|(?:上下|(?<!关)上)"+_RIDE),
     ("off", r"\b(?:off|dismount\w*)\b|脱下|卸下|跨下|下"+_RIDE)),
    (("open", r"\bopen(?:s|ed|ing)?\b|[打拉推踢踹]开|开[门灯箱]|开车门|开启"),
     ("close", r"\b(?:clos(?:e[sd]?|ing)|shut(?:s|ting)?)\b|关[上闭好紧门灯箱了]|关车门|关冰箱|关抽屉|带上门|合上")),
    (("pick", r"\b(?:pick(?:s|ed|ing)?\b[^,.]{0,32}\bup|lift\w*)\b|[拿捡提搬抬抱举端]起"),
     ("put", r"\b(?:(?:put|set)(?:s|ting)?\b[^,.]{0,32}\bdown|lower\w*)\b|放(?:下|回|到?地上)|搁下")),
)

# Words for a kind can occur in an action, a kit name or a place of support.
_KINDS = {
    "high": r"\b(?:truck|lorry|van|pickup|bus|high car|high cab)\b|卡车|货车|皮卡|面包车|工程车|公交车?|巴士|大客车|高车|高驾驶室",
    "low": r"\b(?:low car|sports car|supercar)\b|跑车|低矮的?车|低车",
    "vehicle": r"\b(?:car|vehicle|sedan|suv|cab)\b|轿车|汽车|车辆|驾驶[座室]|车门|[上下进出]车|从车上|车里",
    "bike": r"\b(?:bike|bicycle|motorbike|motorcycle)\b|自行车|单车|摩托",
    "horse": r"\b(?:horse|pony|saddle|stirrup)\b|[骑上下]马|马背|马鞍",
    "ladder": r"\b(?:ladder|rung\d*)\b|(?<!楼)梯子|[上下爬]梯|横档",
    "stairs": r"\b(?:stairs?|staircase|upstairs|downstairs|tread\d*|(?:up|down) (?:the )?steps)\b|楼梯|[上下]楼|台阶",
    "bath": r"\b(?:bathtub|bath|tub)\b|浴缸|浴盆",
    "seat": r"\b(?:chair|sofa|couch|bench|stool|barstool|armchair)\b|椅|沙发|凳",
    "bed": r"\bbed\b|床",
    "door": r"\bdoor\b|门",
    "box": r"\b(?:box|crate|carton)\b|箱子|[轻重纸木]箱",
    "tray": r"\btray\b|托盘|餐盘",
}


def kinds(text):
    found = {key for key, pattern in _KINDS.items() if re.search(pattern, text, re.I)}
    if found & {"high", "low"}:
        found.add("vehicle")
    return found


def directions(text):
    return {name for pair in _OPPOSITES for name, pattern in pair if re.search(pattern, text, re.I)}


def _lexical(text, near):
    """Word overlap with titles and aliases.

    near asks for the recipes that share the rarest words if none is really about this action. One shared word in a long name says nothing:
    a dance step is no way to step into trousers.
    """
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
    return [r[3] for r in sorted(rows, key=lambda r: r[:3])]


_VARIANTS = {
    "high": ("enter-high-car-climb-in", "exit-high-car-climb-down", "car-full-cycle-high"),
    "low": ("enter-low-car-sit-first", "exit-low-car-both-feet", "car-full-cycle-low"),
    "vehicle": ("enter-driver-seat-car", "exit-driver-seat-car", "car-full-cycle"),
}


def _boarding(way):
    for inward, outward in (("in", "out"), ("on", "off"), ("up", "down")):
        if inward in way or outward in way:
            return inward in way, outward in way
    return False, False


def _directed(text, matches, known):
    things, way = kinds(text), directions(text)
    entering, leaving = _boarding(way)
    if "vehicle" in things and not way & {"pick", "put"}:
        if entering or leaving:
            start, end, cycle = next(v for key, v in _VARIANTS.items() if key in things)
            if entering and re.search(r"\b(?:tight|narrow) gap\b|车位很窄|窄缝", text, re.I):
                start = "enter-tight-gap"
            if entering:
                return [dict(known["enter-driver-seat-car"], example=cycle if leaving else start)]
            return [dict(known["exit-driver-seat-car"], example=end)]
        if "door" in things:
            return []
    if "bed" in things:
        lie, rise = bool(way & {"in", "on", "down"}), bool(way & {"out", "off", "up"})
        if lie != rise:
            return [known["lie-down-on-bed" if lie else "get-up-from-bed"]]
    if "stairs" in things and way & {"up", "down"}:
        return [known["stairs-up-and-down"]]
    if "ladder" in things and entering != leaving:
        return [known["ladder-climb-down" if leaving else "ladder-climb-up"]]
    if "box" in things and ("pick" in way) != ("put" in way):
        if "put" in way:
            return [known["put-box-down-floor"]]
        heavy = re.search(r"heavy|shelf|重|架", text, re.I)
        return [known["lift-heavy-box-to-shelf" if heavy else "lift-light-box"]]

    # A recipe that starts by opening something is not a way to just close it.
    omit = set()
    if "close" in way and not way & {"open", "in"} and not re.search(r"拉门并|拿东西|walk through", text, re.I):
        omit.update(("kick-door-open", "push-door-enter-light", "pull-door-through-and-close",
                     "open-low-drawer", "open-chest-and-loot", "fridge-take-bottle"))
    if "off" in way or "down" in way:
        omit.update(("get-on-bicycle", "get-on-motorbike", "put-on-jacket", "put-on-backpack", "put-on-trousers-standing"))
        omit.add("push-door-enter-light")
    if "out" in way:
        omit.update(("lie-down-on-bed", "climb-through-window", "push-door-enter-light", "pull-door-through-and-close"))
    if "bed" not in things and text.strip().lower() != "get up":
        omit.add("get-up-from-bed")
    if "put" in way and "pick" not in way:
        omit.update(("lift-light-box", "lift-heavy-box-to-shelf", "pick-up-small-item-floor", "cup-pick-drink-return"))
    if "box" not in things and "重物" not in text:
        omit.add("put-box-down-floor")
    if things & {"bath", "horse", "tray"}:
        omit.update(("get-on-bicycle", "get-on-motorbike", "put-on-trousers-standing", "walk-loop"))
    if "door" in things and "open" in way and not re.search(r"kick|force|踹|踢", text, re.I):
        omit.add("kick-door-open")
        if not matches:
            return [known["pull-door-through-and-close"]]
    return [row for row in matches if row["id"] not in omit]


def find(text, count=3, near=False, brief=False):
    """Direct ids always give the complete recipe. Newly inferred matches can be references."""
    known = {row["id"]: row for row in recipes()}
    if text in known:
        return [known[text]]
    matches = _lexical(text, near)
    rows = _directed(text, matches, known)[:count]
    if brief:
        # A whole new pose list can dwarf the original answer. Keep a reference
        # and name the actual variant instead of describing a sedan for a truck.
        rows = [row if row in matches[:count] else _reference(row) for row in rows]
    return rows


def _reference(row):
    if "example" in row:
        return dict(id=row["id"], title=example(row["example"])["title"], example=row["example"])
    return dict(id=row["id"], title=row["title"])


_SENSE = {
    "load-sense": ({"box", "tray"}, r"\b(?:heavy|load|lift|carry|carrying|held|holding|suitcase|bucket|luggage)\b|重物|负重|沉重|搬|扛|抬箱|端着|抱着|提着|拿着|行李"),
    "terrain-sense": ({"stairs", "ladder", "bath", "high", "horse", "bike"}, r"\b(?:steps?\d*|height|ledge|ramp|platform|slope|cliff|curb|climb|narrow)\b|高处|高度|高台|平台|攀爬|踏板|斜坡|跳下|狭窄"),
    "social-sense": (set(), r"\b(?:partner|friend|someone|another|other person|people|together|handshake|handover|hug|opponent)\b|对方|别人|两人|另一个|同伴|握手|递给|拥抱|搀扶|对手"),
    "impact-sense": (set(), r"\b(?:hit|blow|punch|kick|strike|attack|impact|recoil|knockback|stagger|dodge|block)(?:es|s|ed|ing)?\b|拳|击|踢|挨打|打中|格挡|闪避|挥剑"),
    "home-sense": ({"seat", "bed", "door"}, r"\b(?:table|furniture|desk|drawer|cabinet|shelf|cupboard|fridge|counter|kitchen)\b|家具|桌|抽屉|柜|冰箱|厨房"),
}


def sense_topics(text, things):
    return [topic for topic, (keys, pattern) in _SENSE.items()
            if things & keys or re.search(pattern, text, re.I)]


# Expand object names to the words used for their physical constraints in the guide.
_CUES = {
    "bath": "跨过 门槛 前脚 后脚 鞋尖 远沿 支撑脚 抬脚", "seat": "座位 座沿 坐下 转身",
    "tray": "手持物 双手 两手间距 走路 转弯 步子短", "box": "箱子 重物", "door": "门扇 把手",
    "vehicle": "车门 脚舱", "high": "高驾驶室 踏板 三处不动", "low": "很低的车 坐垫",
    "stairs": "台阶 楼梯", "ladder": "爬梯 横档",
    "up": "上台阶 上去", "down": "下楼 下梯 往下",
    "open": "开门 拉门 推门", "close": "关门 合上 扫程",
    "pick": "搬起 握紧 提起", "put": "放下 放平 触到平面 再松手",
}


def _cues(things, way):
    keys = things | way
    if not things & {"stairs", "ladder"}:
        keys -= {"up", "down"}
    words = [v for k, v in _CUES.items() if k in keys]
    entering, leaving = _boarding(way)
    if "vehicle" in things:
        if entering:
            words.append("进法 车内地板 门槛")
        if leaving:
            words.append("下车 出去 离开座椅")
    if things & {"horse", "bike"}:
        words.append("跨过 脚先踩稳 手最后离开 往下走" if leaving else "跨上 先过去 抬脚 支撑脚 后脚 脚尖")
    if "seat" in things and ("up" in way or leaving):
        words = ["起身 离座 脚后收"]
    return {w for phrase in words for word in phrase.split() for w in _words(word)}


@lru_cache(maxsize=1)
def _entries():
    entries = []
    end = None
    for topic in motion_plan.TOPICS:
        page = motion_plan.guide({"topics": [topic]})["topics"][0]
        when = _words(page["when"])
        for row in page["entries"]:
            brief = dict(topic=topic, id=row["id"], do=row["do"])
            if topic == "common-sense" and row["id"] == "end-first":
                end = brief
            elif len(row["do"]) <= 200:
                entries.append((brief, _words(row["do"]), _words(row["id"]), when))
    if end is None:
        raise ValueError("The common-sense guide is missing end-first. Reinstall the engine.")
    return entries, end


def _ranked(text, entries):
    """Rank short entries by action, object and direction."""
    things, way = kinds(text), directions(text)
    topics = sense_topics(text, things)
    asked = _words(text) - {"get", "put", "step", "out", "down"}
    cues = _cues(things, way)
    ranked = []
    for row, words, name, when in entries:
        topic = row["topic"]
        if topic == "vehicle" and "vehicle" not in things:
            continue
        if topic in _SENSE and topic not in topics and not asked & words:
            continue
        if "open" in way and "close" not in way and "clos" in name:
            continue
        score = 3*len(asked & words) + 2*len(cues & words) + len(asked & name) + min(2, len(asked & when))
        score += 2*(topic in topics) + 3*(topic == "vehicle") + (topic == "common-sense")
        ranked.append((score, row))
    ranked.sort(key=lambda pair: -pair[0])
    return [row for _, row in ranked]


def advice(actions, count):
    """Interleave suggestions for two unmatched actions and reserve a place for end-first."""
    entries, end = _entries()
    lists = [_ranked(text, entries)[:count] for text in actions]
    chosen = []
    for group in zip(*lists):
        for row in group:
            if row not in chosen:
                chosen.append(dict(row))
    return chosen[:count-1]+[dict(end)]


def examples():
    return sorted(p.stem for p in (FOLDER.parent / "examples").glob("*.json"))


def _example_words(text):
    return tuple(w for w in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower()) if w not in {"a", "an", "the"})


@lru_cache(maxsize=1)
def _example_names():
    # Some complete requests have no recipe, e.g. turn-with-cape.
    return {_example_words(label): name for name in examples() for label in (name, example(name)["title"])}


def named_examples(actions, rows):
    shown = {row.get("example") for row in rows}
    return list(dict.fromkeys(name for text in actions
                              if (name := _example_names().get(_example_words(text))) and name not in shown))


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
