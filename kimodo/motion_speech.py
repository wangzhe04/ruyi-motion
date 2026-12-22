"""Gestures for spoken words: which words the hands accompany, how, and when the eyes move on. Written as ordinary poses at admission.

A gesture has a stroke that ends on the loud vowel of its word, a preparation before it and a hold after it. Between phrases the hands come
home and the look goes to somebody else. What the author keys himself stays, the engine only fills the rest. Standard library only.
"""
import math

import motion_timeline
from motion_timeline import FPS, bare, stressed_ms

GAP_MS = 190                                  # a pause that ends a phrase
STANDS = 1.                                   # metres of the pelvis of the reference person above the floor
HEIGHTS = dict(stand=1., relaxed=.995, seated=.55, crouch=.62)
WAYS = ("walk", "turn", "run")
FOREVER = 10**6
REACH, LETGO = 12, 8                          # frames before and after its work that a hand needs to get there and away
CLOSEST = 17                                  # frames between two strokes, about what people do at most
NEAR = 14                                     # frames around an own key of the author in which that part is left alone
END = ".!?;:\u3002\uff01\uff1f\uff1b\uff1a\u2014"
COMMA = ",\uff0c\u3001"
SMALL = set("""a an the of to in on at by for from with as and or but if so than that this these those is are was were be been am do does did has have had will would can could may might
 shall should must it its he she they them his her their there then just very too also about into over under up out off not no""".split()) | set("的 了 是 在 和 与 就 都 也 很 我 你 他 她 它 们 这 那 有 要 会 能 把 被 给 对 从 到 着 吧 呢 吗 啊 而 但 或".split())
NUMBERS = {**{w: n for n, words in enumerate(("one first 1 一 第一", "two second 2 二 两 第二", "three third 3 三 第三", "four fourth 4 四 第四", "five fifth 5 五 第五"), 1) for w in words.split()}}
# Words that ask for a certain gesture. The first list that has the word decides.
MEANING = (
    ("unlock", "open opens opened unlock unlocked 打开 开门 开 推开 拉开"), ("shut", "close closed closes shut 关 关门 关上 合上"),
    ("fasten", "belt seatbelt buckle fasten strap 安全带 系好 系上 扣上"), ("wait", "wait hold moment second 等 稍等 等等 等一下 慢着"),
    ("go", "go going leave start begin forward 走 出发 开始 前进 上路"), ("point", "there over that's door car 那边 那里 那儿 前面 后面 外面 车门 门 车"),
    ("nod", "yes yeah ok okay right good exactly sure fine 好 好的 好了 对 行 没错 是的 可以"),
    ("open", "welcome hello hi everyone everybody all friends together ladies gentlemen 欢迎 大家 大家好 你好 各位 朋友"),
    ("self", "i i'm i've me my mine myself 我 我的 自己 本人"), ("we", "we us our ours team 我们 咱们 团队"),
    ("offer", "you your yours give show offer imagine look see here this welcome 你 您 你们 看 请 给 想象 这里 展示"),
    ("wide", "big huge large great whole world everything every entire wide enormous massive always 大 巨大 全部 所有 整个 世界 一切 完全"),
    ("pinch", "small tiny little detail details precise exactly exact point key only 小 细节 精确 准确 关键 一点 重点"),
    ("away", "no not never don't can't won't nothing without stop enough cannot 不 不是 没有 别 从不 停 不能 不会"),
    ("rise", "up grow growth rise higher high more better increase build lift 上 增长 提高 更 高 更好 上升 增加"),
    ("sink", "down fall lower low less weight heavy drop deep slow calm 下 下降 低 重 重量 沉 慢 深 减少"),
    ("swipe", "fast quick quickly speed run rush move past gone 快 速度 迅速 跑 赶 过去"), ("bow", "thank thanks sorry please grateful 谢谢 感谢 抱歉"))
GESTURES = dict(type="number", minimum=0, maximum=1, description="How much the hands talk: 0 none, .5 a calm speaker, 1 a lively one. Strokes land on stressed words, numbers show fingers, a list "
                "announced as \"three things\" is counted, questions lift the shoulders, and the look changes at the ends of phrases. Your own keys win. Default 0.")
LISTENERS = dict(type="array", minItems=1, maxItems=8, items=dict(type="array", minItems=3, maxItems=3, items=dict(type="number", minimum=-1000, maximum=1000)),
                 description="Eyes of the people who are spoken to, [x,y,z] metres. Default a room of listeners in front.")


HEARD = dict(type="array", minItems=1, maxItems=200, items=dict(type="object", required=["startMs", "endMs"], properties={k: dict(type="number", minimum=0, maximum=600000) for k in ("startMs", "endMs")}),
             description="When the others speak: [{startMs, endMs}]. With gestures this person looks at the first of listeners meanwhile and nods now and then. source with speaker fills it in.")


def signed(words, text):
    """The words with the signs that follow them in the written text. Speech tools leave those out."""
    out, at = [], 0
    for i, word in enumerate(words):
        bare_word = word["text"].strip()
        found = text.find(bare_word, at)
        if found < 0:
            out.append(word)
            continue
        end = found+len(bare_word)
        after = next((k for k in range(end, len(text)) if text[k].isalnum()), len(text))
        # Letters that no word covers are read out in another way, a number for example.
        sign = "".join(c for c in text[end:after] if c in END+COMMA)[:1]
        at = end
        out.append(dict(word, text=bare_word+sign) if sign and bare_word[-1:] not in END+COMMA else word)
    return out


def read(args):
    """The speech written into the request: words of a timings file with their signs, and the mouth track beside it."""
    speech = args.get("speech")
    if not isinstance(speech, dict):
        return args
    if "source" in speech:
        import json
        from plugin import source
        if "words" in speech:
            raise ValueError("speech takes words or source, not both.")
        path = source(speech["source"], {".json"}, 16)
        try:
            data = json.loads(path.read_text("utf8"))
            lines = [row for row in data["lines"] if speech.get("speaker") in (None, row.get("speaker"))]
            words = [{key: word[key] for key in ("text", "startMs", "endMs", "stress", "stressMs") if key in word} for row in lines for word in signed(row["words"], row.get("text", ""))]
            spans = [(row["startMs"], row["endMs"]) for row in lines]
        except (ValueError, LookupError, TypeError) as error:
            raise ValueError(f"speech.source is not a timings.json of the voice tool ({type(error).__name__}). It has lines with words: [{{text, startMs, endMs}}].") from None
        if not words:
            names = sorted({str(row.get("speaker")) for row in data["lines"]})
            raise ValueError(f"speech.source has no words of {speech.get('speaker')!r}. Speakers: {', '.join(names)}.")
        others = [dict(startMs=row["startMs"], endMs=row["endMs"]) for row in data["lines"] if row not in lines]
        speech = dict(dict(heard=others[:200]) if others else {}, **{k: v for k, v in speech.items() if k not in ("source", "speaker")}, words=words[:400])
        beside, pins = path.with_name("mouth.json"), dict(args.get("expectedSources") or {})
        from motion_hyperlink import sha256
        for name, file in ((args["speech"]["source"], path), (args["speech"]["source"].rpartition("/")[0]+"/mouth.json", beside)):
            # The words go into the request here and now, and so the file is checked here.
            if (digest := pins.pop(name, None)) and (not file.is_file() or sha256(file) != digest):
                raise ValueError(f"Source version changed: {name}. Refresh it before use.")
        if "expectedSources" in args:
            args = dict(args, expectedSources=pins)
        if "mouth" not in speech and beside.is_file() and beside.stat().st_size < 16*1024**2:
            try:
                keys = json.loads(beside.read_text("utf8"))["keys"]
                speech["mouth"] = dict(keys=[key for key in keys if key[2] != "rest" and any(a-1 <= key[0] and key[1] <= b+90 for a, b in spans)][:6000])
            except (ValueError, LookupError, TypeError):
                pass                              # The mouth is then guessed from the spelling.
    elif "text" in speech and "words" in speech:
        speech = dict(speech, words=signed(speech["words"], speech["text"]))
    speech = {k: v for k, v in speech.items() if k != "text"}
    return dict(args, speech=speech)


def _is_cjk(text):
    return any("\u4e00" <= c <= "\u9fff" for c in text)


def phrases(words):
    """Lists of word numbers that are said in one go, with how each one ends: '.', '?' or ','."""
    rows, now = [], []
    for i, word in enumerate(words):
        now.append(i)
        last = word["text"].strip()[-1:]
        gap = words[i+1]["startMs"]-word["endMs"] if i+1 < len(words) else 10**6
        if last in END and last or gap > GAP_MS or last in COMMA and last:
            rows.append((now, "?" if last in "?\uff1f" and last else "," if last in COMMA and last and gap < 450 else "."))
            now = []
    return rows


def stresses(words):
    """How much each word carries. Given numbers win, else small words are light, numbers and the last full word of a phrase are heavy."""
    out = []
    for word in words:
        text = bare(word["text"])
        light = text in SMALL and not any(text in names.split() for kind, names in MEANING if kind in ("away",))
        value = .15 if light or not text else .9 if text in NUMBERS or word["text"].isupper() and len(text) > 1 else .55+.02*min(8, len(text))
        out.append(value)
    for ids, _ in phrases(words):
        full = [i for i in ids if out[i] > .3]
        if full:
            out[full[-1]] = min(1., out[full[-1]]+.25)
    return [word.get("stress", value) for word, value in zip(words, out)]


def counted(words):
    """word number -> finger count, for "three things: speed, weight and timing" and for first, second, third."""
    out, rows = {}, phrases(words)
    for r, (ids, _) in enumerate(rows):
        for i in ids:
            count = NUMBERS.get(bare(words[i]["text"]))
            if not count:
                continue
            out[i] = count
            text = bare(words[i]["text"])
            # A number in front of what is listed next: the items follow as phrases of their own, or parted by commas.
            if count >= 2 and (text.isalpha() or text.isdigit()) and not text.endswith(("ond", "ird", "rth", "fth")) and not text.startswith("第"):
                items = [part for part in rows[r+1:r+1+count]]
                if len(items) == count and all(len(part[0]) <= 7 for part in items):
                    weight = stresses(words)
                    for n, (part, _) in enumerate(items, 1):
                        out.setdefault(max(part, key=lambda k: (weight[k], k)), n)
    return out


def meaning(word, end):
    text = bare(word["text"])
    for kind, names in MEANING:
        if text in names.split():
            return kind
    if _is_cjk(text):
        return next((kind for kind, names in MEANING for name in names.split() if len(name) > 1 and name in text), "beat")
    return "ask" if end == "?" else "beat"


# ---------------------------------------------------------------- hands, in the space of the chest: left, up, ahead

_REST = dict(left=((.075, -.135, .235), "inward"), right=((-.06, -.15, .24), "inward"))
_PINCH = dict(thumb=.6, index=.6, middle=.5, ring=.45, pinky=.4)
_FINGERS = {1: dict(thumb=.9, index=0, middle=1, ring=1, pinky=1), 2: dict(thumb=.9, index=0, middle=0, ring=1, pinky=1), 3: dict(thumb=.85, index=0, middle=0, ring=0, pinky=.95),
            4: dict(thumb=.9, index=0, middle=0, ring=0, pinky=0, spread=.4), 5: dict(thumb=0, index=0, middle=0, ring=0, pinky=0, spread=.7)}


def _hand(side, x, y, z, palm, fingers, **more):
    """A place on the left of the body for the left hand, mirrored for the right one."""
    return dict(position=[round(x if side == "left" else -x, 3), round(y, 3), round(z, 3)], space="chest", palm=palm, fingers=fingers, **more)


def rest(side):
    (x, y, z), palm = _REST[side]
    return _hand(side, abs(x), y, z, palm, "relaxed")


SHOWN = ("swipe", "sink", "rise", "wide", "pinch", "away")       # what the free hand can show while the other one counts


def stroke(kind, side, size, turn, count=0):
    """(hands of the preparation, hands of the stroke, body) for one gesture. size 0..1 makes it larger, turn varies the plain beats."""
    other = "right" if side == "left" else "left"
    big = .75+.5*size
    one = lambda a, b: ({side: a}, {side: b})  # noqa: E731
    both = lambda f: ({s: f(s)[0] for s in ("left", "right")}, {s: f(s)[1] for s in ("left", "right")})  # noqa: E731
    if count:
        # Upper arm down, forearm up, the palm to the listeners. Each further finger pushes once.
        up = _hand(side, .27, .31, .27, "forward", _FINGERS[count])
        if kind in SHOWN:
            # The other hand shows what the counted word means.
            ready, shown, body = stroke("swipe" if kind == "wide" else kind, other, size, turn)
            return dict(ready, **{side: dict(up, position=[up["position"][0], .21, .20])}), dict(shown, **{side: up}), body
        return (*one(_hand(side, .25, .17, .26, "inward", "relaxed"), up), dict(lean=2, nod=.5))
    if kind == "open":
        return (*both(lambda s: (_hand(s, .13, -.12, .31, "inward", "relaxed"), _hand(s, .36+.14*size, -.05, .3, "up", "open"))), dict(lean=3))
    if kind == "wide":
        return (*both(lambda s: (_hand(s, .1, -.02, .34, "inward", "relaxed"), _hand(s, .4+.16*size, .05, .24, "inward", "open"))), dict(lean=1))
    if kind == "we":
        return (*both(lambda s: (_hand(s, .34, -.02, .36, "inward", "relaxed"), _hand(s, .13, -.1, .28, "backward", "relaxed"))), dict(lean=1))
    if kind == "self":
        return (*one(_hand(side, .2, -.08, .36, "inward", "relaxed"), _hand(side, .03, .06, .17, "backward", "relaxed")), dict(lean=1))
    if kind == "offer":
        return (*one(_hand(side, .16, -.04, .26, "inward", "relaxed"), _hand(side, .25, -.1, .43*min(1.1, big), "up", "open")), dict(lean=5))
    if kind == "pinch":
        return (*one(_hand(side, .17, .1, .32, "inward", _PINCH), _hand(side, .17, -.01, .39, "inward", _PINCH)), dict(lean=4, nod=.7))
    if kind == "away":
        return (*one(_hand(side, .02, -.03, .33, "down", "open"), _hand(side, .4*big, -.04, .3, "down", "open")), dict(lean=1, shake=1))
    if kind == "rise":
        return (*one(_hand(side, .2, -.2, .34, "up", "relaxed"), _hand(side, .24, .14+.12*size, .34, "up", "open")), dict(lean=-1))
    if kind == "sink":
        return (*one(_hand(side, .22, .12, .33, "up", "relaxed"), _hand(side, .22, -.22, .36, "up", dict(shape="open", index=.35, middle=.4, ring=.45, pinky=.5))), dict(lean=8, down=.03+.03*size))
    if kind == "unlock":
        return (*one(_hand(side, .08, .05, .31, "inward", "relaxed"), _hand(side, .4*big, .06, .33, "up", "open")), dict(lean=2, nod=.3))
    if kind == "shut":
        return (*one(_hand(side, .4*big, .06, .31, "inward", "open"), _hand(side, .09, .02, .33, "inward", "open")), dict(lean=2, nod=.6))
    if kind == "fasten":
        # From the other shoulder down to the hip, the way of the belt.
        return (*one(_hand(side, -.09, .12, .2, "backward", "relaxed"), _hand(side, .15, -.26, .2, "backward", "relaxed")), dict(lean=3, nod=.6))
    if kind == "wait":
        return (*one(_hand(side, .19, -.03, .29, "inward", "relaxed"), _hand(side, .22, .13, .40, "forward", "open")), dict(lean=-1, nod=.2))
    if kind == "go":
        return (*one(_hand(side, .2, .02, .24, "inward", "relaxed"), _hand(side, .24, .13, .46, "inward", "open")), dict(lean=5, nod=.4))
    if kind == "point":
        return (*one(_hand(side, .2, .03, .28, "inward", "relaxed"), _hand(side, .36, .1, .42, "down", dict(thumb=.5, index=0, middle=.75, ring=.85, pinky=.9))), dict(lean=2, nod=.3))
    if kind == "nod":
        return (*one(_hand(side, .13, -.03, .29, "inward", "relaxed"), _hand(side, .16, -.09, .34, "inward", "relaxed")), dict(lean=4, nod=1.1))
    if kind == "swipe":
        return (*one(_hand(side, -.02, -.04, .31, "down", "open"), _hand(side, .46*big, .06, .22, "down", "open")), dict(lean=3))
    if kind == "bow":
        return (*both(lambda s: (_hand(s, .1, -.06, .3, "inward", "relaxed"), _hand(s, .03, -.03, .27, "inward", "open"))), dict(lean=13, nod=1.3))
    if kind == "ask":
        return (*both(lambda s: (_hand(s, .15, -.18, .28, "inward", "relaxed"), _hand(s, .33+.08*size, -.12, .32, "up", "open"))), dict(lean=0, shrug=9, tilt=6))
    # A plain beat: small, down and a little out, now with one hand, now with both, never the same twice.
    drop = .1+.09*size
    if turn % 3 == 2:
        return (*both(lambda s: (_hand(s, .14, .05, .31, "inward", "relaxed"), _hand(s, .19, .05-drop, .38, "inward", "open" if turn % 2 else "relaxed"))), dict(lean=3, nod=.5))
    x = (.17, .22, .13, .2)[turn % 4]
    return (*one(_hand(side, x, .08, .3, "inward", _PINCH if turn % 4 == 1 else "relaxed"), _hand(side, x+.05, .08-drop, .39, "inward", _PINCH if turn % 4 == 1 else "open")), dict(lean=3, nod=.5))


# ---------------------------------------------------------------- the plan

def chosen(speech, lively):
    """[(word number, frame, kind, finger count, stress)] of the strokes: the strongest words first, as close to each other as hands can go."""
    words, start = speech["words"], speech.get("startSeconds", 0.)
    weight, count, end = stresses(words), counted(words), {i: how for ids, how in phrases(words) for i in ids}
    rows = []
    for i, word in enumerate(words):
        kind = meaning(word, end.get(i))
        value = weight[i]+(1. if i in count else 0.)+(.4 if kind not in ("beat", "ask") else 0.)
        if value < .95-.5*lively:
            continue
        rows.append((value, i, int(round((start+stressed_ms(word)/1000.)*FPS)), kind, count.get(i, 0)))
    taken, room = [], round(CLOSEST+(1.-lively)*16)
    for value, i, frame, kind, fingers in sorted(rows, key=lambda row: (-row[0], row[1])):
        near = min((abs(frame-other[1]) for other in taken), default=999)
        if near >= (CLOSEST-4 if fingers else room) and frame >= 7:
            taken.append((i, frame, kind, fingers, weight[i]))
    return sorted(taken, key=lambda row: row[1])


def _active(poses, frame):
    """The own pose that rules this frame: the last one before it."""
    found = [p for p in poses if p["frame"] <= frame]
    return found[-1] if found else poses[0]


def _stand(poses, frame, size=1., ground=0.):
    """Where the body is at this frame, how it faces, whether it stands still from here to the next own pose, and whether it is on its way."""
    place, yaw, since = [0., ground+STANDS*size, 0.], 0., None
    for p in poses:
        if p["frame"] <= frame or p is poses[0]:
            body = p.get("pelvis", {})
            if "position" not in body and p.get("pose", {}).get("preset") in HEIGHTS:
                place = [place[0], ground+HEIGHTS[p["pose"]["preset"]]*size, place[2]]
            place, yaw, since = body.get("position", place), body.get("yawDegrees", yaw), p["frame"] if "position" in body else since
    later = next((p for p in poses if p["frame"] > frame and "position" in p.get("pelvis", {})), None)
    soon = next((p for p in poses if p["frame"] > frame), None)
    moves = soon is not None and soon.get("pelvis", {}).get("position", place) != place or _active(poses, frame).get("move") in WAYS
    if later and since is not None and later["pelvis"]["position"] != place and later["frame"] > since:
        # On the way the body is where the way has brought it, not where it set out.
        x = (frame-since)/(later["frame"]-since)
        goal, turn = later["pelvis"]["position"], later["pelvis"].get("yawDegrees", yaw)-yaw
        place, yaw = [round(a+(b-a)*x, 3) for a, b in zip(place, goal)], yaw+turn*x
    return place, yaw, not moves and place[1]-ground > .85*size, moves


def taken(args, side):
    """(first, end) of every stretch in which this hand holds, touches or carries something, or was put on a place in the scene. Words do not take it away."""
    joint, poses, rows, since = side+"-hand", args["poses"], [], None
    for hold in (*(hold for thing in args.get("objects", ()) for hold in thing.get("held", ())), *args.get("contacts", ()), *args.get("busy", ())):
        if hold.get("joint") == joint:
            rows.append((hold.get("startFrame", 0), hold.get("endFrame", FOREVER)))
    for pose, after in zip(poses, [*poses[1:], None]):
        end, hand = after["frame"] if after else FOREVER, pose.get(side+"Hand")
        if any(part.partition("@")[0] == joint for part in pose.get("support", ())):
            rows.append((pose["frame"], end))
        if hand is not None or "pose" in pose:
            if since is not None:
                rows.append((since, pose["frame"]))
            since = pose["frame"] if hand and "position" in hand and hand.get("space") not in ("chest", "pelvis") else None
    return rows+([(since, FOREVER)] if since is not None else [])


def _base_frames(args):
    """How long the clip is that this request edits, from the head of its file. None if that cannot be read here; the solver says why."""
    import ast
    import zipfile
    from plugin import source
    base = args["base"]
    try:
        with zipfile.ZipFile(source(base["source"], {".npz"})) as file, file.open("root_positions.npy") as track:
            wide = 2 if track.read(8)[6] == 1 else 4
            count = ast.literal_eval(track.read(int.from_bytes(track.read(wide), "little")).decode("latin1"))["shape"][0]
        count = min(count, base.get("endFrame", count))-base.get("startFrame", 0)
        return int((count-1)*FPS/(base.get("sourceFps", FPS)*base.get("speed", 1))+1e-6)+1
    except (OSError, ValueError, LookupError, TypeError, SyntaxError, zipfile.BadZipFile):
        return None


def perform(args):
    """The request with the gestures of its speech among its poses."""
    speech = args.get("speech")
    lively = (speech or {}).get("gestures", 0.)
    if not speech or not lively:
        return args
    poses, words = args["poses"], speech["words"]
    size, ground, based = args.get("characterScale", 1.), args.get("groundMetres", 0.), "base" in args
    start, last = speech.get("startSeconds", 0.), args.get("frames", poses[-1]["frame"]+1)
    ending = int(math.ceil((start+max(words[-1]["endMs"], *(line["endMs"] for line in speech.get("heard", ())), 0)/1000.)*FPS))
    if based:
        # An edit is as long as its base, and only its worker knows where that body is: the hands speak, everything else stays as it was.
        last = min(args.get("frames", FOREVER), _base_frames(args) or last)
    elif "frames" not in args:
        last = min(motion_timeline.MAX_FRAMES, max(last, ending+24))
    working = {side: [(a-REACH, b+LETGO) for a, b in taken(args, side)] for side in ("left", "right")}
    works = lambda side, a, b: any(x < b and a < y for x, y in working[side])  # noqa: E731
    where_at = lambda f: _stand(poses, f, size, ground)  # noqa: E731
    moving = lambda f: based or where_at(f)[3]  # noqa: E731
    home_of = lambda f: {s+"Hand": dict(relax=True) if moving(f) else rest(s) for s in ("left", "right")}  # noqa: E731
    own = {part: [p["frame"] for p in poses if part in p] for part in ("leftHand", "rightHand", "head", "spine", "pelvis", "shoulders")}
    # A first pose that only says how somebody stands leaves everything to the engine from there on.
    first = poses[0]["frame"]
    free = lambda part, f: all(abs(f-k) > NEAR for k in own[part] if k != first)  # noqa: E731
    rows = {}

    def put(frame, **parts):
        if not first < frame < last:
            return
        row = rows.setdefault(frame, {})
        for part, value in parts.items():
            hand = part.endswith("Hand")
            if value is None or not free(part, frame) or based and not hand or moving(frame) and part in ("spine", "shoulders", "pelvis"):
                continue
            if hand and works(part[:-4], frame, frame+1):
                continue
            if hand and "position" in value:
                value = dict(value, position=[round(v*size, 4) for v in value["position"]])
            row.setdefault(part, value)
    strokes, plan = chosen(speech, lively), phrases(words)
    side, turn, home = "right", 0, []
    counter = "left" if any(fingers and kind in SHOWN for _, _, kind, fingers, _ in strokes) else "right"
    faces = speech.get("listeners")
    people = len(faces) if faces else 3

    def look(k, frame, dip=0.):
        if faces:
            x, y, z = faces[k % people]
            return dict(lookAt=[x, round(y-dip, 3), z])
        (px, _, pz), yaw, *_ = where_at(frame)
        a = math.radians(yaw+(0., 24., -21.)[k % 3])
        return dict(lookAt=[round(px+4*math.sin(a), 3), round(ground+(1.52-dip)*size, 3), round(pz+4*math.cos(a), 3)])
    person, where = 0, {}
    for k, (ids, _) in enumerate(plan):
        a, b = (int(round((start+words[i][key]/1000.)*FPS)) for i, key in ((ids[0], "startMs"), (ids[-1], "endMs")))
        # The look goes on at the end of a longer phrase, just before the next one starts.
        if k and len(ids) >= 2 and a-where.get("since", 0) > 24:
            person += 1 if k % 4 else 2
            where["since"] = a
        where[k] = person
        put(max(first+1, a-5) if k else first+2, head=look(person, a))
        pause = (words[plan[k+1][0][0]]["startMs"]-words[ids[-1]]["endMs"]) if k+1 < len(plan) else 10**6
        home.append((b, pause))
    phrase_of = {i: k for k, (ids, _) in enumerate(plan) for i in ids}
    ahead, behind = [s[1] for s in strokes[1:]]+[10**6], -100
    # Where the hands are waiting, so that they set out for the next word shortly before it and do not float there.
    waiting, used = home_of(first+2), []
    heard = speech.get("heard", ())
    # Who listens first stands there with hanging arms until it is his turn.
    listens = bool(heard) and heard[0]["startMs"] < words[0]["startMs"]
    if not moving(first+2):
        put(max(first+3, int((start+words[0]["startMs"]/1000.)*FPS)-12) if listens else first+2, **waiting)
    for (i, frame, kind, fingers, weight), later in zip(strokes, ahead):
        k = phrase_of[i]
        if bare(words[i]["text"]) in ("but", "however", "但是", "不过") or used[-2:] == [side]*2 and not fingers:
            side = "left" if side == "right" else "right"
        used.append(side)
        lead = min(11, max(5, frame-behind-5))
        ready, hold = frame-lead, min(10, max(3, (later-frame)//3))
        # A hand that has work goes on with it. The other one speaks, and if both have work, head and body do.
        idle = [s for s in ("left", "right") if not works(s, ready-2, frame+hold+1)]
        who = counter if fingers else side
        who = who if who in idle or not idle else idle[0]
        hands0, hands1, body = stroke(kind, who, lively*(.55+.45*weight), turn, fingers)
        turn += 1
        two = len(hands1) == 2 and not fingers
        hands0, hands1 = ({s: pose for s, pose in hands.items() if s in idle} for hands in (hands0, hands1))
        here = home_of(frame)
        lazy = {s: here[s+"Hand"] for s in ("left", "right") if s not in hands1}
        named = f"{words[i]['text']}: " + (f"{fingers} finger{'s'*(fingers > 1)}" if fingers else kind)
        busy = {s+"Hand": pose for s, pose in hands0.items()}
        # Fingers that are up already stay up between two items of a list.
        if fingers and rows and behind > frame-60 and where.get("counts") and who in hands1:
            held = hands1[who]
            busy[who+"Hand"] = dict(held, position=[held["position"][0], .21, .20], fingers=_FINGERS[where["counts"]])
        if ready-8 > max(behind, first+2)+3:
            put(ready-8, **(home_of(ready-8) if moving(ready-8) else waiting))
        put(ready, **busy, spine=dict(leanDegrees=0 if body.get("lean", 0) > 0 else 2, sideDegrees=0, twistDegrees=0))
        rows.get(ready, {}).setdefault("name", ("ready for "+words[i]["text"])[:150])
        twist = 0 if two or not hands1 else (6 if who == "right" or fingers else -6)*lively
        put(frame, **{s+"Hand": pose for s, pose in hands1.items()}, **{s+"Hand": pose for s, pose in lazy.items()},
            spine=dict(leanDegrees=round(body.get("lean", 2)*(.6+.5*lively), 1), sideDegrees=0, twistDegrees=round(twist, 1)),
            head=look(where[k], frame, .28*body.get("nod", .25)*(.6+.4*weight)), shoulders=dict(left=dict(raiseDegrees=body.get("shrug", 0)), right=dict(raiseDegrees=body.get("shrug", 0))) if body.get("shrug") else None)
        if frame in rows:
            rows[frame].update(name=named[:150], accent=round(min(1., .25+.45*weight*lively), 2))
        calm = frame+hold
        put(calm, **{s+"Hand": pose for s, pose in hands1.items()}, head=look(where[k], frame), shoulders=dict(left=dict(raiseDegrees=0), right=dict(raiseDegrees=0)) if body.get("shrug") else None)
        where["counts"] = fingers
        waiting = {**{s+"Hand": pose for s, pose in lazy.items()}, **{s+"Hand": pose for s, pose in hands1.items()}}
        place, _, still, _ = where_at(frame)
        if body.get("down") and still:
            put(frame, pelvis=dict(position=[place[0], round(place[1]-body["down"]*size, 3), place[2]]))
            put(calm+6, pelvis=dict(position=list(place)))
        # The hands come home when nothing follows soon.
        if later-calm > 30:
            calm += 13
            waiting = home_of(calm)
            put(calm, **waiting, spine=dict(leanDegrees=2, sideDegrees=0, twistDegrees=0))
            where["counts"] = 0
        behind = calm
    _weight(poses, plan, words, start, put, lively, size, ground)
    leg = 1
    for line in heard:
        a, b = (int(round((start+line[key]/1000.)*FPS)) for key in ("startMs", "endMs"))
        put(a+9, head=look(0, a))                 # it takes a moment to turn to a voice
        if b-a > 45 and a > first+20:
            put(a+26, leftHand=dict(relax=True), rightHand=dict(relax=True))
        # Listening is not waiting: the weight goes to one leg and later to the other.
        for f in range(a+14, b-20, 84):
            place, yaw, still, _ = where_at(f)
            if still:
                c, s = math.cos(math.radians(yaw))*size, math.sin(math.radians(yaw))*size
                put(f, pelvis=dict(position=[round(place[0]+.034*leg*c, 3), round(place[1]-.006*size, 3), round(place[2]-.034*leg*s, 3)], rollDegrees=-2.6*leg), spine=dict(leanDegrees=2, sideDegrees=2.5*leg, twistDegrees=0))
                leg = -leg
        # A nod where a thought ends: after a while, and at the end of what was said.
        nods = [f for f in (a+52, a+121, a+214, a+297, a+391) if f < b-30]+[b+4]
        for n, f in enumerate(nods):
            put(f-5, head=look(0, f))
            put(f, head=look(0, f, .5 if n+1 == len(nods) else .32), spine=dict(leanDegrees=4 if n+1 == len(nods) else 3, sideDegrees=0, twistDegrees=0))
            put(f+8, head=look(0, f), spine=dict(leanDegrees=2, sideDegrees=0, twistDegrees=0))
    return dict(args, poses=_merge(poses, {f: row for f, row in rows.items() if row}), **({} if based and "frames" not in args else {"frames": last}))


def _weight(poses, plan, words, start, put, lively, size=1., ground=0.):
    """The body stands on one leg, then on the other: every second or third phrase it changes."""
    leg, since = 1, -100
    for k, (ids, _) in enumerate(plan):
        a = int(round((start+words[ids[0]]["startMs"]/1000.)*FPS))
        place, yaw, still, _ = _stand(poses, a, size, ground)
        if not still or a-since < 45:
            continue
        move, c, s = .034*leg*(.6+.6*lively), math.cos(math.radians(yaw))*size, math.sin(math.radians(yaw))*size
        put(a+3, pelvis=dict(position=[round(place[0]+move*c, 3), round(place[1]-.004*size, 3), round(place[2]-move*s, 3)], rollDegrees=round(-70*move, 1)))
        leg, since = -leg, a


def _merge(poses, rows):
    """Own poses and gestures in one list. Two that lie within two frames become one, the own pose decides."""
    out = {p["frame"]: dict(p) for p in poses}
    for frame in sorted(rows):
        near = next((f for f in sorted(out, key=lambda f: abs(f-frame)) if abs(f-frame) <= 2), None)
        made = rows[frame]
        if near is not None and "auto" not in out[near]:
            out[near] = {**{k: v for k, v in made.items() if k not in ("name", "accent")}, **out[near]}
            continue
        if near is not None:
            out[near] = {**made, **out[near]}
            continue
        ruling = _active(poses, frame)
        out[frame] = dict({k: ruling[k] for k in ("support", "move") if k in ruling}, frame=frame, auto=True, **made)
    return [out[f] for f in sorted(out)]


# ---------------------------------------------------------------- gestures on the way

def aside(poses):
    """The poses that say where the body goes, and those that do not: gestures, and on a way also the poses of the caller that only turn the head or
    place a hand. The steps are planned without them."""
    if not any(p.get("move") in WAYS for p in poses):
        return poses, []
    quiet, last = [], None
    for i, p in enumerate(poses):
        mute = not {"leftFoot", "rightFoot", "pose"} & p.keys()
        if "auto" in p and mute and "position" not in p.get("pelvis", {}) or last is not None and mute and _passes(p, last, poses[i+1:]):
            quiet.append(p)
        else:
            last = p
    return [p for p in poses if not any(p is q for q in quiet)], quiet


def _passes(pose, last, later):
    """Does the way go on through this pose? It comes from a pose that walks, says nothing about the pelvis, and there is a place to go to."""
    placed = lambda p: "position" in p.get("pelvis", {})  # noqa: E731
    if last.get("move") not in WAYS or not placed(last) or "pelvis" in pose or pose.get("move", last["move"]) != last["move"] or pose.get("ease") == "hold":
        return False
    return any(placed(p) for p in later)


def among(stepped, quiet):
    """The gestures back among the poses with their footsteps. Where a hand speaks, its arm does not swing along."""
    if not quiet:
        return stepped
    merged, ways = {p["frame"]: dict(p) for p in stepped["poses"]}, [(g["startFrame"], g["endFrame"]) for g in stepped.get("gait", ())]
    for way in stepped.get("gait", ()):
        # The chest only turns against the hips where the caller leaves it alone. A run also leans by itself.
        said = {k for p in quiet if "auto" not in p and way["startFrame"] < p["frame"] < way["endFrame"] for k in p.get("spine", ())}
        for f, pose in merged.items():
            if "auto" in pose and way["startFrame"] < f < way["endFrame"] and (said if way.get("run") else "twistDegrees" in said):
                pose.pop("spine", None)
    on_way = lambda f: any(a < f < b for a, b in ways)  # noqa: E731
    for side in ("left", "right"):
        key, frames = side+"Hand", [p["frame"] for p in quiet if side+"Hand" in p]
        talks = []
        for f in frames:
            if talks and f-talks[-1][1] <= 34:
                talks[-1][1] = f
            else:
                talks.append([f, f])
        for f, pose in merged.items():
            if "auto" in pose and key in pose and any(a-6 <= f <= b+6 for a, b in talks):
                del pose[key]
    for p in quiet:
        f = p["frame"]
        mine = {k: v for k, v in p.items() if k not in ("move", "steps", *(("support", "pelvis", *(("spine", "shoulders") if "auto" in p else ())) if on_way(f) else ()))}
        if f in merged:
            merged[f] = {**merged[f], **{k: v for k, v in mine.items() if k not in ("support", "name") or k not in merged[f]}} if "auto" in merged[f] else {**mine, **merged[f]}
            continue
        before = max((k for k in merged if k < f), default=None)
        merged[f] = dict({"support": merged[before]["support"]} if before is not None and "support" in merged[before] else {}, **mine)
    return dict(stepped, poses=[merged[f] for f in sorted(merged)])
