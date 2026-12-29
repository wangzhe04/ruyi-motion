"""Read the optional pack of recordings. Only making a new master needs the numerical runtime."""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
import unicodedata
import zipfile
import zlib

PACK = Path(__file__).resolve().parent/"library"/"real-motions.zip"
ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MIB = 1024**2
MISSING = "The motion library is not installed. 尚未安装真人动作库。"


def real(name):
    return isinstance(name, str) and name.startswith("real/") and bool(ID.fullmatch(name[5:]))


def npz(name):
    return isinstance(name, str) and (real(name) if name.startswith("real/") else name.lower().endswith(".npz"))


def _read(pack, entry, limit):
    info = pack.getinfo(entry)
    if info.orig_filename != entry or not 0 < info.file_size <= limit or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError("Invalid entry")
    with pack.open(info) as stream:
        data = stream.read(limit+1)
    if len(data) != info.file_size:
        raise ValueError("Short entry")
    return data


DAMAGED = (OSError, LookupError, TypeError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error)


@lru_cache(1)
def _index(file, *_):
    from motion_credits import clean
    try:
        if file.stat().st_size > 64*MIB:
            raise ValueError("Pack too large")
        with zipfile.ZipFile(file) as pack:
            names = set(pack.namelist())
            if len(names) > 4096 or len(names) != len(pack.namelist()):
                raise ValueError("Invalid directory")
            book = json.loads(_read(pack, "index.json", 2*MIB))
        if (book["schema"] not in ("ruyi.real.v0", "ruyi.real.v1") or book["fps"] != 30 or book["skeleton"] != "somaskel77"
                or not isinstance(book["clips"], list) or len(book["clips"]) > 4095):
            raise ValueError("Unknown format")
        clips, sources = {}, {}
        if len(book["sources"]) > 64 or len(json.dumps(book["changes"])) > 4000:
            raise ValueError("Credits too long")
        for key, row in book["sources"].items():
            credit = dict(title=row["title"], author=row["by"], license=row["licence"], url=row["url"], changes=book["changes"])
            if None in credit.values():
                raise ValueError("Missing source credit")
            sources[key] = clean(credit)[0]
        for row in book["clips"]:
            key, frames = row["id"], row["frames"]
            if (len(key) > 64 or not ID.fullmatch(key) or key in clips or type(frames) is not int or not 1 <= frames <= 3600
                    or "clips/"+key+".rmc" not in names or not isinstance(row.get("family", key), str) or not ID.fullmatch(row.get("family", key))
                    or not isinstance(row["name"], str) or not row["name"].strip() or len(row["name"]) > 256
                    or any(not isinstance(row.get(name, ""), str) or len(row.get(name, "")) > 512 for name in ("words", "nameEn"))
                    or not isinstance(row.get("group", ""), str) or not isinstance(row.get("facts", {}), dict)):
                raise ValueError("Invalid clip")
            clips[key] = dict(row, credit=sources[row["source"]])
        said = book.get("families", {})
        for key, row in said.items():
            if not ID.fullmatch(key) or not isinstance(row["say"], list) or len(row["say"]) > 64 or not all(
                    isinstance(text, str) and text.strip() and len(text) <= 256 for text in (row["name"], row["nameEn"], *row["say"])):
                raise ValueError("Invalid family")
        return clips, said
    except (AttributeError, *DAMAGED) as exc:
        raise ValueError("The motion library index is damaged or unsupported.") from exc


def _file():
    """What the caches of the index go by. None without a pack."""
    try:
        stat = PACK.stat()
    except FileNotFoundError:
        return None
    # The directory at the end holds a checksum of every entry. The date alone misses a pack that was copied over with the old one.
    with PACK.open("rb") as stream:
        stream.seek(max(0, stat.st_size-2**19))
        return PACK, stat.st_size, stat.st_mtime_ns, hashlib.sha256(stream.read()).digest()


def index():
    file = _file()
    return _index(*file)[0] if file else {}


def lookup(ident):
    if not isinstance(ident, str) or not ID.fullmatch(ident):
        raise ValueError("Use real/<clip id> from motion_find.")
    if not PACK.is_file():
        raise ValueError(MISSING)
    row = index().get(ident)
    if row is None:
        raise ValueError(f"Unknown motion real/{ident}. Choose a clip with motion_find.")
    return row


def _header(blob, frames):
    n = int.from_bytes(blob[:2], "little")
    head = json.loads(blob[2:2+n])
    joints = head["joints"]
    if (type(head["frames"]) is not int or head["frames"] != frames or not isinstance(joints, list) or len(joints) > 77
            or any(type(i) is not int or not 0 <= i < 77 for i in joints) or len(set(joints)) != len(joints)):
        raise ValueError("Invalid motion dimensions")
    return 2+n, joints


def _decode(blob, frames, offset, joints):
    import numpy as np
    from scipy.spatial.transform import Rotation
    start, end = 77*8, 77*8+frames*len(joints)*8
    length = end+frames*12
    decoder = zlib.decompressobj()
    raw = decoder.decompress(blob[offset:], length+1)
    if len(raw) != length or not decoder.eof or decoder.unused_data:
        raise ValueError("Wrong track size")

    def restore(data, columns, width):
        # Byte planes of channel-major deltas. Quaternion deltas wrap at 16 bits.
        values = np.frombuffer(data, np.uint8).reshape(width, -1).T.tobytes()
        dtype = f"<i{width}"
        return np.frombuffer(values, dtype).reshape(columns, frames).T.cumsum(axis=0, dtype=dtype)

    q = np.tile(np.frombuffer(raw[:start], "<i2").reshape(77, 4), (frames, 1, 1))
    q[:, joints] = restore(raw[start:end], len(joints)*4, 2).reshape(frames, len(joints), 4)
    root = restore(raw[end:], 3, 4)/10000.
    q = q.reshape(-1, 4)/32767.
    if np.max(np.abs(np.linalg.norm(q, axis=1)-1)) > .001:
        raise ValueError("Invalid joint rotation")
    return Rotation.from_quat(q).as_matrix().reshape(frames, 77, 3, 3), root


def _cached(target, stamp):
    from motion_hyperlink import sha256
    return (stamp.is_file() and stamp.stat().st_size == 64 and target.is_file() and 0 < target.stat().st_size <= 64*MIB
            and stamp.read_bytes() == sha256(target).encode("ascii"))


def _replace(tmp, dest):
    # A Windows reader may briefly hold the other writer's copy open.
    for attempt in range(50):
        try:
            tmp.replace(dest)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(.02)


@contextmanager
def _staged(target):
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        yield tmp
    finally:
        tmp.unlink(missing_ok=True)


def path(home, clip):
    """Use the blob digest for identity, the NPZ digest for integrity and expectedSources."""
    from motion_hyperlink import sha256
    row = lookup(clip)
    damaged = f"The recording real/{clip} is damaged. Reinstall the motion library."
    try:
        with zipfile.ZipFile(PACK) as pack:
            blob = _read(pack, f"clips/{clip}.rmc", 3*MIB)
        offset, joints = _header(blob, row["frames"])
    except DAMAGED as exc:
        raise ValueError(damaged) from exc
    folder = Path(home).resolve()/"cache"/"real"
    target = folder/(hashlib.sha256(blob).hexdigest()+".npz")
    stamp = target.with_suffix(".sha256")
    if any(p.resolve() != p for p in (folder, target, stamp)):
        raise ValueError("Use a local motion cache inside the studio.")
    folder.mkdir(parents=True, exist_ok=True)
    if _cached(target, stamp):
        return target
    try:
        local, root = _decode(blob, row["frames"], offset, joints)
    except DAMAGED as exc:
        raise ValueError(damaged) from exc
    import torch
    from compose import derive, skeleton
    from kimodo.exports.motion_io import save_kimodo_npz
    motion = derive(local, root, skeleton(77), 0., torch.float32)
    with _staged(target) as master, _staged(stamp) as digest:
        save_kimodo_npz(str(master), motion)
        digest.write_bytes(sha256(master).encode("ascii"))
        _replace(master, target)
        _replace(digest, stamp)
    return target


# What a request says about nobody and nothing. Between the characters of a Chinese verb such a word goes without a trace, elsewhere it parts what is around it.
_STOP = frozenset("a an the this that of on from to and or at it with for his her their your its someone person man woman he she they i you is are then have make let show "
                  "character animate please one them as be by just him while who hero npc player degree degrees deg".split())
_WITHIN = re.compile("[了着的]")
_FILLED = re.compile("演一段|做一段|来一段|来个|让|角色|人物|主角|表演|一位|这人|自己|完整|动作|一下|随后|然后|之后|他|她|把|个|替|演|做")
_HAN = re.compile(r"[\u3400-\u9fff]+")
# Characters of actions and things that are written in another way in traditional Chinese.
_SIMPLE = str.maketrans("開關門後轉緊運動進遠從邊幾張躺傷踢拋擲腳頭髮擊鬥槍劍書電話車樓梯繩隻雙過頂體裝東壓撐單帶貓樣輕穩試這個來兩與會說談講點貨櫃蓋掃鐵釘錘螺絲擰鈕畫牆組檢掛鉤蹌馬為無護擋閃彎騰躍滾膝攜箱擺勢醉憤興團靜觀顧",
                        "开关门后转紧运动进远从边几张躺伤踢抛掷脚头发击斗枪剑书电话车楼梯绳只双过顶体装东压撑单带猫样轻稳试这个来两与会说谈讲点货柜盖扫铁钉锤螺丝拧钮画墙组检挂钩跄马为无护挡闪弯腾跃滚膝携箱摆势醉愤兴团静观顾")
SURE = .3                                      # Share of a request, by weight, that one way of saying an action has to cover. Below it the answer is marked.
NOTHING = .15                                  # Rank below which an action is left out.
ONE_WAY = .3                                   # What that share counts beside the words that all ways of saying an action have together.


def _plain(text):
    return unicodedata.normalize("NFKC", text).casefold().translate(_SIMPLE)


def _stem(word):
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word)-len(ending) > 2:
            word = word[:-len(ending)]
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "sl":
                word = word[:-1]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def _terms(text):
    """English words and pairs of words, Chinese characters and pairs of characters."""
    text = _plain(text)
    words = [_stem(word) for word in re.findall("[a-z]+", text) if word not in _STOP]
    found = {*words, *map(" ".join, zip(words, words[1:]))}
    for part in _HAN.findall(_FILLED.sub(" ", _WITHIN.sub("", text))):
        found.update(part)
        found.update(part[i:i+2] for i in range(len(part)-1))
    return found


class _Search:
    """Keys by the ways of saying them. Rare words count more. A key is as good as the way that covers most of the request, and a little better for all the others (BM25)."""

    def __init__(self, texts):
        self.ways = {key: [_terms(text) for text in dict.fromkeys(ways)] for key, ways in texts.items()}
        self.counts = {}
        for key, (name, *others) in self.ways.items():
            count = Counter({term: 3 for term in name})
            for way in others:
                count.update(way)
            self.counts[key] = count
        self.holds = Counter(term for count in self.counts.values() for term in count)
        self.sizes = {key: sum(count.values()) for key, count in self.counts.items()}
        self.mean = sum(self.sizes.values())/max(len(self.sizes), 1) or 1.
        self.exact = {}
        for key, ways in texts.items():
            for text in ways:
                self.exact.setdefault(_plain(text).strip(), key)

    def weigh(self, terms):
        holds, n = self.holds, len(self.counts)
        return {term: math.log(1+(n-holds[term]+.5)/(holds[term]+.5))*(.35 if len(term) == 1 else 1.) for term in terms}

    def __call__(self, text):
        """[(rank, share of the request that one way of saying it covers, key)], the best first."""
        weight = self.weigh(_terms(text))
        whole, scores = sum(weight.values()), Counter()
        for term, value in weight.items():
            for key, count in self.counts.items() if self.holds[term] else ():
                if n := count[term]:
                    scores[key] += value*n*2.2/(n+1.2*(.7+.3*self.sizes[key]/self.mean))
        rows = []
        # Without the English word that says most, the others are chance.
        words = [term for term in weight if term.isascii() and " " not in term]
        main = max(words, key=weight.get, default=None)
        for key, score in scores.items():
            covered = max(sum(weight[term] for term in weight.keys() & way) for way in self.ways[key])/whole
            if main and main not in self.counts[key]:
                covered /= 2
            rows.append((score/whole+ONE_WAY*covered, covered, key))
        exact = self.exact.get(_plain(text).strip())
        return sorted(((9., 1., key) if key == exact else (rank, covered, key) for rank, covered, key in rows), key=lambda row: -row[0])



def _against(text, facts):
    """How many things that a request says about turn, side and way are different in a recording, and a little for a turn that is not quite as asked."""
    turn, ahead, wrong = facts.get("turnDegrees"), facts.get("aheadMetres"), 0.
    if type(turn) in (int, float):
        asked = re.search(r"(\d{2,3}) ?(?:度|°|deg)", text)
        off = abs(abs(turn)-int(asked[1])) if asked else 0
        wrong += (off > 15)+min(off, 360)/1000
        for side, words in ((1, "左转|向左转|往左转|左拐|turn(?:s|ing)?(?: to the)? left"), (-1, "右转|向右转|往右转|右拐|turn(?:s|ing)?(?: to the)? right")):
            wrong += bool(re.search(words, text)) and turn*side < 20
    if "inPlace" in facts:
        wrong += not facts["inPlace"] and bool(re.search("原地|in place|on the spot", text))
    if type(ahead) in (int, float) and abs(ahead) > .5:
        wrong += bool(re.search("往前|向前|forward", text) if ahead < 0 else re.search("后退|倒退|倒着走|倒着跑|往后走|向后走|backward", text))
    return wrong


@lru_cache(1)
def _guide():
    import motion_recipes
    rows = {}
    for action, items in (("actions", motion_recipes.recipes()), ("example", map(motion_recipes.example, motion_recipes.examples()))):
        for row in items:
            key = row["id"]
            labels = [row["title"], *row.get("aliases", ()), key]
            if key in rows:
                labels.extend(rows[key][1])
            rows[key] = (action, labels)
    return rows, _Search({key: labels for key, (_, labels) in rows.items()})


def _named(row, own):
    """(Chinese name, English name) of a recording. One without a name of its own has those of its action."""
    return row["name"], row.get("nameEn") or (own.get("nameEn", "") if row["name"] == own.get("name") else "")


@lru_cache(1)
def _families(*file):
    """The clips, the clips of each action with the best first, what is said about it, and the search over all actions. One reading of the pack for all of it."""
    clips, said = _index(*file)
    rows, texts = {}, {}
    for ident, row in clips.items():
        rows.setdefault(row.get("family", ident), []).append(ident)
    for key, idents in rows.items():
        own = said.get(key, {})
        ways = [own.get("name") or clips[idents[0]]["name"], own.get("nameEn"), *own.get("say", ())]
        for ident in idents:
            ways += [*_named(clips[ident], own), clips[ident].get("words")]
        texts[key] = [text for text in dict.fromkeys(ways) if text]
    return clips, rows, said, _Search(texts)


def _short(text, limit):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit-1]+"…"


def _line(row, name, english, weak):
    facts = row.get("facts", {})
    seconds = facts.get("seconds")
    if type(seconds) not in (float, int) or not 0 < seconds <= 120:
        seconds = row["frames"]/30
    parts = [f"real/{row['id']} {_short(name, 48 if english else 24)}", f"{seconds:.1f} "+("s" if english else "秒")]
    fact = facts.get("textEn" if english else "text")
    if isinstance(fact, str) and fact.strip():
        # Whole statements only. Half a number is a wrong number.
        fact, gap = " ".join(fact.split()), ", " if english else " · "
        while len(fact) > (100 if english else 56) and gap in fact:
            fact = fact.rpartition(gap)[0]
        parts.append(_short(fact, 100))
    return " · ".join(parts)+(" · ≈" if weak else "")


def find(want, count=3):
    """Return the guide selectors and source names in question order, without opening a recording."""
    from motion_hyperlink import planner
    file = _file()
    clips, rows, said, search = _families(*file) if file else ({}, {}, {}, None)
    guide, ask = _guide() if planner() else ({}, None)
    result, credits = [], {}
    for sentence in want:
        text = _plain(sentence)
        english = 2*len(re.findall("[a-z]+", text)) > sum(map(len, _HAN.findall(text)))
        weight, options = search.weigh(_terms(text)) if search else {}, []
        for order, (rank, covered, key) in enumerate(search(text)[:12] if search else ()):
            if rank < NOTHING:
                continue
            own, choice = said.get(key, {}), []
            for i, ident in enumerate(rows[key]):
                names = _named(clips[ident], own)
                said_here = sum(value for term, value in weight.items() if term in _terms(" ".join(names)))
                choice.append((_against(text, clips[ident].get("facts", {})), -said_here, i, ident))
            choice.sort()
            options.append((-rank+.6*int(choice[0][0]), order, covered < SURE or choice[0][0] >= 1, [ident for *_, ident in choice], own))
        lines, more = [], []
        for _, _, weak, idents, own in sorted(options, key=lambda row: row[:2])[:count]:
            row = clips[idents[0]]
            names = _named(row, own)
            lines.append(_line(row, english and names[1] or names[0], english, weak))
            more.append((" · also " if english else " · 另有 ")+" ".join(idents[1:5]) if idents[1:] else "")
            credits[f"{_short(row['credit']['title'], 40)} {_short(row['credit']['license'], 24)}"] = None
        suggestions = []
        for rank, covered, key in (ask(text) if ask else ())[:2]:
            if rank < NOTHING:
                break
            action, labels = guide[key]
            title = next((label for label in labels[1:] if not _HAN.search(label) and label != key), key.replace("-", " ")) if english else labels[0]
            suggestions.append(("" if covered >= .8 else "≈ ")+"motion_guide "+json.dumps({action: [key] if action == "actions" else key}, separators=(",", ":"))+" "+_short(title, 60))
        # The other recordings of an action are the first thing to go without when an answer gets long.
        room = 950-len(json.dumps([sentence[:64], lines, suggestions], ensure_ascii=False))-60
        for i, text_ in enumerate(more):
            if len(text_) <= room:
                lines[i] = lines[i].removesuffix(" · ≈")+text_+(" · ≈" if lines[i].endswith(" · ≈") else "")
                room -= len(text_)
        item = dict(want=_short(sentence, 64), clips=lines, guide=suggestions)
        while lines and len(json.dumps(item, ensure_ascii=False)) > 950:
            lines.pop()
        if not lines and not suggestions:
            item["message"] = "No match." if english else "没有找到相符的动作。"
        result.append(item)
    return dict(readOnly=True, results=result, **({"sources": list(credits)} if credits else {}))
