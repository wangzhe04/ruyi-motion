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
def _index(file, size, modified):
    from motion_credits import clean
    try:
        if size > 64*MIB:
            raise ValueError("Pack too large")
        with zipfile.ZipFile(file) as pack:
            names = pack.namelist()
            if len(names) > 4096 or len(set(names)) != len(names):
                raise ValueError("Invalid directory")
            book = json.loads(_read(pack, "index.json", 2*MIB))
        if (book["schema"] not in ("ruyi.real.v0", "ruyi.real.v1") or book["fps"] != 30 or book["skeleton"] != "somaskel77"
                or not isinstance(book["clips"], list) or len(book["clips"]) > 4095):
            raise ValueError("Unknown format")
        clips, sources = {}, {}
        for key, row in book["sources"].items():
            credit = dict(title=row["title"], author=row["by"], license=row["licence"], url=row["url"], changes=book["changes"])
            if None in credit.values():
                raise ValueError("Missing source credit")
            sources[key] = clean(credit)[0]
        for row in book["clips"]:
            key, frames = row["id"], row["frames"]
            if (len(key) > 64 or not ID.fullmatch(key) or key in clips or type(frames) is not int or not 1 <= frames <= 3600
                    or not isinstance(row["name"], str) or not 1 <= len(row["name"]) <= 256
                    or any(not isinstance(row.get(name, ""), str) or len(row.get(name, "")) > 512 for name in ("words", "nameEn"))
                    or not isinstance(row.get("group", ""), str) or not isinstance(row.get("facts", {}), dict)):
                raise ValueError("Invalid clip")
            clips[key] = dict(row, credit=sources[row["source"]])
        said = book.get("families", {})
        if any(not isinstance(text, str) or not 1 <= len(text) <= 256 for row in said.values() for text in (row["name"], row["nameEn"], *row["say"])):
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
    return PACK, stat.st_size, stat.st_mtime_ns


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


# Words of a request that say nothing about the action. In Chinese they are taken out before the characters are paired.
_STOP = frozenset("a an the this that of in on from to and or at it with into for his her their your its someone person man woman he she they i you is are then have make let show "
                  "character animate please one them as be by off out just him while who".split())
_FILLED = re.compile("演一段|做一段|让|角色|人物|表演|一位|这人|自己|完整|动作|一下|随后|然后|之后|他的|他|她|的|了|着|把|个|替|演|做")
_HAN = re.compile(r"[\u3400-\u9fff]+")
SURE, NOTHING = .3, .15                        # Share of a request, by weight, that a match has to cover: below the first it is marked, below the second it is left out.


def _stem(word):
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word)-len(ending) > 2:
            word = word[:-len(ending)]
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "sl":
                word = word[:-1]
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def _terms(text):
    """How often each English word and pair of words, Chinese character and pair of characters comes."""
    text = text.casefold()
    words = [_stem(word) for word in re.findall("[a-z]+", text) if word not in _STOP]
    found = Counter(words)
    found.update(map(" ".join, zip(words, words[1:])))
    for part in _HAN.findall(_FILLED.sub(" ", text)):
        found.update(part)
        found.update(part[i:i+2] for i in range(len(part)-1))
    return found


class _Search:
    """Texts by key, ranked by the words they share with a request. A rare word counts more, a repeated one a little more, a name three times (BM25)."""

    def __init__(self, texts):
        self.counts = {}
        for key, (name, *others) in texts.items():
            count = Counter({term: 3*n for term, n in _terms(name).items()})
            for text in others:
                count.update(_terms(text))
            self.counts[key] = count
        self.holds = Counter(term for count in self.counts.values() for term in count)
        self.sizes = {key: sum(count.values()) for key, count in self.counts.items()}
        self.mean = sum(self.sizes.values())/max(len(self.sizes), 1) or 1.

    def __call__(self, text):
        """[(share of the request that is covered, key)], the best first."""
        scores, whole = Counter(), 0.
        for term in _terms(text):
            holds = self.holds[term]
            weight = math.log(1+(len(self.counts)-holds+.5)/(holds+.5))*(.35 if len(term) == 1 else 1.)
            whole += weight
            for key, count in self.counts.items() if holds else ():
                if n := count[term]:
                    scores[key] += weight*n*2.2/(n+1.2*(.7+.3*self.sizes[key]/self.mean))
        return sorted(((score/whole, key) for key, score in scores.items()), key=lambda row: -row[0])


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


def _names(row):
    return " ".join([row["name"], row.get("nameEn", "")]).rstrip()


@lru_cache(1)
def _families(file, size, modified):
    """The clips of one action, the best first, and the search over all actions."""
    clips, said = _index(file, size, modified)
    rows, texts = {}, {}
    for ident, row in clips.items():
        rows.setdefault(row.get("family", ident), []).append(ident)
    for key, idents in rows.items():
        own = said.get(key, {})
        names = dict.fromkeys(_names(clips[ident]) for ident in idents)
        words = dict.fromkeys(clips[ident].get("words", "") for ident in idents)
        texts[key] = [own.get("name") or next(iter(names)), *names, *words, *own.get("say", ())]
    return rows, said, _Search(texts)


def _short(text, limit):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit-1]+"…"


def _line(row, name, others, english, weak):
    facts, source = row.get("facts", {}), row["credit"]
    seconds = facts.get("seconds")
    if type(seconds) not in (float, int) or not 0 < seconds <= 120:
        seconds = row["frames"]/30
    fact = english and facts.get("textEn") or facts.get("text")
    parts = [f"real/{row['id']} {_short(name, 40 if english else 24)}", f"{seconds:.1f} "+("s" if english else "秒")]
    if isinstance(fact, str) and fact.strip():
        parts.append(_short(fact, 100 if english else 42))
    parts.append(_short(source["title"], 23)+" "+_short(source["license"], 18))
    if others:
        parts.append(("also " if english else "另有 ")+" ".join(others))
    return " · ".join(parts)+(" · ≈" if weak else "")


def find(want, count=3):
    """Return the guide selectors and source names in question order, without opening a recording."""
    from motion_hyperlink import planner
    file = _file()
    rows, said, search = _families(*file) if file else ({}, {}, None)
    clips = index()
    guide, ask = _guide() if planner() else ({}, None)
    result = []
    for sentence in want:
        text, english = sentence.strip(), not _HAN.search(sentence)
        asked = _terms(text).keys()
        lines = []
        for share, key in (search(text) if search else ())[:count]:
            if share < NOTHING:
                break
            # The clip whose own name says most of the request, or else the best one.
            idents = sorted(rows[key], key=lambda ident: -len(asked & _terms(_names(clips[ident])).keys()))
            row, own = clips[idents[0]], said.get(key, {})
            name = row.get("nameEn") or (own.get("nameEn") if row["name"] == own.get("name") else "") if english else ""
            lines.append(_line(row, name or row["name"], idents[1:5], english, share < SURE))
        suggestions = []
        for share, key in (ask(text) if ask else ())[:2]:
            if share < NOTHING:
                break
            action, labels = guide[key]
            prefix = "" if any(text.casefold() == label.casefold() for label in labels) else "≈ "
            suggestions.append(prefix+"motion_guide "+json.dumps({action: [key] if action == "actions" else key}, separators=(",", ":"))+" "+labels[0])
        item = dict(want=_short(sentence, 64), clips=lines, guide=suggestions)
        while lines and len(json.dumps(item, ensure_ascii=False)) > 950:
            lines.pop()
        if not lines and not suggestions:
            item["message"] = "No match." if english else "没有找到相符的动作。"
        result.append(item)
    return dict(readOnly=True, results=result)
