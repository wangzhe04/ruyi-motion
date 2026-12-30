"""Who made a motion that somebody uses: author, title, licence, address and what was changed. It goes along with everything that is made of it.

Credits come from the request, a .credits.json file beside the source, the copyright line of a glTF file, a studio receipt or the recording index.
One worker makes one job, so what it uses is kept here while it runs. Without credits nothing changes.

Standard library only."""
import json
import os
import tempfile
from pathlib import Path

FILE = "CREDITS.txt"
FIELDS = ("title", "author", "license", "url")
MOST, LONG, BUDGET = 128, 512, 256*1024
# What was done to the work of others, for whoever reads the list. A step that changes nothing adds nothing.
DONE = dict(motion_asset_import="moved to another skeleton at 30 frames per second", motion_compose="cut, joined or edited", motion_loop="made into a loop", motion_keyframe="poses changed by hand",
            motion_perform="style and small movements changed", motion_fit="fitted to other things", motion_scene="played together with others", kimodo_generate="a part made again by a model",
            motion_follow="copied from the film")
# These only look at a motion, or have a receipt that nobody passes on.
LOOKING = ("motion_analyze", "motion_audition", "kimodo_score", "motion_listen", "motion_asset_ue")
SCHEMA = dict(type="array", minItems=1, maxItems=8, description="Who made this file, if its licence asks for a credit or you know it. The engine carries it through every edit, loop, blend and scene, "
              "says it in the receipt and writes it into what is exported.", items=dict(type="object", additionalProperties=False, anyOf=[dict(required=["author"]), dict(required=["title"])], properties=dict(
                  author=dict(type="string", minLength=1, maxLength=LONG), title=dict(type="string", minLength=1, maxLength=LONG),
                  license=dict(type="string", minLength=1, maxLength=LONG, description="As it is called, e.g. CC BY 4.0."), url=dict(type="string", minLength=1, maxLength=LONG),
                  changes=dict(type="string", minLength=1, maxLength=LONG, description="What was changed before it came here. The engine adds what it does itself."))))
_now = []


def _plain(value, where):
    if isinstance(value, str):
        value = " ".join("".join(c if c.isprintable() else " " for c in value).split())
    if not isinstance(value, str) or not value or len(value) > LONG:
        raise ValueError(f"{where} is a text of 1 to {LONG} characters.")
    return value


def clean(rows, where="credits"):
    """Rows in a receipt, with a verbatim glTF notice when it cannot fit on one line."""
    rows = rows.get("credits", [rows]) if isinstance(rows, dict) else rows
    if not isinstance(rows, list) or not 1 <= len(rows) <= MOST or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{where} is a list of 1 to {MOST} objects with author, title, license, url and changes.")
    result = []
    for row in rows:
        made = {key: _plain(row[key], f"{where}: {key}") for key in FIELDS if row.get(key) is not None}
        if "copyright" in row:
            notice = row["copyright"]
            if made or not isinstance(notice, str) or len(notice) > BUDGET or not notice.strip():
                raise ValueError(f"{where}: supply a separate copyright notice within 256 KiB.")
            made["copyright"] = notice
        elif not made.keys() & {"author", "title"}:
            raise ValueError(f"{where}: each entry names an author or a title.")
        changes = row.get("changes", [])
        if not isinstance(changes, (str, list)):
            raise ValueError(f"{where}: changes must be text or a list of changes. 改动请写成文字或列表。")
        changes = [_plain(text, f"{where}: changes") for text in ([changes] if isinstance(changes, str) else changes)]
        result.append(dict(made, **({"changes": changes} if changes else {})))
    return result


def _identity(row):
    return {key: row[key] if key in ("url", "copyright") else row[key].casefold() for key in (*FIELDS, "copyright") if key in row}


def _matches(a, b):
    common = a.keys() & b.keys()
    return bool(common & {"author", "title"}) and all(a[key] == b[key] for key in common)


def _ambiguous(identity, identities):
    """Look ahead too. A licence may arrive before either of two works with the same title."""
    known = {}
    for other in identities:
        if _matches(identity, other):
            if any(known[key] != other[key] for key in known.keys() & other.keys()):
                return True
            known.update(other)
    return False


def merged(*lists):
    """Every work once. Combine incomplete records only when their matches agree."""
    rows = [row for group in lists for row in group]
    identities = list(map(_identity, rows))
    result, works, exact = [], [], {}
    for row, identity in zip(rows, identities):
        key = tuple(identity.items())
        old = exact.get(key)
        combine = old is None and "copyright" not in identity and not _ambiguous(identity, identities)
        if combine:
            old = next((item for item in works if _matches(_identity(item), identity)), None)
        if old is None:
            exact[key] = old = dict(row)
            if combine:
                works.append(old)
            result.append(old)
            if len(result) > MOST:
                raise ValueError(f"Keep at most {MOST} credits per job. 每个任务最多保留 {MOST} 条署名。")
            continue
        exact[key] = old
        old.update({key: row[key] for key in FIELDS if key in row and key not in old})
        changes = list(dict.fromkeys([*old.get("changes", ()), *row.get("changes", ())]))
        if changes:
            old["changes"] = changes
    return result


def _glb(path):
    """What a glTF file says about itself. One of this engine has the whole list, any other a line of text."""
    from motion_asset_gltf import unpack
    try:
        doc, _ = unpack(path)
        extras = doc.get("extras")
        line = doc["asset"].get("copyright")
    except (ValueError, KeyError, AttributeError, TypeError, RecursionError):
        return []                                              # The reader checks the file format.
    if isinstance(extras, dict) and extras.get("credits"):
        if extras.get("schema") == "ruyi.motion.glb.v1":
            return clean(extras["credits"], path.name)
        # Foreign extras need not use our format. Keep the copyright line as well.
        try:
            found = clean(extras["credits"], path.name)
        except ValueError:
            found = []
    else:
        found = []
    if isinstance(line, str) and line.strip():
        plain = len(line) <= LONG and line.isprintable() and " ".join(line.split()) == line
        found += clean([dict(author=line) if plain else dict(copyright=line)], path.name)
    return found


def _readings_digest(name, path, rows):
    from motion_hyperlink import delivery_digest, sha256
    return delivery_digest(dict(path=name, sha256=sha256(path), credits=rows))


def keep_readings(job, target):
    """Publish the credit record before the readings become available, even if the fit stops."""
    from plugin import save
    if rows := now():
        name = f"jobs/{job.name}/{target.name}"
        save(job/(target.name+".credits.json"), dict(credits=rows, sha256=_readings_digest(name, target, rows)))


def _job(job, name, path):
    from motion_film import NAME
    from motion_hyperlink import delivery_digest, sha256
    receipt, stamp = job/"status.json", job/"delivery.json"
    changed = f"Credits no longer match {name}. Check the source. 署名与文件不符，请核对来源。"
    if receipt.resolve() != receipt or stamp.resolve() != stamp:
        raise ValueError(changed)
    status = json.loads(receipt.read_text("utf8")) if receipt.is_file() else {}
    manifest = status.get("rlink") or {}
    if stamp.exists() or "credits" in manifest:
        if not stamp.is_file() or json.loads(stamp.read_text("utf8")) != dict(sha256=delivery_digest(status)):
            raise ValueError(changed)
    if "credits" in manifest:
        if not any(Path(item["path"]) == Path(name) and item["sha256"] == sha256(path) for item in manifest["artifacts"]):
            raise ValueError(changed)
        return clean(manifest["credits"], name)
    if Path(name) == Path("jobs")/job.name/NAME:
        record = job/(NAME+".credits.json")
        if record.resolve() != record:
            raise ValueError(changed)
        if record.is_file():
            saved = json.loads(record.read_text("utf8"))
            rows = saved.get("credits")
            if saved.get("sha256") != _readings_digest(f"jobs/{job.name}/{NAME}", path, rows):
                raise ValueError(changed)
            return clean(rows, name)
    return _glb(path) if name.lower().endswith((".glb", ".gltf")) else []


def of(home, name, path=None):
    """The credits of one source of the studio. path is the copy that a worker reads, if there is one."""
    name = Path(name).as_posix()
    parts = name.split("/")
    if parts[0] == "real":
        from motion_library import lookup
        return clean(lookup(name[5:])["credit"], name)
    if parts[0] in ("jobs", "motions") and len(parts) > 2:
        return _job(home/"jobs"/parts[1], name, path or home/name)
    found, beside = [], home/(name+".credits.json")
    if beside.resolve() != beside:
        raise ValueError(f"Use a local file for {name}.credits.json. 请使用本地署名文件。")
    if beside.is_file():
        if beside.stat().st_size > BUDGET:
            raise ValueError(f"{name}.credits.json is too large for a list of credits.")
        try:
            found = clean(json.loads(beside.read_text("utf-8-sig")), f"{name}.credits.json")
        except ValueError as exc:
            raise ValueError(f"The credits beside {name} cannot be read, and they must not get lost: {str(exc)[:200]}") from None
    if parts[-1].lower().endswith((".glb", ".gltf")):
        found += _glb(path or home/name)
    return found


def used(args):
    """The sources that a result is made of. What is only compared with, or is no motion, needs no credit."""
    from motion_hyperlink import sources
    return sources({key: value for key, value in args.items() if key not in ("craft", "reference", "criteria", "cameraPath", "constraintFile", "restSource")})


def gather(home, operation, args, snapshots=None):
    """Everything that this job owes a credit to."""
    if operation in LOOKING:
        return []
    rows = merged(clean(args["credits"]) if "credits" in args else [], *(of(home, name, (snapshots or {}).get(name)) for name in used(args)))
    done = DONE.get(operation)
    if done:
        for row in rows:
            row["changes"] = list(dict.fromkeys([*row.get("changes", ()), done]))
    if len(json.dumps(rows, ensure_ascii=False).encode("utf8")) > BUDGET:
        raise ValueError("Keep the credit list under 256 KiB. 署名列表请控制在 256 KiB 以内。")
    return rows


def begin(rows):
    _now[:] = rows


def now():
    """What the job that runs in this process owes. A copy, or an empty list."""
    return json.loads(json.dumps(_now))


def line(row):
    """One entry for the copyright field."""
    title, author = row.get("title"), row.get("author")
    text = f"\"{title}\" by {author}" if title and author else title and f"\"{title}\"" or author or row["copyright"]
    text += f", {row['license']}" if "license" in row else ""
    text += f", {row['url']}" if "url" in row else ""
    return text+(f" (changed: {'; '.join(row['changes'])})" if row.get("changes") else "")


def text(rows):
    """The file that lies beside what was exported."""
    return ("This motion uses the work of others. Keep this text with it when you pass it on.\n这个动作用了别人的作品。转给别人时，请把这份说明一起带上。\n\n"
            + "".join(f"{k}. {line(row)}\n" for k, row in enumerate(rows, 1)))


def publish(path, rows):
    """Install a complete file once. A retry can reuse it, but cannot overwrite a different credit."""
    data = text(rows).encode("utf8")
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        os.link(tmp, path)
    except FileExistsError:
        if path.resolve() != path or path.read_bytes() != data:
            raise ValueError("Credit file already exists. Check it before retrying. 署名文件已存在，请核对后重试。") from None
    finally:
        tmp.unlink()


def write(folders, rows):
    for folder in folders if rows else ():
        publish(Path(folder)/FILE, rows)
