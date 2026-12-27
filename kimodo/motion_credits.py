"""Who made a motion that somebody uses: author, title, licence, address and what was changed. It goes along with everything that is made of it.

A source brings its credits in one of four ways: `credits` in the request, a file beside it that is called like it with .credits.json at the end, the copyright line of a glTF
file, or the receipt of the job of this studio that it comes from. One worker makes one job, so what it uses is kept here while it runs. Without credits nothing changes: no
field, no file.

Standard library only."""
import json
from pathlib import Path
import struct

FILE = "CREDITS.txt"
FIELDS = ("title", "author", "license", "url")
MOST, LONG = 24, 512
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
    if not isinstance(value, str) or not value.strip() or len(value) > LONG:
        raise ValueError(f"{where} is a text of 1 to {LONG} characters.")
    return " ".join("".join(c if c.isprintable() else " " for c in value).split())


def clean(rows, where="credits"):
    """Rows as they stand in a receipt: known fields, one line each, and changes as a list."""
    rows = rows.get("credits", [rows]) if isinstance(rows, dict) else rows
    if not isinstance(rows, list) or not 1 <= len(rows) <= MOST or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{where} is a list of 1 to {MOST} objects with author, title, license, url and changes.")
    result = []
    for row in rows:
        made = {key: _plain(row[key], f"{where}: {key}") for key in FIELDS if row.get(key) is not None}
        if not made.keys() & {"author", "title"}:
            raise ValueError(f"{where}: each entry names an author or a title.")
        changes = row.get("changes") or []
        changes = [_plain(text, f"{where}: changes") for text in ([changes] if isinstance(changes, str) else changes)][:MOST]
        result.append(dict(made, **({"changes": changes} if changes else {})))
    return result


def merged(*lists):
    """Every work once. What was changed in different places is put together."""
    result = {}
    for row in (row for rows in lists for row in rows):
        key = tuple(row.get(name, "").casefold() for name in FIELDS)
        old = result.setdefault(key, dict(row))
        changes = list(dict.fromkeys([*old.get("changes", ()), *row.get("changes", ())]))
        if changes:
            old["changes"] = changes
    return list(result.values())


def _glb(path):
    """What a glTF file says about itself. One of this engine has the whole list, any other a line of text."""
    with path.open("rb") as stream:
        if path.suffix.lower() == ".glb":
            head = stream.read(20)
            size = struct.unpack_from("<I", head, 12)[0] if len(head) == 20 and head[:4] == b"glTF" else 0
            raw = stream.read(size) if size <= 64*1024**2 else b""
        else:
            raw = stream.read()
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
        extras = doc.get("extras")
        if isinstance(extras, dict) and extras.get("credits"):
            return clean(extras["credits"], path.name)
        line = doc["asset"].get("copyright")
        return clean([dict(author=line[:LONG], title=path.stem[:LONG])], path.name) if isinstance(line, str) and line.strip() else []
    except (ValueError, KeyError, AttributeError, TypeError, RecursionError):
        return []                                              # The reader says what is wrong with a damaged file.


def of(home, name, path=None):
    """The credits of one source of the studio. path is the copy that a worker reads, if there is one."""
    parts = name.split("/")
    if parts[0] in ("jobs", "motions") and len(parts) > 2:
        try:
            status = json.loads((home/"jobs"/parts[1]/"status.json").read_text("utf8"))
            rows = status["rlink"].get("credits", [])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return []                                          # Made before there were credits, or by nobody who keeps receipts.
        return clean(rows, name) if rows else []
    found, beside = [], home/(name+".credits.json")
    if beside.is_file():
        if beside.stat().st_size > 256*1024:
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
    return merged([dict(row, changes=list(dict.fromkeys([*row.get("changes", ()), done]))) if done else row for row in rows])[:MOST]


def begin(rows):
    _now[:] = rows


def now():
    """What the job that runs in this process owes. A copy, or an empty list."""
    return json.loads(json.dumps(_now))


def line(row):
    """One entry in one line, as a copyright field has room for."""
    title, author = row.get("title"), row.get("author")
    text = f"\"{title}\" by {author}" if title and author else title and f"\"{title}\"" or author
    text += f", {row['license']}" if "license" in row else ""
    text += f", {row['url']}" if "url" in row else ""
    return text+(f" (changed: {'; '.join(row['changes'])})" if row.get("changes") else "")


def text(rows):
    """The file that lies beside what was exported."""
    return ("This motion uses the work of others. Keep this text with it when you pass it on.\n这个动作用了别人的作品。转给别人时，请把这份说明一起带上。\n\n"
            + "".join(f"{k}. {line(row)}\n" for k, row in enumerate(rows, 1)))


def write(folders, rows):
    for folder in folders if rows else ():
        (Path(folder)/FILE).write_text(text(rows), "utf8")
