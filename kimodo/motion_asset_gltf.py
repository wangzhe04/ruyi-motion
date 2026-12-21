"""Stage a glTF animation without following any paths provided by the document."""
import json
from pathlib import Path
import struct
from urllib.parse import unquote


def _json(raw):
    try:
        return json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("Damaged glTF JSON. Export the file again.") from exc


def _rows(doc, key):
    rows = doc.get(key, [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Invalid glTF {key}. Expected a list of objects.")
    return rows


def unpack(path):
    if path.suffix.lower() == ".gltf":
        return _json(path.read_bytes()), b""
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError("Truncated GLB")
    magic, version, total, size, tag = struct.unpack_from("<4sIII4s", raw)
    if (magic != b"glTF" or version != 2 or total != len(raw) or size % 4 or
            tag != b"JSON" or size > total-20):
        raise ValueError("Expected a glTF 2 GLB JSON chunk")
    tail = raw[20+size:]
    if tail and (len(tail) < 8 or struct.unpack_from("<I4s", tail) != (len(tail)-8, b"BIN\0")):
        raise ValueError("Invalid GLB binary chunk")
    return _json(raw[20:20+size]), tail


def stage(path, directory, args, source):
    doc, tail = unpack(path)
    if not isinstance(doc, dict) or not isinstance(doc.get("asset"), dict) or doc["asset"].get("version") != "2.0":
        raise ValueError("Expected glTF 2.0")
    # Material images are irrelevant to motion. No filesystem, web or inline image loads.
    for image in _rows(doc, "images"):
        image.clear()
        image["uri"] = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
                        "AAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    supplied = set(args.get("buffers", ()))
    used = set()
    for i, item in enumerate(_rows(doc, "buffers")):
        uri = item.get("uri")
        if uri is None and i == 0 and tail:
            continue
        if not isinstance(uri, str):
            raise ValueError("Missing glTF binary buffer")
        if uri.startswith(("data:application/octet-stream;base64,", "data:application/gltf-buffer;base64,")):
            continue
        # Resolve only the *logical* name, and use an immutable snapshot of an explicitly declared input.
        name = unquote(uri).removeprefix("./")
        if (any(c in name for c in "\\:?#\0") or any(p in ("", ".", "..") for p in name.split("/"))
                or not name.lower().endswith(".bin")):
            raise ValueError("Use embedded glTF buffers or relative .bin paths in this directory")
        logical = (Path(args["source"]).parent / name).as_posix()
        if logical not in supplied:
            raise ValueError(f"Declare {logical} in buffers, or export a self-contained GLB")
        staged = f"buffer-{i}.bin"
        item["uri"] = staged
        target = directory / staged
        if logical in used:
            raise ValueError("Duplicate external glTF buffer. Export as GLB.")
        target.write_bytes(source(logical, {".bin"}, 128).read_bytes())
        used.add(logical)
    if used != supplied:
        raise ValueError("Only declare .bin buffers used by this asset")
    dst = directory / ("input" + path.suffix.lower())
    try:
        body = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except (ValueError, RecursionError) as exc:
        raise ValueError("Damaged glTF JSON. Export the file again.") from exc
    if dst.suffix == ".glb":
        body += b" " * (-len(body) % 4)
        head = struct.pack("<4sIII4s", b"glTF", 2, 20+len(body)+len(tail), len(body), b"JSON")
        dst.write_bytes(head + body + tail)
    else:
        dst.write_bytes(body)
    return dst
