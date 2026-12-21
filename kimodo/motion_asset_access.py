"""Local-only grants for native projects. MCP can choose a grant but cannot create one."""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion_editor import ALIASES, GRANTS, direct, fingerprint_asset, read
from motion_hyperlink import sha256


def entry(kind, key):
    if not ALIASES.fullmatch(key) and not (
            kind == "blend" and len(key) == 64 and all(c in "0123456789abcdef" for c in key)):
        raise ValueError("Use a short lower-case project alias")
    return direct(GRANTS / f"input-{kind}-{key}.json")


def grant(kind, key, record):
    path = entry(kind, key)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError("Alias exists. Revoke it locally before replacing a grant.")
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), "utf8")
        os.rename(tmp, path)  # Complete or absent. Windows also refuses a grant that appeared meanwhile.
    finally:
        tmp.unlink(missing_ok=True)


def trust_blend(path, revoke=False):
    if path.suffix.lower() != ".blend":
        raise ValueError("Choose a trusted .blend file")
    digest = fingerprint_asset(path.resolve(strict=True))["sha256"]
    if revoke:
        entry("blend", digest).unlink()
    elif not entry("blend", digest).exists():
        grant("blend", digest, dict(sha256=digest))
    return digest


def check_blend(path):
    digest = sha256(path)
    file = entry("blend", digest)
    if not file.is_file() or read(file) != {"sha256": digest}:
        raise ValueError("This .blend version has no local grant. For a trusted file run "
                         "motion_asset_access.py trust-blend <file> locally first.")


def ue_files(record):
    from motion_asset_ue import asset_name
    editor, project = (direct(Path(record[k])) for k in ("editor", "project"))
    if (not editor.is_absolute() or not project.is_absolute() or
            editor.name.lower() != "unrealeditor-cmd.exe" or project.suffix.lower() != ".uproject"):
        raise ValueError("Choose a trusted UnrealEditor-Cmd.exe and a .uproject")
    files = {"project": project, "editor": editor}
    for k in ("asset", "mesh"):
        if record.get(k):
            name = asset_name(record[k])
            path = direct(project.parent / "Content" / (name[6:] + ".uasset"))
            files[k] = path
            for ext in (".uexp", ".ubulk"):
                extra = direct(path.with_suffix(ext))
                if extra.exists():
                    files[k+ext] = extra
    return {key: fingerprint_asset(path) for key, path in files.items()}


def bind_ue(alias, editor, project, asset, mesh=None):
    from motion_asset_ue import asset_name
    record = dict(editor=str(editor.resolve(strict=True)), project=str(project.resolve(strict=True)),
                  asset=asset_name(asset), mesh=asset_name(mesh) if mesh else None)
    grant("ue", alias, dict(record, files=ue_files(record)))


def check_ue(alias):
    file = entry("ue", alias)
    if not file.is_file():
        raise ValueError("Unknown sequence alias. Register it locally with motion_asset_access.py grant-ue.")
    record = read(file)
    if ue_files(record) != record["files"]:
        raise ValueError("UE source or editor changed. Revoke and re-grant the sequence locally.")
    return record


def registered():
    out = []
    for path in sorted(GRANTS.glob("input-ue-*.json"))[:128]:
        alias = path.stem[len("input-ue-"):]
        if ALIASES.fullmatch(alias):
            try:
                record = read(entry("ue", alias))
                out.append(dict(alias=alias, asset=record["asset"], sha256=record["files"]["asset"]["sha256"]))
            except (OSError, ValueError, KeyError, TypeError):
                out.append(dict(alias=alias, invalid=True, note="Damaged grant. Revoke it locally and grant again."))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for key in ("trust-blend", "revoke-blend"):
        commands.add_parser(key).add_argument("path", type=Path)
    bind = commands.add_parser("grant-ue")
    bind.add_argument("alias")
    bind.add_argument("--editor", type=Path, required=True)
    bind.add_argument("--project", type=Path, required=True)
    bind.add_argument("--asset", required=True)
    bind.add_argument("--mesh")
    commands.add_parser("revoke-ue").add_argument("alias")
    commands.add_parser("list-ue")
    args = parser.parse_args()
    if args.command.endswith("-blend"):
        print(trust_blend(args.path, revoke=args.command == "revoke-blend"))
    elif args.command == "grant-ue":
        bind_ue(args.alias, args.editor, args.project, args.asset, args.mesh)
    elif args.command == "revoke-ue":
        entry("ue", args.alias).unlink()
    else:
        print(json.dumps(registered(), ensure_ascii=False))


if __name__ == "__main__":
    main()
