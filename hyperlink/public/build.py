"""Build the HyperLink Windows distribution from three verified public archives.

Python 3.11+. Never point this at a prepared or installed tree.
"""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "kimodo")]
from runtime_payload import RUNTIME
import workbench_motion

VERSION = "2.5.0-preview.1"
REFERENCE_WHEEL = "ruyi_motion_reference-0.3.6-py3-none-any.whl"


def copy_zip(out, source, prefix, required, names):
    with zipfile.ZipFile(source) as archive:
        if not set(required) <= set(archive.namelist()):
            raise ValueError(f"{source.name} missing required payload")
        changes = workbench_motion.archive_changes(archive) if prefix == "Offline/Workbench" else {}
        for entry in archive.infolist():
            name = entry.filename
            parts = PurePosixPath(name).parts
            if (not parts or name.startswith("/") or "\\" in name or ":" in name or ".." in parts or
                    stat.S_ISLNK(entry.external_attr >> 16) or any(p.endswith((".", " ")) for p in parts)):
                raise ValueError(f"Unsafe archive path: {name}")
            if entry.is_dir():
                continue
            target = prefix + "/" + name
            if target.lower() in names:
                raise ValueError(f"Duplicate path: {target}")
            names.add(target.lower())
            if any(p.lower() in {".env", ".git", "gated", "studio", "token", "stored_tokens", ".ruyi-toolbox"} for p in parts):
                raise ValueError(f"Local data: {target}")
            if prefix.startswith("Online/") and (any(p.lower() in {"cache", "runtime"} for p in parts)
                    or name.lower().endswith((".safetensors", ".ckpt", ".pt", ".npz", ".log"))):
                raise ValueError(f"Non-public payload: {target}")
            if name in changes:
                out.writestr(target, changes[name])
            else:
                with archive.open(entry) as src, out.open(target, "w") as dst:
                    shutil.copyfileobj(src, dst, 2**20)


def build(out, workbench, motion, asr, host_source):
    out.mkdir(exist_ok=True, parents=True)
    name = f"RLink-{VERSION}-x64.zip"
    temp = out / (name+".partial")
    names = set()
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for folder, local in [("", "Prepare.cmd"), ("Offline/", "Install.cmd"), ("Online/", "Prepare.ps1")]:
            z.writestr(folder + local, (HERE / local).read_text("ascii").replace("\n", "\r\n"))
        z.write(HERE / "README.md", "README.md")
        z.write(HERE / "README.md", "Offline/HyperLink.md")
        z.write(HERE / "WORKBENCH_MOTION.md", "Offline/docs/WORKBENCH_MOTION.md")
        z.writestr("Login-HuggingFace.cmd", '@echo off\r\nsetlocal\r\ncd /d "%~dp0Online\\Motion" || exit /b 1\r\ncall Login-HuggingFace.cmd\r\nexit /b %errorlevel%\r\n')
        for doc in ("10-ruyi-hyperlink.md", "ruyi-hyperlink-v1.schema.json", "11-ruyi-compute.md"):
            z.write(HERE.parents[1] / "docs" / doc, "Offline/docs/" + doc)
        for doc in ("ruyi-hyperlink.md", "ruyi-hyperlink-video.md", "ruyi-hyperlink-project.md",
                    "ruyi-hyperlink-motion-workflow.md"):
            z.write(host_source / "docs" / "architecture" / doc, "Offline/docs/" + doc)
        # Everything that the engine's own list says it ships, so a new module cannot be forgotten here.
        copy_zip(z, motion, "Online/Motion", ["Prepare.cmd", f"tools/wheels/{REFERENCE_WHEEL}", *("RuyiMotion/" + name for name in RUNTIME)], names)
        copy_zip(z, asr, "Online/ASR", ["Prepare.cmd","RuyiASR/Register.cmd",
                 "RuyiASR/ruyi_asr_shim/ruyi_compute.py"], names)
        # workbench_motion checks every server module of its manifest and every script that the page loads.
        copy_zip(z, workbench, "Offline/Workbench", ["app/server.js", "app/src/manifest.json", "app/src/04k-hyperlink.js", "Start-Workbench.cmd",
                 "app/public/js/hyperlink-set.js", "app/public/js/hyperlink-sequence.js", "app/public/js/hyperlink-dialogue.js", "app/public/js/hyperlink-timing.js",
                 "app/public/js/hyperlink-costs.js", "app/public/js/hyperlink-project.js",
                 "resources/native-video-read.py", "RuyiDesktop.exe", "mcp/ai-computer-control/install.py"], names)
    with zipfile.ZipFile(temp) as archive:
        failure = archive.testzip()
        if failure:
            raise ValueError(f"Failed CRC check: {failure}")
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate entries")
    temp.replace(out / name)
    with (out / name).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / (name + ".sha256")).write_text(f"{digest}  {name}\n", "ascii")
    print(digest, name, len(names))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "workbench", "motion", "asr", "host_source"):
        cli.add_argument(key, type=Path)
    build(**vars(cli.parse_args()))
