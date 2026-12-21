"""Rebuild a HyperLink host from a pinned public Full archive and a Workbench commit.

Run on Windows x64 with Git, Node 24, Python 3.11+ and the lockfile's pkg CLI.
The unmodified native shell, language runtime, semantic runtime and ACC are
reused. Application code, manuals and the standalone exe come from the commit.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workbench_motion

SEED = "f7dd58ab76eea40f3ef055fdb69c0d83a46f82ac1f732d6011e03f35cbfc1018"
BASE = "60e150c8f404fa3d8c6bca9f94c5a007e317adac"
ROOT = "ruyi-workbench/"
SOURCES = ("app", "config", "resources", "docs", "package.json", "package-lock.json")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def validate_revision(repo, rev):
    code = git(repo, "rev-parse", "--verify", "--end-of-options", rev + "^{commit}").decode().strip()
    git(repo, "merge-base", "--is-ancestor", BASE, code)
    changes = git(repo, "diff", "--name-only", "--no-renames", "-z", BASE, code, "--", ROOT)
    for key in changes.decode().strip("\0").split("\0"):
        name = key[len(ROOT):]
        if key and not (name.startswith(("app/", "docs/manuals/")) or name == "tools/build-overlay.js"):
            raise ValueError(f"Changes outside the replaceable host payload require a fresh Full build: {key}")
    return code


def compile_source(repo, rev, pkg, stage):
    # Archiving a subtree alone loses the repository's LF rules on Windows.
    blob = git(repo, "-c", "core.autocrlf=false", "archive", "--format=zip", rev, "--",
               *(ROOT + src for src in SOURCES))
    with zipfile.ZipFile(io.BytesIO(blob)) as src:
        for file in src.infolist():
            if stat.S_ISLNK(file.external_attr >> 16) or any(p in ("..", ".git", ".env") for p in file.filename.split("/")):
                raise ValueError(file.filename)
        src.extractall(stage.parent)
    subprocess.run(["node", "app/build.js", "--check"], cwd=stage, check=True)
    workbench_motion.stage_host(stage)
    subprocess.run(["node", "app/build.js", "--check"], cwd=stage, check=True)
    lock = json.loads((stage / "package-lock.json").read_text("utf8"))
    required = lock["packages"]["node_modules/@yao-pkg/pkg"]["version"]
    meta = json.loads((pkg / "package.json").read_text("utf8"))
    if meta["name"] != "@yao-pkg/pkg" or meta["version"] != required:
        raise ValueError(f"Expected @yao-pkg/pkg {required}, use npm ci in an isolated builder")
    # pkg's static require resolver cannot infer the path.join expression.
    # Include the exact governance rules for standalone runs as well.
    package = stage / "package.json"
    settings = json.loads(package.read_text("utf8"))
    rules = "app/src/context-governance-rules.json"
    if (stage / rules).is_file() and rules not in settings["pkg"]["assets"]:
        settings["pkg"]["assets"].append(rules)
        package.write_text(json.dumps(settings), "utf8")
    command = pkg / meta["bin"]["pkg"]
    subprocess.run(["node", command, ".", "--targets", "node24-win-x64", "--output", "Ruyi.exe"],
                   cwd=stage, check=True, env={**os.environ, "NO_COLOR": "1"})
    with (stage / "Ruyi.exe").open("rb") as f:
        if f.read(2) != b"MZ":
            raise ValueError("pkg did not produce a Windows executable")


def assemble(stream, stage, rev, output):
    fresh = [stage / "Ruyi.exe"]
    for folder in ("app", "docs"):
        fresh.extend(sorted(p for p in (stage / folder).rglob("*") if p.is_file()))
    payload = {p.relative_to(stage).as_posix(): p for p in fresh}
    needed = {"app/server.js", "app/public/js/hyperlink-project.js", "app/src/04jv-hyperlink-index.js",
              "app/public/js/hyperlink-set.js", "app/public/js/hyperlink-set-model.js",
              "app/src/04jyb-motion-coach.js", "app/src/04jyc-motion-set.js", "app/src/04jyz-hyperlink-brief.js",
              "app/src/04jw-hyperlink-transfer.js", "app/src/04jz-hyperlink-plans.js", "Ruyi.exe"}
    if not needed <= payload.keys():
        raise ValueError(f"Missing required Workbench files: {needed-payload.keys()}")
    with zipfile.ZipFile(stream) as seed, zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=5) as dest:
        for entry in seed.infolist():
            name = entry.filename
            if name == "Ruyi.exe" or name.startswith(("app/", "docs/")):
                continue
            if entry.is_dir():
                dest.mkdir(name)
                continue
            with seed.open(entry) as src, dest.open(name, "w") as dst:
                shutil.copyfileobj(src, dst, 2**20)
        for name, file in payload.items():
            dest.write(file, name)
        dest.writestr("HyperLink-build.json", json.dumps({
            "hyperlink": "2.0.0", "revision": rev, "fullSeedSha256": SEED,
            "motionBridge": workbench_motion.BRIDGE, "motionBridgeTarget": "app/server.js+Ruyi.exe",
            "standaloneSha256": hashlib.sha256(payload["Ruyi.exe"].read_bytes()).hexdigest(),
            "serverSha256": hashlib.sha256(payload["app/server.js"].read_bytes()).hexdigest()
        }, indent=2) + "\n")
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() or len({x.casefold() for x in archive.namelist()}) != len(archive.namelist()):
            raise ValueError("Corrupt or duplicate host payload")


def build(out, workbench, seed, pkg, revision):
    out.mkdir(parents=True, exist_ok=True)
    rev = validate_revision(workbench, revision)
    target = out / ("Ruyi-HyperLink-2.0.0-" + rev[:9] + "-full.zip")
    with seed.open("rb") as stream, tempfile.TemporaryDirectory(prefix="host-", dir=out) as tmp:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SEED:
            raise ValueError("Expected the reviewed public v3.1.0-preview.4-full archive")
        stream.seek(0)
        stage = Path(tmp) / "ruyi-workbench"
        compile_source(workbench, rev, pkg.resolve(), stage)
        candidate = stage / "host.zip"
        assemble(stream, stage, rev, candidate)
        candidate.replace(target)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / (target.name + ".sha256")).write_text(f"{digest}  {target.name}\n", "ascii")
    print(target.name, digest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "workbench", "seed", "pkg"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--revision", default="HEAD")
    build(**vars(cli.parse_args()))
