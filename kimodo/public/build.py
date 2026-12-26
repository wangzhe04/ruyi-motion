"""Build the public installer with a fixed allowlist. Never package a runtime or a model cache."""
from hashlib import file_digest
from email.parser import BytesParser
import base64
import csv
import hashlib
import argparse
import io
from importlib.metadata import distribution
import json
from pathlib import Path
import sys
import tomllib
import zipfile

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(SRC))
from runtime_payload import COMMANDS, LICENSES, RUNTIME, version

PUBLIC_120 = "9d2f93dfea3cd99511d248ac94781b975fa4885e9885f46000c368c897f20256"
REFERENCE = SRC.parent / "motion-reference"
REFERENCE_WHEEL = "ruyi_motion_reference-0.3.5-py3-none-any.whl"
WHEELS = (
    "kimodo-1.0.0-cp311-cp311-win_amd64.whl", "py_soma_x-0.3.6-py3-none-any.whl",
    REFERENCE_WHEEL, "viser-1.0.16-py3-none-any.whl",
)
BODY_DATA = "beta.npy", "mean_hands.npy"      # in kimodo/assets/skeletons/smplx22


def client_licenses(client):
    lock = json.loads((client / "package-lock.json").read_text("utf8"))
    for folder, info in lock["packages"].items():
        if not folder or not (client / folder).is_dir():
            continue
        yield f"{folder} {info['version']} {info.get('license', '')}\n"
        for path in sorted((client / folder).iterdir()):
            if path.name.lower().startswith(("license", "notice", "copying")) and path.is_file():
                yield path.read_text("utf8", errors="replace") + "\n"


def cmd(z, name, script):
    z.writestr(name + ".cmd", script.strip().replace("\n", "\r\n") + "\r\n")


def verified_dependencies(source):
    """Re-use only immutable third-party material from the public 1.2.0 release."""
    with source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != PUBLIC_120:
            raise ValueError("Expected the exact official public Motion Engine 1.2.0 ZIP")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            return {key: archive.read(key) for key in archive.namelist()
                    if key == "tools/uv.exe" or key in {"tools/wheels/" + name for name in WHEELS}
                    or key.startswith(("RuyiMotion/notices/", "RuyiMotion/benchmark/", "RuyiMotion/docs/source/"))}


def without_body_data(data):
    """The same wheel without two arrays that look like data of the SMPL-X body model, which may not be passed on. Kimodo writes zeros without them."""
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        names = wheel.namelist()
        gone = {name for name in names if name.rsplit("/", 1)[-1] in BODY_DATA}
        if not gone:
            return data
        record, = (name for name in names if name.endswith(".dist-info/RECORD"))
        rows = [line for line in wheel.read(record).decode("utf8").splitlines(keepends=True) if next(csv.reader([line]))[0] not in gone]
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as fresh:
            for entry in wheel.infolist():
                if entry.filename not in gone:
                    fresh.writestr(entry, "".join(rows) if entry.filename == record else wheel.read(entry))
        return out.getvalue()


def public_wheel(name, data):
    """Refuse a wheel with anything in it that must not be passed on."""
    with zipfile.ZipFile(io.BytesIO(data)) as w:
        for file in w.namelist():
            if (file.lower().endswith((".safetensors", ".pt", ".ckpt", ".bin", "smplx_neutral.npz", ".env", ".log", "direct_url.json"))
                    or file.lower().rsplit("/", 1)[-1] in BODY_DATA):
                raise ValueError(f"{name} holds {file}, which must not be passed on")
    return data


def verify_reference(data):
    """The seed supplies third-party files only. Bind our pure wheel to this checkout."""
    spec = tomllib.loads((REFERENCE / "pyproject.toml").read_text("utf8"))["project"]
    base = "ruyi_motion_reference-" + spec["version"]
    if REFERENCE_WHEEL != base + "-py3-none-any.whl":
        raise ValueError("Motion reference version mismatch")
    info = base + ".dist-info/"
    src = REFERENCE / "ruyi_motion_reference"
    names = ("__init__", "__main__", "blender", "identity", "readings", "reference", "timeline")
    sources = {"ruyi_motion_reference/" + stem + ".py": src / (stem + ".py") for stem in names}
    sources[info + "licenses/LICENSE"] = REFERENCE / "LICENSE"
    required = set(sources) | {info + name for name in ("METADATA", "RECORD", "WHEEL")}
    allowed = required | {info + "top_level.txt"}
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        files = set(wheel.namelist())
        if (len(files) != len(wheel.namelist()) or not required <= files <= allowed
                or any(e.file_size > 2_000_000 for e in wheel.infolist())):
            raise ValueError("Unexpected reference wheel contents")
        for name, path in sources.items():
            if path.is_symlink() or wheel.read(name) != path.read_bytes():
                raise ValueError("Stale reference wheel: " + name)
        meta = BytesParser().parsebytes(wheel.read(info + "METADATA"))
        if (meta["Name"] != spec["name"] or meta["Version"] != spec["version"]
                or sorted(meta.get_all("Requires-Dist", [])) != sorted(spec["dependencies"])):
            raise ValueError("Unexpected reference package metadata")
        record = info + "RECORD"
        rows = list(csv.reader(io.StringIO(wheel.read(record).decode("utf8"))))
        if len(rows) != len(files) or {row[0] for row in rows if len(row) == 3} != files:
            raise ValueError("Missing or repeated reference RECORD entry")
        for name, fingerprint, size in rows:
            blob = wheel.read(name)
            digest = base64.urlsafe_b64encode(hashlib.sha256(blob).digest()).rstrip(b"=").decode("ascii")
            expected = ("", "") if name == record else ("sha256=" + digest, str(len(blob)))
            if (fingerprint, size) != expected:
                raise ValueError("Incorrect reference RECORD: " + name)


def third_party(z, out, prefix, uv, payload):
    if payload:
        for name, data in payload.items():
            if not name.startswith("tools/wheels/"):
                z.writestr(name, data)
    else:
        for file in uv.files:
            if file.name == "uv.exe":
                z.write(file.locate(), "tools/uv.exe")
            if file.name in ("LICENSE-APACHE", "LICENSE-MIT"):
                z.write(file.locate(), prefix + "notices/uv/" + file.name)
    if "tools/uv.exe" not in z.namelist():
        raise ValueError("Missing uv")
    for name in WHEELS:
        if name == REFERENCE_WHEEL:
            data = (out / "wheels" / name).read_bytes()
            verify_reference(data)
        else:
            data = without_body_data(payload["tools/wheels/" + name] if payload else (out / "wheels" / name).read_bytes())
        z.writestr("tools/wheels/" + name, public_wheel(name, data), compress_type=zipfile.ZIP_STORED)
    if payload:
        return
    for path in ("upstream/LICENSE", "upstream/ATTRIBUTIONS.MD", "soma/LICENSE", "soma/ATTRIBUTIONS.MD",
                 "viser/LICENSE", "viser/LICENSE_NV", "upstream/README.md", "upstream/CHANGELOG.md",
                 "pybind/LICENSE", "eigen/COPYING.MPL2", "eigen/COPYING.BSD", "eigen/COPYING.README"):
        z.write(path, prefix + "notices/" + path)
    z.writestr(prefix + "notices/viser/client.txt", "\n".join(client_licenses(Path("viser/src/viser/client"))))
    for folder in ("upstream/benchmark", "upstream/docs/source"):
        for path in sorted(Path(folder).rglob("*")):
            if path.suffix in (".py", ".md"):
                z.write(path, prefix + path.relative_to("upstream").as_posix())


def build(out, seed=None):
    payload = verified_dependencies(seed) if seed else None
    uv = None if payload else distribution("uv")
    if uv and uv.version != "0.12.2":
        raise RuntimeError("Use uv 0.12.2 from PyPI")
    out.mkdir(exist_ok=True, parents=True)
    package = out / f"RuyiMotionEngine-{version()}-Windows-x64.zip"
    temp = package.with_suffix(".zip.partial")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        prefix = "RuyiMotion/"
        cmd(z, "Prepare", (HERE / "Prepare.cmd").read_text("utf8"))
        cmd(z, "Install", '@echo off\n"%~dp0Prepare.cmd" register')
        cmd(z, "Install-Light", '@echo off\n"%~dp0Prepare.cmd" register light')
        cmd(z, "Login-HuggingFace", '@echo off\n"%~dp0Prepare.cmd" login')
        z.write(HERE / "README.md", "README.md")
        z.write(HERE / "prepare.py", "tools/prepare.py")
        for file in ("stage_models.py", "models.json"):
            z.write(SRC / file, "tools/" + file)
        third_party(z, out, prefix, uv, payload)
        for name in RUNTIME:
            z.write(SRC / name, prefix + name)
        z.write(SRC.parent / "motion-reference/blender_import.py", prefix + "blender_import.py")
        for name in LICENSES:
            z.write(SRC.parent / name, prefix + name)
        z.write(SRC / "README.md", prefix + "README.md")
        for command, script in COMMANDS.items():
            cmd(z, prefix + command, script)
    with zipfile.ZipFile(temp) as check:
        if len(check.namelist()) != len(set(check.namelist())) or check.testzip():
            raise ValueError("Corrupt Motion package")
    temp.replace(package)
    with package.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    (out / "SHA256SUMS.txt").write_text(f"{digest}  {package.name}\n", "ascii", newline="\n")     # sha256sum -c takes a carriage return for a part of the name.
    print(package, digest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--verified-seed", type=Path, help="Public Motion Engine 1.2.0 ZIP for third-party files")
    args = cli.parse_args()
    build(args.out.resolve(), args.verified_seed)
