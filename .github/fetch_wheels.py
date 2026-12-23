"""Take the three wheels that nobody else publishes out of the public engine package, for the tests on GitHub.

python fetch_wheels.py <folder>

They are the ones that every user installs. Nothing is taken from a developer's computer: the package comes from the release page, and both it and
every wheel have to have the hash that is written here. A folder that has the right wheels already is left as it is.
"""
import hashlib
import io
from pathlib import Path
import sys
import urllib.request
import zipfile

PACKAGE = "https://github.com/wangzhe04/ruyi-motion/releases/download/v2.1.0/RuyiMotionEngine-2.1.0-Windows-x64.zip"
SHA256 = "452b7a764d75f66880bf9e3cbb83999ba59c68d29834ebe23b707802fb9b96c0"
WHEELS = {"kimodo-1.0.0-cp311-cp311-win_amd64.whl": "90612df35f152ea343ba8261e1d2fc135ba264c80b5d19506e8492950eef4f05",
          "py_soma_x-0.3.6-py3-none-any.whl": "5f55db750e22c2174aaeb6a7ec263db6fdb2ae88b21ee319ebb52a756c320278",
          "viser-1.0.16-py3-none-any.whl": "38a5cff5217583dacd9848731a64e88240f75e375e3e8d27e4be3164f680e8f4"}


def right(data, digest):
    return hashlib.sha256(data).hexdigest() == digest


def fetch(folder, package=PACKAGE):
    folder.mkdir(parents=True, exist_ok=True)
    if all((folder/name).is_file() and right((folder/name).read_bytes(), digest) for name, digest in WHEELS.items()):
        return
    with urllib.request.urlopen(package, timeout=120) as answer:
        data = answer.read()
    if not right(data, SHA256):
        raise SystemExit("The engine package is not the published one: "+hashlib.sha256(data).hexdigest())
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name, digest in WHEELS.items():
            wheel = archive.read("tools/wheels/"+name)
            if not right(wheel, digest):
                raise SystemExit(name+" is not the published one")
            (folder/name).write_bytes(wheel)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
    print("\n".join(sorted(WHEELS)))
