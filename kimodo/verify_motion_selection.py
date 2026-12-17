"""Read a local HyperLink selection without opening a workspace, grant, or provider."""
import hashlib
import json
import re
import shutil
import stat

from motion_hyperlink import checked_status, SKELETONS
from verify_editor_showcase import digest

SCHEMA = "ruyi.motion.selection.v1"
MASTER = re.compile(r"jobs/([a-f0-9]{32})/(?:(0[1-8])/)?motion\.npz")
SHA256 = re.compile(r"[a-f0-9]{64}")
FIDELITY = ("generated", "contains_estimated_pose", "retargeted", "untracked", "native_skeleton")


def direct(path, *, directory=False):
    """Only ordinary local files under the exact, explicit path. Reject junctions as well as symlinks."""
    path = path.absolute()
    if path.anchor.startswith(("//", "\\\\")) or ".." in path.parts or any(":" in p for p in path.parts[1:]):
        raise ValueError("Use a direct local selection root and manifest")
    for component in (*reversed(path.parents), path):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("A selection must not follow a symlink or junction")
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or path.resolve(strict=True) != path:
        raise ValueError("Expected an ordinary local folder or file")
    return path


def unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate selection field")
    return result


def parse_manifest(blob, names):
    if len(blob) > 65536:
        raise ValueError("Selection exceeds 64 KiB")
    data = json.loads(blob.decode("utf-8-sig"), object_pairs_hook=unique)
    if (not isinstance(data, dict) or set(data) != {"schema", "actions"} or data["schema"] != SCHEMA
            or not isinstance(data["actions"], list) or len(data["actions"]) != len(names)):
        raise ValueError("Use a five-action ruyi.motion.selection.v1 manifest")
    by_name, paths = {}, set()
    for entry in data["actions"]:
        if (not isinstance(entry, dict) or set(entry) != {"name", "path", "sha256"}
                or not all(isinstance(v, str) for v in entry.values())
                or entry["name"] not in names or entry["name"] in by_name
                or not MASTER.fullmatch(entry["path"]) or entry["path"] in paths
                or not SHA256.fullmatch(entry["sha256"])):
            raise ValueError("Use each action once with a distinct jobs/.../motion.npz path and SHA-256")
        by_name[entry["name"]] = entry
        paths.add(entry["path"])
    return [by_name[name] for name in names]


class Selection:
    def __init__(self, path, studio, names):
        self.root = direct(studio, directory=True)
        path = direct(path)
        with path.open("rb") as stream:
            blob = stream.read(65537)
        entries = parse_manifest(blob, names)
        self.evidence = dict(schema=SCHEMA, manifestSha256=hashlib.sha256(blob).hexdigest(), actions=[])
        self.frozen = {path: self.evidence["manifestSha256"]}
        self.sources, receipts = {}, {}
        for entry in entries:
            relative = entry["path"]
            job_id, number = MASTER.fullmatch(relative).groups()
            source = direct(self.root / relative)
            job = self.root / "jobs" / job_id
            if job_id not in receipts:
                status = direct(job / "status.json")
                stamp = direct(job / "delivery.json")
                raw = status.read_bytes()
                self.frozen[status] = hashlib.sha256(raw).hexdigest()
                self.frozen[stamp] = digest(stamp)
                original = json.loads(raw.decode("utf8"))
                if not isinstance(original, dict) or original.get("state") != "done":
                    raise ValueError("Select only completed motion deliveries")
                receipt = checked_status(job, original, masters=True)
                if receipt.get("state") != "done" or receipt.get("scope") != "masters":
                    raise ValueError("Selected job lacks a complete, intact master receipt")
                receipts[job_id] = receipt["rlink"]
            link = receipts[job_id]
            matches = [item for item in link["artifacts"] if item["path"] == relative]
            if len(matches) != 1:
                raise ValueError("Selected candidate does not belong to this job")
            item = matches[0]
            candidate = int(number) if number else None
            if (item["sha256"] != entry["sha256"] or item["role"] != "master" or item["type"] != "motion.clip"
                    or item.get("candidate") != candidate or type(item.get("candidate")) is not type(candidate)
                    or item.get("fps") != 30 or item.get("unit") != "m" or item.get("up") != "Y"
                    or item.get("fidelity") not in FIDELITY or item.get("representation") != "local_rotation_matrices"
                    or type(item.get("joints")) is not int or item["joints"] not in (22, 30, 77)
                    or item.get("skeleton") != SKELETONS[item["joints"]]
                    or type(item.get("frames")) is not int or not 3 <= item["frames"] <= 3600):
                raise ValueError("Selected master must match the specified candidate, SHA-256 and 30 fps humanoid")
            self.sources[entry["name"]] = source
            self.frozen[source] = entry["sha256"]
            self.evidence["actions"].append(dict(
                name=entry["name"], candidate=candidate, operation=link["operation"], originDigest=link["originDigest"],
                **{k: item[k] for k in ("sha256", "frames", "fps", "joints", "fidelity")}))
        self.check()

    def check(self):
        if any(digest(direct(path)) != expected for path, expected in self.frozen.items()):
            raise ValueError("The selection, receipt, or a chosen master changed during review")

    def stage(self, stage):
        inbox = stage / "studio" / "inbox"
        if inbox.absolute() != inbox.resolve() or inbox.resolve().is_relative_to(self.root):
            raise ValueError("Stage outside the read-only source in a new ordinary directory")
        inbox.mkdir(parents=True)
        sources = {}
        for name, source in self.sources.items():
            dest = inbox / (name + ".npz")
            with direct(source).open("rb") as src, dest.open("xb") as output:
                shutil.copyfileobj(src, output)
            expected = self.frozen[source]
            if digest(dest) != expected:
                raise ValueError("Selection changed during copy")
            sources["inbox/" + dest.name] = expected
        self.check()
        return sources, {"selection": self.evidence}
