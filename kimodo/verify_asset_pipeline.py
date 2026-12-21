"""Run real MCP jobs on synthetic animation files and optionally an explicitly supplied UE project."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))


def run(root, options):
    from runtime_payload import RUNTIME
    from jsonschema import validate
    import numpy as np
    import psutil
    for name in (*RUNTIME, "models.json"):
        if name.endswith(".md"):
            continue
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(BASE / name, root / name)
    schema = json.loads((BASE.parent/"docs/ruyi-hyperlink-v1.schema.json").read_text("utf8"))
    studio = root / "studio"
    cmd = [sys.executable, "-B", "-I", "-X", "utf8"]
    def local(*args):
        subprocess.run([*cmd, *args], cwd=root, check=True)
    if not options.ue_only:
        local(BASE / "verify_asset_blender.py", "--generate", root / "fixtures")
        studio.mkdir()
        shutil.copytree(root / "fixtures", studio / "inbox")
        local("motion_asset_access.py", "trust-blend", "studio/inbox/fixture.blend")
    if options.asset:
        local("motion_asset_access.py", "grant-ue", "walk", "--asset", options.asset,
              "--editor", options.editor, "--project", options.project)
    server = subprocess.Popen([*cmd, "plugin.py", "serve"], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def rpc(method, **params):
        msg = dict(id=1, jsonrpc="2.0", method=method, params=params)
        server.stdin.write((json.dumps(msg)+"\n").encode())
        server.stdin.flush()
        response = json.loads(server.stdout.readline())
        assert "error" not in response, response
        return response["result"]
    def call(name, **args):
        result = rpc("tools/call", name=name, arguments=args)
        assert not result.get("isError"), result
        return result["structuredContent"]
    def job(name, **args):
        print(name, args.get("source", ""), flush=True)
        current = call(name, **args)
        while current["state"] == "running":
            current = call("kimodo_status", id=current["id"], wait=15)
        if current["state"] != "done":
            log = studio / "jobs" / current["id"] / "log.txt"
            print(log.read_text("utf8", errors="replace")[-2200:])
            raise RuntimeError(current)
        validate(current["rlink"], schema)
        return current
    def master(**args):
        status = job("motion_asset_import", **args)
        view = call("kimodo_status", id=status["id"], scope="masters")
        validate(view["rlink"], schema)
        item, = view["rlink"]["artifacts"]
        assert item["fidelity"] == "retargeted" and item["joints"] == 77 and item["fps"] == 30
        with np.load(studio/item["path"]) as data:
            x = data["posed_joints"]
            print("master", x.shape, "travel", x[-1, 0]-x[0, 0], flush=True)
            assert np.isfinite(x).all()
        return item, x
    try:
        rpc("initialize", protocolVersion="2025-11-25")
        tools = rpc("tools/list")["tools"]
        assert {t["name"] for t in tools} >= {"motion_asset_inspect", "motion_asset_import", "motion_asset_ue"}
        info = call("kimodo_info")
        assert info["rlink"]["capabilities"]["assetImport"]
        if options.asset:
            sequence, = info["assetSequences"]
            extract = job("motion_asset_ue", alias=sequence["alias"], assetSha256=sequence["sha256"])
            sample = next(a for a in extract["rlink"]["artifacts"] if a["type"] == "motion.sampled")
            item, result = master(source=sample["path"], expectedSources={sample["path"]:sample["sha256"]}, unreal=True)
            assert extract["result"]["armatures"][0]["rig"]["ready"]
            if options.ue_only:
                return
        reference = None
        for ext in ("blend", "fbx", "glb", "gltf", "bvh"):
            opts = dict(source="inbox/fixture."+ext)
            if ext == "gltf":
                opts.update(buffers=["inbox/fixture.bin"])
            if ext == "bvh":
                opts.update(bvhUp="Z")
            inventory = job("motion_asset_inspect", **opts)
            assert inventory["result"]["armatures"][0]["rig"]["ready"], inventory["result"]
            if ext != "bvh":
                opts.update(action="Raise")
            if ext == "fbx":
                opts.update(blender=True, unreal=True)
            item, result = master(**opts, expectedSources=inventory["rlink"]["sourceHashes"])
            assert result.shape == (31,77,3)
            if reference is None:
                reference = result
                assert np.linalg.norm(reference[-1,0]-reference[0,0]) > .5
            else:
                delta = np.linalg.norm(result-reference,axis=2)
                print("maximum difference, m", float(delta.max()), flush=True)
                assert delta.max() < .002, (ext, delta.max())
            if ext == "fbx":
                job("motion_analyze", source=item["path"])
                job("motion_compose", clips=[dict(source=item["path"], startFrame=2, endFrame=20)],
                    blender=False, unreal=False)
                if options.review:
                    job("kimodo_review", source=item["path"], seconds=.5)
        print("Pipeline passed", flush=True)
    finally:
        # A worker can still own log.txt while unloading torch after publishing status.
        workers = psutil.Process(server.pid).children(recursive=True)
        server.stdin.close()
        server.wait(timeout=20)
        psutil.wait_procs(workers, timeout=30)
        # A Windows venv may start through a launcher and leave a reparented Python worker.
        for pid_file in studio.glob("jobs/*/process.json"):
            info = json.loads(pid_file.read_text("utf8"))
            try:
                worker = psutil.Process(info["pid"])
                if worker.create_time() == info["created"]:
                    worker.wait(timeout=30)
            except psutil.NoSuchProcess:
                pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--editor")
    cli.add_argument("--project")
    cli.add_argument("--asset")
    cli.add_argument("--ue-only", action="store_true")
    cli.add_argument("--review", action="store_true")
    options = cli.parse_args()
    if options.ue_only and not options.asset:
        cli.error("Supply --asset --editor --project")
    with tempfile.TemporaryDirectory(prefix="ruyi-assets-") as tmp:
        run(Path(tmp).resolve(), options)
