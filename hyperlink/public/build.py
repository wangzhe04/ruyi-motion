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
sys.path.insert(0, str(HERE))
import workbench_motion

VERSION = "2.1.0"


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
        copy_zip(z, motion, "Online/Motion", ["Prepare.cmd","RuyiMotion/motion_revise.py",
                 "RuyiMotion/motion_editor.py","RuyiMotion/motion_child.py","RuyiMotion/ruyi_compute.py","RuyiMotion/EDITORS.md",
                 "RuyiMotion/motion_editor_rig.gd","RuyiMotion/motion_editor_rig.py","RuyiMotion/MOTION_2.md",
                 "RuyiMotion/motion_quality.py","RuyiMotion/motion_edit.py","RuyiMotion/motion_hyperlink.py",
                 "RuyiMotion/motion_scene.py","RuyiMotion/motion_prompt_batch.py",
                 "RuyiMotion/motion_audition.py","RuyiMotion/motion_biomechanics.py",
                 "RuyiMotion/motion_space.py","RuyiMotion/motion_carried_box.py",
                 "RuyiMotion/motion_reference_profile.py","RuyiMotion/motion_intent.py",
                 "RuyiMotion/motion_phases.py","RuyiMotion/motion_gestures.py","RuyiMotion/motion_time_map.py",
                 "RuyiMotion/motion_craft.py",
                 "RuyiMotion/motion_time_suggestion.py","RuyiMotion/motion_step.py",
                 "RuyiMotion/motion_queue.py","RuyiMotion/motion_footprint.py","RuyiMotion/motion_pose_pins.py",
                 "RuyiMotion/motion_keys.py","RuyiMotion/motion_keys_solve.py",
                 "RuyiMotion/motion_asset.py","RuyiMotion/motion_asset_rig.py","RuyiMotion/motion_asset_blender.py",
                 "RuyiMotion/motion_asset_gltf.py","RuyiMotion/motion_asset_access.py","RuyiMotion/motion_asset_ue.py",
                 "RuyiMotion/motion_asset_unreal.py","RuyiMotion/ASSETS.md","RuyiMotion/ASSET_UE.md","RuyiMotion/ASSET_BLENDER.md",
                 "RuyiMotion/guide/engine.json","RuyiMotion/guide/assets.json","RuyiMotion/guide/delivery.json",
                 "RuyiMotion/motion_readback.py","RuyiMotion/motion_steps.py","RuyiMotion/motion_surface.py","RuyiMotion/motion_join.py","RuyiMotion/motion_follow.py","RuyiMotion/motion_follow_solve.py","RuyiMotion/motion_plan.py","RuyiMotion/motion_recipes.py","RuyiMotion/guide/method.json",
                 "RuyiMotion/motion_editor_comparison.py","RuyiMotion/motion_editor_foot_lock.py",
                 "RuyiMotion/motion_editor_cycle.py",
                 "RuyiMotion/motion_trajectory.py","tools/wheels/ruyi_motion_reference-0.3.3-py3-none-any.whl"], names)
        copy_zip(z, asr, "Online/ASR", ["Prepare.cmd","RuyiASR/Register.cmd",
                 "RuyiASR/ruyi_asr_shim/ruyi_compute.py"], names)
        copy_zip(z, workbench, "Offline/Workbench", ["app/server.js","Start-Workbench.cmd",
                 "app/public/js/hyperlink-set.js","app/public/js/hyperlink-set-model.js",
                 "app/public/js/hyperlink-sequence.js","app/public/js/hyperlink-sequence-model.js",
                 "app/public/js/hyperlink-dialogue.js","app/public/js/hyperlink-dialogue-model.js",
                 "app/public/js/hyperlink-timing.js","app/public/js/hyperlink-timing-model.js",
                 "app/public/js/hyperlink-cost-model.js","app/public/js/hyperlink-costs.js",
                 "app/src/04jyf-motion-costs.js",
                 "app/src/04jss-motion-phases.js","app/src/04jyd-motion-sequence.js",
                 "app/src/04jsa-motion-timing.js","app/src/04jye-motion-revision.js",
                 "app/src/04jyb-motion-coach.js","app/src/04jyc-motion-set.js","app/src/04jyz-hyperlink-brief.js",
                 "app/public/js/hyperlink-project.js","app/src/04jz-hyperlink-plans.js","app/src/04jw-hyperlink-transfer.js",
                 "resources/native-video-read.py","RuyiDesktop.exe","mcp/ai-computer-control/install.py"], names)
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
