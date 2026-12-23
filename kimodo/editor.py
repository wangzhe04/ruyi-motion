"""Expose finished Ruyi samples alongside the official Kimodo timeline examples."""
from pathlib import Path
import subprocess
import tempfile
import webbrowser

from plugin import HOME, DEFAULT, read


def film(target, frames, *, extension=".mp4", fps=30., **more):
    """The bytes of a film. The timeline asks for them like this, and would load PyAV for it, whose wheel holds x264 and x265 (GPL).
    ffmpeg does the same in a process of its own. The frames are RGB, all of one size."""
    import imageio_ffmpeg
    import numpy as np
    if target != "<bytes>" or extension != ".mp4":
        raise ValueError(f"The timeline saves films as .mp4, not {extension}")
    frames = [np.ascontiguousarray(np.asarray(frame)[..., :3], np.uint8) for frame in frames]
    high, wide = frames[0].shape[:2]
    with tempfile.TemporaryDirectory(prefix="ruyi-film-") as folder:
        path = Path(folder)/"film.mp4"
        # What ffmpeg says goes to a file: a pipe that nobody empties would stop it.
        with open(Path(folder)/"said", "wb") as said:
            writer = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wide}x{high}", "-r", str(float(fps)), "-i", "-", "-an",
                                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=said,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                for frame in frames:
                    writer.stdin.write(frame.tobytes())
                writer.stdin.close()
            except OSError:
                pass                                           # It has given up. Why stands in the file.
            done = writer.wait(600)
        if done or not path.is_file():
            raise RuntimeError("The film could not be encoded. "+(Path(folder)/"said").read_text("utf8", errors="replace")[-300:])
        return path.read_bytes()


def launch():
    from plugin import MODELS
    if not MODELS:
        raise SystemExit("时间轴编辑器需要模型。这是不带模型的安装，请在公开安装包里运行 Install.cmd。\nThe timeline needs the models. This is the installation without them: run Install.cmd of the public package.")
    import imageio.v3
    from kimodo.demo import app
    from kimodo.model.registry import resolve_model_name
    from kimodo.viz import viser_utils

    imageio.v3.imwrite = film
    original = viser_utils.load_example_cases

    def examples(folder):
        cases = original(folder)
        if Path(folder).name == resolve_model_name(DEFAULT, "Kimodo"):
            cases.update(original(Path(folder).parent / "kimodo-soma-rp"))
        for meta in (HOME / "jobs").glob("*/*/meta.json"):
            try:
                status = read(meta.parents[1] / "status.json")
                model = resolve_model_name(read(meta)["model"], "Kimodo")
                if status["state"] == "done" and model == Path(folder).name:
                    cases["Ruyi " + meta.parents[1].name[:10] + " / " + meta.parent.name] = str(meta.parent)
            except (OSError, KeyError, ValueError):
                continue
        return cases

    class Character(app.Character):
        def __init__(self, name, server, skeleton, **kwargs):
            self.bones_only = (kwargs.get("mesh_mode") == "smplx_skin" and
                               not (Path(skeleton.folder) / "SMPLX_NEUTRAL.npz").is_file())
            if self.bones_only:
                kwargs.update(create_skinned_mesh=False, visible_skeleton=True)
            super().__init__(name, server, skeleton, **kwargs)

        def set_skeleton_visibility(self, visible):
            super().set_skeleton_visibility(visible or self.bones_only)

    app.Character = Character
    viser_utils.load_example_cases = examples
    demo = app.Demo(default_model_name=resolve_model_name(DEFAULT, "Kimodo"))
    # Viser takes the next free port when somebody else has the one that was asked for.
    url = f"http://127.0.0.1:{demo.server.get_port()}/"
    print(url, flush=True)
    import os
    if not os.getenv("RUYI_KIMODO_NO_BROWSER"):
        webbrowser.open(url)
    demo.run()
