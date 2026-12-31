# Acceptance Bench

[中文](README.md) · **English**

Run the real Ruyi Workbench and Motion Engine in an isolated environment to verify two things: whether an agent can complete a motion independently and deliver it, and whether the motion looks good in Godot and UE.

Each acceptance bench has its own sessions, tasks, grants, registrations, and game project. It does not touch the workbench installed on the machine and does not write to directories outside the bench.

## Moving to another computer

Everything below goes in `D:\Lab`. If you change the location, change all of them together. Keep paths as short as possible. Reserve at least 60 GB of disk space. You need an NVIDIA driver that supports CUDA 12.8.

**1. Install these first**: [Git](https://git-scm.com/download/win), [Node.js 24](https://nodejs.org/), [Godot 4.7.2](https://godotengine.org/download/archive/), UE 5.9 (Epic launcher; keep the templates in the install options). You do not need to install Python, CUDA Toolkit, or ffmpeg; the installer includes them.

**2. Download the code and installer**:

```powershell
git clone https://github.com/wangzhe04/ruyi-motion.git D:\Lab\ruyi-motion
```

Download the package `RuyiMotionEngine-2.5.0-preview.1-Windows-x64.zip` (the version number is as shown on the [releases page](https://github.com/wangzhe04/ruyi-motion/releases)) to `D:\Lab\package`.

```powershell
git clone -b codex/hyperlink-2.0 --single-branch https://github.com/wangzhe04/ruyi-workbench-oss.git D:\Lab\ruyi-workbench-oss
```

**3. Download the runtime and models**, about 32 GB. Extract first, then run `Prepare.cmd`:

```powershell
Expand-Archive D:\Lab\package\RuyiMotionEngine-2.5.0-preview.1-Windows-x64.zip D:\Lab\RM
```

```powershell
& D:\Lab\RM\Prepare.cmd
```

- When you see `READY: 8 motion models`, it is done. If interrupted, rerun in the original directory to resume the download; each file has its hash verified.
- It accesses GitHub, PyPI, PyTorch, Microsoft, and Hugging Face. If it cannot connect, first set `$env:HTTPS_PROXY="http://127.0.0.1:port"` and rerun.
- The 8 public models do not require login. The 9th, SMPL-X, is not needed for acceptance. If needed, first run `Login-HuggingFace.cmd` in the same directory; the account must have NVIDIA authorization.
- If it reports `MSVCP140` missing, first install `RM\RuyiMotion\VC_redist.x64.exe`.
- For acceptance only, do not run `Register.cmd`; it registers the engine with the local production Ruyi Workbench.

**4. Fill in the paths**: Copy `acceptance\bench.example.json` to `bench.json` (do not commit it) and change the paths to the local paths. Set `motion` to `D:/Lab/RM/RuyiMotion`.

**5. Set up the bench**, which takes a few seconds. When the engine has new commits later, add `--engine` to replace only the engine; the session and grants are kept:

```powershell
cd D:\Lab\ruyi-motion\acceptance; D:\Lab\RM\RuyiMotion\runtime\python.exe setup.py Accept1
```

Once you see `grants ['project-hero', 'project-unreal']`, you can enter `D:\Lab\Accept1` and start acceptance.

The download manifest was checked one by one on 2026-12-18: all 132 files are present, and the sizes match. Installing from scratch with this package using `Prepare.cmd` has not yet been verified. If you hit a problem, give the last few lines in the window to the agent.

**The preview component must match the engine**: The preview is drawn by `motion-reference` in the runtime; `--engine` cannot replace it. The runtime installed by 1.2 includes 0.1.0. The character disappears from the frame after walking far away, and the preview reports `empty_render`. `setup.py` warns when it finds a version mismatch. With the 2.0 package, they match; if you do not want to modify the installed runtime, create an overlay environment beside it, then point `python` in `bench.json` to its `Scripts/python.exe`:

```powershell
& D:\Lab\RM\RuyiMotion\runtime\python.exe -I -m venv --system-site-packages --without-pip D:\Lab\runtime2
```

Then copy `motion-reference\ruyi_motion_reference` from the repository to `D:\Lab\runtime2\Lib\site-packages`, and create `ruyi_motion_reference-0.3.3.dist-info\METADATA` in the same place, writing the name and version in it.

## Timed acceptance

First close other programs that use the machine. Start in the acceptance bench directory. The key file is read only once at startup. The local proxy adds it to requests. It is not written to configuration, logs, or the subprocess environment:

```powershell
$env:KEYFILE="key file path"; node host.js
```

Open another window and say these three sentences in order. The first round uses the CPU. If an NVIDIA GPU is available, remove the last sentence from the first sentence:

```powershell
node turn.js t1-generate "Create a pre-attack wind-up motion for the game protagonist: quickly walk forward two steps, then come to an abrupt stop, sink the body down and steady yourself, about 3 seconds. Produce 4 versions at once, and all 4 must show previews, I'll pick. Just run it on CPU on this machine."
```

```powershell
node turn.js t2-edit "I choose option 3. Please change one thing for me: in the final segment where it holds still, raise the right hand to chest height in a stance ready to throw a punch; do not change anything else or the timing. After the change, show me a preview."
```

```powershell
node turn.js t3-import "Just use this revised version. Then add a 2-second in-place alert standing segment after it, make the two segments join smoothly, and combine them into one complete motion. Then import into the Godot hero and UE unreal projects; I approve writing into these two projects. After importing, read back to confirm and tell me where to look."
```

- `out/summary.jsonl` records the time for each sentence, the number of tool calls, the number of errors, and the reply.
- When the agent asks a question (the output contains `ASK`), answer with `node answer.js <option id or text>`. This also counts as one intervention. Time spent waiting for your answer does not count toward the time.
- When the agent goes off track, use `node steer.js "……"` to interject. Each use counts as one intervention and is written to `out/interventions.txt`.
- Create a file named `STOP` in the acceptance bench directory to stop the workbench.
- `turn.js` automatically approves only motion tools. All other permission requests are denied.

First-round readings (CPU, deepseek-flash, 2026-12):

| Step | Time | Tool calls | Interventions |
|---|---|---|---|
| Generate 4 versions and preview | 1971 seconds | 142 | See total |
| Select version 3, make local edits | 289 seconds | 31 | |
| Add standing, join, and import into both engines | 1116 seconds | 80 | |
| Total | 56 minutes | 253 | 1 |

Second-round readings (RTX 5080 Laptop, deepseek-flash, engine `c23b42b`, 2026-12-19):

| Step | Time | Tool calls | Interventions |
|---|---|---|---|
| Generate 4 versions and preview | 239 seconds | 45 | 0. Version 1 has no preview because of the old preview component |
| Select version 3, make local edits | 150 seconds, excluding 609 seconds waiting for an answer | 17 | 1: answer the question of which version "the 3rd one" refers to |
| Add standing, join, and import into both engines | 232 seconds | 34 | 0 |
| Total | about 10 minutes | 96 | 1 |

## View the visuals

Numbers that pass do not mean it looks good. After import, always view the visuals in both engines. Focus on the leg that moves first, the walking direction, pauses, and the rhythm of force application.

```powershell
D:\Lab\RM\RuyiMotion\runtime\python.exe -B -X utf8 film.py kimodo\guide\examples\enter-driver-seat-car.json car_enter
```

Results are in `out/shots/`: a video (Godot on the top row, UE on the bottom row, two camera angles each) and one consecutive-frame image per engine. `--in hero` captures Godot only. `--cams` changes the camera angles.

Without starting the engines, you can use `strip.py` in the repository to draw one or more finished motions as side-view stick figures to compare walking:

```powershell
D:\Lab\RM\RuyiMotion\runtime\python.exe -B -X utf8 strip.py walk.png 0:90:6 some_task\motion.npz
```

`view/Walker.tscn` is a mechanical character generated by the repository itself. The UE mannequin comes from the template built into the engine. `setup.py` copies it from the local engine. It is not committed to the repository.
