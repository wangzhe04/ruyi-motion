# Build and verify the internal offline package

[中文](BUILD.md) · **English**

## GitHub public release package

Use the [public installer](public/README_EN.md) when releasing. Do not upload the internally built Motion.zip below, the gated directory, or the installed RuyiMotion. The public installer includes only plugin files, uv, four precompiled wheels, upstream documentation, and licenses. After running Prepare.cmd on an online machine, the target machine needs only the RuyiMotion directory. Prepare upstream, viser, and soma at the versions specified below, compile the Viser client, and retain node_modules from npm ci to collect licenses. Run the following commands in that build directory. The Python 3.11+ packaging environment must have uv 0.12.2 from PyPI installed. Use a fresh output directory, and review the contents of the four wheels and the final ZIP before release.

```powershell
$out = "D:\RuyiPublic"
foreach ($dir in "upstream","viser","soma","$src/../motion-reference") {
    uv build $dir --wheel -p 3.11 -o "$out/wheels"
    if ($LASTEXITCODE) { throw "Wheel build failed" }
}
python "$src/public/build.py" $out
```

You can also extract uv, three third-party wheels, licenses, and upstream documentation from the verified public 1.2.0 package. The builder pins the SHA-256 of input files and takes `beta.npy` and `mean_hands.npy` out of the kimodo wheel: they look like SMPL-X body data, which may not be passed on. If one of the two names shows up in a finished wheel, the build stops. Both build methods must build Motion Reference 0.3.6 from the current source, compare modules, dependencies, and the wheel's RECORD file by file, then package according to the manifest in runtime_payload.py. When reusing an old installation directory, complete preparation in a new directory first, and do not mix in the old video tracking module.

```powershell
uv build "$src/../motion-reference" --wheel -p 3.11 -o "$out/wheels"
if ($LASTEXITCODE) { throw "Reference wheel build failed" }
python "$src/public/build.py" $out --verified-seed "D:\input\RuyiMotionEngine-1.2.0-Windows-x64.zip"
```

Publish only RuyiMotionEngine-2.5.0-preview.1-Windows-x64.zip and SHA256SUMS.txt at the top level of the output directory. For testing, extract to another directory and run Prepare.cmd. Copy RuyiMotion to a new short path, isolate the registration directory as described below, and run Register.cmd and test_offline.py. With no login and no authorized snapshot, it should list 8 motion models. After running Login-HuggingFace.cmd with an authorized account and then running Prepare.cmd, or after importing the correct gated snapshot, it should list 9. Online preparation and authorization testing for the public version use huggingface-hub 1.26.1; offline runtime retains the version required by Kimodo.

## Internal personal copy

Prepare a separate empty directory on an online Windows x64 machine. The relative paths below resolve under the build directory; `$src` is the absolute path of the kimodo subdirectory in the current repository. Requires Git, Git LFS, Python 3.11+, uv, Node/npm, hf, VS 2022 with C++ and CMake, .NET Framework 4.8, and sufficient disk space. Use models you have the right to use. This process generates a local copy only for the originally authorized person; uploading the package or credentials is prohibited.

## Upstream versions

| Build directory | Source | Commit |
|---|---|---|
| upstream | https://github.com/nv-tlabs/kimodo | e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954 |
| viser | https://github.com/nv-tlabs/kimodo-viser | 7c82ad8f8640bad9dff8ded5c5eee908eeb08f11 |
| soma | https://github.com/NVlabs/SOMA-X | 01ab5b5c0876058bd27d34b1607d74b2e55e0cf4 |

Clone each repository and check out the corresponding commit. The MotionCorrection build uses pybind11 v2.11.1 and Eigen 3.4.0. Add the VS cmake.exe directory to PATH for the current build process. When network access is restricted, clone these two dependencies locally, specify FETCHCONTENT_SOURCE_DIR_PYBIND11 and FETCHCONTENT_SOURCE_DIR_EIGEN during CMake configuration, and use upstream/build/temp.win-amd64-cpython-311/Release as the build path.

## Packaging

Run the following PowerShell snippet step by step; if any step fails, troubleshoot first. Use a full relocatable interpreter copy of 3.11.15 to avoid depending on the development machine's venv path. The installation package excludes command-line launchers that point to the build machine. Viser compiles the frontend on the build machine; the target machine carries only the compiled assets.

```powershell
uv python install 3.11.15
Copy-Item (Split-Path (uv python find 3.11.15)) runtime -Recurse
Push-Location viser/src/viser/client
npm.cmd ci --legacy-peer-deps --no-audit --no-fund
.\node_modules\.bin\vite.cmd build
Pop-Location
uv build viser --wheel -p 3.11 -o wheels
uv build upstream --wheel -p 3.11 -o wheels
$opt = @('--python','runtime/python.exe','--break-system-packages','--no-deps','--link-mode','copy')
uv pip install @opt -r "$src/requirements-win.txt"
uv pip install @opt 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128
$whl = Get-ChildItem wheels/*.whl | ForEach-Object { $_.FullName }
uv pip install @opt $whl ./soma "$src/../motion-reference"
Copy-Item 'C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Redist/MSVC/*/x64/Microsoft.VC143.CRT/*.dll' runtime
Copy-Item "$src/*.py","$src/*.json" .
python prepare_runtime.py
hf auth login
hf download nvidia/Kimodo-SMPLX-RP-v1 --revision 1419ba56b734c48bbafb41fefa84088ca94583b5 --local-dir gated
python stage_models.py
python stage_models.py --verify
runtime/python.exe -I -X utf8 install.py check
python "$src/package.py" ../RuyiMotionKit
```

The build script collects snapshots only according to the models.json allowlist; credentials and download metadata are not included in the package. Each LFS file is verified by SHA-256; the rest are verified by Git blob ID. Weights can also be pre-placed from a local cache or mirror under the same authorization into the paths listed by manifest(). The mirror metadata for the Llama base weights and Meta's four official SHA-256 values are retained separately in the lock file. This build uses the ModelScope LLM-Research/Meta-Llama-3-8B-Instruct shards and compares them with Meta's original values. The SHA-256 of the Torch cp311 Windows CUDA wheel is `633005a3700e81b5be0df2a7d3c1d48aced23ed927653797a3bd2b144a3aeeb6`. Viser's original TypeScript type check reports four nullable keys in CameraControls.tsx; after using the lock file and outputting static assets with Vite, verify the browser connection. The WHEEL inside the bpy 4.5.3 Windows cp311 package declares cp39; uv pip check reports a platform mismatch. Verify the current build with a real rendering regression.

## Verification

Use a test RUYI_TOOLBOX_HOME to avoid overwriting the development machine registration. Run installation tests from a new directory with no model cache, using an offline environment or an unreachable proxy, and isolate the system PATH. First run `Setup.exe --quiet`, then run the following commands in the extracted RuyiMotion.

```powershell
runtime/python.exe -I -X utf8 test_offline.py "$env:RUYI_TOOLBOX_HOME/components/kimodo.json" --full
node "$src/test_workbench.cjs" $workbenchAppSrc $env:RUYI_TOOLBOX_HOME $generatedMotionNpz
runtime/python.exe -I -m unittest discover -s "$src/../motion-reference/tests" -v
```

The first item uses a real stdio session to generate short clips for nine models, semantic scoring, multi-segment constraints, conversion, and a Blender review. Omit --full to test only the default model, two candidates, path constraints, Blender, and BVH read-back. The second item reads the real scanning and motion modules from the workbench's app/src, tests component toggles and the motion file publishing interface, and does not start a user session. The test files produced by the three items remain in the test directory.

## Tests and benchmark

Run these in the kimodo directory with a Python 3.11 that has the dependencies. They need no model and no graphics card, use at most four processes, and leave the registration of this computer alone.

```powershell
python -B -X utf8 run_tests.py
```

Without arguments it runs the fast tests. `slow` runs those that solve whole takes, `all` runs everything, `--part 1/4` splits the work over several machines. GitHub runs the fast tests on every push. The slow ones and the quick benchmark are started by hand in Actions. The three self-built wheels used there come out of the published 2.1.0 package and are checked by hash, see `.github/fetch_wheels.py`.

```powershell
python -B -X utf8 motion_bench.py run out.json --group quick
```

The benchmark solves the same performances every time and writes one JSON file: the interaction score, how deep a hand is in a door leaf, frames with a wrist beyond what people can do, foot slide in centimetres, seconds of stiff torso, and CPU seconds per second of animation. Everything but the score is measured separately on the delivered take, without any allowance.

- `quick` solves each of the 28 examples once, in about four minutes. `full` takes the 28 examples and the three full cycles on seven cars through the whole job, in about an hour. A stopped run goes on where it was. `--part 1/3` splits it over several machines and `merge` puts the parts together. Add `--loaded` while other work runs on the computer: the scores are the same, the times are marked as not comparable, and `compare` leaves them out.
- Every score says where it comes from: `once` was solved a single time, `delivered` is what the whole job delivers, `film` was read from a finished file. The three may differ by a few points on the same request, so compare like with like.
- `--engine <folder>` measures another version with the same ruler, `--keep` keeps the takes, `rescore` has them judged by this engine, and `compare` prints two snapshots side by side.
- The snapshot of every version is in `benchmark/`. Numbers in release notes come from there and nowhere else. If a change moves them, update the snapshot in the same commit and say why.

## 2.0.0 Candidate Build Acceptance

In the source root, run `python -I -B -X utf8 -m unittest discover -s kimodo -p "test*.py"` with the prepared 3.11 runtime. Real editor and offline model acceptance must also be run following [EDITORS.md](EDITORS_EN.md) and the isolation procedure above on this page, respectively. Check the quality negative cases, missing auxiliary files, 1.2 upgrade, partial completion, loop closure, and data before and after automatic repair listed in [MOTION_2.md](MOTION_2_EN.md). Out-of-band acceptance scripts, model caches, project access grants, and test workspaces do not enter the public installation package.

## 1.2.0 HyperLink Compatibility Acceptance

In the kimodo directory of the source repository, run `python -m unittest test_hyperlink test_compose test_boundaries` with Python 3.11 with dependencies installed. The embedded runtime library uses `runtime/python.exe -I -m unittest discover -s "$src" -p test_hyperlink.py`. The tests use temporary directories to verify concurrent idempotency, input versions, file replacement while queued, seams, source precision, modification of delivered files, and compatibility with four MCP versions. Metadata is not retroactively backfilled for old jobs.

Both the internal and public packagers must retain `motion_hyperlink.py`. Run the offline black-box tests above in an isolated directory, check the candidate and review roles in generated jobs, then verify the two-source ranges in the join job `rlink.timeline.ranges`, the peak frame pairs in `rlink.seams`, and the UE items pending acceptance in `rlink.checks`. This check does not execute the UE import script.

## 1.1.0 Join and UE Acceptance

- Run `python kimodo/test_compose.py` and `python kimodo/test_boundaries.py` in Python 3.11 with dependencies installed. The preparer test `python kimodo/public/test_prepare.py` uses huggingface-hub 1.26.1 and httpx. The tests cover short clips, rotation crossing half a turn and a full turn, coordinates far from the origin, resampling, cross-skeleton composition, restricted paths, download interruption, and registration pre-check.
- A networked computer without an NVIDIA GPU only needs to prepare the directory. For testing, set `$env:CUDA_VISIBLE_DEVICES='-1'` in a new PowerShell process, then run Prepare.cmd and check READY and the model count. In another process, copy RuyiMotion to a separate directory, isolate registration, HF_HOME, and the proxy, then run Register.cmd and the black-box tests above. By default, it overlaps two 60-frame candidates by 12 frames, generating a 108-frame SOMA 77, a full-skeleton Blender project, FBX, and UE import files.
- The UE test uses a temporary UE 5.5 project with Python Script Plugin and Editor Scripting Utilities enabled; the project must contain the full-skeleton meshes for Manny and Quinn from the standard third-person template. Set RUYI_UE_TEST_PACKET to the absolute path of the trusted motion.ue.json generated in the previous step. Run with UnrealEditor-Cmd.exe using `-run=pythonscript -script=<test_unreal.py absolute path> -unattended -nullrhi`. The first run creates a new animation asset; the second run sets RUYI_UE_RELOAD=1 and reloads. Both runs must print two UE_TEST results. This test verifies the skeleton, duration, displacement, and IK alignment. It does not replace visual review of the final character.
