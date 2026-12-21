# Animation Import Acceptance Record

[中文](ASSET_VALIDATION.md) · **English**

This run used Python 3.11 on a local Windows x64 machine, the standalone Python runtime for Blender 4.5.3, UE 5.9, Motion Reference 0.3.3, and a real Kimodo skeleton. It used a temporary workspace, synthetic skeletons, and test characters bundled with the local editors. The tests did not call generative models. The release package does not contain temporary projects, editor licenses, or Epic sample assets.

## Results

| Check | Observed |
|---|---|
| Full engine regression | Of 925 tests in the first round, 918 passed and 7 were skipped because no editor environment was specified. UE 5.9 was started separately to rerun 2 tests, and the remaining 5 were rerun with Godot 4.7.2 and 4.5.1; all passed. The Godot two-version mutual-read test includes a binding failure negative case |
| Other regressions | The 53 Motion Reference tests passed. The HyperLink bridge adaptation passed 3 tests on each of versions 7d85e22fb and 3b2b5ca3a |
| Input, mapping, trust, export, and receipts | The engine tests above include 18 new tests and cover a real Blender round trip |
| Mixed sources | Original input with 22 joints and 31 frames, with the character object and the hips moving simultaneously. After retargeting binary FBX, GLB, separate glTF, and BVH, the 77 joint positions were compared frame by frame with the same Blender Action; the maximum difference was less than 0.000001 meters |
| Blender scenes | Multiple Actions, multiple Slots, NLA time offsets, trimming, and 60 fps glTF were tested. Missing actions, duplicate-name ambiguity, ASCII FBX, and missing BVH frames raise errors |
| Native UE sequences | 161 bones and 46 frames were obtained from a walking motion with root motion enabled and root lock forced. The source root displacement was 4.50 meters. After conversion, the pelvis moved forward about 4.501 meters and laterally about 0.0034 meters. A simplified mesh was also tested: 89 bones, batch processing of two sequences, trimming to 15 original keys, and resampling to 29 60 Hz sample points |
| UE project round trip | In a separate temporary test project, a new Manny Simple sequence was created with 46 frames, 30 fps, and 85 tracks. Reloading in an independent process passed; the spot-check frames were 0, 1, 11, 23, 34, 37, 38, 42, and 45 |
| MCP | A temporary stdio session passed submission, polling, source digest, and master re-check for the three new tools. After FBX import, analysis, re-editing, and review were completed |
| HyperLink | Source baseline 3b2b5ca3a. The workbench's real bridge module and the packaged Motion MCP service passed integration testing. It read the capabilities and guide, imported a synthetic BVH, and verified 31 frames, 77 joints, the retargeting flag, and master re-check. Simulated receipts also covered resuming a check after interruption and parameter rejection |
| Build | The integrity and SHA-256 checks for the Motion and RLink archives passed. In each case, 111 runtime files were compared with the repository contents. The workbench scripts and standalone program were both built from the adapted source, and their digests were checked |

Cross-format error reflects only the consistency of the same synthetic sample after it passes through different readers. Game characters differ in body proportions and reference pose, so contact points and fingers still need review. UE 5.6, other Blender versions, arbitrary external controllers, and a full-package installation on a new computer were not covered. The standalone workbench program passed the build and digest checks; a full desktop session was not tested.

## Natural-language blind test in native projects

Run one initial test and one post-fix retest for each path, eight runs in total. Use empty history, separate workspaces and project copies. MCP sessions connect through the Codex CLI to the actual standard input/output service. HyperLink sessions enter the same motion engine through the Workbench chat interface, tool search, loading, approval and receipts; the model side is relayed by an independent multimodal agent through local Chat Completions. The model receives only the normal application context and the following natural-language requests. No motion tools, parameters or execution order are specified.

> "The rehearsal.blend in the inbox is the original copy of the project stage to which access is granted, and it contains several motion clips. Use only Raise to slow the entire clip uniformly to half its original speed, preserve the travel distance, and do not add pauses. Give me an editable Blender project, FBX and a complete MP4 preview. I agree to write to the stage; put the modified motion back into the scene, save a new project, keep the original content, and do not overwrite the original file. Before delivery, reopen the saved result, check the frame count, duration, displacement, foot sliding and picture, and tell me the acceptance conclusion, file locations and how to find the new motion."

> "In the UE project arena, two walking Animation Sequences are already registered. Use only the forward-walking MF_Unarmed_Walk_Fwd, slow the entire clip uniformly to half its original speed, preserve the original forward direction and travel distance, and do not add pauses. I want FBX, an editable Blender project and a complete MP4 preview. I agree to write to arena; add a new modified native Animation Sequence for Manny, and do not overwrite the old asset. Before delivery, reopen the new sequence, check the frame count, duration, displacement, foot sliding and picture, and tell me the acceptance conclusion, file locations and where to find it in UE."

| Post-fix run | Import and edit | Write-back and independent review |
|---|---|---|
| Blender direct MCP | Select Raise on the Actor, 31 → 61 frames | Add only one scene, retain Actor, Raise and Lower; 61 frames × 77 joints all pass |
| Blender via HyperLink | Same source, 30 fps, first-to-last span 2 seconds, displacement 1.25 meters | Maximum position deviation between the new scene skeleton and the master is less than 0.001 mm |
| UE direct MCP | Select the forward sequence, 46 → 91 sample points | Add one Manny Simple animation, 85 tracks; after reopening, all 91 horizontal root positions pass |
| UE via HyperLink | Same source, 30 fps, first-to-last span 3 seconds | The new sequence travels 4.500 meters along UE +Y; the deviation of the full path from half-speed interpolation is less than 0.001 mm |

The first round of independent reading found that the native root motion was shortened by the character scale to about 4.205 meters. Now the source horizontal trajectory and yaw are carried separately into single-clip retiming, and horizontal position is verified frame by frame after reload. The tool descriptions also specify the export options required for write-back; the receipt adds the UE package name, measured displacement and target foot metrics, and the Blender project relative path. In the retest, an agent corrected malformed request keys and media frame-extraction parameters on its own and did not repeat the write-back. For each group, the SHA-256 of the same-source master is identical.

Both paths reopen the FBX and the separate Blender project; the retest checks 77 joints frame by frame, with the worst position error less than 0.003 mm. Fully decode the 61- or 91-frame MP4; all frames are visually distinct. At 30 fps, the span from the first to the last keyframe differs from the video duration that includes the last frame's display time by 1/30 second. Visual acceptance uses a proxy-character preview; no UE game viewport or original scene render was recorded.

- Raise is a synthetic translation motion; the feet lack corresponding steps. Low sliding is 1.2419 meters over the interval [2, 59), retained as a negative example. This task only performs uniform retiming and does not make additional gait changes.
- The SOMA master in UE triggers a 0.3846-meter low sliding warning in [26, 30). The retest of the new sequence's ankles and forefeet does not trigger the threshold. Leg swing is visible in the preview; this does not guarantee no foot sliding on different terrain or under runtime IK.
- Project tests grant access only to isolated copies. For each Blender run, check the original project and the inbox file, two files in total; for UE, check the project marker and all 129 original Content files. Check added files and original file digests to rule out overwriting and duplicate writes.

### Independent review method

Use `acceptance/check_native_run.py`, run after the actual agent completes. Place `RuyiMotion/studio` and `project` under each fresh test directory. Blender uses two copies of the example fixture.blend, placed at `project/Rehearsal.blend` and `RuyiMotion/studio/inbox/rehearsal.blend`. UE uses the Mannequins from the local 5.9 template; prepare `project/Arena.uproject` and enable PythonScriptPlugin, EditorScriptingUtilities, ControlRig and FullBodyIK. Register walk-fwd and walk-bwd, with SKM_Manny_Simple selected as the target. The local operator confirms registration and trust operations before the agent starts.

Save `before.json` in the test directory; it maps the forward-slash paths of the above original files relative to the test directory to SHA-256. Record the digests before running the blind test. Run the following from the repository root, with the output report outside the project. The checker verifies the job digest, timing, all source frames and interpolation, export read-back, the complete video and the original files, and opens the saved-as project or resamples the new sequence in a separate process.

```powershell
& $python -I -B -X utf8 acceptance/check_native_run.py $blendRun $blendReport
& $python -I -B -X utf8 acceptance/check_native_run.py $ueRun $ueReport --editor $editor
```

## Reproduction

Run the following commands from the `kimodo` directory. `$python` points to Python 3.11 with the current component and dependencies. First confirm its Motion Reference version. The old 0.2.0 environment does not generate the `sheet.png` required by the current review.

```powershell
$env:RUYI_TEST_BLENDER = '1'
& $python -I -B -X utf8 -m unittest discover -s . -p 'test_asset*.py' -v
# Full regression. Editor test cases require a standalone test project that can be copied.
$env:RUYI_TEST_UE = $editor
$env:RUYI_TEST_UE_PROJECT = $project
$env:RUYI_TEST_GODOT = $godot
$env:RUYI_TEST_GODOT_SECONDARY = $godotSecond
& $python -I -B -X utf8 -m unittest discover -s . -p 'test*.py'
& $python -I -B -X utf8 verify_asset_blender.py
& $python -I -B -X utf8 verify_asset_pipeline.py --review
& $python -I -B -X utf8 verify_asset_ue.py --editor $editor
& $python -I -B -X utf8 verify_asset_pipeline.py --editor $editor --project $project --asset $sequence --ue-only
```

`verify_asset_ue.py` creates a new test project and requires the UE 5.9 template installed locally. The last command reads only the specified trusted sequence; `$sequence` uses the full `/Game/...` package name. To test native writing back, run [editor grant access](EDITORS_EN.md) only on an isolated copy, and run `motion_editor_import` on a newly imported master that has UE files.

[Workbench bridge acceptance](../hyperlink/public/WORKBENCH_MOTION_EN.md) includes the packaging adaptation test. For real MCP integration, first run `verify_asset_blender.py --generate <new directory>` to generate synthetic assets, and copy its fixture.bvh to the temporary engine's studio/inbox. When running the following script, pass the trusted workbench's app/src, a newly created empty directory, the interpreter, and the full path to the temporary engine's plugin.py. This test creates a temporary local import job.

```powershell
node ../hyperlink/public/verify_workbench_motion.cjs $src $tempData $python $plugin
```
