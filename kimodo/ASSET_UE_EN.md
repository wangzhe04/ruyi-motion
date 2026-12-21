# Read Animation Sequences from Unreal Engine

[中文](ASSET_UE.md) · **English**

When the project already contains skeletal animations such as walking and attacks, you can sample the skeleton directly and preserve root motion and joint rotations. Two workflows are supported. If you often reuse the same sequence, register a local alias for it. To export in bulk, use the animation away from the UE workstation, or preserve a specific version, generate a standalone `*.ruyi.json` locally, then pass it to the motion engine for inspection and import.

## Preparation

Use the UnrealEditor-Cmd.exe that matches the project version, and a trusted editor project that opens correctly. Enable the Python Editor Script Plugin and Editor Scripting Utilities, and save the project settings. First close any editor that is using the project. Run the following PowerShell examples from the engine script directory, with Python 3.11 or later.

```powershell
$editor = 'D:\Unreal\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe'
$project = 'D:\Demo\Demo.uproject'
$folder = '/Game/Characters/Mannequins/Anims/Unarmed/Walk'
python -I motion_asset_ue.py --editor $editor --project $project --list $folder
$walk = "$folder/MF_Unarmed_Walk_Fwd"
```

`--list` recursively lists the Animation Sequences in that directory. Use the returned package names, such as `/Game/Animations/Walk`, without .uasset, object suffixes, or class name prefixes. A single bare uasset, cooked assets inside a packaged game, and external plugin mount points cannot be read directly. The project must be able to load the original sequence and the associated Skeleton. Third-person template directories vary by version.

## Register a Sequence

```powershell
python -I motion_asset_access.py grant-ue walk --editor $editor --project $project --asset $walk
python -I motion_asset_access.py list-ue
```

In the workbench, tell the Agent to inspect the source skeleton with alias `walk`, confirm the mapping, then import. When registering, you can add `--mesh /Game/Characters/Mannequins/Meshes/SKM_Manny_Simple` to sample at the proportions of a specific character that uses the same Skeleton. After replacing the sequence, mesh, editor, or project file, run `python -I motion_asset_access.py revoke-ue walk` first, then register again. Read authorization is independent of the grant to write back to the project.

## Export Once or in Bulk

Replace `$inbox` below with the inbox in the working directory returned by `kimodo_info`. Use new file names. Batches are limited to 32 sequences. Export sequences with the same name separately.

```powershell
$inbox = 'D:\RuyiMotion\studio\inbox'
python -I motion_asset_ue.py --editor $editor --project $project --asset $walk --output "$inbox\walk.ruyi.json"
python -I motion_asset_ue.py --editor $editor --project $project --asset $walk --asset "$folder/MF_Unarmed_Walk_Bwd" --mesh /Game/Characters/Mannequins/Meshes/SKM_Manny_Simple --start-frame 2 --end-frame 17 --fps 60 --directory "$inbox\takes"
```

Use `{"source":"inbox/walk.ruyi.json"}` in `motion_asset_inspect` and `motion_asset_import`. The exported file contains motion data. Keep it in a local environment where you are authorized to use these assets. When sampling repeatedly, use the original UE asset to avoid repeated interpolation.

- `--start-frame` is 0-based, and `--end-frame` is exclusive. Both refer to native animation keyframes. The default is the full range, including the final sample point. A 1.5-second, 30 fps clip in UE has 45 intervals and outputs 46 sample points. Rate Scale is a playback setting. The file preserves the original timeline, and the multiplier is recorded in meta.
- `--fps` can be set from 1 to 240. When specified, UE evaluates at fixed intervals from the selected first frame, stopping at the last sample point no later than the selected last frame. The bulk example above assumes native 30 fps, selects 15 frames, and produces 29 sample points at 60 fps. The engine normalizes the final SOMA motion to 30 fps.
- Each file is limited to 512 bones, 3 to 9600 sample points, 1 million joint samples in total, and 128 MiB. Trim if it is too long. If there are too many helper bones, you can choose a simplified mesh that shares the original skeleton. The mesh and sequence must reference the same Skeleton.
- UE uses [AnimPoseExtensions](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/AnimPoseExtensions?application_version=5.6) to read absolute transforms and the reference pose. The reader preserves the root track, including in sequences with Force Root Lock enabled. UE centimeters are converted to meters, the Y axis is negated, and the quaternion is reflected accordingly, producing joint data in a right-handed, Z-up coordinate system. The actual facing is determined by the rest skeleton. After import, check turning, foot contact, and displacement.
- For Additive sequences that can be evaluated, require UE to apply the configured base pose. The correct base animation and references are required. Only bone poses are sampled. Independent scale channels, curves, facial expressions, notifies, audio, state machines, and runtime IK are ignored. Negative or zero scale must first be saved and baked in the source project. Bake Montage, Blend Space, Control Rig, and Sequencer clips into standalone Animation Sequences first.

## Preserve native root motion and write it back

UE sampling preserves metric distance by default. To move as the source sequence does, use automatic facing, `scale=1`, and `rootMotion=travel`. When there is an independent root bone and root motion is enabled, or the root bone moves horizontally, the master also saves `ue_root_xy_yaw`, recording the trajectory relative to the first frame as UE X and Y in meters and yaw in radians. The SOMA pelvis still retains body sway. Single-clip trimming and constant-speed retiming trim and interpolate in sync and zero the start. For multi-segment joins, loops, local time remapping, or edits to the pelvis trajectory, derive motion from the edited pelvis and target scale, and note this in the report. Older masters have no independent root track and must be re-imported from the sample file.

The trajectory is saved according to the UE mannequin orientation (forward is +Y). When the source skeleton's rest pose faces another direction, the root trajectory and body rotate to face forward together; when the difference is less than 1 degree, keep the original axis. Manually setting `facing` discards this trajectory, with a note in the report, and write-back uses pelvis-derived displacement instead.

Sequences on Manny, Quinn, and other characters with the same skeleton also save `ue_pelvis_xyz` (the offset of the pelvis from its rest position, in meters) and `ue_elbow_roll` (the roll of the forearm relative to the upper arm, in radians). When an unchanged master is written back to the same skeleton, limbs, fingers, head, and pelvis have the orientation of the source sequence, and positions usually differ by less than 1 cm. Both are trimmed, retimed, and dropped together with `ue_root_xy_yaw`. When a hand must stay at a place in the scene, the pelvis is derived from the master instead of this offset. An in-place clip (the root bone does not move and the pelvis does not walk away) has a root track of zeros, so the root bone stays still after write-back.

With `unreal=true`, `result.poseDifference` lists how far the pose written back to the source skeleton is from the source sequence, checked on at most 24 frames. `bones` covers the main bones; `twistBones` covers the twist helper bones, which are derived again from the joints. `maxDegrees` and `maxMetres` are the largest angle and distance, and `degreesAt` and `metresAt` name the bone. Above 3 degrees or 2 cm on a main bone, there is also a warning. The spine of the master has only three joints that bend. When the five spine bones of the source twist strongly, the middle ones can differ by more than ten degrees, while chest, shoulders, and head stay in place. If every bone must match, use the source sequence itself.

When the project itself has recorded errors, UE returns a failing exit code. If the read result is complete, import as usual and explain this in `warnings`; see the project's `Saved/Logs` for the cause.

Export the final master with `unreal=true` and check `result.ueRoot`. When FBX and Blender are also needed, enable `blender=true` as well. On an authorized standalone project, check the revision first, then write back according to the [editor instructions](EDITORS_EN.md). Check `package`, `reloaded`, and `rootReadback`. `distanceMetres` is the straight-line horizontal distance between the first and last frames; `deltaXYMetres` includes direction. When an independent trajectory is present, compare horizontal position at every time; acceptance fails if the maximum deviation exceeds 1 mm. After failure, first confirm whether the asset has been generated in the project, to avoid duplicate creation.

`nativeFeet` reads the ankle and forefoot frame by frame from the reopened target sequence, using the same low-position sliding check as the master. Frame numbers start at 0; the end frame is exclusive. Zero means the threshold was not triggered; a null value means the standing baseline is insufficient. This item cannot prove runtime terrain, shoe sole, or IK behavior. Report the master, proxy preview, and target sequence separately.

## Boundaries and retesting

Launching a project from the command line may load plugins and project startup scripts, and UE also updates logs and caches. The reader itself does not save or modify Content assets. Run only on trusted projects. On failure, check the project Saved/Logs and verify the editor version, plugins, and asset paths.

In the source, `python -I verify_asset_ue.py --editor $editor` uses the local UE 5.9 Templates and Feature Packs to create a test project in a temporary directory. It covers directory filtering, full skeletons, root displacement of locked-root sequences, a specified simplified mesh, two-segment batch processing, trimming, resampling, rejection of wrong types, and Content digest verification before and after reading. Test assets are provided by the local editor; the distribution package does not include Epic assets.
