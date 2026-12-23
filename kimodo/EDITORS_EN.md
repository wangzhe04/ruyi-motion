# Importing motion into a local editor project

[中文](EDITORS.md) · **English**

Ruyi HyperLink first verifies the project version and source motion file, then creates a native asset through the local editor. The engine saves the asset and exits; an independent process is then started to open the asset. Up to 12 frames are spot-checked, covering the first frame, middle frames, and last frame; seams, contact transitions, and positions with large rotations are prioritized. You can query this read-back record again and check whether the current files on disk have changed.

| Target | Required local software and source files | Added content | Read-back scope |
|---|---|---|---|
| Unreal Engine 5 | UE 5.5 or 5.9 (tested versions) is installed; the trusted project enables Python Editor Script Plugin and Editor Scripting Utilities and contains a Manny/Quinn-compatible mesh. Enable `unreal` during join. | A correspondingly named AnimSequence under `/Game/RuyiMotion/Ruyi_<id>`, reusing the target Skeleton. | Verify the skeleton, animation tracks, frame count, and duration. Compare the world positions of the root bone, pelvis, head, both hands, and both feet before and after saving. The per-axis error limit is 0.1 cm. For frames where a hand touches or holds something, measure frame by frame how far the palm is from where it should be; see Section 4. |
| Godot 4 | Godot 4 is installed; the project has `project.godot`. Enable `blender` during join to generate skeleton information. | `res://RuyiMotion/Ruyi_<id>.tscn`, containing the original skeleton Skeleton3D and AnimationPlayer; motion name RuyiMotion. | Check rotation tracks, the root translation track, and the key count. Spot-check all joints against the source motion's world positions. The error limit is 1 mm. |
| Godot 4 with an existing skinned character | Specify `--character` when granting access locally; use a character scene already imported in the same project. Supports SOMA 30/77 and SMPL-X 22. | The new scene contains an instance of the original character and `RuyiMotionPlayer`; preserve the original skinning and original scene. | Compute the expected pose from the target character's bone lengths. Verify skinning, position, and rotation. The spot-check position error limit is 2 mm; the rotation error limit is 0.25 degrees. |
| Blender | Motion Engine ships with bpy 4.5; use a compatible `.blend` project. Enable `blender` during join. | A copy at `RuyiMotion/Ruyi_<id>.blend` next to the original project; the current scene appends the original skeleton and an editable action, set to 30 fps and the frame range of that action. | Check the action timing and bone count. Spot-check all bones against the source motion's positions. The per-axis error limit is 0.2 mm. |

**Which characters work**

- **Unreal**: only a mesh compatible with UE5 Manny or Quinn, with the same bone names (`root`, `pelvis`, `thigh_l`, `spine_05` and so on). Any other skeleton is refused, nothing is guessed. Retarget a character of your own to Manny or Quinn in Unreal first.
- **Godot**: a character of your own works. Bones are recognised by name, and by shape when the names say nothing. Check the result once with `mapping`. Of the editors, only Godot has this recognition by shape.
- **Blender**: gets the skeleton and the action of the engine. They are not put onto your character.
- **Unity**: there is no import tool for it, and it was never tested. You can try the GLB or the FBX, see [ASSETS_EN.md](ASSETS_EN.md).

Install the UE and Godot editors yourself in advance. An offline machine does not need network access to download scripts. Grants and working directories are stored on the local machine. When moving models, do not move `editor-projects` or grants from other machines. The project entry point, engine binaries, and target mesh must be accessible local files. The target directory must not use symbolic links or directory junctions.

## 1. Grant access to a trusted test project on an offline machine

Close the editor project you will import into, then run the following PowerShell command in the Motion Engine installation directory. Select one according to your software. Use a test copy first. Opening a project may run the project's bundled plugins, initialization scripts, or autoloads. Grant access only to projects and editors you trust.

```powershell
$python = ".\runtime\python.exe"
& $python -I -X utf8 motion_editor.py grant anim blender "D:\Show\Shot.blend" --trust-and-write
& $python -I -X utf8 motion_editor.py grant game godot "D:\Game\project.godot" --editor "D:\Godot\Godot_v4.7.2-stable_win64_console.exe" --trust-and-write
& $python -I -X utf8 motion_editor.py grant ue5 ue "D:\MyGame\MyGame.uproject" --editor "D:\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" --mesh "/Game/Characters/Mannequins/Meshes/SKM_Manny_Simple" --trust-and-write
& $python -I -X utf8 motion_editor.py list
```

Use the actual asset in the project as the UE mesh path. The 5.9 third-person template includes `SKM_Manny_Simple` and `SKM_Quinn_Simple`, not the older `SKM_Manny`; you must pass `--mesh` explicitly. When running in Git Bash, set `MSYS_NO_PATHCONV=1` first; otherwise `/Game/...` is rewritten to a local path.

Omitting `--trust-and-write` allows only reading the summary of a project you have granted access to; it does not start the editor. A grant alias starts with a lowercase letter and contains at most 32 characters: lowercase English letters, digits, underscores, or hyphens. The grant remains in all MCP sessions under this installation. The agent cannot create a grant or pass a program, script, or project path through these two MCP tools. The workbench still controls imports by execution permission.

To change the project, adjust write permission, or upgrade the editor, revoke the old grant first, then grant access again using the steps above.
When using Godot's `_console.exe` launcher on Windows, also verify the main executable actually run in the same directory. If the old registration reports `Godot executable changed or not pinned`, verify the program's source and grant access again. Granting access again changes the local grant identifier; outputs not yet verified under the old grant must be checked manually.

```powershell
& $python -I -X utf8 motion_editor.py revoke game
```

Revoking a grant does not delete the original project or existing assets; after revocation, its deliverables can no longer be verified through that alias. The grant file and the editor must both be under a trusted local account. This mechanism cannot isolate software with local write permission.

### Using an existing Godot character in the project

Explicitly grant access to the trusted character scene on the command line. Probing starts local Godot and reads the scene's skeleton, reference pose, and skin bindings. By default, the scene must contain only one `Skeleton3D`; when there are multiple, use `--skeleton` to specify a relative path under the character root node. Supports `.tscn`, `.scn`, imported `.glb`, or `.gltf` scenes in the project.

When opening a character across versions, confirm that the `Skeleton` path of `MeshInstance3D` actually points to the selected `Skeleton3D`, and also check `Skin`, bound bones, and vertex weights. In testing, the default parent skeleton path saved by Godot 4.5.1 may be omitted, and becomes an empty path when reopened in 4.7.2. In this case, the bones still move, but the character mesh may remain in its initial pose. If no valid skin is found, grant access aborts; the tool does not automatically guess or rewrite the existing character. After fixing it, reopen and verify the character in the target version, then grant access to the test copy. Development samples save an explicit path and check the actual `SkinReference` when running in different versions.

```powershell
& $python -I -X utf8 motion_editor.py grant hero godot "D:\Game\project.godot" --editor "D:\Godot\Godot_v4.7.2-stable_win64.exe" --character res://Characters/Hero.tscn --skeleton Body/CharacterRig --root-motion travel --trust-and-write
& $python -I -X utf8 motion_editor.py mapping hero --output "D:\RigProfiles\hero.json"
```

The mapping uses semantic names to point to character bone names with exact casing, for example `{"hips":"Pelvis","leftupperarm":"upper_arm.L","rightupperarm":"upper_arm.R"}`. It recognizes common humanoid, Mixamo, and left/right side suffixes. Required entries are `hips`, `head`, and `upperarm`, `lowerarm`, `hand`, `upperleg`, `lowerleg`, `foot` on both left and right sides, with the side name prefixed, for example `leftupperleg`. Optional entries are `spine`, `spine2`, `chest`, `neck`, `neck2`, and left/right `shoulder`, `toes`. Fingers are also optional: left and right each have `thumbmetacarpal`, `thumbproximal`, `thumbdistal`, and `index`, `middle`, `ring`, `pinky` followed by `metacarpal`, `proximal`, `intermediate`, `distal`, for example `leftindexproximal`. It recognizes the naming of Mixamo, Unreal, VRM and Godot humanoid, Rigify, Blender, and Biped, then distinguishes metacarpals and fingertips by joint position. Two-segment fingers, three-finger hands, and mittens with only one bone all work. Unrecognized fingers are not written to the mapping and follow the palm. When the default match is inaccurate, you can modify the exported JSON, use null to exclude optional mappings, then bind new aliases and pass `--mapping "D:\RigProfiles\hero.json"`. Confirm that the output directory exists first; export does not overwrite old files.

When bone names do not show the body part, identify bones by their position in the reference pose: the lowest pair of left/right endpoints are the legs, the pair extending farthest are the arms, and the toes point forward. The resulting configuration has `"matched": "shape"`; export it with `mapping` and check it once. When there is a second pair of similar limbs such as wings, or when left/right or the torso is unclear, do not guess; the error lists all bone names for manual mapping. If the control skeleton's feet are directly under the root bone, first export the deform bones in modeling software.

The normal `motion_editor_import` uses the registered character configuration. It creates a new scene each time, preserving the original character, extra twist bones, and unmapped reference pose. It calculates local rotations from hip orientation, average length of both legs, and arm reference pose. Orientation and stride adapt to the target skeleton. The source motion uses Y-up; the target uses the actual up direction of the Godot scene in skeleton space, avoiding projecting forward travel onto the vertical direction. `travel` keeps the relative trajectory starting from the target hip horizontal position; `inPlace` removes horizontal translation and keeps vertical movement and turning. Motion drives the hip bone; displacement is not baked to the character root node.

When the motion master file has support markers, it uses the heights of the target ankles and toes relative to the standing pose in support frames to estimate a fixed vertical offset across the whole clip. When there are no markers, it uses the initial hip height. `rlink.editor.targetRig` records the configuration digest, mapping count, scale, movement mode, skin count, measured sampling error, as well as the support frame count `supportFrames`, fixed offset `heightOffsetMetres`, and the 95th percentile of absolute height deviation when supported `supportHeightP95Metres`. Support markers may be estimated from the source motion; when there are few samples, check frame by frame. Calibration preserves frame-by-frame height changes such as jumps. When fingers are mapped, each finger segment follows the source motion according to its direction relative to the palm, regardless of whether the character's fingers are straight or bent at rest or how the bones are twisted; for fingers with fewer segments, the last segment points to the source fingertip. Previous grants have no finger mapping, and the result is the same as before; to make the fingers move, grant access again. No terrain collision solving or facial expression transfer is performed.

The configuration is stored only on the local machine. Changes to the project entry point, character, directly referenced local assets, or grant access may require re-checking. When the character or its registered dependencies change, verify and grant access again first. Body-bearing bones currently do not support negative scale, non-uniform scaling, or shear; the error identifies which bones. Non-body-bearing bones such as hair and straps may be present; they keep the reference pose and do not participate in per-bone checking. Characters lacking valid skin weights, the G1 robot, and mappings with bone hierarchy conflicts are not currently supported.

### Optional target-character foot lock

By default, the original retargeting result is used. To try foot stabilization, you can register a separate write alias for the same character locally. It applies only to `travel` mode. Adding `--foot-lock` when granting access produces a different character configuration digest. MCP cannot turn on this option, nor claim files under the original alias with a new grant of access. Re-importing generates a new asset; existing grants of access, the character, and the original animation all remain.

```powershell
& $python -I -X utf8 motion_editor.py grant hero_lock godot "D:\Game\project.godot" --editor "D:\Godot\Godot_v4.7.2-stable_win64.exe" --character res://Characters/Hero.tscn --root-motion travel --foot-lock --trust-and-write
```

Attempt adjustment only when the same ankle or toe has support for at least 4 consecutive frames, target drift exceeds 5 mm, and exceeds source drift scaled by leg length by more than 2 mm. Correct the target horizontal trajectory by per-step displacement during source contact, preserving intentional sole motion when turning. Two-bone IK adjusts only the rotations of the thigh, shin, and foot of the support leg, preserving sole orientation, vertical height, and hip path. A single-key correction must not exceed 3 cm and 5°; the difference between adjacent corrections must not exceed 1 cm and 2°.

First and last frames, loop boundary velocity, seams, explicit targets, and spatial and scene constraint windows are protected. In-place source clips and source clips containing estimated pose or biomechanical checks are not actively corrected. If the horizontal peak, maximum single-step offset, or cumulative path of any sustained support segment worsens, abandon the relevant proposal. If the whole-clip maximum drift improvement is less than 0.5 mm, restore the original motion. Report success only after native readback also confirms the improvement.

`rlink.editor.targetRig.footLock` contains `status`, `reason`, the number of frames actually adjusted and the number of support intervals, and the upper bounds of the applied displacement and angle corrections. Only `applied` means applied. When evidence is insufficient or no action is needed, it is `skipped`; when the proposal fails re-evaluation, it is `rejected`. `beforeDriftMetres` uses the uncorrected target plan, and `afterDriftMetres` uses the final engine readback; numeric rounding differences may exist. When there is no sustained contact, leave both empty.

### Optional target-character loop correction

Character mapping combines the rotations of several source bones onto one target track. Even when the source clip's start and end angular velocities are already continuous, the combined local tracks may still have small discrepancies. To precisely recheck and correct this discrepancy, enable `--cycle-closure` with a separate local write grant. Keep the original grant of access and do not change existing assets. This option is mutually exclusive with foot lock. The character uses `travel` to retain the root trajectory and can accept in-place or traveling loop master clips.

```powershell
& $python -I -X utf8 motion_editor.py grant hero_cycle godot "D:\Game\project.godot" --editor "D:\Godot\Godot_v4.7.2-stable_win64.exe" --character res://Characters/Hero.tscn --root-motion travel --cycle-closure --trust-and-write
```

`motion_editor_inspect` displays `targetRig.cycleClosureEnabled=true`. The character configuration digest changes with the option; MCP requests cannot change the grant of access or recover across grants of access. At import, verify the original delivery credentials, manifest, edit report, and master clip boundaries. It applies only to already closed 30 fps `motion_loop`. Clips containing estimated pose, scene, space, human checks, targets, and join seams retain the original result.

Correction touches only the second and penultimate keys of the affected spine, chest, neck, and head tracks, with at most 0.01° per key, preserving the first and last poses, root path, and legs. If limits are exceeded, or leg ancestors or other tracks are involved, abandon the whole batch. After correction, use an independent Godot readback to check the first and last four keys of all mapped bones; the native local rotation deviation from plan must not exceed 0.001°, and the boundary local angular velocity difference must not exceed 0.05°/s. The latter is only an acceptance value for this precision readback; do not use it to judge visibility to the human eye or motion naturalness.

`rlink.editor.targetRig.cycleClosure` records the status, reason, period, number of tracks actually corrected, maximum planned correction angle, before/after angular velocity difference, and native boundary readback deviation. Only `applied` means correction succeeded. When no action is needed or the track is protected, it is `skipped`; when correction conditions are not met, it is `rejected`; both retain the original tracks. For non-loop clips and when the source clip is not closed, the period and error are empty. Missing or mismatched native readback makes import fail. If the file has already been saved, per Section 2, only read back and recheck under the original grant of access; do not re-import.

## 2. Using in Ruyi

> "Import the complete motion just confirmed, joined into a clip, into the game project. First check the project version and master file, then create a new native animation. After finishing, check the actual readback result and record the spot-check frames and the generated asset name."

1. Run `motion_compose`; you can provide only one original motion clip. It also accepts `motion_loop` and `motion_keyframe` results with the same complete export manifest. By default, `motion_keyframe` outputs only the master; for import, pass `"blender":true` or `"unreal":true` before submission. Every performer of a `motion_scene` has an own master, `jobs/<source job ID>/01/motion.npz`, `02/motion.npz`. Import them one by one, after a submission with the same options. In UE put each Actor where `result.performers[].start` says and start all of them in the same frame. Wait for `kimodo_status` to return `done`, and confirm the master file is `jobs/<source job ID>/motion.npz` and its SHA-256. By default, it generates a UE humanoid package and a Blender full skeleton. G1 does not support UE.
2. `motion_editor_inspect {}` lists available aliases. `motion_editor_inspect {"project":"game"}` reads the version, target, and write permission of the current project entry and import directory, plus the names and sizes of the latest 16 assets. The version covers the grant of access, project entry contents, UE mesh contents, and the names, sizes, and modification times of related assets in the tool output directory. It does not track unsaved operations in the editor.
3. Call `motion_editor_import`, replacing the placeholders below with actual values. The edit creates a new asset and keeps the original. Generate a 32-character lowercase hexadecimal request key for each independent import. When retrying the same request, reuse the original key and all original parameters.
4. Use `kimodo_status` and the returned import job ID to query. `rlink.editor.reloaded=true` and `editor_asset_reload=passed` are returned only when readback passes. Querying the status again or calling `motion_editor_inspect {"project":"game","asset":"Ruyi_<import job ID>"}` rechecks the SHA-256 of the target disk file. Reading an existing report does not start the editor again.
5. Errors, cancellation, or disconnection may occur after the asset is saved. First check the original job and the new asset. If the file has been generated but readback fails, it may still appear in `recent`. That list is a disk manifest; acceptance must check `verifiedAsset` or a successful receipt. Do not directly submit again.

```json
{
  "project": "game",
  "expectedRevision": "<project revision>",
  "source": "jobs/<source job ID>/motion.npz",
  "expectedSources": {
    "jobs/<source job ID>/motion.npz": "<main file SHA-256>"
  },
  "idempotencyKey": "<request key>"
}
```

## 3. Check write status and recover assets

First query the original job with `kimodo_status`. While the original job is still running, keep querying and avoid starting verification prematurely. For a stopped task, call `motion_editor_inspect` with the project alias and `asset: "Ruyi_<original import job ID>"`. This query only reads local records and disk. It does not start the editor.

- When `verifiedAsset` is present, this check found a report that passed independent readback and whose file still matches.
- When `recovery.state` is `written_unverified` and `canVerify` is true, you can use verify-only readback. First confirm that `kimodo_info.rlink.capabilities.editorVerifyOnly` is true. Pass the returned `project`, `source`, `expectedSources`, `expectedRevision`, and `verifyOnlyId` to `motion_editor_import`, and create a new request key for this readback. When retrying the same readback, keep all parameters and the request key unchanged.
- `not_written` means there is a write intent and no target file is currently found. Only when `recovery.canRetryCreate` is true does it mean the editor exited with an error and generated no target at that time. After checking the project, resubmit the original operation with a new request key. A single-segment import gets a new job ID and asset name. The old request key still points to the original job.
- When the above retry flags are absent, the process may have been interrupted during writing. `unknown` means a file exists but there is no trustworthy creation evidence. An error may also be returned directly when the file, project, or grant changes. Inspect the original project. Do not automatically claim, overwrite, or delete based on the file name.

Verify-only readback still requires local execution permission. It does not create a second animation. The `verifyOnlyId` in the report points to the original import job, and `asset` keeps the original name. Query the new job to confirm `editor_asset_reload=passed`. The original job status remains unchanged. Verify-only readback can also be used on an already verified and unchanged old asset, provided the original creation record for this version still exists.

The local machine stores single-segment write intents, post-creation content digests, spot-check information, and verification job IDs in `editor-projects/deliveries`. Motion library records are stored in `editor-projects/collections`. Only one local process may write to or read back the same target at a time. The records are used for recovery and to identify unexpected changes. They cannot defend against a program that can rewrite the entire set of local files. Do not copy this directory with the model. Assets from older versions without creation records cannot be recovered automatically.

## 4. Play continuously on the same Godot character

You need a writable Godot 4 project registered with `--character`, and motions that passed readback under this alias, character configuration, and grant. First check `kimodo_info.rlink.capabilities.editorPlayback`. Collect `rlink.editor.asset` from each import report and the `editor.report` path and SHA-256 from `artifacts`. When verify-only readback succeeds, the verification job ID in the report path may differ from the job ID in the original asset name. Finally, refresh the project revision with `motion_editor_inspect`, then submit `motion_editor_playback`.

```json
{
  "project": "hero",
  "expectedRevision": "<current project revision>",
  "actions": [
    {"name":"Idle", "asset":"Ruyi_<idle asset ID>", "source":"jobs/<idle verification job ID>/editor.json"},
    {"name":"Walk", "asset":"Ruyi_<walk asset ID>", "source":"jobs/<walk verification job ID>/editor.json"},
    {"name":"Return", "asset":"Ruyi_<idle asset ID>", "source":"jobs/<idle verification job ID>/editor.json"}
  ],
  "blendFrames": 6,
  "expectedSources": {
    "jobs/<idle verification job ID>/editor.json": "<idle report SHA-256>",
    "jobs/<walk verification job ID>/editor.json": "<walk report SHA-256>"
  },
  "idempotencyKey": "<new request key>"
}
```

Each request accepts 2–24 segments. Names must start with an English letter, may contain only English letters, digits, underscores, and hyphens, and have at most 48 characters. Names must be unique. The same asset can be reused. The default overlap is 6 frames; 0–120 frames is allowed. The first and last motions must be longer than the blend. A middle motion must be long enough for two blends. Frame numbers start at 0, at 30 fps. The blend interval does not include the end frame. The total frame count equals the sum of the segment frame counts minus the overlaps.

After success, instantiate the `res://RuyiMotion/RuyiSet_<digest>.tscn` from the receipt. It references the original character. The original named motions under `RuyiMotionPlayer` can be played individually. By default, `RuyiSequence` plays automatically, aligning hip orientation and horizontal position at the blend midpoint, smoothly interpolating translation, and applying quaternion spherical interpolation to rotation. When switching directly between original named motions, the game controller must handle position continuity. This scene does not modify the project main scene and controller.

A new Godot process switches all named motions, then plays the whole sequence frame by frame, checking timing, finite joint values, and skinned bindings. `rlink.editor` records `framesChecked`, `transitions`, `seams`, the maximum single-frame hip displacement `maxRootStepMetres`, the maximum single-frame local rotation difference `peakRotationDegrees`, and the peak frame. The blend peak includes the step from the last overlapping frame to the next frame. With zero overlap, the cut point is checked. Foot sliding and timing must be reviewed separately.

When retrying the same request, keep the request key and all parameters unchanged. You can also use `motion_editor_inspect` to inspect assets in `collections`. If accepted, it returns `verifiedCollection`. After an interruption, if `recovery.state` is `written_unverified`, `canVerify` is true, and `actions` is present, submit the receipt's `actions`, `project`, `expectedRevision`, `expectedSources`, `blendFrames`, and a new request key to `motion_editor_playback`. The same character, segments, order, names, and overlap parameters determine a unique file name. An existing file is only read back. Claiming is refused when creation evidence is missing or the digest has changed.

If creation returns an error and there is no motion library on disk, call `motion_editor_inspect` with the `RuyiSet_<digest>` name from the error. Only when `recovery.canRetryCreate` is true, check the project revision, character, and original report digest, keep all original motion parameters, and resubmit with a new request key. This can create a library with the same name. When the interruption cause is unknown or a file with a recorded digest is missing, recreating a library with the same name is still prohibited.

The local host can also create and verify libraries from the command line. After an interruption, reuse the original command and the parameters in `recovery.names`.

```powershell
& $python -I -X utf8 motion_editor.py playback hero "Idle=Ruyi_<IdleAssetID>" "Walk=Ruyi_<WalkAssetID>" --blend-frames 6
```

### How to check feet and wrists after character import

A Godot single-motion import with `--character` and the `verifyOnlyId` re-check return read-only diagnostics in `rlink.editor.targetRig.comparison`. Receipts from older versions or those that did not use a target character may lack this field. All distances are in meters, and frame numbers start at frame 0 of the imported master. Each segment is measured separately; overlapping blends require separate review.

| Question to confirm | Fields to read | How to judge |
| --- | --- | --- |
| Did the editor save correctly? | `framesChecked`, `nativePositionMaxMetres`, `nativePeakFrame` | On the reopened native animation, read the hips, both wrists, both ankles, and the toes where available frame by frame. Compared with the target skeleton's planned trajectory, any position error greater than 2 millimeters blocks delivery. Full-skeleton rotation and position are still checked at up to 12 key moments recorded in `sampledFrames`. |
| Effect of character proportions on hands and feet | `wristOffsetP95Metres`, `ankleOffsetP95Metres`, and the corresponding `OffsetMaxMetres`, `PeakSide`, `PeakFrame` | The source trajectory is recomputed from local rotations, normalized to a common orientation, and scaled by the ratio of target leg length to source leg length. Compare the wrist and ankle positions relative to each skeleton's own hip bone. This makes it easier to find issues such as not being able to reach a prop. Differences in the character's own body proportions also affect the readings. |
| Horizontal drift during support | `scaledSourceDriftMetres`, `targetDriftMetres`, `driftWindow`, `driftPeakFrame`, `driftPeakJoint` | For the source and target separately, take the maximum horizontal offset relative to the start of each continuous contact interval. The source and target peaks may fall in different windows. The receipt gives the joint and the half-open interval for the target peak. Leave blank for in-place motion or when the same joint is not in support for two consecutive frames. |
| Height change during support | `supportFrames`, `supportRuns`, `supportHeightP95Metres`, `supportHeightMaxMetres`, `supportPeakFrame`, `supportPeakJoint` | Using the source contact labels, compute the absolute deviation at the corresponding target ankle or toe relative to its own rest-pose height. Skip when that channel or mapping is missing. Leave blank when no usable support is available. |

### Are the hands still in their original positions?

Every character's torso, shoulder, and arm proportions differ from the standard skeleton. When only joint angles are transferred, hands gripping a handle, windowsill, or resting on the waist can be off by a few centimeters to 20 centimeters. When importing into UE and importing Godot with `--character`, frames where a hand has a target re-solve the arm:

- Targets in the scene: contact windows from `motion_keyframe`, contacts derived by `support`, hand positions written in scene or object coordinates, and wrist targets and scene contacts from `motion_compose`. Place the palm at the standard-skeleton palm position multiplied by the character scale. If it cannot reach, the scapula rotates up to 20 degrees more, then the torso bends up to 12 degrees more.
- Targets on the character's own body: hands written in `pelvis` or `chest` coordinates, and hands less than 0.3 meters from the head. Place the palm at the same location on this character, scaled by the hip-to-shoulder length, and move it with the pelvis and chest. An almost straight arm is not resting on the body; keep its joint angles.
- Hands resting on the body are then corrected by skin: how far the hand is from the body surface on the standard skeleton is how far it is on this character, scaled. A large belly yields outward; a narrow waist pulls inward. Within 4 centimeters of the body surface, apply this exactly; beyond 14 centimeters, do not apply it; blend in between. When the forearm sinks into the torso, rotate the elbow to bring it out. UE reads the mesh at import with the engine's built-in Geometry Script; no plugin needs to be enabled. Godot reads the skinned mesh once when granting access to the character and stores it in the character profile. **Characters granted access earlier do not have this data. They remain usable and produce the same result as before; the data is only available after granting access again.** When the skin cannot be read, convert from bones only and write `"skin": false` in the receipt. Check the visual to confirm the hands are not sunk into the body.

Preserve hand orientation and elbow direction. Blend for 12 frames before and after a target. When two scene targets for the same hand are less than 24 frames apart, do not release between them. All other frames are bit-for-bit identical to before.

Motions without targets (text generation, external import, video fitting) also handle hands resting on the body: `motion_compose` finds intervals in a 77-joint motion where a hand stays against the torso for 6 or more frames (hand on hip, at the pocket edge, on the chest, behind the back) and writes them to `rlink.motion.hands` with `body: true` and `found: true`. When importing a character with a longer, wider torso, place the hand on the same body part so it does not slide from the belt to the belly. Frames where you wrote a target use the target.

Read-back results are in `rlink.editor.hands`, one entry per hand and target type, in scene meters. UE measures the palm frame by frame from the reopened animation. In Godot, the wrist position comes from the reopened animation, and hand orientation uses the planned value:

| Field | Meaning |
| --- | --- |
| `on` | `scene` is an object in the scene, `body` is on the character itself |
| `frames` | Number of frames where the hand follows the target exactly |
| `maxErrorMetres`, `peakFrame` | Maximum distance from the palm to the target and the frame where it occurs |
| `skin` | Only in the `body` entry. true means corrected for this character's skin; false means skin could not be read |
| `maxInsideMetres`, `forearmInsideMetres` | When `skin` is true, how deep the hand and forearm sink into the torso at their deepest. Skin is elastic; within 0.02 meters it is not visible. Reported only; does not affect `passed` |
| `found` | true means the engine found this contact itself; no one requested it. Only `missedFrames` is reported; there is no `passed` |
| `missedFrames`, `passed` | Number of frames exceeding 0.02 meters; when this is 0, `passed` is true. A failure means this character's arm cannot reach; the asset is still delivered. Move the body closer to the object or change the target |

Trimming and joining a motion with a full receipt preserves the written frame segments; found frame segments are found again in the new motion. Old tasks do not have these frame segments; resubmit `motion_keyframe`. Both feet still transfer only joint angles. If a Godot character has no shoulder bone or spine bone, skip this step; there is no `hands` either.

Contact labels are estimates. Only the actual sole mesh and the scene ground can determine penetration or floating. The legacy `targetRig.supportHeightP95Metres` uses the lowest point of each support frame to assist whole-segment height calibration, which differs from the new diagnostic's per-channel height statistics. Diagnostics do not change pose, weights, animation, or contact labels.

## 5. Validation

The commands in the install directory actually execute MCP submission, read-back, validation, and repeated-request tests. Each alias creates a new asset. Use a temporary project with access granted.

```powershell
& $python -I -X utf8 verify_editors.py <source job ID> anim game ue5
```

When running isolated regression tests from the source directory, use a runtime that includes bpy and Kimodo. The following commands automatically create a temporary project and a synthetic motion, actually save the asset, then simulate an interruption, read back through a new MCP validation job, and check a same-key retry. No existing project access or model weights are required. UE additionally tests pre-save failure, forced termination of the read-back process, and post-save modification of the asset. This requires a closed project containing Manny or Quinn; the test uses only a temporary copy of it. The mesh path can be specified with `RUYI_TEST_UE_MESH`. Unset editors are skipped automatically.

```powershell
$env:RUYI_TEST_GODOT = 'D:\Godot\Godot_v4.7.2-stable_win64.exe'
$env:RUYI_TEST_BLENDER = '1'
$env:RUYI_TEST_UE = 'D:\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe'
$env:RUYI_TEST_UE_PROJECT = 'D:\UETest\UETest.uproject'
& $python -I -B -X utf8 -c "import os,sys,unittest; sys.path.insert(0,os.getcwd()); unittest.main(module=None,argv=['unittest','test_motion_editor','test_motion_editor_rig','test_motion_editor_comparison','test_motion_editor_foot_lock','test_motion_editor_capture','test_motion_editor_native'],verbosity=2)"
```

The workbench repository's integration commands additionally test permissions, missing access, wrong versions, and receipt storage. Replace the placeholders with the **test registration directory** and the actual ID in that installation.

```powershell
node dev-harness/ruyi-hyperlink-editors.e2e.js <test registry directory> <source job ID> anim game ue5
```

Local tests for legacy native import cover Manny and Quinn in UE 5.5 and 5.9, Godot 4.5.1 and 4.7.2, and bpy 4.5.3. Read-back confirms native bones, timing, and sampled pose. Default Godot and Blender output preserves the imported skeleton. With Godot's `--character`, use an existing character instance instead. Still check skinned deformation, collision, foot contact quality, in-project controllers, and artistic look in practice.

## 6. Generate a runnable Godot review project from local motion

In the source `kimodo` directory, use the Motion Python runtime with Kimodo and bpy. Prepare at least two complete humanoid NPZ motions you have the right to use, and specify two separate directories that do not yet exist. The command first constructs an original skinned character, then uses an isolated MCP process to join, retarget, import, and assemble each segment, checks retries and read-back, and finally loads the output project independently and tests the timeline, frame stepping, information layers, and cameras.

```powershell
$godot = 'D:\Godot\Godot_v4.7.2-stable_win64.exe'
& $python -I -B -X utf8 verify_editor_showcase.py --editor $godot --stage 'D:\Temp\ReviewStage' --output 'D:\Review\Godot' --blend-frames 8 'Idle=D:\Actions\idle.npz' 'Walk=D:\Actions\walk.npz' 'Return=D:\Actions\idle.npz'
```

`--stage` retains the test project, source motion copies, grants, and local job records; never distribute it. After confirming asset permissions, share only the standalone project in `--output`. The project's `README.md` explains reuse. During interactive review, drag the timeline, pause and inspect frame by frame, and orbit around the character. When recording, add `-- --capture` so each rendered frame corresponds to one motion frame.

```powershell
$game = 'D:\Review\Godot'
$frames = (Get-Content -Raw "$game\review.json" | ConvertFrom-Json).framesChecked
& $godot --path $game --resolution 1920x1080 --fixed-fps 30 --write-movie 'D:\Review\frame.png' --quit-after $frames -- --capture
```

## 7. Measure video pose accuracy with the same character

Run the following commands in the source directory. The first step requires five 30 fps humanoid batch jobs in the order Idle, Walk, Run, Stop, Turn. The second step uses this trusted local character project and FFmpeg with libx264. Both steps require new output directories. Run only on a local machine that supports graphical rendering.

```powershell
& $python -I -B -X utf8 verify_motion_five.py --batch $batchJob --editor $godot --output 'D:\Review\Five'
& $python -I -B -X utf8 verify_motion_capture.py --showcase 'D:\Review\Five\Godot' --editor $godot --ffmpeg $ffmpeg --output 'D:\Review\Capture'
```

To check foot lock at the same time, add `--foot-lock` to the first command. The script registers an additional local grant in this new test project and does not change the default character or generated animations. In the new project package `Ruyi-Motion-2.0-Foot-Lock-Godot.zip`, press L to switch between the original and foot-locked versions at the same frame. The script verifies the native tracks, timestamps, support frame windows, foot displacement, and facing limits of each named action, plus the root trajectory of continuous segments. Pass `--editor` twice to extract and read back in two Godot versions separately. Distribute only the generated standalone project package; `stage` contains local grants.

The Godot native Walk action generates 960×540, 30 fps videos without information layers at front, 44°, and 88° camera positions, respectively. Each frame synchronously records 15 projected points. The hips and chest use the midpoint of the joints on both sides; the head uses the approximate mean of the robot's two ears and mask center. The script tracks each segment with `kimodo_review` and separately retests the front with `facing=front`. Occlusion rejections go into `metrics.json`.

Before measurement, align the hip midpoint by per-frame translation, and use one projected torso median-length scale for the whole segment. The other 14 points include low-confidence supplementary points; time, rotation, and left/right labels retain the original results. `meanErrorPx` is the mean error of these 14 points relative to the true character projection; `pck20Torso` is the proportion of points whose deviation does not exceed 20% of torso length. `reversedFrames` counts frames where both pairs of joints are reversed at the same time only when the lateral separation of the ground-truth shoulders and hips is sufficiently clear. It does not represent all occlusion errors. `blenderFitPx` compares Blender with the estimated pose. A monocular test cannot measure absolute 3D position accuracy.

## 8. Compare the two routes frame by frame

The development case `verify_motion_route.py` targets two 30 fps, 60-frame, 2-meter straight-line motions. Keep the input order consistent with normal audition; originals are read-only.

```powershell
& $python -I -B -X utf8 verify_motion_route.py --editor $godot --output 'D:\Review\Route' $firstNpz $secondNpz
```

This specific regression example requires normal audition and start/end-only checking to both recommend 01. After switching to frame-by-frame position acceptance, only 02 qualifies, with maximum deviation no more than the chart's 30 cm range. If the conditions do not match, the script reports an error and does not generate a demonstration with the opposite conclusion. `Ruyi-Motion-2.0-Route-Godot.zip` in the generated directory is a standalone project. Press 1 or 2 to jump to the peak frame, and drag any error plot with the mouse to locate the corresponding motion on both sides. When recording the demonstration, set `--fixed-fps 30 --quit-after 330 -- --capture`. Custom position acceptance for general projects uses `criteria.trajectoryXZ` of `motion_audition`.

## 9. Hand HyperLink's five selected motions to a standalone character project

Run this in the Motion source directory. Different motions can come from different candidates of the same task or from multiple tasks. Specify the local Motion `studio` directory, the confirmed manifest, and a new output location. There is no need to open the workbench database or the user's game project.

```powershell
& $python -I -B -X utf8 verify_motion_five.py --source-root 'D:\Motion\studio' --selection 'D:\Review\selected-five.json' --editor $godot --output 'D:\Review\Selected'
```

The manifest uses UTF-8 JSON, with only `schema` and `actions` at the top level. `schema` is fixed to `ruyi.motion.selection.v1`. `actions` contains records for five different masters, played in the order Idle, Walk, Run, Stop, Turn. The order in the manifest itself is unrestricted. Each record has only the following three items.

| Field | Content |
| --- | --- |
| `name` | The corresponding motion name above, case-sensitive, each name once |
| `path` | The master path relative to `studio`. Generated tasks look like `jobs/<task-id>/02/motion.npz`; standalone exports look like `jobs/<task-id>/motion.npz`. The task ID consists of 32 lowercase hexadecimal characters |
| `sha256` | The 64-character lowercase hexadecimal SHA-256 of that master confirmed at selection time; it is not replaced with the current disk value at delivery |

The script reviews the original delivery digests, candidate attribution, and actual content of completed tasks within the master scope. Auxiliary previews do not participate in this acceptance. The master must be a 30 fps humanoid animation. The manifest forbids absolute paths, drive letters, backslashes, parent traversal, symbolic links, and directory junctions. The source directory is read-only. Stop if the input changes, the manifest has duplicates, the output already exists, or the output is inside the source directory.

The new demo project generates an original skinned character and a standalone license, then imports the five clips in sequence, assembles playback, revises the Walk loop, and reassembles. Independent readback confirms that the native keyframe hashes of the other four named motions are unchanged. Walk must have real travel displacement and a sufficiently long head/tail blend interval. This checks the delivery and revision workflow and cannot replace acceptance of motion intent and scene constraints.

Sharing `Ruyi-Motion-2.0-Five-Godot.zip` is sufficient. `selection` in `verification.json` records the manifest digest, the source digest for each motion, master fidelity, frame count, and candidate index; the index is empty for a standalone master. Raw paths, licenses, and caches do not go into the project package. The selection manifest uses `--selection` and `--source-root`; the original standalone batch uses `--batch`. Both modes support multi-version `--editor` and `--foot-lock` from section 7. Manifests containing video-estimated poses do not enable foot lock.

## 10. Verify the loops actually revised in the five-clip demo

Use the complete output directory generated by yourself in section 9 and trusted as input, and keep its local stage files. Create the test project and two standalone character licenses only in a new directory. You can pass `--editor` repeatedly to retest Godot versions one by one.

```powershell
& $python -I -B -X utf8 verify_motion_cycles.py --showcase 'D:\Review\Selected' --editor $godot --output 'D:\Review\Cycles'
```

The five-clip demo ran `motion_loop` only on Walk. The script gives its original loop master, the newly revised Idle in-place loop, and the Run travel loop to copies of the same original character. Stop and Turn remain one-shot motions. The source clips, native tracks, and original project digests are checked; readback reuses the same master and verifies that there are no duplicate writes. The test phase uses only CPU editing, analysis, and actual engine playback.

A 30 fps clip has N keys; the period P is N−1. Actual playback uses [0, P) for each loop; the terminal closure key is used only for measurement. The travel loop accumulates the target character's measured horizontal displacement on each loop. The snap-back amount when not accumulating is recorded in `resetWithoutAccumulationMetres`. The script plays three consecutive loops in Godot, reads three additional frames after the third loop, and compares the full root path, foot and joint repeat errors, and the pose and velocity at each seam. Both result sets, uncorrected and with `--cycle-closure` enabled, are retained in `receipt.json`; failed items can be cross-checked against the tracks and keyframes actually changed.

Contact validation is independent of geometric closure. Estimate support from the source clip's four ankle and toe markers and native skeleton motion. Check two steps before and after each seam. Require the same marker's speed to remain below 0.15 m/s throughout and its height to be no more than 3 cm from that character's rest marker height. When zero-phase evidence is insufficient and continuous support exists, also start from the midpoint of the longest support window in the source clip and measure three restarts at that phase. The default start result is retained. Sparse or missing support is written as `inconclusive`; no claim of no foot sliding is made from it. The horizontal peak drift within the full support window is listed separately in `driftDuringSourceSupport`. These are skeleton estimates and cannot replace foot mesh collision, dynamics, or motion naturalness acceptance. Share only the standalone receipt; the test directory contains local licenses and raw trajectories.

## 11. Right-arm partial redo comparison

Use a complete generated master and a candidate generated from it by running `replaceRange.bodyPart="right-arm"` to check the actual changes to the same existing character. The script verifies both SHA-256 digests, the source candidate, and the edit parameters from the original receipt of the completed delivery. Specify the master path relative to `studio`. The output location must be an unused local directory.

```powershell
& $python -I -B -X utf8 verify_motion_patch.py --source-root 'D:\Motion\studio' --source "jobs/$originalJob/03/motion.npz" --patch "jobs/$patchJob/01/motion.npz" --editor $godot --output 'D:\Review\Arm'
```

`--editor` may be passed repeatedly. For tests longer than 8 seconds, adding `--require-after-8s` at the end of the command additionally requires a right-arm rotation difference at frame 240 or later in native playback. Leave `after8Seconds` empty for short clips. The script creates a new local demo project in an isolated directory, generates the existing 21-track skinned character, then imports two independent motions with the same configuration. The previous scenes and the source master are retained. Finally, it reopens the original files in read-only verification mode and confirms that their digests and modification times are unchanged. In the `Godot` subdirectory, open `Original.tscn` and `Patched.tscn` separately and play RuyiMotion in each AnimationPlayer. To roll back, select Original directly.

`receipt.json` records the actual change windows for each channel in the source file, byte verification of the retained parts, key errors at both ends, and the maximum angular and position differences for each bone of the same character. The imported 21 local rotation tracks and root translation track are checked key by key for time, value, and transition parameters. Outside the window, the first and last keys, and unedited tracks must have identical digests. Actual playback also checks protected bones and boundaries on every frame, with tolerances of 0.0001° and 0.001 mm. The wrist position is the RightHand bone origin. The palm position is the center of the palm shell in this example, offset −5.3 cm along local X relative to the wrist. Both native positions are in world coordinates, in meters.

`seams` gives the single-step angle, palm-wrist displacement, and wrist velocity difference before and after the two anchors. `seamChanges` compares the velocity vector change of the first step into the orientation window with that of the original motion. The source clip's `firstInnerKeyEqual` and `lastInnerKeyEqual` indicate whether the adjacent keys at the two locations in each channel are preserved byte for byte. Preserved endpoints do not mean velocity is continuous.

In `windowPeaks` from the source clip and each engine readback, inspect respectively the local arm angular velocity, wrist velocity, and adjacent velocity vector difference peaks for the original clip and the edited version. The measurement interval covers the edit window and one frame before and after it. Record the left-closed, right-open frame interval corresponding to each peak. The source clip contains source finger bones; the character has only the four arm tracks that are actually mapped. Character scale must also be considered when comparing velocities. Measured seams and maximum displacement cannot replace motion semantics, finger, or collision validation. When sharing, provide only reviewed receipts or demo projects. Do not include the `stage` directory with local access grants.

## 12. Optional right-arm adjacent-key correction at both ends

This is the development acceptance tool for the original 21-bone character in section 11. It uses a copy of the native scene and tries at each end to restore the first step into the orientation window. Keep both endpoints, the middle of the motion, the root track, and other bones unchanged. The tool applies only to 30 fps right-arm generated clips that have passed section 11. It must not be used for arbitrary Godot projects, hand-held constraints, other characters, or contact repair.

Append `--refine-arm` to the section 11 command. The result is saved separately in `ArmRefinement`. If a trusted complete local acceptance directory already exists, the two masters and the native scene can be reused directly, without generating, importing, or reading access grants. The following command requires `selection.json`, `receipt.json`, `Godot`, and `stage/studio/inbox` to be retained locally.

```powershell
& $python -I -B -X utf8 refine_motion_patch.py --review 'D:\Review\Arm' --output 'D:\Review\Refined' --editor $godot45 --editor $godot47 --solver-steps 16
```

By default, only a limited set of gradient curves is tried. After explicitly passing `--solver-steps 1` through `--solver-steps 80`, if all simple curves fail, SciPy already in the runtime environment may be used to search for the first feasible parameter set over at most 11 keys per end and the four rotation tracks. This number is the per-end iteration limit. Set it to 0 to disable solving. Each end needs one neighboring frame outside the window. The number of blend frames B is between 3 and 12. The edit window must be at least 2B+2 frames long. Relative to the partial redo version, the candidate may correct at most 6° per key per track, and the wrist and palm markers may each move at most 35 mm.

Save each candidate separately to a temporary scene and play it again in each specified Godot version. Check the time, key values, transition parameters, and interpolation mode of the 22 tracks. Adjacent keys at the correction location must match the master clip key by key, and the wrist velocity must differ from the master clip by no more than 0.001 m/s. Using the original blend regions at each end of the redo clip as the baseline, measure five groups of velocity peaks and adjacent velocity vector difference peaks, 10 items in total. Angular velocity is in degrees/second, linear velocity in meters/second. When calculating velocity differences, take one extra interval on each side of the blend region.

| Receipt field prefix | Range for peaks |
| --- | --- |
| `localAngular`, `worldAngular` | Local or world orientation of the shoulder, upper arm, forearm, and hand tracks |
| `point` | Position of the origins of the same four bones in world space |
| `wrist`, `palm` | World positions of the right wrist and right palm center markers, respectively |

If any item rises, reject that end. The velocity of an individual bone in the group may still rise. Check `beforePerJoint` and `afterPerJoint` for each engine version in `attempts`. These sampled values cannot guarantee frame-to-frame continuity, collision safety, or more natural motion.

In `receipt.json`, `entry` and `exit` give the processing status respectively. `forced_peak` means restoring the adjacent keys alone would exceed the current peak. `forced_displacement` means the necessary correction magnitude is already over the limit. `no_safe_curve` or `search_budget` means no safe candidate was found in this search. `native_limit` means the actual measurement is out of bounds. `already_preserved` means the original keys are already identical. Skip when context or the interval is insufficient. If neither end passes, keep the original scene; if only one end passes, the overall status is `partial`. A readback error reports failure and stops; an unverified scene is not published.

Only corrections that pass readback are written to `Godot/Adjusted.tscn` in the new directory. Select `Patched.tscn` in the same directory to roll back to the partial redo version, or `Original.tscn` to return to the master clip. The original generated master, delivered project, and old receipts remain unchanged. This step does not produce a new Motion master or editor access grant.

## 13. Verify the actual character and soles after single-clip retiming

The following development script takes the completed original generated candidate and the `timeMap` master from that clip as input. Optionally pass the fallback master from the same source and the segmented audition task number. The audition input order must be the original generated candidate, the accepted retimed clip, and the optional fallback clip. Repeat `--editor` to reload and play the same batch of native scenes in multiple Godot versions.

```powershell
& $python -I -B -X utf8 verify_motion_retime.py --source-root 'D:\Motion\studio' --source "jobs/$originalJob/01/motion.npz" --timed "jobs/$accepted/motion.npz" --reverted "jobs/$rejected/motion.npz" --audition $auditionJob --compare-height --editor $godot45 --editor $godot47 --output 'D:\Review\Timing'
```

Use a trusted local Motion task and a new standalone output directory. The script checks the original delivery, SHA-256, timing curve, fixed keys, resampled root and rotation, and fallback result. In an isolated directory, it generates an original character, local access grant, and two native animations without running inference again. `Original.tscn` is the master clip. `Patched.tscn` is the independent import result of the actual retimed clip. The receipt `receipt.json` lists separately the source motion tracks, recomputed auxiliary channels, native 22-track per-key change window, and per-frame position and rotation differences after the window. Keyframe windows are recorded as left-closed, right-open. 6 consecutive identical pose keys have only 5 actual stationary intervals.

By default, each import estimates the support height independently. When the support sample distribution changes, the root height for the whole clip may differ slightly. After explicitly adding `--compare-height`, the script re-probes the character and recalculates both clips with the same mapping, bone-length ratios, and support algorithm. When the two heights differ by at most 1 mm, you can compare against the master clip baseline in a test copy, restore the root Y to the same height, and read back again. After it passes, save a separate `Adjusted.tscn`. Do not update any native import. This option supports only characters that are upright, unit-scale, have displacement, and do not have foot lock or loop closure enabled, as in this example. The original clip itself may clip through the ground. Review the support height before and after adjustment, the lowest point, and per-frame drift together. Keep both original scenes.

The script calculates the world-space height of each vertex of the left and right foot shells from the skinning bind and actual playback bone pose. It also records the standing reference value and the measured lowest point relative to Y=0. For each interval, it tracks the position of the previous frame's lowest vertex in the next frame. When the lowest points at both ends are no more than 30 mm from the ground and that vertex's speed is below 0.15 m/s, count the foot as low-speed near-ground. This criterion is for this single-bone rigid foot shell test only. It cannot replace physical collision, support loading, inter-frame contact, or other mesh acceptance checks.

During review, check the whole clip, the requested window, the actual change span, the sudden stop phase, and each stationary interval separately. The sudden-stop deceleration ratio compares the average horizontal speed over the first 20% and the last 20% of that segment's duration. Stationary intervals report the full pose offset, horizontal path length, and the number of low-speed near-ground intervals. Skeleton screening of the source clip may not detect the target character's soles clipping through the ground. Share only reviewed receipts or demo projects. Do not share a `stage` containing access grants and task copies.

## Standalone review tool for rigid soles on flat ground

`refine_motion_sole.py` is an offline development tool and is not installed with Motion Engine. It does not modify import settings, project access grants, original animations, height calibration, or models. It only generates the same Walker character as the test fixture in a temporary directory and rebuilds a playback copy using 22 verified numeric tracks. Inputs are not opened as Godot projects, scripts, or resources. Passing a personal character's scene file directly is not currently supported.

### Running from a standalone reproduction package

The repository currently has no packaging command. A developer creates a reproduction package by copying `refine_motion_sole.py`, `motion_sole.py`, `motion_sole.gd`, and three `test_motion_*.gd` fixture scripts from `kimodo/`, and attaching the verified sample `timing.json`. The sample is extracted by `make_sample` from a trusted Walker playback. It has no command-line entry point yet. If you do not have such a reproduction package, do not assemble one yourself as described below.

Extract to a new directory. Use `runtime/python.exe` from the local Motion installation directory, or a Python 3.10 or later environment with NumPy and SciPy installed. Use your own installation of Godot 4.5.1 or 4.7.2. In the PowerShell example below, `$Python` and `$Godot` are the paths to these two executables. The output directory must not already exist.

```powershell
& $Python -I -B -X utf8 .\refine_motion_sole.py --godot $Godot --sample .\timing.json --sha256 5f07ad225c8b8588210dca9a70dd7a4f7fd866198ad471d917c5401f1857f598 --start 0 --end 300 --reserve-eighths --output .\sole-review
```

* Adding `--check-godot` and a second executable path rechecks the same batch of saved scenes. Only if all specified versions pass is a new directory written. The development tool uses the three bundled test scripts to generate the character, play back the skeleton, and read the rigid soles. No GPU or model inference is required.
* Frame numbers start at 0. The start is included and the end is excluded. The first key of a local window must remain in place to prevent changes in interpolation from the previous frame. It checks peaks inside the window, across the boundary, and across the whole clip, as well as original keys and samples outside the window. Existing clipping through the ground outside the window is not changed as a side effect.
* By default, the tool solves against the full-frame lowest point. Only when `--reserve-eighths` is added explicitly does it try to leave a margin based on the measured dip at 8 equal divisions of each original animation frame. The 1.25× dip is a search heuristic. With either method, independently check all full frames and the 7 mid-frame times after saving. Do not worsen existing interpolation clipping through the ground.
* With `--require-clear-eighths`, the tool keeps the original clip if any sample in the window still clips through the ground. Without this parameter, `reviewed` means full frames pass and existing interpolation clipping is not worsened. Still check `versions[].adjusted.eighths`. No guarantee is made for unsampled times.
* The tool solves only at full frames. Inter-frame interpolation can still leave sub-millimeter clipping through the ground. For the 2.0 sample, the full-frame minimum is +0.1 mm, and 19 of the one-eighth-frame samples are still below the ground, with a minimum of about −0.55 mm. Therefore, when `--require-clear-eighths` is required, this sample keeps the original clip and no correction is published.
* Exit code 0 saves `Original.tscn`, `Adjusted.tscn`, `Walker.tscn`, `project.godot`, and `review.json` as separate files. After opening a scene, select RuyiMotion in AnimationPlayer for comparison. Exit code 3 corresponds to `kept` and writes only the rejection reason and validation record. If native readback exceeds the precision gate or the candidate fails review, it is also handled as `kept`. A sample digest mismatch, character calibration anomaly, or Godot runtime failure stops with an error and exit code 2. Original assets always remain unchanged.

---

### Protection scope and measurement precision

The two direct hip, knee, and ankle chains are solved separately. At most 11 candidates per frame, using the states from the previous two frames to check velocity and velocity change. Only the rotation keys of the left and right thigh, shin, and ankle may be changed. The existing foot orientation, horizontal paths of the ankle and toe, hip root, bone lengths, rest intervals, and all other tracks are protected. The maximum position correction for a single joint is 60 mm, and the maximum rotation is 15 degrees. Each leg independently constrains the knee bend range, local and world angular velocity, linear velocity of the knee, ankle, and toe, the velocity of the lowest material point, and its peak adjacent difference. Additionally check whole-body height changes formed by mesh vertices, existing low-speed near-ground intervals, support horizontal offset, and source clip contact markers. Only existing horizontal trajectories are protected; original foot sliding cannot be eliminated.

Each time, the original poses are written back to the 6 leg tracks, saved, and replayed. This zero-revision control does not participate in candidate solving. The 300-frame sample of the test character in the floating-point readbacks of two Godot versions gives a maximum foot orientation deviation of about 0.000168 degrees, a maximum difference in angular velocity change of about 0.009806 degrees/s, and a maximum difference in linear velocity change of about 0.000187 m/s. The precision gates apply only to native readback: position 0.005 mm, orientation 0.0003 degrees, angular velocity and its adjacent difference 0.01 degrees/s, and linear velocity and its adjacent difference 0.0003 m/s. The solving stage does not use these extra margins. The `control`, `prediction`, and `adjusted` values in the result correspond to zero revision, numerical prediction, and native candidate measurement, respectively. The actual amplification is indicated by `roundTripSampleDifferences` in the same batch.

### Prerequisites for validating another character

The standalone `motion_sole.calibrate(...)` and `motion_sole.solve(calibration, start, end, reserve_eighths=True)` can be called by other explicitly prepared numerical calibration trials. First, verify on an isolated copy of a trusted project that real skinning is active, and record digests of the character, motion, skeleton, tracks, and bind pose. Extract all sole vertices of the left and right feet and transform them to the corresponding foot bone's local coordinates using the inverse bind pose. Each vertex must have only one binding with weight 1, and the left and right foot shells each require 4 to 4,096 vertices. Verify that joints are connected by direct parent-child chains, and check that no lower affected part exists outside the soles.

Input is 30 fps, 4 to 360 frames, metric, Y-axis up, ground Y=0. The left and right feet are ordered left, right. Quaternions are in XYZW order and must be normalized.

| Parameter | Shape or meaning |
| --- | --- |
| `parent_rotations` | N × 2 × 4, world rotations of the thigh parent node for each leg |
| `leg_rotations` | N × 2 × 3 × 4, local rotations of the thigh, shin, and ankle |
| `joints` | N × 2 × 4 × 3, world positions of the hip, knee, ankle, and toe |
| `foot_vertices` | two sets, left and right, of V × 3 foot-bone local vertices |
| `source_contacts` | N × 2, original contact markers for the left and right feet, Boolean or integer 0, 1 |
| `lowest_y`, `point_speed` | N × 2 actual minimum sole heights, (N−1) × 2 velocities of the same lowest vertex at the next frame |
| `top_y` | N heights of the highest point of the actual mesh |
| `eighths` | (8 × (N−1) + 1) × 2 engine-measured sole heights, required when the interpolation reserve is enabled |

The pure functions only return candidate values or throw `Rejected`. Custom collectors must verify source, weights, and binding proof themselves. The output is not yet a deliverable asset. Write the candidate to a temporary copy, recollect the same evidence, run `readback`, compare the protected tracks and out-of-window playback, and review manually. Shoes with multi-bone mixed weights, extra twist chains, variable bone lengths, slopes, steps, moving ground, human soft tissue, and uncalibrated projects are outside the validation scope.
