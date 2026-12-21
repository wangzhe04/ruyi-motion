# Reuse existing animation and motion capture

[中文](ASSETS.md) · **English**

When you already have character animation, you can read the skeleton directly and generate an editable `motion.npz`. This path does not require rendering video, detecting a human body, or loading a generative model. The master motion uses the SOMA 77 skeleton, 30 frames per second, units in meters, Y up. Output is written to a separate task directory. The source project is preserved.

## Steps for the agent

Call `kimodo_info` first over direct MCP. In Ruyi Workbench, you can also first use `hyperlink` with `action=capabilities`. Check the actual tool list, `rlink.agent.routes`, `rlink.capabilities.assetImport`, the working directory, and registered UE sequences. Use `motion_guide` to read the three topics as needed.

| Topic | When to read |
|---|---|
| `engine` | Choose reuse, posing, generation, video reproduction, or editing. Includes examples of adjustable tool parameters |
| `assets` | Inspect existing animation files, select actions, and correct skeleton mapping and root motion |
| `delivery` | Wait for jobs, verify the master and review, handle failures, and read the project back |

For example, you can say directly: "Inspect the knight FBX in inbox, list each Take. Import only Walk, keep root displacement, check for foot sliding, and give me a review and an editable skeleton. Do not write to the game project."

| What you have | First step | Next |
|---|---|---|
| Binary FBX, Blender Action or NLA, GLB, glTF, generic BVH | `motion_asset_inspect` | `motion_asset_import`; see [Blender and exchange formats](ASSET_BLENDER_EN.md) |
| UE Animation Sequence | Register a single sequence, then `motion_asset_ue`; or batch export locally | Return `sequence.ruyi.json` and the inspection result, then pass them to `motion_asset_import`. See [UE reading](ASSET_UE_EN.md) |
| Sampled `*.ruyi.json` | `motion_asset_inspect` | Comes with its own skeleton, frame rate, and a single action. No need to select Action again on import |
| Native SOMA BVH, SMPL-X AMASS, G1 MuJoCo CSV | `kimodo_convert` | Prefer to keep the native skeleton. Handle G1 separately from the human body |
| Kimodo NPZ master motion | `motion_analyze` or `motion_audition` | Select clips, edit, and export directly |
| Single-person video or 15-point `motion.json` | Use `kimodo_review` for a preview, or, per the `video` topic, use `motion_follow` to reproduce from video readings | Estimated motion requires manual review |

## Starting an import from inspection results

1. Place it in `inbox` under `kimodo_info.root`. Use relative paths for tool parameters, such as `{"source":"inbox/actor.fbx"}`. Submit with `motion_asset_inspect`. Each asynchronous tool returns an id. Use `kimodo_status` with that id and `wait:15` to wait. The workbench can use `rlinkWait` according to its actual declaration.
2. Inspect `result.armatures[].rig`, `result.actions`, and `warnings`. Check action names, frame counts, skeleton mapping, and scale. The full list is in `asset.json`. A successful inspection only means the asset was read; `ready` only reflects whether the rest skeleton can be mapped.
3. For a single usable action, reuse `result.next.arguments` and add the required export parameters. When there are multiple actions, multiple skeletons, or a mapping to correct, use `next.common`; make the selection and corrections explicit before importing. For scene evaluation, pass only `scene=true` and the required `armature`, and remove the action and slots. The inspection for UE sampling is already complete; use its `next` directly. The `expectedSources` included in the inspection result prevents files from being replaced while queued.
4. Read the artifact in the import receipt with `type=motion.clip`, `role=master`, and `fidelity=retargeted`. Inspect `asset.meta` and `asset.rig` in `edit.json`. Use `kimodo_review` for review, `motion_analyze` for diagnostics, and `motion_keyframe.base` or `motion_compose` for editing. Use `kimodo_generate.pins` when model in-betweening is needed.
5. `blender=true` adds a complete skeleton project, FBX, and skeleton notes. `unreal=true` adds UE import files. Both options are off by default. When writing back to the project, also check access, project version, and master digest according to the [editor guide](EDITORS_EN.md). Call `motion_editor_import` only when access is explicitly granted.

## Export and acceptance

When delivering an editable Blender project and FBX separately, pass `blender=true, unreal=false` to `motion_compose`. For example, a 31-frame 30 fps clip slowed uniformly with `clips[].speed=0.5` gives 61 frames. The first and last keyframes are 2 seconds apart, and the full preview covers 61/30 seconds. To preserve source displacement in meters, set `scale=1, rootMotion="travel"` on import.

Export clears the Blender in-memory scene and reopens `full.blend` and `source.fbx` separately. In `exportReadback` of the result, check the frame rate, frame count, joint count, number of sampled frames, and maximum joint position error for each file. Uniformly check at most 121 frames, including the first and last. Readback checks only timing and the position of each joint. Axial twist, skinning, and the actual character result still need review in the target project. The receipt role for the full project is `export`; the simplified project for review is `proxy`.

Use `motion_analyze` to check the modified main motion. For foot sliding, check both grounded movement and stance-phase drift in `result.footSlide`. The `framesExclusive` range is zero-based and excludes the right endpoint. Contact classification may miss fast sliding; `unknown` means the standing baseline is missing. When no foot-slide limit is set, `suspected` only flags for review and does not change the motion automatically.

The following is a clip selection example for `motion_asset_import`. Replace names and frame numbers according to the inspection results.

```json
{
  "source": "inbox/actor.fbx",
  "armature": "Actor",
  "action": "Actor|Actor|Raise",
  "startFrame": 0,
  "endFrame": 31,
  "rootMotion": "travel",
  "blender": true
}
```

## Fix mapping and scale

- `mapping` is keyed by role; values use the original full bone names from the inspection results and keep the namespace. Example: `{"hips":"mixamorig:Hips","leftlowerarm":"mixamorig:LeftForeArm","neck2":null}`. Optional roles are disabled with null. If bones are missing, mappings are duplicated, or parent-child relationships conflict, fix the mapping first. When inferring only from shape, verify left/right and facing carefully.
- Required roles are `hips`, `head`, and the `left` / `right` forms of `upperarm`, `lowerarm`, `hand`, `upperleg`, `lowerleg`, `foot`. You can add `spine`, `spine2`, `chest`, `neck`, `neck2` for the torso, and `shoulder`, `toes` for the limbs. Finger roles include `leftindexproximal`; see `mapping` and `unmapped` for the full list.
- `facing` is inferred by default from the left or right hip or shoulder in the rest pose. Use X, -X, Y, -Y to specify forward in the right-handed Z-up coordinate system after reading. On import, use the rest pose to eliminate local bone-axis differences, align limb directions, and rebuild from target bone lengths. Unknown fingers use a relaxed hand shape. Twist helper bones and controllers are not preserved individually.
- `scale` defaults to 1 for UE sampling and to the ratio of target to source leg length for other formats. Set it to 1 to preserve original distances in meters. Horizontal position is zeroed on the first frame; `travel` keeps later translation, and `inPlace` removes all horizontal displacement of the main motion while keeping turns and vertical movement. If you only want UE export to play in place, keep travel on import and set UE export separately with `motion_compose.rootMotion`. For the final master, enable `blender=true` when writing back to Blender, and `unreal=true` when writing back to UE. Enable both when both targets are needed. `travel` in the result says how far apart the first and the last place are. A clip that walks on the spot gets a warning with the speed at which the floor runs back under the feet: the game or the scene has to move the character that fast. Do not join it with a clip that travels.
- Estimate the ground from the lowest foot sole in the selected clip. For a fully airborne clip or one with height differences, use `groundOffsetMetres` to raise or lower the whole clip in target space. Contacts are estimated from motion; original project events are not transferred. When foot locking is needed, diagnose first and then repair separately.

## File and timing conventions

The input limit is 128 MiB. Separate glTF may explicitly declare at most 16 binary buffers, counted toward the same limit. Each skeleton has at most 512 bones; a sampled clip has at most 9600 frames and 1,000,000 joint samples. The reader outputs 1–240 fps. Crop by source frames within the clip, zero-based, with endFrame excluded. Output keeps every 30 Hz sample point between the start and the last key and must produce 3–3600 frames. Importing 29 consecutive keys at 60 Hz gives 15 frames. The first UE extraction uses original sequence keys; the second extraction is counted on the already sampled file.

The `ruyi.asset.v1` exchange file uses UTF-8 JSON. `names` is an array of bone names; `parents` is the parent index array, with -1 for the root. `rest` is each joint's rest transform, and each frame in `frames` uses the same order. Transforms are absolute-space [x,y,z,qx,qy,qz,qw]; positions are in meters, the system is right-handed Z-up, and quaternions are unit rotations. `fps` is the sampling rate. `meta` records source and sampling settings; `warnings` contains notices. The source only represents what the file itself states; trustworthiness still requires verifying the original materials. Integrate only trusted projects; do not distribute unlicensed content.
