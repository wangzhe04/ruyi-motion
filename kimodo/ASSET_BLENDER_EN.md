# Read character animation from FBX, Blender, glTF, and BVH

[中文](ASSET_BLENDER.md) · **English**

Use the engine's built-in Blender 4.5.3 `bpy`; each job is evaluated in a separate process. No need to start the Blender desktop version, generate models, or use video detectors. The deliverable is a 30 fps animation of the SOMA 77 humanoid skeleton. Materials, meshes, facial expressions, shape keys, events, and controllers are not written into the main action.

## Find the action first, then import

1. Use `kimodo_info` to confirm the workspace, and put the source files in `studio/inbox`. Paths in the tools start at `studio`. Process only files from trusted sources. Blender projects also need local registration as described below.
2. Call `motion_asset_inspect` with `{"source":"inbox/actor.fbx"}`. Query the inspection result with `kimodo_status`. When the receipt is truncated, open `asset.json` in the job directory.
3. In `armatures`, look at the character object name, bone names, parent-child hierarchy, and `rig`. Check `rig.ready`, `rig.missing`, `rig.mapping`, and warnings. Confirm left and right hands and feet, especially for skeletons inferred only from shape. In `actions`, find the action corresponding to this character, and record `name`, `slot`, and `frames`; for FBX, you can also look at `take` and `layer`.
4. Select the character and action through `motion_asset_import`. Selection is automatic only for a unique match. Also pass the external buffer files used during inspection, coordinate axes, frame rate, and bone mapping in the import request.
5. Take `motion.npz` from the completed job, check the overall result with `kimodo_review`, and verify foot sliding and contact with `motion_analyze`. When you need to inspect details of the original 3D skeleton, check fingers, twist, and root translation against the source file and the exported project. A 15-joint review can show only the main limbs.

## FBX

Use binary FBX 7.1 or later that Blender 4.5 can read. For ASCII or older versions, save as binary in the original tool and bake the animation. The import respects the coordinate axes and units in the reference file, reads bone pre-rotation and post-rotation, and sets the animation offset to 0. Skip texture loading.

Multi-Take files generate Actions for each stack, layer, and character. Prefer copying the full `name` from the inspection result. You can also use a unique Take name or its short name after the last vertical bar. When multiple layers need to be stacked, first bake them into a single layer in the original software. In the example, `Actor|Actor|Raise` is the action name after Blender reads it in, and the original Take is `Actor|Raise`.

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

- Use explicit bind matrices when available. An FBX with only a skeleton and animation can also be read, but when matrices are missing, the default transforms in the file are used. If they happen to be an animation frame of a bend or wrist twist, they will affect restoration of the rest pose and twist. When a `bind matrices` warning appears, verify the rest pose, and if necessary export with skinning.
- Supports common Mixamo skeletons and the humanoid bone naming of UE Manny and Quinn. If detection is wrong, add `"mapping":{"hips":"mixamorig:Hips","leftupperarm":"mixamorig:LeftArm"}` to both requests. The values must use the names actually read from this file. For native UE sequences, see also the [Animation Sequence guide](ASSET_UE_EN.md).

## Actions and NLA in Blender projects

Use PowerShell in the engine installation directory to register files you trust. Both inspection and import require the digest for this file version to be registered. Re-register after modifying the file. Use the file with identical content when revoking.

```powershell
.\runtime\python.exe -I .\motion_asset_access.py trust-blend .\studio\inbox\actor.blend
```

When selecting an Action directly, sample over the action's own frame range. If the same action contains multiple object slots, select by the `slot` identifier in the inspection result. In the example below, `OBActor` is the slot identifier. This method disables NLA blending on that skeleton and plays only the selected slot.

```json
{"source":"inbox/actor.blend","armature":"Actor","action":"Raise","slot":"OBActor"}
```

To read animation on the entire scene timeline, including NLA time offsets, blending, and constraint evaluation, use `scene`. In this case, do not pass `action` or `slot`. In the example, skip 3 frames starting from the scene start frame, and take the next 31 frames.

```json
{"source":"inbox/actor.blend","armature":"Actor","scene":true,"startFrame":3,"endFrame":34}
```

Read the saved active scene and current view layer. Before import, make the target skeleton available in that view layer and save the required Action. When external linked libraries are used, first localize the data in a project copy. Automatic script execution is disabled. Characters that rely on extensions, script drivers, external caches, or special controllers should first be baked to deform bones, then checked in the original project. Disabling scripts cannot isolate all of Blender's native file parsing behavior.

Run the following command to revoke local trust.

```powershell
.\runtime\python.exe -I .\motion_asset_access.py revoke-blend .\studio\inbox\actor.blend
```

## GLB and glTF

Supports skeletons and animations in glTF 2.0 that Blender can reconstruct as an Armature. If there is only object, camera, or shape key animation, first export a file with a skeleton and skinning. For a self-contained GLB or a glTF with embedded buffer data, pass `source` directly. For a separate glTF, place the external binary buffer files at the corresponding relative locations and declare them one by one during inspection and import. Textures do not participate in animation evaluation.

```json
{"source":"inbox/actor.gltf","buffers":["inbox/actor.bin"],"action":"Raise","sourceFps":60}
```

glTF records time in seconds and samples 30 frames per second by default. For fast motion, you can increase `sourceFps`. The example above samples at 60 fps, and the engine then normalizes to 30 fps.

## Generic BVH

A regular BVH is read according to the joint hierarchy and rotation channels in the file. The default is Y up and −Z forward. When Z is up, the default is Y forward. You can set two mutually perpendicular directions according to the actual source. The example applies to Z-up files written by Blender's native BVH exporter. The inspection checks that the rest skeleton stands. If the head is not above the hips or the feet are not below, `rig.ready` is false and `rig.error` names the `bvhUp` and `bvhForward` to use.

```json
{"source":"inbox/actor.bvh","bvhUp":"Z","bvhForward":"Y"}
```

The frame rate is derived from `Frame Time`. The file must have a frame count, a time column, and a complete channel count for every frame. Centimeter or millimeter data without units usually gives a leg-length warning; check the auto-scaling result first. A SOMA BVH written by `kimodo_convert` does not go through here: convert it back with `kimodo_convert`. The inspection says so if you pass one.

## Sampling, Orientation, and Limits

- The action's `startFrame` and `endFrame` in a check are the first and last keyframes on the original timeline, both inclusive. **Frame numbers in an import request count from 0 at the clip start and exclude the right endpoint**. For example, if the check shows original frames 100 to 130, to import all 31 frames you can omit the range or pass `startFrame=0` and `endFrame=31`. When overriding the frame rate, FBX, Blend, and BVH retain the original sample points and interpret playback speed at the new frame rate.
- Read world-space bone transforms, including the motion of the skeleton object and its parents. Bind coordinates are fixed at the scene start or the file reference frame; trimming does not reset the character's heading. Mirrored or singular scaling must first be baked to positive scaling; non-uniform scaling affects rotation accuracy.
- By default, the translation scale is estimated from leg length; `scale` can override it manually. If the source skeleton is already in meters and you want to preserve travel distance, set it to 1. The default is `rootMotion="travel"`; `inPlace` removes horizontal travel. The place where the person stands defaults to zero height; airborne or off-ground clips can be adjusted with `groundOffsetMetres`.
- The total input per request is limited to 128 MiB, at most 64 skeleton objects, and at most 512 bones each. The sampling range is 3 to 9600 frames, and the joint count multiplied by the sampled frame count must not exceed 1 million. Full-file BVH parsing has a separate limit of 2 million joint samples. After conversion to 30 fps, 3 to 3600 frames are retained. If the limits are exceeded, split or trim first.

## Verify in the Source Directory

In the `kimodo` directory, run `python -I -B -X utf8 verify_asset_blender.py` using Python 3.11 with `bpy==4.5.3`. The script generates an original 22-joint test character in a temporary directory and verifies skinned and unskinned FBX, multiple Takes, dual-slot Action, NLA offsets, both glTF buffer methods, GLB, BVH, root translation, and heading before and after trimming. To retain reproducible test assets, you can append `--generate <new directory>`.
