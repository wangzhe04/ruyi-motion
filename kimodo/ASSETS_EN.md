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
| Single-person video or 15-point `motion.json` | Use `kimodo_review` for a preview, or, per the `video` topic, use `motion_follow` to copy the person in the video | Estimated motion requires manual review |

## Starting an import from inspection results

1. Place it in `inbox` under `kimodo_info.root`. Use relative paths for tool parameters, such as `{"source":"inbox/actor.fbx"}`. Submit with `motion_asset_inspect`. Each asynchronous tool returns an id. Use `kimodo_status` with that id and `wait:15` to wait. The workbench can use `rlinkWait` according to its actual declaration.
2. Inspect `result.armatures[].rig`, `result.actions`, and `warnings`. Check action names, frame counts, skeleton mapping, and scale. The full list is in `asset.json`. A successful inspection only means the asset was read. `ready` says that the skeleton can be mapped and that there is a standing pose to measure from; if not, `error` says what to do.
3. For a single usable action, reuse `result.next.arguments` and add the required export parameters. When there are multiple actions, multiple skeletons, or a mapping to correct, use `next.common`; make the selection and corrections explicit before importing. For scene evaluation, pass only `scene=true` and the required `armature`, and remove the action and slots. The inspection for UE sampling is already complete; use its `next` directly. The `expectedSources` included in the inspection result prevents files from being replaced while queued.
4. Read the artifact in the import receipt with `type=motion.clip`, `role=master`, and `fidelity=retargeted`. Read `result.cameIn.text` and `warnings` first. Details are in `asset.meta` and `asset.rig` of `edit.json`. Use `kimodo_review` for review, `motion_analyze` for diagnostics, and `motion_keyframe.base` or `motion_compose` for editing. Use `kimodo_generate.pins` when model in-betweening is needed.
5. `blender=true` adds a complete skeleton project, FBX, and skeleton notes. `unreal=true` adds UE import files. `glb=true` adds `motion.glb`, see below. All three are off by default. When writing back to the project, also check access, project version, and master digest according to the [editor guide](EDITORS_EN.md). Call `motion_editor_import` only when access is explicitly granted.

## What an import puts right, and what it tells

A file of another program is seldom a body as it is. These things are measured in the file and put right by default. `result.asset.rig` says what was done, and doubts are in `warnings`.

| In the file | What the engine does | Where it is said |
|---|---|---|
| The trunk bends or the hips turn away from the shoulders at rest | The engine samples the file for a standing frame. Check the head and hands in it. `feetDegrees` gives foot headings relative to the hips. If no frame fits, use a standing clip of this skeleton as `restSource`. Use `restPose=file` if the original pose is correct | `restPose` |
| The shins lean or the toes point up at rest | A standing frame is preferred to estimate sole tilt. Use `soles=source` to skip this adjustment | `restPose.soles` |
| A spine or neck bone turns against both neighbours, or the head turns too far | Neighbouring bones supply the rotation only in the affected frames | `turnedBones` |
| Elbows or knees bend sideways, because the file turns the upper bone about itself as it likes | The upper bone is turned until the joint bends about its hinge. No joint changes its place. A hand that is turned farther than a forearm can go is turned back | `hinges` |
| A toe briefly dips below the floor | Steady flat contacts count even in a crouch. The estimate ignores isolated dips during a glide. `standMetres` covers ground contacts. `levels` lists higher contacts separately | `soles` |
| Hands or trunk cross the floor | Wrists and arms adjust first for hand contact. The body can rise locally. Check the contact frames | `floorContact` |
| A planted foot slides on the new skeleton | The hold moves a foot up to 3 cm. It skips drift under 1 cm and eases off for sudden leg movements. Compare `driftBeforeMetres` and `driftMetres`. Use `feet=source` to disable the hold for skating or a moonwalk | `feet` |

In a clip of the engine's own skeleton and of an Unreal mannequin elbows, knees and feet are left as they are: nothing made the first ones slide, and the others go back to their own skeleton as they were. If a mannequin's clip stays on another character, pass `"feet":"held"`.

`result.cameIn` says in facts what came in, so that you can judge it without a picture: `seconds`, `people`, `does` (stands, walks, runs, sits or squats, kneels, bends over, lies or crawls, is in the air, each with its seconds), `moves` (metres ahead and to the left as the body sees it at the start, how far it turned, the height of the hips), `hands` (how high each goes and when), `feetStand` (which foot stands where and from when to when), `guessedBones` and `missing` (fingers, toes). `cameIn.text` has the same in a few sentences. Compare it with what you wanted before you go on.

With a nonzero `groundOffsetMetres`, `cameIn` reports the offset and the delivered `lowestSoleMetres`. Hip, hand and foot heights include the offset. Contact and movement labels use the estimated floor.

## Whose work it is

Many recordings may be used only with a credit. Write it once, and the engine carries it along:

```json
{
  "source": "inbox/walk.bvh",
  "credits": [{"author": "A. Walker", "title": "Walk 7", "license": "CC BY 4.0", "url": "https://example.org/walks"}]
}
```

Or put one such object or a list beside the file as `inbox/walk.bvh.credits.json`. This works for every file in `inbox`, including films. Reuse `readings.npz` after a cancelled or failed fit to keep the film credits. A long or multiline glTF notice travels verbatim in `copyright`. The filename supplies no title. Ambiguous credits stay separate. Jobs reject combined lists over 128 entries or 256 KiB.

From there on every edit, loop, blend, scene and export has it: in `result.credits` and `rlink.credits`, each work once and with what was changed, in a `CREDITS.txt` beside the results, beside a film and beside an asset that was written into a project, and in `asset.copyright` of a GLB. Pass that file on with the motion. An FBX, a BVH or a Blender file has no place for it, so keep `CREDITS.txt` with those, and name the credits again when such a file comes back. The engine writes down what it is told and does not check a licence. Without credits nothing is added.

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

## GLB for Godot, Unity and three.js

`motion.glb` is a binary glTF 2.0 file. The engine writes it by itself, without Blender, in about half a second for 900 frames. It then computes the joints once more the way a player does and compares them with the master. The largest difference is `result.glb.maxPositionErrorMetres`.

- New motion: pass `"glb": true` to `motion_keyframe`, `motion_compose`, `motion_loop` or `motion_asset_import`.
- An existing master: `kimodo_convert` with `{"source":"jobs/<id>/motion.npz","to":"glb"}`. It is exported as it is, nothing is computed again. `others` takes up to 7 more motions, each a character of its own in the same scene. SMPL-X 22, SOMA 30 and 77 and G1 34 are supported, up to 9600 frames.
- A set of moves in one file: add `clipName` and `clips`, e.g. `{"source":"jobs/<a>/motion.npz","to":"glb","clipName":"idle","clips":[{"source":"jobs/<b>/motion.npz","name":"walk"},{"source":"jobs/<c>/motion.npz","name":"jump"}]}`. One character, and every motion is an animation with its own name, up to 24. Such a file holds the character alone, without objects.
- Contents: the full skeleton (SOMA 77 with all fingers), a skinned figure that the engine builds itself, the animation at 30 fps, and the objects and standing boxes of the job. A `motion_follow` result also brings one camera per shot. The figure is not a scanned body. It is there to look at the motion. If a `chains.json` lies beside the master (hair, capes, ropes, frame by frame), it comes along as bones with a skin of their own, one bone per piece under the joint that carries it.
- Coordinates: metres, Y up, the person faces +Z with the left hand at +X. The bind pose is a T-pose and the joints have no rotation of their own, so a rotation in the file is the rotation of the master. Horizontal travel and the heading of the body are on the bone `Root` on the floor, ready for root motion in an engine. Height and the sway of every step stay on `Hips`. A job with `characterScale` is exported in the real size of that character, matching its objects.
- The clip name of a loop ends in `-loop`, so Godot sets it to loop on import. Godot's default animation optimizer adds an error of about 2 mm. Turn Optimizer off in the import settings when every frame has to match.

### Into Unity (never tested)

These steps follow from the file format and from the bone names of Unity. Nobody has run them in Unity. Start with a short motion and check feet, hands and root travel.

glTFast imports it as a Generic animation. Choose `Root` as the root node. To put it on a Humanoid character of your own, take `source.fbx` from `blender=true` instead: set Rig to Humanoid and check the table below in Configure. In these names `LeftLeg` is the thigh and `LeftShin` the lower leg, which automatic mapping easily gets wrong.

| Unity Humanoid | Joint of this engine |
|---|---|
| Hips, Spine, Chest, UpperChest | Hips, Spine1, Spine2, Chest |
| Neck, Head, Jaw, LeftEye | Neck1, Head, Jaw, LeftEye |
| LeftShoulder, LeftUpperArm, LeftLowerArm, LeftHand | LeftShoulder, LeftArm, LeftForeArm, LeftHand |
| LeftUpperLeg, LeftLowerLeg, LeftFoot, LeftToes | LeftLeg, LeftShin, LeftFoot, LeftToeBase |
| Left Index Proximal, Intermediate, Distal | LeftHandIndex2, LeftHandIndex3, LeftHandIndex4 |
| Left Thumb Proximal, Intermediate, Distal | LeftHandThumb1, LeftHandThumb2, LeftHandThumb3 |

The right side is the same, and the middle, ring and little finger (`Little` is `Pinky` here) follow the index finger. The complete table is in the GLB under `extras.characters[].humanoid`: the keys of `unity` are the names of `HumanTrait.BoneName`, those of `godot` the names of `SkeletonProfileHumanoid`.

Checked by opening files in Blender 4.5, Godot 4.7, three.js and the importer of this engine. Not tested in Unity or Windows 3D Viewer, so look at feet, hands and root travel in the target project. The GLB holds the skeleton and the figure of the engine. It does not go onto your own character by itself. For that see [EDITORS_EN.md](EDITORS_EN.md): Godot recognises bones by shape, Unreal takes only a mesh compatible with Manny or Quinn. Developers can run `verify_motion_glb.py motion.glb motion.npz` for a check with Blender.

## Playing at once: view.json

Next to every master there is now a `view.json` (type `motion.view`, role `view`) in the format `ruyi.motion.view.v1`. The workbench plays it at once with a camera that can be turned, without waiting for a Blender render. It holds joint positions, foot contacts, objects, cameras, and marks for key poses, warnings, seams, take-off and landing. One file stays below 8 MiB. A take that is too long is thinned, and `step` and `notes` say so. If it cannot be written, the job is delivered as usual without it.

For older jobs and motions in `inbox`, pass `"viewOnly": true` to `kimodo_review`. It renders no film and takes a few seconds. With `others` several people can be seen together.

## Fix mapping and scale

- `mapping` is keyed by role; values use the original full bone names from the inspection results and keep the namespace. Example: `{"hips":"mixamorig:Hips","leftlowerarm":"mixamorig:LeftForeArm","neck2":null}`. Optional roles are disabled with null. If bones are missing, mappings are duplicated, or parent-child relationships conflict, fix the mapping first. When inferring only from shape, verify left/right and facing carefully.
- Required roles are `hips`, `head`, and the `left` / `right` forms of `upperarm`, `lowerarm`, `hand`, `upperleg`, `lowerleg`, `foot`. You can add `spine`, `spine2`, `chest`, `neck`, `neck2` for the torso, and `shoulder`, `toes` for the limbs. Finger roles include `leftindexproximal`; see `mapping` and `unmapped` for the full list.
- `facing` is inferred by default from the left or right hip or shoulder in the rest pose. Use X, -X, Y, -Y to specify forward in the right-handed Z-up coordinate system after reading. On import, use the rest pose to eliminate local bone-axis differences, align limb directions, and rebuild from target bone lengths. Unknown fingers use a relaxed hand shape. Twist helper bones and controllers are not preserved individually.
- `scale` defaults to 1 for UE sampling and to the ratio of target to source leg length for other formats. Set it to 1 to preserve original distances in meters. Horizontal position is zeroed on the first frame; `travel` keeps later translation, and `inPlace` removes all horizontal displacement of the main motion while keeping turns and vertical movement. If you only want UE export to play in place, keep travel on import and set UE export separately with `motion_compose.rootMotion`. For the final master, enable `blender=true` when writing back to Blender, and `unreal=true` when writing back to UE. Enable both when both targets are needed. `travel` in the result says how far apart the first and the last place are. A clip that walks on the spot gets a warning with the speed at which the floor runs back under the feet: the game or the scene has to move the character that fast. Do not join it with a clip that travels.
- The floor is the lowest place where a foot stands in the selected clip. For a fully airborne clip or one with height differences, use `groundOffsetMetres` to raise or lower the whole clip in target space. Contacts are estimated from motion; original project events are not transferred.

## File and timing conventions

The input limit is 128 MiB. Separate glTF may explicitly declare at most 16 binary buffers, counted toward the same limit. Each skeleton has at most 512 bones; a sampled clip has at most 9600 frames and 1,000,000 joint samples. The reader outputs 1–240 fps. Crop by source frames within the clip, zero-based, with endFrame excluded. Output keeps every 30 Hz sample point between the start and the last key and must produce 3–3600 frames. Importing 29 consecutive keys at 60 Hz gives 15 frames. The first UE extraction uses original sequence keys; the second extraction is counted on the already sampled file.

The `ruyi.asset.v1` exchange file uses UTF-8 JSON. `names` is an array of bone names; `parents` is the parent index array, with -1 for the root. `rest` is each joint's rest transform, and each frame in `frames` uses the same order. Transforms are absolute-space [x,y,z,qx,qy,qz,qw]; positions are in meters, the system is right-handed Z-up, and quaternions are unit rotations. `fps` is the sampling rate. `meta` records source and sampling settings; `warnings` contains notices. The source only represents what the file itself states; trustworthiness still requires verifying the original materials. Integrate only trusted projects; do not distribute unlicensed content.
