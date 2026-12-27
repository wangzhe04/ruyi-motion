# Ruyi Motion Engine 2.3.2

[中文](README.md) · **English**

[Operation and Acceptance Guide](MOTION_2_EN.md) covers topping up samples based on the qualified count, partial body redo, motion diagnosis, loops, and explicit repair. [Editor Guide](EDITORS_EN.md) explains granting access, resuming from a breakpoint, and continuous playback of skinned characters in Godot.

Register through the Toolbox in Ruyi Workbench to connect; MCP selection is per session. Generation and review are local tasks. The editor, command line, and MCP share one set of models. The workbench, the agent's chat model, and the GPU driver are provided by the target machine. The Llama 3 in this package is used for motion text encoding and cannot replace the workbench's chat service.

For existing animations, consult `kimodo_info.rlink.agent.routes` and request `motion_guide` topics `engine`, `assets` and `delivery`. Read a granted UE Animation Sequence with `motion_asset_ue`. For binary FBX, Blender, GLB, glTF, BVH or a sampled UE clip, run `motion_asset_inspect`, then `motion_asset_import`. See [reusing existing animation](ASSETS_EN.md).

## Installation

You need Windows 10 or 11 (64 bit) and a processor with AVX. 32 GB of memory are recommended. For motion from a sentence, an NVIDIA card that supports CUDA 12.8 is recommended. Motion from key poses needs no graphics card.

1. Download `RuyiMotionEngine-<version>-Windows-x64.zip` from the [releases page](https://github.com/wangzhe04/ruyi-motion/releases) and extract all of it to a short path, such as `D:\RM`. The path may only have English letters, digits and spaces. Previews and reviews cannot open their files otherwise, and the program asks you to move the folder first.
2. For this computer, run `Install.cmd`. The first setup downloads about 32 GB, so keep 60 GB free. If it is interrupted, run it again and it goes on. If an older version is installed, run `Unregister.cmd` in its folder first; it deletes nothing. For a computer without a network, run `Prepare.cmd` on a connected one, copy the whole `RuyiMotion` folder over, and run `Register.cmd` in it.
   **Installation without models**: if you only make motion from key poses, fit it, review it and export it, run `Install-Light.cmd` (for a PC without a network run `Prepare.cmd light` first). It downloads about 1 GB, takes about 2 GB and needs no graphics card. Motion from a sentence, scores against a sentence (`kimodo_score`), the timeline editor, reading videos and `motion_build` of the workbench are missing (`kimodo_review` shows NPZ files and motion.json), everything else is the same. To add them later, run `Install.cmd` in the same folder.
3. Restart Ruyi Workbench and confirm in the extension components that Ruyi Motion Engine is enabled. If the session restricts MCP, select toolbox-kimodo. If the workbench is not installed, you can still use Editor.cmd and the manual commands below.
4. You can say directly to the agent: "Use Kimodo to generate two candidates: first walk forward for two seconds, then stop and wave for two seconds. Sort by text match, make the more suitable motion into a Blender project and a comparison video, and give me the full file paths." Let the agent write the motion as short sentences that keep left and right, speed and duration.

The [installation guide](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/public/README_EN.md) has the login for SMPL-X, upgrades and help with problems. The public package holds no model weights. A prepared `RuyiMotion` folder holds models and libraries of several owners and must not be passed on, see [NOTICE_EN.md](NOTICE_EN.md).

By default, LLM2Vec runs on CPU and the diffusion model runs on GPU. Without CUDA, it tries CPU; speed and memory requirements may be higher. With sufficient VRAM, set the environment variable RUYI_KIMODO_ENCODER to cuda and restart. On a machine with 32 GB RAM, use the timeline and agent generation separately; close the editor after completion. Model processes exit per task.

Generation, scoring, and the built-in editor share the current user's GPU queue with ASR 0.2.0. Use `kimodo_info.compute` to view the occupant role and queue status; `kimodo_status` results include the actual device, wait time, and pre-load VRAM estimate. You can pass `device` as `auto`, `cpu`, or `cuda` in `kimodo_generate` or `kimodo_score`. By default, 512 MiB is reserved; if VRAM is insufficient, optional GPU text encoding is switched to CPU first. If it is still insufficient, it stops before loading; free VRAM or explicitly use CPU. The built-in editor holds the GPU until it is closed. Existing jobs can be canceled cooperatively with `kimodo_cancel`. Manually running the upstream CLI and external programs does not participate in the queue.

## Full-Skeleton Joining, Blender, and Unreal Engine

Say directly to the agent: "Use motion_compose to join the two raw motions I selected, with a 12-frame overlap, keep the root motion, and give me a full-skeleton Blender project and UE5 import files." First use kimodo_info to confirm the studio directory. Put external inputs in studio/inbox, or use jobs/<id>/01/motion.npz returned by kimodo_generate directly. Joining occurs between motion files; there is no need to rerun the generative model.

```json
{
  "clips": [
    {"source": "inbox/walk.npz", "startFrame": 0, "endFrame": 60},
    {"source": "inbox/turn.npz", "startFrame": 5, "endFrame": 65, "blendFrames": 12}
  ],
  "alignHeading": true,
  "stabilizeFeet": true,
  "rootMotion": "travel",
  "unreal": true,
  "blender": true
}
```

- A single clip is exported directly; up to 24 clips. Frame numbers start from zero; endFrame is exclusive. NPZ defaults to 30 fps and can be overridden with sourceFps. Crop by source frames first, then resample to 30 fps. After joining, the maximum is 3600 frames. The example outputs 108 frames. blendFrames can be set globally or overridden by the later clip; it must be 3–120 frames and shorter than both adjacent clips. The two transitions of the same clip must not overlap. The default is half the segment length, no more than 12 frames. The first and last clips need at least 4 frames; a middle clip must accommodate two transitions of at least 3 frames each, at least 6 frames.
- Automatically align horizontal position and heading, and blend per-joint rotations with continuous axis-angle interpolation equivalent to quaternions. If both clips travel near the seam, they are aligned by the direction of travel, otherwise by the hips. `seams[].headingDeltaDegrees` is the angle a clip was turned by; above 5 degrees, `warnings` mentions it. alignHeading can be disabled to preserve the original heading. stabilizeFeet applies limited root trajectory corrections to feet that may be planted near the seam; you still need to check for foot sliding, ground penetration, and different contact phases. The original input is not rewritten.
- All joints are retained for the same skeleton. When blending human skeletons, unify to SOMA 77: SOMA 30 keeps same-name joints; SMPL-X 22 corrects limb direction; no scaling by target bone length. SMPL-X 22 and SOMA 30 cannot restore nonexistent finger detail. G1 34 can only be joined with G1; UE is skipped by default. First convert BVH, AMASS, and G1 CSV to Kimodo NPZ with kimodo_convert. For video, first use kimodo_review to extract motion.json, then use it as clip input; a 15-point trajectory can only estimate body pose and cannot recover real fingers and axial twist.
- motion.npz stores skeleton rotations, positions, contacts, and heading, and can be joined again. edit.json records source, crop, and seam data. full.blend and source.fbx are the full source skeleton with animation and do not contain a character mesh. When reading the FBX back in Blender, set Animation Offset to 0. The existing kimodo_review still generates a 15-point proxy comparison video for quick review.
- `glb=true` also writes `motion.glb`: skeleton, skinned figure, animation and the objects of the scene, in under a second, for Godot, three.js or Blender (never tested in Unity). The `view.json` next to a master lets the workbench play it at once. Contents and coordinates of both are in [ASSETS_EN.md](ASSETS_EN.md).

### UE 5.5 / 5.9 Import

1. Enable the Python Editor Script Plugin and Editor Scripting Utilities in the project and restart. Prepare the project's own UE5 Manny- or Quinn-compatible Skeletal Mesh. The installation package does not include Epic character assets.

2. Keep Import_Ruyi.py and motion.ue.json for the same task adjacent. In the Content Browser, select a Skeletal Mesh and run the Import_Ruyi.py you just generated via the editor's Execute Python Script. Run only trusted scripts. The script creates a new Animation Sequence from the selected mesh's reference pose and saves it in /Game/RuyiMotion without overwriting existing assets. Do not force-bind source.fbx to an existing Manny skeleton.

3. The rootMotion parameter affects only UE. travel writes horizontal displacement and relative heading to root and enables Root Motion; inPlace removes horizontal displacement and keeps body turning; pelvis leaves movement on the pelvis. On frames where a hand touches, holds something, or rests on the character's own body, the arms are re-solved according to this character's proportions so the palms land in their original positions; see Section 4 of [EDITORS.md](EDITORS_EN.md). Hand and foot IK follow the corresponding joints; some twist bones distribute rotation by position along the bone length. A complete SOMA input can map fingers and metacarpals. Detail bones that are not provided use the target reference pose. Custom controllers, facial expressions, and MetaHuman-specific skeletons are not adapted.

## Calling Conventions for the Agent

### Ruyi HyperLink v1

The original eight MCP tools, relative paths, component registration, and JSON text responses remain compatible. When negotiated to MCP 2025-06-18 or 2025-11-25, a successful call also returns `structuredContent`. Use `schema=ruyi.hyperlink.v1`, `profile=motion`, and `capabilities` in `kimodo_info.rlink` to determine available functionality. Older engines or older jobs may lack this field.

Add `motion_editor_inspect` and `motion_editor_import`. In locally authorized UE5, Godot 4, and Blender projects, you can create new motion assets and verify the pose after reading back in an independent process. [Project authorization, import, and acceptance](EDITORS_EN.md) covers offline commands and applicability.

When submitting generation, conversion, scoring, review, or joining, you can pass the following two optional parameters.

- `idempotencyKey` is a unique random 32-character lowercase hexadecimal string for each new operation. After a network or process interruption, keep this key when retrying the same request; never reuse it after changing parameters. The job ID is the first 32 characters of the SHA-256 hexadecimal digest of the UTF-8 `ruyi.hyperlink.v1/motion/` concatenated with the key. As long as the corresponding job directory still exists, a duplicate submission only reads the original task status. If the original submission status is unknown, check the directory before deciding the next step. Ordinary old requests still use a random job ID.
- `expectedSources` is an object keyed by the file paths actually referenced in this request, with lowercase hexadecimal SHA-256 digests as values. You can bind all or some sources. After queuing, the worker process verifies the private copy of the inputs again to prevent edits to the wrong version. When you need to preserve the total motion duration, you can also specify `expectedFrames` in `motion_compose`; if the frame count after blending does not match, it stops.

The `done` status of a new task includes `rlink`. Within it, `sources` lists the sources, `sourceHashes` records the actual input digests, and `artifacts` corresponds one-to-one with `files`. Each item contains type, role, path, size, and content digest. On re-check, if an output is replaced or missing, the interface returns `motion.artifact_changed`. Save the modified version separately. Multiple generated candidates are distinguished by `candidate`; automatic review applies only to the first one. Prefer editing `motion.clip` and also check `fidelity`. Versions containing estimated trajectories are marked `contains_estimated_pose`; cross-skeleton retargeting is marked `retargeted`; external or unknown sources are `untracked`. A review agent cannot serve as evidence of finger fidelity.

The `timeline.ranges` of a join task gives source ranges and 30 fps output ranges; frame numbers start at zero and the right end is exclusive. Overlapping regions retain both sources. The `peakPair` in `seams` is the pair of adjacent frames with the maximum root displacement in the overlap. `contactPairs` counts the number of pairs of adjacent frames where at least one foot channel has continuous contact; `maxContactStepMetres` measures horizontal displacement only on those channels and is null when the evidence is empty. Contact labels depend on velocity and cannot be used to determine that there is no foot sliding. `checks` keeps foot sliding as pending verification, and generating a UE package does not automatically claim acceptance in the target project.

Each new job writes the checksums of the results and manifest to a separate `delivery.json` before entering `done`. Keep the complete job directory when moving or backing up. Checksums can detect accidental modifications. Anyone with write permission to the directory can also rewrite the checksums, so this provides no authentication and cannot replace the trust check for import scripts.

### Other MCP programs, and the short list of tools

The Ruyi workbench registers and starts the engine by itself. In any other program that speaks MCP, add this to its settings:

```json
{"mcpServers": {"ruyi-motion": {"command": "D:\\RM\\RuyiMotion\\runtime\\python.exe", "args": ["-I", "-X", "utf8", "D:\\RM\\RuyiMotion\\plugin.py", "serve", "--short"]}}}
```

Use the paths of your own installation. `--short` is an option: the usual list holds the whole contract of every field, about 162,000 characters, and a program that does not load tools on demand carries it through the entire conversation. The short list has about 76,000: names, types and one line for each field (the common `priority`, `idempotencyKey` and `expectedSources` only have their type where they are optional), and one more tool, `motion_contract`, that returns the whole contract when it is needed. If a field is refused, the answer says which part to read. Tools, fields, requests and results are the same. Repeated trials that show a model to be as reliable with it are still missing, so it is not the default. The environment variable `RUYI_MOTION_TOOLS=short` does the same. The Ruyi workbench needs no setting. It opens one tool at a time and cuts a contract that is longer than 6,000 characters, so it always gets a list written for it: 25 tools, none longer than that, about 68,000 characters, and `motion_guide` with `contract` returns the whole contract. `--full` or `RUYI_MOTION_TOOLS=full` gives every program the detailed list that is usual elsewhere.

### Basic invocation

First call `kimodo_info` to get the working directory, available models, job history, and input files. Put external assets in the inbox of that directory. MCP parameters accept only relative paths based on this directory, using forward slashes. Each operation writes to a separate jobs/<id>. Arbitrary commands, paths outside the workspace, or specified output overwrites are not accepted. To work with the workbench's file tools, select studio as the workspace.

| Tool | Usage |
|---|---|
| motion_compose | Join or export full-skeleton motion. Pass a clips array and use kimodo_status to wait for the job to complete. |
| motion_keyframe | Create full-skeleton motion from key poses, contacts, and moving objects, using CPU only. Suitable for motions that text generation gets wrong; for an example, see "Create motion from key poses" in MOTION_2.md. |
| motion_scene | Put 2 to 6 performers into one scene: handshakes, passing things, fights, helping, carrying together. A contact takes one line, everybody gets an own master, CPU only. For examples, see "Several performers in one scene" in MOTION_2.md. |
| motion_perform | Give a finished motion a style (tired, heavy, proud, nervous, exaggerated), breath and weight shifts, hits on the beat of the music, and loose parts such as hair, a cape, or a tail. Feet, seats, and hand contacts keep their places. CPU only. For examples, see "Performance: beats, speech, style, and loose parts" in MOTION_2_EN.md. |
| motion_listen | Read the tempo, every beat, accents, and pauses of a WAV, and with a word list how strongly each word is stressed. CPU only. |
| motion_fit | Take a finished key-pose performance to other cars, doors or chairs, up to 12 at once. Contacts land on the new places, doors and timing follow, what touches or is out of reach is repaired, and every take says what was changed or why it cannot work. CPU only. |
| motion_follow | Recreate the motion of a single-person video: name the video in `inbox` as `source`. Supports cut points, CPU only. Output a full-skeleton master, per-frame camera shots, and a named report; for an example, see "Recreate motion from video" in MOTION_2.md. |
| kimodo_generate | Generate one or more segments. Supports multiple candidates, seeds, denoising steps, blend frames, starting orientation, independent text and constraint guidance, foot-sliding correction, and standard T-pose BVH. G1 follows the official default of disabling post-processing. With the SOMA models feet that stand slide less (`feet`, on by default), and a hand, a foot or the pelvis of one frame can be moved and the motion around it made again (`edit`): see "Generated motions" in MOTION_2_EN.md. |
| kimodo_status | Pass id and optional wait (0–15 seconds) until done, failed, or cancelled. Result files are relative to the working directory; for failure details, see log.txt in the job. |
| kimodo_cancel | Request cancellation and wait for the current loading, inference step, or rendering subprocess to finish. Files already written are kept. |
| kimodo_score | Pass text and motions (array of SOMA NPZ paths). Returns cosine similarity in descending order using TMR to assist filtering; does not represent motion quality. |
| kimodo_convert | Pass source and to to convert bidirectionally between kimodo NPZ and soma-bvh, g1-csv, and amass on the same skeleton. Supports frame rate, up/down axis, MuJoCo zero pose, and standard T pose. `to=glb` exports any master as it is to `motion.glb` for Godot and three.js (never tested in Unity), see [ASSETS_EN.md](ASSETS_EN.md). |
| kimodo_review | For a motion with things in it pass views or problems and get still pictures views.png and problems.png within some tens of seconds: real skin, solid things, clipping in red. Without them it makes a film: pass source, which can be video, NPZ, or motion.json. You can specify start seconds, duration, frame rate, skeleton scale, and fitting iterations. Maximum 240 frames; video and JSON follow the single-person pose limits of motion-reference (JSON input maximum 3600 frames), and Kimodo NPZ source maximum 9600 frames. `viewOnly=true` renders no film and only writes `view.json` for the player of the workbench. |

Generation example, 30 fps, units in meters, Y up. You can pass an array of official constraint objects in constraints, or use constraintFile to reference JSON exported from the timeline. Filling in coordinates every frame consecutively is a dense path. Single segment 1–10 seconds, preferred 2–10 seconds. For guidance, regular takes one weight; separated takes two weights for text and constraints; nocfg takes none.

```json
{
  "model": "Kimodo-SOMA-RP-v1.2",
  "segments": [{"text":"A person walks forward.","seconds":2},{"text":"The person stops and waves.","seconds":2}],
  "constraints": [{"type":"root2d","frame_indices":[0,59,119],"smooth_root_2d":[[0,0],[0,2],[0,2]]}],
  "samples": 2, "seed": 42, "steps": 100, "guidance": "separated", "weights": [2,2], "review": true
}
```

You can add `"pins": [{"source":"jobs/<id>/01/motion.npz","type":"fullbody","frames":[0,59],"targetFrames":[0,119]}]` for keyframe interpolation. type can also be left-hand, right-hand, left-foot, or right-foot. For arbitrary combinations, use the official end-effector structure and joint_names in constraints. Constraint frames start at zero. What is saved is the model-estimated pose and position; check contact and foot sliding. Constraints may run over several segments: where a segment ends without a key, the engine adds one on its last frame from the keys around it and lists it in `result.boundaryKeys`. For body, hand and foot constraints it does not when the next key is more than two seconds away, and the text decides the way there. If the root moves more than 0.3 m in one frame, `result.warnings` says that the character teleports. Do not use such a clip as it is.

Each candidate directory contains motion.npz, meta.json, and constraints.json; SOMA also has a BVH; G1 has a MuJoCo qpos CSV; SMPL-X has an AMASS NPZ. review generates animation.blend, review.mp4, motion.json, and report.json for the first 8 seconds of the first sample. For other samples or time ranges, call kimodo_review separately. For character rigging details, see the motion-reference documentation in the repository; blender_import.py is also bundled.

## Ruyi Workspace and Reuse

After you set studio under the installation directory as the current workspace, the four review files are saved in motions/<id>, which exactly matches the default search directory of Ruyi's native motion_search. When using a workbench that supports motion tools, the agent can use motion_search to search by description, then use motion_build to read the matching motion.json and write it to a new workspace directory. The workbench's own read/write authorization, change log, and privacy checks apply to native tools. Files output directly by MCP are managed only under the plugin directory.

## Timeline and Maintenance

Double-click Editor.cmd. After startup, the browser opens the timeline, usually at http://127.0.0.1:7860/ . If another program has that port it takes the next free one, and the window shows the address. The first start loads the models and takes some minutes. Keep the console open. Press Ctrl+C when done. In Examples, load completed tasks matching the current model. Refresh the page to reread the list. Edit poses, hands and feet, root trajectory and multi-segment prompts, then generate and export. If no separately licensed human mesh is provided, SMPL-X displays the skeleton. Users with an existing license can place the hair-bun-removed SMPLX_NEUTRAL.npz at runtime/Lib/site-packages/kimodo/assets/skeletons/smplx22/ and reopen.

- Check.cmd runs an offline self-check. Component registration is located at %USERPROFILE%\.ruyi-toolbox\components or the location specified by RUYI_TOOLBOX_HOME. The program retains existing independent motion-reference registrations.
- Unregister.cmd removes only the registration for this copy. Projects and models remain unchanged. Unregister before moving. After moving, run Register.cmd. If installation fails, check the path, disk, drivers and error messages. If extraction is already complete, fix it and run Register.cmd.
- The native CLI can be invoked in RuyiMotion with `runtime\python.exe -I -X utf8 plugin.py cli generate --help`. You can also substitute motion_convert, run_text_encoder_server or the five script names in the benchmark directory (without .py). Evaluation steps are in docs/source/benchmark. Datasets must be prepared under a separate license. The Agent's local scoring does not require an evaluation set.
- This toolset generates kinematic animation. No real-device control validation has been done. Generated content may have clipping, collisions, foot sliding and motion deviations.

Builders, see BUILD.md in the repository.
