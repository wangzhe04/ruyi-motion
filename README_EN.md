# Ruyi Motion Engine

[中文](README.md) · **English**

Make character animation on your own Windows PC. An agent can set key poses the way an animator does, or generate a motion from one sentence. The engine works out footsteps, grips, props and balance, checks what is wrong, and delivers to Unreal, Godot and Blender.

It is an optional component of [Ruyi Workbench](https://github.com/wangzhe04/ruyi-workbench-oss) and offers its tools over standard MCP, so other MCP clients can use it too. All motion is computed on your machine. Once it is set up, it runs offline.

## What it does

- **Motion from key poses**: write a few poses and the engine fills in the rest. It places steps by itself, or takes exactly the number of steps you ask for. Stairs, sitting down, standing up, two-handed holds and changing hands are supported.
- **Cars, doors, chairs**: name the places of a car or door instead of typing coordinates. The hand drives the door, and one performance can be fitted to many cars at once.
- **Several performers**: shaking hands, passing things, fighting, helping, carrying together. 2 to 6 people are solved together, and whoever is hit reacts.
- **Performance**: breath and weight, styles such as tired or proud, hits on the beat, gestures while speaking, eyes and mouth. Hair and capes swing along.
- **Motion from one sentence**: runs the Kimodo models locally, makes several candidates at once and drops the ones that fail the checks.
- **Props follow the hand**: swords, guns, crates and tools keep their grip. Bags, buckets and lanterns hang naturally.
- **Edit and join**: change one hand or one stretch of time and leave the rest as it was. Join clips, change their speed, or make a loop.
- **Checks and review**: reports foot sliding, body parts passing through each other, joints turned too far and lost balance, and gives you a contact sheet and a preview film.
- **Delivery and read-back**: imports into Unreal, Godot and Blender, then reads the result back and compares it. What each program needs: Unreal needs a mesh that is compatible with Manny or Quinn. Godot can use a character of your own, and recognises its bones by shape when their names say nothing. Blender gets the skeleton of the engine itself. Unity was never tested.
- **GLB export**: writes `motion.glb` in under a second, with skeleton, skinned figure, animation and the objects of the scene. A whole set of moves fits into one file. Use it in Godot, three.js or Blender. Unity reads GLB too, but that was never tested.
- **Reuse existing animations** from binary FBX, Blender Actions and NLA, GLB, glTF, BVH or locally granted UE Animation Sequences. Inspect the rig and takes with `motion_asset_inspect`, then use `motion_asset_import` to retarget to SOMA 77. See [reusing existing animation](kimodo/ASSETS_EN.md).
- **Local video as reference**: an optional component turns a video of one person into an editable motion reference.

`motion_guide` comes with 93 recipes for combat, daily life, carrying, terrain and more. `motion_plan` points out missing key poses before any work starts.

## Install

1. Download the Windows x64 package from [Releases](https://github.com/wangzhe04/ruyi-motion/releases) and extract all of it to a short path, such as `D:\RM`.
2. Double-click `Install.cmd`. The first setup downloads about 32 GB. Keep 60 GB free. If an older version is installed, double-click `Unregister.cmd` in its folder first. It deletes nothing.
3. Restart Ruyi Workbench and enable Ruyi Motion Engine.

**Installation without models**: if you only make motion from key poses, fit it, review it and export it, run `Install-Light.cmd` (for a PC without a network run `Prepare.cmd light` first). It downloads about 1 GB, takes about 2 GB and needs no graphics card. Motion from a sentence, scores against a sentence (`kimodo_score`), the timeline editor, reading videos and `motion_build` of the workbench are missing (`kimodo_review` shows NPZ files and motion.json), everything else is the same. To add them later, run `Install.cmd` in the same folder.

To install on a PC without internet access, run `Prepare.cmd` on a connected PC, copy the `RuyiMotion` folder over, and double-click `Register.cmd`. See the [installation guide](kimodo/public/README_EN.md) for all steps.

| | Recommended |
|---|---|
| System | Windows 10 or 11, 64-bit |
| Memory | 32 GB |
| Graphics | NVIDIA card with CUDA 12.8 support. Motion made only from key poses needs no GPU inference |

## Try it

Say this in Ruyi Workbench:

- "Make a motion: walk five steps carrying a bucket, put it down, stand up straight. Show me a picture from the side."
- "Join these two motions and check the feet at the seam."
- "Import the second one into my Unreal project and check it afterwards."

Passing the checks does not mean it looks good. Watch the result yourself.

## Folders

| Folder | Content |
|---|---|
| [kimodo/](kimodo/README_EN.md) | Motion Engine: MCP server, generation, quality checks, delivery to editors. [features](kimodo/MOTION_2_EN.md), [editors](kimodo/EDITORS_EN.md), [building](kimodo/BUILD_EN.md) |
| [motion-reference/](motion-reference/README_EN.md) | Optional video reference and Blender project component (Apache-2.0) |
| [hyperlink/](hyperlink/README_EN.md) | Build scripts for the HyperLink bundle (workbench + Motion + ASR) |
| [acceptance/](acceptance/README_EN.md) | Acceptance bench: lets an agent make motions in isolation, imports them into Godot and UE, and films the result |
| [docs/](docs/10-ruyi-hyperlink_EN.md) | The HyperLink protocol and the local GPU queue protocol (Apache-2.0) |

## How it connects to the workbench

The two meet at the component registration (`%USERPROFILE%\.ruyi-toolbox\components\*.json`) and the MCP protocol. See [component registration](https://github.com/wangzhe04/ruyi-toolbox/blob/main/docs/00-component-registry_EN.md) in ruyi-toolbox. The `.ruyi-toolbox` path is kept so that installed workbenches keep working.

## Development and tests

Run this in `kimodo/` with a Python 3.11 that has the dependencies. The tests use a fake backend and need neither models nor a GPU:

```powershell
python -B -X utf8 run_tests.py all
```

## License

From 2.0 on, the engine uses the **Business Source License 1.1**. Personal use, education, non-commercial research, evaluation and prototyping are free. Using it in the production of a commercial product, or offering it as a service, needs a commercial license. Each version becomes Apache-2.0 four years after its release. Some files are Apache-2.0 already, see [LICENSING.md](LICENSING.md).

Models and third-party libraries keep their own licenses, see [NOTICE](kimodo/NOTICE_EN.md). The package contains no model weights. Version 1.x was released under Apache-2.0 in [ruyi-toolbox](https://github.com/wangzhe04/ruyi-toolbox), and that license stays valid.
