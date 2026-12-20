# Ruyi Motion 2.0 Character Review

[中文](README.md) · **English**

Import `project.godot` in this directory with Godot 4.5.1 or 4.7.2, and run the main scene. The project uses the Mobile renderer. No network, model weights, Python, original motion files, or project access grant are required. The machine must have a system font that can display Chinese.

## Viewing motion

- Space pauses and resumes playback. Use the Left and Right arrow keys to step frame by frame, and Home to jump back to the start.
- Click or drag the bottom timeline to seek to a frame. A short orange line marks the range of an overlapping blend.
- Hold the right mouse button and drag left or right to orbit the character. The D key toggles the information layer, support markers and trails.
- When character diagnostics are present, press Q to toggle the right panel. The data belongs to the current named action, and peak frames are counted from frame 0 of each action. The panel does not treat sequence blends as part of the original action.
- Speed is taken from the horizontal motion of the character's hips. The cyan line records the ground projection of the hip trajectory over the last approximately 4 seconds.
- Cyan and orange rings indicate that the left and right foot may be in support, respectively. The criteria are an ankle height above the ground below 0.185 m and a horizontal speed below 0.48 m/s. It only assists review and cannot represent the result of sole collision.

## Files and reuse

`Walker.tscn` is an original skinned mechanical character. `Actions.tscn` references this character, and its internal `RuyiMotionPlayer` stores each named action and the auto-playing `RuyiSequence`. For standalone reuse, keep these two files in the project root, or adjust the references through Godot's FileSystem panel. Motion displacement drives the hip bone. When connecting to a physics controller, the project should decide how to apply root displacement. When the review scene returns to the start, it resets the position of the whole segment and the camera.

`review.json` provides the SHA-256 of the source file, sampled frames for each action, target skeleton read-back error, total segment frame count and blend peaks. Frame numbers start at 0, at 30 fps, and the end frame is not included in the overlap interval. Read-back error compares an independently computed target skeleton pose with the Godot native playback result. It does not measure the artistic quality of the motion.

On import, uniformly calibrate the height of each clip. The review scene moves the stage datum as a whole only once and preserves the character's native animation. Support height evidence is based on the source motion's contact channels, while the on-screen rings are based on the target ankle motion, so the two may differ.

If `review.json` contains `clips[].targetRig.comparison`, the panel shows the position deviation of the wrists and ankles relative to their respective hip joints. The source motion has been scaled to the target leg length and aligned in orientation. P95 is the 95th percentile. Foot drift is the maximum horizontal offset, within a sustained contact interval given by the source labels, relative to the start of that interval. The source and target each take their own peak, and the peak frame points to the target joint. Height deviation is based on the resting-pose height of the target ankle or toe. For in-place actions or when no usable sustained support exists, horizontal drift remains empty. Body proportions, motion estimation and contact labels all affect the readings.
