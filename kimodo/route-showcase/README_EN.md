# Ruyi Motion 2.0 frame-by-frame route audition

[中文](README.md) · **English**

In Godot 4.5.1 or 4.7.2, import `project.godot` in this directory and run the main scene. The local machine needs a Chinese font. Two original skinned characters play back the existing animations in sync. No diffusion model, editor plugin or network connection is required.

## How to compare

- Press Space to pause or play, the left and right arrow keys to step frame by frame, and Home to return to the start.
- Click or drag on either error graph. Both sides jump at the same time.
- Press 1 or 2 to jump to the peak frame of the corresponding candidate. Inspect the hip marker and the white target ring on the ground.
- The full demo lasts 11 seconds. It includes real-time playback, a hold on the first segment's peak frame, half-speed review and a results explanation. The countdown in the upper right is always calculated against the 2-second source clip. Because the last frame also has a display duration, the countdown reaches zero while the screen stays on the results page.

## Why the choice changes

Both source clips are 30 fps, 60-frame straight-line motions. A standard audition checks frame count, walking intent and human motion metrics, and selects 01. Adding two position checks, at the start and end, with a 10-centimeter tolerance still selects 01. With the coordinates and tolerance unchanged, but linear interpolation between the start and end by frame number, only 02 passes all position checks. This conclusion depends on the requirement for constant-speed straight-line motion in this case. An intentionally designed slow start can use other acceptance criteria.

Frame 0 targets the origin of the XZ plane, and frame 59 targets 2 meters forward. The target Z for frame t is 2t / 59 meters. The labels show the source clip's Z coordinates. The curves show the Euclidean distance between the measured XZ and the ideal XZ for the same frame, including forward progress and lateral deviation. The dashed line is 10 centimeters. Speed is the horizontal displacement between two frames before and two frames after divided by the duration, with a shorter window at the boundaries. The start speed is taken separately as the displacement between frames 0 and 6 divided by 0.20 seconds.

## Reviewable files

- `route.json` contains the SHA-256 of both source clips, per-frame XZ coordinates, errors, speeds and the results of three auditions. The job manifest includes three CPU auditions, two animation exports and two Godot imports. All steps reuse the source clips.
- `Take1.tscn` and `Take2.tscn` each store native 21-joint animations and reference the same `Walker.tscn`. Each side applies only one fixed scale, coordinate orientation and start restoration, so positions can be compared with the source motion. There is no frame-by-frame fitting to the target or time adjustment.
- The script rechecks all 120 hip keyframes. Acceptance checks root motion. It does not mean foot contact, obstacles or full-body motion all meet the standard.
