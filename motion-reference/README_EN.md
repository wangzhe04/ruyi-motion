# Reference Motion and Blender Project

[中文](README.md) · **English**

Optional single-person motion processing component. Starts per task and exits when the task ends. At runtime it uses local MediaPipe, OpenCV, Blender 4.5's bpy, and FFmpeg. It can run on CPU without a separate Blender desktop installation or CUDA. Installation downloads large binary packages; reserve several GB of space.

For existing skeletal animations, use the engine's [asset import tools](../kimodo/ASSETS.md) to read FBX, Blender, glTF, BVH or UE samples. This worker retains the 15-point `ruyi.motion.v1` review protocol.

## Windows Installation

Run in PowerShell at the root of this repository; install uv first. The script creates an isolated Python 3.11 environment in the component directory, completes the self-check, then registers it. Omit `-Register` to only install and self-check.

```powershell
.\motion-reference\scripts\install.ps1 -Register
```

Registration is in `~/.ruyi-toolbox/components/motion-reference.json`; `RUYI_TOOLBOX_HOME` is also supported. The Ruyi version needs to recognize the `worker` type. Reopen the workbench and confirm it is enabled under extension components in settings. Register again after changing the installation path. It can be disabled with the workbench toggle. To unregister, run the following command.

```powershell
.\motion-reference\.venv\Scripts\python.exe -I -m ruyi_motion_reference unregister
```

## Usage

Have the Agent call `motion_build` and write the result to a new workspace subdirectory. The input is a single-person full-body MP4, WebM, raw Kimodo NPZ, or a previously generated motion.json. Fixed camera and unoccluded hands and feet give better results. Multiple people, obvious cuts, camera movement, fingers, faces, and occlusion during turns are not suitable for this component. The pose model may misidentify the subject or left and right sides; check the comparison video to confirm.

```json
{"path":"refs/wave.mp4","dest":"motions/wave-01","description":"Wave the left hand twice","fps":24,"start":0,"seconds":4,"step":6,"passes":2,"rig":"reference","focusSeconds":0.5}
```

- `animation.blend` contains an editable segmented humanoid, 15 bones, materials and lighting, an orthographic camera, an Action, timeline markers, and a relative-path comparison clip in the video sequence editor. Rendering uses the 3D scene. The timeline and video advance at the same frame rate and stop at the selected frame when opened.
- `review.mp4` is a 768×384 silent split-screen H.264 video. The right side is the Cycles render. On the left, when the input is video, it is the aligned source footage; when the input is a trajectory, it is a side-view skeleton of the same motion, with left limbs cyan and right limbs orange, and with heel, ball and tip of each foot. When the NPZ has `global_rot_mats`, the feet of both halves turn with the ankle joint in every frame, so you can see whether a sole is flat. Without it the feet on the right turn with the shin and tell nothing about contact. When the task directory contains `scene.npz` (`corners` is box count×frames×8×3, `points` is object count×frames×3, in meters, Y up, in the same coordinates as the input), both sides draw wireframes of the obstacle boxes and diamonds at object origins, behind the person. When moving, place all four files in the same directory.
- When the motion engine reviews an NPZ it draws `review.mp4` and `sheet.png` itself (960×480, real skin and things) and writes `"film":"given"` into `request.json`. This component then renders nothing and only makes the rigged `animation.blend`, `motion.json` and `report.json`; `silhouetteIoU` is null and `summary.body` is `skin`.
- `motion.json` stores a 3D trajectory normalized to torso length 0.52, Z up, X right. Monocular depth is only an estimate. animation.blend is baked with fixed bone lengths and quaternion keyframes and can be reused at the target character's proportions.
- `report.json` records each frame's source time, the joint with the largest error, the screen offset of target minus projection (positive right and down), low-confidence joints, contour IoU, and a summary. When reusing a trajectory, the contour reference is the skeleton lines. It is not directly comparable to video segmentation IoU.

Video decoding locates frames by nominal frame rate; variable-frame-rate video may drift. Maximum 240 frames. Long occlusion, insufficient subject confidence, or abnormal input causes an abort. Rendering and input data first go into a temporary directory created by the workbench. The component does not execute input scripts or open .blend files of unknown origin. Treat source videos and person motion as sensitive assets.

## Reading Video for motion_follow

The engine's `motion_follow` replicates the full skeleton motion from video and must first read each frame. The following command runs directly in the component environment, does not go through the workbench, and does not change the `ruyi.motion.v1` protocol.

```powershell
.\motion-reference\.venv\Scripts\python.exe -m ruyi_motion_reference read clip.mp4 readings.npz
.\motion-reference\.venv\Scripts\python.exe -m ruyi_motion_reference pictures clip.mp4 readings.npz look.jpg --frames 45,46,60
```

- `read` writes unique frames, cut points, four passes of body readings (tracking, single-frame, mirrored, enlarged), body contours, both hands, and handheld camera shake, with the size of the whole picture and, for every picture, whether the background could be followed. You can use `--start` and `--seconds` to take a segment, `--crop x,y,width,height` to crop off the borders (subsequent pixels are relative to the cropped image), `--cuts 3.2,7.5` to specify cut points in seconds in the original video (those before `--start` do not count), `--passes` to reduce the number of passes (`near` requires another pass to find the person first and cannot be used alone), and `--no-hands` not to read hands. Maximum 120 seconds at a time. If no person is found in the entire segment, it reports an error and writes no files.
- The time of each frame comes from the video file, so variable frame rates from phones and screen recordings also line up. Skip individual repeated frames; if more than one twentieth lack a clear timestamp, it refuses, so first convert to a fixed frame rate with `ffmpeg -i in.mp4 -vf fps=30 out.mp4`.
- `pictures` saves the named frames side by side as one image and draws the read skeleton and a pixel scale, for looking up positions when writing notes. Adding `--fitted jobs\<id>\drawn.npz` also draws the `motion_follow` answer: thick orange and blue lines are the readings, thin yellow and green lines with dots are the fit result, and orange and yellow are the person's left side; the number next to a dot is how many meters closer to the camera it is, with the same meaning as `middle` and `end` in a `depth` note; the top left gives the fitted pelvis and chest orientation. Every frame named in the report can be opened; when that frame has no picture of its own, the image notes which picture is used (`still the picture of …` means the video repeated the previous picture here; the fit still advances as usual, so do not change the pose to match it). `--part x,y,width,height` zooms into an area; the scale still counts pixels in the whole image, for measuring hand and foot positions. Left limbs are orange, right limbs are blue.
- The component does not download models. If the installation directory contains a heavy model, it uses it; otherwise it uses full. The output `model` states which one is used, and the readings file records it as `model`.

## Long-range motion review

The Kimodo preview normalizes the 15-joint proxy using the midpoints of the left and right hips and of the left and right shoulders. The G1 head is an auxiliary display point. The original NPZ skeleton, trajectory, and world coordinates are all retained. Do not treat on-screen distances in the normalized preview as meters in the project.

The camera frames according to the projected extent of all joints across the clip. Character height is about 70-80% of the frame. In-place motion uses a fixed orthographic camera. Displacement motion uses smooth horizontal tracking. The camera keeps the same height and scale and does not follow vertical jumps. A ground grid is drawn on the right side of the view to help observe displacement and foot sliding. 3D skeleton/Kimodo input uses a three-quarter front view based on the opening facing (about 15° downward pitch). Video input keeps the original reference framing, with translation and scaling only. For video input, the left and right views and the error measurement use the same set of center points. For trajectory input, the side skeleton on the left has its own center point. When the input is non-video (skeleton/NPZ/JSON) and horizontal displacement exceeds 2 meters, a top-down trajectory is drawn in the lower-left corner of the reference side. A solid circle marks the current frame. In `report.json`, check `summary.framing` (`fixed` or `tracking`) and `pathInset`. The `view` in `motion.json` is `[u, v, span, yaw, pitch]` (the first two are the projection center, `span` is the orthographic scale, and the last two are orientation in radians). During tracking, `viewCenters` records the world coordinates of the camera target point per frame; its Z is constant. Third-party drawing tools should use `view[2]` together with the orientation. A moving camera cannot prove that heels, fingers, or clothing do not clip. Return to the target character to verify.

## Video left/right identity and turning

0.2.0 retains `ruyi.motion.v1` and the original request parameters. When `kimodo_review` processes single-person full-body video, the default is `facing="auto"`. If the opening facing is clear, you can specify `front` (person faces the camera) or `back` (person faces away from the camera). The hint anchors only the left/right identity at the start of the sampled clip. When the shoulder line and hip line continuously narrow and then expand in opposite directions, facing can change with the motion. If front/back is unclear within about 0.25 seconds at the start, the hint will not be forced onto later motion. Crop to a start point where front/back is discernible, or switch to an oblique front view with clear limbs.

Automatic mode corrects sudden paired label swaps based on shoulder/hip projections visible over the entire clip and temporal continuity. The relative depth of bent knees is used only to down-weight contradictory samples. Missing frames still undergo the existing occlusion check first, then local smoothing. Monocular depth, crossed hands and feet, loose clothing, mirrored video, and camera cuts can all mislead left/right determination. Persistent occlusion still returns `occluded_body` or `person_not_tracked`; specifying facing cannot reconstruct unseen motion.

Video output records one `facingEvidence` in `motion.json` and one in the `summary` of `report.json`. Old tasks, NPZ, and JSON tasks that reuse an existing trajectory may lack this field. Do not conclude from this that left/right is correct.

- `requested` is the user's choice. `initialFacing` is `front`, `back`, or `unknown`, and records the assumption used at the start.
- When `status` is `estimated`, automatic estimation is used. When `guided`, the opening hint was used. When `ambiguous`, evidence conflicts or is late. When `side_view`, the person remains sideways or front/back cues are insufficient. If `ambiguous`, first verify the opening facing against one-sided movement in the image, then decide whether to switch to an explicit hint.
- `reviewRequired` means left/right, occlusion, or turning should be reviewed closely. Even if false, the assets used for delivery must still be confirmed manually. `unreliableFrames` counts frames where shoulder/hip direction cannot be reliably read. `correctionFrames` is the same as `sideCorrections` and counts frames where left/right labels are actually swapped in the final result. The 0.1.0 count does not include the global swap triggered by the opening hint. Therefore this value must not be compared across versions or used as an accuracy rate. `projectionCrossings` counts estimated front/back projection transitions and cannot derive an exact turn angle.

## Apply motion to an existing character

Install [blender_import.py](blender_import.py) from disk in Blender 4.5 preferences and enable it, or run this script once in the Text Editor. In a copy of the project, select the local FK skeleton object, switch to Object Mode, and use File → Import → Ruyi Motion to select `motion.json`. The add-on estimates orientation from elbow and knee lines, estimates scale from leg bone lengths, bakes to a new Action frame by frame, and updates the scene frame rate and range. The imported data is the extracted trajectory. Sparse keyframes in the original project are stored in animation.blend.

Supports Ruyi naming and simple Mixamo FK naming. The `mixamorig:` prefix is allowed. Use a copy in rest pose with no Action, no NLA, no drivers, and no constraints. Complex controllers, non-standard inheritance, fingers, and twist bones require separate adaptation. The add-on reads only the JSON selected by the user in Blender. It does not send an existing project to the backend for processing.

## Regression

After installing setuptools 82 and pip in a clean Python 3.11 build environment, you can build a standalone worker wheel offline in this directory. The following commands omit download of runtime dependencies; the offline package must still separately provide the pinned dependencies listed in `pyproject.toml`.

```powershell
python -I -m pip wheel --no-build-isolation --no-deps --no-index --wheel-dir .\dist .
python -I -m pip install --no-index --no-deps --force-reinstall .\dist\ruyi_motion_reference-0.3.6-py3-none-any.whl
python -I -m ruyi_motion_reference selfcheck
```

After installation in an isolated test environment, test with the following commands. Users with an older version installed should re-register after updating.

```powershell
cd motion-reference
.\.venv\Scripts\python.exe -I -m unittest discover -s tests -v
```

Use an original 22-joint synthetic motion to run real Cycles, MP4 encoding, video detection, motion reuse, and add-on import. Structure tests for the four NPZ skeleton types use only synthetic arrays. This does not include the Kimodo model, inference code, training set, or third-party characters. See [Kimodo](https://github.com/nv-tlabs/kimodo) for source and format. Before releasing an offline build with third-party binary packages, check each license separately.

### Same-source video re-review

Use two runtimes with separate installations of 0.1.0 and 0.2.0. First generate a test character from the five authorized motions according to the [Godot calibration project instructions](../kimodo/EDITORS_EN.md), then run the following commands from the repository root. Both output directories must be new directories. For step two, copy the same batch of MP4s and projection ground truth, with digests verified, from the old directory, then re-extract and render using the new-version worker process. Do not run scripts in the old directory.

```powershell
& $pythonV1 -I -B -X utf8 kimodo\verify_motion_capture.py --extended --showcase 'D:\Review\Five\Godot' --editor $godot --ffmpeg $ffmpeg --output 'D:\Review\CaptureV1'
& $pythonV2 -I -B -X utf8 kimodo\verify_motion_capture.py --baseline 'D:\Review\CaptureV1' --output 'D:\Review\CaptureV2'
```

For each version, run 8 independent jobs. They cover front, 44° oblique, 88° occluded side, and back-view walking; two fast turns in opposite directions passing through the side profile; a designated front view; and repeated automatic extraction.

Fast turns use the original Turn motion, sampling the character and ground truth synchronously in steps of two frames, and output at 30 fps.

Independent repeats require identical `motion.json` digests. Replaying the same request must reuse the original receipt.

`metrics.json` aligns the hip midpoint frame by frame and calibrates the projected torso scale only once for the whole segment.

All 14 non-root joints are included in the error calculation, including low-confidence imputed points.

The temporal errors are the mean of the vector lengths of the first- and second-order differences of the prediction–ground-truth residual, expressed in pixels/frame and pixels/frame², respectively.

`identitySwitches` counts only whether the determination that shoulders and hips are both reversed changes between adjacent frames that are both comparable.

Turn transitions with ambiguous camera projection are not counted as erroneous switches.

Strict re-review requires no simultaneous shoulder and hip reversal in comparable frames, correct preservation of turns in both directions, and that sustained occlusion is still rejected.

The mean error for front-view automatic extraction must decrease by at least 40%, and the hit rate with a tolerance of 20% of torso length must increase by at least 25 percentage points.

For the remaining successful segments, fluctuations of 1 pixel in mean error and 3 percentage points in hit rate are allowed; velocity and acceleration errors must both improve.

These thresholds apply only to the original character and fixed segments above and must not be taken as a commitment to real-person video, individual hands and feet, absolute depth, or 3D accuracy.

`tests/test_identity.py` also simulates one-frame erroneous swaps for each position in turn, as well as 300 constant-speed and 400 variable-speed half-turn rotation segments with a fixed random seed.

For each segment, add noise to the coordinates and randomly swap the labels of about one-twelfth of the frames.

The variable-speed group covers 24, 25, 30, and 60 fps and both turn directions.

Any missed turn must trigger manual review.

This stress test checks only pose-point post-processing and does not represent camera detection success rate.
