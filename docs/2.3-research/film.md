# 2.3 · Area "film": moving cameras, legs outside the picture, wrong person, several people, long scenes

> Research made before the work on 2.3 began (on 2.2.0 before its release). It says how things were then; what has been done since is in [the detailed plan](../2.3-plan-detail.md), and where they differ, the plan counts. The plans it names (`34/PLAN.md`, `34/map-engine.md`, roadmap 155 and its appendix) belong to the workbench and are not in this repository.

Read: the engine at `e64d511` (2.2.0, not released), `docs/2.3-plan.md` items 1 to 8, feedback 3 points 9 to 12, roadmap 155 section 5, `34/PLAN.md` 1.4, 2 and 4, `34/map-engine.md`.
Run: nine small scripts on a copy of that commit (listed at the end). They use known answers, drawn pictures and the installed pose reader on ten drawn stills. **No solver round was run**, so nothing here says how good a finished fit is.
**Guess** and **proposal** mark what nobody has measured. Go by function names, lines move.

## 0. Ten things to know first

1. **A moving camera is not refused and not mentioned.** The reader flattens it into one still picture, and the camera's way turns into a way of the person. Somebody who stands still "walks" 0.41 m under a pan of 20 degrees, 0.49 m when the camera goes 1 m sideways, 2.9 m under a pan of 60 degrees. The report says nothing.
2. **`lens.json` turns only half as far as the camera did**, already with a hand-held shake. The comparison film is then beside the original although the fit is right: up to 19 pixels at a shake of 2 degrees in 1280 x 720. Same line in 2.1.0 and 2.1.1. Cause found, about ten lines, the motion does not change. **Fix this first.**
3. **A camera given for every frame fits the solver as it is.** `project()` and `away()` already take one camera per frame, if each frame's room is turned so that its camera looks along -Z (checked: 2e-13 pixels).
4. **The same input solves the first multi-person wish.** Give B the `lens.json` of A, and both stand in one room, over all cuts. No common solver needed.
5. **The advice in the plan for two people is only half true.** "Write the camera of the first into `cameras` of the others" fails when each is read with an own `--crop`, which is what the guide recommends. Two people 1.89 m apart are then placed 0.00 m apart.
6. **Legs outside the picture: the cause is in what we feed the solver.** The pose reader still gives all 33 points. It squeezes unseen legs to 2/3 or 3/4 of their length, all four passes agree, and it says itself that it is not sure (0.02 to 0.11). The engine raises that to 0.15 and takes their depth at full strength.
7. The code for "a joint nobody saw hangs where a standing person has it" **exists** (`filled`). It never runs for legs, because they are never missing. A few lines in `load()` would let it.
8. The note `ignore` on both legs does not help fully: the picture is ignored, **the reader's depth is still followed** (`Fit.known`).
9. **A scene of 1500 frames can be continued today without a visible seam**, if the parts share at least 3 frames and `blendFrames` is that number. With the default and one shared frame, 300 frames become 278 and the end lies 36 cm off. Nobody has written that down.
10. **No film, no readings and no take of a film are in the repository.** Items 3, 4 and 5 of the plan cannot be proved without real readings.

## 1. The way of a film today, and where a person sees something

| Step | Who | What is said there |
|---|---|---|
| 1. `python -m ruyi_motion_reference read` | a command line, in Ruyi only an agent that may use it (`04kb` `infoView`) | JSON with `cuts`, `withoutPerson`, `shakingShots`. **`shakingShots` goes nowhere else**, and "still" and "background lost" are the same answer (`steadied`) |
| 2. `motion_follow` | job on the CPU | progress line, refusal in words if fewer than a third of the pictures have shoulders and hips |
| 3. `result.look`, `result.shots` | read by the model | up to 24 rows of 17 kinds, each with possible notes |
| 4. player in Ruyi (`motion_take.follow_marks`) | **the person** | every `look` row is a mark of kind `review` with its English sentence. `motion-stage-words.js` has no pattern for the ones I looked for |
| 5. receipt | card in Ruyi | one check, `follow_review`, always `not_verified`, plus the badge "estimated" |
| 6. comparison film with `lens.json` | agent or person | the only place where a wrong camera shows, and that file is wrong itself (0.2) |

Good news for the frozen words: `look` is not in the receipt. The workbench (3.1.0, 3.2.0 and today) reads it in one place, `04kb` `outcome`: rows of kind `depth` and `hidden-hand` with the same frame and side become `occlusions`. It skips every other kind, so more rows cannot make a job invalid (read, not run).
But the answer holds only the 24 heaviest rows. New ones can push `depth` and `hidden-hand` out, and then `occlusions` gets shorter. Join the new rows: at most one per shot and kind.
**The follow report names no version of its rules.** Its limits (.22, .15, 25 degrees and so on) stand in the code. New ones must go into `motion_rules.json`, and the report needs `rules`.

## 2. Overview

| Point | Today | Cheap honest answer | Real solution |
|---|---|---|---|
| F9, plan 1: camera moves | movement goes into the person, silently | name it per shot, with how much | given path (small), turning camera from the picture (middle), travelling camera (large) |
| F11, plan 2: legs outside | legs too short and low, silently | name the seconds, per leg | leave these points out, stand. Walking legs: later |
| Plan 3: other person | median of the passes, far points let go. A whole jump looks like a fast move | find jumps of the trunk, name them | the reader follows one chosen person |
| Plan 4: jumps of 1 to 3 frames | `flip`, `fast-depth`, `spin` name them, `bridge` repairs some | nothing more without data | readings that show it |
| Plan 5: side view | known, 372 of 1488 leg readings | mention in `sides` | real readings |
| F10, plan 6: several people | one by one, distance lost at every cut and with every crop | say so in the guide, today | share the camera path |
| F12, plan 7: 1500 frames | refusal says "in parts", not how | recipe and a test | none needed |

## 3. The camera moves (F9, plan 1)

### What happens
- `Shake.look` follows up to 500 background points and finds **shift, turn and size** (`estimateAffinePartial2D`). `steadied` relates all to the middle picture. It gives up only if a corner moves by more than the long side of the picture. Then it writes "still".
- The solver knows five numbers per shot (`focalPixels, pitch, roll, height, distance`), no sideways place and no heading.

Drawn room (wall at 7 m, floor), person at 3.6 m, real `Shake`, `steadied`, `Changes` (`dev/film-studies/pictures.py`, 640 x 360, 31 pictures):

| Camera | Person really walks | Today | Turning model | Tracks that fit the turning model | Picture moves |
|---|---:|---:|---:|---:|---:|
| hand shake 0.6 deg and 2 cm | 0 | 0.01 m | 0.01 m | 100 % | 1 % |
| pan 20 deg | 0 | **0.41 m** | 0.00 m | 89 % | 14 % |
| pan 20 deg | 1.0 m | **0.63 m** | 0.97 m | 82 % | 14 % |
| pan 60 deg | 0 | **2.87 m** | 0.00 m | 83 % | 27 % |
| 1 m sideways | 0 | **0.49 m** | 0.52 m | 2 % | 6 % |
| 1 m along with the walk | 1.0 m | **0.51 m** | 0.46 m | 3 % | 6 % |
| 1 m and 20 deg | 0 | **1.09 m** | 0.48 m | 26 % | 18 % |
| 4 deg or more per frame, over 5 frames | 0 | every one of the 5 taken for a cut | – | – | – |

- A foot that is held on the floor fights this false walk. That is a source of sliding and stretched legs (**guess**, no fit was run).
- A zoom is taken out of the picture correctly, but `lens.json` keeps one angle of view for the shot.
- False cuts of a fast pan give shots of one frame. Those are refused in words (`cut_out`).

### The half turn of `lens.json`
`views()` takes the nearest rotation of the whole matrix. For a pushed picture that is half the angle. The test `test_the_lens_shakes_as_the_hand_did` uses an exact homography, which the reader never writes, so it passes. Taking the direction of the picture's middle instead gives 0.0 pixels error for a camera that turns (`dev/film-studies/lens_fix.py`).
**Do not write a changing angle of view in the same step:** see trap 1.

### Cheap honest answer
From the readings that exist: how far the corners of the picture move, in percent of its width.
- Below 3 % (**proposal**): shake, nothing is said. Above: a `look` row of the existing kind `camera`: "The camera of this shot moves (14 % of the picture's width). The solver takes it as still, so places and steps are wrong. Give the camera path, or leave the shot out."
- Limits of this: 0.3 m sideways moves the picture by under 2 % and still gives 0.15 m. The new reader can also say whether it **turns** (82 % or more of the tracks fit) or **travels** (26 % or fewer), and whether the background was **lost**. "Nearer" is hard to tell: 77 % fit.

### Real solution, three steps
1. **A given path.** `cameras` takes a file in the form of `lens.json` (30 per second, metres, Y up, floor at 0, `eye`, `look`, `roll`, `fov`).
   - Picture, depth, palm, outline and facing work in the frame's own room; smoothness, feet and balance stay in the world. `steady` is not used then, or the shake counts twice.
   - Shots with a given path keep their place in the world. `joined()` must not turn or move them.
   - 34 lines of the solver name the camera, plus `level`, `depth_rows`, `body_rows`, `flip_rows` and `drawn`, which use world Z as "towards the camera". **Guess:** 200 lines and as many of tests.
   - The path comes from a tracker the user has (Blender, After Effects, a phone). Most users have none. So step 1 alone helps few people, but steps 2 and 3 and section 6 need it.
2. **A camera that turns or zooms on one spot**, found from the same background points: three angles and a zoom instead of a similarity. OpenCV and scipy only, both are shipped. **Guess:** 120 lines in the reader. It covers pans, tilts, zooms, a tripod.
   Only for shots over the 3 %, so films that work today keep their exact numbers.
3. **A camera that travels.** Needs depth of the background, a scale (body height and floor), and masks for people. Not for 2.3.
   - pycolmap: BSD-3, wheels for Windows without CUDA; its own dependencies have own licences ([PyPI](https://pypi.org/project/pycolmap/), [COLMAP](https://github.com/colmap/colmap)). It expects a still world and enough sideways movement.
   - MegaSaM: code Apache-2.0 by a directory page, **weights and the DROID-SLAM part not verified** ([project](https://mega-sam.github.io)).
   - GVHMR is out (roadmap 5.5).

**Done when** (plan): made-up films with 1 m and 20 degrees are at most a fifth worse than a fixed camera, and one real hand-held film was watched. Add: a fixed camera given as a path gives the same answer as today within 1 mm.

## 4. Legs outside the picture (F11, plan 2)

### What the reader gives (`dev/film-studies/legs.py`: the engine's skin, drawn, cut off below; median of four passes, two poses)

| Cut at | Sure: knees | Sure: ankles | Ankles off, % of trunk | Ankles under the hips | Really |
|---|---:|---:|---:|---:|---:|
| not cut | .97 to .99 | .94 to .99 | 3 to 4 | 0.79 / 0.72 m | 0.84 / 0.77 |
| ankles | .90 to .98 | .56 to .87 | 5 to 22 | 0.75 / 0.69 | same |
| knees | .55 to .90 | **.05 to .11** | 21 to 32 | 0.68 / 0.61 | same |
| middle of the thigh | .21 to .75 | **.02 to .04** | 26 to 43 | **0.56 / 0.57** | same |

The passes lie at most 12 % apart. So agreement is no proof here, and `picture_rows` trusts it.

### What the engine makes of it
- `Fit._read`: `clip(visibility, .15, 1)`. An unseen ankle weighs 0.16 of a seen one. Its depth counts in full (`known` only asks whether there is a number).
- `camera_start` takes the upright from shoulders to **ankles** and the height from the lowest foot. With legs of 0.56 instead of 0.84 m the start is: camera at 0.59 m instead of 0.94, pelvis at 0.64 m instead of 0.93 (`dev/film-studies/handles.py`).
- No row says so. `unseen` needs a picture without any person, `hidden-hand` is for hands only.

### Cheap honest answer
A mark counts as not seen if it lies outside the picture **and** its confidence is below 0.3 (**proposal**; keeps the knees, which are still useful at 14 to 20 % off). This works on old readings files too.
- `look` row of the existing kind `unseen`, with `limbs`: "Both legs are outside the picture from frame 40 to 131 (3.1 s). What they do there is made up." `shots[]` gets a new field with the seconds per leg.
- In the guide, today: `ignore` for the legs plus `stand` for the feet, if the person stands.
- Repair `ignore`: it must also clear `known`. This changes takes that use the note, so measure first.

### Real solution
1. **Standing:** put these points to "not seen" in `load()`. Then `fill` and `filled` take over: from pictures before and after, or a standing leg if none shows it. The start is right again: pelvis 0.93 m, camera 1.02 m. **Guess:** 15 lines. A film whose legs are visible does not change by one bit, which a test can prove.
2. **Walking or carried:** the legs then stand under a body that glides. Limit (**proposal**): pelvis faster than 0.25 m/s for half a second. There only the row, with "moves, so the legs are not right".
3. **Making steps** for a walking person: `motion_steps` plans pelvis and feet between key poses, and the generator can take a route as pins. Both give plausible steps, not the real ones, so the span must be marked. After 2.3.

"One foot alone carries the body, so it is planted" (plan 2) touches every film. Own trial, not with this.
**Done when:** made-up films cut at knees and thighs: pelvis height within 3 cm of the truth while standing, no crouch; uncut films identical; every filled second in the report.

## 5. Readings on somebody else (plan 3)

- Today: median of the passes, far points let go (`soft`). If all passes jump, up to nine `picture` rows appear, one per joint, and none says "another person". The guide warns (`whose-reading`).
- **Cheap** (`dev/film-studies/whose.py`): the middle of the trunk may not change its speed by more than about 0.5 trunk lengths per frame squared (some 200 m/s2), and the passes may not be more than 0.6 lengths apart.

| Case | Change of speed | Found |
|---|---:|---|
| step, hop, four finished takes, start to 9 m/s, 1.5 and 5 px noise | up to 0.18 | no, right |
| a hop played three times too fast | 0.43 | no at 0.5, yes at 0.35 |
| onto somebody 0.8 / 0.4 m beside | 1.54 / 0.77 | yes |
| 0.25 / 0.1 m beside | 0.48 / 0.19 | **no** |
| one of three passes on the other | 0.04 | yes, passes 1.55 apart |

  Two who really cross are not found by place alone. A moving camera must be ruled out first.
  Report as `unseen` ("the reading lies on somebody else") with a ready `ignore` note. Never smooth it, never drop it silently.
- **Real:** `read --person x,y,w,h` at a second. A pass like `near`, but round the last place of this person, and colours of shirt and trousers to tell two apart. The colours must be compared in the reader, the engine has no pictures. No new model. **Guess:** 100 to 150 lines. MediaPipe also has a way with several people (`num_poses`), but that needs another model file, whose licence I did not find ([guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)).

## 6. Several people (F10, plan 6)

- `joined()` puts every person at each cut where **that person** ended. Example: 1.00 m apart in shot 0, 2.00 m in shot 1, after joining 1.00 m in both (`dev/film-studies/pair.py`).
- `lens.json` of both files still knows it: lay the two cameras on each other, and the distances are exact again (0.0 mm).
- `Fit.middle` is the middle of **what was read**. Readings keep `crop` but not the size of the whole picture, so the true middle is lost. A crop beside the middle also bends the camera of a single person.

| Step | What | Size (**guess**) |
|---|---|---|
| honest | guide: same readings frame for all, no own `--crop`; at a cut the distance is not kept | text |
| 1 | reader writes the size of the whole picture; the engine takes the true middle if it is there | 20 lines |
| 2 | B gets `jobs/<A>/lens.json` as given path (section 3, step 1) | small after that |
| later | the carried person follows the carrier; dancers in unison help each other | own trial each |

Needs the repaired `lens.json` (0.2), or B inherits half a shake.
Whoever is fitted first decides the camera, so take the person with visible feet. A common fit of all is not needed for that.

## 7. Long scenes (F12, plan 7) and drafts (plan 8)

`motion_scene` takes 1500 frames, `motion_compose` joins scenes up to 3600. Finished takes keep their place when cut with `sourceStart` and `sourceEnd` (`read_take`). Same arithmetic as `motion_cast_join.run` (`dev/film-studies/seam.py`):

| Parts share | Fade | Frames | End is off by |
|---|---|---:|---:|
| 12 | 12 | 300 of 300 | 0.0 cm |
| 3 | 3 | 300 of 300 | 0.0 cm |
| 1 | default | 278 | 36 cm |
| 0 | default | 276 | 37 cm |

- **Recipe:** 0 to 1500, 1488 to 2988, 2976 to the end, `blendFrames` 12, same names, same `place`, no touch that begins or ends inside the shared frames.
- "One shared frame", as feedback and plan ask, is the wrong wish: a fade needs 3 or more.
- Work: a paragraph in the guide, a better refusal in `motion_cast.validate`, one test with three parts through the real job. No automatic parts. **Not tried:** touches, things and hair across the seam.
- Drafts for scenes: not looked into.

## 8. Jumps of 1 to 3 frames, side view (plan 4, 5)

- The spinning arms came from a solver with a moving camera that somebody had added on their own. Seven films did not show it with ours. **When section 3 adds a moving camera, count the spins** (`framesWithSpinningArm`) with a fixed and a given path side by side. That is the first real chance to see it.
- Side view: `facing` keeps a wrong stretch when the angle explains the picture within 40 degrees. A rule made from made-up readings would fit only those. Wait for real ones.
- The feedback's trap "a trunk bent towards the camera looks short, so it seems far" is smaller here: `scale()` uses trunk and limbs together with the reader's metres, not the trunk alone.

## 9. Slices, in this order

| # | Slice | Changes a finished motion? | Needs solver runs | For |
|---|---|---|---|---|
| F1 | `lens.json` turns fully; angle of view stays fixed | no | no | 2.3.0 |
| F2 | recipe for long scenes, test with three parts | no | one small job | 2.3.0 |
| F3 | rows for camera, legs and other person; limits in `motion_rules.json`; `rules` in the report; reader keeps picture size and state of the camera | no | no | 2.3.0 |
| F4 | unseen legs stand | only where F3 speaks | yes | 2.3.0 if measured |
| F5 | given camera path, true middle of the picture | only if given | yes | 2.3.0 |
| F6 | B in the room of A | only if given | yes | 2.3.0 |
| F7 | turning and zooming camera from the picture | only above the limit | yes | 2.3.x |
| F8 | reader follows a chosen person | only if asked | no, but real films | 2.3.x |
| F9 | `motion_follow` takes the video itself (155: "no command line"). The engine already starts the same program for previews (`engine.py`, `ruyi_motion_reference run`) | no | no | 2.3.x, helps most people |

- F1 to F3 are honest and safe alone. If 2.3 gets tight, ship these three.
- A solver run: 60 frames take about 1 minute as draft, 4 as final, on a quiet core (formula `minutes`). F4 to F6 with six films, before and after: about 1 hour. Ask for a quiet computer first.

## 10. Traps

1. `motion_take.cameras` begins a new camera whenever the angle of view changes by 0.01 degrees. A zoom over 900 frames becomes **900 cameras in the GLB**, and the player's camera stops at frame 399, because `_film` keeps 400 keys. Repair before any lens may change. Take the cuts from `shots`, not from the numbers.
2. `load()` refuses a `steady` whose corners fly far away. An exact pan of 50 degrees to one side does that, 45 still pass (tried). A turning camera belongs in its own field, not in `steady`.
3. `asked_for` is compared with the stored request. One new key with a default, and **every** shot of an old `previous` is fitted anew. Write new keys only if given. `_facts` allows no unknown keys, so an engine 2.2 refuses such a `solution.npz`: say so in the notes.
4. A new file argument must be in `motion_follow.sources` **and** `motion_hyperlink.sources`, or its digest is not in the receipt.
5. `examine` filters rows of kind `picture` by `row["joint"]`. New rows go in after that.
6. New files go into `runtime_payload.RUNTIME`. The reader is an own package (0.3.5) with an own test on its version in `test_motion_distribution`. Old readings files must go on working.
7. Kinds in `look`: reuse `camera` and `unseen`. Then the rule "no new words in old fields" holds without a debate, and the workbench skips both kinds. The machine-readable form goes into `findings` when E6 comes.
8. Every new sentence reaches the player as English text. Agree on the start of each sentence with the workbench, or send it as phrase in E7.
9. The list of tools: one field with a short text for `cameras`, the rest in the guide topic `video`. Correct there: "a slight hand shake is fine" is true for the motion, not for `lens.json`.

## 11. For the plan to decide

| # | Question | Suggestion |
|---|---|---|
| 1 | Roadmap 5.5 says no films with several people before 3.5. `2.3-plan` item 6 puts "one camera for all" into 2.3 | F6 yes, it is one person at a time in a shared room. Carried and unison: no |
| 2 | Given path alone helps few users. Is F7 part of the promise "moving cameras"? | release notes of 2.3.0 say "with a camera path that you give" |
| 3 | Real readings are missing. There is a film of six people whose readings we do not have | ask the user for the readings files only. They hold points and outlines, no pictures. Outlines still show a person's shape |
| 4 | Limits: 3 % picture, confidence 0.3, 0.5 lengths per frame squared, 0.25 m/s | take them for the first version, set them again with real films |

## 12. Checks and gaps

Scripts in `dev/film-studies/`, each with its usage line: `dev/film-studies/lens_turn.py`, `dev/film-studies/lens_fix.py`, `dev/film-studies/pictures.py` (3 minutes), `dev/film-studies/handles.py`, `dev/film-studies/legs.py`, `dev/film-studies/whose.py`, `dev/film-studies/given.py`, `dev/film-studies/pair.py`, `dev/film-studies/seam.py`. They need a folder with a copy of `kimodo/` and `motion-reference/`.

**Not checked:** any finished fit with a moving camera, cut legs or two people. The pose reader on real people cut by the picture (only one drawn figure, two poses, model "full", because "heavy" is not in that installation). Real shake, motion blur, rolling shutter, crowds. How often real films have which fault. Sizes of slices. The workbench was only searched for `motion_follow`, `lookCount`, `follow_review`, `look` and three sentences. Licences from web searches, not from the licence files.
