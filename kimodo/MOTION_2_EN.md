# Ruyi Motion Engine 2.5 Motion Production

[中文](MOTION_2.md) · **English**

Keep the existing `ruyi.hyperlink.v1` receipt and request key format. New capabilities are declared through `kimodo_info.rlink.capabilities` and the tool parameter table. For old tasks, missing values, skeleton precision, and preview binding must appear as unknown.

## Existing animation and motion capture

Use [the guide to existing animation](ASSETS_EN.md) for the list of takes, the parameters and the delivery steps. A 30 fps master from `motion_asset_import` goes straight into the editing and review steps below.

Use `motion_find {"want":["bend down and pick up a cup from the floor"],"count":3}` to find recordings and guide entries. Give one to four sentences in Chinese or English, one action each. Each sentence returns up to three actions by default (choose one to five), with other clips of the same action after "also", and up to two `motion_guide` calls. You can say how many degrees to turn, to which side, in place or forward. ≈ marks an unsure match: compare its name and facts with the request. When the words do not meet, `motion_find {"all":"en"}` lists the names of all recorded actions, to choose by meaning. The search creates no job.

Put the pack at `library/real-motions.zip` in the engine folder. Without it you can still search the guide. Use a returned `real/<id>` wherever you would supply a motion NPZ, such as `base.source` in `motion_keyframe`. Recordings use SOMA 77 at 30 fps. The fingers stay still. Edits and exports retain credits and a list of changes.

## Candidates, review, and seams

- Passing `"samples":4, "review":true, "reviewCandidate":3` to `kimodo_generate` reviews the 3rd sample after generation. If the index is omitted, the 1st sample is still reviewed. Use `kimodo_review` to read other candidates, time ranges, and frame rates separately. Preferably bind the source file to `expectedSources`.
- For each candidate, the master motion and corresponding metadata record the release number `candidate`, generation round `batch`, index within the round `sample` (all 1-based), that round's `seed`, and motion metrics `metrics`. Seeds are the same within a round; distinguish samples by candidate number, sample position, and file digest. When no preview has been generated or matching evidence is missing, you must not infer that review is complete.
- The generated master and `result.candidates[]` carry `profile`, which can be queried for predicted start and end support `startSupport` and `endSupport` (left, right, both, none, unknown), horizontal path length `horizontalPathMetres`, average speed `averageSpeedMetresPerSecond`, and turn angle `turnDegrees`. It is null when the turn cannot be measured.
- The candidate's `generationFingerprint` is the SHA-256 of `generationConfig` in `meta.json`. The data is sorted by JSON key, has no extra whitespace, and is UTF-8 encoded. The fields included in the calculation are package version, model and locked revision, actual device, encoder, batch and sample position, seed, segment frame count, diffusion parameters, geometry constraint digest, and, for a local revision, the source digest and edit parameters. The original prompt text and file paths do not enter the fingerprint. To verify the full input, also check the prompt, source receipt, and input files separately. The same configuration cannot prove bit-for-bit identical results; still confirm identity with the master digest.
- Each new proxy and video preview records `sourceSha256`. For NPZ, record `sourceStart`, `sourceEnd`, `sourceFps`, and `frameAligned`. Frame numbers start at 0 and the right end is exclusive. During resampling, the source range includes the original frames involved in interpolation. Map a preview frame number plus `sourceStart` to the master motion only when the master digest, candidate, and frame range match and `frameAligned=true`. A 15-point preview cannot verify fingers or twist. An automatic preview of the first 8 seconds cannot prove that longer segments have all been checked.
- `kimodo_review` can extract a preview of at most 240 frames from an NPZ of at most 9600 frames. Specify `start` and `seconds` in seconds, for example `"start":122.1,"seconds":0.4`. For a long source, pass only the required window and interpolation neighbor frames to the renderer; the original file digest and absolute frame numbers stay unchanged.
- `kimodo_review` writes `sheet.png` next to `review.mp4`; the job receipt lists it as an image artifact with the `preview` role. It is for agents that cannot view video: take 12 frames evenly from the film and print the source film frame number on the cell. Frame numbers start at 0 and are counted at 30 frames per second (`sourceFps`); long sources still use original frame numbers. The full image width does not exceed 1600 pixels. `result.sheet` lists `frames` (the source frame number of each cell), `width`, and `height`.
- The film is drawn with the real skin and things too: its halves are the same frame from two sides, by default the side on the left and three quarters on the right. `sheet.png` takes 12 frames evenly from the film, two cells each, with the source frame and the name of the view. A robot, a file without joint rotations, or a request with `rig` is drawn with the 15 point figure as before.
- **Look at still pictures when a motion has things in it.** Pass `views` (up to 6) or `"problems":true` and the job makes no film: within some tens of seconds it draws `views.png` and `problems.png`, both listed as `preview` images. The body is the real skin of the standard skeleton, left limbs blue, right limbs orange. `obstacles` are drawn with their real shape and turn see-through where they hide the body. Skin that is too deep in something is red with a ring. Skin that only touches a surface, within 6 mm, is green. Skin that is in something but let pass by the checks, such as a cushion that gives way, is purple. Films and their `sheet.png` use the same colors and the same findings; if the checks could not run, the legend says NOT CHECKED. One row per view, one column per frame, neither side longer than 1600 pixels. It takes a human NPZ with joint rotations and draws up to 36 pictures; 2 views of 6 frames read best.
  - Views: `front` (three quarters), `side`, `back`, `top` (the yellow floor is what a door sweeps, +Z is up, +X left), `follow` (goes round with the heading), `opening` (from outside through the door or window), `inside` (from the car or room outwards), `section` (from the side, things nearer than the middle of the pelvis are cut off: head and roof, thigh and wheel, back and back rest), `left-hand`, `right-hand`, `left-foot`, `right-foot`, `head` (close, with the way of that hand or foot over 12 frames before and after).
  - Or place a camera: `{"target":"left-hand","yawDegrees":60,"pitchDegrees":20,"widthMetres":0.8}` orbits a body part, `{"position":[2,1.6,1],"target":[0,1,0],"angleDegrees":45}` stands still. `"cut":true` cuts off things nearer than the target, `"flat":true` removes the perspective.
  - `frames` names the source frames (up to 16); without it 6 frames are taken: from the key poses if there are at least 6, else spread evenly. `problems.png` shows up to 12 places that the checks find worst, each from a side that shows it, with a ring and one line below. `"film":true` also makes the film.
  - The scene comes from the same job: `obstacles` and `objects` of `motion_keyframe`, also after joining and looping, where `objects.json` holds them. Without a graphics card the CPU draws, about one second per picture.
- Passing `frames` (at most 16 source frame numbers) makes the sheet show only those frames, for example frames specifically named in a solver report. The sheet arranges them by time and merges duplicates. When the frame rate is not 30, each frame number takes the nearest frame, and the cell prints that frame's actual frame number. A frame number outside the film is rejected; the error states the available range, for example `Frame 100 is not in the film. It shows frames 0 to 69.`. The check runs before Blender starts and does not consume render time.
- `view` picks the side for the right half, and both halves show the real skin: `front` is the default three-quarter front view. `side` views from the side, `back` from behind, and `top` from above the head downward; the top of the image is the direction the body faces. `follow` turns with the pelvis orientation and keeps the same angle as the front view; the orientation is smoothed over about 0.8 seconds, so it turns during a turn and does not sway with each step. Every view frames the whole body and anything held in the hands. The left half takes another angle by itself: from the side when the right one is front, back, top or follow, from the front when it is `side`. `view` has no effect on video sources; video uses its own camera position.
- `objects` without a solid are drawn in pictures and films as a thin bar (with `points`) or a small ball. Only the 15 point figure marks their origin with a diamond.
- `peakPair`, `rotationPeakPair`, and `contactPeakPair` locate the adjacent frame pair of maximum root displacement, maximum local rotation, and maximum horizontal displacement during predicted contact, respectively. Without evidence of sustained contact, the last item is null. Frame numbers all refer to the original master motion and can still be located directly in seam or local revision reports.
- `contactPairs` counts adjacent frame pairs where at least one foot channel has sustained contact; `contactChannelPairs` counts the sum of frame pairs across all contact channels. With 31 frames and all four channels on the ground, they are 30 and 120, respectively. The `contactPairs` in 1.2.0 generation metrics once counted by channel; distinguish them by whether the new field is present. Foot contact is estimated by the model or from speed and height and must be rechecked on the character and the actual ground.
- Old editor packages do not support `editorVerifyOnly`. Use `verifyOnlyId` to restore readback of an existing asset only when that capability is explicitly true; see the project documentation for details.

## Generate multiple independent motions from one load

After confirming `kimodo_info.rlink.capabilities.promptBatch` is true, explicitly specify `"promptBatch":{}` in `kimodo_generate` to reuse the same model load. The following example generates one 1-second standing motion and one 2-second walking motion. If this option is omitted, `segments` still form a continuous motion under the original logic.

```json
{
  "device":"cpu", "seed":42, "steps":12,
  "segments":[
    {"text":"A person stands still.","seconds":1},
    {"text":"A person walks forward.","seconds":2}
  ],
  "promptBatch":{"maxSeconds":900},
  "quality":{"maxRootStepMetres":0.3}
}
```

- Specify 2 to 8 non-empty English prompts at once, each 1 to 10 seconds, each generated independently with the same seed. Use `review:true` and `reviewCandidate` to specify the review ID. Optionally, `quality` runs one strict check on all motions; if any fails, the whole batch is not delivered. This mode does not support supplemental sampling, extra samples, pose constraints during generation, local redo, or transition settings. You can specify common `biomechanics`, `scene`, and `space` for the whole group for post-generation checks. Results from different prompts are not ranked against one another.
- The same job acquires the model and the corresponding device lease only once and releases them when inference ends; by default the model is not kept resident. `maxSeconds` is optional, 1 to 3600 seconds, default 900 seconds, and includes queue time. The job checks for timeout at progress checkpoints; model loading or an inference call may need to wait for return.
- `rlink.promptBatch` records the entry count `count`, `frames` in prompt order, `modelLoads`, `reuses`, and `maxSeconds`. Masters are published in order as `jobs/<id>/01/motion.npz` and `jobs/<id>/02/motion.npz`. Each entry's fingerprint additionally binds `promptIndex` and the output NPZ digest. The original prompt text is stored locally in `request.json`; the receipt and the `meta.json` for this mode do not include the original text.

## Generation that fills only the shortfall

`kimodo_generate` uses the whole-batch check by default. If the accepted count matters more, after confirming the service reports `perCandidate=true`, you can pass the following request. The limits in the example are for demonstration and must be adjusted for the skeleton, ground, and motion.

```json
{
  "segments":[{"text":"Walk forward and stop.","seconds":3}],
  "samples":4, "seed":42,
  "quality":{
    "mode":"per_candidate", "targetAccepted":4, "attempts":3, "maxTotalSamples":8,
    "maxSeconds":180, "maxContactDriftMetres":0.03, "peakRotationDegrees":90,
    "groundMetres":0, "maxPenetrationMetres":0.01
  }
}
```

The first round generates according to `samples`, and all accepted samples from the first round are kept. If only 3 pass, the next round generates only 1. The seed increments each round. At most 4 rounds, at most 8 per round, total sampling no more than 32, and the target accepted count is capped at 8. `maxSeconds` starts timing at first-round sampling and is checked between rounds; it does not interrupt running inference, loading, or export. The actual number of samples in each round is recorded as `batchSize`. Reference candidates by publication ID and master file digest; to reproduce a round's sampling, use that round's seed, sample count, index within the round, and the same inference environment.

- Reaching the target is `done`. If the budget is exhausted with some samples accepted, return `partial` with error code `motion.partial`; the user must explicitly choose. Zero accepted returns `failed`. Whole-batch strict mode keeps the rule that delivery occurs only if all pass.
- `rlink.quality` contains `acceptedCount`, `targetAccepted`, `totalSamples`, `accepted`, per-round metrics, and each candidate's `failedLimits`. Only samples that pass the numeric thresholds are published. If the specified review ID is not produced, mark `preview_unavailable`; it is not replaced with another candidate.
- If a complete master has been exported but automatic review subsequently fails, return `partial`, `motion.partial`. Check `candidate` and `reason` in `preview_unavailable`. `preview_failed` means the master passed integrity verification but failed to render; `candidate_not_accepted` means that ID was not delivered. Automatic review failure does not change the measured numeric quality results. You can explicitly choose the verified master and start a new `kimodo_review`. Cancellation, master changes, and separate review failures are not treated as partial delivery.
- Continuous contact is determined separately by four channels: ankles and toes. Each continuous interval records the maximum drift relative to the footfall, total path length, and final-frame net displacement, then the maximum of each is taken across intervals. Airborne breaks the interval. `maxContactDriftMetres` checks maximum drift, `maxContactPathMetres` checks cumulative movement, and `maxContactStepMetres` checks a single step. If continuous contact is missing, return null; samples that requested related thresholds are judged unqualified.
- Measure `maxPenetrationMetres` only when `groundMetres` with world Y coordinates is provided. This checks foot joint points and does not yet cover the character sole mesh. Root acceleration is in m/s², and peak joint angular velocity is in degrees/second. Local changes evaluate only the changed window and one frame before and after.

### How to read contact evidence

`metrics.contactEvidence` gives the label source `source` and the evidence scope. Generated samples use `model_output`; retained and recomputed channels from a local revision are marked `mixed_patch`; diagnostics, synthesis, and repair use `fk_velocity_height`. Contact status may differ when handling different sources. Contact evidence fixed before repair is stored separately in `repair.contactEvidence`.

| `status` | Meaning |
| --- | --- |
| `unavailable` | No usable support channel or foot positions; coverage is unknown |
| `no_support` | No support is predicted within the checked interval; this cannot be used to judge whether foot sliding is present |
| `sparse` | Labels exist, but support windows of at least three consecutive frames for the same joint cover less than 10% of the interval in total, or there are fewer than three frames |
| `estimated` | Continuous support coverage reaches the threshold above. This still represents only a prediction and cannot prove that the sole did not slip |

`supportedFrames` is the number of frames with contact on at least one channel, and `coverage` is that number divided by the evaluation length. `sustainedFrames` is the frame union of continuous windows lasting at least three frames, and `longestRunFrames` is the longest single-channel support run. 10% is this tool's coverage screening value and does not represent model confidence. Missing, no-support, or sparse evidence does not count as passing a contact-type gate. Analysis retains measured values and returns `inconclusive` when compliance cannot be reliably determined; it still reports `failed` when a limit is clearly exceeded. Repair skips foot locks with insufficient evidence. Airborne motion, dance slides, and character behavior on a moving platform require manual review against the footage and scene reference frame.

## Generated motions: feet that stand, one frame changed

The feet that the model draws slide: in 20 newly generated clips of 4.5 seconds the toes of both feet together slide 22 cm on average. Recordings of real people are not at 0 by the same measure either: about 11 cm walking and 7.5 cm standing. Two fields are about this. They work with the SOMA models only.

**Feet that stand (`feet`, default `held`).** Every result goes through a pass before it is written. It takes about 0.1 seconds and no model:

- A planted toe moves toward its resting point. The pelvis can lower. A heel can rise to relieve an ankle bent past 28 degrees. Short pivots keep their turn.
- Each toe, ankle, knee and hip stays within 3 cm of the model. At 30 fps the pass checks each joint on every frame. Frame travel and the length of the difference between successive displacement vectors may each increase by up to 5 mm. The pass reduces or drops corrections that exceed these limits.
- Slide distances use the same intervals before and after correction. `stepFrames` counts frames on raised supports and `stepHeights` gives their estimated height range in metres. If support is uncertain, the distances are `null`. Check the motion before comparing takes.
- The pass respects pins and requested contacts in every clip. It leaves the ends of a `replaceRange` and all frames outside it alone. Range replacement itself can recompute contact labels at the ends. Partial-body replacements, G1 and SMPL-X skip the pass.
- **Use `"feet":"model"` for skating or to keep the model channels byte for byte.** This is also the default with `"postprocess":false`. Short glides can look like planted feet.

`candidates[].feet` says what was done: `slideMetres`, `slideBeforeMetres`, `seconds` (how long that is), `beyondDegrees` (how far the worst joint goes past its limit, an ankle also sideways), `stands`, `givenBack`, `loweredMetres`, `heelDegrees` and one sentence in `note`.

**One frame changed (`edit`).** Put a palm, an ankle or the pelvis of one frame somewhere else, and 24 frames before and after are made again:

```json
{
  "segments":[{"text":"A person stands and stirs a pot with the right hand.","seconds":4.5}],
  "edit":{"source":"jobs/0123456789abcdef0123456789abcdef/01/motion.npz", "frame":60, "joint":"right-hand", "position":[-0.25,1.35,0.45]},
  "expectedSources":{"jobs/0123456789abcdef0123456789abcdef/01/motion.npz":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}
}
```

- `joint` is `pelvis`, `left-hand`, `right-hand`, `left-foot` or `right-foot`, and `position` is in metres of the world. `segments` has one entry: the sentence of the clip and its length, or 10 if it is longer than 10 seconds. The frame has to be at least 15 frames from both ends.
- The engine pins both sides by itself, tells the model where the feet are if both stand, and holds them afterwards. If the first result is not good (10 cm more sliding, a joint 5 degrees further past its limit, leaning back, a leg that jumps, not at its place) it makes two more and takes the one with the fewest faults. `candidates[0].choice` has the numbers of each. If the card has no memory for the other two, the first one is delivered all the same, and that is said.
- **Earlier edits.** `edit.earlier` reports errors for earlier targets in the window. If a target misses by more than 2 cm, later edits keep the delivered position. Editing the same joint within 5 frames replaces its target. Only `edit` records these targets. The first two and last two frames stay unchanged to preserve loop velocities.
- Everything outside the window keeps its bytes, and the fingers stay as they were. `candidates[0].edit` says how far the joint is from its place, and whether the model was told where the feet stand, or why not. If it is not within 2 cm, or something that was placed before has moved, the check `effector_targets` is `failed`, the job is still done, and `edit.fix` has the next step: a nearer place if the body does not get there; another seed if the body could and the model did not follow, or `motion_keyframe` with this clip as `base`, which puts it there exactly.
- If the pelvis goes far to the side or ahead, the body can lean beyond its feet for a moment. No number finds that, so watch it.

Feet that slide more than 20 cm in 4.5 seconds (a longer motion has as much more), a joint more than 2 degrees past its limit and an edit that missed its place are listed in `rlink.findings`, but no sliding with `"feet":"model"`. The numbers are in `motion_rules.json` under `generated`.

## Plan the key poses first, then start

For motions involving props, furniture, vehicles, or an opponent, a change of support, or strong accents, list key poses first, then generate or hand-key. Giving only the first and last pose is not enough: in the same "getting into a car" segment, when only the standing and sitting poses were fixed, the model translated the lower leg inside the car floor for 97 to 114 frames; after additionally fixing the two poses "right foot enters first, head lowered" and "pelvis seated, left foot still outside", it dropped to 5 to 14 frames.

`motion_plan` is read-only and returns immediately. Give each manual pose a frame and list what carries the weight in `support`, for example `["left-foot@ground","right-foot@ground"]`. Write `[]` for flight. Names are optional. With both feet placed in world metres the planner can infer ground support from the flat feet at ground height. Give other supports explicitly, including `pelvis@seat` when seated. A hand resting on or gripping something goes in `contacts`.

**How tools read a request**

- Check `readAs` first. Tools report unambiguous spellings such as `lean` for `leanDegrees`, a unique kit suffix such as `seat` for `chair-seat`, and omitted unknown fields. An omitted value that looks like movement gets a hint. Optional nulls and empty limb entries can be left out. Poses at one frame merge when compatible. If they conflict the later pose wins.
- A draft skips `glb`. Ask for it with the take. In `expectedSources` a word or an undeclared path is omitted. A required pin still needs the actual SHA-256. A wrong hash stops the request. With `craft.effector` choose `"types":["burst"]` for a strike or `"types":["multi"]` for a partner.
- `taskChecks.places` accepts `left-foot` and `right-foot` at the sole under the ankle. A check one frame past the end is trimmed. In `surfaceChecks` use `part` against a named surface or `solid` against ground. A left or right hand, foot or knee on ground defaults to `support:true`. Other surfaces do not contribute to this estimate.
- For a scene, put both people under `performers` and use those names in `lookAt`. Write `ballistic` on new poses only. For a scene sheet, `kimodo_review` accepts `views` with front, side, back, top or follow. A body-specific camera uses performer 01 and says so. To select another performer or pin its bytes, give its own `motion.npz`.
- A speed error in `motion_compose` gives a replacement `timeMap`. Paste it to try the change. It first tries the smallest shift of a single output key that keeps the source cues. If that fails, it reduces timing offsets together. The endpoints stay fixed. Use `clips[0].speed` to change the length.
- On another keyframe take, `comparison` uses shared frames in `keys.where` and the interaction finding counts from the latest verified sound take. Up to three movements are shown. Check the intended action before delivery. A hard surface touched by 0.5 to 2 cm within the normal clearance allowance is reported without failing the take.

```json
{"frames": 150, "types": ["interaction", "transition"], "poses": [
  {"frame": 0, "name": "Standing outside the car", "support": ["left-foot@ground", "right-foot@ground"], "pelvis": [0.45, 0.99, 0.05]},
  {"frame": 45, "name": "Right foot in first, head lowered", "support": ["left-foot@ground", "right-foot@car"], "pelvis": [0.12, 0.84, -0.02]},
  {"frame": 75, "name": "Pelvis seated", "support": ["pelvis@seat", "left-foot@ground", "right-foot@car"], "pelvis": [-0.34, 0.62, -0.08]},
  {"frame": 105, "name": "Left foot brought in", "support": ["pelvis@seat", "left-foot@car", "right-foot@car"], "pelvis": [-0.5, 0.6, -0.08]}
]}
```

In the return value:

| Field | Usage |
|---|---|
| `ready` | When `false`, first add the poses in `gaps` whose `must` is true, then plan again. `true` only means you can start posing; it does not mean it looks good |
| `gaps` | What is missing, between which two poses, and which frame is suggested. For example, two or more supports change at once, the pelvis rises or drops more than 0.45 m at once, it moves more than 0.6 m despite no planned step, or a hand jumps directly from one handle to another |
| `method` | `text` generates directly with short sentences; `keys` hand-keys; `hybrid` hand-keys key poses first, then lets the model fill in the middle. Always `keys` when no model is installed or the request has `kits` |
| `recipes` | ID, title and reference frame count of the recipe or example that matches `action` exactly. If empty, follow `recipeHint` to the index |
| `poses`, `contacts` | Can be passed as-is to `motion_keyframe`. Poses can directly include hand-key fields such as `leftHand` and `spine`; planning does not check them and returns them unchanged. `contacts` are periods when a hand stays on the same object; pass only objects that are in `objects` |
| `read` | Knowledge topics worth reading this time, at most three; fetch them with `topics` in `motion_guide` |
| `accept` | Acceptance points merged by action type |

`types` can include multiple values at once: functional expression `functional`, everyday performance `everyday`, high burst `burst`, locomotion `locomotion`, loop `loop`, interaction `interaction`, additive `additive`, transition `transition`, and multi-character `multi`. High burst must have poses with `role` set to `anticipation`, `peak`, and `settle`.

Thresholds are starting values for an adult and are only used to flag missing poses. When the character is larger or the motion is more exaggerated, the shot requirements take precedence.

### Action recipes and knowledge topics

`motion_guide` is also read-only and returns immediately:

- `{"actions":["index"]}` returns the grouped index in `available`. Choose an ID by action and direction. For example, `{"actions":["lift-heavy-box-to-shelf"]}` returns editable key poses, duration, preconditions, object dimensions, common mistakes and end state. The guide checks the first two actions and includes the index if either has no match.
- A `*` after a title marks an ID you can use for a complete example, as in `{"example":"handshake-pass-cup"}`. For a shared ID, `actions` selects the recipe first. Use the recipe's `example` field when present. Otherwise adapt its poses directly. For large replies, fetch each ID in `exampleRefs` separately with `example` and request any remaining topics in `notAnsweredTopics`.
- `{"topics":["contact","durations"]}` returns knowledge topics, at most three per call. With no parameters, it lists all topics. `common-sense` is what people do without thinking; `objects`, `body-facts`, and `durations` are common dimensions, reachable ranges, and motion durations.
- `{"contract":"motion_keyframe","fields":["poses.leftHand"]}` returns the full left hand schema. Use dots for nested fields. Omit array indices and names you chose. Leave out `fields` for the whole tool. Large replies start with an overview or a compact schema. For fields listed in `shorter`, ask for a subfield.

Adapt positions, sides, timing and poses to the scene, then check with `motion_plan`. Both `action` and the guide's `actions` match an exact recipe or example ID, full title or alias, ignoring case and surrounding whitespace. Only a match enables the duration check. A plan shorter than 60% of the reference triggers `short_time`. Recipes and numbers are starting values for an adult. Values marked "own judgment" have no source listed.

## Lock the body region during local edits

In `kimodo_generate.replaceRange`, specify `bodyPart` and `strength`. For example, replace one second of the character with a right-arm wave while preserving the step, torso, left arm, and root motion. Replace the two source paths in the example below and the sample digests in `expectedSources` with the registered full skeleton master path and SHA-256. The text segment length matches the edit window; for durations shorter than 1 second, use 1 second of context.

```json
{
  "segments":[{"text":"A person waves with the right hand.","seconds":1}],
  "replaceRange":{
    "source":"jobs/0123456789abcdef0123456789abcdef/01/motion.npz",
    "startFrame":15, "endFrame":45, "blendFrames":5,
    "bodyPart":"right-arm", "strength":0.8
  },
  "expectedSources":{
    "jobs/0123456789abcdef0123456789abcdef/01/motion.npz":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
  }
}
```

Optional values are `fullbody` (default), `upper-body`, `lower-body` (legs only), `left-arm`, `right-arm`, `left-hand`, `right-hand`, `left-leg`, `right-leg`, and `head`. Except for full body, after you specify a local joint and its subtree, rotations are blended in the parent bone coordinate system; the original root trajectory remains unchanged. Hand edits start at the wrist. To change hand position, select the whole arm. G1 has no independently editable head. `strength` ranges from 0.01 to 1; the default is 1. After writing to disk, check data outside the edit window channel by channel. Regional edits additionally check unselected bones and root channels. On success, there is an `unselected_unchanged` receipt. Recompute affected forward kinematics and contact channels. There is no guarantee that the generated gesture is semantically appropriate or free of body collisions.

### Bilateral arm blending for humanoid characters

When you select `left-arm` or `right-arm`, the humanoid skeleton preserves the original keys at both ends of the edit window. Let `blendFrames` be B. Only when there are at least 3 blend frames and the edit window length is not less than 2B + 2 frames does it separately test preserving the second frame and the penultimate frame. Preserving adjacent keys can maintain the original discrete velocity at the corresponding endpoint. The candidate curve changes only the specified B-frame blend region; the middle segment is retained at the original `strength`. This check reuses the current generation result, with no additional model sampling.

On the source skeleton, the engine compares the original blend and the candidate curve edge by edge. It separately calculates the local angular velocity, world angular velocity, joint point linear velocity, and wrist linear velocity of the arm subtree. It checks the peak of each of these four items and the peak of the velocity vector difference between adjacent frames. If any peak increases, discard the candidate. If the window is too short or one end has no qualifying curve, that end uses the original blend. The two ends can fall back independently. This is limited to the arm subtree. Other modes, such as G1, hand edits starting at the wrist, and full-body, use the original strategy. This comparison cannot prove that the motion is natural, and cannot guarantee the same velocities under another character's arm length and pose.

A new humanoid arm request records `blendProfile="bounded-arm-v1"` in `generationConfig.replaceRange` of the candidate `meta.json` and includes it in `generationFingerprint`. It identifies the strategy used and is written even if one end falls back. Old receipts can still be verified; retrying with the original request key reuses the original job. To generate a new version with the new strategy, use a new request key. For a comparison between native right-arm playback and the original clip, see [Editor Acceptance Guide Section 11](EDITORS_EN.md#11-right-arm-partial-redo-comparison).

## Read diagnostic reports from the master skeleton

`motion_analyze` is a CPU tool. It does not load a generation model and does not modify the input file. It supports source ranges of 3 to 9600 frames in Kimodo NPZ; the default is 30 fps. When the actual `sourceFps` is given, it calculates at the source rate. Joint positions are recalculated from the root trajectory and local rotations. Foot contact uses velocity and height estimates; missing labels and sole slipping need to be confirmed against the footage. Optional `loopMode` checks start/end rotation, displacement, contact, and velocity difference. `travel` allows horizontal displacement; `inPlace` includes the start/end horizontal position deviation in the result. Use `targets` to check the world positions of both palms and ankles by source frame. Y is up, in meters. The range start does not affect the absolute source frame numbers in the report.

```json
{
  "source":"inbox/walk.npz", "startFrame":0, "endFrame":60, "sourceFps":30,
  "limits":{"maxContactDriftMetres":0.03, "maxRootAcceleration":20},
  "loopMode":"travel", "groundMetres":0,
  "targets":[{"joint":"right-hand","frame":40,"position":[-0.3,1.3,0.8],"toleranceMetres":0.03}]
}
```

After polling `kimodo_status`, view `result`, `rlink.analysis`, or `analysis.json` in the task. Job completion only means the report was generated successfully. The report `status` is `measured` (no check set and no teleport found), `inconclusive` (insufficient evidence), `passed`, or `failed`. `issues` contains out-of-limit metrics, ranges, or target frames. Without ground coordinates, you cannot request a ground-penetration determination. `profile` gives the predicted start/end support feet, average horizontal speed, horizontal path length, and turning angle, to facilitate local motion retrieval.

You can also use exactly the same tool parameters and checks through the CLI in the installation directory. Write a JSON object to standard input. The command-line example applies to PowerShell; after the output includes a job ID, you can continue checking by ID.

```powershell
& .\runtime\python.exe -I -X utf8 plugin.py cli motion_analyze --help
'{"source":"inbox/walk.npz","loopMode":"travel"}' | & .\runtime\python.exe -I -X utf8 plugin.py cli motion_analyze
'{"id":"0123456789abcdef0123456789abcdef","wait":5}' | & .\runtime\python.exe -I -X utf8 plugin.py cli kimodo_status
```

## Review existing motions first, then decide whether to generate

Suppose you have two existing forward-walk assets and want to select a segment with a suitable motion speed whose arms can pass through a corridor. After confirming that `kimodo_info.rlink.capabilities.motionAudition` is true, you can submit the following `motion_audition` request in one call. Change the space, joint radii, and preferences to the project's actual requirements, and use `expectedSources` to bind existing master digests.

```json
{
  "motions":["inbox/walk-a.npz","inbox/walk-b.npz"],
  "criteria":{"speedMin":0.4,"speedMax":1.6,"displacementMinMetres":0.5},
  "space":[{"joint":"body","mode":"inside","boxMin":[-0.6,-0.1,-0.6],
            "boxMax":[0.6,2.2,4.5],"radiusMetres":0.06}],
  "biomechanics":{"activity":"walk","style":"restrained",
    "limits":[{"metric":"trunkLean","kind":"soft","maxDegrees":15,"weight":2}]}
}
```

1. First specify the duration, speed, net displacement, target contact time windows, and scene positions that must be delivered. Specify `groundMetres` from the actual sole positions. Use `inside`, `avoid`, and `reach` of `space` to describe the containment range, obstacles, and reachability. Specify `scene` `contact` only when the prop must actually be touched. Hand spacing can be checked with `criteria.grip`; grip angle and finger fit still require review.
2. Compare 1 to 12 NPZ files on CPU in one call and output one `audition.json`. First read `eligibleCount`, `recommendedIndex`, and the candidate issue summary in `rlink.audition`. `index` always corresponds to the original input order, starting at 1. When diagnosis is needed, call `motion_analyze` only for shortlisted motions. Results without hard conditions are for review only. Do not use them to conclude that the motion requirements are met.
3. Sample only when usable assets are genuinely lacking. Use `samples` for variants of the same motion. Start with one small-budget round. Use the measured failure causes to decide whether to increase the budget, modify the pose, add contact constraints, or redo locally. Consider `promptBatch` for different motions. For visual review, select only shortlisted masters and segments near keyframes. Export full Blender and engine assets only after approval.

The following `kimodo_generate` example treats left elbow range of motion as a hard project limit and torso tilt angle as a style hint. The angles in the example come from hypothetical performance requirements. They cannot replace the specific character's range of motion or art approval. `scene` and `space` participate in candidate acceptance during generation. They cannot directly guide the diffusion model around obstacles. To fix the pose from the start, use `pins` or native constraints supported by the model instead.

```json
{
  "segments":[{"text":"Walk straight ahead with relaxed arm swings.","seconds":2}],
  "samples":3,
  "quality":{"mode":"per_candidate","targetAccepted":1,"attempts":1,"maxTotalSamples":3},
  "biomechanics":{"activity":"walk","style":"neutral","limits":[
    {"metric":"leftElbowFlexion","kind":"hard","maxDegrees":80},
    {"metric":"trunkLean","kind":"soft","maxDegrees":15}
  ]}
}
```

- Within a batch, prefer to keep candidates that meet the requirements. `rlink.ranking` lists release numbers by preference score from high to low within the same prompt. Ties are ordered by original order. Ranking does not change master numbers, file names, or `reviewCandidate`. Each round `quality.attempts[].decisions` stores brief assessments. `failedLimits` may contain `biomechanics`, `space`, or `scene`. When such checks are enabled, `quality` allows specifying only the sampling strategy and budget. The default remains strict acceptance for the whole batch. When the budget is exhausted with zero passing candidates, do not automatically repeat generation.
- When only style or soft preferences for `biomechanics` are passed, by default sample only one batch, release the model, then score on CPU and count the time in `analysisMs`. Do not add numeric acceptance-pass records. Samples rejected by scene or space constraints retain at most two `issues` in the `decisions` summary to aid diagnosis.
- When `biomechanics` checks local redo, the range is the modified interval plus one frame before and after. `scene` and `space` still follow the full output frame coordinates explicitly given by the user. Requests that exceed the master duration are rejected before generation. Any hard condition lacking evidence must not count as a generation pass. Analysis and editing still deliver measured results. Check `biomechanics_limits`, `scene_constraints`, and `space_constraints` before deciding whether to use them.
- Before generation, use the mathematical domain of each angle to exclude hard limits with no solution. Elbow and knee flexion, swing angle, and torso tilt are [0°,180°]. Pelvic and shoulder girdle lateral tilt are [−90°,90°]. Twist angle and relative shoulder-hip yaw are [−180°,180°), with a positive half turn represented as −180°. These domains describe only the measurement definition; they do not apply generic joint limits to the character. Soft preferences do not trigger this rejection.
- Before generation, also check two fixed points that the same joint is required to contact at the same time. If the time windows overlap and the distance between the points is greater than the sum of the two tolerances plus 0.000000001 meters, directly report the conflict. This does not trigger when only the time window boundaries touch, the two tolerance spheres are tangent, or different joints contact separately. Passing the pre-check still requires rechecking the actual generation result.

## Check motion intent before comparing style

After confirming `kimodo_info.rlink.capabilities.motionIntent` is true, `motion_audition` can explicitly request an `intent`. For example, if the project needs a character to run in quickly and stop at the end of the shot, you can first screen existing assets. The starting speed, end speed, and braking fraction here are only for demonstration. Set the actual values according to shot length, scene scale, and motion requirements.

```json
{
  "motions":["inbox/run.npz","inbox/brake.npz","inbox/walk.npz"],
  "intent":"stop",
  "biomechanics":{"activity":"stop"},
  "criteria":{"startSpeedMin":1,"endSpeedMax":0.5,"brakingMinFraction":0.75}
}
```

`intent` reads the joint trajectory already reconstructed by the current CPU re-evaluation and does not call the model again. If `biomechanics.activity` is also specified, its value can be `general` or the same as `intent`. Dance, specific performances, or custom motions can omit `intent` and continue to use the original comparison method.

| Intent | Interpretable clues and limitations |
| --- | --- |
| `idle` | Root displacement, turning, vertical movement, and step changes are all small. The upper body may still be gesturing |
| `walk`, `run` | Horizontal speed normalized by leg length, alternating front/back foot placement, and cadence. In-place stepping may be an in-game in-place loop; keep it as a weak clue. During fast running, foot support is often sparse; do not infer prolonged airborne time from this |
| `turn` | Net hip rotation angle in the horizontal plane and continuous rotation direction. Turning back to the original heading cancels the net angle |
| `stop` | Sustained movement on entry, then deceleration and slowing in the final segment. A single-frame position jump or rigid sliding cannot by itself prove that a braking performance was completed |
| `jump` | Root and both feet rise together, with estimated support before takeoff and after landing. A missing landing segment lowers the strength of the evidence |
| `slide` | Movement along the hip lateral axis, with a lower foot moving in that direction at the same time. Lateral step changes can produce similar signals; prop, sole friction, or sliding intent cannot be determined |

Each candidate's `intent` provides `activity`, `status`, `score`, `signals`, and `reasons`. The score is a kinematic preference value from 0 to 100 and cannot be interpreted as a recognition probability. `supported` means multiple clues agree (score at least 70); `weak` means weak clues (25 to 70, excluding 70); `conflict` means a clear deviation from the request (below 25). Return `inconclusive` and a null score when there are fewer than 11 frames, the duration is under 0.35 seconds, a traceable 15-point estimate, the human skeleton is unsupported, or the orientation is unreliable. These bands only serve candidate ranking and review hints.

First group by technical acceptance status, then order by `supported`, `weak`, `inconclusive`, `conflict`. Within a group, continue to compare project reference and existing preference score; when scores are equal, compare intent score, then input order. `eligibleCount` counts only technically selectable candidates. Even if it is greater than zero, if all selectable candidates conflict with the intent, `recommendedIndex` is also null. `weak` and `inconclusive` require explicit review. All statuses retain `reviewRequired=true`.

Only the following `criteria` introduce the corresponding numeric hard gates; they can be used independently. `intent.signals` is for readability; floating-point values keep at most six decimal places. Hard gates use unrounded measured `metrics` values. When a value cannot be measured, return `missing_evidence`.

| Condition | Measure |
| --- | --- |
| `startSpeedMin`, `endSpeedMax` | Mean horizontal root speed within the first and last 20% of the duration respectively, in m/s. The speed in the middle 20% is also reported as `middleSpeedMetresPerSecond`. Allocate sampling intervals across windows by actual time; with fewer than 10 intervals, the speed per window is unknown |
| `brakingMinFraction` | 1 minus the ratio of end speed to start speed, clamped to 0 to 1. Cannot be measured when start speed is near zero |
| `apexMinMetres` | Root highest Y coordinate minus the higher Y coordinate of the start and end points, in meters. `footLiftMetres` also reports the lift of the lowest point among the four foot measurement points using the same definition |
| `sidewaysMinFraction` | For each frame, project horizontal displacement onto the current hip lateral axis; take the absolute value of the signed sum divided by total horizontal path length, range 0 to 1. Unknown when there is no horizontal path |
| `forwardMinFraction`, `forwardMaxFraction` | Valid range is −1 to 1. Walking toward the character's front is positive, walking backward is negative, pure sideways movement or front/back cancellation is 0. When only one direction needs to be allowed, give only one bound |
| `absTurnMinDegrees` | Absolute value of the net turn angle after unwrapping the horizontal hip heading, in degrees; either left or right is acceptable. To specify a direction, use `turnMinDegrees` or `turnMaxDegrees`; under the right-hand rule about the Y axis, +Z turning toward +X is positive |

After confirming `kimodo_info.rlink.capabilities.directionalTravel` is true, you can specify `"criteria":{"forwardMinFraction":0.6}` for ordinary walking, or `"criteria":{"forwardMaxFraction":-0.6}` for walking backward. The project chooses the thresholds. For each sampled frame, take the horizontal unit vector (x,z) of right hip minus left hip; forward is (z,−x). Project the horizontal root displacement to the next frame onto forward, sum the projections, and divide by total horizontal path length to get `forwardFraction`. When an audition requests `intent`, provide this value in `signals`; when a directional hard gate is specified, also provide the measured value in `metrics`. When the directional hard gate is omitted, both forward and backward can serve as evidence for walking and running.

Leg length is the average of the hip–knee–ankle chain lengths on both sides of the rest skeleton. When total path length is less than 0.1 leg lengths, or the maximum horizontal radius from the start point is less than 0.05 leg lengths, the directional fraction is unknown. For in-game in-place gaits, you can check only gait clues and looping; requiring net forward travel is not recommended. When the horizontal projection of the hip lateral axis is less than or equal to 10% of its own length, degenerates to within 0.01 millimeters, or the per-step heading change reaches 90°, the directional fraction and signed and unsigned turn angles lack reliable evidence.

A high-confidence hint for walking and running also requires both feet to have swing amplitude in the body's front-back direction. Within intervals where the lower foot stays close to its own minimum height and the root is moving, at least half of the intervals need the relative movement of one lower foot to offset at least 30% of the root displacement. Airborne intervals are not counted in the denominator. Repeated swinging of a single leg, whole-body translation that does not match footstep direction, and significant leg lifting during idle all lower the corresponding preference score. Only when `groundMetres` is explicitly specified do you lower confidence when the lowest point of both feet throughout the clip stays off the ground or sinks into the ground by more than 0.2 leg lengths. These are selection hints only; they do not add a hard rejection or modify the original contact tags or foot locks.

## Multiple phases in a single review of a continuous shot

After confirming `kimodo_info.rlink.capabilities.motionPhases` is true, you can pass `phases` to `motion_audition`. The example below divides a 282-frame shot into five phases at seam midpoints. Adjust the frame numbers and thresholds to the actual edit, character proportions, and scene. For final selection, use `expectedSources` to bind the SHA-256 of existing masters.

```json
{
  "motions":["inbox/sequence.npz"],
  "groundMetres":0,
  "phases":[
    {"startFrame":0,"endFrame":56,"intent":"idle","criteria":{"speedMax":0.16,"stepsMax":0}},
    {"startFrame":56,"endFrame":107,"intent":"walk","criteria":{"speedMin":1,"forwardMinFraction":0.6,"stepsMin":2,"stepsMax":4}},
    {"startFrame":107,"endFrame":159,"intent":"run","criteria":{"speedMin":3,"forwardMinFraction":0.6}},
    {"startFrame":159,"endFrame":226,"intent":"stop","criteria":{"brakingMinFraction":0.7,"endSpeedMax":1}},
    {"startFrame":226,"endFrame":282,"intent":"turn","criteria":{"turnMaxDegrees":-75}}
  ]
}
```

Each candidate performs forward kinematics reconstruction only once; the full shot and all phases reuse the same world coordinates. A normal audition remains available on its own. Segmented input follows these rules.

- Support 2 to 8 phases, in increasing start-frame order. Phases can be adjacent or have gaps, but must not overlap. Each phase has at least 3 frames. The number of candidates multiplied by the number of phases is at most 24. Choose either full-shot `intent` or `phases`. Each phase must provide at least one of `intent`, `gesture`, `criteria`, `limits`, `targets`, `scene`, or `space`.
- Use 0-based `[startFrame,endFrame)`. Sub-windows, target frames, and `trajectoryXZ.points` all use absolute master frame numbers. When a sub-window omits the start or end, use the phase boundary; it must not go out of bounds. Path coordinates are not translated or rotated. Contact speed estimation uses only samples within the phase and does not borrow motion from the next phase.
- Each phase can independently verify speed, step count, braking, turning, path, two-hand grip distance, carried objects, and joint contact. Specify `sourceFps`, `groundMetres`, `reference`, `biomechanics`, `loopMode`, and `maxLoop*` only at the top level. Phases do not override full-shot hard conditions. Scene or prop conditions that persist across seams must be placed at the top level; gaps between phases are not checked automatically.
- The receipt's `phaseCount` and `phasesSha256` bind the ordered phase configuration. The digest encodes numeric values in the configuration as `@` plus a 16-digit lowercase hexadecimal string of the big-endian double-precision IEEE 754 representation; negative zero is normalized to positive zero. Recursively sort keys, preserve array order, and compute UTF-8 SHA-256 over JSON without spaces. Each candidate's `phases` preserves, phase by phase, the 1-based `index`, original frame window, `status`, `checks`, measured `metrics`, `issueCount`, the first two `issues`, and the requested `intent`. The `phaseIndex` and source frame numbers in issues can be used for local rework.
- Aggregate hard conditions in priority order: `failed`, `inconclusive`, `passed`, `measured`. If an entire phase or any part is missing, that phase is `inconclusive`; do not pass it based on a shortened segment. A complete phase with no hard gates is only `measured`. The candidate's `checks.phases` records the hard-condition summary for each phase. If any hard condition fails or lacks sufficient evidence, the candidate cannot be selected.
- `phaseIntentStatus` and `phaseGestureStatus` summarize, respectively, the weakest motion and gesture cue across the requested phases, from strongest to weakest: `supported`, `weak`, `inconclusive`, `conflict`. A conflict in either cue prevents automatic recommendation while retaining `eligible` from the hard conditions. A weak cue or insufficient evidence requires manual review even if a recommendation number is present. Ranking first considers hard conditions and the weaker of the two cue types, then reference comparability, overall score, and minimum phase intent score, and finally breaks ties by input order. When only motion or gesture cues are requested, review suggestions can still be given, but the entire review is `inconclusive`.

### Per-segment gestures and looking up

After confirming `kimodo_info.rlink.capabilities.phaseGestures` is true, the following `motion_audition` example first checks two footfalls, then compares the right-hand wave in the final segment. Before execution, you must still bind the source digest.

```json
{
  "motions": ["inbox/sequence.npz", "inbox/revision.npz"],
  "groundMetres": 0,
  "phases": [
    {"startFrame": 0, "endFrame": 60, "criteria": {"stepsMin": 2, "stepsMax": 2}},
    {"startFrame": 240, "endFrame": 300, "gesture": "wave", "hand": "right"}
  ]
}
```

For arm actions, `hand` can be `left` or `right`; the default checks the character's right hand. Omit `hand` for looking up. Each segment can specify both `intent` and `gesture`. Shoulder, hip, neck, and arm positions come from the same forward kinematics calculation, using a reference frame that rotates with the torso and units of the total length of the same-side neutral upper arm and forearm. The following empirical values are used to screen shots and do not represent human limits.

- `wave` requires a continuous hand raise for at least 0.38 seconds, a lateral swing span of at least 0.24 arm lengths, at least two reversals after median filtering, and each effective travel of at least 0.15 arm lengths. Separate pulses cannot accumulate. Skeletons with a neutral hand axis can include lateral swing caused by wrist rotation.
- `stop-hand` requires the forearm or hand axis to be raised, the wrist extended forward by at least 0.32 arm lengths, and a stable hold. A continuously waving hand is not also evidence of a stationary stop.
- `point` checks a nearly straight arm, with a shoulder-to-wrist distance of at least 0.9 arm lengths and forward extension of at least 0.55 arm lengths. `lower-hand` checks a start-to-end drop in height relative to the shoulder of at least 0.48 arm lengths, a continuous motion, and a lower, stable final segment.
- `look-up` only checks SOMA skeletons with a reliable head orientation reference. The neutral eye positions are used to calibrate the head's local forward axis, and the head must tilt up by at least 18° relative to the torso and at least 8° relative to the world horizontal plane. When valid head rotation or the neutral reference is missing, return unknown. Head position cannot prove looking up.

Stop, forward extension, lowering, and looking up require a continuous hold for at least 4 frames, 0.23 seconds, and covering 18% of the phase. Gestures require at least 8 frames; the sampling time span for waving and lowering must be at least 0.45 seconds, and for the rest at least 0.32 seconds. When the window is incomplete, samples are too few, the source is 15-point estimates, or no reliable skeleton reference exists, return `inconclusive` with `metrics` empty. When only the opposite side satisfies it, return `conflict/opposite_hand`. These cues cannot confirm palm shape, the target pointed to by the fingers, gaze, dialogue meaning, or emotion; review them together with scene constraints and the preview.

In the receipt, `phases[i].gesture` provides `kind`, `hand`, `status`, `reason`, and `metrics`. `peakFrame` is the absolute source frame and preferentially locates the matching hold interval; `holdFrames` is the number of consecutive frames. For the head, it provides `peakPitchDegrees`. For the arm, it provides the highest wrist position relative to the shoulder `maxHeight`, maximum forward extension `maxForward`, maximum shoulder-to-wrist distance `maxReach`, start-to-end drop `heightDrop`, lateral swing span `lateralSpan`, and number of reversals `reversals`. `handUp` is the dot product of the torso-up vector and the unit vector from the neutral wrist to the middle fingertip, rigidly rotated with the wrist at the located frame; its range is −1 to 1, and it is null when a reliable hand axis is missing.

### Step counts and support events

A footfall event requires, in addition to a support label, that the same foot was off the ground by more than 1 centimeter within the previous second or moved horizontally by more than 10 centimeters. Brief label gaps at a seam or when standing still no longer count steps; clear dragging is still counted, to help detect foot sliding.

When `kimodo_info.rlink.capabilities.stepEvents` is true, you can use `stepsMin` and `stepsMax` in the `criteria` of the full clip or a phase; both are integers from 0 to 9600. For each side, support at either the ankle or toe measurement point counts: at least 2 consecutive frames without support followed by at least 2 consecutive frames with support, counted at the first contact frame. Existing standing support at the start does not count; both feet landing at the same time count once. This value estimates new footfall events, distinct from the leading-foot alternation count in `stepAlternations`. Jump landings and stepping in place can also produce footfall events.

`metrics.steps` gives the estimated total, `stepFrames` lists the absolute source frames of the first 12 events, and `stepSupportStatus` gives the support evidence status. With fewer than 4 frames, a 15-point estimate source, a non-human skeleton, or sparse or missing support, the step count is null and must not be accepted as zero steps. Ground contact time in fast running may be very short; if stable support is missing, prefer speed, direction, and gait cues for shot selection, and separately review the exact footfall count.

When `kimodo_info.rlink.capabilities.phaseStepContext` is true and phase step counts have been requested, a complete phase's `metrics.stepContext` is `source_2off_2on_v1`. Only to check support changes, you may read the two frames before the phase start and the first sample after the phase end in the master. The first support frame is assigned to the left-closed, right-open window that contains it; adjacent phases count it only once. If the master starts with only one frame off the ground before contact, or the last frame has just landed and there is no next frame, the corresponding phase cannot confirm the step count. Full-clip counting keeps the original definition. Old receipts do not have this marker and verify complete two frames off and two frames on support only within the phase; boundary events may be missing.

### Only one step in dialogue

After checking that `kimodo_info.rlink.capabilities.singleStepIntent` is true, you can set the `intent` of one segment separately to `step`, and explicitly set both `stepsMin` and `stepsMax` to 1 in that segment. The `intent` of the whole clip does not accept `step`. Continuous walking still uses `walk`; its evaluation relies on alternating lead feet and cannot reliably evaluate a single step that starts with both feet side by side. The example below also limits the whole clip to one footfall to avoid several extra steps during the remaining dialogue. If you only care about this line, omit the step limit of the whole clip.

```json
{
  "motions": ["inbox/actor.npz"],
  "criteria": {"framesMin": 270, "framesMax": 270, "stepsMin": 1, "stepsMax": 1},
  "phases": [
    {"startFrame": 0, "endFrame": 45, "gesture": "stop-hand", "hand": "right"},
    {"startFrame": 45, "endFrame": 99, "intent": "step", "criteria": {"stepsMin": 1, "stepsMax": 1}},
    {"startFrame": 99, "endFrame": 144, "gesture": "lower-hand", "hand": "right"},
    {"startFrame": 144, "endFrame": 270, "gesture": "look-up"}
  ]
}
```

- `step` checks a single-foot step on approximately flat ground. Forward, backward, and sideways steps can all provide supporting evidence. If the dialogue requires forward movement, set `forwardMinFraction` separately. Direction is calculated from hip orientation. Direction and step count are still determined independently by hard conditions.
- `intent.signals` adds `stepFoot` (left or right), `takeoffFrame` (first lift-off), `landingFrame` (absolute frame when support is regained and counted), `swingLiftMetres` (the maximum amount by which the lower measurement point on the swing side is above the higher of the two endpoint baselines), `swingTravelMetres` (the horizontal distance between takeoff and landing of the ankle-toe midpoint of that foot), and `stanceDriftMetres` (the maximum horizontal drift of the other foot's midpoint relative to the initial support). Distances are in meters. When a complete single-foot takeoff and landing cannot be confirmed, all six items are null. The old `footLiftMetres` reflects the amount both feet lift off together, so in a single step it can be close to zero.
- To be judged `supported`, it must show double support before and after takeoff and landing, continuous support by the other foot, actual horizontal travel of the swing foot while off the ground, and pelvis following during the same period. Each double support must last at least two frames and 0.08 seconds. In units of the skeleton's average leg length, a clear step must move at least 0.16, lift at least 0.012 for two consecutive frames, and the support foot must drift at most 0.04. Large single-frame jumps must also be excluded. These are clip selection cues. Do not infer force, balance, or performance quality from them.
- `intent.reasons` provides one reason. Sufficient single-step evidence is `single_step`, score 90. Subtle motion, near in-place motion, and unsteady support are `subtle_step`, `in_place`, and `stance_unsteady` respectively, with scores 55, 45, and 35. A count contradiction, both feet off the ground at once, obvious sliding, and conflict with explicit ground are `step_count`, `two_foot_takeoff`, `sliding_foot`, and `ground_conflict`, with score 0. Missing evidence, unclear support, and takeoff and landing not in the same complete window are `missing_evidence`, `support_uncertain`, and `step_window`, with score null. Scores are for ranking and do not represent probabilities.
- A footfall across a segment boundary can be counted in the later segment, but when the complete takeoff is not visible in that segment, keep `inconclusive`. Manually check steps with clearly different heights, sparse support, and unknown ground. A low foot lift that pauses briefly at its apex may also be estimated as support from speed and height, causing the same foot to be counted one extra time.
- If more than one is measured and there is a suspicious foot-lift apex among the first 12 footfall events, `apex_contact` replaces `step_count`, still a conflict with score 0. Check the original clip and `stepFrames` before deciding whether to redo. This cue compares only three consecutive support phases of the same foot within this segment: the middle phase is at least 0.015 leg lengths above the local support baseline at both ends throughout, with a rise on entry and a fall on exit; the height difference within the two frames of each must be greater than 0.003 leg lengths. Stepping onto a small step and lifting the foot again usually has the opposite height change. Low speed and off-ground distance alone cannot reliably distinguish these two types of action. The original `steps`, `stepFrames`, hard conditions, whole-clip count, and existing `walk` all keep their original meaning.

In the source directory, run `python -I -B -X utf8 test_motion_step.py --apex-study` with Motion Python to reproduce 210 synthetic double-lift trial groups. Each group uses two-leg IK on SOMA 77 at 30 fps to make two lifts on the same side. There are 7 swing durations from 9 to 40 frames, 10 heights from 1.5 to 16.5 cm, and landing dwells of 2, 4, or 7 frames. The original criterion is accurate for 75 groups, undercounts 54 groups, and overcounts 81 groups. Assuming, in the trial only, that apex doubts are discarded, the counts are 156, 54, and 0 groups respectively. These numbers reflect sensitivity under a fixed skeleton and foot trajectory and cannot be extrapolated to real motion recognition accuracy. A gentle lift that does not clear the speed and height thresholds, or a second landing that stays for only one frame, may be missed. The actual tool does not automatically deduct steps.

### Six-point foot clearance check

When `kimodo_info.rlink.capabilities.footClearance` is true, `motion_analyze` lists six skeleton measurement points separately in `analysis.metrics.footClearance`: both ankles, toe bases, and toe ends. The existing four-channel `maxPenetrationMetres`, contact estimate, and step count are not replaced. SOMA 77 actually has left and right toe ends; the tool checks names, indices, parent-child relationships, and rest bone lengths. SOMA 30, SMPL-X 22, G1 34, missing joints, and sources estimated from simplified poses cannot provide six-point evidence.

In `motion_audition`, you can request the maximum penetration for the whole clip or a stage separately. Explicitly provide the Y-up ground height in meters. The example below requests at most 2 millimeters of penetration for the whole clip; the second sentence requires that none of the six points penetrate during the step.

```json
{
  "motions": ["inbox/actor.npz"],
  "groundMetres": 0,
  "criteria": {"maxSixPointPenetrationMetres": 0.002},
  "phases": [
    {"startFrame": 0, "endFrame": 45, "gesture": "stop-hand", "hand": "right"},
    {"startFrame": 45, "endFrame": 99, "intent": "step",
     "criteria": {"stepsMin": 1, "stepsMax": 1, "maxSixPointPenetrationMetres": 0}}
  ]
}
```

- Only when this condition is requested do `footClearance` and `maxSixPointPenetrationMetres` return in the `metrics` of the corresponding candidate or stage. The threshold is 0 to 10 meters; `groundMetres` must be given for the whole clip. When the six points are missing, `status=unavailable`, `points=4`; this only means the original four-channel convention is retained. The six-point measurement is null; this condition is `inconclusive`, and the four-point result will not be used to pass it.
- When `status=measured`, `points=6`, `minimumMetres` is the lowest Y value in world coordinates, and `firstPeakFrame` is the absolute source frame where this value is first reached. Even without penetration, the lowest point is still returned. For measurement points tied in the same frame, left foot before right foot, in the order ankle, toe base, toe end. `side` is `left` or `right`; `joint` is for example `right-toe-end`. Penetration depth is the ground height minus the lowest Y, then the maximum of that value and 0. When a standalone analysis has no ground specified, the height is still given and the depth is null.
- The check covers adjacent frame endpoints and linear interpolation of their positions. A game engine's rotation interpolation, sole mesh, and retargeted character may have a different lowest point, so recheck on the target character.
- The six-point check is part of source skeleton screening and is accepted separately from inter-frame playback on the target character. The former only answers whether skeleton measurement points of the source motion penetrate the ground; the latter must be rechecked in the target engine against the skinned sole and inter-frame interpolation. Among the 8 real generated samples in the 2.0 candidate package, 7 have toe ends about 4 to 18 millimeters below the ground near push-off or footfall; none penetrated in the original four channels. This is the model bending the toes too deeply; it already exists on whole frames of the source skeleton and deepens by 0 to 4 millimeters under per-bone spherical interpolation. When the threshold is set to 0, most walking, running, and jumping will be judged as failing. Set the tolerance according to the project's shot distance, for example 1 to 2 centimeters, and recheck on the target character. There is currently no automatic fix that corrects only the toe ends.

## Local time scaling and holds at the original clip length

After confirming `kimodo_info.rlink.capabilities.timeMap` is true, `motion_compose` can adjust timing within a single original clip. Disabled by default. Use it for shots that already have correct motion and contact and only need one segment lengthened or shortened. The example below trials `[10,120)` of a 130-frame motion; output frames 59 to 64 share the interpolated pose at source clip frame 60.5. When you run it, replace the example file name and digest with a verified master and SHA-256, and enter the ground height for the project.

```json
{
  "clips": [{"source": "inbox/gesture.npz", "sourceFps": 30}],
  "expectedSources": {"inbox/gesture.npz": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
  "expectedFrames": 130,
  "groundMetres": 0,
  "timeMap": {
    "startFrame": 10,
    "endFrame": 120,
    "keys": [
      {"frame": 55, "sourceFrame": 58},
      {"frame": 59, "sourceFrame": 60.5},
      {"frame": 64, "sourceFrame": 60.5},
      {"frame": 70, "sourceFrame": 62}
    ]
  },
  "blender": false,
  "unreal": false
}
```

- The input must be a single complete 30 fps humanoid NPZ, supporting SOMA 30, 77, and SMPL-X 22. Bind `expectedSources` and explicitly provide `groundMetres`. Must not be combined with trimming, joining, looping, foot locking, joint targets, or other fixes. You may also supply `scene`, `space`, and `biomechanics` for read-only verification. Clips known to come from 15-point estimation are not eligible.
- All frame numbers are absolute master frames. The window is left-closed, right-open, and at least 5 frames long. `startFrame` and `endFrame−1` are automatically pinned to the same source frame. Provide 1 to 16 control points. Output `frame` values are increasing integers; the corresponding `sourceFrame` may be fractional; adjacent points may be equal; reverse playback is forbidden. Both coordinates must lie between the fixed endpoints. The total frame count does not change; added time is absorbed within the authorized window.
- Internal tangents use PCHIP monotone cubic interpolation; the rate at both ends is 1. Check the continuous derivative segment by segment; rates from 0 to 2x are allowed, including extrema between samples. Interpolate displacement linearly and local rotation along the shortest arc. Keep the fixed endpoints and `root_positions` and `local_rot_mats` outside the window frame by frame. Recompute derived smoothed root trajectory, contacts, and so on from the full pose.
- Reconstruct support from forward kinematics before and after the trial. The guard covers the actual range of time map change and checks up to two extra frames on each side, including boundary velocity and acceleration. Compare peaks of root step length, root acceleration and its horizontal component, single-frame joint angular displacement, contact step length, contact drift, contact path length, and ground penetration depth. If any peak increase exceeds `1e-6`, or the original support projection drops frames or continuous support disappears, it reverts. Do not sign off as a valid modification when support evidence is sparse, original foot support is missing during a hold, or the animation does not actually change.

`rlink.settings.timeMap` retains the original mapping. The master's `sourceSha256` binds the input; `timeMap.before` and `timeMap.trial` provide the original motion and trial result in the same check window. `guardStartFrame` and `guardEndFrame` denote the check window; each may extend one frame beyond the authorized window to read neighboring frames. `holdFrames` is the total number of frames in the hold; `minRate` and `maxRate` are the curve's rate extremes; `maxShiftFrames` is the maximum source frame shift; `maxRootOffsetMetres` is the peak 3D distance of root position change at the same output frame. Even if it reverts, these fields still describe the trial.

First check `outside_unchanged` and `time_map_guard`. Adopt the time-scaled result only when the latter is `passed` and `timeMap.status` is `applied`. `reverted` delivers the original pose; `regression` lists degraded metrics via `regressions`; `missing_evidence` or `no_change` corresponds to `inconclusive`. Even when the guard passes, recheck the planned time window, path, interaction targets, scene, and gestures. A hold freezes the whole body and cannot create missing balance transitions or breathing detail.

When `reverted`, the job is still in a completed state; it delivers the original clip. The top-level `warnings` in the result state that no time scaling was applied, the reason, and the next step. `timeMap` keeps the first and last frames fixed and cannot shorten the whole segment. To make the whole segment faster or slower, use `motion_compose`'s `speed` instead; see the "Whole-segment speed change and carrying objects" section.

### Trial-compute the braking suggestion only once

When `kimodo_info.rlink.capabilities.suggestTimeMap` is true and a candidate already has correct motion but still has movement after braking, you can explicitly add `suggestTimeMap` to the `motion_audition` request. The following example authorizes considering time scaling within frames 120 to 239. The change in root displacement at the same frame must not exceed 0.35 meters. This value is only an example. Shots with strict restrictions on props, walls, or camera positions should tighten it as appropriate and add the specific constraints to the original audition.

```json
{
  "motions": ["inbox/sequence.npz"],
  "expectedSources": {"inbox/sequence.npz": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
  "groundMetres": 0,
  "phases": [
    {"startFrame": 0, "endFrame": 60, "intent": "walk", "criteria": {"stepsMin": 2, "stepsMax": 2}},
    {"startFrame": 60, "endFrame": 120, "intent": "run"},
    {"startFrame": 120, "endFrame": 180, "intent": "stop"},
    {"startFrame": 180, "endFrame": 240, "intent": "turn", "criteria": {"turnMinDegrees": 65, "turnMaxDegrees": 105}},
    {"startFrame": 240, "endFrame": 300, "gesture": "wave", "hand": "right"}
  ],
  "suggestTimeMap": {"startFrame": 120, "endFrame": 240, "maxRootOffsetMetres": 0.35}
}
```

- Check only 1 complete 30 fps human motion and 1 phase whose `intent` is `stop`. You must bind all source digests and provide the ground. The authorization window is at most 240 frames and must fully contain the braking phase and leave time for recovery afterward. The offset limit must be greater than 0 and at most 1 meter. When the whole clip exceeds 600 frames, still audition as usual, but do not trial-compute an extra mapping.
- To save computation, do not trial-compute when the starting speed is below 0.6 m/s, the speed reduction is less than half, the final-segment speed is below 0.3 m/s, or the braking evidence is already sufficient. Address a single braking problem first. If other phases already have conflicts, are missing targets, or have other unmet hard conditions, resolve them first. You may try to correct the braking phase itself when its `endSpeedMax` or `brakingMinFraction` is not met.
- Consider a hold only when the braking phase is at least 30 frames and a single continuous double-foot support of at least 3 frames occurs around 8 frames before to 3 frames after the end boundary. Use the midpoint of the first stable interval of footfalls as the reference, and trial-compute with a 6-frame short hold and different progressive time-scaling curves. Evaluate at most 6 mappings, reuse the original motion skeleton data, rebuild the trial pose only once for each mapping, and do not load a model. The motion, arms, and body in the original clip also pause together.
- Perform one full re-evaluation only when the local guard passes, root displacement is within the authorization, braking evidence rises to `supported`, the score improves by at least 10 points, the final-segment speed drops by at least 20%, and the deceleration ratio does not decrease. The re-evaluation keeps all original hard conditions, phases, and gesture requirements. Do not give a mapping if any condition conflicts, evidence is insufficient, or the motion or gesture grade worsens. Empirical screening values are used here; natural motion or physical stability is not guaranteed.

In the receipt `rlink.audition.timeMapSuggestion`, `sourceSha256`, `phaseIndex`, and `authorization` bind the original clip, phase, and authorization. `trialCount` records the number of trial computations, and `rechecked` states whether the original conditions were fully re-evaluated. Reproducible `timeMap`, `before`, `after`, and `trialStatus` exist only when `status` is `proposed`. The suggestion describes only the predicted result; the original clip's status, recommendation number, and file contents do not change. `reviewRequired` is always true.

If it is `unavailable`, do not automatically increase the count or relax conditions. `other_conflict` means resolve other conflicts first, `constraints_unmet` means the full re-evaluation failed, `guard_rejected` means local metrics degraded or support evidence is insufficient, and `offset_limit` means displacement exceeds the limit. Only after an explicit suggestion is obtained should you consider calling `motion_compose` separately once with the same source digests and ground. Verify `outside_unchanged` and `time_map_guard`, then re-evaluate the new master under the original conditions and review it. Do not treat the trial computation as a completed delivery.

## Resting hands on the thighs after sitting down

Use `layers.seatFit=true` in `motion_keyframe` to try a different seat depth while keeping explicit hand targets. For wrist adjustments alone use `layers.lapFit` with `left`, `right` or `both`. Specify world-space hand positions, palms down and the finger shape. Leave the wrist angle free and allow a quiet final second.

From rules 58, combine the trials with `"layers":{"seatFit":"linkedHands","lapFit":"both"}` to permit small changes to free hand positions. Check `keys.seatFit` first, then `kept`, `seatKept` and the reason in `keys.lapFit`. The trial can retain a verified seat even if the wrist proposal fails. Lost backrest contact may cause both adjustments to be declined. Resubmit the full input to repeat the solve. A few position keys omit the descent and arm transitions.

From rules 60, a standalone seat trial also checks existing backrest proximity at frames and half frames. For a refusal caused by the backrest, `solid` still names the seat. Read `backSolid`, `beforeGapMetres` and `trialGapMetres` to compare the same instant. The optional `backNear` note identifies at least six quiet final frames near a fixed backrest. It uses upper-body skin vertices. A triangle between them can still intersect the top edge. Check a side close-up before leaning back. Shallow sitting and preparation to rise often need space.

## Reading local repair trials

From rules 57, `keys.repairTrials` refers to `keys.interaction.worst` by the zero-based `worstIndex` and identifies the body part, frame and `trialState`. Only `improved` reports a successful whole-take trial. Compare the two values and unit in `tried`, then verify a new submission. With `insufficient` the tested edits fell short of a one-third reduction. With `regression`, a local improvement made another problem worse. An `unverified` trial is inconclusive. The original take never applies these trials.

When a `way` proposal could not be fully checked, inspect `unverifiedWays` in `view="focus"`. Its receipt omits the suggested `write` poses. Check the fields and frames in `wayRequests`, then retry that reach separately.

## Lifting a box off a shelf

Use a full `motion_keyframe` take with a fixed level shelf, a rigid box and a `held.palmPose` through the last frame. Specify the intended underside contact, support and destination with `taskChecks`. From rules 56, four `graspFit` modes can try a new path for the receiving hand, including finger and palm controls and extra hand keys. The original take is always delivered separately.

- With an authored box path, use `pickup` to preserve the object keys. Use `delayLift` only if a later vertical lift is acceptable. It keeps the horizontal path and the pickup position.
- Without an authored path, `draw` permits adding a pull towards the edge. Use `restage` only if the starting position of the box may also change.

Inspect the trial in `kimodo_status` with `view="focus"`, then read `alternatives.graspFit` with `view="edits"`. Only a recommendation includes a complete `candidate` to submit as a fresh `motion_keyframe` request. Compare the scores, warnings and frames of palm support in `before` and `after`. Check `edits` for changes through pickup. Wrist interpolation can still shift the carried box. Read `carry` for the peak centre displacement, its frame, the final displacement in millimetres and the maximum turn difference in degrees.

`transfer` checks the geometric centre against measured support at quarter-frame intervals. It combines the supporting shelf patch and palm contact points up to pickup, then uses the palm alone. `exportTransfer` rechecks at the precision of the saved object tracks before a recommendation. The test cannot establish stability under gravity and friction. Review the timing, wrist and elbow in side and close hand views.

## A one-handed pinch

From rules 59, use `graspFit="pinch"` on a full take with one rigid hold through the last frame. Leave out hanging, levelling and `palmPose`. Key `fingers` at or just before pickup and keep one closing shape throughout the hold. Use `taskChecks.touches.onSolid` to choose the intended box when a prop has several parts.

The trial first tries finger edits. Without an authored object path or a previous offset, it can also suggest `held.gripOffsetMetres` (up to 20 mm) together with `held.gripApproach="pinch"`. The wrist moves earlier on approach and keeps its orientation. A free elbow can move. The original is preserved. Read the reason and peak shifts in `view="focus"`, then check `candidate` and `edits` in `view="edits"`. Only a recommendation supplies a full request to resubmit.

Each held frame needs facing thumb and finger patches on the same part within 5 mm, with normals at least 150° apart and at most 2 mm of sampled hand penetration into that prop. For each opposing digit, `before.thumbPairs` and `after.thumbPairs` give the frame count, peak distance between rig tips in metres and its frame. Counts may overlap. For a pinky-only opposition, review the hand close-up at the suggested frame to judge the stretch. Geometry cannot establish force or comfort.

## Resubmitting a verified grip suggestion

From rules 61, open `kimodo_status` with `view="edits"` and look for `alternatives.graspFit.shortRequest`. This option is for a fully tested, recommended change with a self-contained candidate in the current studio under the current rules. When space allows, `view="focus"` also lists it under `resubmit`.

Review the edits and the problem frames first. To accept the complete suggestion, pass the `shortRequest` object unchanged to `motion_keyframe`. Leave its single frame-zero placeholder intact. The engine resolves the full candidate, validates and solves it as a new job, and preserves the original. You can supply a wait time, priority and a fresh idempotency key. Edit the full `candidate` to customize the motion. Also use the full candidate in a different studio, with an older receipt or if a file is missing.

Before using `motion_plan`, check `planNeedsSupport`. A manual pose may run without an explicit declaration of weight-bearing parts. The note gives the first missing field, its frame and a count. The edits view lists all affected frames. Set `support` in the full candidate according to the intended action before planning. An empty list means flight.

## Two-hand grip distance

`motion_audition` supports `"criteria":{"grip":{"distanceMetres":0.42,"toleranceMetres":0.03,"startFrame":12,"endFrame":48}}`, checking the distance between the palms in a frame window that excludes the right endpoint. This example requires the distance to stay between 0.39 and 0.45 meters. The grip distance result is unknown when reliable coordinates for either palm are missing or the frame window is not fully covered.

When `kimodo_info.rlink.capabilities.gripSweep` is true, in addition to sampled frames it also computes the minimum distance as the palms move along their respective linear trajectories. This can detect segments where the palm distance passes at the frames before and after but the palms intersect in between. `metrics.gripErrorMetres` is the maximum absolute error, `gripPeakFrame + gripPeakFraction` gives the peak time, and a nonzero fractional part represents an inter-frame peak. Palm distance does not represent palm orientation, finger grip, or the actual force on an object.

## Check whether the character actually reaches specified positions along a path

After confirming `kimodo_info.rlink.capabilities.trajectoryXZ` is true, you can specify hard position conditions in `criteria.trajectoryXZ` of `motion_audition`. The example below requires the character to pass through three positions at frames 12, 30, and 59, and remain close to the polyline obtained by interpolation by frame number throughout this interval. The character can move in any direction.

```json
{
  "motions":["inbox/move-a.npz","inbox/move-b.npz"],
  "sourceFps":30,
  "criteria":{"trajectoryXZ":{
    "mode":"linear",
    "toleranceMetres":0.08,
    "points":[
      {"frame":12,"x":1.5,"z":-0.6},
      {"frame":30,"x":0.7,"z":-0.6},
      {"frame":59,"x":0.7,"z":-1.9}
    ]
  }}
}
```

- `points` accepts 1 to 64 target points with strictly increasing source frame numbers. Frame numbers can be integers from 0 to 9599; the actual range depends on the length of the readable source clip. `sourceFps` declares the source clip frame rate; do not resample during localization. X and Z are master world coordinates with Y up, in meters, each from −10000 to 10000. Keep the original starting point and coordinate axes. Do not automatically align, flip, scale, or assume the character faces +Z. If the scene uses another origin, direction, or units, first convert the targets to the master coordinate system.
- `keys` checks only explicitly given frames. To check only the endpoint, supply only one point. `linear` performs piecewise linear interpolation on X and Z according to the frame numbers of adjacent points, checking frame by frame the closed interval from the first point to the last point, without extrapolation. With one point, the two modes are equivalent. This check does not inspect Y height, between-frame curves, or clearance for individual character parts; you can add `space`, `scene`, or `carriedBox`.
- Acceptance uses `root_positions` of the final NPZ, i.e. the root translation used with the original local rotations in forward kinematics (FK). In `constraints` of `kimodo_generate`, `type="root2d"` entries use `smooth_root_2d` to specify generation conditions. The `smooth_root_pos` saved in the NPZ is also a smoothed trajectory. Neither proves that the final clip's root node has reached the exact position. Footfalls and center-of-mass sway may cause measured positions to deviate from the smooth target; even if the key points are accurate, the path may detour between two points.
- `metrics.trajectoryErrorMetres` is the maximum Euclidean distance between the measured XZ and the target at the same frame, frame by frame. `trajectoryPeakFrame` is the first frame with the maximum error. `trajectoryMeasuredFrames` is the number of checked frames. An error greater than `toleranceMetres` (allowed 0 to 1000 meters) triggers `review_trajectory`; `issues[].frames` gives the right-open interval for the peak frame. A tolerance of zero requires strict numerical equality; consider file precision and performance needs. If a target extends beyond the clip length, this check is `inconclusive`; error and peak frame are null, the count is zero, and an incomplete path is not passed.

When measuring a 60-frame SOMA walking sample, using the original first and last coordinates as targets gives a `keys` error of zero. With the same two points under `linear`, frame 13 deviates from the straight path by about 10.38 centimeters. When the sample's own smoothed trajectory is used frame by frame as the target, the maximum difference between the actual root translation and that target is about 8.68 centimeters. The examples illustrate different acceptance criteria; project tolerance is determined by the specific shot.

## Carrying a prop through a narrow space

After confirming `kimodo_info.rlink.capabilities.carriedBox` is true, `criteria.carriedBox` of `motion_audition` can measure a carried prop passing obstacles. The example below checks a box offset 0.3 meters forward along world +Z from the midpoint of both palms passing between two door posts. Collision of the character itself requires a separate `space`.

```json
{
  "motions":["inbox/carry-a.npz","inbox/carry-b.npz"],
  "criteria":{"carriedBox":{
    "anchor":"both-hands",
    "sizeMetres":[1.18,0.28,0.36],
    "offsetMetres":[0,0,0.3],
    "startFrame":2,
    "endFrame":58,
    "obstacles":[
      {"boxMin":[-0.95,0,1.75],"boxMax":[-0.23,2.1,1.95]},
      {"boxMin":[0.73,0,1.75],"boxMax":[1.45,2.1,1.95]}
    ]
  }}
}
```

- `anchor` can be `left-hand`, `right-hand`, or `both-hands`. The prop center is the selected palm or the midpoint of both palms plus the world-coordinate offset. `sizeMetres` is the full size of the axis-aligned box; `offsetMetres` and `toleranceMetres` default to zero. `obstacles` accepts 1 to 24 static axis-aligned boxes. The time window uses source frames `[startFrame,endFrame)`; when omitted, check the entire clip.
- The prop orientation is fixed; the check examines sampled frames and straight-line translation trajectories between adjacent frames. If `metrics.carriedBoxPenetrationMetres` exceeds tolerance, it triggers `review_carried_box`; `carriedBoxPeakFrame + carriedBoxPeakFraction` locates the collision. `carriedBoxObstacle` corresponds to the obstacle number starting at 1. If evidence for palm position or the time window is insufficient, leave it unknown. You can separately set `criteria.grip` to check the distance between both palms. This check does not simulate finger grasp, prop rotation, or mesh shape.

On the development side, use the 60-frame SOMA 77 walking sample validated in this round to run `python verify_carried_box.py --editor <Godot> --source <NPZ> --output <new-directory>`. The script's path and doorpost assertions are specific to this sample; after switching to another motion, reset them for the actual scene.

## Use project-approved same-skeleton motion to assist selection

After confirming `kimodo_info.rlink.capabilities.referenceProfile` is true, you can pass a project-approved `reference` in `motion_audition`. This NPZ is independent of the 1 to 12 candidates. The reference and all candidates share `sourceFps` (default 30) and ground height. Replace the example digest with the SHA-256 of the actual reference master. For production re-evaluation, it is recommended to bind the digests of all candidates as well.

```json
{
  "motions":["inbox/walk-a.npz","inbox/walk-b.npz"],
  "reference":"inbox/approved-walk.npz",
  "expectedSources":{"inbox/approved-walk.npz":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
  "sourceFps":30,
  "groundMetres":0,
  "criteria":{"speedMin":0.4,"speedMax":1.6},
  "biomechanics":{"activity":"walk","style":"neutral"}
}
```

- The reference path must be within an authorized local workspace and is verified once at submission and once when the job leaves the queue. The reference cannot also be a candidate; the same content under a different name is also rejected. The receipt's `sources` lists all candidates first and the reference last. Re-evaluation only computes features and ranking; it does not generate motion, copy reference poses, write back to the master, or trigger another sampling run.
- First check `audition_constraints` and each candidate's `eligible`. The reference does not change the result of any hard gate. Within the same acceptance status, list comparable candidates first, then sort by `selectionScore` in descending order; break ties by the original order. `score` retains the original style score. When both scores are available, `selectionScore` is 65% of the original score plus 35% of the reference similarity. When only one score is available, use that score. When both are unknown, it is null. When no reference is specified, keep the existing receipt and ordering.
- `rlink.audition.reference` provides the reference identity, `status`, and `angles`. One joint per row, as defined in the next section; `p05Degrees`, `p50Degrees`, and `p95Degrees` are the 5th, 50th, and 95th percentiles, and `spanDegrees` is the continuous span between the two outer percentiles. For twist, compute quantiles on the continuous angle, then wrap back; a first value greater than the last means the interval crosses ±180°. Omit angles without evidence. Do not write such a wrapping interval directly into a single-segment joint limit.
- For each candidate, every entry in `reference.components` is 0 to 100; higher is closer to the reference. `pose` compares joint angle distributions (24%), `dynamics` compares range of motion and angular velocity (26%), and `tempo` compares duration, speed normalized by leg length in the hip reference frame, turning, and vertical movement (22%). `phase` compares motion progression (20%), normalizing duration to 49 time points; all joints share the same time offset, without cyclic frame padding. `phaseOffsetFraction` is the candidate's delay fraction relative to the reference, ranging from −0.125 to 0.125; a positive value means the candidate is later. `support` compares the order and proportion of two-foot support (8%); when continuous support is missing, it returns null and renormalizes by the remaining weights.
- Start point and world orientation do not participate in pose similarity. Only identical SMPL-X 22 or SOMA 30 and 77 skeletons are compared; joint order, topology, and neutral bone-segment proportions are checked. Standard Kimodo skeletons are used; this cannot prove that the character's body shape after retargeting matches the original motion. When it is known to come from a 15-point estimate, key measurements are missing, there are fewer than 6 frames, or the percentile span of every measurable joint is less than 1°, the style reference returns `inconclusive` and `reason`. It does not treat a stationary pose during translation as a high-scoring motion.

The agent should first confirm that the character, motion intent, and scene task are consistent, then read a few quantiles for relevant joints. For example, in an approved walking sample, the left elbow flexion 5th to 95th percentile is about 22.3° to 38.5°, and the shoulder girdle yaw relative to the pelvis is about −9.6° to 8.9°. Based on performance requirements, these observations can be converted into `kind=soft` preferences for the next round. Percentiles inherently omit a few frames at both ends; they cannot automatically infer anatomical limits, hard joint gates, or whether the story requirement is met. When contact, stopping, turning, or safe clearance is required, still state the task conditions and confirm in the final review.

## Reuse approved poses and seams

After confirming that `kimodo_info.rlink.capabilities.pinTargets` is true, you can specify a reviewed 30 fps SOMA 77 master and 1 to 16 `sourceFrame → targetFrame` frame pairs in `criteria.pinTargets` of `motion_audition`. It is a hard condition: compare, group by group, the candidate pose at `targetFrame` with the master pose at `sourceFrame`. It is suitable for checking whether a revised clip still matches the key poses of the original clip, or the seam direction and speed of a join segment. This check does not generate or rewrite any motion.

```json
{
  "motions":["inbox/revise-a.npz","inbox/revise-b.npz"],
  "expectedSources":{"inbox/original.npz":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
  "criteria":{"pinTargets":{"source":"inbox/original.npz","keys":[
    {"type":"fullbody","sourceFrame":0,"targetFrame":0,"maxDistanceMetres":0.01,"maxRotationDegrees":1,
     "join":{"order":"source_then_target","maxVelocityGapMetresPerSecond":0.05,"maxAngularGapDegreesPerSecond":30}},
    {"type":"right-hand","sourceFrame":64,"targetFrame":64,"maxDistanceMetres":0.02}]}}
}
```

- The source NPZ must be bound to a SHA-256 in `expectedSources` and is verified once at submission and once after queue completion. A source can also be a candidate. If it is not a candidate, it appears in the receipt `sources` after all candidates and before `reference`. Recognized estimated poses (job outputs under `jobs/` and JSON estimation results) cannot be used as sources; estimation results copied to other locations cannot be recognized automatically, so do not use them as sources. Both source and candidate must be 30 fps; if `sourceFps` is not 30, reject the request.
- `fullbody` compares the world coordinates (maximum deviation) and local rotations (maximum angle) of all 77 joints; you must provide `maxRotationDegrees`. `left-hand`, `right-hand`, `left-foot`, `right-foot` compare only the world coordinates of the corresponding palm or ankle and cannot set an angle. At a given `targetFrame`, there can be only one fullbody group, or hand and foot groups that are all different.
- `join` compares linear velocity over one adjacent-frame interval (fullbody also compares angular velocity in the parent coordinate frame). `source_then_target` means the master comes first and the candidate joins after it: compare the master `sourceFrame-1 → sourceFrame` against the candidate `targetFrame → targetFrame+1`. `target_then_source` is the opposite direction. A seam with the opposite direction but the same speed will not be judged as passed. When an adjacent frame falls outside the clip, the group is `inconclusive`.
- Each group is judged separately: `passed`, `failed` or `inconclusive` (with `reason`: `outside_clip`, `missing_neighbour`, `missing_evidence`, `estimated_source`, `unsupported_rig`, `unsupported_rate`). When evidence is missing, all measurements are null and the group will not be passed. Per-group results are in the candidate's `metrics.pinTargets`. A group that does not pass produces an issue item with `metric=pinTargets`: `pin` is the group index (starting from 0), `quantity` is the first quantity that exceeds the limit, and `frames` is the frame range on the candidate that should be reviewed. Groups with insufficient evidence have `frames` as null.
- `rlink.audition.pinTargets` records the source digest, frame count and requested frame pairs. Before the receipt is published, the status and eligibility are rechecked against each group's values and limits. Use it only for the whole clip; per-phase `phases[].criteria` does not accept this condition. Global translation and hand–prop contact must still be constrained separately with `targets`, `criteria.grip` or `carriedBox`.

## Joint angles, support timing, and style preferences

After confirming `kimodo_info.rlink.capabilities.biomechanics` is true, pass `"biomechanics":{}` to enable measurement. Results from `motion_analyze`, `motion_compose`, and `motion_loop` include `biomechanics.angles`; generated and edited masters carry a compact summary. All positions use Y-up master world coordinates. Angles are in degrees, frame numbers start at 0, and analysis is anchored to absolute frames in the source file.

| metric | Measurement method |
| --- | --- |
| `leftElbowFlexion`, `rightElbowFlexion`, `leftKneeFlexion`, `rightKneeFlexion` | The angle between two adjacent bone vectors. Straight is 0°; this reflects only the amount of bending and cannot identify reverse bending from this value alone |
| `trunkLean` | The angle between the direction from the hip midpoint to the shoulder midpoint and the world up axis |
| `pelvisTilt`, `shoulderTilt` | The signed elevation angle of the line from the right joint to the left joint relative to the horizontal plane. Positive when the left side is higher |
| `shoulderPelvisYaw` | The relative rotation angle in the horizontal plane from the hip line to the shoulder line, positive per the right-hand rule around world +Y. Unknown when the projection nearly vanishes |
| `lowerSpine`, `middleSpine`, `upperSpine`, `neck` plus suffix `Swing` or `Twist` | The three trunk segments and neck are measured independently to prevent total angles from cancelling each other when upper and lower segments twist in opposite directions |
| `left` or `right` plus `UpperArm`, `Forearm`, `Wrist`, `Thigh`, `Shin`, `Ankle`, then `Swing` or `Twist` | For example, `rightForearmTwist`. Use the direction from that joint to its distal child joint in the neutral skeleton as the axis, and decompose the local rotation into swing and twist around that axis. For the wrist, prefer the middle finger direction as the reference. Left and right axes point in different directions, so signs cannot be compared directly across sides |

- Local rotation satisfies `R = swing × twist`; swing is the unsigned included angle, and twist lies in `[-180°,180°)`. `minDegrees` and `maxDegrees` preserve signed values. `spanDegrees` first unwraps angles on each continuous valid signal segment, then takes the maximum span. An adjacent change from 179° to −179° is 2°. Hard limits compare signed values directly; avoid representing an allowed interval with a min and max that cross the wrap boundary.
- `maxChangeDegreesPerFrame` is the maximum adjacent angle change, `peakSpeedDegreesPerSecond` is that value multiplied by the sample rate, and `changePeakFrame` and `speedPeakFrame` refer to the later frame of the adjacent pair. `peakAccelerationDegreesPerSecondSquared` measures angular acceleration from the difference between two consecutive changes. `peakReversalDegrees` takes the smaller of the two change amounts on either side of a direction reversal, then takes the peak across the segment. Do not compute speed across gaps when frames are missing.
- SMPL-X 22 lacks a distal wrist reference; G1 does not use the human angle definitions. When local swing is near 180°, twist decomposition around the axis may not be unique. Local swing and twist from a traceable 15-point estimated skeleton remain unknown, so they cannot be used to confirm the original character's twist. Check `measuredFrames`, `reason`, and null. The reference for `angles` comes from the neutral pose of the current skeleton; after retargeting, recheck the target character.
- In `support`, `leftFraction`, `rightFraction`, `doubleFraction`, and `airFraction` count the fractions of frames with left-only support, right-only support, double support, and no detected support, respectively. `runs` lists at most the first 48 intervals; `truncated` indicates whether the remaining intervals were omitted. Support is inferred from ankle and toe velocity and height. When there is no sustained evidence or only sparse evidence, the fractions are null. No detected support does not directly prove airborne motion; running, jumping, and dance can also have intended unsupported phases.

### How to interpret hard limits and preference scores

- `limits` has at most 24 entries. Each entry must explicitly set `kind` to `hard` or `soft` and specify at least one of `minDegrees`, `maxDegrees`, `maxSpeedDegreesPerSecond`, or `maxChangeDegreesPerFrame`. The same metric may have one hard limit and one soft preference. Hard limits are evaluated only against the project settings; missing evidence is `inconclusive`, and a confirmed violation is `failed`. With no hard conditions, the result is `measured`. `eligible` expresses eligibility for this item's hard threshold; check other scene or motion conditions separately.
- Soft preferences affect only candidate comparison. `weight` ranges from 0.1 to 10. `score` ranges from 0 to 100 and deducts for smoothness of motion changes, local reversals, performance intent, and input preferences. When an explicit preference lacks usable evidence, no score is provided. `deductions` lists the deduction for each part; `highlights` lists at most 4 entries. Compare candidates with the same character, intent, and conditions. The score has no medical meaning; final performance quality is confirmed by manual review.
- `activity` can be `general`, `idle`, `walk`, `run`, `turn`, `stop`, `jump`, `slide`, `interaction`, or `dance`. `style` can be `neutral`, `restrained`, or `expressive`. Slow walking can use `walk` with acceleration conditions. `slide` and `interaction` do not impose a gait or contacts; sliding usually does not enable foot locking. Interaction must specify hand targets, space, and prop relationships.
- When reviewing walking, check alternating left and right support, knee flexion and extension, and relative rotation of the pelvis and shoulder girdle. When checking a sudden stop, focus on final-segment speed, support transitions, and whether the turn occurs at a reasonable position. When checking a reaching motion, check the four phases: approach target, contact, hold, and leave. Performative turns, deliberate sliding, or jumps must be judged together with intent. For in-place loops, treadmills, or moving platforms, first confirm the world coordinates used for measurement.

### Bounded local joint correction

Pass at least one explicit hard limit in `motion_compose` or `motion_loop`, then set `"repairBiomechanics":true`. To correct an existing motion, use the following request. No model inference is required.

```json
{
  "clips":[{"source":"inbox/walk.npz"}],
  "biomechanics":{"activity":"walk","limits":[
    {"metric":"leftElbowFlexion","kind":"hard","maxDegrees":42}
  ]},
  "repairBiomechanics":true,"blender":false,"unreal":false
}
```

Correction attempts only local limb swing, twist, flexion and extension, and single-frame reverse discontinuities that exceed the speed limit. Global angles without a unique local solution, as well as the spine and neck, are diagnosed only. Existing continuous motion is not slowed globally solely because its angular velocity is high. Retain the root trajectory, the first and last two frames of a loop, explicit hand and foot targets and their decay intervals, known leg support, scene contact windows and their blend frames, and spatial constraint frames. A single-joint correction is at most 5°, and the world displacement of any joint point is at most 8 cm. The algorithm rechecks hard conditions, ground, and displacement limits frame by frame, and reduces the change or rolls back if necessary.

Check `violationsBefore` and `violationsAfter` in `biomechanics.repair`. Each is counted separately per hard boundary and per out-of-bounds sample. `affectedFrames` counts the frames actually modified. `status=applied` means only that measured improvement exists. Final eligibility still depends on `biomechanics.status` and other constraints. Before applying, rerun `motion_analyze` on the new master to confirm peaks and residuals.

## Review by motion type

After confirming that `kimodo_info.rlink.capabilities.motionCraft` is true, you can pass `craft` in `motion_analyze`, `motion_compose`, `motion_loop`, and `motion_audition`. It finds faults by motion type like an animator: it points out which frames, what was measured, why it looks bad, and what to try first. When `craft` is omitted, all results are byte-for-byte identical to before.

```json
{
  "source":"jobs/0123456789abcdef0123456789abcdef/01/motion.npz",
  "groundMetres":0,
  "craft":{"types":["burst","transition"],"cueFrame":0,"impactFrame":34,"approved":"inbox/approved-punch.npz"}
}
```

If a motion has several attributes, list several types. The checks merge, so there is no need to force it into one category. All types first run the common checks. Type names match those used in motion planning.

All options are listed only in the `motion_analyze` parameter description. `motion_compose`, `motion_loop`, `motion_audition`, and `phases[].craft` accept the same object; the parameter description lists only the type names, to avoid carrying four copies of the description in every turn. The validation rules and error text of the four tools are identical.

**Use `burst` and `functional` only for motions that genuinely fit:**

- Use `burst` only for true strikes, throws, or kicks. Walking, sitting, opening a door, and squatting are not, and speed alone does not count.
- Use `functional` only for actions that respond to a cue or convey a signal, such as a hit reaction, a wave, or a signal. It is best to also give `cueFrame`.
- A wrong type produces a pile of useless hints. In testing, all 46 ordinary motions were labeled `burst`, and 44 were flagged. All were labeled `functional`, and 19 were flagged.
- When `burst` is declared but no clear strike is found, return only one `no_accent`, suggesting removing `burst` or specifying the part applying force and the impact frame, instead of checking anticipation, transfer, and recovery one by one. Of those 44, 14 are this case. When the motion does contain one very fast hand or foot movement, it is still checked as a strike, so you cannot rely on it to classify the motion for you.

| Type `types` | Acceptance focus | What can be measured now | What still needs visual inspection |
| --- | --- | --- | --- |
| All types | Robotic feel, correct weight | All joints starting and stopping together, constant-speed hands and feet, straight hand paths, mirrored arms, whole-body freeze, single-frame jumps, joints snapping straight, flat fingers. Whether the center of mass falls outside the feet, whether a follow step follows a lunge, whether airborne motion follows gravity, jump anticipation, landing cushioning, both feet off the ground | Facial expression, gaze, timing, deformation on the target character |
| `functional` Functional expression | Readability, accuracy, feedback speed | How long from `cueFrame` to the first visible motion and to the key pose, respectively. How long the key pose holds, and how far it is from the starting pose | Whether the meaning is right, and whether it is clear at a glance at game camera distance |
| `everyday` Everyday performance | Naturalness, subtle variation, watchability | Whether it is almost motionless, whether it jitters, whether the center of mass moves, whether the arms are symmetric, whether the same short segment repeats | Motivation, breathing, personality. Play ten times in a row to see what gets annoying |
| `burst` High burst | Anticipation, force transfer, peak, recovery | Counter-anticipation (hand pulls back, chest counter-rotates, center of mass sinks), peak order from hip to chest to upper arm to forearm to hand, whether the fastest frame matches `impactFrame`, how many frames the sudden stop takes, whether the body absorbs residual force after stopping | Impact feel; view at original speed with target, sound, and camera |
| `locomotion` Locomotion | Center of mass, gait, support foot, root motion | Footfall frames, left/right step timing ratio, step length estimate, body bob, whether a foot stays planted while moving, whether arm and leg swing on the same side | The weight and attitude of the walk, actual soles and ground |
| `loop` Loop | Start and end poses, velocity continuity, sense of repetition | Start/end pose difference, velocity jumps of each body part at the seam, one especially noticeable moment in a loop, whether a shorter repetition is hidden inside the loop | Play at least five loops in a row |
| `interaction` Interaction | Contact establishment, hold, release, target synchronization | Read contacts in `scene`: arrival speed, how many frames held in practice, how far it slides while held, whether it pops away in one frame on release | Palm orientation, finger wrap, whether the prop follows the hand. The target can only be a static point or box |
| `additive` Additive | Actual base pose, blend weight, different states | Blend the motion delta at the given weights onto one or two real base poses; report how far the feet are pushed and whether elbows, knees, and torso exceed common range | Layer masks, weight curves, and additive space in the engine. Only parent-local space is calculated here |
| `transition` Transition | Start and end poses, velocity continuity, natural connection | Velocity of each part at the first and last frames. When `previous` and `next` are given, compare pose difference and velocity difference part by part. During composition, also check each real seam for jumps and pauses | Cutting in from different moments of the previous motion in the engine |
| `multi` Multi-character | Causality, relative position, timing | Closest distance between the two, mutual clipping, facing, contact frames, and whether the other moves first, late, or does not react | Who leads, gaze, whether the reaction matches the force. Only two people at a time; bodies are treated as rough capsules |

Common options: `effector` specifies the hand or foot applying force; if omitted, it is determined automatically. `partner` is the other character's NPZ; `partnerAt` uses `position`, `yawDegrees`, `startFrame` to place it in the current motion's world coordinates. `bases` gives 1 to 2 base poses; `weights` gives 1 to 3 weights. If an option has no corresponding type that would read it, the request errors directly. `motion_audition` `phases[].craft` can declare types by phase; `loop`, `additive`, `multi` and references to other clips can only be written on the whole clip. In one audition, candidates plus the other clips referenced by `craft` total at most 12.

### How to read the results

The following is an excerpt from a real analysis. The clip is a partially redone squat. The hard ground-penetration check has passed, but from frames 44 to 86 both feet are about 22 cm off the ground:

```json
{
  "reading":"3 craft notes. They are suggestions, and passing numbers would not approve the performance. Watch the listed frames at playback speed.",
  "hardStatus":"passed","findingCount":3,
  "general":{"findings":[
    {"kind":"hovers","frames":[44,86],"value":0.222,"unit":"m",
     "why":"Both feet hang off the floor and the body does not fall.",
     "parts":["pelvis","left-leg","right-leg"],
     "try":"Lower the hips onto the feet or plant the feet again. If a seat, step or overhead grip carries the body, add its scene contact."}]},
  "look":[{"frame":65,"why":"nothing holds the body up"}],
  "versusApproved":{"decision":"keep_approved_until_a_person_decides","fixes":[],"introduces":["hovers","moves_in_lockstep"]}
}
```

- **Advisory only; does not participate in approval.** The number and content of findings do not change any hard check or `eligible`, and do not directly participate in candidate ranking. The only indirect effect comes from declaring `burst`: it may raise the soft score `biomechanics.score`, see "A sharp stop is a strength" below. When a hard check fails, the first sentence of `reading` requires fixing the hard issue first. `craft_review` in the receipt is always `not_verified`.
- **No findings does not mean pass.** Every type includes `needsEyes`, which states what still requires review by a person or an agent that can view images. `look` lists at most 8 frames. Look at these frames first, then watch the full clip at normal speed.
- **A sharp stop is a strength.** After declaring `burst`, a crisp stop is written into `keep`, to remind later steps not to smooth it out. The original `biomechanics.score` penalizes the stop and rebound as roughness; after declaration, it skips up to about 0.6 seconds before and after the impact, and the skipped frames are written to `biomechanics.accentFrames`. This score can only go up, not down. When selection also uses `biomechanics`, hard checks, `eligible`, and `eligibleCount` do not change, but sorting within the same acceptance state uses the corrected score, so `recommendedIndex` may therefore change to the crisper version. Hard angle limits and the remaining periods are calculated as usual. If the accent is not clear, do not skip; `burst` must not be used to mask jitter.
- **Fix only the broken parts.** Findings include `parts` and `frames`; use `bodyPart`, `replaceRange`, or a single-part target to make changes, and leave other parts unchanged. After `approved` is passed, `versusApproved` lists what the new version fixed, what it newly introduced, and which parts and frames changed. The conclusion is fixed as keeping the approved version; a person decides whether to replace it.
- **Anything not measured is stated.** `coverage` has only `partial` and `not_covered`. When `scene`, `bases`, or `partner` is missing, the corresponding type is `not_covered` and states what needs to be added. When G1, video-estimated pose, a clip shorter than about 0.27 seconds (8 frames at 30 fps), invalid values, a specified frame outside the clip, or another clip referenced by `craft` cannot be used, the entire result is `unavailable` with a `reason`, and the motion edit is delivered as usual.
- **Ground and time.** After `groundMetres` is passed, the real ground is used to judge whether the feet are planted; a fully airborne clip is also reported. When it is not passed, the lowest foot in the whole clip is used to estimate the same ground, so a fully airborne clip cannot be detected. When weight is borne by a seat, footrest, or overhead grip, state it in the contact in `scene`; the corresponding frames are no longer reported as airborne. Contacts such as a hand on a door handle only waive the unstable-center-of-mass finding and do not mask being airborne. Abrupt-change thresholds are calculated as one thirtieth of a second, so conclusions are basically the same for 60 fps source files and 30 fps. After 46 generated motions were interpolated to 60 fps, 138 comparisons were made: 135 had exactly the same finding types, and the other 3 each differed by one finding, all on deliberately misreported `loop` or `burst`.
- **Impact frame.** If the fastest frame falls at `impactFrame` or within about 0.07 seconds before it (2 frames at 30 fps), it counts as aligned. When `impactFrame` is wrong, the real impact in the clip is still found, and `peak_misses_impact` is reported.
- **Contact.** Whether contact occurs is judged only by the `toleranceMetres` written in `scene`; it is not relaxed, so it agrees with the conclusion of `scene_constraints`.
- **Local comparison.** When `motion_analyze` looks at only a part of the clip, `approved` also uses only the same frames for comparison.
- Each check has at most 4 findings, at most 2 of the same kind; any excess is counted in `moreFindings`. Selection and master receipts use a shorter version.

### Basis and limits of the thresholds

The thresholds were tuned on real clips. 46 generated motions (sitting down, standing up, opening a door, getting in and out of a vehicle, walking, running, jumping, sudden stops, dancing, etc.; one of which is a partial redo) were checked by their respective types: 41 had no findings, and the remaining 5 had 7 findings in total. Drawing 249 fake seams arbitrarily within these clips produced seam findings in 7%. Randomly cross-fading unrelated motions 120 times flagged 82% for a jump or pause. All 40 hard cuts were flagged. Artificial bad cases such as linear interpolation between two poses, fully synchronized joints, slow floaty jumps, and mirrored arms are locked by `test_motion_craft.py`.

The existing assets contain no real punches, kicks, or throws; the `burst` thresholds have been verified only on artificially constructed punching motions. A combo recognizes only the fastest hit at a time; check the rest in stages. The center of mass is estimated from average adult body-segment masses, with an error of a few centimeters. Generated SOMA 77 motions keep the fingers in a fixed relaxed hand pose; when `fingers=constant_pose`, grip can only be checked on the target character. Hand rotation alone and the face are outside the measurement scope.

## Gait alignment and loop creation

### Several takes of one movement

Add `"versions":{"count":4,"seed":1,"loop":true},"glb":true` to a `motion_keyframe` request. Choose 2–8 takes. The seed defaults to 1. Omit `loop` for ordinary takes. For in-place loops start and end in the same stance. Leave room to rest at both ends. The period is `(frames-1)/30` seconds and `result.repeatSeconds` gives the joint repeat. A released prop can reset when the character repeats.

Use `"vary":["tempo","side"]` inside `versions` to limit the changes. The full list is `tempo` (0.88–1.15×), `pause`, `side`, `depth`, `gaze`, `feet` (unspecified stance) and `poses` (hold a free key). A side in a pose name, a check or an asymmetric scene prevents mirroring. Holds, contacts and checks follow the timing. Each take gets up to three retries. `result.distances` compares all 77 joints at 101 equal phases after matching the initial hips and heading. The 4 cm minimum is a working estimate. Look for failed or similar takes in the first lines of `kimodo_status`.

Compare columns in `sheet.png`. Each numbered folder has its own `motion.npz`, request and checks in `edit.json`. With `glb`, each folder also has a skinned `motion.glb` with props. The job's `motion.glb` holds all character clips on one rig. Use full CPU poses without `draft` or `between`. A base edit keeps its timing and cannot use `versions.loop`.

### Aligning clips and closing one take

`motion_compose` supports setting `phaseSearchFrames` within the original overlap segment (default 0, maximum 30). It selects the fade-in and fade-out period based on both sides' predicted support feet, pose, and speed difference, preserving the interval length and source mapping. The seam's `phase.startFrame` and `phase.endExclusive` record the actual blend interval. `scoreBefore` and `scoreAfter` are only used to compare windows within the same seam. A separate `boundary` contains the peak values for the one frame on each side outside the seam, to help locate boundary jitter. Use `expectedFrames` to lock the output length of the whole segment.

`motion_loop` creates a loop from a single NPZ. The following example requests a 61-frame final clip, allows removing up to 8 frames from each side, and preserves horizontal movement. Use `expectedSources` to fix the original motion version.

```json
{
  "source":"inbox/walk.npz","startFrame":0,"endFrame":72,
  "loopMode":"travel","searchFrames":8,"blendFrames":10,
  "expectedFrames":61,"blender":false,"unreal":false
}
```

- `searchFrames` supports only 30 fps input. If omitted, no trimming is done. The search compares the start and end poses, support, speed, and height. The report lists the number of trims and candidate windows. `rlink.timeline.requestedRanges` keeps the source ranges from before the search; `ranges` are the parts actually used. Generation is rejected when the search range cannot satisfy the length.
- `blendFrames` is the smoothing range at each end (at least 3 frames; the two ends must not intersect). It uses relative rotation correction and matches the start and end speeds. You can also pass `loopMode` and `loopBlendFrames` directly to `motion_compose` to create a loop for the whole segment. In that case, the regular `blendFrames` still represents the seam overlap range.
- With `loopMode` set to `travel`, horizontal displacement is preserved. `inPlace` subtracts horizontal travel from the root trajectory over time. In the latter case, the support feet move relative to the world ground, so check them against the character's movement speed. `loop.swayMetres` is the largest horizontal range over which the body leaves its place; above 0.15 m, `warnings` mentions it. `profile.horizontalPathMetres` adds up the path of every sway and is not a displacement. UE-exported `rootMotion` is set separately; for an in-place loop it defaults to `pelvis`: the root bone stands still and the sway is on the pelvis.
- The last frame of the source window is the first pose of the next round, so the window should end on the frame that repeats the first. If the clip already closes, take all of it and the motion stays as it is; with one frame less, the last poses are bent toward the first frame. If there is no such frame, use `searchFrames` to let the engine find one. The reported `periodFrames` is always 1 less than the window frame count.
- A loop includes one terminal keyframe. 61 frames at 30 fps have a period of 60 frames, or 2 seconds. When chaining loops, remove the duplicate boundary. Check the rotation, foot position, contact, and speed difference of `loop.before` and `loop.after`. Endpoint matching cannot rule out distortion within the transition region. Review several frames before and after.
- To play a loop several times, write `repeat` (2 to 20) in its clip in `motion_compose`: `{"clips":[{"source":"jobs/<id>/motion.npz","repeat":5}]}`. Every round starts exactly where the last one ended, without a blend, lost frames or drift, `(frames-1)*repeat+1` frames in all. The clip must close, else the request is refused and says how far apart the ends are. Joining a loop to itself with `blendFrames` loses frames and slowly turns it, and `warnings` says so.

## Whole-segment speed change and carrying objects

For "20% faster, everything else unchanged", use `speed` in `motion_compose`. It is set in one item of `clips`, with a range of 0.25 to 4. 1.2 means 20% faster; 0.5 means half speed.

```json
{"clips":[{"source":"inbox/walk.npz","startFrame":10,"endFrame":91,"speed":1.25}],"blender":false}
```

- Select the segment with `startFrame` and `endFrame`, then change its speed. For a 30 fps source without `repeat`, the frame count before blending is `round((frame count-1)/speed)+1`. Rounding can leave the last source frame unsampled. Rotation uses spherical interpolation, position uses linear interpolation, and fingers are resampled too. Setting `speed` to 1 is the same as omitting it.
- It can be used with multi-segment joins, blends, and loops. Each segment has its own `speed`. Frame numbers in `targets`, `scene`, and `craft` are output frame numbers.
- Contact and footfall are recalculated from the output motion. A planted foot remains planted after linear resampling, with a deviation of less than 1 mm.
- Hand position windows left by the previous job are converted to output frames according to `speed`.
- `speed` cannot be used with `timeMap`. If both changes are needed, make two calls. `searchFrames` also requires `speed` to be 1. Search first, then change the speed of the result.
- If the frame count is outside 3 to 3600, the request is rejected with a prompt to adjust `speed` or the selected segment.

Objects held in the hands in a `motion_keyframe` job are carried by `motion_compose` and `motion_loop` into the new job's `objects.json`.

- For frames where an object is held by a hand, pelvis, or chest, it remains in the same position in the same hand. Segment selection, speed change, resampling, loop closure, and join blends do not change this. Its position and orientation in the hand differ from the source job by less than 2 mm and 1 degree.
- For frames where no hand holds the object, the object stays in the world. When the body's movement in the scene matches the source job, they stay in place. If `inPlace` was used, loop closure moved the body, or a segment was rotated to align, the result's `warnings` will name these objects. Re-place them with `scene`.
- If the same hand holds an object with the same name and the same length in the previous and next segments, it counts as the same object and is carried through. If its position in the hand differs greatly at the seam, `warnings` will explain. In all other cases, each follows the body only in its own segment and stays in place before and after. The same-named object in the next segment is renamed to `name-segment number`.
- A job that has been joined or looped can be joined or looped again, and objects in the hand still follow.
- Each object in the output `objects.json` has an additional `ownFrames`. `kimodo_review` can draw these objects without changing any parameters.
- If the output is not a 77-joint body, objects are omitted, and `warnings` will explain.

## Preserve the master motions and rebuild the review separately

Normal `kimodo_status` always re-verifies all published files. If previews, exchange formats, or auxiliary files are missing, first check the engine's `masterIntegrity` capability, then explicitly request the following scopes using the original job ID.

```json
{"id":"0123456789abcdef0123456789abcdef","scope":"masters"}
```

Master verification requires the original delivery record to be complete, and re-verifies the path, length, and SHA-256 of all NPZ masters against the original file list. It fails if any master is missing or changed. The returned `rlink.scope` is `masters`, `originDigest` points to the original receipt, `artifact_integrity` and `master_integrity` cover only the returned masters, and `auxiliary_integrity` is `not_verified`. A completed job returns `motion.master_verified`; a partially qualified one remains `partial` with `motion.partial`. The original record is unchanged.

In a new job, pass the selected master's `path` as `source` to `kimodo_review`, fill `expectedSources` with the same path and digest, and specify `start` and `seconds` as needed. Check the new preview's `sourceSha256`, candidates, and covered frame range. Only the new preview accepts this check; missing files in the original job are not silently replaced.

When upgrading from 1.2, you can reuse the original working directory or a whole-store junction pointing to it. Old receipts, original request keys, and candidate paths remain valid. Missing technical fingerprints, support coverage, and preview source bindings are not fabricated. Keep the original relative paths of `jobs`, `motions`, and `inbox`. Do not replace an individual job directory with a junction. Partial redo verifies the original master duration, 30 fps, and model skeleton type before creating a worker process; SOMA compact sources keep the original 30-joint layout.

## Build motions from key poses

After confirming that `kimodo_info.rlink.capabilities.keyframe` is true, use `motion_keyframe` to build a full skeleton motion from key poses on the CPU. This suits motions that text generation repeatedly gets wrong, such as getting in and out of a vehicle, climbing over, opening a door, or reaching after sitting down. It works in a hand-authored order: first define the motion intent and key poses, then the solver fills in the body path, hand and foot trajectories, two-bone IK, and intermediate curves. The result has the same layout as `motion_compose`; you can continue to review it, select candidates, join, loop, and import it into the editor.

The following example can be submitted as is: reach out and press the bell on the table, pause, withdraw the hand, and stand upright.

```json
{
  "frames":60,
  "poses":[
    {"frame":0, "name":"Stand steady, look at the bell", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,1.0,0]}, "head":{"lookAt":[-0.2,0.95,0.55]}},
    {"frame":13, "name":"Right hand presses the bell", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,0.98,0.04]}, "spine":{"leanDegrees":16}, "rightHand":{"position":[-0.2,0.95,0.5], "palm":"down"}},
    {"frame":27, "name":"Release, pull back", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,0.99,0.02]}, "rightHand":{"position":[-0.22,1.05,0.36]}},
    {"frame":44, "name":"Stand straight, hands hanging down", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,1.0,0]}, "rightHand":{"relax":true}, "head":{"pitchDegrees":0}}
  ],
  "contacts":[{"joint":"right-hand", "startFrame":13, "endFrame":21}],
  "layers":{"breath":{}, "settle":true}
}
```

You do not need to write complete long motions from scratch. `motion_guide {"example":"enter-driver-seat-car"}` and `exit-driver-seat-car` return the full request for opening the door and getting in, and for getting out and closing the door, written against the places of a car, so that another car only needs other `kits`. `car-full-cycle` goes from the walk-up to walking off in one take, and `enter-low-car-sit-first`, `exit-low-car-both-feet`, `car-full-cycle-low`, `enter-tight-gap`, `enter-high-car-climb-in`, `exit-high-car-climb-down` and `car-full-cycle-high` are the ways for low and high cars and for a narrow parking space. `climb-through-window` climbs over a waist-high windowsill into a room, `get-on-bicycle` mounts a bicycle from the left side, `combat-roll-forward` performs a forward roll and rises, `draw-sword-from-back` draws a sword from the back and slashes with both hands, `sword-combo-three-hits` lands three blows in a row, `backflip-off-box` is a backflip, and `ball-behind-back-spear-throw` catches a tossed ball behind the back and then throws a spear. Change the positions and dimensions to adapt them; keep the order and timing as much as possible, and carry over each pose's `support`, `move`, and the final walk away: if `pelvis@seat` is omitted, a normal sitting pose is treated as inserted into the seat. Recipes with an `example` field all have such examples.

Coordinates are in meters, Y is up, the character faces +Z, and +X is the character's left side. The frame rate is fixed at 30 fps, and frame numbers start at 0. In an upright standing pose, write the pelvis 1.008 high, which bends the knees by about 9 degrees. A height of 0.985 to 1.0075 is taken as standing, too, and becomes 1.008. `keys.upright` in the receipt names the poses. Both ends of a turn on the spot, a body tilted by more than 20 degrees, a seat, a flight and the edit of a clip keep what is written, and `layers.upright: false` keeps it everywhere. The presets `stand` and `relaxed` and a first pose without a pelvis stand upright, too. 0.96 already bends the knees by nearly 40 and looks like a permanent half squat (`half_squat` in `motion_plan` and `never stands up` in `warnings` will warn), and a useful starting height for sitting is about 0.19 m above the seat. `leftHand.position` is the palm center; enter a point on the handle or steering wheel rim directly. `leftFoot.position` is the sole directly below the ankle; when planted on the ground, y equals `groundMetres`. Foot targets in `motion_compose` and `motion_analyze` still use the ankle.

### How to plan poses

- First write down where the center of gravity is in each pose, which foot bears weight, and what the hands touch, then fill in the values. With only the first and last poses, the middle passes through the threshold and the car roof. Getting into a car requires at least these intermediate poses: stepping over the threshold, ducking the head to enter, and sitting down with the other foot still outside the car.
- Each pose writes only the body parts it determines. Unspecified body parts are interpolated from the preceding and following poses, not reset to zero. Without `base`, body parts not written in the first pose take the natural standing pose at the origin.
- `pose` sets the whole body at once. `preset` can be `stand`, `relaxed`, `seated`, `crouch`. You can also write `"pose":{"source":"jobs/<jobID>/motion.npz","frame":42,"bodyPart":"right-arm"}` to take the joint angles of one frame from an accepted motion. A borrowed pose uses `base.degrees` unless you set `pose.degrees`. A preset adds its own bend to `spine` (9° for `seated`, 14° for `crouch`).
- `name` states what the pose expresses and appears verbatim in the report. `support` writes the weight-bearing body part and location, such as `left-foot@ground`, `pelvis@seat`. When two adjacent poses write the same body part and location, that body part does not slide between them. When the latter pose gives a new location, treat it as a step. Explicitly written `contacts` always take priority.
- `contacts` pins a hand or foot to the ground, the world, or a moving object, over the window `[startFrame,endFrame)`. For a foot, the frame at which the window ends belongs to it too if the pose there writes the same place (rules 64). The fixed point is taken from the first pose in the window that gives a position; if there is none, it is taken from the actual position at the start frame. `objects` are trajectories of rigid bodies such as doors, boxes, and swords. The preview draws their shape, or a thin bar or small ball without one, and they are also written to `objects.json`. An object that has only an `origin` stands there all the time. The engine can use them to drive the same door.
- A thing that moves by its own `keys` is measured against everything on its way (rules 64), if it has a body. More than 2 cm inside something, right through a thin board, or a thin thing that is nearly gone in one, fails the take, and the note gives the frame and the place to write. Write a hollow cabinet or box as boards, not as one solid. A drawer in its own cabinet and a door in its own frame do not count. Give a drawer that is never shut in the take, and a door that slides into a wall, `"mechanism":{"kind":"slider"}`, and a door that shuts in a wall written as one solid `"mechanism":{"kind":"hinge"}`. That covers only the cabinet or the wall where the thing is at first. Whatever else it meets on its way still counts.
- To take something out of an open carton, bin or jar, or to put it in, hand and forearm have to come in through the opening: fingers down, `"palm":[1,0,0],"thumb":[0,0,1]` for the right hand and `"palm":[-1,0,0],"thumb":[0,0,1]` for the left one, and a pose about 0.15 m over the rim before and after. While the fingers are open the palm stays 0.12 m from the bottom. To pick up a small thing that lies flat on it, the pose that closes the fingers has the palm 0.03 to 0.06 m from the bottom. At 0.12 m the fist closes above it and misses it. In a deep bin the forearm is clear of the wall while the palm is within 0.15 m of the rim. To go deeper, bend over and bring the shoulder above the opening. A hand that goes level into a deep carton has the forearm in its wall, and the note gives the numbers to write (rules 64). Where the hand puts a thing too low, into the top of a table, the note gives the place for the hand. A thing with a shape that is more than 0.05 m from palm and fingers while it is `held` fails the take, and the note says where the hand belongs (rules 64, not with `hangs`). There is nothing in the middle of a ring or of an empty carton, so the hand goes to its edge. What two people carry together has to be touched by both hands. These distances are for a person of size 1. With `characterScale` they are multiplied by it.
- To carry a box between two palms, write its path in `objects[].keys` and give both hands `"space":"name of the box"`, the palms about 3 cm outside its faces. Leave the pelvis and the trunk to `way`, and use `move` for turns and walks. Before the first key with `degrees` the box already has that angle. If it turns later, write `"degrees":0` in the first key. For a turn of more than 90 degrees give the box one more key in the middle of it, in front of the body. Without it the box goes straight through the body, and the note gives the key to add (rules 64).
- Items held in the hand, carried on the back, or hanging at the waist are written in `objects[].held`: `[{"joint":"chest","startFrame":0,"endFrame":27},{"joint":"right-hand","startFrame":27,"endFrame":158}]`. From the moment it is picked up, the object moves and rotates with that body part; changing hands between the two segments does not jump, and after release it stays where it is. `endFrame` is the first frame on which it is no longer held. `keys` are written before the start of the first segment or after the end of the last segment: rolling away after being set down, or being pushed away again, is written after it, and the object continues from where it was released. `points` writes which way the object's long edge faces at 0 degrees (from the grip toward the tip); add `"snap":true` if it is already in the hand at the start of the clip, and the grip automatically falls into the palm. Without `keys`, `origin`, or `snap`, there is no way to know where it was originally, and it will be rejected.
- Rule 6 reports the maximum tilt and its frame in `interaction.heldTilt` for hand, chest and pelvis holds. Set `"level":true` to warn above 5°. All three holds flag missing shapes. For a hanging bag, use `"hangs":true` and place the origin at the grip. A release warns only if the object stays in midair without support on any side. Try `motion_guide {"example":"pick-up-cup"}` or `motion_guide {"example":"pot-to-stove"}`.
- Hand change: the new segment starts on the frame where the old segment ends, and the receiving hand writes `"position":[0,0,0],"space":"the object"` on that frame. Putting down and picking up again, or handing over and handing back, can both be written this way. At the same moment, the left hand resting on something held by the right hand while the right hand rests on something held by the left hand will be rejected. A foot cannot use a held object as `space`; write world coordinates. When walking away while holding an object, write `"space":"chest"` in subsequent hand poses; otherwise the hand stays in place and cannot reach.
- With `kits` the distance of a handle is taken care of: the presets have it 3 to 6 cm off the panel, with a grip made for it. If you type coordinates and only write `"fingers":"grip"`, leave about 0.12 m so that the fingers do not sink into the panel. Within a `contacts` window, the hand follows the object throughout; writing another position for that hand in the middle of the window has no effect.
- In `motion_plan` and `motion_keyframe`, hands, feet and pelvis accept either `[x,y,z]` or `{"position":[x,y,z]}`. The plan returns objects. It checks timing without solving the body.
- After a solve, including a draft, `result.keys.where` lists world metres in matching columns. For `frame[i]`, copy `rightHand[i]` into a new pose. The table samples up to 12 written poses evenly and includes the final frame. Keep the same `characterScale`. A position alone does not specify orientation.
- To lift a cup 15 cm, use the take as `base` and write `{"frame":15,"rightHand":{"by":[0,0.15,0]}}`. Give only `by` on that part. Head and spine changes follow this edit. Other changes need a second edit using the new `motion.npz` as base. Offsets follow the base in world metres and fade with `base.blendFrames`. A pelvis offset translates the whole body. Check `keys.targets` after the second edit.
- Rule 6 uses the palm center for human hand positions in `motion_compose`, `motion_analyze`, `scene` and `space`. To reuse a wrist target, analyze the original clip with that target and copy `targets[].position` for the same frame. The offset is about 8.7 cm and turns with the hand. Only the palm determines `passed`. The `wrist` field gives its position and error in meters. SMPL-X 22 uses an estimated palm offset. G1 keeps its joint targets.
- In a hand pose, `thumb` writes which way the thumb side faces, that is, the direction of the sword tip, gun barrel, or torch head: `[0,1,0]` is straight up, `[0,0,1]` points straight ahead. The engine configures the elbow, forearm, and wrist itself. When the hand holds a long object with `points`, the handle also tilts 0 to 50 degrees inside the fist (as when a real person grips a sword), so the sword tip can be nearly in line with the straight arm; how much each `held` segment tilts is written in the report's `leans`. For objects with a fixed grip angle, write `leanDegrees` yourself; a pistol is 90. `targets[].thumbDegrees` is how many degrees it is off, `thumbPoints` is the actual direction, and a pose that is off by 45 degrees or more does not pass. With `thumb`, the tool leaves out `wristDegrees` and `wristSideDegrees` and reports it. If the other hand writes `"space":"sword"`, it always follows the sword. The report's `held` states how far the grip is from the palm center and how many degrees it is tilted.
- For a hand that lies flat on something, `palm` takes the direction the palm looks, `[x,y,z]` in the axes of `space`: `[0,0,1]` pushes a door ahead, `[0,-1,0]` presses on a table. The engine works out elbow, forearm and wrist, so it leaves out `wristDegrees` and `wristSideDegrees` and reports it. Together with `thumb`, the thumb side comes first and the palm follows as far as it can. Around a round bar the centre of the palm stays off the middle of the bar by its radius plus 6 mm, and the fingers close by its thickness, or they sink into it.
- A planted foot can rise onto the ball of the foot or lift the toes. When adjacent poses share the same body part and location in `support`, or within the same `contacts` window, and only `pitchDegrees` changes: a positive value lifts the heel around the ball of the foot, a negative value lifts the toes around the heel, and the contact point does not move. `position` can be the position when flat, or the position directly below the ankle after the heel is raised; both are accepted. When `yawDegrees` also changes, the foot rotates around the point on the ground. The location names in `support` must match; changing `ground` to another name counts as a step. Such `contacts` include `pivot`, and drift is measured at the truly grounded ball of the foot or heel.
- Omit `pitchDegrees` to let the heel rise when the ankle would bend up past 45°. The foot pivots around the ball. Set `pitchDegrees` to `0` to keep the foot flat. Set it at both ends to control a whole interval. A final pitch holds until the end of the take.
- Automatic lift respects heel pivots, planned steps, flight, body-relative foot poses and legs from source poses. In a clip edit, it compensates only for extra bend. A folded knee or an obstacle can limit the lift. `targets[].heelRaisedDegrees` gives the added angle at a foot pose. For lifts over 5°, look for `heel_raised` in the findings.
- On a `base`, omitting `swivelDegrees` keeps the clip’s knee turn. The following defaults apply without a `base`. If the next foot pose does not write it, it is 0 and the knee turns back; fast turning produces a `warnings` notice. Omitting it is different from writing 0: when omitted, the part beyond 35 degrees of the foot's rotation relative to the shin is followed by the knee, the knee turns at most 40 degrees, and yield to avoid the other leg also counts; the thigh does not exceed 55 degrees about its own axis because of this (if it already exceeds that, it does not increase), and the leg does not thereby hit a seat or door, go below the ground, or enter the other leg. When written, it does what is written, 0 included: between two adjacent poses that both write it, and for the time after it is written while the foot has no new pose, the knee does not turn by itself; it blends gradually with poses that omit it. Values written during airtime return to what they were at takeoff together with the foot on landing, unless the landing pose writes them separately.
- The forearm handles palm rotation; the wrist does not twist. When the two legs collide during a swing, the solver makes the knee yield and routes the airborne foot around; explicitly written poses, contacts, and planted feet do not move.
- `warnings` also points out: a hand or foot turning about the bone beyond a humanly possible angle (`about its forearm`, `about its shin`), one leg entering the other (`inside the`), and the whole body repeatedly stopping between motions (`comes to rest`). In `craft`, the corresponding items are `wrist_wrung`, `ankle_wrung`, `legs_through`, and `stop_and_go`. Two of them make `passed` false: an ankle twisted beyond 120 degrees, and the skin of one leg 0.02 m or more inside the other. The rest are notices. These four items are judged at 30 frames per second, so `craft` checks only clips at 30 fps and integer multiples such as 60; 24 and 25 fps clips are skipped, and no notice does not mean there is no problem.
- `ease` controls how the motion reaches the next pose. `smooth` passes through the pose with velocity, and the hand and what it holds go on turning there as well instead of stopping for a moment, `hold` first stays for six tenths of the interval, `accelerate` starts from rest, and `decelerate` comes to rest; they suit an exertion after a pause and the final settle. Written in the middle of a swing, the held object slows down, and `warnings` writes `loses its speed`; change it to `smooth`.
- When `keys` are written after the end of the last `held` segment, the object leaves with the velocity the hand gave it and moves smoothly to the next keyframe. If the next keyframe is too close to the release frame and too far away in position, it jumps there in one or two frames, and `warnings` writes `jumps when it is let go`.
- `yawDegrees` ranges from -720 to 720 and turns by the written angle. 0 to 270 turns 270 degrees; 0 to 360 turns a full circle. Only two angles that differ by 300 to 360 degrees and clearly cross the seam take the short way, such as 350 to 10 turning 20 degrees, or -179 to 179 turning 2 degrees. After a full turn, keep counting: writing 0 after 360 turns back a full circle. Foot orientation always takes the short way.
- The pelvis's `pitchDegrees` and `rollDegrees` likewise range from -720 to 720; keep counting to go over the head. For a forward roll, write 0, 90, 180, 270, 360; for a backward roll, write to -360. `rollDegrees` from 0 to 360 is one circle in the cartwheel direction. When lying sideways and rolling along the ground, write `rollDegrees` as 90 unchanged and turn `pitchDegrees` one circle, using `yawDegrees` to decide which way the head faces. 95 to -90 goes back through upright by the written angle, and `warnings` points out that 270 should be written. When `head` is not written during a roll, the neck no longer lifts the head after the body turns over; write `head.pitchDegrees` when the chin needs to tuck.
- Feet and palms with `space` set to `pelvis` or `chest` flip with the body. When the pelvis tilts less than 30 degrees, foot angles are still calculated in world directions, as before; between 30 and 60 degrees they transition gradually; above 60 degrees they fully follow the body: `yawDegrees` still writes the facing direction and defaults to the pelvis, and `pitchDegrees` 0 is the foot flat when upright, while legs straight forward with toes up is -90. For such a foot, `pitchDegrees` can be written from -180 to 180; a foot planted on the ground or an object still uses -60 to 75. Feet lifted off the ground in flips and rolls are all written with `space:"pelvis"`.
- The airborne segment of a jump is written in `ballistic`: gravity moves the centre of mass of the whole body; takeoff and landing velocities connect to the motions before and after. The pelvis position within the airborne segment is determined by takeoff, landing, and frame count; a pelvis position written in the middle has no effect and produces a notice. Hand and foot poses in the air take effect as usual; kicks and leg tucks reach their targets exactly. A foot that is not written leaves the ground with the body and lands below the body.
- `offsets` makes the torso, head, or arms arrive 1 to 4 frames late. `layers.breath` adds breathing, and `layers.settle` adds a small amount of residual momentum where motion stops. Neither moves hands or feet that are already fixed.
- Wrist: in `leftHand` and `rightHand`, write `wristDegrees`; positive bends the hand toward the palm (when the palm faces down, the hand hangs down), negative bends it toward the back of the hand (like a "stop" gesture); positive `wristSideDegrees` bends toward the thumb, negative toward the pinky. The palm still lands at `position`; the forearm makes room. An omitted angle keeps the clip’s bend. A new pose starts with a straight wrist.
- Fingers: `fingers` writes one name (`relaxed`, `open`, `grip`, `point`) or writes bends per finger, such as `{"thumb":0.3,"index":0,"middle":1,"ring":1,"pinky":0.8,"spread":0.5}`. 0 is straight, 1 is a tight fist (80 degrees at the base, 100 at the middle joint, 50 at the tip), and the minimum -0.3 bends toward the back of the hand. One finger can also be written as three numbers, in order base, middle joint, tip, such as a hooked hand `[0,1,1]`. Fingers not written take the `shape` pose, default `relaxed`. `spread` opens the fingers from 0 to 1; bent fingers spread less. Thumb 0 points outward, negative farther outward, and 1 lies across the outside of the fist. For a fist, write 1 for all five fingers; for pinching, write 0.6 for both `thumb` and `index`, and the two fingertips meet. The four names give bit-for-bit the same results as before, and the thumb still stays relaxed; to wrap the thumb around a handle, write `{"shape":"grip","thumb":0.8}`.
- `base` edits a clip. `blendFrames` sets the transition length on each side. If there is too little room for a transition, the edit holds to that end. Frames outside the edit and its transitions stay unchanged.
- **Editing a clip with `base`**
  - `spine`, `head`, `wristDegrees` and `wristSideDegrees` set the final angles by default (`base.degrees` is `written`). If the clip leans 40°, writing `"spine":{"leanDegrees":50}` gives 50°. The side bend and twist stay as recorded.
  - Set `"degrees":"added"` in `base` to bend farther. Pelvis angles always set the final orientation. Shoulder angles add to the motion.
  - With just a position, a hand or foot uses the clip’s elbow or knee turn. Write `"swivelDegrees":0` for a neutral turn. A foot keeps its heading relative to the pelvis and defaults to flat.
  - Put all foot placements in one request. Between different placements the foot follows the clip’s step when possible. The engine draws a step if it finds none or the pose differs by more than 10 cm in height or 60° in rotation. Repeat a position to keep the foot there. Use separate `contacts` windows to let it move between holds.
  - To return a hand to the clip between two targets, add a pose with `"leftHand":{"relax":true}` or the equivalent for the right hand.
  - If a hand or foot misses by more than 2 cm, the engine can try moving the pelvis and bending the legs. Set the pelvis or spine in that pose to keep control of the trunk. A target in chest or pelvis space moves with the body.
  - `result.keys.along` shows the largest reach tried. `others` lists separate attempts in the same solve. Check `kept`, `beforeMetres` and `afterMetres`. If the trial fails, the first solve stands and `blockedBy` says why.
  - If a target is out of reach, check `result.keys.warnings` and `reach[].atSeconds`. Where available, `reach[].write` and `contacts[].write` suggest changes. Try one, solve again and check the result.
  - A sustained ankle twist over 50° can trigger a `yawDegrees` suggestion. `ankle_wrung_in_clip` flags an existing twist and does not fail the edit.
  - Saved jobs keep their angle settings. A fresh request uses the defaults above. In `motion_scene` set `performers.<name>.degrees` for a performer with `source` and `poses`.
- **Let the engine find the body: `way`**
  - Write `"way":"auto"` in the first pose. The later ones then only say what matters: where one hand goes, where both hands are on the same thing, or where the eyes look. The engine fills in the pelvis, the trunk and the feet that are left out, as a person would do it: stand and stretch, go up on the toes, bend, squat, kneel on one knee, with steps or a turn of the feet where they are needed.
  - `auto` holds from its pose to the end. `stand`, `tiptoe`, `bend`, `squat` and `kneel` name a way, for that one pose only.
  - With the feet and pelvis free, `auto` can walk around boxes, step between distant reaches and turn toward a side target. It aims to stop about half a metre from the wrist. If the walk needs more time, check `needsSeconds` in `result.keys.ways`. When half a second or a fifth more is enough, the reach, its hold and its release come later together and the first line of `measured` says by how much. The stored request keeps your frames. Nothing is put off where `tempo`, `speech`, a check, another limb or a moving object counts on the time. A warning about a busy hand leaves the choice of when to put the object down to you.
  - Check `result.keys.unattended` if a held object or a hand-operated part moves more than 3 cm without its hand. This fails the take. For an independent pull with two keys, the part can wait up to eight frames for contact. The warning gives the frames. Both written keys stay in place.
  - **Both hands on one thing** (rules 63): with the hands at most 0.9 m apart the body goes to the middle between them. If one is more than 25 cm lower, the body goes for that one. Write both hands in every pose: where a pose leaves them out they have let go. The poses where a walk starts and ends may write just `pelvis.position` and `yawDegrees`. The feet stay there and the engine adds the lean. Adapting `motion_guide {"example":"box-to-other-table"}` is the easiest start.
  - **What you write always counts.** Where a pose writes the place or tilt of the pelvis or the lean of the trunk, the body is yours and nothing is filled in. Only `squat` is different (rules 64): with `pelvis.pitchDegrees` or `spine.leanDegrees` in its pose the engine squats with these degrees, and the knees, the height of the hips and the arms follow.
  - A hand that shall stay needs the same place in two poses, or a contact. After a place that is written once it sets off to the next one, or to `relax`, at once.
  - `result.keys.ways` says what was done: `done` `true` means filled in, `wrote` has the poses that were added and `why` the reason. With `done` `false` nothing was filled in and `why` says what is missing: out of reach, no time, or a body that is already written.
  - Not together with `base`, and not in `motion_scene`. `motion_fit` first fills in the body for the old size and then changes the kit.
- **What a body would do: `result.keys.ways`**
  - Where no `way` is written this is advice only.
  - Where a pose places only one hand, or only says where to look, and leaves the pelvis and the trunk out, the engine says how a person would do it: stand and stretch, go up on the toes, bend, squat, kneel on one knee, with a step or a turn of the feet. **The motion stays as it is.** This is advice only.
  - `way` is the way, `steps` how many steps, `turnDegrees` how far the feet turn. `why` says where the hand goes, for how long, and what speaks against the next best way, which is `next`. A stay that nothing tells counts as 1 second and a load as 0 kg. Every guess stands in `assumed`.
  - `write` has rows to paste into `poses`, merged by `frame`. The engine has tried them: `tried` says how many metres the hand was short before and after. If they bring another fault there is no `write`. If there was no time for a trial, `tried` is `false`.
  - Steps and turns take time. If there is not enough, there is no `write`. `needsSeconds` says how much it takes and `why` the first frame for the hand. The engine changes none of your times, except for a reach under `auto` that comes a little later and a drawer that waits for the hand. Both are told first.
  - `way` `none` means that nothing that was tried gets there, and `shortMetres` how much is missing. The other hand, both hands, leaning on something, sitting and standing on something are not tried yet.
  - The place and tilt of the pelvis, the lean of the trunk and the two feet count as written, and then there is no advice about them. Nothing is said either for edits with `base`, scenes with several people, drafts, on a walk, in the air or on a seat.
  - Flat ground only, and obstacles are not seen. The prices are in `motion_prices.json`, and 1 is one step. What is good or bad for a joint is still up to `interaction`.

### How to read the results

- `result.keys.warnings` lists up to 12 actionable hints, with out-of-reach and clipping first and performance reminders last, for example "leftHand is 0.04 m out of reach at frame 16 (frames 11 to 59). Move the pelvis or the target." When a point is out of reach, bones are not stretched; the closest result is delivered and reported truthfully. When a hand or foot is held in place by a contact window or `support`, the hint states which window or which poses.
- Where a hand falls only a little short, the engine turns the trunk on by some degrees. The places you wrote for hips and feet stay, and poses within half a second follow in part. It turns by 25 degrees at most, and no farther than people lean for a place like that. Only a take that fails without it is changed, and only if it has fewer errors afterwards. `keys.reachLean.poses` in the receipt lists the changed poses in whole degrees. Written into the request they give the same motion. A pose whose body the engine found by `way` needs nothing. `layers.reachLean: false` keeps the trunk as you wrote it. Where a turn is not enough, the hint says which degrees to write, or how far to move the hips.
- Cases where values pass but are still worth watching also produce hints: a joint rotates more than 45 degrees in one frame, the pelvis moves faster than 3 meters per second over the ground, the foot stays still while the pelvis has turned more than 75 degrees, or the palm direction is more than 60 degrees off the requirement. The frames before and after a sudden joint change are listed in `reviewFrames`. These hints do not affect `passed`.
- For a held hand with a `palm` direction, `contacts[].palmDegrees` measures the error at the middle frame, `palmFrame`. A vector follows its `space`. An error over 60 degrees can trigger a warning. Position takes priority. Try changing `swivelDegrees` or turning the body.
- `targets` gives the error for each hand and foot target, with a tolerance of 0.02 meters. `contacts` gives the maximum drift for each fixed window, with a default tolerance of 0.01 meters; `declared` distinguishes explicit contacts from contacts inferred from `support`. If any item fails, the receipt's `effector_targets` is `failed`. Values are recalculated from the file after it is written to disk. A hand with `palm` specified includes `palmDegrees`, which gives the angle between the actual palm direction and the requirement. Position takes priority; when the orientation cannot be met, the position is kept.
- `reach` gives the frame ranges constrained by arm length or leg length. If any range exceeds 0.02 meters, `passed` is false even if no target was specified, the receipt's `limb_reach` is `failed`, and the file is still delivered. `foot_contacts` marks only feet measured as on the ground and feet whose contact passes and which are at ground height or on a stationary object; they are not marked during airborne ranges. A `minFootHeightMetres` below 0 means penetration through the ground, including the toes (when an unplanted foot lifts its heel to 60 degrees and the height is still written as 0, the toes are 0.01 meters too low; raise the foot as prompted), and `pelvisLoweredMetres` is the maximum amount the pelvis is lowered automatically so the support foot can reach the ground, including the rise and fall of automatic steps itself (0.02 to 0.05 meters for ordinary walking), with a maximum of 0.08 meters. When `characterScale` is specified, both numbers must be multiplied by it. If the leg still cannot reach at the maximum, it is recorded in `reach` and `passed` is false.
- `placement` gives the position (meters) where the character should stand at frame 0. When importing into UE and Godot projects with character skeleton access granted, the motion starts from the character's current position and does not include this starting coordinate: with a car, door, or chair, place the character at this position in the object's coordinate system; otherwise the whole motion shifts, for example, the character cannot sit on the seat. When importing into Blender and Godot projects without character skeleton access granted, the starting coordinate is already in the animation; leave the character at the origin and do not add it again. When `characterScale` is specified, `placement` is the real number of meters in the scene, and the animation file stores reference-body coordinates divided by it. The `motion_editor_import` result includes `placement` only when placement is needed. When `yawDegrees` is included, also rotate the character around the vertical axis by this angle: some characters already stand crooked in their own scene; without this rotation, the farther they walk, the more they drift. This item is absent when the start is at the origin.
- `interaction` gives a score and the three things to fix next, see "Is the interaction right" below.
- For a first look at poses and timing add `"draft":true`: the request is solved once, in about 1 to 3 seconds for a clip of 4 to 5 seconds and 10 seconds for a full cycle of 15. A draft is not given room and not measured, it is never passed and has no score. `kimodo_review` shows it, `motion_analyze` measures it and `motion_fit` takes it to other kits; every other tool refuses it. When it looks right, send the same request without `draft`. `motion_fit` has `draft` too and shows a whole performance on several cars within a minute.
- Use `kimodo_review` to look at it: with things in the scene ask for `views` or `problems` first, then the film, and check `reviewFrames` first. Passing everything only means the hand and foot positions are correct and the body does not pass through the obstacles provided; it does not mean the performance is natural.

### When you cannot see the picture: read `body` and `clearance`

- `result.keys.body` gives one sentence per key pose: pelvis height and position, facing direction, forward lean angle, which foot bears the weight or where the character sits, positions of both hands and both feet relative to the body, and knee and elbow bend angles. Left and right mean the character's own left and right. Compare sentence by sentence with the motion you want; this is more reliable than looking only at `passed`.
- `obstacles` lists solid things the body must not pass through, such as a car roof, threshold, seat, or tabletop, up to 64. By default they are boxes with `boxMin` and `boxMax`; `turn` turns a box about its own middle by `[pitch, yaw, roll]` degrees. `shape` may also be `capsule` (a handle, a pillar), `cylinder` (a wheel, a round table), `ring` (a steering wheel: `center`, `axis`, `radius`, `thickness`) or `convex` (the hull of 4 to 32 points, such as a raked A pillar). `soft` is how many metres the body may sink in (cushion 0.06, back rest 0.04), `kind` says what it is (seat, back, handle, wheel, panel, frame, floor, glass) for the colours in pictures and for the check of grips, and `ghost` is drawn but not checked. Add `object` to things that move (a car door); write coordinates as their world position at 0 degrees. Write the solid of an item in the hand next to its first `position`; with no `keys`, the grip is at the origin. If it is too far away, the request is rejected and tells you where the grip is. A long object in the hand passing through the torso, head, or legs also triggers a warning (`deep through`). A hand used in `space` uses coordinates measured from the object's `origin`; the two differ.
- On passing through, `clearance` gives the body part, the segment (`where`, such as left shin), depth, place `at`, frame range, and shortest move-away direction `moveMetres`; `passed` is false, and `warnings` explains it. The depth is measured on the real skin of the standard body, and a fast door edge is checked between two frames too (`betweenFrames`). A hard support allows 0.02 m. Set `soft` in metres for a cushion or mattress that compresses farther. Hands have two limits: 0.022 m on a surface such as a door leaf or a table top; 0.05 m around a bar that fingers can close on, 0.07 m around a handle or a steering wheel, and 0.03 m for a hand that only passes a bar. The solver, `passed`, the repair of `motion_fit` and the scores share this one rule. What lasts a single frame and is less than 0.04 m deep is not told. Up to 2.1.0 a hand on a surface had 0.05 m, so a hand 4 cm deep in a door leaf passed. For a hand in a thing thinner than 0.12 m, such as a door leaf, a table top or a pane, the depth counts from the side where the hand went in. If it comes out on the other side the take always fails, the sentence says `goes right through`, and `through` is true. Handles, wheels, a thin bar in a closed fist and what the hand holds are excepted. Leave margin for a fatter character or a larger head.
- Hands and feet passing through the character's own body are checked even without boxes, for example `The left forearm is 0.09 m inside the left thigh at frame 75 (frames 75 to 81).`. It checks legs against arms, legs against legs, and arms and legs against the torso and head, estimated for an average build, at most three, usually only warnings. When an arm goes more than 0.12 m into the torso or head, a hand or forearm sinks more than 0.08 m into the skin, the skin of one leg is more than 0.02 m inside the other leg (two thighs count too), or an ankle twists past 120 degrees, `passed` is false. This warning comes first and ends with `The take fails for it.`. The corresponding frames are listed in `reviewFrames`. Poses that stay close to the body, such as hands on hips, hands in pockets, hands on knees, hugging the knees, sitting with crossed legs, or standing with crossed legs, are not reported. Two arms passing through each other, limbs interacting for less than 0.1 seconds, and cases already present in `base` are normally skipped. An existing ankle twist is reported separately. The relationship between the legs in automatic footsteps is described by the footstep planner itself. Hands and forearms sinking into the torso are also checked frame by frame against the skin: more than 0.02 m for a hand, more than 0.025 m for a forearm, for 3 consecutive frames or more, triggers a warning stating whether it is the belly, chest, or back, for example `The left hand is 0.07 m inside the belly at frame 0 (frames 0 to 20).`.
- **Crossed legs: check left and right first.** With `leftFoot` and `rightFoot` exchanged, setting the feet farther apart makes the legs cross more. Facing +Z, the person's own left is +X. Facing −Z it is −X, and facing +X it is −Z. Since rules 63 the report also says so when only a stretch of the take is exchanged, and gives the own left at that frame.
- Hands written in `pelvis` or `chest` coordinates are placed on the skin. Joint coordinates do not show how thick the body is; hands on hips, on the belly, or with arms folded are often written several centimeters into the body. The engine pushes the palm and fingers out to the body surface for a standard build, turns the elbow to move the forearm out of the way, and also routes around the path through the body between two poses. The hands remain against the body; the skin has about 1 cm of give. `result.keys.surface` states which hand, which frames, and the maximum distance moved (`maxMovedMetres`); the corresponding hand in `targets` has `movedToSkinMetres`, and the error is calculated from the moved position. Hands already outside the body stay unchanged at every position. Hands in scene or object coordinates and contact windows are placed at the written positions; if they sink into the body, only a warning is given. For exactly the written values, write `"surface": false`.
- Under rule 64, use `support:["pelvis@ground"]` to sit or lie on the floor and `pelvis@bench` for a solid named `bench`. The height depends on the skin in that posture. Start near 0.19 m above the floor with legs out. A low pelvis or one within 8 cm of contact settles onto the surface. A larger gap stays open and the answer says so. Read the written and solved heights in `keys.supportNotes`. Repeat the support through a hold. Give the feet and supporting hands reachable world positions so the knees and elbows can follow.
- When sliding onto a seat, the hips can start rising up to ten frames before contact. When standing up, the lift can continue past the last seated pose. For a low pickup, the trunk can lean farther forward so the hand reaches the object from the fitted seat height.
- For a palm on the floor write `left-hand@ground`, an open hand and `palm:[0,-1,0]`. Use `left-elbow@ground` for elbow support. A spare hand can pass beside the body or behind the shoulder. If neither path clears the obstacle it keeps its written path.
- For kneeling use `left-knee@ground` and `right-knee@ground`. The hips can rise to keep the knees facing forward and the feet in place. When sitting cross-legged, increase `leftFoot.swivelDegrees` and `rightFoot.swivelDegrees` to open the knees. Check `keys.supportNotes` for any remaining gap. When lying on the back, a raised head can also bring a suggested `head.pitchDegrees` there.
- The floor at `groundMetres` is checked against the whole skin regardless of support. More than 2 cm below it for four consecutive frames brings a warning with the part, depth, frames and a height to try. More than 4 cm fails the take even for one frame. A slide along the floor is reported separately. An unheld object moving on its own keys without a mechanism can bring a remark with the frame and nearest hand distance. Geometry can pass with an interaction score below 60. The first line then names the lowest category.

### Is the interaction right: read `interaction`

`result.keys.interaction` looks at the whole take as an animator would. It is measured on the published file and does not affect `passed`. With things in the scene, work in rounds on it:

- `score` is a total from 0 to 100, computed as in 2.1.0, so old and new takes compare directly. `scoreV2` exists since 2.1.1 and also counts what newer checks find: hands that sink into a surface, feet that slide (`foot_slide`, `foot_skate`), and since 2.2.0 bones that spin about themselves (`bone_spins`) and knees that are turned too far (`joint_kneeTurn`). `worst` and `counts` follow `scoreV2`. Say which of the two you compare. `scores` and `scoresV2` have one per category, or null where the take has nothing of the kind: `clearance` body against things, `selfClipping` one body part in another, `grip` how the hands hold, `parts` doors, drawers and other moving parts, `effort` force, rising and sitting down, `support` what carries the body, `joints` joint ranges, `flow` timing and smoothness, `eyes` the eye line.
- `joint_ankle` measures the foot relative to the shin. Toes up is positive (`bent up`, limit 45°). Toes down is negative (`stretched`, limit −70°). `scoreV2` uses these directions. `score` keeps the original calculation. Saved reports use their recorded rules.
- Every number of these checks stands in `motion_rules.json` in the folder of the engine: how deep a hand may sink in, how far a joint bends, from where a finding is a warning or an error, how the score is computed. The solver, `passed`, the repair and the scores all read this one file. Only the few findings that `craft` of `motion_analyze` measures (the table names them) have their limits in the code. `rules` in `kimodo_info` gives its place, version and checksum. Other programs should read the file instead of copying numbers. `result.keys.rules` of a report names the version that it goes by. With another version, the same motion can be judged differently.
- `worst` lists up to three findings with severity, frames, peak frame, `value`, `expected` and advice in `fix`. With rules 6, look for `tried` before copying a change. Its `from`, `to` and `unit` show a trial on a copy that removed the finding or reduced it by at least a third without adding or worsening an error. `from` and `to` measure how far the value falls outside `expected` before and after the change. Zero means no excess remains. These numbers are measured while the take is made. A later check of the file does not repeat the trial. A failed trial leaves an explanation. `"tried": false` means there is no verified change, including when time ran out or only a clip was available. Trials share about one solve's time, up to ten seconds. `next` has up to six more findings. `motion_analyze` gives the rest.
- `margins` is the air between the head, the legs and the trunk and the nearest thing; 0 means it touches. People keep about 14 cm between the head and the upper edge of a car door.
- A part such as a door may not start or gain speed unless a hand or the body pushes it, only slows evenly after it is let go, and shuts with 1.0 to 1.2 m/s at its edge; above 2 it slams. If a spring, a motor or gravity drives it, say so on that row of `objects`: `"mechanism":{"powered":true}`.
- Hands: the palm within 3 cm of the handle, the handle across the fingers (50 to 90 degrees), fingers closed, a grip of 3 or more frames before the door moves, and a hand that opens before it closes. To have grips checked, write the handle into `obstacles` with `kind: "handle"`. A hand is judged against the place it was given: an open palm on `door-panel` has to lie on the panel and look at it, whatever handle is beside it.
- A foot that is down and still travels more than 4 cm is `foot_slide`, one that stands somewhere else without having been lifted is `foot_skate`. Beyond 15 cm it is an error. Both go by the height of the foot, so a fast drag shows as well. A walk on the spot does not count, nor does a foot that is carried along by a moving thing. A foot that climbs onto a platform, a step or the floor of a car and slides there counts too (since 2.2.0), if that is written in `obstacles` or belongs to a moving thing.
- While a hand holds something, the whole wrist stays within what people can do, also where the request bends it with `wristDegrees` or `wristSideDegrees`. Only a wrist that is bent farther in the motion you edit stays as it is. When a door turns farther than that, the hand turns on the handle, and the palm stays in its place.
- A hand, foot or head that is somewhere else after a frame or two, or dashes from rest to rest in a few frames, is `pose_jump`. It looks like a cut: put more frames between the two poses, or leave one out. A blow written with `hit` and a throw do not count. It is an error, but `passed` does not depend on it.
- An upper arm, a forearm, a thigh or a shin that spins about itself and back while the next bone does not come along is told as `bone_spins`, a knee that is turned about the shin as `joint_kneeTurn`. Every joint is in its place then, so a stick figure and joint errors show nothing, while the skin of a character flickers or is wrung.
- Under rule 6, `"rightHand":{"relax":true}` lets the arm hang down even during a deep bend. An unwritten arm with `layers.alive` does the same. The elbow bends to clear the knee, floor or seat. Between a written `position` and `relax`, the palm moves to or from that hanging arm as the body moves. On a base clip, `relax` still returns to the clip.
- Under rule 64, when the trunk bends past 20 degrees, a low resting point can follow the shoulder. This works for a single key or a sustained bend in world, pelvis or chest space. The palm turns inward and the hand hangs slightly ahead of the elbow where there is room. `keys.idle` lists the hand and frames. The reported targets for those frames use the new hanging positions.
- Contacts, holds, checks, targets, gestures and a named hand task take priority. A palm resting on a surface or laid flat on a seated thigh stays there. Use `contacts` to keep a point fixed, or write `"leftHand":{"relax":true}` to let the arm hang without giving a point.
- With `layers.alive`, resting and carrying hands can move slightly with the breath between keys. One free arm can trail the other as they swing or let go. An explicit `layers.breath` can also move two unwritten arms. Set `layers.alive` to `0` to switch off these hand and arm adjustments.
- If an idle arm points more than 60 degrees away from straight down while standing, bending or squatting, the report flags `idle_arm`. Use `position` to place the palm below the shoulder or on the thigh. An arm bent behind the trunk is flagged as `arm_behind`, a motionless one as `frozen_part`.
- Rising, the weight is over the feet when the hips leave the seat; sitting down, the hips meet the cushion at 0.3 to 0.7 m/s. Support, joints, robot stops, a stiff arm or trunk and jumps within one frame are covered too.
- Problems already present in `base` do not count against the edit.

Any human NPZ can be judged this way: pass `"interaction":{}` to `motion_analyze`. Key-pose jobs and what was joined or looped from them bring their scene along; for others give `obstacles`, `objects`, `contacts` and `supports` in `interaction.scene`. `"interaction":{"all":true,"category":"parts"}` lists everything of one category. It needs 30 frames per second.

The limits were calibrated on 62 model-generated clips without a scene, whose median score is 100. Without a scene, sitting or leaning is only noted as resting on something that nobody described. The report gives leads, not approval: look at a take with a high score in `kimodo_review` as well.

### Cars, doors, chairs: write names, not coordinates

When `kimodo_info.rlink.capabilities.kits` lists the presets, a request may have `kits`. The engine then builds the solids of the thing, its moving doors and a set of named places, and poses are written against those names. The same poses therefore run on another car.

```json
{
  "kits":[{"preset":"sedan"}],
  "frames":60,
  "poses":[
    {"frame":0, "name":"stands beside the door, eyes on the handle", "support":["left-foot@ground","right-foot@ground"], "pelvis":{"position":["handle-outside+0.4",1.0,"handle-outside-0.34"],"yawDegrees":-50}, "leftFoot":{"position":[0.55,0,-0.46],"yawDegrees":-40}, "rightFoot":{"position":[0.36,0,-0.7],"yawDegrees":-58}, "head":{"lookAt":"handle-outside"}},
    {"frame":14, "name":"left hand on the handle", "support":["left-foot@ground","right-foot@ground"], "pelvis":{"position":[0.36,0.98,-0.49],"yawDegrees":-50}, "spine":{"leanDegrees":20,"sideDegrees":5}, "leftHand":{"anchor":"handle-outside"}},
    {"frame":32, "name":"the door is on its way, lets go", "support":["left-foot@ground","right-foot@ground"], "pelvis":{"position":[0.5,0.985,-0.47],"yawDegrees":-32}, "spine":{"leanDegrees":11,"sideDegrees":5}, "leftHand":{"anchor":"handle-outside"}},
    {"frame":38, "name":"hand comes back, the door goes past", "support":["left-foot@ground","right-foot@ground"], "leftHand":{"space":"pelvis","position":[0.34,0.12,0.22]}},
    {"frame":50, "name":"stands up", "support":["left-foot@ground","right-foot@ground"], "pelvis":{"position":[0.46,1.0,-0.52],"yawDegrees":-30}, "leftHand":{"relax":true}}
  ],
  "objects":[{"name":"door","drive":{"strokes":[{"to":"stop","startFrame":18,"endFrame":46}]}}]
}
```

- `preset` is `sedan`, `compact`, `suv`, `pickup`, `sports`, `supercar`, `van`, `house-door`, `cupboard`, `drawer`, `chair`, `stool`, `ladder`, `motorbike` or the empty `custom`. For a vehicle `side` is the side that is used (default left, the driver of a left-hand-drive car), `row` the seat row and `steering` the side of the wheel. `position` and `yawDegrees` put it into the scene.
- Its own directions are always the same: x away from it on the used side, y up, z to its front. A vehicle has its origin on the ground, at the outer skin, beside the pelvis of the seated person. With the right side the whole thing is a mirror image.
- Sizes go into `measures`, metres, heights above the floor. A wrong name answers with the full list. Empties or sockets measured in a game engine go into `sockets`: `{"engine":"unreal","points":[{"name":"Seat","position":[…]}, …]}`, with closed doors, at least `seat` (top of the unloaded cushion) and one of `handle-outside`, `sill`, `hinge`, `door-edge`, better also `ground`, `roof-edge`, `wheel`, `pull`, `floor`. `motion_editor_inspect` cannot read such sockets yet, so copy their coordinates in the engine.
- Hands, feet and pelvis take `"anchor"`, a gaze takes `"lookAt":"pull"`. The place brings fingers, thumb direction and the part that carries it. Fields written beside it win. `offset` moves a few centimetres in the axes of the thing, `hover` stays in front of it. Both need an `anchor`: beside a `position` they are refused. The three components of a position may also be sums like `"sill+0.35"` or `"0.5*sill+0.5*seat"`. All three then count in the axes of the thing.
- Two poses in a row that speak of this hand and name the same place become a contact window by themselves. The hand opens 4 frames before it closes and leaves within 4 frames after it lets go. To let go in between, give the hand another place there.
- Names become numbers at admission: in the job's `request.json`, `args` is a plain request and `authored` is what was written.

Places of a vehicle: `handle-outside`, `door-edge`, `door-panel`, `door-ledge`, `pull`, `release`, `hinge`, `seat`, `cushion`, `seat-edge`, `sill`, `sill-inner`, `floor`, `foot-rest`, `pedal-gas`, `pedal-brake`, `wheel`, `wheel-left`, `wheel-right`, `wheel-top-left`, `wheel-top-right`, `wheel-top`, `wheel-low`, `dash`, `roof-edge`, `belt`, `ground`, `front`, with a running board also `step`, on high cars `grab`. A house door: `handle`, `handle-far`, `push`, `push-far`, `door-edge`, `threshold`. A chair: `seat`, `seat-edge`, `back`. A ladder: `rung1` and up for hands, `tread1` and up for feet, `rail`. A wrong name lists them all.

### Doors that move because of a hand

`objects[].drive` replaces hand-typed degrees. Each of the `strokes` says from which frame to which frame and how far: degrees (metres for a slider), `open` (as far as it goes), `closed` or `stop` (the first place where it holds by itself, which is not as far as it goes). Numbers count from shut, all with one sign, and end at its `limit`; a leaf that swings through to the other side needs `keys`. A hand holds from the first pose that names an `anchor` to the last one in a row that names it, so write the hand in the pose just before it lets go, too. These contact windows tell when somebody is pushing. From the mass, friction, stops and latch in `mechanism` the engine works out every frame: it gains speed only while a hand is on it, afterwards it only slows down, a stop catches it, and at the end it falls into its latch with a tiny rebound. Without `endFrame` the time follows from the force of its `style` (`gentle`, `normal`, `brisk`, `slam`). A door without a preset brings its own `origin`, `axis` and `"mechanism":{"kind":"hinge","kilograms":25,"lengthMetres":0.9,"limit":95}`. The pelvis of a standing person shifts a few centimetres along the pull. `"brace":false` switches that off. Hand-typed `keys` work as before.

`result.keys.parts` gives the widest opening, peak speed, hand speed, newtons and the frame in which it shuts, for every part. Hand-typed degrees are checked in the same way, and what no hand can have done goes into `flags` and `warnings`: it `moves by itself`, gets faster while nobody is on it, `stops dead`, drags the hand along, takes more than 80 N of a seated arm or 120 N of a standing person, or comes to its latch too slowly to shut. What a motor, a spring or its weight moves gets `"mechanism":{"powered":true}`.

### One performance for many cars

`motion_fit` takes a finished performance to other cars, doors or chairs, up to 12 at once:

```json
{"example":"enter-driver-seat-car", "kits":[{"preset":"suv"},{"preset":"sports"},{"preset":"sedan","side":"right","steering":"right"},{"preset":"compact","measures":{"sillHeight":0.42}}]}
```

- The source is one of three: `example` names a shipped performance, `source` is `jobs/<id>/motion.npz` of a `motion_keyframe` job, `request` is a whole request. If it has raw coordinates only, `from` says for which kit they were written.
- What is written by name lands exactly on the same place of the new car. Raw numbers go along with what is near them: seated with the seat, standing with the body, beside the sill or roof with those, far away not at all. The higher the seat, the closer the feet stand. The farther the back rest leans, the farther the body does. Intervals whose way got more than a tenth longer get more frames, and the door is worked out again with the weight of the new one.
- Every take is then solved and checked as usual and repaired by itself where something touches or is out of reach, in at most `rounds` rounds (default 10): bow a little more, shift the pelvis, lift a foot, stand elsewhere, turn a knee or an elbow. Only changes that made their moment better are kept.
- The door on the other side mirrors the whole performance. A passenger has no wheel and no pedals: the hand goes to the dashboard and rests on the lap once seated, the feet stay on the floor.
- `result.takes` gives for every kit `passed`, `verdict` (`passed` as it is, `adjusted` after repair, `not possible`), `changes` (what, how much, at which frame), `retimed`, `reason` and the main warnings. If a shipped example has other ways of getting in (sit first in a low car, climb into a pickup), the fitting one is taken and named in `variant`.
- Every take is `jobs/<id>/01/motion.npz`, `02/…`. The `request.json` beside it can go straight to `motion_keyframe` for further work. To import a take into an editor, export it with `motion_compose` first. A kit that does not work leaves the others alone: the job is still done, and `fit_takes` in the receipt says how many passed. If the request names a place that a kit does not have at all, that kit gets no files and is listed in `result.notMade` with the missing place.
- Many kits take a while. They are made one after the other, and if you cancel, the files of the finished ones stay. `ready` in `kimodo_status` names the takes that are finished while the others are still being solved, and `stage` estimates the minutes to go. Their `path` can go to `kimodo_review` at once.

`passed` means contacts, reach and clearance, and nothing more. How a take looks stands in the same row: `score` and `scoreV2` (0 to 100), `counts` (errors, warnings, notes) and `worst`, the three worst things with what to write, as in `result.keys.interaction`. A take that passed can still have a hand that jumps within one frame, so read `worst` for every take before you use it. Below about 80, or with an error, change what `worst` names in the request and fit again. A fit is only good if the order and the weight of the movements survived, so look at every take.

### Going on from another take

`continues` goes on from one frame of another job:

```json
{"continues":{"source":"jobs/<id>/motion.npz","frame":155}, "frames":60, "poses":[{"frame":30, "name":"looks to the door first", "head":{"lookAt":"release"}}]}
```

- Frame 0 is that moment: the body stands where it stood, hands and feet stay on what they were on, a door is as far open as it was. `kits`, obstacles and objects are taken over unless the request names its own. Without `frame` it is the last one.
- Your own poses start later. `pose`, `pelvis` and `spine` are refused at frame 0. If the hand keeps its hold, name the same place again in the next pose, and it holds on until then.
- An arm that keeps its hold is worked out anew: the palm stays, elbow and shoulder may differ by a few centimetres. Join the two with `motion_compose` and `"blendFrames":8`.

### When the character is taller or shorter than the standard skeleton

On import, the entire motion, including displacement, is scaled to the target character's leg length. When object dimensions are fixed, a motion made for the standard skeleton will not match: a character at 1.12 times scale sitting in the same car will be off by more than ten centimeters.

- First use `motion_editor_inspect` to view the project's `characterScale` (Godot character), or view the `characterScale` in the last import result (UE).
- Write it into `characterScale` of `motion_keyframe`. Write the coordinates of the pelvis, hands, feet, objects, and obstacles as real meters in the scene as usual; the engine handles the conversion, and `body` and `clearance` also report in real dimensions. Write the pelvis height for this character; standing upright is about 1.008 multiplied by the scale.
- The same motion used for characters of different builds must be generated separately. When arm and torso proportions differ greatly from the standard skeleton: on import of a UE or Godot character, hands touching or holding an object or resting on the character's own body are returned to their original position; `hands` in the result states how many meters remain, usually within 0.02 m, and larger when the arm cannot reach. Hands resting on the body also keep the same distance according to the character's own skin, so they stay on the body surface whether the character is fat or thin; see EDITORS.md. Separate models such as clothes and belts that are not skinned to the skeleton are not included; the final result is the picture in the engine.

### Rhythm and direction

Reaching and not clipping does not mean the motion is correct. The following items do not affect `passed`, but they are written to `warnings`; if they appear, fix them:

- `result.keys.rhythm.spread` is the spread of motion beat intervals; this item is absent when there are too few beats. When it is clearly low, it reports `rhythm may be too even`: every segment is about the same speed, and it looks slow and even; performance motions are mostly above 0.45. Make decisive actions faster, let the rest pause or overlap, and check the total duration against the recipe. Repetitive motions such as walking, waving, and hammering nails are naturally even; you can ignore them.
- `even_timing` in `motion_plan` points out before production that key poses are spaced too evenly.
- `walks sideways`: the body faces one side but walks sideways to the other. First turn, then walk forward. When you truly need to move sideways or hold a stance, write "side step", "strafe" or "shuffle" in the pose name; planning then no longer blocks it.
- `looks stiff`: for a two-footed jump segment in `ballistic`, measure item by item after delivery: whether there is a crouch before takeoff, whether the upper body is upright or the center of mass is behind the ankles while crouching, whether the arms swing, whether the knees straighten at lift-off, and whether the pelvis continues to sink after landing. One warning per jump, stating what is missing and what to add at which frame. Running jumps, one-foot jumps, repeated jumps, drops from height, being knocked back, hands braced or holding something, segments changed with `base`, and small jumps under 8 frames are not checked; a hand holding something is not required to swing.
- `stiff_jump` in `motion_plan` points out before production poses missing a crouch, leg straightening, or landing cushioning; it is only a reminder, not a block. Add them following the `jump-vertical-land` recipe and the `burst` guide.
- `motion_plan` points out the wrong leg moving first when entering or leaving a seat: whichever side you exit toward, the leg on that side moves first; whichever side you enter from, the leg on that side is the last to draw in.

### Walking and turning: no need to list each footstep

Write `"move":"walk"` or `"move":"turn"` in the pose, and the engine automatically alternates footfalls between it and the next pose: which foot steps first, where it lands, heel lift, and how the free hand swings in the opposite direction. Just give the pelvis position and facing at the start and end; if the path turns in the middle, add a pose with only the pelvis.

Write `move` on the **departing** pose; it describes how the body leaves it. If it is written on the arriving pose, both planning and the result point out which frame to move it to.

- Pelvis, facing, and both feet are planned together: the heel lands first, the rear foot pushes off, and the start begins from the position of the previous foot placement. When walking backward, the ball of the foot lands first.
- For a standard build walking two meters from rest to rest, try 110 frames (about 3.7 seconds). For longer walks allow about 1.15 seconds plus 1.25 seconds per meter. Divide the distance by `characterScale` first if set. Backward steps take about 30 frames per meter.
- Under rules 64, an ordinary forward walk starts with a weight shift and a low first step. Allow about a second to pick up speed and 1.4 seconds to slow down. With less time the engine shortens these phases and keeps your frames. A very short walk gets a timing suggestion. The hips move fastest shortly after heel strike. The knee gives under the load and straightens as the body passes over the foot.
- Leave out `steps` and foot placements for automatic spacing. At an ordinary pace aim for about 0.61 m per step for a 1.75 m person. The engine scales this with `characterScale`, takes shorter steps at lower speeds and shortens the steps at either end when there is room. The closing foot stays near the floor.
- The rhythm follows bends and changes in pelvis height where the legs can reach and the requested supports allow it. The hip on the swinging side drops. The chest tilts toward the standing leg and nods after each landing. The neck compensates to steady the gaze. Hand targets and grips reduce this movement.
- Allow about half a second after the feet come together for the knees to straighten and the hips to rise. A lower pose, a reach down or another move can interrupt this. Set `layers.upright` to `false` to keep the written standing height.
- The chest turns against the hips even over a written lean or side bend. A `spine.twistDegrees` at either end sets the angle there. The last step blends into the arrival angle. To control the turn throughout one walk, write `twistDegrees` in an intermediate pose of that walk. Zero counts too.
- When turning, the foot on the side of the turn opens first, the other foot goes around, and the feet do not pass through each other. If you walk diagonally backward while turning more than 135 degrees, the legs must cross; `warnings` writes `One leg passes through the other`: first turn in place with `"move":"turn"`, then walk forward.
- When walking over and then backing back, or changing from walking forward to sideways movement, the body settles at the intermediate pose, plants both feet, then moves back. Leave starting and stopping time for both segments.
- When an intermediate pose lists only one supporting foot, that foot bears the weight when the body passes that frame. If this cannot be arranged, `warnings` explains.
- When walking follows a jump, run, slide, or ride, the feet start from where the body lands; no need to add foot positions.
- When one end of a walk turns by 40 degrees or more and turning on the way would take one knee through the other leg, the engine walks first and then turns on the spot (or turns first and then walks), with an automatic pose between. Without the time for it the steps stay as they are, and the note says `One knee passes through the other … Give both about N frames.`.
- A pose on the way that only turns the head, moves a hand or bends the trunk needs no pelvis and no feet. The steps stay as they are, and it does what it says. A pose that says where the pelvis faces, where a foot is, or `"ease":"hold"` is a stop on the way and needs `pelvis.position`.
- To pin a foot before the walk ends, set the contact start frame. The engine tries the other foot first if that keeps the contact. If the foot still moves, check the drift and start the contact later.
- To reach just after a walk, key the hand at its arrival frame. A quick reach can start during the last steps. To let the hand drop first, write `"relax":true` on the hand when the walk ends.
- When the next pose lists only one supporting foot, the body reaches it on that foot, with the other foot's toes touching the ground behind. Feet and hands already written are not changed.
- `result.keys.steps` lists the frame number of each footfall. `result.keys.detours` appears only when needed and lists frame ranges where the arms take a shortcut; just look at those frames. The review re-solves, and only frame ranges where walking straight would actually swing the arm count.
- After the foot is planted, you can still change knee direction: write `swivelDegrees` for the same foot in a later pose; the foot does not move and the knee opens. The same applies to the elbow when the hand is holding something.
- Write two or three steps this way too; do not place them by hand: hand-placed feet easily shoot out within a few frames, and the arms often forget to move. `warnings` writes `foot shoots` and `Both arms hang still`. Since rules 63 the note on the arms is left out when both hands are measured at one thing that has a shape and goes along. Hands that hang beside a skirt or slide along a fixed rail still bring it.
- Use this only for approaching, turning, and backing away over a few steps. For running see `"move":"run"` in the next section. For longer walking and uphill/downhill, still generate with `kimodo_generate` and then join.

Common errors are explained in one line before queueing, for example `poses[1].frame is 60 but the clip has 60 frames (0 to 59)`. `expectedSources` and `idempotencyKey` work the same way as in `motion_compose`. By default only the NPZ master is output; pass `"blender":true` before importing into Blender or Godot, and pass `"unreal":true` for UE import. If a referenced source is a pose estimated from video, the result remains marked as an estimated source.

### Blows, flights, throws and running

Check that `kimodo_info.rlink.capabilities.hits`, `objectFlights` and `runGait` are there. What used to take many poses made by hand is now one field each.

**A blow: write `hit` on the pose where it lands.** The hand, foot or weapon is fastest in exactly this frame. The pelvis is there 2 frames before the hand and the chest 1 frame before it.

```json
{"frame":41, "name":"sword meets the post", "support":["left-foot@ground","right-foot@ground"], "rightHand":{"position":[-0.05,1.1,0.62],"thumb":[0,0.2,1]}, "hit":{"kind":"bounce","pauseFrames":3}}
```

- `"hit":"through"` cuts on, `"stop"` ends dead on something solid, `"bounce"` springs back a little and goes on. Write an object for the details: `pauseFrames` is the hit pause (0 to 12, 2 to 4 for a blade, 4 to 8 for a heavy finish, not together with `base`), `recoilMetres` how far it springs back, `joltDegrees` how far the own trunk is shaken, `leadFrames` how far the pelvis is ahead, and `part` which limb or object it is.
- The pause is taken from the way to the next pose, which has to be at least `pauseFrames`+2 frames later. Write one pose for the contact, not a second equal one for the pause.
- `result.keys.hits` gives the frame, the metres per second there and the fastest speed of the swing. `warnings` tells you if it slows down before it lands.

**In the air the centre of mass flies on the curve.** In a `ballistic` window gravity now moves the mass of the whole body, and the pelvis moves against it when legs fold or arms swing, as in real life. `"about":"pelvis"` gives the old way, with the pelvis on the curve.

- For flips, twists and a body that is thrown write `"turn":"free"`: it turns faster when it folds and slower when it stretches, and keeps its angular momentum. The pelvis angles at the take-off and the landing count, those in between are not needed, and hands and feet belong in `pelvis` or `chest` space. `pitchDegrees` from -8 to -342 is a backflip of 334 degrees. Without `free` and without an angle in between, such a pair is read like 350 to 10 and turns only 26 degrees the short way, and `warnings` says so.

**Throwing, catching, dropping, bouncing, sticking: `objects[].flights`.** A thing that has left the hand flies under gravity. It needs no `keys` for that.

```json
{"name":"ball", "points":[0,0.04,0],
 "held":[{"joint":"right-hand","startFrame":0,"endFrame":20,"snap":true}, {"joint":"left-hand","startFrame":44,"endFrame":90}],
 "flights":[{"startFrame":20,"endFrame":44}]}
```

- `startFrame` and `endFrame` between two `held` rows throw it to the other hand: the engine finds the speed it needs, and the throwing hand has that speed when it opens. Write one more pose for that hand 2 to 3 frames after the release, farther along the throw, so that it follows through.
- With `to` it is there at `endFrame`, and with `"stick":true` it sticks there. Without `endFrame` it flies off with the speed that the hand gives it, lands on the floor or on top of an obstacle, bounces, rolls and comes to rest. `bounce` is the share of the speed that each bounce keeps.
- `"turning":"along"` keeps the point in the direction of the flight (spear, arrow), `spinDegreesPerSecond` lets it spin (knife, axe).
- `head.lookAt` may be the name of the object. The head then follows it.

**Running: `"move":"run"`.** As with walking you write only the pelvis at both ends. The engine makes the steps, the flights between them, the arms, the lean, and the lean into a curve.

- From a stand to a stand: 3 to 5 metres per second, a good second to get there and about one to stop. Distance and frames decide the speed, and `warnings` tells you where it is faster than a sprint or as slow as a walk.
- If it is already running in the first frame, or still running in the last one: write only one foot in support at that end, or `"flow":{"start":true,"end":true}`. An end next to a `ballistic` window or to `"move":"jump"` counts as running too.
- To have one foot land in a certain frame, the take-off foot for example, add a pose in between with only the pelvis and that one foot in support.
- If the poses on the way write the feet themselves, or there is a `ballistic` window on the way, `run` is only a note, as before.

**More.** `"pose":{"source":"jobs/<job ID>/motion.npz","frame":50,"place":true}` also takes the place and the heading, to go on from where another take ends. A standing foot that turns does so on its ball, `"pivot":"heel"` turns it on the heel. One request can have up to 1500 frames (50 seconds) and 160 poses. Join longer scenes with `motion_compose`.

**What changes in the results of older requests.** The fields mean what they meant. If the same request is made again:

- The hand and what it holds go on turning through a pose in between, and no longer stop for a moment in each one. Write `ease` where they should stop.
- A hand that passes a pose in between written in world coordinates moves on with the body. It still rests there if it touches something, if it is the first or last pose, or if the pose beside it repeats the place.
- In a `ballistic` window the centre of mass of the whole body is on the curve, so the pelvis can be a few up to some twenty centimetres beside a pose in between. `"about":"pelvis"` gives the old way.
- A thing stays where it is until it is taken for the first time. It no longer moves towards a later key before that.
- Elbows keep out of obstacles and the trunk, and the forearm takes some more frames to turn back after a grip.
- `warnings` lists what is out of reach or out of place first, and notes on the performance after that.
- In a long reach or a blow the collarbone moves by 3 degrees a frame at most, and no longer twitches in the frame before a contact.
- Where the poses themselves put the body into a thing or into itself, the breath and sway of a new clip stay as they are, and are no longer switched off for that part. They hold back only where they cause it themselves.

### Guide the model's in-betweens with key poses

Hand-authored poses are accurate, and the model's intermediate motion is more natural; the two can be combined. The short way has two steps:

1. Use `motion_keyframe` to adjust the key poses until they pass.
2. Once the poses pass, `kimodo_status` names this step in `result.keys.next`: send the same request once more with `"between":{"text":"A person waves with the right hand."}`. The engine solves the poses, asks the model for the movement between them only if they pass or no fault is larger than 5 cm, takes half of the drawing without its quick shake, and puts that on the poses. Steps and feet stay as they were. A hand returns to its place wherever a pose gives one, it touches something or stays still between two poses, and what it holds goes along with the upper body. The result is measured against the same request. If it fails, less of the drawing is used in the frames at fault, and if that does not help either, the take of the poses alone is kept. A small fault stays as it is and `passed` stays false, so correct it and send the request again. Give the places of two hands on one thing in the space of that thing, or the drawing may move them apart. `result.keys.between` says whether the drawing was used, how much of it, and what each sample scored.

For several actions write `text` as `[{"frame":0,"text":"…"},{"frame":84,"text":"…"}]`, each part at least 30 frames long. `samples` is how many drawings to choose from, 2 by default. This needs the motion model and takes minutes; the model is not loaded while the poses do not pass. It does not go together with `base` or `draft`.

`kimodo_generate` and `between` read the text model one layer at a time. Allow about 4 GiB of free memory for text in addition to the motion model, including the page file on Windows. All sentences in a request share one pass. When you revise a motion, the studio can reuse cached features for unchanged sentences.

To choose a sample yourself, take the steps one by one:

1. Use `motion_keyframe` to adjust the key poses until they pass, and review them.
2. Pass `result.keys.fewerPins` to `kimodo_generate`. `result.keys.segments` gives the corresponding durations; only fill in the English action description.
3. Send the first request again with the selected clip as `between.source`. Half of it is used here, too. Or set it as `base` of a new `motion_keyframe` request and place the hands, feet and seated pelvis there. Set trunk and head angles only where the motion requires them.

`fewerPins` chooses the poses to pin by the pace: one every 15 to 30 frames in ordinary actions, every 5 to 8 where it is fast, and rather those in which a hand or foot touches or lets go. `method.pins` of `motion_plan` gives an estimate before anything is made. With every pose pinned (`result.keys.pins`) the result is nearly a copy of the hand-keyed clip, often with more jitter; with only the first and the last one the model takes a short cut. In six measured clips a pin every 30 to 45 frames left the take 20 cm away from the poses, every 15 to 30 frames 8 to 12 cm, every 5 to 8 frames 4 cm.

```json
{
  "segments":[{"text":"A person leans forward and presses a bell on a table, then stands up straight.", "seconds":2.0}],
  "pins":[{"source":"jobs/<key-pose-job-id>/motion.npz", "type":"fullbody", "frames":[0,13,27,44]}],
  "samples":4, "review":true
}
```

The model only approaches the given poses at these frames; between two poses, hand and foot contact is not guaranteed, and it does not know where the car door and sill are. Review the result after generation. When contact must be accurate, use the selected result as `base` and use `motion_keyframe` to pin hands and feet again in the required frame ranges. Motions shorter than 30 frames do not provide `pins`.

## Several performers in one scene

When `kimodo_info.rlink.capabilities.motionScene` is true, `motion_scene` puts 2 to 6 performers on one stage (one performer is enough together with `reactions`). Everybody is written as in `motion_keyframe`, or is a finished `motion.npz`. A contact between two of them takes one line, and the engine finds the place of the hands, the palms and the fingers. Where both sides depend on each other (a handshake, passing a thing, carrying together) it solves them in turns until nobody moves any more, usually 4 to 12 rounds.

This example can be submitted as it is: two people face each other and shake hands.

```json
{
  "frames":80,
  "performers":{
    "a":{"place":{"position":[0,0,-0.42]}, "poses":[
      {"frame":0, "name":"stands, looks at the other", "support":["left-foot@ground", "right-foot@ground"], "head":{"lookAt":"b.head"}},
      {"frame":28, "name":"leans in", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,0.99,0.03]}, "spine":{"leanDegrees":7, "twistDegrees":12}},
      {"frame":72, "name":"upright", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,1.0,0]}, "spine":{"leanDegrees":0}}]},
    "b":{"place":{"position":[0,0,0.42], "yawDegrees":180}, "poses":[
      {"frame":0, "name":"stands, looks at the other", "support":["left-foot@ground", "right-foot@ground"], "head":{"lookAt":"a.head"}},
      {"frame":31, "name":"leans in", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0.02,0.99,0.02]}, "spine":{"leanDegrees":6, "twistDegrees":10}},
      {"frame":76, "name":"upright", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,1.0,0]}, "spine":{"leanDegrees":0}}]}
  },
  "touches":[{"who":"a.right-hand", "on":"b.right-hand", "startFrame":32, "endFrame":58}]
}
```

Complete examples: `motion_guide {"example":"handshake-pass-cup"}` (a handshake, then a cup of water changes hands), `slip-hook-stagger` (a straight punch misses, a slip, a hook lands, the other staggers), `carry-crate-together` (two people carry a crate onto a pallet), `pull-up-from-bench` (somebody is pulled up from a seat) and `ride-together` (driver and passenger get into the same car from both sides and out again). The `together` topic has the rules of thumb.

### Coordinates and references

Each performer may also have its own `style`, `tempo`, `speech`, `chains`, `face` and `layers`, see "Performance" below. A `tempo` for everybody goes to the top level. `touches` and `objects` still count in frames. Cars, doors and chairs go into the `kits` of the scene, see below.

Everybody is written as if alone at the origin and facing +Z. `place` then puts that person into the scene. `objects`, `obstacles` and places with `space` `scene` use scene coordinates. Beyond that:

| Where | What it can be |
|---|---|
| `head.lookAt` | Coordinates, or a name such as `b.head` or `cup`. The gaze follows while the other one walks |
| `space` of `leftHand` and the others | A place on the partner, such as `b.right-forearm`, or the name of a thing |
| `pelvis.space` | `b.chest` for somebody who is carried. The whole body goes along |
| `objects[].held[].joint` | `a.left-hand`. Two holds pass a thing on, where the `endFrame` of the first is the `startFrame` of the second. `a.shoulders+b.shoulders` is a thing that two people carry between them |

Places on a body: `head` (between the eyes), `forehead`, `chin`, `neck`, `back-of-head`, `chest`, `breastbone`, `upper-back`, `belly`, `lower-back`, `pelvis`, and with `left-` or `right-` before it `hand`, `wrist`, `forearm`, `elbow`, `upper-arm`, `shoulder`, `chest`, `ribs`, `waist`, `foot`, `shin`, `knee`, `thigh`, `cheek`, `jaw`. In `touches` they all mean a point on the skin. As a `space`, `chest` and `pelvis` count from the joint, `head` is between the eyes, forearm, upper arm, elbow, wrist, thigh, knee and shin count from the middle line of the bone, `hand` is the middle of the palm, and the others lie on the skin.

### Several people and one car

A scene takes `kits` too, with the rules of `motion_keyframe`. For a car that people use on both sides write `"sides":"both"`:

```json
{
  "kits":[{"preset":"sedan", "sides":"both"}],
  "performers":{
    "driver":{"kit":"left", "poses":[]},
    "passenger":{"kit":"right", "mirror":true, "poses":[]}
  },
  "objects":[
    {"name":"left-door", "drive":{"strokes":[{"to":"stop", "startFrame":18, "endFrame":46}]}},
    {"name":"right-door", "drive":{"strokes":[{"to":"stop", "startFrame":32, "endFrame":60}]}}
  ]
}
```

The car becomes the kits `left` and `right`, with one roof, floor and dashboard between them. A performer with `kit` is written as if that thing stood at the origin: names of places need no prefix, and there is no `place`. `mirror` turns poses for the left side into poses for the right one, left and right limbs change places, and on a seat without steering wheel and pedals the lap, the seat or the floor takes their part. Every door follows the person whose hand is on it, and `performers[].parts` tells its speed, the force at the hand and the frame in which it shuts. `position` and `yawDegrees` put the car with both people anywhere in the scene. `kit` goes with `source` too: fit one performance to both sides of another car with `motion_fit`, then put the two masters into one scene. Each brings its own door, and `startFrame` lets one of them come later. The complete example is `ride-together`: two people walk up, look at each other over the roof, get in, shut the doors, look again, get out, shut them and walk off together.

### Kinds of touch

| `as` | What happens |
|---|---|
| `shake`, `clap`, `hold`, `clasp` | Both hands move: shake hands and pump, clap, walk hand in hand, take each other's forearm. They meet in the middle where both can reach. `meetAt` sets a point of the scene instead. Hands that hold each other in finished takes meet halfway between where the takes have them. Palm on palm, both are raised by the mean angle of the takes, and each leans to its side as it did there |
| `rest` | The palm lies on the partner's skin and goes along |
| `grip` | The fingers close around a wrist, forearm, upper arm or shin |
| `strike` | A fist, palm, elbow, knee or foot arrives at full speed at `startFrame` |
| `take` | A thing is taken from the partner's hand: the hand closes on its free side, and the giver lets go only at `endFrame` |

Without `as` the kind follows from the two places. Give this hand no `position` of its own during the touch.

### Blows, pushes and pulls

Add `"reaction":0.6` to a touch, or `{"strength":0.8, "kind":"push", "direction":[0,0,1], "step":0.5}`. Head, chest and hips answer one after the other, the arms are flung, and above a strength of about 0.4 the feet step to catch the body. The later poses are written as usual and go on from where that person was driven to. A force without a partner goes into `reactions`. `result.reactions` holds the key poses of the answer: to change it by hand, copy them into `poses` and drop `reaction`.

### Reading the result

- `result.touches`: `maxErrorMetres`, `gapMetres` and `sinkMetres` of every touch, for a strike also `arrivesFrame` and `metresPerSecond`, for a thing that is passed `changesHandsFrame`. If one did not pass, `why` says how far off it is and whom to move. A `strike` lands with the timing of `hit` by itself. An arm or leg that is straight before it is there loses its speed, and `note` then says how much nearer to go.
- `result.between`: which part of whom is how deep inside the other, measured on the skin. About 2 cm are allowed where a touch is declared. Where a bone lies in the trunk, the head or a thigh of the other, the row also has `apartMetres` and `towards`: how far and which way the first person has to go at least. `betweenFrames` means that something went through so fast that no frame shows it. Two performers who begin in the same place are refused at submission.
- `result.warnings`: a thing that is more than 5 cm from the hand that holds it is told with the place of the palm in that frame and how far to move the thing. If a file beside the motions cannot be written after the solve, the motions are delivered all the same and it says what is missing.
- `result.looks`: who looks at whom and when, and when their eyes meet.
- `result.performers`: the `warnings` of each person, as in `motion_keyframe`.

### Review, cuts and delivery

- Give `jobs/<id>/scene.json` to `kimodo_review` for `review.mp4`, `sheet.png` from two directions, and `closeups.png` with every touch from four sides.
- `clips` of `motion_compose` and `source` of `motion_loop` take a `scene.json` too. Everybody is cut, faded and moved alike, and touches that a fade disturbs are solved again. A scene joins only scenes with the same names and sizes.
- Everybody has an own master, `jobs/<id>/01/motion.npz`, `02/motion.npz`, with the same length, clock and origin. `performers` in the receipt gives name, size and start.
- `"unreal":true` adds a UE package per performer whose root starts at the performer's own place. `performers[].start` gives `unrealLocationCm` (centimetres) to put the actor at, and `xMetres`, `zMetres` in metres. The heading is already in the animation, so leave the actor unrotated. Started in the same frame, they keep their distance.
- `"blender":true` writes `scene.blend` and `scene.fbx` with one armature per performer, the things and the obstacles.
- Cutting, looping or importing one of the masters by itself concerns that one person only. Contacts with the partner are not solved again there.

Limits: at most 6 performers and 1500 frames. Apart from the hair, capes and straps in `chains`, clothes are not simulated, nor are soft tissue or the forces between two people. Grips and blows are an approximation in shape and timing.

## Performance: beats, speech, style, and loose parts

After confirming that `kimodo_info.rlink.capabilities.performance` is true, `motion_keyframe` accepts the fields below. `motion_perform` gives a finished motion style, life (`alive` at the top level), beats, a face and loose parts. Speech gestures, `listeners`, accents on single poses and `shoulders` exist only in `motion_keyframe`. Everything runs on the CPU and takes seconds to tens of seconds.

### A body that lives

If a new motion has no `layers`, the engine writes `"layers":{"alive":0.6}` and `"face":true` into the job's `request.json`. Edits on a `base` get neither by default. Set `"layers":{"alive":0}` for a statue or a fixed aim. You can also choose the parts separately, for example `{"alive":{"breath":1,"head":0.5}}`. Omitted parts are off.

- `sway` shifts weight between standing feet. On a seat the pelvis rolls and tips slightly at the same height. Name the support, for example `"support":["pelvis@bench","left-foot@ground","right-foot@ground"]`. `breath` moves the chest and `shoulders` lifts the shoulders with it.
- With `drag`, the chest settles first and the free hands follow through, then drift a little at different times. `breath` alone can also move them slowly. This applies to hanging arms, `relax` and unoccupied points in `world`, `pelvis` or `chest` space. Write a contact for a palm that must stay put. Two hands carrying the same thing keep their shared motion.
- `head` leads a turn or a reach and settles a little after the chest. When a hand reaches into the scene, the eyes and head look there first, then the shoulder and weight follow. The hips still arrive on time. The added settling fades at both ends, including the join of a loop, and respects contacts, checks, targets and hits. Clips timed by `tempo` keep their existing motion.
- Use `"ease":"hold"` to wait before moving or `"role":"hold"` to keep the added settling out of a strong pose until the next key. The existing breath and sway can continue. `holdFrames` alone extends a pose and allows life to continue.

For a look at something low, the eyes share whatever goes beyond 20 degrees, up to 25 of them. If no pose of the request writes `spine.leanDegrees`, the chest bends up to 20 degrees as well. Once one does, the trunk is all yours. With `face` `false` or its `eyes` off the eyes stay, and the neck does all of it (rules 64).

The engine keeps the motion between `head` keys. After the pose following the last head angle, the head can lead a turn or a reach again. A final `lookAt` keeps tracking its target. Set `layers.alive.head` to 0 to disable automatic looks.

### Beats and accents

```json
{
  "tempo": {"bpm": 120},
  "poses": [
    {"count": "1", "name": "hip right", "support": ["left-foot@ground", "right-foot@ground"], "pelvis": {"position": [-0.09, 0.98, 0], "rollDegrees": 11}, "spine": {"sideDegrees": -17}, "accent": 0.8, "holdFrames": 5},
    {"count": "2", "like": "hip right", "mirror": true, "accent": 0.8, "holdFrames": 5},
    {"count": "2.1", "like": "hip right"}
  ]
}
```

- `tempo` takes `bpm` with `firstBeatSeconds`, or `beats` (the seconds of every beat, from `motion_listen`). A pose then uses `beat` (1 is the first beat, 1.5 half a beat later) or `count` (`"8"`, `"2.4&"`; the number before the dot is the phrase of eight) instead of `frame`.
- `accent` (0 to 1) keeps the body at speed, stops it dead on exactly this frame, and lets it ring a little. `result.keys.accents` lists for each one how many frames after the beat it stops, the fastest part, and its speed.
- `holdFrames` keeps a pose for some frames before the way to the next one begins. A pose whose `move` walks, runs or jumps cannot hold as well, and a `hit` counts once, in the frame where the pose is reached. With `accent` it is not frozen: it goes a little too far, comes back, and then gives way slowly. `like` takes an earlier pose by its name, and `mirror` swaps left and right. All of these are expanded into ordinary poses and frame numbers at submission, so the stored request holds only the expanded result.
- `motion_listen` reads a WAV in `inbox`: `bpm`, `beats`, the `strength` of each beat, the first beats of the bars (`downbeats`), single `accents`, and `pauses`. The beat follows the low tones, so a hi-hat cannot pull it onto the off-beat. If much happens between the beats as well, `otherPhase` gives its `firstBeatSeconds` and its `share`, and `confidence` is lower; if the beat sounds the wrong way round, write that number into `tempo.firstBeatSeconds`. A `confidence` below 0.3 means there is no steady beat. With `words` it also returns `stress` and `stressMs` for each word.

### Speech

`speech.words` takes the word list of a speech tool, `[{text, startMs, endMs}]`; if the words come without punctuation, put the full text into `speech.text`. The `timings.json` of the Ruyi voice component can be used directly from `inbox` with `"source":"inbox/<folder>/timings.json"`, and the `mouth.json` beside it is read as well. In a dialogue, `speaker` selects the lines of this character, who looks at the others and nods while they speak (`heard`). `startSeconds` is where the recording starts in the clip. A pose can land on a word with `"word":"weight"` or `{"text":"you","nth":2,"at":"end","frames":3}`. `speech.gestures` (0 to 1) lets the engine add the other gestures: stressed words get a stroke, numbers show fingers, "three things: speed, weight, timing" is counted item by item, questions open the hands and lift the shoulders, words such as "open", "close", "seat belt", "wait", "go", and "over there" have gestures of their own, the look moves to someone else at the end of a phrase, and the weight changes legs every few sentences. One standing pose and a word list are enough for a speaker. Where you key a hand, the head, or the pelvis yourself, the engine adds nothing within about half a second. A hand that holds something, or supports or touches the scene, takes no part in the gestures; the other hand does them, and with both hands busy only the head and the body speak. While walking or running the steps stay as they are, and only hands and head are added. Speech on a `base` keeps its length and its body and adds only gestures and the face. `speech.listeners` holds the eye positions of the listeners, and `speech.mouth` takes a `ruyi.voice.mouth.v1` track; without one the mouth is estimated from the spelling.

### Eyes and mouth

With `face` on, the eyes reach a target before the head, dart slightly in between, and the jaw opens with the words. These are written into the `LeftEye`, `RightEye`, and `Jaw` joints of the master. Eyelids and lips have no joints, so they are in `face.json`: `ruyi.motion.face.v1`, ARKit channel names, values from 0 to 1, one float32 per frame, little-endian base64. With `glb`, the figure in `motion.glb` has a simple face with 29 morph targets of the same ARKit names, which are shape keys of these names in Blender; connect them by name to a character of your own. `characters[].face` in `view.json` gives the player the same lids, look, and mouth.

### Style

`style` takes `tired`, `heavy`, `proud`, `nervous`, and `exaggerated`, each from 0 to 1, in any mix. It changes the pelvis height, torso, head, shoulders, and hands beside the body. It does not change the timing and does not move feet, seats, or scene contacts. Where breath or style would bring the body into an obstacle, a hand into the head or trunk, or a hand or foot out of reach of its written place, the engine holds back in those frames and solves again; `result.keys.eased` lists the frame ranges and the share that is left. What the written poses hit by themselves is reported as before. `shoulders` in a pose (`raiseDegrees`, `forwardDegrees`, separate for left and right) is for shrugs, slumps, and single-shoulder moves in a dance.

### Hair, capes, ears, tails, and straps

```json
"chains": [{"name": "ponytail", "kind": "hair"}, {"name": "cloak", "kind": "cape", "length": 1.0, "wind": [0, 0, -3]}]
```

`kind` is one of `hair`, `scarf`, `cape`, `ear`, `tail`, `rope`, or `strap`; `name` and `kind` alone give usual measures. The parts are driven by the finished body, gravity, air, and wind. They slide along the skin and never push the body. The result is `chains.json` (`ruyi.motion.chains.v1`): the position of every point and the rotation of every piece in meters, with the -Y axis along the piece. Chains with the same `cloth` lie side by side in the order of `column` and form one sheet. The target character needs matching bones or strips. The body is approximated by capsules, and chains do not collide with each other. They and the face go along with `motion_compose`, `motion_loop`, edits on a `base`, and `motion_perform`: the face is read at the source frames that the result shows and fades where clips meet, while hair and capes are computed again on the new motion, so their swing passes through a join, meets itself in a closed loop, and keeps the wind of the walk in a loop on the spot. The pictures and films of a review show them.

### Perform a finished motion differently

`motion_perform` takes any human `motion.npz`:

```json
{"source": "jobs/<id>/motion.npz", "style": {"tired": 0.6}, "alive": 0.5, "chains": [{"name": "tail", "kind": "tail"}]}
```

Every step, seat, and hand on the scene is put back in place with IK. `result.kept` gives the largest distance of each part from its original place in meters, and the `contacts_kept` check fails above 0.01. The height of the floor and the size of the character come from the source job unless you write `groundMetres`. `face.json` and `chains.json` beside the source go along. Write `face`, `speech`, or `chains` to make them anew, and `"face":false` to remove the face. If the source is a `motion_keyframe` job, its grips and contacts are known, and so are those of what was joined, looped or fitted from one and of a performer of a scene; list hands that must stay in other motions in `keep`. Where nobody wrote down what the hands are on, `contacts_kept` is `not_verified`. With `tempo`, the engine finds the hits of the motion (or takes them from `accents`) and makes the whole take, feet included, slightly faster or slower so that the hits fall on beats. Hits that would need a change of more than about forty percent keep their place and are named in `warnings`.

## Reproduce motion from a video

After confirming `kimodo_info.rlink.capabilities.follow` is true, use `motion_follow` to transfer motion from a single-person video to the engine skeleton. Put the video in `inbox`, name it as `source` and produce a draft first. No command line is needed. Before writing notes, read the `video` topic of `motion_guide`.

```json
{"source":"inbox/clip.mp4", "read":{"start":3, "seconds":20}, "effort":"draft", "cameras":[{"focalPixels":1200, "pitch":5}]}
```

- The job reads the video first and fits then. Reading takes minutes too; the progress says which second it has reached, and it can be cancelled meanwhile. MP4, MOV, MKV and WebM are read, up to 128 MiB and up to 120 seconds at once.
- If the fit would take more than 60 minutes, the request is refused before the video is read, and the answer says what works: `effort` `draft`, a shorter part, or one shot after the other with `shots`. With the default settings one shot can have about 76 seconds.
- If the file was not copied to its end or is damaged in the middle, the take ends at the last second that could be read, and `note` and `look` say how many seconds that were. Of a file that does not say how long it is only the first 120 seconds are read, and that is said too.
- Without `read` the whole video is read. `start` and `seconds` say where to begin and how much to read; `cuts` are the seconds at which a new shot begins, counted from the beginning of the video and not from `start`, found by itself if left out, `[]` for none; `crop` is `[x, y, width, height]` and reads only this part of the picture.
- The readings stay as `jobs/<job ID>/readings.npz`. Name them as `source` in every later round, without `read`. They are also there if the fit fails or is cancelled; the answer gives the path, and nothing has to be read twice.
- `note` has a ready request of `kimodo_review` that shows the first frame named, without a command line as well.
- The installation without models has no component that reads videos and says so before a job is queued. A video taken with the phone held upright is turned the right way by itself. Readers before 0.3.6 read the people in it as lying down, and such readings have to be made again.

The command line still works, and is the only way for larger videos. The [motion-reference](https://github.com/wangzhe04/ruyi-motion/blob/main/motion-reference/README_EN.md) component writes the readings; put `readings.npz` in `inbox` and name `inbox/readings.npz` as `source`:

```powershell
python -m ruyi_motion_reference read clip.mp4 readings.npz --start 3 --seconds 20
```

After viewing the pictures named by `result.look`, write notes and refit on top of the previous round:

```json
{
  "source":"jobs/<first job ID>/readings.npz",
  "previous":"jobs/<previous job ID>/solution.npz",
  "cameras":[{"focalPixels":1200, "pitch":5}],
  "notes":[
    {"kind":"hand", "startFrame":40, "endFrame":55, "side":"left", "place":"behind-back", "why":"At frame 44, the elbow can be seen moving backward"},
    {"kind":"sure", "startFrame":60, "endFrame":66, "joints":["leftKnee","rightKnee"]},
    {"kind":"air", "startFrame":72, "endFrame":79, "side":"both", "height":0.06}
  ]
}
```

- Frame numbers follow the readings: 30 frames per second, starting at 0, with `endFrame` excluded. `shots` fits only the listed shots.
- `notes` is the complete list every time. The same applies when `previous` is given: omitted old notes no longer count, and the result's `notesNoLongerGiven` lists them. Shots whose notes, camera parameters and body shape are unchanged keep the previous round's pose; if the previous round was a draft and this one is `final`, they are recomputed. If a new `facing` differs from the previous round's facing by 60° or more, those frames stand up again and are refitted, while the rest keep the previous round's pose. Kept shots continue the preceding shot's position and orientation in `motion.npz`: if the preceding shot, after recomputation, stops elsewhere or turns, they also move and turn as a whole, with pose unchanged. If `shots` is given, only the listed shots are fitted; the others are kept as they are (a draft remains a draft); those among them whose notes, camera parameters or body shape have changed are listed in `notFitted`, and notes not used this time are listed in `notesNotUsed`.
- If the frame written in a note falls between two pictures, use the nearest one in the shot. The pixels of `points` are based on the picture as read from the video; if `read.crop` or `--crop` was used, they are pixels of the cropped area, and the scale drawn by the `pictures` command uses them too. The same foot cannot be both `stand` and `air` in the same frame.
- The progress at the start of the fit and the result's `minutesEstimated` give the estimated minutes, estimated on one idle core. Fitting occupies the CPU channel; other CPU jobs must wait for it. Requests estimated to take more than 60 minutes are rejected and list the `shots` for each batch; submit them as listed, using the previous batch's `previous` for the next batch.
- A shot must show the shoulders and hips in at least one third of its pictures, and in no fewer than three pictures (if there are fewer than three pictures in total, all must show them); otherwise it is rejected.
- A `cameras` row without `shot` applies to every shot that has no row of its own. Given values are not changed; missing values are solved by the engine. `pitch` greater than 0 means the camera looks up; `height` and `distance` are in meters.
- `cameraPath` is for shots in which the camera moves and its way is known. The engine does not find it by itself. Give `jobs/<id>/lens.json` of a `motion_follow` of the same film, or a file of the same form: a JSON list with one row per frame, `{"frame":0, "eye":[0,1.2,3.6], "look":[0,1.2,2.6], "roll":0, "fov":58.6}`. 30 rows per second counted like the readings, meters, Y up, floor at 0; `fov` is the angle in degrees from the top to the bottom of the picture that was read, `roll` is that of `cameras`. If the film was read with `--crop`, both mean the part that was read: `look` goes through its middle. The `lens.json` of a job that read another part is converted, and the result's `note` says so. Both have to be read by reader 0.3.6 or later, and the other job has to be written by this engine or a later one. If an older engine wrote it, send it again with `previous` and without `shots`: nothing is fitted again. Older readings do not hold the size of the whole picture: a part of another size is refused then, and where nothing tells which part is meant, `note` says that. A shot with a path stands where the path puts it: no cut moves or turns it, and `lens.json` gives the path back. Every shot that is fitted needs its whole camera in the file, with cuts at the same frames; what does not fit is refused. Name a `lens.json` where it lies: if that job left shots out, the `follow.json` beside it says which frames it means. One written before 2.3 turns only half as far as the film and is refused. Send that request again with `previous` and without `shots`: nothing is fitted again, only the files are written anew.
- Several people of one film, copied one by one and put into one room: see “Several people of one film” below.
- There are nine types of notes. `facing`: orientation of the pelvis and chest in a frame; `points`: true position of a joint in the picture; `sides`: whether the left and right readings are swapped; `hand`: hand behind the back, at the waist, on the body or in front of the body; `depth`: how many meters nearer the camera the elbows and knees, and the wrists and ankles, are than the shoulders and hips; `air`: minimum height of a foot off the ground; `stand`: the foot stays still (the whole foot by default; with `on` set to `toes` or `heel`, pin only the toes or heel; do not write it for frames where the foot turns while touching the ground; write a separate note after the turn); `sure`: the reading is correct and must be followed; `ignore`: do not look at this hand or foot for this segment; with `"as": "standing"`, for legs outside the picture of somebody who stands, they are filled in straight (look first: somebody who sits, squats or kneels would be lifted by half a metre).
- `motion.npz` is a regular master and can be given to `motion_compose`. `lens.json` is for `acceptance/film.py --lens`, to render the same picture as the original video. `follow.json` is the full report; `solution.npz` is for the next round's `previous`; `drawn.npz` is for the `pictures` command's `--fitted`, to draw the fit result on the original picture.
- Types of `look`: `turn` here it may face another direction (the back is often read as the front; check this one first); `picture` the pose does not match the picture readings; `depth` front and back do not match the readings; `either-way` the answers from the two starts differ in front-to-back order; `flip` a hand or foot jumps between near and far within one frame; `spin` an upper arm turns far about itself within one frame (elbow and wrist are in place, so only a skin shows it; `framesWithSpinningArm` of the shot counts the frames beyond 20 degrees); `fast-depth` a hand or foot rushes toward the camera and back within a few frames (`kept` says whether it was kept or smoothed out); `unseen` no person was read in a segment of pictures and the motion is filled in (not listed once `points` has been written for that picture), or the feet are outside the picture (the notes that come with it then belong together, and only for somebody who stands); `note-without-effect` a note that had no effect; `slide` foot sliding; `hand-in-body`, `hand-in-head`, `leg-in-leg` clipping; `hidden-hand` a hand nobody sees; `sides` left and right were swapped back. `unmet-note` a `facing`, `points` or `depth` note was written but the answer did not achieve it; `camera` after refitting, the camera parameters moved elsewhere. The answer shows up to 24 fit entries and 6 film entries. `follow.json` keeps the first 200 fit entries and all film entries, including warnings about the room. `lookCount` counts both groups before these limits. Except for `unseen`, `spin`, `note-without-effect`, `unmet-note` and `camera`, each entry has notes attached; pick one to copy according to the picture; multiple notes are mutually exclusive alternatives, do not copy them all.
- The report does not judge whether it looks alike. `follow_review` in the receipt is always `not_verified`; a person or an Agent must view the finished result and the original video side by side.
- Depth for a single shot can only be estimated. The focal length and elevation angle can be solved even when not given, but the front-to-back error for hands and feet will be several times larger. `motion_follow` is not suited to shots in which the camera tracks, dollies or zooms, unless `cameraPath` gives its way. Of several people in the picture, copy one at a time.

### Several people of one film

One person is copied at a time. Whoever comes later gets the camera of the first person and so stands in the same room, as far away as the film shows it (for what a meter is there, see “Distance” below). To Ruyi you can simply say: “There are two people in this video. Copy the one on the left first, then the one on the right, put them into one room and tell me how far apart they are.”

Read the whole picture for the first person and copy that one as usual. Choose somebody who stands on the floor, whose feet are visible all the time and whom nobody covers. If you know the focal length and the pitch of the camera, give them:

```json
{"source":"inbox/clip.mp4", "read":{"start":3, "seconds":8, "cuts":[5.2]}, "cameras":[{"focalPixels":1200}]}
```

Read the second person with the same `start`, `seconds` and `cuts`, with a `crop` around everything that this person walks through, and give `cameraPath` the `lens.json` of the person before. The third one gets that of the second, and so on:

```json
{"source":"inbox/clip.mp4", "read":{"start":3, "seconds":8, "cuts":[5.2], "crop":[900, 0, 700, 1080]}, "cameraPath":"jobs/<job ID of the first person>/lens.json"}
```

- **Distance.** `note` summarizes the horizontal distance between pelvises. For each shot, see `film.shots[].room` in `follow.json` or the receipt. Each `people` row names an earlier job. `apartMetres` gives the minimum, mean and maximum. `fartherMetres` is the mean difference in depth, positive for farther away. Walking past can cancel the signed mean, but the uncertainty calculation uses absolute depth. Only frames with readings or `points` for both count. `madeUpFrames` lists gaps with the end excluded. Fewer than a third of the frames together means no distance.
- **Tall and short.** The size in the picture alone does not tell a small person from one who is far away. If the feet are on the floor of the first person, the engine uses their place to tell the two apart: it finds out how large the person is, fits in a room that is scaled by that, and moves the whole take to where the feet stand (`placedBy` is `floor`). The take always has the engine's own body, and the steps are not stretched. So on a long way somebody of quite another size ends up a little off at both ends.
- **Reliability.** `unsureMetres` estimates the error. If `trusted` is false, check `camera` and `unseen` in `follow.json` under `look`. Check the first job for camera movement, lost background tracking or an off-centre crop. Refit it on the full picture and reuse the new `lens.json`. A measured `cameraPath` helps with a moving camera. If the feet are hidden or raised, give the height ratio, for example `"proportions":{"whole":0.92}`. For a shot retained with different readings, scale or camera, name it in `shots` to refit it.
- **Somebody who is carried or stands higher.** The place comes from the size alone, and `look` says from which frame to which, how high above the floor, and who is beside. The engine does not know who carries whom, so the two bodies will not fit together exactly. Feet that are off the floor for longer than a jump, or higher than a jump of that length gets them, count as carried. Give `whole` for a child, who is placed too far away otherwise. The take still has the engine's body: its feet hang as high as in the film, and its hips are higher than those of the child, by as much as the row says.
- **Somebody who is covered.** The reader guesses a place even for limbs that lie behind the person in front, and the engine hardly follows those. Pictures in which half of the person or more is covered are listed. If more than two thirds of the pictures are like that, shoulders and arms included, the shot is refused. Somebody whose hips and legs alone are hidden, behind a desk, is copied, placed by size and marked as not trusted. This works if the person in front was copied before, or if the reader itself is not sure.
- **Two people who pass each other.** Pictures whose reading lies on somebody who was copied before are not used. The movement there is made up from the pictures around, and `look` says which frames these are. If most of a shot is like that, it is refused: the reader probably took the same person again, so read it with a `crop` around the other one. If it is meant to be the same person, copied anew from other readings, say `"samePersonAs":"<ID of that job>"`, and the room does not hold that person twice. If it is the earlier copy that went over to this person, that is named too, and that person has to be copied again. If both readings change over at the same moment, neither lies on the other. Then `look` can only say that it looks like a change, and you have to compare the pictures before and after.
- **Using them together.** Name each as `source` in `motion_scene`, without `place`, and they stay where they are. `lens.json` is the same camera: to see it beside the film, render it in the format of the picture that the first person was read from, not of the crop. Imported into UE one by one, each starts where its character stands, and the distance is lost.
- **Sharing a camera.** Use a finished job and keep its files. Both readings must have the same `read.start` if recorded. For different crops both must record the full picture size and the job must record the crop position. If only the job lacks this information, repeat its request with `previous` and omit `shots`. For an external camera, give the path to the first job and its `lens.json` to the next. The first `whole` is relative to the engine’s body. Later `whole` values and `room.size` are relative to the first person. In shots with `firstPersonMetres`, distances assume a height of 1.76 m. For 1.60 m multiply by 0.91. `awayMetres` measures horizontal distance from the camera.

Measured with invented films, two shots, really 1.89 m apart, as a draft: 1.90 and 1.92 m for people of the same size, and 1.90 and 1.92 m if the second one is a tenth larger. That is with a first person exactly as tall as the engine's body and a reader without habits. Before, somebody a tenth larger was 0.3 to 0.4 m off towards the camera. It has not been measured with a real film of several people.

The reader has two pose models: `full` of the package, and `heavy`, a larger file beside it that is used without a word when it is there. The readings file records which one read the film (`model`); `film` in `follow.json` and `rlink.film` in the receipt say it as `readerModel`. Readings made before do not say, and then the field is absent rather than guessed.

## Control hands and feet with world-space targets

Adding `targets` to `motion_compose` adjusts the left and right palms and ankles on one output motion at the same time. The example uses Y-up world coordinates in meters, and frame numbers are the 30 fps main-motion frame numbers after trimming, resampling and joining.

```json
{
  "clips":[{"source":"inbox/walk.npz"}],
  "targets":[
    {"joint":"right-hand","frame":20,"position":[-0.3,1.3,0.5],"falloffFrames":8,"toleranceMetres":0.02}
  ],
  "blender":false,"unreal":false
}
```

- `joint` takes `left-hand`, `right-hand`, `left-foot`, `right-foot`. Each joint can be specified only once in the same frame. At most 32 targets. `falloffFrames` controls the smooth falloff distance on both sides, default 6 frames. Hand and foot targets constrain position, keep the wrist or ankle rotation in world space, and affect the corresponding elbow and shoulder or knee and hip. Applies to SOMA and SMPL-X. G1 does not support human two-bone IK.
- When a target is too far or too close, the reachable distance is limited by bone segment length; `reachClamped` records whether that limit was reached. The root is not moved to force the target. When a loop boundary conflict occurs, keeping the closed loop still takes priority. Check `beforeMetres`, `errorMetres` and `passed` for each target in the main motion's `targets`, and `effector_targets` in the receipt. Even if a target does not meet tolerance, a new motion with the measured error is still delivered. At that point, readjust the target position or modify the pose.
- Use `motion_analyze` to re-check the same set of targets on the generated main motion. The analysis tool uses source frames, only measures, and does not perform IK. The rotation solve preserves bone length; character-specific joint angle limits and full-body collision constraints are not yet applied.

## Scene contacts, obstacle avoidance, and constraint verification

After confirming `kimodo_info.rlink.capabilities.sceneConstraints` is true, `motion_analyze`, `motion_compose`, and `motion_loop` share `scene`, with 1 to 24 items per call. First use `motion_analyze` and the source motion to measure. To attempt correction, confirm the `sceneRepair` capability is available, then explicitly pass `"repairScene":true` to the other two tools. The following example makes the right palm touch a specified point and keeps the left palm clear of a static box in a SOMA standing motion. Replace the coordinates with the actual prop positions in the scene.

```json
{
  "clips":[{"source":"inbox/idle.npz"}],
  "scene":[
    {"joint":"right-hand","mode":"contact","startFrame":23,"endFrame":28,
     "position":[-0.213789,0.867096,0.004717],"toleranceMetres":0.003},
    {"joint":"left-hand","mode":"avoid","startFrame":22,"endFrame":29,
     "boxMin":[0.263677,0.836848,0.110037],"boxMax":[0.311677,0.872848,0.150037],
     "radiusMetres":0.005,"toleranceMetres":0.0002}
  ],
  "repairScene":true,"blender":true,"unreal":false
}
```

| Field | Meaning |
| --- | --- |
| `joint` | `left-hand` and `right-hand` measure the palm; `left-foot` and `right-foot` measure the ankle; `pelvis` measures the pelvis |
| `startFrame`, `endFrame` | Zero-based; start inclusive, end exclusive. The default covers the selected range. Analysis uses absolute frames in the source file. Joins and loops use final output 30 fps frames, including the actual seam and the closing final frame |
| `position` | World coordinates with Y up, in meters. Used only for a `contact` point target. Error is the distance from the joint center to the target |
| `boxMin`, `boxMax` | Static axis-aligned box in the same coordinate system. For each dimension, the lower bound must be less than the upper bound. Use either this or `position` |
| `radiusMetres` | Applies only to boxes. Default 0; allowed range 0 to 0.25 meters. Computed as a small sphere at the joint center. For a `contact` target, the sphere surface touches the nearest box face. `avoid` checks penetration only |
| `toleranceMetres` | Default 0.005 meters; allowed range 0 to 0.25 meters. Checked frame by frame. Exceeding the tolerance counts as a violation |

Boxes use signed distance; inside is negative. After subtracting the joint radius, the absolute value of a negative value is the penetration depth, and a positive value is the separation distance. When a foot or ankle specifies a `contact` box and the joint center is directly above the top face, also report the hover gap at discrete sample frames as `maxHoverMetres` and `hoverFrame`. When there is insufficient evidence, they are null.

When `kimodo_info.rlink.capabilities.sceneSweep` is true, box penetration also checks linear interpolation of world coordinates between adjacent frames within the time window. The check is limited to the specified joint point or sphere. It does not extrapolate beyond the time window, cross missing frames, or simulate bone rotation arcs, fingers and palms, soles, meshes, dynamic props, or friction. For fixed-point contact, the peak linear interpolation error must be at an endpoint.

- Output is in the `scene` of `analysis.json` or `edit.json`; in the receipt it is at `rlink.analysis.scene` or the master's `scene`. `scene_constraints` independently reports constraint quality. `state=done` means only that delivery is complete. Any measured violation means `failed`; missing frames with no observed violation means `inconclusive`; `passed` only when all requested frames have evidence and satisfy the constraints.
- `constraints` are numbered from 1 in request order and list `measuredFrames`, `missingFrames`, `violatedFrames`, the peak frame `peakFrame`, maximum penetration `maxPenetrationMetres`, and contact error `maxContactErrorMetres`. Values that are not measured or not applicable are null. The analysis `issues` gives a locatable peak frame and joint; `numericStatus` retains the results of other threshold and target checks.
- `violatedFrames` counts only failing sample frames. `violatedIntervals` separately counts intervals where both endpoints pass but the interior exceeds tolerance. The peak position is `peakFrame + peakFraction`; for deepest penetration, also use `penetrationFrame + penetrationFraction`. The fractional part is 0 to 1, inclusive of 0 and exclusive of 1; 0 denotes the sample frame. An issue interval with a between-frame peak covers both endpoint sample frames. If there is only a between-frame collision, endpoint IK does not automatically choose a detour path; it keeps `diagnostic_only` and the diagnostic that did not pass.
- Correction affects only the corresponding arm or leg for SOMA and SMPL-X, preserving the root trajectory and wrist and ankle world orientation. G1 and the pelvis are measurement only. When the same joint has a constraint with missing frames, skip that joint. Target key poses and their falloff ranges, support frames of explicit foot locks, and the first and last two frames of a loop are retained with priority. Up to 4 frames outside the time window may be used for a smooth transition. End-effector position change per frame is at most 8 cm. If there is explicit ground, new ground penetration also blocks the modification.
- When both `repairScene` and `repairSeams` are enabled, horizontal seam smoothing avoids `contact` time windows. When only `scene` is passed, diagnostics do not change the behavior of other editing steps.
- The solver tries full amplitude, half, then one quarter in order. It reverts if there is no improvement, a new constraint violation is created, an existing exceedance worsens, or an excessive joint discontinuity is caused. `before` and `after` in `scene.repair` record measurements before and after scene correction. `stages` lists modifications or skip reasons by joint. `applied` means a change with measured improvement was adopted; still review the final `scene.status` and each residual. `unchanged` means no attempt was needed or possible; `rejected` means the proposal did not pass checks; `not_requested` means measurement only.
- `displacementLimitedFrames` records the number of frames that hit the end-effector displacement limit; `reachClampedFrames` records the number of frames that hit the bone-segment reach limit. `stages[].peakFrame` and `maxCorrectionMetres` give the actual maximum correction and its frame number.
- The original motion and digest are retained. Use the new master as the `source` for `motion_analyze`, bind its `expectedSources`, and pass the same `scene` to verify independently. For a 15-point estimated source, the result reflects only the geometry of the restored skeleton. If the target requires full palm contact or scene prop interaction, also check the actual character and prop.

## Narrow spaces, body volume, and reach

Use `space` to verify static space. Coordinates must be in the same world space as the original motion, with Y up and lengths in meters. First convert the engine's props, walls, and corridor boundaries to this coordinate system. You can pass 1 to 24 per call. Use `motion_analyze` below to check whether the moving character stays inside the corridor, whether the left arm hits the partition, and whether the right wrist's range of motion covers the handle. Use the character's measured radius and position.

```json
{
  "source":"inbox/walk.npz",
  "space":[
    {"mode":"inside","joint":"body","boxMin":[-0.70,-0.15,-1],"boxMax":[0.70,2.2,6],"radiusMetres":0.06},
    {"mode":"avoid","joint":"left-arm","boxMin":[-0.70,0.4,1.2],"boxMax":[-0.25,1.5,1.24],"radiusMetres":0.05},
    {"mode":"reach","joint":"right-hand","position":[0.52,1.05,1.20],"startFrame":24,"endFrame":30}
  ]
}
```

- `inside` requires the volume to stay inside the axis-aligned box. `avoid` requires the volume to avoid the box. Every `boxMin` coordinate must be less than the corresponding `boxMax`. Specify the radius explicitly as `radiusMetres`, greater than 0 and no more than 0.5. The allowed error `toleranceMetres` defaults to 0 and has a maximum of 0.25. Exact tangency may pass.
- `pelvis`, `left-hand`, `right-hand`, `left-foot`, and `right-foot` use spherical volumes for the pelvis, palms, and ankles respectively. `body` places equal-radius capsules along the major bone segments of the torso, head, both arms to the wrists, and both legs to the toes. You can use `torso`, `head`, `left-arm`, `right-arm`, `left-leg`, and `right-leg` separately to specify different radii. Unspecified clothing, props, and finger shapes are outside the measurement scope.
- Continuous obstacle avoidance linearly interpolates joint world coordinates between adjacent frames. `violatedFrames` counts sampled frames. `violatedIntervals` separately counts inter-frame intervals where both endpoints pass but the volume enters in between. `peakFrame + peakFraction` in the evidence corresponds to the measured peak instant. `peakSegment` gives the indices in the source skeleton of the two endpoints of that bone segment. Collision depth is the maximum value measured. Intervals close to the boundary where safety cannot be confirmed are recorded in `unresolvedIntervals`. If the game uses other interpolation, retargeting, or collision bodies, you must also validate on the target character.
- `reach` uses the current shoulder or hip position and the lengths of each segment to check whether the palm or ankle can geometrically reach the specified point or box surface. The maximum distance is the sum of the segment lengths. The minimum distance is the longest segment minus the sum of the remaining segment lengths, with a result of at least zero. `maxReachErrorMetres` gives the gap at the worst moment. Even within range, joint angles, grip direction, or occlusion may still restrict the motion. To verify contact that has occurred, add `contact` in `scene` separately.
- When `kimodo_info.rlink.capabilities.reachSweep` is true, fix each segment's bone length between adjacent frames, move the shoulder and hip anchors in a straight line in world space, and check whether it was ever too close to the target or went deep into the box without being able to reach any surface. If the bone length difference between adjacent frames for any segment exceeds 0.000001 meters and both endpoints pass, record that interval in `unresolvedIntervals`. Do not fabricate trajectories between missing frames. Inter-frame peaks and problem localization are the same as for continuous obstacle avoidance.
- Windows use zero-based `[startFrame,endFrame)`. Any observed violation makes it `failed`. Missing frames, an unsupported skeleton, or an undetermined path make it `inconclusive`. Hard filtering accepts only `passed`. The measurement itself does not rewrite the pose. After editing or repair, you can bind a new master digest and recheck under the same conditions.

## Foot Locking and Automatic Repair

Use `"lockFeet":true` or `"repair":true` in `motion_compose` and `motion_loop`. Run `motion_analyze` first and verify the actual ground height before enabling ground penetration repair. The following request measures the ground, detects isolated reverse spikes in the root trajectory, and attempts to reduce foot sliding with leg IK.

```json
{
  "clips":[{"source":"inbox/walk.npz"}],
  "repair":true,"lockFeet":true,"groundMetres":0,"blender":false,"unreal":false
}
```

- Do not trigger automatic repair or extra foot locking by default. The existing seam parameter `stabilizeFeet` is on by default and applies small root position corrections to overlap segments. When a plain blend would drag a planted foot along the ground, it instead repositions the foot in the air or adds a short step, and the following segment shifts as a whole (see below). `lockFeet` uses continuous support intervals for the ankle and toe separately on the complete final clip, at least 3 frames, with a maximum horizontal correction of 8 cm per correction, and preserves the ankle's world orientation. Support is inferred from speed and height. If no valid support is found, do not perform foot locking. When the other foot stands, `lockFeet` tries to turn a slide into a step and lists slides left alone because the foot bears weight under `carries`.
- `repair` checks only isolated root spikes and handles ground penetration when `groundMetres` is provided. Foot locking must be set separately with `"lockFeet":true`. Keep it off for deliberate foot sliding, movement on ice, or insufficient support evidence. To preserve horizontal sliding within a seam in full, you can also set `"stabilizeFeet":false`. G1 supports only root trajectory repair. Root spike handling is limited to large, single-frame reverse deviations of 15 to 80 mm. The maximum vertical lift of the root trajectory is 8 cm. Prolonged ground penetration or excessive deviations may require manual revision.
- Multi-segment joins attempt `seam_root` only when `"repairSeams":true` is set separately. When the horizontal acceleration peak is above 20 m/s² and more than 10% higher than the original clip peaks on both sides, smooth the horizontal trajectory in the composite overlap segment. Boundaries, support frames, support speeds, hand and foot targets and their falloff intervals, and all vertical coordinates remain unchanged. The correction displacement is at most 20 cm and does not exceed the seam's original maximum single-step displacement. Keep only solutions that reduce the local acceleration peak by more than 10% and do not increase the maximum single-step displacement. Leave it off by default when scene anchors or prop positions are sensitive. Check actual changes with `maxCorrectionMetres`, `peakFrame`, `changedRanges`, and `seams`.
- The master and `repair.stages` in `edit.json` record each item as `accepted`, `skipped`, or `rejected`, including the rejection reason and candidate measurements. The original contact intervals are fixed. Check target improvement step by step and limit new peaks in rotation, acceleration, sliding, and ground penetration. If improvement is insufficient or a guardrail is exceeded, roll back that step. `status=unchanged` means no corrections were adopted.
- Each seam's `feet` describes how the feet transition. When `method` is `fade`, it is a plain blend and bit-for-bit identical to leaving it untreated; when it is `stepped`, `slidesBefore` is the foot sliding that a plain blend would produce, `alignedOn` is which foot or body part is used for alignment, `shiftXZMetres` is the following segment's translation along X and Z, and `left` and `right` are `stays`, `outgoing step`, `incoming step`, or `added step`. `slides` is the foot sliding still present in the final clip, remeasured after all subsequent corrections; `inSource` being true means it was already in the asset. The `seam_sliding` check is `passed` when there is no foot sliding; otherwise it is `inconclusive`, and `reason` states which foot, which frames, how far, and what to do about it. When scene anchors are present, verify the footfalls after translation. A foot that stands and skates within a few frames to another place without being lifted counts as sliding too. When the horizontal acceleration at a seam is high (over 20 m/s² and over twice that of the clips) or such a slide remains, `warnings` names the place and suggests `repairSeams`, `phaseSearchFrames` or a longer `blendFrames`. Joining a clip that walks on the spot with one that travels is warned about as well.
- `motion_audition` and `motion_analyze` report `footSlideMetres` and `footSlideFrames`: the longest interval where both the ankle and toe are low enough to be at standing height but are still moving. It judges by height and can catch fast foot drag that support identification by speed misses. `null` means there is no reference standing frame. In audition ranking, each 1 cm of sliding is equivalent to a 1-point deduction; no deduction is made when the `intent` of the clip or of one of its phases is `slide`; `biomechanics.activity` alone does not count. Both tools check for root jumps by default. A short spike above 9 m/s can cause a `failed` status with a `rootLeapMetres` issue and its frame range. Steady travel above 9 m/s prompts a warning to check `sourceFps`. `motion_compose`, `motion_loop`, `kimodo_generate` and asset import report these checks in `warnings`.
- `before` and `after` are the data before and after repair respectively; `delivered` contains the measured results after final quantization and explicit user hand and foot target overrides. For closed-loop processing, satisfy the closed loop first, then determine whether the correction is still valid. `inPlace` evaluates foot contact in the motion coordinates with `removedTravelMetres` restored. The master `metrics` and a separately run `motion_analyze` always check the actually saved trajectory and re-estimate contact intervals from the final pose and speed. The two contact statistics cannot be subtracted directly.
- Repair writes only to a new job. Keep the original motion and original digest, and compare the output clip with the actual target character before adopting it.

## Codes of the conclusions

When a host asks for the list of conclusions (`_meta["ruyi.hyperlink/host"] = {"findings": [1]}`, see `docs/10-ruyi-hyperlink_EN.md`), every row has, beside its sentence, a `code` that does not change, so that another program can say it in the person's language. No sentence is changed. What can be said comes as data:

- `seconds`: from which second to which, in the file that `frames` counts in. A take of this engine has 30 frames a second. For a file that was handed in (`motion_analyze`, `motion_audition`, `kimodo_review`) it is the `sourceFps` of the request, as the report of the job states it. If the report does not state it, `seconds` is absent.
- `value` with its `unit`: how much. The tables say it where it is something else than how far beyond.
- `limit` gives the upper bound exceeded by `value`. The sentences for `flight_high` and `analysis_frame_limit` include it. Rows from reports use the limit in the report.
- `args.part`: the part of the body, `args.other`: the other part that it meets, `args.hand`: the hand that holds the thing. In the codes read from sentences they are always one of these names: `head`, `forehead`, `chin`, `back-of-head`, `neck`, `chest`, `breastbone`, `belly`, `back`, `upper-back`, `lower-back`, `spine`, `torso`, `pelvis`, and with `left-` or `right-` in front `hand`, `fingers`, `wrist`, `forearm`, `elbow`, `upper-arm`, `arm`, `shoulder`, `chest`, `ribs`, `waist`, `hip`, `thigh`, `knee`, `shin`, `leg`, `ankle`, `foot`, `toes`, `cheek`, `jaw`. Rows from reports have the names of the report; `touch_missed`, `touch_note` and `bodies_overlap` have the person in front, as before: `anna.left-hand`.
- `args.object`: the thing. `args.performer`: the person, `args.partner`: the other person. `args.take`: the take.
- `args.asked`, `away`, `needed`, `total`, `turned`, `tilted`, `steps`, `cm`, `way`: see the tables. A row has at most six `args`; what else there was is in the sentence.

Most of the data are read from the sentence, so old jobs have them too; what a sentence does not say is not given. A sentence that no table knows has `code=warning` (`problem` for a problem sheet, `touch_note` for a touch). What a GLB or a file for the 3D player leaves out stands in the `notes` of that file and is no row of the list. The texts of a problem sheet are those of the interaction report without its kinds, so most of them are `problem`; `motion_analyze` has the kinds.

A failed job also has `cause`: `{"code": …}`, with `value`, `limit` and `unit` when the memory of the card was too small. The sentence `error` and the field `code` stay as they were.

Codes that are put together by a rule:

- `<name>_<status>` for a part of a report that is not read one by one, for example `scene_repair_rejected`. The status is one of `failed`, `partial`, `reverted`, `rejected`, `conflict`, `inconclusive`, `unavailable`, `not_verified`.
- The name of a measurement that is beyond a limit of the request: the field of the request in lower case with underscores: `max_root_step_metres`, `peak_rotation_degrees`, `max_contact_step_metres`, `max_contact_drift_metres`, `max_contact_path_metres`, `max_penetration_metres`, `max_root_acceleration`, `peak_angular_speed_degrees`, `frames_min`, `frames_max`, `speed_min`, `speed_max`, `turn_min_degrees`, `turn_max_degrees`, `path_min_metres`, `path_max_metres`, `displacement_min_metres`, `displacement_max_metres`, `rise_min_metres`, `rise_max_metres`, `max_loop_root_gap_metres`, `max_loop_foot_gap_metres`, `max_loop_velocity_gap`, `max_loop_rotation_degrees`, `max_loop_contact_mismatch`, `max_six_point_penetration_metres`, `start_speed_min`, `end_speed_max`, `braking_min_fraction`, `sideways_min_fraction`, `forward_min_fraction`, `forward_max_fraction`, `apex_min_metres`, `abs_turn_min_degrees`, `steps_min`, `steps_max`.
- The same for a limit in `biomechanics`: `left_elbow_flexion`, `left_knee_flexion`, `right_elbow_flexion`, `right_knee_flexion`, `trunk_lean`, `pelvis_tilt`, `shoulder_tilt`, `shoulder_pelvis_yaw`, `lower_spine_swing`, `lower_spine_twist`, `middle_spine_swing`, `middle_spine_twist`, `upper_spine_swing`, `upper_spine_twist`, `neck_swing`, `neck_twist`, `left_upper_arm_swing`, `left_upper_arm_twist`, `left_forearm_swing`, `left_forearm_twist`, `left_wrist_swing`, `left_wrist_twist`, `left_thigh_swing`, `left_thigh_twist`, `left_shin_swing`, `left_shin_twist`, `left_ankle_swing`, `left_ankle_twist`, `right_upper_arm_swing`, `right_upper_arm_twist`, `right_forearm_swing`, `right_forearm_twist`, `right_wrist_swing`, `right_wrist_twist`, `right_thigh_swing`, `right_thigh_twist`, `right_shin_swing`, `right_shin_twist`, `right_ankle_swing`, `right_ankle_twist`.
- `clearance_more`, `self_clipping_more`, `grip_more`, `parts_more`, `effort_more`, `support_more`, `joints_more`, `flow_more`, `eyes_more`: the next finding of a category, of which the short form of the interaction report has only the sentence.

**Read from sentences: reach, hands and feet**

| Code | Meaning | Data |
|---|---|---|
| `hands_exchanged` | the places of the two hands look exchanged | `value` (m) |
| `out_of_reach_note` | a place is out of a limb's reach | `value` (m), `part` |
| `pelvis_followed` | the pelvis moved to reduce a miss | `value` (m), `part`, `after`, `before` |
| `pelvis_held` | the pelvis kept its path after a trial | – |
| `too_close_to_fold` | a place is too close: elbow or knee cannot fold further | `value` (m), `part` |
| `position_missed` | a hand or foot misses its position | `value` (m), `part` |
| `wrist_off` | a wrist is not at the asked angle (`value`: where it is, `asked`: what was asked for) | `value` (degrees), `part`, `asked` |
| `palm_off` | a palm faces another way | `value` (degrees), `part` |
| `held_tip_off` | what a hand holds points elsewhere | `value` (degrees), `part` |
| `direction_missed` | the thumb side, or what the hand holds, misses its direction | `value` (degrees), `part` |
| `contact_drift` | a part drifts while it should stay in its place (`object`: on what, if it is a thing) | `value` (m), `part`, `object` |
| `contact_cannot_stay` | a foot should stand still in frames in which it takes steps | `part` |
| `foot_slips` | a supporting foot slides or hops | `value` (m), `part` |
| `heel_raised` | the solver raised the heel to ease the ankle | `value` (degrees), `part` |
| `seat_walk_in` | a walk ends directly in a sitting pose, so the feet may land under the seat | `object` |
| `seat_facing_back` | the pelvis faces the back of the seat, measured from the seat's forward direction | `value` (degrees), `object` |
| `foot_pivot_off` | a pivoting foot stands off its place | `value` (m), `part` |
| `long_step` | a foot travels far in one step | `value` (m), `part` |
| `knee_turns_back` | a knee turns back | `value` (degrees), `part` |
| `leg_twisted` | a foot stays planted while the pelvis turns away: the leg is twisted | `value` (degrees), `part` |
| `head_short_of_look` | the head does not reach the point to look at | `value` (degrees), `part` |
| `long_way_round` | a long thing swings the long way (`needed`: the degrees that the short way takes) | `value` (degrees), `object`, `needed` |

**Read from sentences: pelvis and floor**

| Code | Meaning | Data |
|---|---|---|
| `pelvis_off_in_flight` | the pelvis is off inside a flight | `value` (m) |
| `pelvis_slides` | the pelvis slides on its support | `value` (m) |
| `pelvis_lowered` | the pelvis was lowered | `value` (m) |
| `pelvis_sinks` | the pelvis sinks for long steps | `value` (m) |
| `pelvis_too_fast` | the pelvis moves faster than people do (`value`: its speed) | `value` (m/s) |
| `turn_goes_back` | a turn over the head or to the side goes back through upright | – |
| `toes_below_floor` | toes below the floor | `value` (m) |
| `foot_below_floor` | a foot below the floor | `value` (m) |
| `below_floor` | a part below the floor | `value` (m), `part` |
| `slides_on_floor` | the body slides over the floor | `value` (m) |

**Read from sentences: bodies, limbs and things**

| Code | Meaning | Data |
|---|---|---|
| `thing_through` | a part goes right through a thing | `value` (m), `part`, `object` |
| `thing_inside` | a part is inside a thing | `value` (m), `part`, `object` |
| `load_inside` | a carried thing, or one on `keys` of its own, is inside something | `value` (m), `object` |
| `load_cuts_corner` | a thing in both hands takes the short way through or past the body while it turns | `value` (degrees), `object` |
| `hand_in_air` | somebody sits and an idle hand stays in the air over the thigh | `value` (m), `part` |
| `cup_not_at_lips` | the request says drink, and what the hand holds never comes to the lips | `value` (m), `object` |
| `legs_through` | one leg inside the other | `value` (m), `part`, `other` |
| `hand_in_torso` | a hand or forearm inside the trunk, measured on the skin | `value` (m), `part`, `other` |
| `limbs_through` | a limb inside a limb or the body | `value` (m), `part`, `other` |
| `held_through_body` | what a hand holds goes through the body (`part`: through what) | `value` (m), `part`, `hand`, `object` |
| `joint_snaps` | a joint turns far within one frame: it snaps | `value` (degrees), `part` |
| `ankle_wrung` | a foot is turned about its shin farther than an ankle goes | `value` (degrees), `part` |
| `ankle_wrung_in_clip` | the clip has it turned like that itself, and this edit leaves it | `value` (degrees), `part` |
| `wrist_wrung` | a hand is turned about its forearm farther than a wrist or forearm goes | `value` (degrees), `part` |
| `people_in_each_other` | two people stand in each other | `performer`, `partner` |
| `people_pass_through` | a limb passes through another person between frames | `part`, `other`, `performer`, `partner` |
| `people_overlap` | one person's part inside another | `value` (m), `part`, `other`, `performer`, `partner` |
| `held_through_partner` | what one person holds goes through another | `value` (m), `part`, `object`, `performer`, `partner` |

**Read from sentences: holding and letting go**

| Code | Meaning | Data |
|---|---|---|
| `snap_pulls` | snap pulls a thing far | `value` (m), `part`, `object` |
| `taken_from_afar` | a thing is taken from a distance and floats | `value` (m), `part`, `object` |
| `askew_in_hand` | a thing lies askew in the hand | `value` (degrees), `part`, `object` |
| `other_way_round` | a thing lies the other way round in the hand | `part`, `object` |
| `jumps_when_let_go` | a thing jumps when let go | `value` (m), `object` |
| `moves_without_hand` | a thing moved while the hand that holds or drives it was elsewhere (`away`: how far) | `value` (m), `part`, `object`, `away` |
| `no_hand_assigned` | a door or drawer moves and no hand is named for it | `value` (m), `part`, `object` |
| `hand_taken_for_idle` | a hand that has a place to reach was left hanging | `value` (m), `part` |
| `elbow_above_shoulder` | the elbow of a placed hand stands above the shoulder | `part` |
| `part_waits` | a door or drawer waits until the hand is there | `part`, `object` |
| `let_go_moving` | let go while the hand still moves (`value`: speed of the hand) | `value` (m/s), `part`, `object` |
| `put_down_beside` | put down beside where it was taken, or tilted (`tilted`: degrees) | `value` (m), `object`, `tilted` |
| `thing_ends_below_floor` | a thrown thing ends below the floor | `value` (m), `object` |
| `thing_flies_off` | a thing leaves the hand unlike the hand moves (`value`: speed of the thing) | `value` (m/s), `part`, `object` |
| `thing_floats` | a thing floats beside the hand that holds it | `value` (m), `part`, `object`, `performer` |
| `base_things_again` | a thing that the base already holds was written again | – |
| `base_things_left_out` | things of the base were left out | – |

**Read from sentences: doors, drawers and other parts that move**

| Code | Meaning | Data |
|---|---|---|
| `moves_alone` | a part moves or speeds up while nobody is on it | `object` |
| `stops_dead` | a part stops from one frame to the next | `object` |
| `hand_flies` | a part drags the hand along (`value`: speed of the hand) | `value` (m/s), `part`, `object` |
| `too_heavy` | a part takes more force than people give (`value`: the force) | `value` (N), `part`, `object` |
| `part_not_shut` | a part ends open a crack (`value`: how far) | `value` (degrees), `object`, `value` (m) |
| `part_does_not_latch` | a part comes to its latch too slowly to click shut (`value`: its speed) | `value` (m/s), `object` |

**Read from sentences: blows, accents and rhythm**

| Code | Meaning | Data |
|---|---|---|
| `blow_spent` | the blow has spent itself before the target (`value`: speed on landing) | `value` (m/s), `part`, `object` |
| `blow_stops_short` | a blow that should go through does not (`value`: speed after it) | `value` (m/s), `part`, `object` |
| `blow_is_a_touch` | too slow to be a blow (`value`: speed on landing) | `value` (m/s) |
| `swing_loses_speed` | a swing loses its speed midway | `object` |
| `accents_run_on` | accents do not stop on their frame (`value` of `total`) | `value`, `total` |
| `accent_weak` | an accent moves too little to be seen (`value`: the fastest speed) | `value` (m/s) |
| `accent_off_beat` | an accent is beside its beat or word (`way`: `after` or `before`) | `value` (frames), `way` |
| `rhythm_even` | the rhythm is too even | – |

**Read from sentences: steps**

| Code | Meaning | Data |
|---|---|---|
| `steps_missing` | the body travels and no steps were asked for (`value`: how far) | `value` (m) |
| `steps_need_pelvis` | no steps: a pose of the walk has no place for the pelvis | – |
| `steps_flight_inside` | no steps: a flight lies inside the walk | – |
| `steps_no_way` | no steps: the pelvis neither travels nor turns | – |
| `walk_hurried` | faster than people walk from rest to rest, `value` is the time that they take | `value` (s) |
| `steps_do_not_fit` | the steps do not fit into the frames (`value`: steps, `needed`: frames) | `value` (steps), `needed` |
| `step_count_differs` | another number of steps than asked for (`value` instead of `asked`) | `value` (steps), `asked` |
| `steps_count_misplaced` | steps stands on the wrong pose | – |
| `step_on_other_foot` | a step comes down on the other foot (`part`: the asked one) | `part` |
| `legs_cross_in_steps` | knees or legs pass through each other while the body turns in a walk | – |
| `run_too_short` | a run is too short for a step (`value`: its frames) | `value` (frames) |
| `run_too_fast` | a run is faster than people run (`value`: its speed) | `value` (m/s) |
| `run_too_slow` | a run at the pace of a walk (`value`: its speed) | `value` (m/s) |
| `run_push_hard` | a run speeds up or brakes harder than legs can (`value`: how hard) | `value` (m/s2) |

**Read from sentences: how it moves**

| Code | Meaning | Data |
|---|---|---|
| `foot_shoots` | a foot shoots forward (`value`: how far) | `value` (m), `part` |
| `walks_sideways` | the body walks sideways (`value`: how far) | `value` (m) |
| `arms_hang_still` | arms hang still while walking (`steps`: how many steps) | `steps` |
| `never_stands_up` | never stands up straight (`value`: how far the straighter knee is bent) | `value` (degrees) |
| `walk_crouched` | a walk on bent knees (`value`: how far the straighter one is bent) | `value` (degrees) |
| `steps_by_hand` | footsteps placed by hand (`value`: how many) | `value` (steps) |
| `stop_and_go` | the whole body comes to rest several times between moves (`value`: how often) | `value` (times) |
| `jump_stiff` | a jump looks stiff | – |
| `flight_high` | a flight rises too high (`limit`: what people reach) | `value` (m), `limit` |
| `flight_turn_uneven` | the turning force differs within a flight (`value`: how many times as strong, `turned`: the whole turn in degrees) | `value` (times), `turned` |
| `flight_turn_short_way` | a turn in the air is read the short way | – |
| `teleport` | the root jumps in one frame | `value` (m) |
| `root_speed_high` | high root speed, check travel and `sourceFps` | `value` (m/s) |
| `analysis_frame_limit` | the clip exceeds the analysis frame limit | `value` (frames), `limit` |

**Read from sentences: joins, loops and clips**

| Code | Meaning | Data |
|---|---|---|
| `join_turn` | a joint turns too fast at a join | `value` (degrees), `part` |
| `joins_rough` | rough joins | – |
| `foot_slides` | a foot slides over the floor | `value` (cm), `part` |
| `time_map_reverted` | the new timing was taken back | – |
| `expected_frames_old` | expectedFrames has the length of older engines | – |
| `saved_frame_count` | the saved frame count is kept to fit the edit | – |
| `walk_and_spot_joined` | clips on the spot joined with travelling ones | – |
| `clip_short` | a clip takes very few frames (`value`: how many) | `value` (frames) |
| `loop_played_again` | a closed loop played again through a fade | – |
| `clip_turned` | a clip was turned to go on in the same direction | `value` (degrees) |
| `root_dropped` | the separate UE root is dropped | – |
| `loop_sways` | the loop sways in between | `value` (m) |
| `frames_left_out` | frames of the base are left out (`value`: how many) | `value` (frames) |
| `loop_end_apart` | a thing ends away from where it begins | `value` (m), `object` |
| `loop_end_turned` | a thing ends at another angle than it starts | `value` (degrees), `object` |
| `draft` | a draft, not measured | – |

**Read from sentences: scenes of several people**

| Code | Meaning | Data |
|---|---|---|
| `touch_off` | a hand is away from its place on a thing that is handed over | `value` (m), `part`, `object`, `performer` |
| `touch_short` | stops short of the other person | `value` (m), `part`, `other`, `performer`, `partner` |
| `strike_too_early` | a blow is there too early (`value`: frames) | `value` (frames), `part`, `performer` |
| `touch_weak` | lands too slowly (`value`: its speed) | `value` (m/s) |
| `touch_hand_off` | a person's hand is off its place | `value` (m), `performer` |
| `thing_handover_jerks` | a thing jerks when it changes hands (`value`: change of speed within a frame) | `value` (m/s), `object` |
| `scene_moved` | a scene was moved to go on (`turned`: degrees) | `value` (m), `turned` |
| `performer_glides` | a performer glides to the next scene | `value` (m), `performer` |
| `foot_slides_at_join` | a foot slides at a join | `value` (m), `part`, `performer` |
| `travel_uneven` | one travels more or less than the others | `value` (m), `performer` |
| `scene_things_lost` | things of a scene were left out | – |
| `scene_too_long` | takes go past the longest scene | – |
| `no_room_for_life` | small movements have no room | – |
| `performers_unsettled` | two performers wait for each other, and the solution still moves | `value` (mm) |
| `scene_not_measured` | touches and overlaps could not be measured | – |
| `performer_not_judged` | a person's motion could not be judged | `performer` |
| `face_not_made` | eyes and mouth of a person could not be made | `performer` |
| `extras_not_saved` | face and loose parts of a person could not be saved | `performer` |

**Read from sentences: performances, things and files beside them**

| Code | Meaning | Data |
|---|---|---|
| `frames_of_take_left_out` | things outside the take were left out | – |
| `no_hit_found` | no hit found for tempo | – |
| `feet_off_floor` | the whole take is above the floor | – |
| `limb_out_of_reach_styled` | a styled limb no longer reaches | `value` (m), `part` |
| `hits_without_beat` | hits without a beat of their own (`value` of `total`) | `value`, `total` |
| `held_left_out` | what the hands hold was left out | – |
| `held_things_left_out` | held things left out for this body | – |
| `things_rest_outside` | things rest outside their part | – |
| `thing_turns_at_join` | a held thing turns at a join | `value` (degrees), `part`, `object` |
| `thing_shifts_at_join` | a thing changes place in the hand at a join | `value` (m), `part`, `object` |
| `thing_jumps_at_join` | a thing that nobody holds turns at a join | `value` (degrees), `object` |
| `things_in_world` | things are placed in the world, not in a hand | – |
| `performer_things_stay` | things held by others stayed behind | – |
| `character_scale_unread` | characterScale of a clip could not be read; 1 is used | – |
| `clips_scale_differs` | clips have different characterScale; that of clip 1 is used | – |
| `things_scale_differs` | things left out, other characterScale | – |
| `things_apart` | a thing stands elsewhere in another clip | `value` (m), `object` |
| `things_world_lost` | world things left out after a clip moved | – |
| `things_damaged` | objects.json is damaged | – |
| `thing_in_world` | a thing stands in the world for another body | `object` |
| `loose_parts_kept_first` | only the first loose parts were kept (`value` of `total`) | `value`, `total` |
| `face_and_loose_left_out` | face and loose parts left out | – |
| `loose_scale_differs` | loose parts left out, other characterScale | – |
| `face_damaged` | face.json damaged | – |
| `loose_origin_unknown` | loose parts of unknown making left out | – |
| `loose_made_differently` | a loose part is made differently in another clip | `object` |
| `file_not_made` | a file beside the motions could not be made | `object`, `performer` |

**Read from sentences: imports**

| Code | Meaning | Data |
|---|---|---|
| `project_errors` | the UE project logged errors of its own | – |
| `scripts_disabled` | scripts of the file were not run | – |
| `layers_not_combined` | FBX animation layers stay separate | – |
| `scale_guessed` | a BVH does not say its unit | – |
| `bones_without_bind` | FBX bones without bind matrices (`value`: how many) | `value` |
| `action_before_shows` | what an earlier Action left still shows | – |
| `rest_display` | the armature was shown in its rest pose | – |
| `scale_not_uniform` | object scale differs by axis, rotations are approximate | – |
| `spine_guessed` | the roles of the spine bones were guessed | – |
| `spine_unmapped` | spine bones without a role | – |
| `bones_guessed` | the bones were told apart by their places | – |
| `fingers_unmapped` | finger joints without a match have a relaxed pose | – |
| `toes_unknown` | no toes recognised (`part`: the foot) | `part` |
| `rest_pose_lies` | the rest pose does not stand: probably another up axis | – |
| `rest_pose_replaced` | the rest pose is no standing body, so the clip was measured from another frame (`value`) | `value` |
| `soles_levelled` | the sole tilt changed by up to `value` degrees | `value` (degrees) |
| `soles_unsure` | the legs of the rest pose stand apart and nothing shows whether its feet are tilted | `value` (degrees) |
| `spine_bone_turned` | a spine bone is turned round against its neighbours; they carry its part | `value` (degrees), `object` |
| `trunk_bones_apart` | two bones of the trunk are turned round against each other, and nobody knows which one is wrong | `value` (degrees), `object` |
| `hand_turned_back` | the file turns a hand farther about its forearm than a person can; it was turned back | `value` (degrees), `part` |
| `foot_not_held` | a standing foot still drifts | `value` (m) |
| `foot_hold_limited` | the hold was reduced to prevent a sudden leg movement | – |
| `floor_height_unsure` | the upright stance is above the estimated floor | `value` (m) |
| `floor_contact_adjusted` | the body or hands were moved to clear the floor | – |
| `leg_length_unusual` | unusual leg length: check the unit | – |
| `virtual_bones_left_out` | virtual bones left out | – |
| `rate_scale_left_out` | the Rate Scale of UE was not applied | – |
| `bone_scale_left_out` | scales of bones are not kept | – |
| `clip_on_the_spot` | the clip walks on the spot (`value`: speed of the floor under the feet) | `value` (m/s) |
| `import_differs` | back on its own skeleton the clip differs from the source (`value`: degrees, `cm`: centimetres) | `value` (degrees), `cm` |

**Checks that did not pass**

| Code | Meaning |
|---|---|
| `effector_targets` | a hand or foot misses its place, or does not stay on what it holds |
| `limb_reach` | an arm or a leg is too short for its place |
| `contacts_kept` | what stood still in the source moves now |
| `body_clearance` | the body is inside something |
| `biomechanics_limits` | a joint goes beyond a limit of the request |
| `scene_constraints` | the motion breaks a rule of `scene` in the request |
| `space_constraints` | the motion breaks a rule of `space` in the request |
| `numerical_quality` | not all wanted takes met the limits |
| `analysis_limits` | a measured value is beyond a limit of the request |
| `seam_sliding` | a foot slides at a join |
| `time_map_guard` | the new timing was not used |
| `audition_constraints` | no take passed everything that was asked |
| `fit_takes` | not every take passed |
| `follow_review` | nobody has compared the take with the film |
| `craft_review` | nobody has watched the clip |
| `retarget_review` | nobody has compared the take with its source |
| `ue_asset_reload` | nobody has opened the asset in Unreal to check it |
| `preview_unavailable` | the preview could not be made |
| `auxiliary_integrity` | the files beside the motion were not checked |

**Interaction report**

| Code | Meaning |
|---|---|
| `between_not_used` | the movement that a model drew was not used, this is the take of the poses alone |
| `trunk_turns_on` | a hand fell a little short and the trunk turned on: which pose got which degrees, and how to keep your own |
| `stands_upright` | a standing height written as 0.985 to 1.0075 was raised: what was written, what was used, and how to keep the old one |
| `clipping` | a part of the body inside a thing |
| `close_shave` | the head passes an edge with hardly any air |
| `self_clipping` | one part of the body inside another |
| `opposite_limb_cut` | a hand cuts through the opposite arm or hand, with a frame range, deepest sample and an estimate of local depth in metres when available |
| `hand_sampling` | fast hand travel reached the sampling limit between frames. Inspect in slow motion from the indicated frame. Coverage is uncertain |
| `hand_through` | a hand comes out on the other side of a thing |
| `grip_beside` | the palm is beside the handle |
| `grip_faces_away` | the palm looks past the handle |
| `grip_along` | the handle runs along the fingers, not across |
| `grip_open` | open fingers on a handle |
| `unknown_handle` | the hand holds something that nobody described |
| `held_no_shape` | the held object has a position but no shape |
| `held_hand_off` | the palm leaves the object or the hand is told to relax during the hold |
| `held_tilt` | greatest tilt and frame during a hold, with a warning only if requested level |
| `released_in_air` | position and height above the nearest surface after an unsupported release |
| `open_hand_pulls` | an open hand moves a part, and the palm looks away |
| `slide_friction` | a grounded object slides under an open palm in sustained contact. Check forces and friction separately |
| `palm_off_surface` | a hand is put on a surface, and its palm looks past it |
| `palm_beside_surface` | a hand is put on a surface, and its palm stays in front of it |
| `arrives_closed` | the hand comes to a handle as a fist |
| `leaves_closed` | the hand leaves a handle as a fist |
| `grip_slides` | the hand slides along what it holds |
| `no_grip_first` | a part moves before the hand has a grip |
| `hand_left_behind` | a part runs away from the hand that holds it |
| `part_jumps` | a part is somewhere else in the next frame |
| `moves_alone` | a part moves or speeds up while nobody is on it |
| `brakes_alone` | a free part loses its speed in one frame |
| `stops_dead` | a part stops from one frame to the next |
| `part_too_fast` | a part moves faster than people move one |
| `hand_flies` | the hand on a part goes faster than people do |
| `mechanism` | what the report of a door, drawer or other part says |
| `too_heavy` | a part takes more force than people give |
| `arm_alone` | a heavy part is moved by the arm alone |
| `no_brace` | no foot stands while a heavy part is moved |
| `rises_without_feet` | the hips leave a seat and no foot stands |
| `rises_behind_feet` | the weight is behind the feet when rising |
| `drops_on_seat` | the hips drop onto a seat |
| `unknown_support` | the body rests on something that nobody described |
| `floats` | nothing carries the body and it does not fall |
| `off_balance` | the weight is outside of what carries the body |
| `foot_slide` | a foot that is down travels |
| `foot_skate` | a foot stands elsewhere without having been lifted |
| `pose_jump` | a hand, foot or the head jumps within a frame, or a joint turns far faster than around it |
| `single_frame_pop` | a joint flicks out and back within a frame |
| `bone_spins` | an arm or leg bone spins about itself for a moment |
| `frozen_part` | a part stays stiff while the rest moves |
| `arm_behind` | an idle arm stays bent behind the trunk |
| `idle_arm` | an idle arm points more than 60 degrees away from straight down |
| `all_at_once` | many parts start or stop in the same frame |
| `limb_snap` | a limb snaps straight |
| `moves_in_lockstep` | many joints start, peak and arrive together |
| `mirrored_arms` | both arms do the same at the same time |
| `dead_hold` | a hold in which nothing lives |
| `stop_and_go` | the whole body comes to rest several times between moves |
| `constant_speed_move` | a move without speeding up and slowing down |
| `ruler_straight_path` | a hand moves on a line as with a ruler |
| `never_looks` | the eyes never go to a thing before the hand takes it |
| `looks_late` | the eyes reach a thing too shortly before the hand |

**Joints beyond what is easy, interaction report**

| Code | Meaning |
|---|---|
| `joint_wrist` | wrist bent back or to the palm |
| `joint_wrist_side` | wrist bent sideways |
| `joint_forearm` | forearm turned about itself |
| `joint_elbow` | elbow bent, or bent the wrong way |
| `joint_shoulder_up` | arm raised |
| `joint_shoulder_back` | arm behind the trunk |
| `joint_shoulder_across` | arm across the chest |
| `joint_knee` | knee bent, or bent the wrong way |
| `joint_knee_turn` | knee turned about itself |
| `joint_hip_bend` | leg bent forward or stretched back at the hip |
| `joint_hip_side` | legs crossed or spread |
| `joint_ankle` | ankle stretched or bent up |
| `joint_foot` | foot turned about the shin |
| `joint_neck_turn` | head turned from the chest |
| `joint_neck_nod` | head bent back or nodded |
| `joint_neck_tilt` | head tilted |
| `joint_neck_bend` | excessive local bend at `Neck1`, `Neck2` or `Head` |
| `joint_spine_bend` | back bent forward or back |
| `joint_spine_side` | back bent to the side |
| `joint_spine_turn` | chest turned from the pelvis |

**Acting, `craft`**

| Code | Meaning |
|---|---|
| `ankle_wrung` | see above |
| `wrist_wrung` | see above |
| `legs_through` | see above |
| `no_motion` | nothing moves in this range |
| `flat_hands` | the fingers are straight boards |
| `static_imbalance` | nearly still with the weight outside the feet |
| `hovers` | both feet hang off the floor and the body does not fall |
| `no_catch_step` | the body leans past its feet and comes back without a step or hand |
| `floaty_flight` | falls slower than gravity |
| `snapped_flight` | is pulled down harder than gravity |
| `stiff_landing` | lands and hardly sinks |
| `jump_without_push` | leaves the ground without gathering first |
| `no_accent` | declared as a hit, but nothing stands out |
| `no_wind_up` | nothing loads before the strike |
| `force_all_at_once` | hips, chest and arm peak on the same frame |
| `force_out_of_order` | a part peaks before the one that should drive it |
| `peak_misses_impact` | top speed is not on the hit frame |
| `no_snap` | the strike is no faster than an ordinary reach |
| `force_bleeds_off` | the strike fades out instead of landing |
| `freezes_on_the_hit` | the whole body stops dead with the hand |
| `no_release` | the clip ends before the strike is absorbed |
| `nothing_reads` | no part moves enough after the cue |
| `slow_response` | nothing answers the cue for too long |
| `weak_key_pose` | the key pose is close to the starting pose |
| `key_pose_not_held` | the key pose passes too quickly |
| `too_still` | head, chest and hands all but stop for a second |
| `tremor` | parts jitter from frame to frame |
| `weight_never_shifts` | both feet planted and the weight never moves |
| `symmetrical_pose` | both arms hold mirrored shapes |
| `uneven_steps` | one foot's step takes much longer |
| `gliding_body` | the body travels level, as on rails |
| `no_planted_foot` | the body travels while no foot holds still |
| `arm_swings_with_same_leg` | each arm swings with the leg on its own side |
| `repeats_itself` | the same movement comes back almost unchanged |
| `open_loop` | the last pose does not meet the first |
| `seam_kick` | a part changes speed at the seam |
| `accent_repeats` | one movement stands out in every cycle |
| `entry_mid_swing` | a limb still travels fast on the first frame |
| `exit_mid_swing` | a limb still travels fast on the last frame |
| `entry_pose_gap` | the first pose is far from the clip before |
| `exit_pose_gap` | the last pose is far from the clip after |
| `entry_speed_gap` | a part changes speed abruptly at the start |
| `exit_speed_gap` | a part changes speed abruptly at the end |
| `seam_jolt` | a joint jolts at a join |
| `seam_stall` | a part nearly stops inside a blend |
| `never_touches` | a part does not reach its target in its window |
| `slams_into_target` | arrives near top speed |
| `contact_not_held` | the touch is lost again at once |
| `slides_on_target` | drifts along the target while holding it |
| `snaps_off_target` | leaves at full speed within one frame |
| `empty_delta` | the clip barely differs from its reference pose |
| `additive_moves_feet` | the layer pushes a planted foot off its spot |
| `additive_over_range` | the layer bends a joint past both poses |
| `never_together` | the two clips do not overlap in time |
| `bodies_overlap` | bodies inside each other |
| `never_meet` | the two bodies never touch |
| `no_reaction` | the partner does not answer the contact |
| `reacts_before_the_cause` | the partner moves before being touched |
| `late_reaction` | the body answers long after the contact |

**Places of a copied film to compare**

| Code | Meaning |
|---|---|
| `look_depth` | an arm or leg reaches otherwise towards the camera than the reader says |
| `look_picture` | a joint is away from where it was read in the picture |
| `look_slide` | a foot that stands slides |
| `look_hand-in-head` | a hand is inside the head or goes through it |
| `look_hand-in-body` | a hand or forearm is inside the body |
| `look_hidden-hand` | a hand is hidden, its place was filled in |
| `look_leg-in-leg` | one leg is inside the other |
| `look_sides` | left and right were read the other way round and changed back |
| `look_turn` | the reading allows two ways to face |
| `look_unmet-note` | a note could not be met |
| `look_note-without-effect` | a note changed nothing |
| `look_camera` | the camera moves, was solved in another way than before, or nobody could see whether it moves |
| `look_flip` | an arm or leg flips towards the camera and back for a moment |
| `look_spin` | an upper arm turns about itself in one frame |
| `look_unseen` | nothing was read here, or it is outside the picture |
| `look_fast-depth` | an arm or leg goes to and from the camera very fast |
| `look_either-way` | an arm or leg may be on either side in depth |

**Measurements that the engine makes without being asked, or for targets, `scene` and `space`**

| Code | Meaning |
|---|---|
| `root_leap_metres` | the body jumps within one frame |
| `target_error_metres` | a hand or foot misses a target |
| `scene_penetration_metres` | a joint is inside a box of `scene` |
| `scene_contact_error_metres` | a hand or foot is off its place of `scene` |
| `space_penetration_metres` | a part is inside a box of `space`, or outside the one it should stay in |
| `space_reach_error_metres` | a part does not get to its place of `space` |
| `pin_targets` | a pinned pose is missed |
| `phase_window` | a phase could not be measured |
| `air_fraction` | too long without a foot on the floor |

**Codes that the list gives itself**

| Code | Meaning |
|---|---|
| `score` | score of the take |
| `seam_slide` | another foot slides at a join |
| `out_of_reach` | a hand or foot is short of its place |
| `target_missed` | a joint misses its place |
| `easier_way` | a person would do it another way, which the sentence names |
| `feet_slide` | the feet slide far |
| `feet_uncertain` | foot support is unclear. Check the motion before comparing slide distances. |
| `joint_past_limit` | a joint goes past its limit |
| `edit_flaw` | an edit of one frame has a fault that is seen: a leg jumps or the body leans back |
| `contact_drifts` | a part drifts from what it holds on to |
| `touch_missed` | a touch was missed |
| `touch_note` | a note on a touch (sentence unknown) |
| `performer_failed` | a person's motion did not pass |
| `take_failed` | a take did not pass |
| `other_way` | another way was taken on this kit |
| `kit_not_made` | no take for a kit |
| `nothing_recommended` | no take is recommended |
| `no_time_map` | no timing proposed |
| `reference_not_compared` | not compared with the reference |
| `craft_unavailable` | the acting could not be measured |
| `craft_not_covered` | nothing measured for this kind of movement |
| `intent_conflict` | looks unlike the asked movement |
| `grasp_distance` | the hand is separated from the held object or sinks too far into it |
| `handoff_gap` | the transfer lacks clear evidence of both hands reaching the object together |
| `idle_elbow` | an idle elbow rises more than 8 cm above the shoulder while the hand hangs below it. Write relax for that hand |
| `hand_path` | check the hand or forearm near an obstacle at the peak frame and consider the suggested local edit |
| `load_overlap` | a solid on the carried object, or on one that moves by its own `keys`, overlaps an obstacle, possibly between frames |
| `sole_motion` | the sole moves relative to its support, which may be an intentional shuffle |
| `surface_unmeasured` | insufficient evidence to measure surface contact |
| `way_skipped` | an action was skipped, with the frame and any conflicting fields |
| `way_blocked` | the requested route could not be completed in the reported interval |
| `intent_weak` | looks little like it |
| `intent_inconclusive` | cannot be told |
| `gesture_conflict` | gesture unlike the asked one |
| `gesture_weak` | gesture little like it |
| `gesture_inconclusive` | gesture cannot be told |
| `biomechanics_unmeasured` | the joints could not be judged |
| `scene_avoid` | a joint goes into a box that it should stay out of (`scene`) |
| `scene_contact` | a hand or foot does not stay on its place (`scene`) |
| `space_avoid` | a part goes into a box that it should stay out of (`space`) |
| `space_inside` | a part leaves the box that it should stay in |
| `space_reach` | a part does not get to its place |
| `shots_not_fitted` | shots taken over as they are |
| `notes_not_used` | notes not used now |
| `notes_no_longer_given` | notes given before, not again |
| `problem` | a picture of a problem (sentence unknown) |
| `warning` | a sentence that no table knows |
| `not_everything` | the list is not everything (`value`: how many more are known) |

**Causes of a failed job, `cause.code`**

| Code | Meaning |
|---|---|
| `gpu_memory` | not enough free memory on the card (`value`: free, `limit`: needed, MiB) |
| `gpu_memory_unknown` | nobody could read how much memory of the card is free |
| `gpu_busy` | the card was busy too long |
| `gpu_queue_full` | the queue of the card is full |
| `gpu_queue_busy` | the list of the queue could not be read in time |
| `cuda_unavailable` | CUDA asked for but not there |
| `gpu_out_of_memory` | ran out of memory while computing |
| `disk_full` | the drive is full |
| `quality_rejected` | numerical thresholds not met |
| `worker_not_started` | the worker could not start |
| `worker_never_started` | the job never started |
| `worker_stopped` | the worker stopped midway |
| `prompt_batch_failed` | the prompt batch failed |
| `prompt_batch_timeout` | the prompt batch took too long |
| `artifact_changed` | a file of the finished job is missing or was changed |
| `job_failed` | another reason, the sentence says it |

## CPU queue, GPU lease, and timing

For submissions that support `idempotencyKey`, you can specify `priority`. The default is `normal`; use `interactive` for on-site debugging and `background` for offline batch processing. The same studio and the same queue allow at most 64 waiters. Processes are ordered by the monotonic clock at queue entry plus 0, 15, or 30 seconds (interactive, normal, background); ties favor the earlier entrant. Even when idle, execution can occur directly; the weight does not add a fixed wait. Between adjacent levels, only waiters within 15 seconds may be overtaken. After a CPU low-memory fallback enters the main queue, the clock restarts.

Priority only affects the order in which new-version worker processes wait for the local lock. It does not interrupt current work and does not change the shared GPU queue. Before upgrading, wait for the jobs at hand to finish: old-version imports and reviews occupy the main queue and do not mutually wait with the new version. The queue uses the file lock held by the process to identify active requests; the lock is revoked on cancellation, and leftovers from an exited process are reclaimed at the next check. Execution time and device release time have no upper limit. Do not treat the ordering differences above as a completion deadline. Retrying with the same job key and a different priority only retrieves the original job and retains the first setting. Changing the actual input still reports a conflict.

- The wait limit is checked when the worker process enqueues. After submission has returned a job ID, if the same queue already has 64 waiters, the job fails with `64 jobs already wait here, so this one was not started.` and must be resubmitted later as a new job. A briefly busy registry only lengthens the wait and does not fail the job.
- When jobs in these two queues fall back to the main queue due to insufficient memory, they continue to occupy the original queue and wait in the main queue at their own priority. At that point, a later-submitted `interactive` CPU job must also wait for it to finish. If immediate re-review is needed, cancel that background job first.
- During an upgrade, if the old `plugin.py serve` is still running, retrying a new job with `priority` through the old process reports a job key conflict. Restart the service, then retry with the original job key.

`motion_analyze`, `motion_audition`, `motion_follow`, `motion_listen`, `motion_fit`, `motion_keyframe`, `motion_scene` and `motion_perform` without Blender, `motion_compose` and `motion_loop` with `"blender":false` explicitly set, and the two that only write a file, `kimodo_review` with `"viewOnly":true` and `kimodo_convert` with `"to":"glb"`, can enter a separate CPU queue. Only one such job may execute at a time. They do not load the generation model, and child processes hide CUDA. At check time, if available physical memory is below 4 GiB or the environment variable `RUYI_MOTION_CPU_PARALLEL=0` is set, they serialize with the main queue. This value is an admission-time judgment; it cannot reserve memory.

Heavy work that uses no model and no VRAM has another queue; child processes likewise hide CUDA: every other `kimodo_review` and `kimodo_convert`, `motion_editor_import`, `motion_editor_playback`, `motion_asset_inspect`, `motion_asset_import`, `motion_asset_ue`, and `motion_compose`, `motion_loop`, `motion_keyframe`, `motion_scene` and `motion_perform` that require Blender baking. One runs at a time, and it can run concurrently with one generation, so imports and reviews no longer queue behind generation in other sessions. Imports for the same project still run one after another. If available physical memory is below 12 GiB or `RUYI_MOTION_CPU_PARALLEL=0` is set, they still use the main queue as before. Generation and scoring always run in the main queue. CPU format conversion and review run after the model releases the CUDA lease; GPU tasks continue to wait in the shared queue. None of the above guarantees hardware acceleration.

You can read `timing` while a job runs. At delivery, the same fields are also written to `rlink.timing`. Time is in milliseconds. Stage values do not include all module imports, input snapshots, and intermediate calculations, so their sum is usually less than `totalMs`.

| Field | Meaning |
| --- | --- |
| `lane` | `worker` main queue, `cpu` one of the two model-free queues, or `serial` serial fallback |
| `priority` | Queue priority at the current job's first submission. Historical receipts may omit it |
| `startupMs` | Estimated time from the local request file being written to disk to the worker process starting |
| `workerQueueMs`, `gpuQueueMs` | Wait time for the process lock and the GPU lease, respectively |
| `modelLoadMs`, `inferenceMs` | Model loading and actual call time. Generation includes text encoding, diffusion, and in-model post-processing. `rounds` keeps the seed, sample count, and call duration per round |
| `exportMs`, `previewMs` | CPU export and review rendering time |
| `analysisMs`, `editorMs`, `validationMs` | Independent diagnostics, external editor flow, and pre-release validation |
| `firstPreviewMs`, `totalMs` | Duration from submission to the first verified valid preview and to readiness to publish the receipt. Delivery is currently all at once; if there is a verified preview, the two are the same. When not reviewed, the first reviewable time is null |
