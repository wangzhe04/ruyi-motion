# Ruyi Motion 2.4 — independent review

**I found six issues I would fix before publishing and seven additional issues worth fixing.** The most consequential are the foot pass introducing new jerks, a false zero-slide receipt, and earlier edits disappearing from subsequent requests.

I changed no files. All measurements below use synthetic motions with the actual SOMA skeleton and the branch's own functions. No generator model was loaded.

Reviewed `claude/m24-quality`, from merge base `6abc383` through `a39d39c`, covering 14 commits and 21 changed files.

## Must fix

### 1. A smoothly moving foot can acquire a 3.53 cm jump in one frame

**Location** — `kimodo/motion_feet.py`, `steps()` lines 73–86, `footing()` lines 357–359, `_held()` lines 370–394.

**Reproduce.** Start with a standing 77-joint character. Over 90 frames, translate the body smoothly forward by 14.5 cm and upward by 4 cm. Apply the default foot pass.

| Measurement | Before | After |
|---|---:|---:|
| Largest forward toe movement in one frame | 1.63 mm | 35.30 mm |
| Largest forward toe speed | 0.049 m/s | 1.059 m/s |

The code divides the movement into stands `[0,45)` and `[45,90)` when the toe crosses the floor-height threshold. Each stand gets a different anchor. The correction travels between those anchors in three frames.

The original movement has constant velocity. The result has a visible hitch approximately 22 times faster.

**Repair.** Merge adjacent low and elevated stands when there is no actual departure or landing between them. Check the resulting toe and ankle acceleration across each boundary and reduce or abandon the correction if it introduces a new peak.

Introduced by `bb3e0bd`, which added elevated stands.

### 2. A continuously rising foot is mistaken for six successive stairs

**Location** — `kimodo/motion_feet.py`, `steps()` lines 73–86, `_held()` lines 370–394 and 459–469.

**Reproduce.** Begin with the left foot 12 cm off the floor. Move it continuously forward by 30 cm and upward another 12 cm over 60 frames. Leave the right foot standing.

The left foot never stops rising. The detector nevertheless produces six elevated stands of ten frames each.

| Measurement | Result |
|---|---:|
| Total stands reported, including the right foot | 7 |
| Largest correction | 2.46 cm |
| Forward movement per frame before | 5.08 mm |
| Largest forward movement per frame after | 24.48 mm |
| Heel lift introduced | 3.95° |

The cause is the expanding height-range test. Every time the rise reaches 2 cm, the detector starts another window and accepts the preceding part as a rest. A continuous movement becomes a succession of artificial landings.

This affects slow kicks, climbing, deliberately lifted legs and similar movements. It is separate from the documented limitation that a genuinely motionless raised foot may look like a step.

**Repair.** Require evidence of a height plateau within each elevated stand. Reject consecutive candidate stands whose median heights keep changing in the same direction without a pause. Include vertical velocity in the rest test.

Introduced by `bb3e0bd`.

### 3. A sliding clip reports 0 cm instead of 80 cm

**Location** — `kimodo/motion_feet.py`, `steps()` lines 76–84, `sliding()` lines 89–102, `stands()` lines 214–224, `_say()` lines 558–568. Thresholds in `kimodo/motion_rules.json` lines 181 and 186–187.

**Reproduce.** Take a standing character and translate it forward by 40 cm over 135 frames, keeping both feet fixed relative to the body. Repeat with slightly different vertical offsets.

| Toe height | Combined actual horizontal travel | `slideMetres` | `feet_slide` finding |
|---|---:|---:|---|
| 3.02 cm | 80 cm | 0.8 | Yes |
| 4.72 cm | 80 cm | 0 | No |
| 5.22 cm | 80 cm | 0.8 | Yes |

I reproduced this through `finish()` and `motion_findings.feet()`. The middle result explicitly says the feet slide **0 cm**.

The floor measurement stops at 4.5 cm. Elevated measurement begins at 5 cm. The intervening half-centimetre is invisible to both measurements, even though `stands()` classifies the foot as standing.

This also affects edit scoring and candidate selection because `Edit.judge()` uses the same measurement.

**Repair.** Use a shared, continuous classification for floor and elevated support. If the intermediate height genuinely cannot be classified, report insufficient evidence instead of zero travel.

The mismatch exists in the combined floor and stair implementation since `bb3e0bd`.

### 4. Independent prompt batches lose requested contact protection

**Location** — `kimodo/motion_prompt_batch.py`, `generate()` lines 37–47 and 54–56. `kimodo/engine.py`, `kept_still()` lines 171–192 and `_generate_clip()` lines 376–406.

**Reproduce.** Request two independent two-second prompts using `promptBatch`, with a left-foot point contact at frame 10 and a tolerance of 1 cm. Use a candidate whose foot drifts by 6 cm over the clip but occupies the requested point at frame 10.

I exercised the batch orchestration with an in-memory render callback using the real protection and foot functions.

| Request | Protected left-foot frames | Movement of the requested ankle |
|---|---|---:|
| Single prompt | `[10]` | 0 cm |
| First batched prompt | `[]` | 2.26 cm |
| Second batched prompt | `[]` | 2.26 cm |

The batch subsequently raised `QualityRejected`.

`motion_prompt_batch.generate()` removes `scene` from each individual render request because scene evaluation happens later at group level. The new foot pass also needs that information before evaluation.

Consequently, an existing request can fail because the new default correction moved an already satisfactory contact.

**Repair.** Pass the original scene contacts separately into `kept_still()` for every independent render. Keep the existing single group evaluation.

This interaction was introduced by `80036f9`, when foot holding became the default. The batch filtering existed earlier.

### 5. An earlier edit that misses once is forgotten permanently

**Location** — `kimodo/motion_repose.py`, `still_there()` lines 37–43, `Edit.__init__()` lines 299–307 and `generate()` lines 476–492.

**Reproduce.**

1. Put the right hand somewhere at frame 60.
2. Edit the left hand at frame 60. Suppose the generator displaces the earlier right hand by 3 cm.
3. Continue from that result and edit the pelvis at frame 66.

The second request correctly reports the displaced right hand. However, `still_there()` removes it from the saved edit list. On the third request, the right hand receives no protection and disappears from `edit.earlier`.

I reproduced the history transition with the actual functions. After the second request only the left hand remained. The third `Edit` knew nothing about the right hand.

There is a particularly important inconsistency here. Lines 489–492 retain a newly missed target at the position actually delivered, but earlier missed targets do not receive the same treatment.

The existing test `test_motion_repose.py:409–426` ends after the second request, just before this failure becomes visible.

**Repair.** For every earlier edit that missed, record its actual delivered position for subsequent requests, following the existing policy for the most recent edit. Preserve the separate failure report for the current request. Add a third-edit regression test after a failed preservation.

Earlier edit tracking arrived in `a2d1a8f`. The incomplete handling of missed positions remains after `08de295`.

### 6. A short, deliberate turn on the ball of the foot is erased

**Location** — `kimodo/motion_feet.py`, `_held()` lines 395–414.

**Reproduce.** Use a 300-frame standing clip. Keep the left toe stationary and turn the foot from 0° to 24° between frames 130 and 136, then return to 0° by frame 142.

| Measurement | Before | After |
|---|---:|---:|
| Foot heading excursion | 24° | Approximately 0° |
| Toe travel | Approximately 0 | Approximately 0 |

The turn disappears completely. The ankle at the peak of the turn moves approximately 5.5 cm relative to its intended position, from the geometry of the 13.23 cm toe-to-ankle distance.

The code decides whether a turn is deliberate using the 5th and 95th percentiles of heading across the entire stand. A sufficiently short turn occupies less than 5% of a long stand and disappears from that decision.

The existing pivot test at `test_motion_feet.py:227–234` examines a much longer turn proportional to its clip.

**Repair.** Detect local excursions before applying the long-window heading stabilization. Preserve a sustained excursion above the turn threshold even when its duration is a small fraction of the stand.

Introduced by `c095fb5`.

## Should fix

### 7. A correction follows a foot into the air until the clip ends

**Location** — `kimodo/motion_feet.py`, `_between()` lines 263–283 and `_held()` lines 392–414.

**Reproduce.** Let the left foot creep sideways by 6 cm through frame 35. From frame 36 to 89, raise it 40 cm and move it forward 45 cm, without landing again.

The last detected left-foot stand ends at frame 39. At frame 89 the toe still carries a correction of approximately **2.66 cm**, including 2.55 cm sideways.

`_between()` extends the final known correction unchanged through every remaining unknown frame. The same behaviour applies backwards before the first stand.

This changes the endpoint of a kick or an airborne pose long after contact ended.

**Repair.** Fade the correction back to zero over a bounded number of frames when there is no following or preceding stand. Retain interpolation between two nearby real contacts.

Since `c095fb5`.

### 8. Editing can pin both feet during a glide that the holding pass explicitly rejects

**Location** — `kimodo/motion_repose.py`, `Edit.__init__()` lines 295–312 and `tracks()` lines 344–350. Compare `kimodo/motion_feet.py:227–260` and `370`.

**Reproduce.** Use the 135-frame, 40 cm continuous glide from finding 3, with the feet at normal floor height. Edit the right hand at frame 60.

The ordinary holding pass identifies zero eligible stands because the glide exceeds its 8 cm allowance. The edit path reports `stand=[True, True]` and `told=True`, and sends two foot constraints to the generator.

The edit path uses `footing()` directly, skipping `_rests()`, which performs the glide rejection.

I also tested a character rotated into a horizontal pose with the hips 17.2 cm high and the toes 4 cm high. Both feet were treated as standing, and the pass introduced a 2.81 cm correction. The hip-height precaution applies only to elevated stands.

**Repair.** Give editing and holding the same accepted-stand calculation. Include a posture or weight-support check for low feet when the body is nearly horizontal. Keep the explicit `feet:"model"` escape available.

The edit inconsistency dates to `2750050`.

### 9. `feet:"model"` still constrains the pelvis through the standing legs

**Location** — `kimodo/motion_repose.py`, `Edit.__init__()` lines 295–312, `bend()` lines 146–171 and `tracks()` lines 340–347.

**Reproduce.** Start with a standing character whose pelvis is at 1.0 m. Request a pelvis height of 1.10 m at frame 60 with `feet:"model"`.

The edit says the feet are free. Nevertheless, the bent pose supplied to the model has a pelvis height of **1.00587 m**, missing the requested height by 9.42 cm before inference starts.

I reproduced the same result after translating the character to `(3, 0, -2)` and turning it 75°.

`keep` is computed from detected standing feet regardless of the `held` setting. The setting suppresses the later foot constraints, but the initial pose has already been pulled back toward the feet.

For an intended jump or rising movement, the generator should receive the requested pelvis position when feet are explicitly free.

**Repair.** Make the standing-foot preservation passed to `bend()` depend on `held`. Retain explicit earlier foot edits independently. Recompute the free-foot pose if a retry releases the standing feet.

Since `2750050`.

### 10. Editing near a loop boundary can break the velocity match

**Location** — `kimodo/motion_repose.py`, `span()` lines 52–54 and `Edit.joined()` lines 354–364. `kimodo/motion_revise.py`, `patch()` lines 162–191. Compare `kimodo/motion_edit.py`, `close_cycle()` lines 161–196.

**Reproduce.** Use a perfectly closed 90-frame stationary loop. Edit the hand at frame 15, the earliest permitted frame, or frame 74, the latest. Supply a regenerated section with a small deviation at the neighbouring boundary frame.

I joined a synthetic donor with 1 cm of root displacement and 4° of arm rotation at that neighbour and measured the result with the engine's own `cycle_evidence()`.

| Loop measurement | Original | After either edit |
|---|---:|---:|
| Root position gap | 0 | 0 |
| Root velocity gap | 0 | 0.0312 m/s |
| Angular velocity gap | 0 | 12.48°/s |

The endpoint itself survives, but its neighbour changes. The original loop closer deliberately matches both.

This is a demonstrated possibility with an imperfect generated boundary. Its frequency with the real generator is unknown.

**Repair.** For a source recorded as a loop, preserve the first two and last two samples when the edit window reaches an endpoint. Measure the seam again and disclose any deterioration.

Exposed by `2750050`.

### 11. Saved generation settings disagree with the actual edit request

**Location** — `kimodo/motion_repose.py`, `Edit.tracks()` lines 325–352 and `generate.ask()` lines 432–439. `kimodo/engine.py`, `generation_config()` lines 431–451.

**Reproduce.** Edit a 75°-turned clip located at `(3, 0, -2)`.

| Setting | Used for inference | Recorded in `generationConfig` |
|---|---:|---:|
| Heading | 1.31022 radians | 0 |
| Root margin | 0 | 0.04 m |

The metadata writer takes defaults from the external request. The edit implementation calculates its own heading and explicitly supplies zero margin.

I reproduced the mismatch with the actual configuration function and a mocked source digest. The source origin was also removed from the constraint coordinates without being explicitly recorded as the coordinate transformation.

An agent using `meta.json` to reproduce or explain an edit receives incorrect technical settings.

**Repair.** Carry the effective heading, root margin, context start and origin in the edit draft. Use these values in the saved configuration and generation fingerprint.

Since `2750050`.

### 12. The arrival decision and saved edit history disagree at the 2 cm boundary

**Location** — `kimodo/motion_repose.py`, `Edit.judge()` lines 391–397, `generate()` lines 473–477 and 489–492, `still_there()` lines 37–43.

**Reproduce.** Supply a delivered pose whose target error is 0.02004 m.

`judge()` rounds it to `0.0200` before deciding whether the joint arrived. The receipt therefore treats it as arrived. `still_there()` compares the unrounded value and immediately removes the target from the history.

I reproduced `offMetres=0.02` and an empty saved edit list for the same pose.

The numerical difference is small. The loss of the joint on the next edit is appreciable.

**Repair.** Make arrival, preservation, retry and history decisions using the same unrounded distance. Round only the displayed value.

The interaction appeared with earlier-edit tracking in `a2d1a8f`.

### 13. A receipt for an edited section counts stands elsewhere in the clip

**Location** — `kimodo/motion_feet.py`, `hold()` lines 484–515 and `finish()` lines 524–551.

**Reproduce.** Use a 90-frame clip whose feet stand at the beginning and then leave the ground. Evaluate an edited interval `[19,52)` where neither foot has a stand. Protect all frames outside the edit.

The receipt gives the correct interval and duration, but reports `stands=2`. Directly calling `footing()` on that same interval returns no stands.

The sliding and joint measurements are cropped to the supplied window. The stand and abandonment counts come from solving the entire clip, including fully protected sections.

**Repair.** Count only stands overlapping the editable interval with at least one eligible frame. Keep whole-clip totals separately if useful. Avoid saying that standing feet were held when no eligible stand existed.

The reporting behaviour dates to `80036f9`.

## Additional compatibility and file observations

- **The ordinary SOMA default changes existing requests.** `engine.py:195–199,403–405` enables holding when `feet` is absent and postprocessing is enabled. This is documented in `plugin.py:205–206` and `MOTION_2_EN.md:94–103`. I consider the prompt-batch contact regression in finding 4 the unexpected consequence requiring attention.
- **The master’s boundary contact labels can change.** `motion_revise.py:196–221` recomputes the entire full-body patch, including its endpoints. With deliberately different source contact predictions and identical replacement poses, the four zero contact labels at frames 15 and 74 became four ones. All six other tested channels stayed identical at those boundaries. This behaviour predates this branch, but the new byte-preservation wording in `MOTION_2_EN.md:101` needs qualification or an explicit restoration of the original endpoint channels.
- **The 3 cm limit controls the horizontal toe correction.** It does not independently bound all ankle movement caused by heading adjustment or heel lift. The pivot in finding 6 demonstrates why that distinction matters.
- **First and last frame edits are deliberately unsupported.** `motion_repose.py:57–69` rejects them with useful valid-frame ranges. The full MCP field description at `plugin.py:232–238` omits the 15-frame restriction. Adding it would save agents an unsuccessful request.

## What appears solid

The following checks produced satisfactory results.

- **Left and right protection.** A left-foot pin protected only the left foot, and the equivalent right-foot pin protected only the right. Measured displacement at the protected frame was zero.
- **Ordinary foot correction.** Independent 2.83 cm left and right drifts were removed. The opposite ankle rotation remained unchanged.
- **Skeleton channel consistency.** For those corrected 77-joint samples, independently recomputed world rotations and joint positions matched the returned channels exactly.
- **Long clips and translated coordinates.** A 900-frame clip translated to `(40, 0, -22)` and turned 75° showed no cumulative hip lowering. Its 5 cm drift was reduced without changing the root's horizontal path.
- **Short clips.** The two-frame holding pass completed with finite results. Edit admission correctly rejected two-frame clips, accepted frame 15 of a 31-frame clip and chose context `[300,600)` for frame 450 of a 900-frame clip.
- **Repeated edits when all targets remain satisfied.** Ten successive synthetic edit-history updates retained all ten targets. The tenth edit recognized the four earlier targets within its local window.
- **Explicit model mode.** In the ordinary `finish()` path, `feet:"model"` returned the original data object unchanged.
- **Duration compatibility.** The revised frame-count tests passed, including the four-decimal duration cases.

## Work performed and limits

I read `README.md`, `kimodo/README.md` and `kimodo/run_tests.py` first. I then examined the branch history and diff, the new holding and edit modules, their numerical rules, generation and publication paths, prompt batching, quality evaluation, loop closure, receipt generation and the relevant tests.

| Command or activity | Outcome |
|---|---|
| `git merge-base origin/main HEAD` | `6abc383c88619b9b4bc1267406e7116e9333c3ff` |
| `git log --oneline` over the requested range | 14 commits, ending at `a39d39c` |
| `git diff --stat` and targeted diffs | 21 changed files, 2,551 insertions and 34 deletions |
| `D:/RuyiLab/rm21/RuyiMotion/runtime/python.exe -B kimodo/test_revise.py` | All 6 tests passed in 23.894 seconds |
| Small in-memory numerical scripts using the specified Python runtime | Completed the measurements above |
| Initial pivot probe | Failed on a SciPy input-shape requirement. Corrected the in-memory input and reran successfully |

Some initial PowerShell output-formatting commands encountered restricted-language or encoding errors. I recovered using direct read-only searches. The numerical probes also exposed division-by-zero warnings for a wrist target exactly at its shoulder and an ankle target exactly at its hip, at `motion_repose.py:168` and `motion_feet.py:343,352`. I did not establish their final job-level outcome, so I have not ranked them as confirmed delivery failures.

I did not run the complete suite, tests that create temporary studios, real generation, GPU inference, rendering, external editors or physical NPZ/BVH export and readback. Consequently, I cannot establish the frequency of these failures in real generated motion or certify format equivalence beyond the in-memory channels and inspected publication code.

**No files were created, edited or deleted.** I used no network, opened no credential or private-data files, and left no test process running.