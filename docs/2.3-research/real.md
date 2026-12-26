# 2.3 · Area "real movement as a base, only hands and feet repaired"

> Research made before the work on 2.3 began (on 2.2.0 before its release). It says how things were then; what has been done since is in [the detailed plan](../2.3-plan-detail.md), and where they differ, the plan counts. The plans it names (`34/PLAN.md`, `34/map-engine.md`, roadmap 155 and its appendix) belong to the workbench and are not in this repository.

Read: the engine at `e64d511` (2.2.0, not released), roadmap 155 section 5, findings M14, M15 and T23 of its appendix, feedback 3, `34/PLAN.md` 1.4, 2 and 4, `34/map-engine.md`.
Run: only small snippets (a rig mapping on a made-up skeleton, one finished take read with the ruler, sums over `benchmark/2.1.1.json`). No solver, no model, no download. Web pages were read as text.
**Guess** and **proposal** mark what nobody has measured. Files are in `kimodo/`. Go by function names, lines move.

## 0. Ten things to know first

1. **The trial needs no new engine code.** The generator can already be pinned by hands and feet only, and `motion_keyframe` already takes a clip as `base`. A dozen clips and a measuring script are enough.
2. **The documented way copies the stiff trunk.** `keys.pins` and `keys.fewerPins` are always `fullbody`, so the hand-written trunk goes into the model every 15 to 30 frames. A pin of type `left-hand`, `right-hand`, `left-foot` or `right-foot` fixes that hand or foot, the place on the ground, the height of the pelvis and the heading, and leaves spine and head free (`kimodo/constraints.py`, `EndEffectorConstraintSet`). This is the pin to try.
3. Pins also settle time and route: the clip has the right hand near the right place at the right frame. So **a generated base needs no warping. Only a recorded clip does** (100STYLE, a user's own file, a film). That splits the work in two.
4. **An edit is not judged for faults of its base** (`motion_interaction.settled`, locked by `test_an_edit_does_not_answer_for_its_base`). Right for the clip of a user, wrong here: we chose the base. The trial must measure the finished film without `before`.
5. **On a base nothing gives way.** `motion_keys.solved` returns after one solve, `Solver.drop`, `follow_feet` and `part_legs` are skipped, `motion_fit` refuses a base. This is the biggest gap for cars.
6. **The engine's score cannot show a gain.** In the 26 examples `flow` is 100 for 12 of 31 takes, median 95. The score can only say "not worse".
7. **The stiff trunk is a problem of first drafts, not of our examples.** Examples: 25.3 of 242.5 s stiff, longest stretch over 0.7 s in 2 of 26. One plain request of three poses ("reaches up", 3 s, life 0.6): 1.8 of 3 s, and the general craft notes list nothing (I did not ask the interaction report). One sample only.
8. **100STYLE is walking and running, one man, no objects, no fingers.** It gives nothing for doors, seats, reaching or acting. 9 of our 26 examples walk at all. Its value is the 2.4 set, not the 2.3 theme.
9. Its licence is fine: CC BY 4.0, commercial use and passing on allowed, with credit. The engine has no place where a credit travels with a take. That has to exist first.
10. **Found on the way:** a skeleton with bones named `LeftAnkle` and `LeftToe` or `LeftToeBase` loses its toes in the import, without a word (section 5). Fix it whatever becomes of the rest.

## 1. What the engine has

"Real" means three different things here. Reports should name which one it is.

| Source | Kind | State | Good for | Not |
|---|---|---|---|---|
| Kimodo SOMA RP v1.2 | **learned** from about 700 h of capture (model card) | ships by download script. 1 to 10 s per sentence, 1 to 8 takes, pins, root path, regenerate a span or a body part | trunk, weight, rhythm of any everyday action | knows no objects, feet may slide (its card says so), fingers fixed |
| `motion_follow` | **recorded**, a real person in a film | one person, fixed camera per shot. Known faults: jumps of 1 to 3 frames, arms that spin, legs out of the picture | acting that no sentence describes | not before the film items of 2.3 are done |
| `motion_asset_import` | **recorded or made**, a file of the user | FBX, Blend, GLB, BVH, UE to SOMA 77 at 30 fps | whatever the user has rights to | rights are the user's matter, nothing is written down |
| 26 examples, 6 published | **written by hand**, requests as text, no motion files | tested, fitted to cars | places, contacts, order of events | they are what a base should improve |
| Library | none in the engine. The workbench searches the user's own finished takes (`04ka`) | – | reuse | nothing real comes with it |
| Styles and life | tracks added on top: five styles, `layers.alive` 0.6 by default, off on a base | works on any take (`motion_perform`) | the **cheap alternative** a base has to beat | made of formulas |

Useful parts that exist:

| Need | Exists | Missing |
|---|---|---|
| base clip with new hands and feet | `motion_keyframe.base`: what is not keyed stays bit for bit, a moved pelvis keeps both feet on their path (tested) | cannot get longer; no give-way (0.5) |
| keep hands and feet while the body changes | `motion_perform.restyle`: body first, then hands, then feet, and `kept` says how exactly | works with styles only |
| events at other times | `motion_perform.retimed`: old frame to new frame, any length, 0.72 to 1.4 called the limit before a body "looks sped up". `motion_compose.timeMap`: 16 keys, same length, up to twice | the first also makes a short stop at each event, the second cannot change the length |
| another route | – | nothing. A pelvis moved 30 cm aside stretches the legs, because the feet stay |
| where a clip touches things | feet: estimated from height and speed | hands and seat: nothing |
| how much of a clip is left | `motion_reference_profile`: 49 points per clip | too coarse, and never says "trunk changed by 6 degrees" |

Known sizes: pins every 15 to 30 frames leave the clip 8 to 12 cm from the poses (six clips, `motion_pins.py`, with fullbody pins). An arm can make up for that. For a hand in a door gap it is a lot.

## 2. 100STYLE

| | | From |
|---|---|---|
| Content | 4,055,978 frames at 60 fps, 100 styles. Forwards, backwards and sideways, each walking and running, idling, "transitions" | paper, table 1 |
| Per style, average | forwards walk 130 s, backwards walk 128, sideways walk 90, runs 42 to 72, idling 14, transitions 131 | worked out from the table |
| Who | **one actor**, 182 cm, Xsens suit, in 4.5 × 4.5 m. The diagonal is 6.4 m, about 5 s of walking, so long straight walks cannot be in it | paper |
| Skeleton | 28 bones, no fingers | the dataset's page |
| State | exported from the capture session, start and end frames to cut in `Frame_Cuts.csv`. No word about sliding feet or cleaning | the dataset's page |
| Size | `100STYLE.zip` 1.5 GB, everything in one file. The labelled set (14.8 GB) is not needed | Zenodo 8127870 |
| Licence | CC BY 4.0, said on Zenodo and on the the dataset's page. The wanted wording of the credit is on those two pages | both |

**What it adds over Kimodo**
- Recorded steps instead of learned ones, and the same person in the same style in all directions. That is what a set for a state machine (2.4) needs and what a model does not give reliably (**guess**).
- 100 ways of walking that sentences describe badly.

**What it does not add:** anything with hands, seats or objects; a second body (all figures would walk like one man); known starts, stops and turns. Nobody describes what the transition files contain. 2.4 needs exactly those.

**Rules for using it**
1. Credit has to go with every file made from it: name, licence with link, "changed". Needed: a `credits` list in the import, carried through compose, loop, fit and perform into the report, a text file beside FBX and UE files, `asset.copyright` in the GLB. Today none of this exists.
2. We may pass it on. Still better: a script, the user downloads. The package does not grow and nobody gets it unasked.
3. CC BY does not cover the personality rights of the actor, and forbids adding copy protection to the material. Somebody who sells a game with copy protection should ask a lawyer. No legal advice.
4. `100style-retarget` has the same data on another skeleton, also CC BY, but its FBX files carry the figure Geno, which is for non-commercial research. **Never take those.**

Others, for the record: LAFAN1 (no commercial use, no changes) and BONES-SEED (no passing on, companies under 1 million dollars only) stay out, as the appendix says. Kimodo-SMPLX-RP stays out. NVIDIA claims no rights in what the SOMA models make, so examples with a generated base may ship. They would be the first examples that need a motion file: 588 KB for 3 s as NPZ.

## 3. The trial

Three movements, each asks another question. All under 10 s, so one sentence is enough.

| | Movement | Question | Hand-written version (H) |
|---|---|---|---|
| M1 | take a box from a shelf, put it on a table, about 6 s | does a base bring an ordinary draft to life? Best chance of a gain | written now, until `passed`, by the guide |
| M2 | `enter-driver-seat-car`, 5.4 s | does it survive where we are best and tightest? Best chance of damage | shipped, `scoreV2` 98, 0.3 s stiff |
| M3 | walk up 3 m, stop, turn round, about 7 s | do feet and route hold? The only one where 100STYLE can compete | written now, `move: walk` and `turn` |

Versions of each:

| | How | Takes |
|---|---|---|
| H | hand-written | 1 |
| H+ | the same with what the engine already offers: `alive` 1, `offsets` 1 to 3 frames, no other change | 1 |
| F | today's documented way: `fewerPins` (fullbody), then hands, feet and trunk keyed again | 4 |
| **L** | the new way: pins for hands and feet only, then `base` with keys for hands, feet and what the body sits on. **No key for spine and head, ever** | 4 |
| S | M3 only, and only after the user allowed the download: four windows of the neutral walk of 100STYLE as `base` | 4 |

```json
{"segments":[{"text":"A person takes a box from a shelf and puts it on a table.","seconds":6.0}],
 "pins":[{"source":"jobs/<H>/motion.npz","type":"right-hand","frames":[45,60,120]},
         {"source":"jobs/<H>/motion.npz","type":"left-foot","frames":[0,60,120,179]}],
 "samples":4,"seed":1}
```

Rules, written down before the first clip:
- Pins stand where a hand touches or lets go and where a foot lands. Nowhere else.
- One seed, four takes, **all count**. No picking, no repair by hand after the first solve. One change to a request is allowed per movement, and then all four are made again.
- H and H+ are finished and frozen before any base is seen.
- Control: H as its own `base` without trunk keys. It must come out like H. If not, the repair itself does damage, and the trial stops there.

Cost: 24 generated takes (F and L), about 33 solves (these 24, H and H+ of three movements, three controls), one script of about 200 lines. Time: not measured. It needs a quiet computer.

## 4. The line

Nobody has to look. Everything is measured on the delivered `motion.npz` with one ruler, through `motion_bench.film`, which has no `before` and so counts the faults of the base, too. It leaves `passed` empty: that one comes from the job. Every number is written with `rules: 3` and the commit. If 2.3 raises the rules, H is measured again by the same version.

### Step 0: prove the ruler (before the trial)

A number may decide only if it tells free generated clips from hand-written ones. Take about 24 clips made from sentences alone, without pins, for the actions of our examples, against the 26 examples.
- It counts if in at least 80 of 100 pairs the generated clip is on the expected side.
- Candidates that exist: share and longest stretch of stiff trunk (`motion_bench.torso`), spread of the timing of the joints (`motion_craft`, `timingSpreadMilliseconds`), spread of the beats (`motion_readback.rhythm`). Candidate to write: how many frames pelvis and chest start before the hand.
- **Fewer than two are left: there is no line without people.** Then stop and say so. Do not invent another number afterwards.
- An empty number is never "better". `rhythm` says nothing under about 11 beats: it was empty for the 3 s take.
- This proves "like the model", not "like people". Recorded clips would be better proof. With the download of 100STYLE this can be repeated for walking.

### Step 1: four conditions (numbers are proposals, to be fixed before the first clip)

| | Condition | Limit | Why this number |
|---|---|---|---|
| A never worse | against H, every take: `passed`; no error or warning that H has not; `scoreV2` not lower; no hand deeper than 2.2 cm in a surface; 0 frames with a wrist beyond its limit; feet slide 0 cm; no `bone_spins`, no `pose_jump` | all of them | the rules of 2.1.1 to 2.2 |
| B it is still the base | spine, neck and head against the base: median, 95 of 100 frames | 3°, 8° | the style `tired` is 13° and 2.8 cm, and that is meant to be seen as another person |
| | pelvis against the base | 3 cm, 6 cm | same |
| | recorded clips only: speed per stretch; flights | 0.75 to 1.35; unchanged | 0.72 to 1.4 is where the engine itself says "sped up"; gravity |
| C better | against H **and** H+: at least two proven numbers better by more than a quarter of the gap found in step 0, none worse by as much | per take | otherwise breathing and offsets do the same for nothing |
| D small | jobs after the first request; processor time of the solve | at most 3; at most twice H | proposal |

### Step 2: the verdict

| Result for L | Then |
|---|---|
| A and B for at least 10 of 12 takes and for 3 of 4 of M2, **and** C for 7 of 8 takes of M1 and M3 | build it (section 6), then ten movements before it becomes a suggestion |
| same, but M2 fails | build it for scenes without vehicles, say so in the guide. Cars stay hand-written |
| A and B hold, C does not | do not build. Put H+ into the guide, that is the cheap win |
| A fails in more than 2 of 12 | stop. Only the control and the toes are fixed |
| any take where the job says `passed` and the film says no | the check is wrong. Repair it first (section 6, R1), then judge again |

- 7 of 8 by chance alone is 3.5 of 100, 10 of 12 is 1.9. Takes of one movement are not independent, so read this as "not luck", not as proof.
- C is asked only of M1 and M3. M2 has 0.3 s of stiff trunk, there is nothing to win, only to lose.
- F is measured beside L. If F is as good as L, keep F: it needs no new words in the guide.
- **Does it look better?** Only people can say. The 40 blind judgements of the roadmap (28 of 40, by chance 0.8 of 100) stay open. Until then: an option, never the default, and the release notes say "not judged by people".

### 100STYLE has a line of its own

Ask the user for the 1.5 GB only if L passes on M3 or if 2.4 wants recorded steps. Then all of:
1. After import and before any repair: feet slide at most 2 cm in 10 s, median of 20 windows (proposal).
2. S beats L in at least 3 of 4 takes of M3 by condition C, and A and B hold.
3. For the neutral style there is at least one usable start, one stop, one turn of 90° and one of 180° in the transition files, and loops in all directions. Can be counted by a script.
4. The credit reaches every exported file, tested.

One missing: no pack. My expectation is that 1 and 3 decide it, and that it belongs to 2.4.

## 5. Toes that get lost (to be fixed in any case)

`motion_editor_rig.autodetect`: if a bone is called `…Ankle`, the toes are looked for only under `…Foot`, as in SMPL. With `LeftAnkle` and `LeftToe` or `LeftToeBase` the role `lefttoes` stays empty.
- Tried with a made-up skeleton of 23 joints with the names I expect in 100STYLE (from memory, not from the file): `ready: true`, toes missing, only listed in `unmapped`, no warning. With `mapping: {"lefttoes":"LeftToe","righttoes":"RightToe"}` it works.
- Effect, read and not measured: the toes stay straight on the foot, go into the floor at every push-off, and `_height` then lifts the whole clip by the deepest point.
- Repair: after `foot` also try `toes`, `toebase`, `toe`, and warn when a foot has a child bone and no toes were found. About 5 lines and a test. Clips imported before do not change.

## 6. If the trial passes

Each can be released alone. Sizes are **guesses**.

| # | Slice | Lines | Needs |
|---|---|---:|---|
| R0 | trial script, toes, ruler proven | 250 | quiet computer, graphics card or processor |
| R1 | the answer says what became of the base: new block `keys.base`, schema `ruyi.motion.base.v1` with `rules`, kind of source (`learned`, `recorded`, `written`), what is left (condition B) and the findings of the whole film | 200 | R0 |
| R2 | hands and feet as pins: `keys.limbPins` beside `fewerPins`, guide in both languages | 120 | R0 |
| R3 | give way on a base: pelvis, elbow and life in the edited frames only | 350, the hard one | R1 |
| R4 | the hand-written take stays and the base version comes as a second one beside it, marked when A or B fails | 150 | R1 |
| R5 | `credits` that travel | 150 | – |
| R6 | recorded clips: events, change of time and route, `motion_fit` with a base | 700 | R3, and a real need |

- R6 is what the roadmap called the core of 2.3. It is needed only for recorded clips. **Suggestion: not in 2.3**, unless the user has own capture or the film items of 2.3 give good trunks.
- **A good take never gets worse** because of R4: the engine never replaces, and never picks the base version by itself.

What must hold:
1. **Old fields get no new word.** `keys.interaction`, `warnings`, `checks`, `limits`, `inputs` and findings keep the words of 2.2. Everything new stands in `keys.base`, `keys.limbPins`, `credits`. A test compares the words, as slice E1 plans.
2. Old requests with `base` give the same files, byte for byte. New behaviour only with a new field in the request.
3. The usual list of tools has 162,959 characters now. New fields are two short ones, the text goes to the guide.
4. If a number from step 0 becomes a finding, it goes into `motion_rules.json` with `since: 4`, never into `score`.

## 7. Traps

1. A base with the trunk keyed again is a hand-written trunk. Today's text in `motion_keyframe` ("key hands, feet and trunk again") asks for exactly that.
2. A hand pin also fixes height and heading of the pelvis. Too many of them make the pelvis hand-written, too.
3. `keys.passed` on a base forgives faults up to 15 % larger than before (`_same`). Do not use it as condition A.
4. Pins every 5 to 8 frames double the trembling (`motion_pins.py`). Fast actions want them. None of the three movements is fast, so the trial says nothing about blows and jumps.
5. The palm of a generated clip knows no thing. Fingers and grips always come from the request.
6. The model takes 10 s per sentence at most, later ones follow the earlier. `read-bad-news` (12 s) and full cycles need two.
7. `motion_scene` takes a finished clip for a performer. A pair in a car, the stiffest thing we ship (2.4 and 2.7 s without a move), could be the next trial. Not the first.
8. 60 fps clips are halved on import, at most 9,600 samples at a time. The files of 100STYLE fit on average (up to 7,776 frames per style and gait), longer ones need `startFrame` and `endFrame`.

## 8. For the plan to decide

| # | Question | Suggestion |
|---|---|---|
| 1 | Is the main theme of 2.3 still this? | trial first (R0). Films come first, as `2.3-plan.md` has it |
| 2 | R6 in 2.3 | no |
| 3 | 100STYLE in 2.3 | no. Credits (R5) and the toes yes, the pack with 2.4 if its line holds |
| 4 | Download of 1.5 GB for the trial with 100STYLE | **only the user**, not needed for L |
| 5 | People for 40 judgements | **only the user**. Without them an option, off by default |
| 6 | Own capture or licensed clips of the user | **only the user**. Two or three would make step 0 much stronger |

**Not checked:** no clip was generated and none solved. That hand and foot pins give a good base is read from the code of the model, not tried. That a car door driven by a hand works on a base, and that `motion_bench.film` reads a request with `base`, was not run. The limits in B, C and D are proposals. The numbers of the examples are from 2.1.1, those of 2.2 are not measured yet. I have not seen a file of 100STYLE. Its bone names, sliding feet and transitions are unknown. "Learned is as good as recorded" is an assumption of the whole trial.

Sources: [Zenodo 8127870](https://zenodo.org/records/8127870) · [paper](https://ar5iv.labs.arxiv.org/html/2201.04439) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en) · [Kimodo SOMA RP v1.2](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2) · [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). LAFAN1 and BONES-SEED: from the appendix of 155, not read again.
