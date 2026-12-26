# 2.3 · Area "tools": how long the tool descriptions are, and what of them the first call needs

> Research made before the work on 2.3 began (on 2.2.0 before its release). It says how things were then; what has been done since is in [the detailed plan](../2.3-plan-detail.md), and where they differ, the plan counts. The plans it names (`34/PLAN.md`, `34/map-engine.md`, roadmap 155 and its appendix) belong to the workbench and are not in this repository.

Read: the engine at `e64d511` (2.2.0, not released), roadmap 155 section 5.3, finding M10 of its appendix, `34/PLAN.md` 1.4, 2 and 4, `34/map-engine.md` 4.6, `docs/2.3-plan.md` item 13, the workbench at `621c46557` (int/3.3) with spot checks in v3.1.0 and v3.2.0.
Run: only short imports on an exported copy of the commit (list sizes, contracts, checks before a job). No solver, no job, no model, no download. One public page was read as text (Claude Code, MCP).
Sizes are characters of compact JSON unless it says otherwise. **Guess** and **proposal** mark what nobody has measured. Files are in `kimodo/`. The scripts behind the numbers are not in this repository.

## 0. Ten things to know first

1. **Most of 5.3 exists.** 2.2 has `serve --short`: 76,161 instead of 162,985, `motion_keyframe` 11,504 instead of 50,661, plus `motion_contract` for the rest. Off by default. What is missing is the proof, and one repair.
2. **The repair: the short list drops the facts that no refusal would tell.** I wrote down 22 such facts of `motion_keyframe` (which way is +, what a position means, where a hold ends). The full list has 22, the short one **3**. A model that never asks gets a wrong pose and no error.
3. I wrote 11 plausible mistakes of that kind. **10 pass the contract and the check before the job without a word.** Eleven others (a wrong word, a wrong name) are all refused with a hint. So: what is refused may wait, what is silent must be in the list.
4. **All 22 facts fit into 1,504 characters.** With the same for four other tools the list has 78,496 and `motion_keyframe` 13,017, far below 90,000 and 22,000. Without the part of `motion_audition` that only a workbench reads it is 74,602, shorter than today.
5. **There are two audiences, and the target of 5.3 fits only one.** Programs that send all tools with every request pay the sum. Programs that open tools on demand (Ruyi, Claude Code by default) never pay the sum, they pay for the one tool: `motion_keyframe` with 50,661.
6. **"In Ruyi it hardly matters" (5.3) is not right for key poses.** Once a conversation has more than about 4,000 tokens, opening `motion_keyframe` in Ruyi gives a line of 1,368 characters with 16 of 28 fields and **none** of the 22 facts. The whole contract is one more question, about 50,000 characters.
7. If it is opened earlier, Ruyi cuts every text after 147 characters. That leaves 42,703 characters and loses 8 of the 22 facts, among them which way the character faces.
8. **The comparison needs no solver for its first and larger part.** Everything up to the job can be checked for real, in about a second, with one function replaced (tried, section 5.2). Right and wrong signs can be read from the request.
9. **Twelve tasks once each prove nothing.** With 90 % success and nothing changed, such a trial says "not worse" in 27 of 100 cases. 120 pairs: 82. 240 pairs: 97.
10. It costs model time, so the user has to agree first (section 5.6).

## 1. What there is

### 1.1 The two lists

| | full | `--short` |
|---|---:|---:|
| on the wire, compact / as sent with spaces | 162,985 / 173,143 | 76,161 / 79,196 |
| what a model sees of it (name, description, fields) | 161,166 | 74,294 |
| – text | 78,562 | 50,398 |
| – limits and rules (ranges, lengths, patterns) | 27,225 | 1,712 |
| – names, types, choices | 55,379 | 22,184 |
| contracts that requests are held to | 212,767 | the same |

2.1.1 had 162,211 and no short list. The 162,000 and 50,000 of 5.3 are still right.

### 1.2 Per tool

| Tool | full | short | text that the short list leaves out | First call needs |
|---|---:|---:|---:|---|
| `motion_keyframe` | 50,661 | 11,504 | 20,739 | names, choices **and the 22 facts** |
| `motion_audition` | 13,585 | 8,648 | 292 | names. 3,894 are there only for a workbench |
| `motion_scene` | 13,365 | 4,137 | 5,037 | that poses are those of `motion_keyframe`, what `place` does, what each `as` means |
| `motion_analyze` | 11,367 | 5,032 | 1,359 | enough as it is |
| `motion_compose` | 9,308 | 5,665 | 648 | enough |
| `motion_follow` | 8,504 | 3,361 | 1,455 | `notes`: whose left, which way is 90 degrees, pixels of which picture |
| `kimodo_generate` | 7,719 | 4,211 | 498 | that the sentences are English |
| `motion_plan` | 7,343 | 4,513 | 1,305 | enough |
| `motion_perform` | 7,238 | 3,114 | 914 | enough |
| `kimodo_review` | 6,819 | 4,847 | 1,179 | where a camera of 0 degrees stands |
| `motion_loop` | 5,554 | 3,993 | 225 | enough |
| 14 others | 21,496 | 16,204 | 2,155 | enough |

"Enough" is my reading of the lines that are left out, not a measurement. 3,306 of the 35,806 characters left out are the same three sentences about `priority`, `idempotencyKey` and `expectedSources` in 19 tools.

### 1.3 What a model has read before its first `motion_keyframe`

As sent, with spaces.

| Program | Form | Characters |
|---|---|---:|
| sends everything | full | 171,166 |
| | short, asks nothing | 77,167 |
| | short, asks for `poses` | 96,382 |
| | short, asks for `poses`, then `objects`, then `kits` | 112,173 |
| opens on demand | full contract of this tool | 53,420 |
| | short entry, `motion_contract`, and `poses` | about 31,700 |

In a program that sends everything the list goes along with **every** request, the answer of `motion_contract` too, but only from then on. The list itself never changes, so a service that keeps the beginning of a request in its cache can go on doing that. Do not add or remove tools in the middle of a conversation.

### 1.4 What Ruyi shows (read in the source, the shortening functions run on the engine's list)

| Way | When | `motion_keyframe` | Facts |
|---|---|---:|---:|
| own tool table | opened while the conversation is below 4,000 tokens (`06y` `TOOL_LOAD_CHEAP_TOKENS`) | 42,703 (`04kb` `offer` cuts texts over 150) | 14 of 22 |
| `tool_open` | later. A contract over 6,000 characters becomes a line per field (`06y` `TOOL_OPEN_SCHEMA_CHARS`, `07` `toolArgsSkeleton`) | 1,368 | 0 of 22 |
| `kimodo_info schemaTool` | if the model asks | about 50,000 | 22 of 22 |

- Nine tools are over 6,000: `kimodo_generate`, `motion_analyze`, `_compose`, `_audition`, `_keyframe`, `_scene`, `_perform`, `_follow`, `_plan`. For a new motion `kimodo_info`, `kimodo_generate`, `motion_plan` and `motion_guide` come with the first turn (`07:1555`), so those are whole.
- The limits are the same in v3.1.0 and v3.2.0.
- Of the guide, only the topics `engine` and `keyframing` say which way is forward and up. I found no topic that gives the signs of trunk, head or wrist. The examples show them only by use.

### 1.5 Claude Code (its public page)

- Opens tools on demand by default. At the start it reads only names and the server's `instructions`.
- Cuts a tool's description after 16,384 characters if opened on demand, after 4,096 otherwise. Before 2.1.296 it was 2,048, and before 2.1.295 for all. Our longest is `kimodo_review` with 1,987, so nothing is cut. Keep every description below 2,000.
- The page speaks of the description of a tool. It says nothing about texts of fields.
- A text result over 50,000 characters goes into a file. The largest answer of `motion_contract` that I found has 25,503 (all fields of `motion_keyframe` at once).

## 2. What is refused and what is silent

Checked with the full contract and with `motion_keys.validate`, the check before a job. Two poses each, so nothing else is wrong.

| Silent: accepted, a job would start | Refused, with the field and where to read on |
|---|---|
| centimetres (`[0, 100, 0]`) | `fingers: "fist"`, `palm: "in"`, `ease: "ease-in"` |
| left and right changed over | `support: ["left foot"]` |
| lean, head or door with the wrong sign (3 cases) | `move: "step"`, kit `"truck"` |
| radians instead of degrees | a pelvis as a bare list |
| a hand meant relative to the pelvis, `space` left out | `leftHand.pos` |
| the ankle instead of the sole | `leanDegrees: 120`, `index: 100` |
| the last frame of a hold instead of the first one without it | an object without a name |
| frames counted at 60 fps | |

- The eleventh case, Z up, is caught: "Y is up, standing height is about 1.0".
- What the report says after the solve (`result.keys.body` and warnings) I did not look at, because that needs the solver. It may tell some of these. That still costs one round.
- Centimetres could be caught before the job: a pelvis many metres up with no flight, ladder or thing under it. **Proposal:** a note, not a refusal, because a scene may be on a roof.

## 3. Three layers

| Layer | What | Where | Size |
|---|---|---|---:|
| 1. choose the tool | name, what it is for, when to take another one | descriptions (12,105 in all today), `instructions` | stays |
| 2. write a request that is right | every field name, type, choice, `*` for required. **Facts that fail silently** | short list | 74,602 |
| 3. everything else | ranges, defaults, rare fields in words, craft, how to read the report | `motion_contract`, the refusal itself, `motion_guide` | on demand |

The rule that decides between 2 and 3: **would the engine refuse the mistake? Then layer 3. Would it start a job? Then layer 2.**

- No field name goes away. A model does not ask for what it has never seen.
- Which fields are rare, going by our own 21 key-pose examples: 11 of 28 top-level fields are used, 149 of 314 names inside. All 21 use `poses`, 14 `objects`, 10 `kits`, 7 `obstacles`. Those four are 34,671 of the 50,661. They are written by us, not by users, so this shows a tendency and nothing more.

### 3.1 The draft of the facts

Goes into the texts of the short list, before the names. Every sentence is taken from the full contract.

- `poses` (1,060): "Not refused if wrong: metres and degrees, 30 fps. pelvis stands at y 1.0, sits at about 0.55; yaw 0 faces +Z, 90 faces +X; pitch + tips forward, roll + to the left. spine + is forward, to the left, turned left. head + is left, down, left. Hand position is the centre of the palm, foot position the sole under the ankle, so y = groundMetres on the floor. space is world unless given; pelvis and chest measure [left, up, forward] from that joint, an object from its origin. ..." The finished texts are in `motion_short.py` (slice S1).
- `objects`, `obstacles`: end of a hold, sign of a door, `to` counts from shut, solids on a thing stay in world metres.
- `motion_scene`, `motion_follow`, `kimodo_review`, `kimodo_generate`: one to three sentences each.

| | list | `motion_keyframe` | facts |
|---|---:|---:|---:|
| short today | 76,161 | 11,504 | 3 of 22 |
| with the facts | 78,496 | 13,017 | 22 of 22 |
| and `motion_audition` without the workbench part | 74,602 | 13,017 | 22 of 22 |

## 4. Found on the way

1. **The obvious question gets half an answer.** `motion_contract` for `["poses", "objects", "kits"]` returns `poses` (19,050) and only an overview of the other two, because one answer ends at 20,000 (`motion_short.WHOLE`). For `["poses", "objects"]` it is the same. The answer says so, but it costs a round. **Proposal:** 36,000. The three together are 34,841, and with the overview of the others an answer stays below the 50,000 of Claude Code (sum, not tried).
2. **The workbench part in the short list is for nobody.** `READ_BY_HOSTS` keeps names of `motion_audition` as a schema so that Ruyi recognises the engine. Ruyi always gets the full list (`KNOWS`). Dropping it saves 3,894 and leaves the same names in short writing. A test holds it today (`test_a_host_still_sees_a_motion_2_engine`) and has to change with it.
3. **`KNOWS` has only `ruyi`.** 3.0.0-preview.1 and -preview.2 call themselves `win-claude-workbench` and already know the toolbox. No harm while short is an option. Before it becomes the default, that name must be in `KNOWS`.
4. Which list a program gets is decided in `initialize`. A later MCP version without that step would always get the full list. All four versions the engine accepts today have it.
5. In the short list a host that lets the model write only what the schema allows has less to hold on to: `poses` is a list of objects without names. **Guess**, not tried: such hosts do better with the full list.
6. The acceptance bench (`acceptance/host.js`) runs through Ruyi and therefore **cannot** compare the two lists.

## 5. The comparison

### 5.1 What is compared

| Form | What |
|---|---|
| A | full list, as today |
| B | short list with the facts (section 3.1). The candidate |
| C | short list as in 2.2. Only in the first stage, to see whether the facts matter |

Same model, same settings, same program, same task text, same system prompt. The program is a small one of our own that sends the whole list with every request and calls itself neither `ruyi` nor anything else in `KNOWS`. A and B of a pair run one after the other, in changing order, within minutes: a service can change its model overnight.

### 5.2 Part one: up to the job, without a solver

- The real `plugin.py` answers the list, `motion_contract`, `motion_guide`, `motion_plan` and every refusal. Only `plugin.submit` is replaced: it notes the request and ends the conversation. `plugin.HOME` is an empty scratch folder. **Tried:** the car example is accepted in 1.1 s, a wrong finger word is refused in 0.2 s, no file is written.
- A conversation ends at the first accepted request or after 12 tool calls.
- Then a small program judges the request itself. Example: "leans back" → `leanDegrees` below 0 at that pose. "The cup stands 30 cm to his left" → the hand's x between 0.2 and 0.4. "Lets go in frame 60" → `endFrame` 60.

| Group | Tasks | Read from the request |
|---|---:|---|
| body and sides | 6: bow and look up, lean back on a counter, wave with the right hand, look down to the left, walk and turn to the left, crouch and get up | signs, sides, heights, who places the steps |
| places | 5: sit down on 45 cm, push up a pair of glasses, hand on the own chest, take a cup from the left, step onto 20 cm | `space`, sole, palm, metres |
| things | 5: pull a door open, carry a bucket, throw to a point, a blow that a shield stops, put a box down at a given frame | sign of the door, hold, flight, `hit` |
| kits | 3: get into an SUV, climb a ladder, sit on a stool | places by name instead of numbers |
| other tools | 5: join two clips, close a loop, rank three takes, two people shake hands, pictures from inside a car | the right tool, exclusive ends, names |

**Rules for the tasks**
- Plain words in metres and seconds. No field name, no "+", no word that only the contract has.
- No scene whose numbers stand in a contract: the full list gives the place of a phone at the ear and of a mug at the mouth. That would test copying.
- Not the scenes of the shipped examples, except the SUV. Otherwise the model copies the example that `motion_guide` hands it.
- Every judge is first tried on a right and on a wrong request written by hand. The full list must be able to win and to lose.
- An error of the service, a time limit or an empty answer is "unknown". It is counted and shown, and the pair is repeated once. It is not a failure of a list.

### 5.3 What is written down

Per conversation: form and SHA-256 of the list, engine version, **number of the rules**, model name as the service gives it, settings, time. Then: accepted or not, after how many refusals, which facts were right, questions to `motion_contract` and for which fields, number of requests, tokens in, tokens from the cache, tokens out, seconds. Nothing about the user.

### 5.4 How many

Chance that the trial says "not worse than by the margin" (95 % one-sided, my simulation, pairs, tasks of differing difficulty):

| Pairs | 90 % succeed, margin 10 points | 90 %, margin 5 | 75 %, margin 10 | really worse by the margin |
|---:|---:|---:|---:|---:|
| 12 | 27 | 12 | 21 | 7 to 9 |
| 60 | 59 | 26 | 36 | about 6 |
| 120 | 82 | 36 | 57 | about 5 |
| 240 | 97 | 58 | 83 | about 5 |
| 400 | 100 | 76 | 95 | about 5 |

- **No trial shows "loses nothing".** It shows "loses less than so much". That sentence belongs into the release notes, with the number.
- Facts give more than successes: about five per conversation. So the bound for facts can be tighter with the same number of conversations.
- One conversation per task says nothing about the spread. At least five.

### 5.5 Order and decision

| Stage | What | Goes on if |
|---|---|---|
| 0 | form A only, 24 tasks × 3 | tasks and judges work, the spread is known. The number for stage 1 is fixed **now**, not later |
| 1 | A and B, 24 × 5 (or × 10), and C 24 × 2 | see below |
| 2 | whole tasks with the solver, 6 tasks × 5 per form, on a quiet computer | see below |
| 3 | the same as stage 1 with a second model | same rule |

**Proposal for "may become the default":**
1. Accepted requests: loss below 10 points by the 95 % bound.
2. Right facts: loss below 5 points by the 95 % bound.
3. No single task falls from at least 4 of 5 to at most 1 of 5.
4. Stage 2, measured with the ruler of `motion_bench` and **one** number of rules for both forms: not fewer takes `passed`, median score not lower than the spread of form A allows. The people who look at films see pairs without knowing which is which.
5. Time and number of requests not higher. The short list may need one more question, so this can fail although everything else holds.
6. Not reached: it stays an option. That is a complete state.

A weak model decides, not a strong one. The first acceptance runs used a small, cheap one and that is the right kind.

### 5.6 What it costs

About five requests per conversation (**guess**): form A about 860,000 characters, B about 470,000. Stage 0: 62 million characters, stage 1 with 120 pairs: 160 million, with 240 pairs: 320 million. At about 4 characters per token (assumed, no tokenizer used) that is 15, 40 and 80 million tokens. Nearly all of it is the same beginning again and again, which many services count at a lower price. Stage 0 gives the real figure before anybody agrees to stage 1.

## 6. Slices (proposal)

| # | Slice | Version | Needs |
|---|---|---|---|
| T1 | The facts into the short list. A list of facts in a test: each must be in the full **and** the short text. `WHOLE` to 36,000. `motion_audition` without the workbench part | 2.3 | – |
| T2 | Trial program and 24 tasks with judges, in `acceptance/`, not in the package | 2.3 | T1 |
| T3 | Stage 0, then the user decides about stage 1 | 2.3 | T2, consent |
| T4 | Stages 1 to 3, result in the repository like the benchmark | 2.3.x | T3, a quiet computer for stage 2 |
| T5 | Short becomes the default for programs outside `KNOWS`. `serve --full` and `RUYI_MOTION_TOOLS=full` lead back. `win-claude-workbench` into `KNOWS` | 2.3.x or 2.4 | T4 passed |
| T6 | Ruyi: `tool_open` gives the short entry of the engine instead of the line of 1,368 characters | workbench 3.4.x | its own trial, see below |

- T1 is small: about 60 lines and a test (**guess**). It is worth doing even if short never becomes the default, because people already can switch it on.
- **T1 must not change the full list.** `34/PLAN.md` section 2, row 3, wants the list of old workbenches unchanged to the byte within 2.3.x. The facts only go into `motion_short.py`.
- New fields of 2.3 (moving cameras in `motion_follow`, for one) go into both lists. The test of T1 then asks for their silent facts too.
- T6 can be done without the engine as well (raise the 6,000 for these nine tools, or cut at the end of a sentence). But `34/PLAN.md` T1 and D1 want the tool table of the workbench unchanged to the byte in 3.4. So it has to be a slice of its own with its own comparison: today's line plus question against the short entry. Results of part 5 do not carry over, because Ruyi has another prompt and its own preflight.
- With 3.4 a workbench announces itself (`_meta["ruyi.hyperlink/host"]`). That is the place to hand it the short entries beside the full ones. Never to one that did not announce itself.
- Old fields of answers get no new word by any of this: the list and `motion_contract` are not part of a receipt.

## 7. What not to do

| Idea | Why not |
|---|---|
| Split `motion_keyframe` into several tools | the parts depend on each other (poses, contacts, objects), and old workbenches know the name |
| Leave rare fields or tools out of the list | nobody asks for what is not named |
| Add tools during a conversation (`tools/list_changed`) | the beginning of the request changes, everything is read again at full price |
| Shorten the full list as well | byte rule of 2.3.x, and Ruyi builds on it |
| Tell the model in every description to read the contract first | it already stands in `motion_contract`. If stage 1 shows that models skip it, the facts are the answer, not a louder sentence |
| Shorten texts by a fixed length | that is what loses the direction of the character in Ruyi (1.4) |

## 8. Numbers again

The numbers came from short scripts on an exported copy of the commit (`git archive`). They are not in this repository; sections 1 to 5 say what each one measured.

**Not checked**
- No model was asked anything. Whether models ask `motion_contract` by themselves, and whether the missing facts really lead to wrong poses, is open. Stage 1 with form C answers it.
- That the 22 facts are the right ones is my choice. Somebody who did not write them should read the full contract of `motion_keyframe` once against them.
- The ways through Ruyi are read, not run in a conversation.
- Tokens are not counted anywhere, only characters.
- Other MCP programs than Ruyi and Claude Code were not looked up.
