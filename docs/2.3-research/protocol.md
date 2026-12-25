# 2.3 · Area "protocol": E1 digest and frozen fields, E2/E3 hidden preflight, E6 list of findings

> Research made before the work on 2.3 began (on 2.2.0 before its release). It says how things were then; what has been done since is in [the detailed plan](../2.3-plan-detail.md), and where they differ, the plan counts. The plans it names (`34/PLAN.md`, `34/map-engine.md`, roadmap 155 and its appendix) belong to the workbench and are not in this repository.

Read: the engine at `e64d511` (2.2.0, not released; the later `d0165de` touches only the benchmark), 2.1.1 at `7309362`, the workbench at `621c46557` (int/3.3), its released v3.1.0 and v3.2.0, and `claude/w33-motion-v` (`90978193a`), which holds V1 and V2 and is **not merged yet**. Plans: `34/PLAN.md` 1.4, 2, 4 and `34/map-engine.md`.
Run: only on copies in a scratch folder. Recorded engine answers were fed to the real `server.js` of v3.1.0, v3.2.0 and the V1 branch, loaded as in the unit tests (no server). E1 and the hidden entry of E3 were tried on a copy of the engine with small tests. No solver, no model, no download.
Line numbers are of these commits. Files are in `kimodo/` unless a workbench number (`04kb`) stands there. **Guess** and **proposal** mark what nobody has measured or decided. The trial scripts are not in this repository.

## 0. Ten things to know first

1. **New fields inside `rlink` are safe today.** `rlink.request`, `rlink.rules` and `rlink.findings` (64 rows, 24.7 KB): 24 of 24 recorded jobs give the same record and the same reply in 3.1.0, 3.2.0 and the V1 branch, new or already recorded.
2. **The place matters.** The same list beside `result`, or in `result`, goes straight to the model of an old Ruyi: 24,707 characters more per answer. In `rlink` it costs nothing there.
3. **New words in old fields are as dangerous as the plan says.** I put an unknown word or key into each of 400 places. In 3.1.0, 93 of them end a new job as "invalid" (57 without the obvious ones: profile, operation, checks). In the V1 branch 35, of which 2 are not obvious.
4. **One such word is already out.** `motion_analyze` of 2.1.0, 2.1.1 and 2.2 reports a teleporting clip with the metric `rootLeapMetres`, which no released Ruyi knows. The finished job becomes invalid in 3.1.0 and 3.2.0, and stays done with V1. Nobody has to ask for this check. So "the words of 2.2" is not the same list as "the words 3.1 knows" (2.3).
5. **An additional file is an old field too.** One more file in the receipt ends 8 of 24 jobs in 3.1.0 and 3.2.0. The findings must not become a file in `artifacts`.
6. **E1 is small and was tried:** three files, all 15 tests of `test_hyperlink.py` and 36 others stay green. Two traps: the new key in `request.json` must be taken out before the old comparison, and **an approval must be compared with the digest stored with the job, not with a new one**, or an update of the rules between sending and repeating refuses a job that was approved.
7. **Three kinds of report do not name their rules today:** `interaction` of `motion_analyze`, the takes of `motion_fit`, the performers of `motion_scene`. `motion_rules.of` would read a report of `motion_analyze` from 2.2 as rules 2, though it goes by 3. E1 should write `rlink.rules`. For jobs made before, the number cannot always be known, and then the list has to say so.
8. **The protocol of `34/map-engine.md` 4.1 lacks two facts:** the films that a take already has, and how a take was found. Without the first, the engine would propose a second paid film; without the second it cannot repeat `no_match` (4.3).
9. **The full list of findings is not saved anywhere.** A key-pose job keeps the worst three in full and six in one line, without code, range or cure. An old job can never have more in its list than that (5.2).
10. **E2 and E3 wait for M2** (samples recorded from the workbench), **E6 and part of E1 wait for P0** (names of the fields). Neither exists yet. The digest, `rlink.rules` and the frozen list can start now.

## 1. E1 · The request digest

### 1.1 What it is

`request` = SHA-256 over `["ruyi.motion.request.v1", tool, rules, arguments]` as compact JSON with sorted keys.

| Rule | Why | Tried |
|---|---|---|
| numbers as 8 bytes, as in `motion_phases.digest:51` | JavaScript writes `3`, Python `3.0` | 3 = 3.0, -0.0 = 0, `true` is not 1 |
| without `idempotencyKey` and `priority`; missing `expectedSources` = `{}` | the workbench adds the key after the yes | yes |
| `rules` = `motion_rules.NOW` | a yes holds for the rules it was given under | another number, another digest |
| `ensure_ascii` stays on, unlike `motion_phases.digest` | a sentence cut in the middle of an emoji cannot be written as UTF-8 and would raise | yes |
| over the caller's words, before anything is worked out | same place as `rlink.asked` | – |

`asked` stays as it is. Repeats of older jobs depend on it, 2.1.1 has it too.

### 1.2 Exact places

| Where | What |
|---|---|
| `motion_hyperlink.py:258`, after `asked` | new `request_digest(name, args)`. Own code for the numbers, or move the inner function out of `motion_phases` (that file imports `motion_hyperlink`, so not the other way round) |
| `plugin.py:565` | `call(name, args, meta=None)`. The command line gives none |
| `plugin.py:599` | beside `asked`: compute it if `name in rlink.SUBMIT`, read `meta["ruyi.hyperlink/job"]["request"]` |
| `plugin.py:671` | no key: compare, refuse. Without a key the refusal has no code, as today (`turned_down`). Ruyi always sends a key |
| `plugin.py:695-705`, a job with this key exists | compare the sent digest with `original["request"]`, **then** `original.pop("request", None)`. Without the pop the comparison in 705 finds a "conflict" |
| `plugin.py:708` | key without a job: compare before `submit` |
| `plugin.py:754`, `:939` | `submit(…, digest)` writes `request["request"]` |
| `plugin.py:1034` | pass `params.get("_meta")` |
| `plugin.py:1042` | refusal gets `why:"request_changed"` from a small class `Refused(ValueError)` |
| `engine.py:881`, after `describe` | `manifest["request"] = req["request"]` if there, and `manifest["rules"]`. One place for all tools, also scenes, which have their own `describe` (`motion_cast_files.py:434`). It is before the seal in 896 |
| `docs/ruyi-hyperlink-v1.schema.json`, `docs/10-ruyi-hyperlink*.md` | name the new optional fields. The schema allows unknown fields already |

- `scope=masters` carries it by itself (`master_receipt:374` copies the whole receipt). Tried.
- The refusal: `{code:"motion.refused", executed:false, error, why:"request_changed"}`. Ruyi 3.1 and later know `motion.refused` (`04kb` `refused`). They never see `why`, because they never send a digest.
- If the job under this key exists and the digest is wrong, `turned_down` is false and there is no code, only an error. Ruyi then writes "unknown", as for any conflict today. That is right: a job is there.
- A malformed `_meta` is refused, not ignored. A missing one is always fine.
- Back to 2.2: that engine finds the unknown key in `request.json`, but compares `asked` first and returns the job (read, not run).
- It guards against mix-ups. It is no lock against a program that writes into the studio. Say so in the text.

### 1.3 The registration

`install.py:98-117` `entries()`, for `kimodo`, and the first four fields also for `motion-reference`.

| Field | Value | Basis |
|---|---|---|
| `storesText` | `true` | `request.json` keeps the sentences word for word. Not stated counts as true already, so nothing changes |
| `sendsOut` | `false` | no module of the engine or the reference component opens a connection (searched for `urllib`, `requests`, `socket`, `http`, `httpx`). Epic's editor, which an import starts, was **not** looked at |
| `needs` | `{"contract":[1,1]}`, **no** `workbench` | a version there would stop the engine in 3.2 (PLAN section 2) |
| `licences` | one row each: engine BUSL-1.1, `motion-reference` Apache-2.0, Kimodo code Apache-2.0, weights with their own licence | `LICENSING.md`, `NOTICE.md`. Rows only for what is installed: an installation without models lists none. `Kimodo-SMPLX-RP-v1` is non-commercial and may not stand among shipped parts |
| `triggers`, `rules`, `readOnly` | wait for P0 | the names are only in `34/PLAN.md` D1. `rules` is also what the workbench calls its own parsed copy (`component.rules`), so D1 must not mix them up |

Tried with made-up values: 3.1.0 and 3.2.0 read a registration with all seven fields, offer the engine as before, and the launch fingerprint is the same. 3.1.0 drops them, 3.2.0 reads the first four without a fault. File limit 32 KB.
An installed engine gets the new fields only when somebody runs `Register.cmd` again.

## 2. E1 · The frozen old fields

### 2.1 What happens to a new word (3.1.0, measured)

"New job" = read for the first time. A finished job turns invalid only if the engine tells it **differently** later, so answers of old jobs must stay byte for byte the same outside the new fields.

| Old field | New word or key in a new job, 3.1.0 | With V1 |
|---|---|---|
| `analysis.issues[]`: metric, action, joint | **invalid** | done, with a warning |
| `analysis.limits`: a new limit | **invalid** | warning |
| `analysis.scene`, `.space`: joint, mode, status, unit | **invalid** | warning |
| `artifacts[].scene`, `.timeMap` of an edit | **invalid** | warning |
| `settings`: another word for `loopMode` or in `scene` | **invalid** | warning |
| `settings` of compose, loop, keyframe: a new key | done, but "made with settings nobody knows": never picked. Beside a time map **invalid** | done, never picked; beside a time map a warning |
| `editor.engine`, for example `unity` | **invalid** | warning |
| one more file | **invalid** for audition, score, import, playback | done, except `kimodo_score`, which has no file today: **invalid** |
| `checks[]`: a new name | done. Failed: counts as a conflict, `quality_gate` fail | same |
| audition: a new word | done, but the whole report is dropped and the plan stops | same, comes back later |
| type, role, fidelity, skeleton, profile, metrics, repair | done, the word is kept. Except the type of the file of an audition, import or playback, and the role of an audition: **invalid** | done; type and role of an audition still **invalid** |
| `stage` while it works | no text on the page (`04kb` `stages`) | same |

3.2.0 gave the same results as 3.1.0 in the 15 coarser trials. In the V1 branch only the one with `kimodo_score` was lost. The 400 single places were run on 3.1.0 and the V1 branch only.

### 2.2 The rule in one sentence

From 2.3 on nothing new goes into `rlink` except whole new top-level fields, and nothing new into `result` that a model of an old Ruyi would have to read. Traps in 2.3 itself:

- **Unity, new solver options:** do not add their names to the list in `motion_hyperlink.py:925`.
- **New measurements** (skin that jumps, a body that sinks twice): not into `issues`, not as a check, not as a new audition cue. They go into `findings`.
- **New rules (version 4):** the number may rise, but a new `kind` in `result.keys.interaction` is a new word for the model, not for the receipt. The workbench does not read it. **Proposal:** allowed, because `motion_rules.json` names every kind with `since`, and a report is rebuilt by its own rules.
- **Never add a field to rows that are checked by rebuilding them** (`keys.interaction.next`, `worst`, `targets`). `alike` compares the names of the fields (`motion_keys.py`), so every take of an older engine would fail its check.

### 2.3 The test

`test_motion_frozen.py` with `frozen_2_2.json` (a test file, not shipped). Three parts, each has to be seen red once.

1. **Words in the source.** Collect by `ast`: names of checks (24 today, two of them put together from parts), every constant like `review_*`, `missing_evidence`, `sparse_evidence` (26), codes `motion.*` (6), the pairs type/role in `kind()`, the settings list, the operations. Compare as sets. A new word needs a line in the file with its reason. Looking only at `action=` finds 12 of the 26, the others stand in tables.
2. **Answers.** One small job per tool that needs no solver, compared by names of fields and by words, not by numbers. Record them with 2.2 **before** 2.3 starts.
3. **Old Ruyi.** a script (`old-ruyi.js`, not in this repository) with answers of the 2.3 candidate, against v3.1.0, v3.2.0 and 3.3. By hand before a release, because it needs the other repository. It takes some minutes per version.

The 26 recorded answers in the workbench come from 2.0 and 2.1. **None is from 2.1.1 or 2.2**, and exit condition 4 of the plan compares with exactly these two. Somebody has to record them.

`rootLeapMetres` is the one known exception. **Proposal: leave it.** It is that way since 2.1.0, 2.3 does not make it worse, and V1 repairs it. Taking it out of `issues` would mean that the status "failed" goes too (3.1 finds a contradiction otherwise), and then every other program would read a teleporting clip as measured and fine. Write it into the frozen file with this reason.

## 3. E2 · Opening a plan

### 3.1 The hidden entry (tried)

| Where | What |
|---|---|
| `plugin.py:994`, after `LISTED` | own table `HOSTED = {"motion_brief": …}`. **Not in `TOOLS`**: that table is counted by tests, by `--short`, by the installer, and named in the error for an unknown tool |
| `plugin.py:1082` | `tools/list` adds it only if `params._meta["ruyi.hyperlink/host"].preflight` contains 1. Every request counts by itself |
| `plugin.py:568` | `call` accepts it also when it was not listed, for `plugin.py cli motion_brief`. `local_cli:1000` needs it for `--help` |
| `plugin.py:1053` `waiting`, `:1089` | answer in a thread of its own. If all 32 are taken: answer in the loop, without the `wait=0` that is meant for `kimodo_status` |
| `plugin.py:973` `solves_next` | not for `motion_brief`. In a thread it is not reached, in the fallback it is |
| `runtime_payload.py` | `motion_brief.py`. `test_motion_distribution` turns red by itself if it is imported and missing |

- Result: six requests without a valid announcement (none, empty, another number, nonsense) get an **identical** list; with it, one more entry at the end, also with `--short`. The entry has **737** characters (limit 900). The name appears in no error and not in `kimodo_info`.
- Do not add an entry to `capabilities()`: a model can read that through `kimodo_info`.
- `_meta`: `{"ruyi.hyperlink/tool":{"role":"info"}, "ruyi.hyperlink/preflight":{"protocols":[1],"kinds":[…],"digest":true}}`. Until E3 is done `kinds` is **empty**. "Only `open` for single" is no kind.

### 3.2 The code

New `motion_brief.py`, standard library only. It uses the checks of `motion_audition`, `_quality`, `_space`, `_biomechanics`, which load without numpy. `motion_revise` does not (first line): only needed in E5.

| From the workbench | To | Lines there |
|---|---|---:|
| `04jya` `compile:54` with 30 checks in a fixed order | `opened(brief, words)`; first wrong field and its limit | 77 |
| `blockers:157`, `signedGap`, `impossibleCarry` | `blockers(plan)` | 120 |
| `guide:256`, `promptFor:267`, `generation:276` | same names. **The English sentences must be equal to the letter** | 65 |
| `repair:319` | E3 | 31 |

Traps of the rewrite, tried side by side:

| | JavaScript | Python |
|---|---|---|
| length of a sentence (420, 512) | counts an emoji as 2 | as 1. Count UTF-16 units |
| `trim()` | removes U+FEFF, keeps U+001C | the reverse |
| `\bforward\b` in "éforward" | matches | only with `re.ASCII` |
| `3.0` from JSON | whole number | float: accept and turn into 3 |
| `1e-7` in text | `1e-7` | `1e-07`: matters only for the 32 KB limit |
| digest of a sentence with half an emoji | replaces the half | raises |

An empty value (`null`) gives its own message in the workbench ("left out when it has no value").

### 3.3 Published contract

`docs/ruyi-motion-preflight-v1.schema.json` and a text in two languages, Apache-2.0, plus a row in `LICENSING.md`. The licence of `motion_brief.py` is question 4 of PLAN section 8 and open. Without an answer the program is not published.

## 4. E3 · The next step

### 4.1 What `decide` does for a single clip (`04jyz:208-594`)

| Situation | Stage, reason | Next |
|---|---|---|
| impossible demand | `blocked`, codes | – |
| nothing done, no takes | `generate`, `no_match` | `kimodo_generate` |
| nothing done, takes | `audition`, `verify_existing` | `motion_audition` |
| last step not finished | `resume` | – |
| last step failed or lost | `stop`, `retry_blocked` | – |
| after a generation or repair | `audition`, `verify_generated` / `verify_edit`; all takes seen before: `stop` | `motion_audition` |
| cue against the request | one new batch, only if none was paid for, else `stop`, `intent_conflict` | `kimodo_generate` |
| passed, film missing | `review`, `review_required` | `kimodo_review`, 240 frames each |
| passed, seen whole | `ready` | – |
| failed | `repair`, once per take, only for known causes | `motion_compose` |
| failed, nothing to repair | `generate`, a third batch only if the misses went down | `kimodo_generate` |
| no evidence | `stop`, `missing_evidence` | – |
| `showAll` | `compare`, every version one film, no repair, no new batch | `kimodo_review` |

`motion_brief` itself starts nothing. `next` may name only the four tools with `brief:true` (`04kb:17`).

### 4.2 Where the engine gets its facts

| Fact | Place | Attention |
|---|---|---|
| state and result of a step | `jobs/<id>/status.json` through `checked_status` | hashes all files of the job each time |
| which request a step was | `request.json` → `request` (E1) | not equal to `done[].request`: `motion.brief.history` |
| a take | `source_artifact:565` | it checks the record, **not the file**. Compare the bytes too |
| | | gives nothing if `status.json` is above 4 MiB |
| what a take missed before | `checks` of its job, then of the job it was edited from | those jobs can belong to other projects. Tell only the codes, never a path that the workbench did not send |
| a draft | `request.json` `args.draft`, as in `refuse_drafts` | a draft may never be a candidate |

### 4.3 What the protocol still lacks

1. **Films that exist.** Today an earlier film of the same take saves a paid one (`verifiedPreview:191`, `watched:401`). The engine may not look for films by itself. **Proposal:** `takes[].films:["<job>"]`, at most 8; the engine checks source digest and frame range.
2. **How a take was found.** `decide` treats takes from the widened search without a label differently (`discovered`). **Proposal:** `takes[].found: "named" | "words" | "wider"` instead of `named` and `tags`.
3. **`wants`** has to say when the widened search is allowed: only without own search words, with an activity, and with an audition to spare (`shortlist:140`).

All three change an unpublished text. After publication they would need protocol 2 or a rule for "missing".

### 4.4 Tests with recorded answers

- Samples come from M2: brief, made-up sentences, takes, job records, expected answer. Same SHA-256 pinned in both repositories. Until then only groups A and B (fields, impossible demands) can be tested, written by hand from the workbench table.
- `test_motion_brief.py` builds a studio of `request.json`, `status.json` and a fresh `delivery.json`. **The takes in the workbench tests have invented digests**, so no real file can match. The reading of bytes needs one function that the test replaces, and a separate test with real files.
- Compare: accepted or refused, first wrong field, plan, stage, reasons, tool, complete arguments, cost, limits, chosen take. By value.
- Order of the kinds: `single` is told only when all its samples agree, repair, films and `showAll` included.
- Time: E2 measures it. The plan wants 95 of 100 answers below 0.5 s with 12 takes. Not measured.

## 5. E6 · The list of findings

### 5.1 Format (proposal, P0 decides)

`rlink.findings`, beside `artifacts`:

```json
{"schema":"ruyi.motion.findings.v1","rules":3,"more":4,
 "rows":[{"code":"joint_wrist","group":"joints","status":"warning","frames":[10,14],"frame":12,
          "value":77.5,"limit":72,"unit":"degrees","part":"left-hand","take":1,"text":"…","fix":"…"}]}
```

| Field | Rule |
|---|---|
| `code` | `^[a-z][a-z0-9_.-]{0,47}$`, the pattern of the workbench. `joint_kneeTurn` becomes `joint_knee_turn` |
| `status` | `failed`, `warning`, `unknown` (could not be measured, not checked), `note`. Passed checks are not listed |
| `frames` | `[first, end)`, as everywhere in the receipt; `frame` = the worst |
| `rules` | number, or `null` if nobody can know it |
| `group` | the nine categories of `motion_rules.json`, plus `reach`, `space`, `numbers`, `joins`, `timing`, `takes`, `files`, `review` |
| size | 64 rows, 24 KB, worst first, `more` = how many are left out. 64 rows with ordinary sentences had 24.7 KB, so the limit is reached |

### 5.2 Where the rows come from

| Job | Source in the saved answer | Complete? |
|---|---|---|
| every job | `checks` that are not passed, with `reason` | yes |
| `motion_keyframe` | `keys.targets`, `contacts`, `reach`, `clearance`; `keys.interaction` | worst 3 in full, 6 in one line without code or cure |
| `motion_analyze` | `issues`, `interaction`, `craft` | all if it was asked with `all:true` |
| `motion_audition` | `candidates[].issues` | 3 per take, `issueCount` says how many |
| `motion_scene`, `motion_fit` | `performers[].interaction.worst`, `takes[].worst` | 3 each |
| `motion_compose`, `_loop` | `seams[].feet.slides`, `warnings`, `timeMap` | yes |
| `motion_follow` | `look` | yes |

`warnings` are sentences. Only what `motion_take.told` can place on a frame gets one. `motion_take.marks:334` already does much of this for the 3D player and should use the same rows later (E7).

### 5.3 Places

- New `motion_findings.py`, standard library, reads only the saved answer. In `RUNTIME`.
- **Old jobs:** `plugin.py:642` and `:654`, on a **copy**, after `checked_status`. Not inside `checked_status`: three other modules call it, and the seal covers the saved text.
- **New jobs:** `engine.py`, after `describe`, before the seal. There the complete list of a key-pose take is still in memory (`motion_interaction.KNOWN`, one take only). For scenes and fits it is not. **Proposal:** 2.3 takes the worst three per take there, and measures the price of more first.
- **Who gets it:** for a host that is not Ruyi the list is up to 24 KB more in every answer about a finished job. **Proposal:** only if the client calls itself `ruyi` (`motion_short.KNOWS`) or sends `_meta["ruyi.hyperlink/host"].findings`. Everybody else has `worst`, `warnings` and `checks` as today. A saved list is then left out of the copy.
- The page of the workbench asks for finished jobs again by itself. With V1 the record keeps its place, but `put` also has to take the new field. That is P1, not the engine.

### 5.4 Tried

A first version of 60 lines on 32 recorded answers: every check that is not passed is in the list, all codes fit the pattern, less than 1 ms each. None of these answers has an interaction report, so the interesting part is **not** tested. One real answer of 2.2 per tool has to be recorded for that.

### 5.5 Rules that cannot be known

`keys.rules` is there since 2.2. Without it `motion_rules.of` says 2 if there is `scoreV2`, else 1, which is right for key poses only. `interaction` of `motion_analyze` has `scoreV2` and no number, in 2.1.1 (rules 2) and in 2.2 (rules 3). So: `rules:null` for these. **2.2 is not released yet**: one line in `motion_interaction.of_file:1792` would settle it for good. Only `motion_analyze` uses that function. **Not in `report`**: key poses use that too, are checked by rebuilding, and every take of 2.1.1 would then fail its check (2.2, last point). 3.1.0, 3.2.0 and the V1 branch ignore the new field (tried).

## 6. Behaviour with old Ruyi, all together

| | Ruyi 3.1, 3.2 | 3.3 with V1 | 3.4 |
|---|---|---|---|
| `request`, `rules`, `findings` in the receipt | ignored, same record (tried) | the same (tried) | read |
| digest in `_meta` | not sent, nothing compared | same | sent, compared |
| `motion_brief` | not listed, list identical (tried) | same | listed on request |
| new registration fields | 3.1 ignores all, 3.2 reads four (tried) | reads four | reads all |
| new word in an old field | job often lost (2.1) | warning | warning |
| engine back to 2.2 | – | – | plan of the engine stops, takes stay |

## 7. Order and exit

| # | Step | Needs | Done when |
|---|---|---|---|
| 1 | Record answers of 2.1.1 and 2.2, one per tool; `frozen_2_2.json` and its test | nothing | a new check name turns it red |
| 2 | Digest and `rlink.rules` | nothing | the two trial tests of the digest, plus: wrong digest leaves no job folder |
| 3 | Registration | P0 for three fields | 3.1.0 and 3.2.0 still offer the engine |
| 4 | Findings | P0; 1 | every failed check of every recorded answer is in the list; old jobs keep their seal |
| 5 | `open`, hidden, `kinds:[]` | M2 or hand-written groups A and B | no difference in A and B |
| 6 | `next`, then `kinds:["single"]` | 5, M2, section 4.3 decided | no difference in the plans for single clips |

1 to 3 belong to 2.3.0, 4 to 6 to 2.3.x. **2.3 must not be released before V1 is**, except if step 1 proves that no old field has a new word. Both guards are cheap, keep both.
Size, **guess**: E1 90 lines and 120 of tests, E6 180 and 150, E2 450 and 300, E3 500 and 300.

## 8. What was tried, and what was not

The trial code (not meant to be merged, not in this repository): the old workbench fed with recorded answers, a trial of E1 and of the hidden entry of E3 on a copy of the engine, two tests and a first `motion_findings.py`.

Not checked:
- Nothing ran against a real engine process together with a real workbench.
- the word trial was not run with 3.2.0.
- The trial code of E1 writes `request`, not yet `rules`. The registration was tried without the names from P0, which do not exist yet.
- The teleport answer was made by hand in the engine's format, not by a job.
- A digest arriving while two calls use the same key was not tried. The comparison is inside the existing lock.
- All of 1.4 E4, E5, E7 is left out here.
