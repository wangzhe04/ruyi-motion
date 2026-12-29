# dev/

Small scripts, fixtures and results for work on the engine. Not part of any package. Licensed like the engine (BSL 1.1, see ../LICENSING.md).
`<engine>` is an export or checkout of this repository at some version. "Engine Python" means a Python 3.11 with the engine's dependencies.
Run scripts with `-B` so that no `__pycache__` appears beside an engine.

## Files

| File | Purpose | Command | Needs |
|---|---|---|---|
| `words.js` | which sentences bring the tools of the engine, with the workbench's own matching of `kimodo/registration.json` | `node dev/words.js <workbench checkout> [sentences.json] [--all]` | Node, checkout of ruyi-workbench-oss |
| `open.js` | what a model sees when it opens each tool in the workbench, and whether anything is cut | `node dev/open.js <workbench checkout> [--json] [--list FILE]` | the same, and a Python (`PYTHON`) that can import `plugin.py` |
| `old-workbenches/run.sh` | recorded answers of two engines read by older workbenches | `bash run.sh <engine>/kimodo <2.2.0>/kimodo <out> <exports...>` | Git Bash, Node, engine Python (`PYTHON`); see its README |
| `old-workbenches/all.py` | the Python part of `run.sh` | `python all.py ENGINE ENGINE22 OUT` | engine Python |
| `old-workbenches/record.py` | records an engine's answers | `python record.py ENGINE OUT.json FILMS\|- [ENGINE23]` | engine Python |
| `old-workbenches/reg_build.py` | registration files of an engine | `python reg_build.py ENGINE OUT` | Python |
| `old-workbenches/compare.js` | one workbench reads the answers | `node compare.js <export> <engine>/kimodo <out> [registration]` | Node, workbench export; takes minutes |
| `old-workbenches/summary.js` | the differences in one text | `node summary.js <out> [names]` | Node |
| `old-workbenches/result-2.3.0-755f395.txt` | result for 2.3.0 at 755f395 | read it | |
| `checks/some.py` | a few edits of the edit list by number | `python some.py ENGINE OUT.npz NUMBERS...` | engine Python |
| `checks/spin.py` | a foot on a spinning clip | `python spin.py ENGINE` | engine Python |
| `checks/q3.py` | a foot in pelvis space | `python q3.py ENGINE` | engine Python |
| `checks/f4same.py` | legs outside the picture, old solver against new | `python f4same.py ENGINE OLD_SOLVE.py` | engine Python, an older `motion_follow_solve.py` |
| `checks/names.py` | bone names of real programs, old rules against new | `python names.py [OLD_RIG.py]` | numpy, git |
| `checks/review-2.3.2/way.py` | how a foot turns while it changes over, one line per case | `python way.py ENGINE CASE...` | engine Python |
| `checks/one.sh` | one test process at a time, first come first served | `bash one.sh <command...>` | bash |
| `checks/film-bitwise/dump.py` | film solver and report written to the last bit | `python dump.py <modules first> <kimodo> out.pt [fit]` | engine Python |
| `checks/film-bitwise/jobs.py` | whole film jobs written to the last bit | `python jobs.py <modules first> <kimodo> out.pt` | engine Python |
| `checks/film-bitwise/same.py` | compares two such files | `python same.py a.pt b.pt` | numpy, torch |
| `film-studies/given.py` | a camera given for every frame in the solver's five numbers | `python -I -B given.py <engine>` | engine Python |
| `film-studies/habits.py` | how well the size of a second person is found if the reader has habits of its own | `python ../dev/film-studies/habits.py [seed]` in `kimodo` | engine Python; a minute, no fit |
| `film-studies/habits_fit.py` | the same with real fits of both people: how far the distance is off, and what the report says about it | `python ../dev/film-studies/habits_fit.py <empty folder> [first pair] [one after the last]` in `kimodo` | engine Python; two to six minutes a pair |
| `film-studies/handles.py` | small facts about the code | `python -I -B handles.py <engine>` | engine Python |
| `film-studies/legs.py` | what the pose reader says about legs outside the picture | `python -I -B legs.py <engine> <picture folder>` | engine Python, its pose models |
| `film-studies/lens_fix.py` | the half turn of `lens.json` and two ways out | `python -I -B lens_fix.py <engine>` | engine Python |
| `film-studies/lens_turn.py` | how much of a camera's motion reaches `lens.json` | `python -I -B lens_turn.py <engine>` | engine Python |
| `film-studies/pair.py` | two people of one film with one camera | `python -I -B pair.py <engine>` | engine Python |
| `film-studies/pictures.py` | draws films of a room and runs steadying on them | `python -I -B pictures.py <engine>` | engine Python |
| `film-studies/room.py` | two people of one film in one room, through the worker, the first one with a camera of its own | `python ../dev/film-studies/room.py <empty folder> [draft\|final] [tall\|small] [behind] [lens]` in `kimodo` | engine Python; five minutes, `final` twenty |
| `film-studies/seam.py` | joining the parts of one long take | `python -I -B seam.py <engine>` | engine Python |
| `film-studies/whose.py` | does a reading jump onto somebody else | `python -I -B whose.py <engine> [motion.npz...]` | engine Python |
| `fixtures/sentences.json` | what people type, for `words.js` and `test_registration.py` | | |
| `fixtures/findings-rows.json` | real lists of findings (see its `note`); kept byte for byte | | |
| `fixtures/check_findings.py` | holds every row against the protocol limits | `python check_findings.py [FILE]` | Python |
| `tables/*.json` | kept results of films and examples | see `tables/README.md` | |
| `release/build-motion.sh` | builds and checks the public ZIP | `bash build-motion.sh <source> <out> <seed zip> <python 3.11>` | Git Bash, uv, the 1.2.0 ZIP |
| `release/smoke-motion-package.py` | starts an unpacked package and asks cheap questions | `python -I -B -X utf8 smoke-motion-package.py <RuyiMotion> <python> <empty folder>` | the unpacked package |

In the film studies `<engine>` is the folder that holds `kimodo/` (and `motion-reference/`); in the other rows `ENGINE` is the `kimodo` folder itself.
The film studies were written against commit e64d511 and may not run on later code.

## Big things that are not in Git

| File | What it is | How to make or get it | Bytes | SHA-256 |
|---|---|---|---|---|
| `e-211.npz` | answers of engine 2.1.1 to the edit list | `python kimodo/motion_bench_edits.py run e-211.npz --engine <2.1.1>/kimodo` | 8,104,317 | `a5ecedad49c9537f03695109dd7227b300f256745e86b96b3d20abf5de11b0e6` |
| `e-220.npz` | answers of engine 2.2.0 to the edit list | `python kimodo/motion_bench_edits.py run e-220.npz --engine <2.2.0>/kimodo` | 8,108,656 | `ef6944ac8f98aee0932cd7a389f4bbd98e1c3afc33fbdd9c5991caf69e43ff40` |
| `e-230.npz` | answers of engine 2.3.0 to the edit list | `python kimodo/motion_bench_edits.py run e-230.npz --engine <2.3.0>/kimodo` | 8,108,656 | `ef6944ac8f98aee0932cd7a389f4bbd98e1c3afc33fbdd9c5991caf69e43ff40` |
| `cut.npz` | readings of one of the seven films | `python kimodo/motion_bench_film.py draw FOLDER` | 237,538 | `55f1595c8a2e8466a55e817c2bc6c80795def3475c588bbfe5b6a4b09d146c28` |
| `cut.truth.npz` | the known truth of that film | `python kimodo/motion_bench_film.py draw FOLDER` | 57,206 | `6ecfc1d29d017ea66888a4dcfe2e55595f435f453019ed44ad152465b40a3571` |
| `hand-held.npz` | readings of one of the seven films | `python kimodo/motion_bench_film.py draw FOLDER` | 130,738 | `fe2b091fdcb61c616bc640713b63066c33d8b91457cc9efe1bbedef35acf94da` |
| `hand-held.truth.npz` | the known truth of that film | `python kimodo/motion_bench_film.py draw FOLDER` | 44,757 | `63a5ce58ecdea453ff9c8b458fe39595f238aaf7bb548d9166ac4c11c18296ab` |
| `hop.npz` | readings of one of the seven films | `python kimodo/motion_bench_film.py draw FOLDER` | 111,534 | `80f91c9ac9c62e3547b077c3b278d192e2d83f1304c33a4781d3960013733c69` |
| `hop.truth.npz` | the known truth of that film | `python kimodo/motion_bench_film.py draw FOLDER` | 13,138 | `9fef5fd875a0b88dd2a1a15f2f78f1f1fa8d3281507501e89a76990144d848d1` |
| `lift.npz` | readings of one of the seven films | `python kimodo/motion_bench_film.py draw FOLDER` | 128,334 | `91828abb900f9aa3f06f3f2c6a568c38b519007382ec6ccb3541a9ec86f946e7` |
| `lift.truth.npz` | the known truth of that film | `python kimodo/motion_bench_film.py draw FOLDER` | 44,757 | `63a5ce58ecdea453ff9c8b458fe39595f238aaf7bb548d9166ac4c11c18296ab` |
| `seated.npz` | readings of one of the seven films | `python kimodo/motion_bench_film.py draw FOLDER` | 170,334 | `0cf1f72f16c371217b5d4bad7561916488425893589c9434583aa00595be6050` |
| `seated.truth.npz` | the known truth of that film | `python kimodo/motion_bench_film.py draw FOLDER` | 26,107 | `4a1899590c224fd3827ffa256e543c6f87fb66af00cf7a656dc5a1ec8d693d7a` |
| `turn.npz` | readings of one of the seven films | `python kimodo/motion_bench_film.py draw FOLDER` | 187,134 | `4307ea76baad28e4076956c68be4093cb78a34561e0c25e448436ca70ccb71d3` |
| `turn.truth.npz` | the known truth of that film | `python kimodo/motion_bench_film.py draw FOLDER` | 90,452 | `28294e5f9b0a68db7d290eb3a3a4245465a3e04a79e6c76f269b68cdac723ca7` |
| `walk.npz` | readings of one of the seven films | `python kimodo/motion_bench_film.py draw FOLDER` | 254,334 | `e6effd34ac7062dadf2a32f5591a022e46d5821128af81b442621f3cb92c011d` |
| `walk.truth.npz` | the known truth of that film | `python kimodo/motion_bench_film.py draw FOLDER` | 149,619 | `c09c81eab68ffb5d48252361bdaac50b92ed11da08f769d2f2f020e57467b206` |
| `RuyiMotionEngine-2.2.0-Windows-x64.zip` | the published package 2.2.0 | download from the release v2.2.0 on GitHub, check with its `SHA256SUMS.txt` | 78,926,620 | `c9b4f02b7921ae1c1b9485f3315b265498e100e8e5e7f70afd087ebc865240b3` |

The edit results of 2.2.0 and 2.3.0 are the same file. An `.npz` made again on another computer may differ in the last bits; compare with `motion_bench_edits.py judge`.

The stored takes of the benchmark (no checksums of single files):

| Folders | What they are | Files | Bytes |
|---|---|---|---|
| `takes-full`, `takes-quick` | takes behind `kimodo/benchmark/2.2.0.json` | 432 | 169,726,304 |
| `final-quick.takes`, `final-cycles.takes` | takes of the check of the released code | 192 | 69,089,438 |

Made again with `python kimodo/motion_bench.py run OUT.json --group full --keep FOLDER` (and `--group quick`), with `--engine <2.2.0>/kimodo`. This takes hours.
