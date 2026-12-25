# Old workbenches

Gives the recorded answers of two engine versions (2.2.0 and the one under test) to the code of older workbench versions and lists what a person would see differently.

```
bash run.sh <engine>/kimodo <engine 2.2.0>/kimodo <output folder> <exports>/w31 <exports>/w320 <exports>/w33
```

## Workbench exports

Made in the repository `ruyi-workbench-oss`, one folder per version:

```
mkdir -p <exports>/w31 && git archive v3.1.0 | tar -x -C <exports>/w31
mkdir -p <exports>/w320 && git archive v3.2.0 | tar -x -C <exports>/w320
```

The third one of the recorded run, `w33`, was a development tree on the way to 3.3 (it still said 3.2.0 inside; commit 365b2fcb9 of the branch int/3.3). Take the 3.3 line, or `v3.3.0` once that tag exists.

## Engine folders and films

The 2.2.0 engine: `git archive v2.2.0 kimodo | tar -x -C <folder>` in this repository, or the `RuyiMotion` folder of the published package.

`FILMS` and `FILMS22` name the `--keep` folders of `kimodo/motion_bench_film.py run` with the engine under test and with 2.2.0. Without them no film job is recorded and the film rows are missing.

`result-2.3.0-755f395.txt` is the summary of the run for 2.3.0 at commit 755f395.
