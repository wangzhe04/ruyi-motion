# Tables

Results kept from the work on 2.3.0. Times were measured while the computer did other work.

| File | What it is | Made by |
|---|---|---|
| `f-220.json` | Seven films with known answers, fitted by 2.2.0 | `kimodo/motion_bench_film.py run` |
| `f-230.json` | The same seven films, fitted by the work on 2.3.0 | the same |
| `f-220b.json`, `f-230b.json` | The kept jobs of the two runs scored again without solving (`--again`), with `pelvisWayCm` added; `cpuSeconds` is 0 for that reason | the same, `--keep FOLDER --again` |
| `quick.json` | 26 examples of the benchmark, each solved once, engine 2.3.0 at commit ebf50c3 (the field `commit` is empty) | `kimodo/motion_bench.py run --group quick` |
| `low-car-full-cycle-low.json`, `low-exit-low-car-both-feet.json` | The two low-car examples solved once at commit 27662aecd, during the work on 2.3 (the engine still called itself 2.2.0) | `kimodo/motion_bench.py run --only NAME --jobs 1 --loaded` |
