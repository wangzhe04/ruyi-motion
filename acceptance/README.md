# 验收台

在隔离环境里跑真实的如意工作台和 Motion Engine，验证两件事：智能体能不能独立做完一条动作并交付，动作在 Godot 和 UE 里好不好看。

每个验收台有自己的会话、任务、授权、登记和游戏工程，不碰本机已安装的工作台，也不写台子以外的目录。

## 换一台电脑

1. 装好 Node.js 24、Git、Python 3.12、Godot 4.7.2、UE 5.9（含引擎自带模板）和 ffmpeg。
2. 取得 `RuyiMotion` 目录（约 32 GB，含模型和运行时）。从已装好的电脑整个复制即可，运行时是 torch 2.9.1 + CUDA 12.8，NVIDIA 电脑不用重装。放在短路径下，例如 `D:\Lab\RuyiMotion`。
3. 克隆两个仓库：本仓，以及工作台仓的 `codex/hyperlink-2.0` 分支。
4. 把 `bench.example.json` 复制成 `bench.json`，填本机路径。`bench.json` 不入库。
5. 安装预览组件，拍审片图要用：

```powershell
python -m pip wheel --no-deps -w dist ../motion-reference
```

```powershell
D:\Lab\RuyiMotion\runtime\python.exe -I -m pip install --no-index --no-deps --force-reinstall (Get-ChildItem dist\ruyi_motion_reference-*.whl).FullName
```

6. 搭台。以后引擎有新提交，加 `--engine` 只换引擎，会话和授权保留：

```powershell
python setup.py Accept1
```

## 计时验收

先关掉其他占机器的程序。在验收台目录里启动，密钥文件只在启动时读一次，由本机代理加到请求上，不写进配置、日志和子进程环境：

```powershell
$env:KEYFILE="密钥文件的路径"; node host.js
```

另开一个窗口，依次说这三句。第一轮用的是 CPU，有 NVIDIA 显卡时去掉第一句的最后一句话：

```powershell
node turn.js t1-generate "给游戏主角做一段攻击前的起手动作：向前快走两步，然后急停、身体下沉站稳，大约 3 秒。一次出 4 个版本，4 个都要能看到预览，我来挑。这台机器用 CPU 跑就行。"
```

```powershell
node turn.js t2-edit "我选第 3 个。帮我改一处：最后停住的那一段，右手抬到胸前做出准备出拳的架势，其它部分和时间都不要动。改完给我看预览。"
```

```powershell
node turn.js t3-import "就用改好的这版。再补一段 2 秒的原地警戒站立接在后面，两段接顺，拼成一条完整动作。然后导入 Godot 的 hero 和 UE 的 unreal 两个项目，我同意写入这两个项目。导入后回读确认，告诉我去哪里看。"
```

- `out/summary.jsonl` 记每句的用时、工具次数、错误数和答复。
- 智能体走偏时用 `node steer.js "……"` 插话，每用一次记一次干预，写在 `out/interventions.txt`。
- 在验收台目录新建名为 `STOP` 的文件，即可停掉工作台。
- `turn.js` 只自动批准动作工具，其他权限请求一律拒绝。

第一轮的读数（CPU，deepseek-flash，2026-12）：

| 步骤 | 用时 | 工具次数 | 干预 |
|---|---|---|---|
| 生成 4 版并预览 | 1971 秒 | 142 | 见合计 |
| 选第 3 版，局部修改 | 289 秒 | 31 | |
| 补站立、拼接、导入两个引擎 | 1116 秒 | 80 | |
| 合计 | 56 分钟 | 253 | 1 次 |

## 看画面

数值合格不代表好看。导入后一定要看两个引擎里的画面，重点看先动的腿、走路方向、停顿和发力的节奏。

```powershell
D:\Lab\RuyiMotion\runtime\python.exe -B -X utf8 film.py kimodo\guide\examples\enter-driver-seat-car.json car_enter
```

结果在 `out/shots/`：一段视频（上排 Godot，下排 UE，各两个机位）和每个引擎一张连续帧图。`--in hero` 只拍 Godot，`--cams` 换机位。

不启动引擎时，可以用仓库里的 `strip.py` 把一条或几条成品画成侧面火柴人对比走路：

```powershell
D:\Lab\RuyiMotion\runtime\python.exe -B -X utf8 strip.py walk.png 0:90:6 某任务\motion.npz
```

`view/Walker.tscn` 是仓库自己生成的机械角色。UE 的假人来自引擎自带模板，由 `setup.py` 从本机引擎复制，不入库。
