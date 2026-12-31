# 验收台

**中文** · [English](README_EN.md)

在隔离环境里跑真实的如意工作台和 Motion Engine，验证两件事：智能体能不能独立做完一条动作并交付，动作在 Godot 和 UE 里好不好看。

每个验收台有自己的会话、任务、授权、登记和游戏工程，不碰本机已安装的工作台，也不写台子以外的目录。

## 换一台电脑

下面都放在 `D:\Lab`，换位置时一起改，路径尽量短。磁盘预留 60 GB 以上，需要支持 CUDA 12.8 的 NVIDIA 驱动。

**1. 先装好这些**：[Git](https://git-scm.com/download/win)、[Node.js 24](https://nodejs.org/)、[Godot 4.7.2](https://godotengine.org/download/archive/)、UE 5.9（Epic 启动器，安装选项里保留模板）。不用装 Python、CUDA Toolkit 和 ffmpeg，安装器会带上。

**2. 下载代码和安装器**：

```powershell
git clone https://github.com/wangzhe04/ruyi-motion.git D:\Lab\ruyi-motion
```

安装包 `RuyiMotionEngine-2.5.0-preview.1-Windows-x64.zip`（版本号以[发布页](https://github.com/wangzhe04/ruyi-motion/releases)为准）下载到 `D:\Lab\package`。

```powershell
git clone -b codex/hyperlink-2.0 --single-branch https://github.com/wangzhe04/ruyi-workbench-oss.git D:\Lab\ruyi-workbench-oss
```

**3. 下载运行时和模型**，约 32 GB。先解压，再运行 `Prepare.cmd`：

```powershell
Expand-Archive D:\Lab\package\RuyiMotionEngine-2.5.0-preview.1-Windows-x64.zip D:\Lab\RM
```

```powershell
& D:\Lab\RM\Prepare.cmd
```

- 看到 `READY: 8 motion models` 就成了。中断后在原目录重跑会接着下，每个文件都校验哈希。
- 会访问 GitHub、PyPI、PyTorch、微软和 Hugging Face。连不上时先设 `$env:HTTPS_PROXY="http://127.0.0.1:端口"` 再重跑。
- 8 个公开模型不用登录。第 9 个 SMPL-X 验收用不到，需要时先运行同目录的 `Login-HuggingFace.cmd`，账号要有 NVIDIA 授权。
- 提示缺 `MSVCP140` 时，先装 `RM\RuyiMotion\VC_redist.x64.exe`。
- 只为验收不用运行 `Register.cmd`，它会把引擎登记到本机正式的如意工作台。

**4. 填路径**：把 `acceptance\bench.example.json` 复制成 `bench.json`（不入库），改成本机路径。`motion` 填 `D:/Lab/RM/RuyiMotion`。

**5. 搭台**，几秒钟。以后引擎有新提交，加 `--engine` 只换引擎，会话和授权保留：

```powershell
cd D:\Lab\ruyi-motion\acceptance; D:\Lab\RM\RuyiMotion\runtime\python.exe setup.py Accept1
```

看到 `grants ['project-hero', 'project-unreal']` 就可以进 `D:\Lab\Accept1` 开始验收。

下载清单在 2026-12-18 逐个查过：132 个文件都在，大小一致。`Prepare.cmd` 用这个安装包从头装一遍还没有验证过，遇到问题把窗口里的最后几行交给智能体。

**预览组件要和引擎配套**：预览由运行时里的 `motion-reference` 画，`--engine` 换不到它。1.2 装的运行时带的是 0.1.0，人物走远后会从画面里消失，预览报 `empty_render`。`setup.py` 发现版本不对会提醒。用 2.0 安装包就是配套的；不想动已装好的运行时，就在旁边建一个叠加环境，再把 `bench.json` 的 `python` 指向它的 `Scripts/python.exe`：

```powershell
& D:\Lab\RM\RuyiMotion\runtime\python.exe -I -m venv --system-site-packages --without-pip D:\Lab\runtime2
```

然后把仓库的 `motion-reference\ruyi_motion_reference` 复制到 `D:\Lab\runtime2\Lib\site-packages`，并在同一处建 `ruyi_motion_reference-0.3.3.dist-info\METADATA`，写上名字和版本。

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
- 智能体提问时（输出里有 `ASK`）用 `node answer.js <选项 id 或文字>` 回答，也记一次干预。等你回答的时间不算用时。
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

第二轮的读数（RTX 5080 Laptop，deepseek-flash，引擎 `c23b42b`，2026-12-19）：

| 步骤 | 用时 | 工具次数 | 干预 |
|---|---|---|---|
| 生成 4 版并预览 | 239 秒 | 45 | 0。第 1 版没有预览，原因是旧的预览组件 |
| 选第 3 版，局部修改 | 150 秒，不含等待回答的 609 秒 | 17 | 1 次：回答「第 3 个」指哪一版 |
| 补站立、拼接、导入两个引擎 | 232 秒 | 34 | 0 |
| 合计 | 约 10 分钟 | 96 | 1 次 |

## 看画面

数值合格不代表好看。导入后一定要看两个引擎里的画面，重点看先动的腿、走路方向、停顿和发力的节奏。

```powershell
D:\Lab\RM\RuyiMotion\runtime\python.exe -B -X utf8 film.py kimodo\guide\examples\enter-driver-seat-car.json car_enter
```

结果在 `out/shots/`：一段视频（上排 Godot，下排 UE，各两个机位）和每个引擎一张连续帧图。`--in hero` 只拍 Godot，`--cams` 换机位。

不启动引擎时，可以用仓库里的 `strip.py` 把一条或几条成品画成侧面火柴人对比走路：

```powershell
D:\Lab\RM\RuyiMotion\runtime\python.exe -B -X utf8 strip.py walk.png 0:90:6 某任务\motion.npz
```

`view/Walker.tscn` 是仓库自己生成的机械角色。UE 的假人来自引擎自带模板，由 `setup.py` 从本机引擎复制，不入库。
