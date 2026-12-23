# 在本机编辑器工程中导入动作

**中文** · [English](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/EDITORS_EN.md)

Ruyi HyperLink 先核对工程版本和原动作文件，再通过本机编辑器新建一个原生资产。引擎保存后退出，再启动独立进程打开资产。最多抽查 12 帧，涵盖首帧、中间帧、末帧，并优先选取接缝、接触切换和大幅旋转的位置。可以重新查询这份回读记录，并核对当前磁盘文件有没有变化。

| 目标 | 需要的本机软件和源文件 | 新增内容 | 回读范围 |
|---|---|---|---|
| Unreal Engine 5 | 已安装 UE 5.5 或 5.9（实测版本），可信工程启用 Python Editor Script Plugin 和 Editor Scripting Utilities，工程内有 Manny/Quinn 兼容网格。拼接时启用 `unreal` | `/Game/RuyiMotion/Ruyi_<id>` 下对应命名的 AnimSequence，沿用目标 Skeleton | 校验骨架、动画轨、帧数与时长。比对保存前后根骨、骨盆、头、双手、双脚的世界位置，单轴误差上限 0.1 厘米。手碰着或握着东西的帧，逐帧量手掌离该在的位置有多远，见第 4 节 |
| Godot 4 | 已安装 Godot 4，工程有 `project.godot`。拼接时启用 `blender` 以生成骨架信息 | `res://RuyiMotion/Ruyi_<id>.tscn`，内含原骨架 Skeleton3D 和 AnimationPlayer，动作名 RuyiMotion | 检查旋转轨、根平移轨和键数，抽样比对全部关节与原动作的世界位置，误差上限 1 毫米 |
| Godot 4 已有蒙皮角色 | 在本机授权时指定 `--character`，使用同一项目内导入过的角色场景。支持 SOMA 30/77、SMPL-X 22 | 新建场景包含原角色实例和 `RuyiMotionPlayer`，保留原蒙皮与原场景 | 按目标角色骨长计算期望姿态，核对蒙皮、位置与旋转。抽样位置误差上限 2 毫米、旋转误差上限 0.25 度 |
| Blender | Motion Engine 随附 bpy 4.5，使用相容的 `.blend` 工程。拼接时启用 `blender` | 原工程旁 `RuyiMotion/Ruyi_<id>.blend` 副本，当前场景追加原骨架及可编辑动作，设为 30 fps 和该动作的帧范围 | 检查动作时间和骨骼数，抽样比对所有骨头与原动作的位置，单轴误差上限 0.2 毫米 |

**能用哪些角色**

- **Unreal**：只认与 UE5 Manny 或 Quinn 兼容的网格，要有同样的骨骼名（`root`、`pelvis`、`thigh_l`、`spine_05` 等）。别的骨架会被拒绝，不会猜。自己的角色要先在 Unreal 里重定向到 Manny 或 Quinn。
- **Godot**：可以用自己的角色。先按骨骼名识别，名字看不出部位时按形状识别，结果要用 `mapping` 核对一次。写进编辑器时，只有 Godot 能按形状识别。
- **Blender**：新增引擎自己的骨架和动作，不会套到你的角色上。
- **Unity**：没有对应的导入工具，也没有实测过。可以试 GLB 或 FBX，见 [ASSETS.md](ASSETS.md)。

UE 和 Godot 编辑器需自行预装。离线机无需联网下载脚本。授权和工作目录存放在本机，搬运模型时请勿搬运 `editor-projects` 和其他机器的授权。工程入口、引擎二进制和目标网格必须是可访问的本机文件，目标目录不使用符号链接或目录联接。

## 1. 在离线机授权可信的测试工程

关闭要导入的编辑器工程，在 Motion Engine 安装目录运行下面的 PowerShell 命令。可根据实际软件选择其中一项。请先使用测试副本。打开工程可能执行项目自带的插件、初始化脚本或自动加载项，只应授权自己信任的项目和编辑器。

```powershell
$python = ".\runtime\python.exe"
& $python -I -X utf8 motion_editor.py grant anim blender "D:\Show\Shot.blend" --trust-and-write
& $python -I -X utf8 motion_editor.py grant game godot "D:\Game\project.godot" --editor "D:\Godot\Godot_v4.7.2-stable_win64_console.exe" --trust-and-write
& $python -I -X utf8 motion_editor.py grant ue5 ue "D:\MyGame\MyGame.uproject" --editor "D:\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" --mesh "/Game/Characters/Mannequins/Meshes/SKM_Manny_Simple" --trust-and-write
& $python -I -X utf8 motion_editor.py list
```

UE 网格路径以工程内实际资产为准。5.9 的第三人称模板自带 `SKM_Manny_Simple` 和 `SKM_Quinn_Simple`，没有旧版的 `SKM_Manny`，需要显式传入 `--mesh`。在 Git Bash 中执行时先设置 `MSYS_NO_PATHCONV=1`，否则 `/Game/...` 会被改写成本地路径。

省略 `--trust-and-write` 仅允许读取已授权的工程概要，不会启动编辑器。授权别名使用小写字母开头，最多 32 个小写英文字母、数字、下划线或连字符。授权留在本安装下的所有 MCP 会话中。Agent 无法通过这两个 MCP 工具创建授权或传入程序、脚本、工程路径。工作台仍按执行权限管控导入。

需要更换工程、调整写权限或升级编辑器时，先撤销旧授权，再按上面的步骤重新授权。
Windows 中使用 Godot 的 `_console.exe` 启动器时，同时核对同目录实际执行的主程序。如果旧登记提示 `Godot executable changed or not pinned`，请核实程序来源后重新授权。重新授权会更换本地授权标识，旧授权下尚未验证的输出需要人工检查。

```powershell
& $python -I -X utf8 motion_editor.py revoke game
```

撤销不删除原工程和已有资产，之后不能再通过该别名核验其交付。授权文件和编辑器均须置于信任的本机账户下。此机制无法隔离有本机写权限的软件。

### 在项目现有的 Godot 角色上使用

在命令行明确授权可信的角色场景。探测会启动本地 Godot，读取场景的骨骼、参考姿态和蒙皮绑定。默认要求场景只有一个 `Skeleton3D`，有多个时用 `--skeleton` 指定角色根节点下的相对路径。支持项目内的 `.tscn`、`.scn`、已导入的 `.glb` 或 `.gltf` 场景。

跨版本打开角色时，请确认 `MeshInstance3D` 的 `Skeleton` 路径实际指向所选 `Skeleton3D`，同时检查 `Skin`、绑定骨和顶点权重。实测 Godot 4.5.1 保存的父骨架默认路径可能被省略，在 4.7.2 重新打开时变成空路径。此时骨骼仍会动，角色网格却可能保持初始姿态。未找到有效蒙皮时授权会中止，工具不会自动猜测或改写现有角色。修好后请在目标版本重新打开并验证角色，再授权测试副本。开发样例会保存显式路径，并在不同版本运行时检查实际的 `SkinReference`。

```powershell
& $python -I -X utf8 motion_editor.py grant hero godot "D:\Game\project.godot" --editor "D:\Godot\Godot_v4.7.2-stable_win64.exe" --character res://Characters/Hero.tscn --skeleton Body/CharacterRig --root-motion travel --trust-and-write
& $python -I -X utf8 motion_editor.py mapping hero --output "D:\RigProfiles\hero.json"
```

映射用语义名指向大小写准确的角色骨骼名，例如 `{"hips":"Pelvis","leftupperarm":"upper_arm.L","rightupperarm":"upper_arm.R"}`。识别常见人形、Mixamo 和左右侧后缀。必需项是 `hips`、`head` 和左右两侧的 `upperarm`、`lowerarm`、`hand`、`upperleg`、`lowerleg`、`foot`，侧名前置，例如 `leftupperleg`。可选 `spine`、`spine2`、`chest`、`neck`、`neck2` 及左右 `shoulder`、`toes`。手指也可选：左右各有 `thumbmetacarpal`、`thumbproximal`、`thumbdistal`，以及 `index`、`middle`、`ring`、`pinky` 后接 `metacarpal`、`proximal`、`intermediate`、`distal`，例如 `leftindexproximal`。识别 Mixamo、Unreal、VRM 与 Godot 人形、Rigify、Blender 和 Biped 的命名，再按关节位置分清掌骨和指尖。两节的手指、三指的手和只有一块骨的连指手套都能用。认不出的手指不写入映射，跟着手掌走。默认匹配不准确时，可修改导出的 JSON，用 null 排除可选映射，再绑定新的别名并传 `--mapping "D:\RigProfiles\hero.json"`。请先确认输出目录存在，导出不会覆盖旧文件。

骨骼名看不出部位时，按骨骼在参考姿态中的位置识别：最低的一对左右末端是腿，伸得最远的一对是手臂，脚尖指向前方。这样得到的配置带 `"matched": "shape"`，请用 `mapping` 导出核对一次。有翅膀等第二对相似肢体，或左右、躯干不明确时不猜测，报错会列出全部骨骼名，供手写映射。控制骨架的脚若直接挂在根骨下，需要先在建模软件中导出变形骨骼。

普通 `motion_editor_import` 使用已登记的角色配置。每次创建新场景，保留人物原件、额外扭转骨和未映射的参考姿势。按髋部朝向、双腿平均长度和手臂参考姿势计算局部旋转，朝向与步幅适配目标骨架。源动作以 Y 轴向上，目标用 Godot 场景在骨架空间中的实际向上方向，避免把前进距离投到竖直方向。`travel` 从目标髋部水平位置开始保留相对轨迹，`inPlace` 去掉水平平移，保留升降与转身。运动驱动髋骨，未将位移烘焙到角色根节点。

当动作主文件带有支撑标记时，会用支撑帧中目标脚踝和脚趾相对站姿的高度，估计一个整段固定的竖直偏移。没有标记时沿用初始髋高。`rlink.editor.targetRig` 记录配置摘要、映射数、比例、移动模式、蒙皮数量、实测抽样误差，以及支撑帧数 `supportFrames`、固定偏移 `heightOffsetMetres` 和有支撑时的高度绝对偏差第 95 百分位 `supportHeightP95Metres`。支撑标记可能由源动作估算，样本少时请逐帧查看。校准保留跳跃等逐帧高度变化，映射了手指时，每节手指按它相对手掌的方向跟随源动作，与角色静止时手指伸直还是弯着、骨骼怎样扭转无关，节数少的手指末节指向源动作的指尖。以前的授权没有手指映射，结果与原来相同，要让手指动起来需重新授权。没有执行地形碰撞求解或面部表情迁移。

配置只保存在本机，工程入口、角色、直接引用的本地资源或授权变化可能需要复核。角色或其登记的依赖发生变化时，先核对并重新授权。承载身体的骨骼暂不支持负比例、非均匀缩放或剪切，报错会指出是哪几根。头发、背带等不承载身体的骨骼可以有，它们保持参考姿态，不参加逐骨核对。暂不支持缺少有效蒙皮权重的角色、G1 机器人和骨骼层级冲突的映射。

### 可选的目标角色脚锁

默认沿用原重定向结果。要试用足部稳定，可在本地给同一角色登记独立的写入别名。它只适用于 `travel` 模式。授权时加入 `--foot-lock` 会产生不同的角色配置摘要。MCP 不能打开此选项，也不能用新授权认领原别名下的文件。再次导入生成新资产，已有授权、角色和动画原件均保留。

```powershell
& $python -I -X utf8 motion_editor.py grant hero_lock godot "D:\Game\project.godot" --editor "D:\Godot\Godot_v4.7.2-stable_win64.exe" --character res://Characters/Hero.tscn --root-motion travel --foot-lock --trust-and-write
```

只有同一踝或脚趾连续至少 4 帧有支撑、目标漂移超过 5 毫米且比按腿长缩放的源漂移多出 2 毫米以上时才尝试调整。按源接触期间的每步位移修正目标水平轨迹，保留转身时有意的脚掌活动。双骨 IK 只调整支撑腿大腿、小腿和脚的旋转，保留脚掌朝向、垂直高度和髋部路径。单键修正不超过 3 厘米和 5°，相邻修正差不超过 1 厘米和 2°。

首末帧、循环边界速度、接缝、显式目标与空间和场景约束窗口受到保护。原地、含估计姿态或生物力学检查的源片不主动修正。任何持续支撑段的水平峰值、最大单步偏移或累计路径变差时放弃相关提案。整片最大漂移改善不足 0.5 毫米时恢复原动作。只有原生回读也确认改善后才报告成功。

`rlink.editor.targetRig.footLock` 包含 `status`、`reason`、实际调整的帧数和支撑区间数、修正位移与角度上界。仅 `applied` 表示应用。证据不足或无需处理时为 `skipped`，提案未通过复评为 `rejected`。`beforeDriftMetres` 取未修正的目标规划，`afterDriftMetres` 取最终引擎回读，可有数值舍入差异。没有持续接触时两者留空。

### 可选的目标角色循环校正

角色映射会将若干源骨骼的旋转组合到一条目标轨道上。即使源片的首尾角速度已经连续，组合后的局部轨道仍可能出现细小差异。若要精密复查并校正这种差异，用单独的本地写入授权启用 `--cycle-closure`。保留原授权，不更改现有资产。此选项与脚锁互斥。角色用 `travel` 保留根轨迹，可接收原地或行进循环主片。

```powershell
& $python -I -X utf8 motion_editor.py grant hero_cycle godot "D:\Game\project.godot" --editor "D:\Godot\Godot_v4.7.2-stable_win64.exe" --character res://Characters/Hero.tscn --root-motion travel --cycle-closure --trust-and-write
```

`motion_editor_inspect` 会显示 `targetRig.cycleClosureEnabled=true`。角色配置摘要随选项改变，MCP 请求无法改变授权或跨授权恢复。导入时核对原交付凭据、清单、编辑报告与主片边界。只对已闭合的 30 fps `motion_loop` 生效。含估计姿态、场景、空间、人体检查、目标和拼接接缝的片段保留原结果。

校正只触及受影响的脊柱、胸、颈、头部轨道的第二和倒数第二键，每键最多 0.01°，保留首尾姿态、根路径和腿部。超限、涉及腿部祖先或其他轨道时整批放弃。修正后通过独立的 Godot 回读核对全部映射骨骼首尾四个键，原生局部旋转与计划偏差不超过 0.001°，边界局部角速度差不超过 0.05°/秒。后者仅是这项精密回读的验收值，不能据此判断人眼可见度或动作自然度。

`rlink.editor.targetRig.cycleClosure` 记录状态、原因、周期、实际校正轨道数、最大规划修正角、前后角速度差和原生边界回读偏差。仅 `applied` 表示校正成功。无需处理或受保护时为 `skipped`，不满足校正条件时为 `rejected`，二者均保留原轨道。非循环片和源片未闭合时周期与误差为空。原生回读缺失或不匹配会让导入失败，文件已经保存时，按第 2 节在原授权下只回读复核，勿重新导入。

## 2. 在如意中使用

> 把刚才确认的完整动作拼接成片导入 game 工程。先核对工程版本和主文件，再创建一个新的原生动画。结束后检查真实回读结果，记录抽查帧和生成的资产名。

1. 运行 `motion_compose`，可以只提供一个原动作片段。也接受具有相同完整导出清单的 `motion_loop` 和 `motion_keyframe` 结果。`motion_keyframe` 默认只输出主件，用于导入时提交前传 `"blender":true` 或 `"unreal":true`。`motion_scene` 的每个角色各有一个主动作 `jobs/<源作业ID>/01/motion.npz`、`02/motion.npz`，逐个导入，提交前同样传这两个选项。UE 中按 `result.performers[].start` 摆放各自的 Actor，从同一帧开始播放。等待 `kimodo_status` 返回 `done`，确认主文件为 `jobs/<源作业ID>/motion.npz` 和它的 SHA-256。默认生成 UE 人形包及 Blender 全骨架。G1 不支持 UE。
2. `motion_editor_inspect {}` 列出可用别名。`motion_editor_inspect {"project":"game"}` 读取当前工程入口和导入目录的版本、目标、写权限、最近 16 个资产名称和大小。版本覆盖授权、工程入口内容、UE 网格内容及工具输出目录里相关资产的名称、大小和修改时间。它不跟踪编辑器中未保存的操作。
3. 调用 `motion_editor_import`，把下方占位符换成实际值。编辑会新建资产，保留原件。请为每次独立导入生成一个 32 位小写十六进制的请求键。重试同一请求时复用原键及所有原参数。
4. 用 `kimodo_status` 和返回的导入作业 ID 查询。只有回读通过时才会得到 `rlink.editor.reloaded=true` 和 `editor_asset_reload=passed`。再次查询状态或调用 `motion_editor_inspect {"project":"game","asset":"Ruyi_<导入作业ID>"}` 会重新核对目标磁盘文件的 SHA-256。读取既有报告不会再次启动编辑器。
5. 报错、取消或断开连接可能发生在资产保存之后。先检查原作业和新资产。若文件已生成而回读失败，它仍可能出现在 `recent` 中。该列表是磁盘清单，验收需看 `verifiedAsset` 或成功回执。不要直接重复提交。

```json
{
  "project": "game",
  "expectedRevision": "<工程 revision>",
  "source": "jobs/<源作业ID>/motion.npz",
  "expectedSources": {
    "jobs/<源作业ID>/motion.npz": "<主文件 SHA-256>"
  },
  "idempotencyKey": "<请求键>"
}
```

## 3. 检查写入状态与恢复资产

先通过 `kimodo_status` 查询原作业。原作业仍在运行时继续查询，避免抢先发起验证。对于已停止的任务，调用 `motion_editor_inspect`，传项目别名和 `asset: "Ruyi_<原导入作业ID>"`。该查询只读取本地记录和磁盘，不启动编辑器。

- 已有 `verifiedAsset` 时，本次检查找到了通过独立回读且文件仍匹配的报告。
- `recovery.state` 为 `written_unverified` 且 `canVerify` 为 true 时，可以只回读。先确认 `kimodo_info.rlink.capabilities.editorVerifyOnly` 为 true。将返回的 `project`、`source`、`expectedSources`、`expectedRevision` 和 `verifyOnlyId` 交给 `motion_editor_import`，为这次回读新建一个请求键。重试同一次回读时保持所有参数和请求键不变。
- `not_written` 表示有写入意图、当前未发现目标文件。只有 `recovery.canRetryCreate` 为 true 才表示编辑器已报错退出且当时未生成目标。检查工程后，使用新请求键重新提交原操作。单段导入会有新的作业号和资产名。旧请求键仍指向原作业。
- 缺少上述重试标志时，进程可能在写入途中中断。`unknown` 表示有文件但缺乏可信的创建证据。文件、工程或授权改变时也可能直接报错。请检查原始工程，禁止凭文件名自动认领、覆盖或删除。

只回读仍需要本机执行权限。它不会创建第二份动画，报告里的 `verifyOnlyId` 指向原导入作业，`asset` 沿用原名。查询新作业确认 `editor_asset_reload=passed`。原作业状态保持不变。只回读也可用在已验证且未改动的旧资产上，前提是本版本的原始创建记录仍存在。

本机在 `editor-projects/deliveries` 保存单段写入意图、创建后的内容摘要、抽查信息与验证作业号。动作库记录保存在 `editor-projects/collections`。同一目标同时只允许一个本地进程写入或回读。记录用于恢复和识别意外改动，不能防御可改写整套本地文件的程序。勿随模型复制这份目录。旧版没有创建记录的资产无法自动恢复。

## 4. 在同一 Godot 角色上连续播放

需要用 `--character` 登记的 Godot 4 可写工程，以及在这个别名、角色配置和授权下通过回读的动作。先检查 `kimodo_info.rlink.capabilities.editorPlayback`。收集每份导入报告中的 `rlink.editor.asset` 和 `artifacts` 里的 `editor.report` 路径及 SHA-256。只回读成功时，报告路径中的验证作业号可能与原资产名中的作业号不同。最后用 `motion_editor_inspect` 刷新工程版本，再提交 `motion_editor_playback`。

```json
{
  "project": "hero",
  "expectedRevision": "<当前工程 revision>",
  "actions": [
    {"name":"Idle", "asset":"Ruyi_<待机资产ID>", "source":"jobs/<待机验证作业ID>/editor.json"},
    {"name":"Walk", "asset":"Ruyi_<行走资产ID>", "source":"jobs/<行走验证作业ID>/editor.json"},
    {"name":"Return", "asset":"Ruyi_<待机资产ID>", "source":"jobs/<待机验证作业ID>/editor.json"}
  ],
  "blendFrames": 6,
  "expectedSources": {
    "jobs/<待机验证作业ID>/editor.json": "<待机报告 SHA-256>",
    "jobs/<行走验证作业ID>/editor.json": "<行走报告 SHA-256>"
  },
  "idempotencyKey": "<新请求键>"
}
```

每次接收 2–24 段。名称以英文字母开头，只允许英文字母、数字、下划线和短横线，最多 48 字符。名称必须唯一，可复用同一份资产。默认重叠 6 帧，可选 0–120 帧。首尾动作要比过渡长，中间动作要容得下两段过渡。帧号从 0 起，30 fps，过渡区间不含结束帧。总帧数等于片段帧数之和减去各段重叠。

成功后，把回执中的 `res://RuyiMotion/RuyiSet_<摘要>.tscn` 实例化。它引用原角色，`RuyiMotionPlayer` 下的原始命名动作可单独播放。默认自动播放 `RuyiSequence`，按过渡中点对齐髋部朝向与水平位置，平滑插值位移并对旋转作四元数球面插值。直接切换原始命名动作时，游戏控制器需要负责位置衔接。这个场景不改写项目主场景和控制器。

新的 Godot 进程会切换所有命名动作，再逐帧播放整段，检查时间、关节有限值和蒙皮绑定。`rlink.editor` 记录 `framesChecked`、`transitions`、`seams`、最大单帧髋部位移 `maxRootStepMetres`、最大单帧局部旋转差 `peakRotationDegrees` 和峰值帧。过渡峰值计入从末尾重叠帧到下一帧的一步，零重叠时检查切点。需要另行审看脚滑和节奏。

同一请求重试时保持请求键和全部参数不变。也可以用 `motion_editor_inspect` 检查 `collections` 中的资产。已验收会返回 `verifiedCollection`。中断后，若发现 `recovery.state` 为 `written_unverified`、`canVerify` 为 true 且有 `actions`，把回执中的 `actions`、`project`、`expectedRevision`、`expectedSources`、`blendFrames` 和新请求键提交给 `motion_editor_playback`。同一角色、片段、顺序、名称及重叠参数确定唯一文件名。已有文件只回读，缺少创建证据或摘要改变时拒绝认领。

若创建时报错且磁盘上没有动作库，可用报错中的 `RuyiSet_<摘要>` 名称调用 `motion_editor_inspect`。仅当 `recovery.canRetryCreate` 为 true 时，检查工程版本、角色和原报告摘要，保留所有原动作参数，用新请求键重新发起。这样可以创建同名库。未知中断或已记录摘要的文件丢失时，仍禁止重建同名库。

本地主机也可以通过命令行创建和复核库。中断后复用原命令和 `recovery.names` 中的参数。

```powershell
& $python -I -X utf8 motion_editor.py playback hero "Idle=Ruyi_<待机资产ID>" "Walk=Ruyi_<行走资产ID>" --blend-frames 6
```

### 角色导入后如何看足部和手腕

带 `--character` 的 Godot 单动作导入与 `verifyOnlyId` 复核会在 `rlink.editor.targetRig.comparison` 返回只读诊断。旧版或未使用目标角色的回执可能没有此字段。各项距离单位为米，帧号从导入母片的第 0 帧起算。每段单独统计，重叠过渡需要另外审片。

| 想确认的问题 | 读哪些字段 | 如何判断 |
| --- | --- | --- |
| 编辑器是否正确保存 | `framesChecked`、`nativePositionMaxMetres`、`nativePeakFrame` | 在重新打开的原生动画上逐帧读取髋、双腕、双踝及可用的脚趾。和目标骨架计划轨迹相比，任何位置误差大于 2 毫米都会阻止交付。全骨架旋转与位置仍在 `sampledFrames` 记录的至多 12 个关键时刻检查。 |
| 人物比例对手脚的影响 | `wristOffsetP95Metres`、`ankleOffsetP95Metres` 和对应的 `OffsetMaxMetres`、`PeakSide`、`PeakFrame` | 源轨迹由局部旋转重算，统一朝向并按目标与源腿长之比缩放。比较两者相对各自髋骨的手腕、脚踝位置，便于发现够不到道具等问题。角色本身的身材差异也会影响读数。 |
| 支撑期水平漂移 | `scaledSourceDriftMetres`、`targetDriftMetres`、`driftWindow`、`driftPeakFrame`、`driftPeakJoint` | 分别取源与目标在所有持续接触区间内相对该区间起点的最大水平偏移。两侧峰值可能落在不同窗口。回执给出目标峰值的关节和左闭右开区间。原地动作或没有连续两帧同一关节支撑时留空。 |
| 支撑时高度变化 | `supportFrames`、`supportRuns`、`supportHeightP95Metres`、`supportHeightMaxMetres`、`supportPeakFrame`、`supportPeakJoint` | 依据源接触标签，在对应的目标踝或脚趾处计算相对自身静止姿势高度的绝对偏差。缺少该通道或映射时跳过。没有可用支撑时留空。 |

### 手是否还在原来的地方

每个角色的躯干、肩和手臂比例都和标准骨架不同，只搬关节角度时，握着把手、窗台或扶着腰的手会偏开几厘米到二十厘米。导入 UE 和用 `--character` 导入 Godot 时，手有目标的帧会重新求解手臂：

- 场景里的目标：`motion_keyframe` 的接触窗口、`support` 推出的接触、写在场景或物体坐标里的手部位置，以及 `motion_compose` 的手腕目标和场景接触。手掌放到标准骨架手掌位置乘以角色比例的地方。够不到时肩胛最多再转 20 度，然后躯干最多再弯 12 度。
- 自己身上的目标：写在 `pelvis`、`chest` 坐标里的手，以及离头不到 0.3 米的手。手掌放到这个角色身上的同一处，按髋到肩的长度换算，随骨盆和胸一起动。几乎伸直的手臂没有搭在身上，保留关节角度。
- 搭在身上的手再按皮肤校正：标准骨架上手离体表多远，在这个角色身上就多远，按比例换算，肚子大的往外让，腰细的往里收。离体表 4 厘米以内完全照此，14 厘米以外不管，中间过渡。前臂陷进躯干时转动手肘让出来。UE 在导入时用引擎自带的 Geometry Script 读网格，不需要开启插件。Godot 在授权角色时读一次蒙皮网格，存进角色档案。**以前授权的角色没有这份数据，仍可使用，结果与以前相同，重新授权后才有。** 读不到皮肤时只按骨骼换算，回执写 `"skin": false`，请看画面确认手没有陷进身体。

手的朝向和肘的方向保留。目标前后各 12 帧过渡，同一只手的两段场景目标相隔不到 24 帧时中间不放开。其余的帧与以前逐位相同。

没有目标的动作（文字生成、外部导入、视频拟合）也会照顾搭在自己身上的手：`motion_compose` 在 77 关节动作里找出手贴着躯干停留 6 帧以上的时段（扶腰、插兜边、捂胸、背手），写进 `rlink.motion.hands`，带 `body: true` 和 `found: true`。导入躯干更长、更宽的角色时，手按同一身体部位放，不会从皮带滑到肚子上。自己写了目标的帧以目标为准。

回读结果在 `rlink.editor.hands`，每只手、每类目标一条，单位是场景里的米。UE 从重新打开的动画逐帧量手掌。Godot 的手腕位置来自重新打开的动画，手的朝向用计划值：

| 字段 | 含义 |
| --- | --- |
| `on` | `scene` 是场景里的物体，`body` 是自己身上 |
| `frames` | 手完全按目标走的帧数 |
| `maxErrorMetres`、`peakFrame` | 手掌离目标最远的距离和所在帧 |
| `skin` | 只在 `body` 一条。true 表示按这个角色的皮肤校正过，false 表示读不到皮肤 |
| `maxInsideMetres`、`forearmInsideMetres` | `skin` 为 true 时，手和前臂陷进躯干最深多少。皮肤有弹性，0.02 米以内看不出来。只报告，不影响 `passed` |
| `found` | true 表示这段接触是引擎自己找到的，没有人要求过。只报告 `missedFrames`，没有 `passed` |
| `missedFrames`、`passed` | 超过 0.02 米的帧数，为 0 时 `passed` 为 true。没通过说明这个角色的手臂够不到，资产仍会交付，应让身体靠近物体或换目标 |

裁切和拼接带完整回执的动作会保留写明的帧段，找到的帧段在新动作里重新找。旧任务里没有这些帧段，要重新提交 `motion_keyframe`。两只脚仍只搬关节角度。Godot 角色没有肩骨或脊柱骨时跳过这一步，也没有 `hands`。

接触标签是估计值。只有真实鞋底网格与场景地面才能确定穿透或悬空。历史 `targetRig.supportHeightP95Metres` 使用每个支撑帧最低点辅助整段高度校准，和新诊断逐通道的高度统计不同。诊断不改姿势、权重、动画或接触标签。

## 5. 验证

安装目录的命令会实际执行 MCP 提交、回读、校验和重复请求测试。每个别名新建一个资产，请使用已授权的临时工程。

```powershell
& $python -I -X utf8 verify_editors.py <源作业ID> anim game ue5
```

在源码目录运行隔离回归时使用包含 bpy 和 Kimodo 的运行库。以下命令自动创建临时项目和合成动作，真实保存资产后模拟中断，通过新的 MCP 验证作业回读并检查同键重试。无需已有工程授权或模型权重。UE 另测保存前失败、回读进程被强制结束和资产事后被改动，需提供一个含 Manny 或 Quinn 的已关闭工程，测试只使用它的临时副本，网格路径可用 `RUYI_TEST_UE_MESH` 指定。未设置的编辑器自动跳过。

```powershell
$env:RUYI_TEST_GODOT = 'D:\Godot\Godot_v4.7.2-stable_win64.exe'
$env:RUYI_TEST_BLENDER = '1'
$env:RUYI_TEST_UE = 'D:\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe'
$env:RUYI_TEST_UE_PROJECT = 'D:\UETest\UETest.uproject'
& $python -I -B -X utf8 -c "import os,sys,unittest; sys.path.insert(0,os.getcwd()); unittest.main(module=None,argv=['unittest','test_motion_editor','test_motion_editor_rig','test_motion_editor_comparison','test_motion_editor_foot_lock','test_motion_editor_capture','test_motion_editor_native'],verbosity=2)"
```

工作台仓库的联调命令另测权限、缺失授权、错误版本和回执存储。请将占位符替换为**测试注册目录**和该安装里的实际 ID。

```powershell
node dev-harness/ruyi-hyperlink-editors.e2e.js <测试注册目录> <源作业ID> anim game ue5
```

旧版原生导入的本机测试覆盖 UE 5.5 和 5.9 的 Manny、Quinn，Godot 4.5.1、4.7.2 及 bpy 4.5.3。回读确认原生骨骼、时间与抽样姿态。默认 Godot 和 Blender 输出保留导入骨架。使用 Godot 的 `--character` 时改用已有的角色实例。仍需实际检查蒙皮变形、碰撞、足部接触质量、项目内控制器和艺术观感。

## 6. 用本机动作生成可运行的 Godot 审片工程

在源码的 `kimodo` 目录使用带 Kimodo、bpy 的 Motion Python 运行库。准备至少两段你有权使用的完整人形 NPZ，指定两个独立且尚未创建的目录。命令会先构造一套原创蒙皮角色，再通过隔离的 MCP 进程逐段拼接、重定向、导入、组装，检查重试和回读，最后独立加载输出工程，测试时间线、逐帧定位、信息层及镜头。

```powershell
$godot = 'D:\Godot\Godot_v4.7.2-stable_win64.exe'
& $python -I -B -X utf8 verify_editor_showcase.py --editor $godot --stage 'D:\Temp\ReviewStage' --output 'D:\Review\Godot' --blend-frames 8 'Idle=D:\Actions\idle.npz' 'Walk=D:\Actions\walk.npz' 'Return=D:\Actions\idle.npz'
```

`--stage` 保留测试项目、源动作副本、授权和本机作业记录，切勿分发。确认素材权限后只分享 `--output` 里的独立工程。工程中的 `README.md` 说明复用方式。交互审片时可以拖动时间线、暂停和逐帧检查、环绕观察角色。录制时加 `-- --capture` 让每个渲染帧对应一个动作帧。

```powershell
$game = 'D:\Review\Godot'
$frames = (Get-Content -Raw "$game\review.json" | ConvertFrom-Json).framesChecked
& $godot --path $game --resolution 1920x1080 --fixed-fps 30 --write-movie 'D:\Review\frame.png' --quit-after $frames -- --capture
```

## 7. 用同一角色测视频姿态精度

在源码目录运行以下命令。第一步需要顺序为 Idle、Walk、Run、Stop、Turn 的五条 30 fps 人形批任务，第二步使用这个可信的本地角色工程及带 libx264 的 FFmpeg。两步都要求使用新输出目录。只在支持图形渲染的本机运行。

```powershell
& $python -I -B -X utf8 verify_motion_five.py --batch $batchJob --editor $godot --output 'D:\Review\Five'
& $python -I -B -X utf8 verify_motion_capture.py --showcase 'D:\Review\Five\Godot' --editor $godot --ffmpeg $ffmpeg --output 'D:\Review\Capture'
```

如需同时核对脚锁，在第一个命令加上 `--foot-lock`。脚本在这个新建的测试项目里另登记一个本地授权，不改默认角色或已生成动画。新工程包 `Ruyi-Motion-2.0-Foot-Lock-Godot.zip` 可按 L 在同一帧切换原版和脚锁版。脚本核对每个命名动作的原生轨道、时间戳、支撑帧窗、足部位移和朝向限制，以及连续片段的根轨迹。传两次 `--editor` 可在两个 Godot 版本分别解压回读。只分发生成的独立工程包，`stage` 中有本机授权。

Godot 原生 Walk 动作在正面、44° 和 88° 机位分别生成无信息层的 960×540、30 fps 视频。每帧同步记录 15 个投影点。髋和胸取两侧关节中点，头部取机器人双耳和面罩中心的近似均值。脚本用 `kimodo_review` 追踪各段，另以 `facing=front` 复测正面。遮挡拒绝会进入 `metrics.json`。

测量前逐帧平移对齐髋中点，整段使用一个投影躯干中位长度比例。其余 14 点包括低置信度补点，时间、旋转、左右标签保持原始结果。`meanErrorPx` 是这 14 点相对真实角色投影的平均误差，`pck20Torso` 是偏差不超过躯干长度 20% 的点占比。`reversedFrames` 只在真值肩和髋的横向间距都足够明确时，统计两对关节同时反向的帧。它不表示所有遮挡错误。`blenderFitPx` 则比较 Blender 与估计姿态。单目试验无法测出绝对三维位置精度。

## 8. 逐帧对照两条路线

开发用例 `verify_motion_route.py` 针对两条 30 fps、60 帧的 2 米直行动作。输入顺序保持与普通试镜一致，原件只读。

```powershell
& $python -I -B -X utf8 verify_motion_route.py --editor $godot --output 'D:\Review\Route' $firstNpz $secondNpz
```

这个特定回归样例要求普通试镜和仅首尾检查均推荐 01，改为逐帧位置验收后只有 02 合格，最大偏差不超过图表量程 30 厘米。条件不符时脚本报错，不会生成结论相反的演示。生成目录中的 `Ruyi-Motion-2.0-Route-Godot.zip` 为独立工程。用数字 1、2 跳到峰值帧，用鼠标拖动任意误差图定位两边对应动作。录制演示时设置 `--fixed-fps 30 --quit-after 330 -- --capture`。一般项目的自定义位置验收使用 `motion_audition` 的 `criteria.trajectoryXZ`。

## 9. 将 HyperLink 的五个已选动作交给独立角色工程

在 Motion 源码目录执行。不同动作可以取自同一任务的不同候选，也可以来自多个任务。指定本机 Motion 的 `studio` 目录、已经确认的清单和新的输出位置。无需打开工作台数据库或用户的游戏工程。

```powershell
& $python -I -B -X utf8 verify_motion_five.py --source-root 'D:\Motion\studio' --selection 'D:\Review\selected-five.json' --editor $godot --output 'D:\Review\Selected'
```

清单使用 UTF-8 JSON，顶层只有 `schema` 和 `actions`。`schema` 固定为 `ruyi.motion.selection.v1`。`actions` 为五个不同主件的记录，依次使用 Idle、Walk、Run、Stop、Turn 播放。清单本身的顺序不限。每条记录只有以下三项。

| 字段 | 内容 |
| --- | --- |
| `name` | 对应上述动作名，区分大小写，每个名字各一次 |
| `path` | 相对于 `studio` 的主件路径。生成任务形如 `jobs/<任务号>/02/motion.npz`，独立导出为 `jobs/<任务号>/motion.npz`。任务号由 32 个小写十六进制字符组成 |
| `sha256` | 选片时确认的该主件的 64 位小写十六进制 SHA-256，不在交付时以磁盘现值替换 |

脚本按主件范围复核已完成任务的原始交付摘要、候选归属及实际内容，辅助预览不参与本次验收。主件需为 30 fps 的人形动画。清单内禁止绝对路径、盘符、反斜杠、回退路径、符号链接和目录联接。来源目录只读。输入发生变化、清单重复、输出已存在或位于来源目录时停止。

新建的演示项目内会生成原创蒙皮角色和独立授权，再依次导入五段、组装播放、修订 Walk 循环和重复组装。独立回读确认另外四段命名动作的原生关键帧哈希均未变化。Walk 应有真实行进位移和足够长的首尾混合区间。这里检验的是交付与修订流程，不能替代对动作意图和场景约束的验收。

分享 `Ruyi-Motion-2.0-Five-Godot.zip` 即可。`verification.json` 中的 `selection` 记录清单摘要、各动作来源摘要、主件保真度、帧数及候选序号，独立主件的序号为空。原始路径、授权和缓存不进入工程包。选片清单使用 `--selection` 和 `--source-root`，原有独立批次使用 `--batch`。两种方式都支持多版本 `--editor` 和第 7 节的 `--foot-lock`。包含视频估计姿态的清单不启用脚锁。

## 10. 核对五段演示中实际修过的循环

用第 9 节自己生成、可以信任的完整输出目录作为输入，保留其中的本地阶段文件。仅在新目录创建测试工程和两个独立角色授权。可重复传 `--editor`，逐一复测 Godot 版本。

```powershell
& $python -I -B -X utf8 verify_motion_cycles.py --showcase 'D:\Review\Selected' --editor $godot --output 'D:\Review\Cycles'
```

五段演示只对 Walk 执行过 `motion_loop`。脚本将它的原循环主件和新修出的 Idle 原地循环、Run 行进循环交给同一原创角色的副本。Stop 和 Turn 保留一次性动作。源片、原生轨道及原工程摘要受检，回读时沿用同一主件并校验没有重复写入。测试阶段只使用 CPU 编辑、分析和实际引擎回放。

30 fps 片段有 N 个键，周期 P 为 N−1。实际播放每圈使用 [0, P)，终点闭合键只用于量测。行进循环每圈累加目标角色实测水平位移。不累加时的回跳量记入 `resetWithoutAccumulationMetres`。脚本在 Godot 里连续播放三圈，在第三圈后额外读三帧，比较完整根路径、足部和关节重复误差、每处接缝的姿态与速度。未校正和启用 `--cycle-closure` 的两组结果都保留在 `receipt.json`，失败项与实际改动的轨道及关键帧可对照检查。

接触验证独立于几何闭合。按源片四个踝、趾标记和原生骨架运动估计支撑，每处接缝前后各检查两步，要求同一标记全程速度低于 0.15 米/秒，距该角色静止标记高度不超过 3 厘米。零相位证据不足且有持续支撑时，另从源片最长支撑窗中点开始，实测三次在该相位的重启。默认起点结果保留。稀疏或缺失支撑写为 `inconclusive`，不会据此宣称无滑步。完整支撑窗内的水平峰值漂移另列在 `driftDuringSourceSupport`。这些是骨架估计，不能代替脚底网格碰撞、动力学或动作自然度验收。只分享独立回执，测试目录中有本机授权和原始轨迹。

## 11. 右臂局部重做对照

用一份完整生成主件及由它执行 `replaceRange.bodyPart="right-arm"` 生成的候选，检查同一既有角色的实际变更。脚本从已完成交付的原始回执校验两份 SHA-256、来源候选和编辑参数。指定相对于 `studio` 的主件路径。输出位置必须为未使用过的本地目录。

```powershell
& $python -I -B -X utf8 verify_motion_patch.py --source-root 'D:\Motion\studio' --source "jobs/$originalJob/03/motion.npz" --patch "jobs/$patchJob/01/motion.npz" --editor $godot --output 'D:\Review\Arm'
```

可重复传入 `--editor`。对超过 8 秒的测试，在命令末尾加 `--require-after-8s` 会额外要求原生播放第 240 帧或更晚确有右臂旋转差。短片的 `after8Seconds` 留空。脚本在隔离目录新建本地演示工程、生成已有的 21 轨蒙皮角色，再用相同配置导入两个独立动作。先前的场景与源主件保留。最后以只读复核方式再次打开原件，确认摘要与修改时间不变。可在 `Godot` 子目录分别打开 `Original.tscn` 和 `Patched.tscn`，在各自的 AnimationPlayer 中播放 RuyiMotion。需要回退时直接选用 Original。

`receipt.json` 记录源文件各通道的实际变化窗、保留部分的字节校验、两端键误差、同一角色每个骨骼的最大角差与位置差。导入后的 21 条本地旋转轨和根位移轨，逐键核对时间、值及过渡参数。窗口外、首末键和未编辑轨道要求摘要相同。实际播放每帧还核对受保护的骨骼与边界，容差为 0.0001° 和 0.001 毫米。腕位置取 RightHand 骨骼原点，掌位置取本例手掌外壳中心，相对手腕局部 X 偏移 −5.3 厘米。两处原生位置均为世界坐标，单位米。

`seams` 给出两个锚点前后的单步角度、掌腕位移和腕速度差。`seamChanges` 比较朝向窗内的第一步与原动作的速度向量变化。源片的 `firstInnerKeyEqual` 和 `lastInnerKeyEqual` 标注各通道的两处相邻键是否逐字节保留。保留端点不等于速度连续。

在源片及各引擎回读的 `windowPeaks` 中，分别查看原片和编辑版的局部手臂角速度、腕速度及相邻速度向量差峰值。测量区间覆盖编辑窗和前后各一帧，记录峰值对应的左闭右开帧区间。源片包含源指骨，角色只有实际映射的手臂四轨。比较速度时还要考虑角色比例。接缝与最大偏移实测不能代替动作语义、手指或碰撞验收。分享时仅提供审核过的回执或演示工程，勿包含带本机授权的 `stage`。

## 12. 可选的右臂首尾相邻键修正

这是第 11 节原创 21 骨骼角色的开发验收工具。使用原生场景副本，在两端分别尝试恢复朝向窗内的第一步。保持两个端点、动作中段、根轨道和其他骨骼原样。工具只适用于已通过第 11 节的 30 fps 右臂生成片，不能用于任意 Godot 工程、手持约束、其他角色或接触修复。

在第 11 节的命令后追加 `--refine-arm`，结果另存于 `ArmRefinement`。已有可信的完整本机验收目录时，可以直接复用两份主件和原生场景，不再生成、导入或读取授权。以下命令需要本地保留 `selection.json`、`receipt.json`、`Godot` 和 `stage/studio/inbox`。

```powershell
& $python -I -B -X utf8 refine_motion_patch.py --review 'D:\Review\Arm' --output 'D:\Review\Refined' --editor $godot45 --editor $godot47 --solver-steps 16
```

默认只尝试有限组渐变曲线。显式传入 `--solver-steps 1` 到 `--solver-steps 80` 后，简单曲线全部不通过时，允许使用运行环境已有的 SciPy 在每端最多 11 个键、四条旋转轨上搜索第一组可行参数。该数字是每端迭代上限。设为 0 时关闭求解。首尾各需一个窗外邻帧，混合帧数 B 在 3 到 12 之间，编辑窗至少长 2B+2 帧。候选相对于局部重做版本，每轨每键最多校正 6°，腕、掌标记各最多移动 35 毫米。

每个候选另存到临时场景，在指定的每版 Godot 中重新播放。检查 22 轨的时间、键值、过渡参数及插值方式。修正处相邻键要与母片逐键相同，腕速度与母片之差不超过 0.001 米/秒。以重做片各端原有的混合区为基准，测五组速度峰值及相邻速度向量差峰值，共 10 项。角速度按度/秒计，线速度按米/秒计，计算速度差时在混合区两侧各多取一个间隔。

| 回执字段前缀 | 取峰值的范围 |
| --- | --- |
| `localAngular`、`worldAngular` | 肩、上臂、前臂、手四轨的局部或世界朝向 |
| `point` | 同四个骨骼原点在世界空间的位置 |
| `wrist`、`palm` | 右腕、右掌中心标记各自的世界位置 |

任意一项上升即拒绝该端。组内单个骨骼的速度仍可能上升，请核对 `attempts` 中每版引擎的 `beforePerJoint` 和 `afterPerJoint`。这些采样值不能保证帧间连续、碰撞安全或动作更自然。

`receipt.json` 中 `entry` 和 `exit` 分别给出处理状态。`forced_peak` 表示仅恢复相邻键就会超出当前峰值，`forced_displacement` 表示必要的校正幅度已超限。`no_safe_curve` 或 `search_budget` 表示此次搜索没找到安全候选。`native_limit` 表示实测越界。`already_preserved` 表示原键已经相同。上下文或区间不足时跳过。没有一端通过则保留原场景，只有一端通过时整体状态为 `partial`。读回异常会报告失败并停止，不发布未验证的场景。

仅通过回读的修正才写入新目录中的 `Godot/Adjusted.tscn`。选择同目录的 `Patched.tscn` 回退到局部重做版本，选择 `Original.tscn` 回到母片。原生成主件、已交付工程和旧回执均保持原样。此步骤不产生新的 Motion 主件或编辑器授权。

## 13. 核对单片变速后的真实角色与足底

以下开发脚本以完成的原生成候选和来自该片的 `timeMap` 主件为输入。可选传入同源的回退主件与分段试镜任务号。试镜的输入顺序应为原生成候选、已采纳的变速片、可选回退片。重复 `--editor` 可在多个 Godot 版本中重新加载及播放同一批原生场景。

```powershell
& $python -I -B -X utf8 verify_motion_retime.py --source-root 'D:\Motion\studio' --source "jobs/$originalJob/01/motion.npz" --timed "jobs/$accepted/motion.npz" --reverted "jobs/$rejected/motion.npz" --audition $auditionJob --compare-height --editor $godot45 --editor $godot47 --output 'D:\Review\Timing'
```

使用可信的本机 Motion 任务和新建的独立输出目录。脚本检查原交付、SHA-256、时间曲线、固定键、重新采样的根与旋转及回退结果。隔离目录中生成原创角色、局部授权和两份原生动画，不重新推理。`Original.tscn` 为母片，`Patched.tscn` 为实际变速片的独立导入结果。回执 `receipt.json` 分开列出源运动轨、重新计算的辅助通道、原生 22 轨逐键变化窗和窗后各帧的位置及旋转差。关键帧窗口按左闭右开记录。连续 6 个相同姿势键只有 5 个实际静止间隔。

默认每次导入独立估算支撑高度。支撑样本分布改变时，整段根高度可能有细小差异。显式添加 `--compare-height` 后，脚本重新探测该角色，用相同映射、骨长比例和支撑算法复算两片。两次高度相差最多 1 毫米时可在测试副本对照母片基准，恢复到同一高度的根 Y 后重新读回。通过后另存 `Adjusted.tscn`，不更新任何原生导入。该选项只支持本例直立、单位比例、带位移且未启用脚锁或循环闭合的角色。原片本身可能穿地。应一起查看校正前后支撑高度、最低点及各帧漂移，保留原始两个场景。

脚本从蒙皮绑定与实际播放骨位姿计算左右脚壳每个顶点在世界坐标中的高度，同时记录站立参考值和相对 Y=0 的实测最低点。每个间隔跟踪前一帧最低顶点在下一帧的位置。两端最低点距地面均不超过 30 毫米且该顶点速度低于 0.15 米/秒时，计为该足低速近地。该判据只供这一单骨刚性脚壳测试使用，不能代替物理碰撞、支撑受力、帧间接触或其他网格验收。

复核时分别检查整段、申请窗口、实际改动跨度、急停阶段和各个静止区间。急停减速比例比较该段时长前后各 20% 的平均水平速度。静止区间报告完整姿势偏移、水平路程和低速近地间隔数。源片的骨骼筛查未必能发现目标角色的足底穿地。仅分享已审核的回执或演示工程，勿分享含授权和任务副本的 `stage`。

## 平地刚性脚底的独立复核工具

`refine_motion_sole.py` 是离线开发工具，不随 Motion Engine 安装。它不会改动导入设置、工程授权、原动画、高度校准或模型。它只在临时目录里生成与测试夹具相同的 Walker 角色，用经核对的 22 条数值轨道重建播放副本。输入不会被当成 Godot 工程、脚本或资源打开。当前不支持直接传入个人角色的场景文件。

### 从独立复现包运行

仓库目前没有打包命令。复现包由开发者从 `kimodo/` 复制 `refine_motion_sole.py`、`motion_sole.py`、`motion_sole.gd` 及三个 `test_motion_*.gd` 夹具脚本，并附上经核对的样本 `timing.json`。样本由 `make_sample` 从可信的 Walker 回放提取，尚无命令行入口。没有这样的复现包时，请勿按下文自行拼装。

解压到新目录，使用本地 Motion 安装目录的 `runtime/python.exe`，或装有 NumPy、SciPy 的 Python 3.10 以上环境。使用自己安装的 Godot 4.5.1 或 4.7.2。以下 PowerShell 示例中，`$Python` 和 `$Godot` 分别是这两个可执行文件的路径。输出目录必须尚不存在。

```powershell
& $Python -I -B -X utf8 .\refine_motion_sole.py --godot $Godot --sample .\timing.json --sha256 5f07ad225c8b8588210dca9a70dd7a4f7fd866198ad471d917c5401f1857f598 --start 0 --end 300 --reserve-eighths --output .\sole-review
```

* 追加 `--check-godot` 和第二个可执行文件路径可复查同一批已保存的场景。只有所有指定版本都通过，才写入新目录。开发工具使用随附的三个测试脚本生成角色、回放骨骼并读取刚性脚底。无需 GPU 和模型推理。
* 帧号从 0 开始，起点包含、终点排除。局部窗口首键必须留在原位，防止前一帧插值变化。会同时检查窗口内、跨边界和整片的峰值，以及窗外原键和采样。窗外已有的穿地不会被顺手修改。
* 默认根据整帧最低点求解。显式加 `--reserve-eighths` 才会按原动画每帧 8 等分时的实测下探尝试留出余量。1.25 倍下探是搜索启发式。两种方式都要在保存后独立检查全部整帧和每帧中间的 7 个时刻，不能加重已有的插值穿地。
* 加 `--require-clear-eighths` 后，只要窗口内任意一个采样仍穿地，工具就保留原片。未加此参数时，`reviewed` 表示整帧通过且未加重原有插值穿地，仍要查看 `versions[].adjusted.eighths`。不对未采样时刻作保证。
* 工具只在整帧求解，帧间插值仍可能留下亚毫米穿地。2.0 样片的整帧最低为 +0.1 毫米，八分之一帧采样中仍有 19 个低于地面，最低约 −0.55 毫米。因此要求 `--require-clear-eighths` 时，该样片保留原片、不发布修正。
* 退出码 0 会另存 `Original.tscn`、`Adjusted.tscn`、`Walker.tscn`、`project.godot` 和 `review.json`。打开场景后可在 AnimationPlayer 选择 RuyiMotion 对照。退出码 3 对应 `kept`，只写拒绝原因和验证记录。原生回读超出精度门或候选未通过复核时，同样按 `kept` 处理。样本摘要不符、角色校准异常或 Godot 运行失败会报错停止，退出码为 2。原始资源始终保持原样。

### 保护范围与测量精度

两条直接的髋、膝、踝链分别求解。每帧最多 11 个候选，使用前两帧的状态检查速度与速度变化。只允许改左右大腿、小腿和踝的旋转键。原有足部朝向、踝与趾水平路径、髋根、骨长、静止区间、其余轨道均受保护。单关节位置修正上限 60 毫米，旋转上限 15 度。每条腿单独约束膝弯范围与局部、世界角速度、膝踝趾线速度、最低材质点速度及其相邻差分峰值。额外检查网格顶点构成的全身高度变化、原有低速近地间隔、支撑水平偏移和源片接触标记。仅保护已有水平轨迹，不能消除原本的滑步。

每次会把原姿势重新写入 6 条腿部轨道，保存后重新回放。这份零修订对照不参与候选求解。测试角色的 300 帧样本在两版 Godot 浮点回读中，最大足向偏差约 0.000168 度，最大角速度变化量差约 0.009806 度/秒，最大线速度变化量差约 0.000187 米/秒。精度门只用于原生读回，位置 0.005 毫米、朝向 0.0003 度、角速度及其相邻差分 0.01 度/秒、线速度及其相邻差分 0.0003 米/秒。求解阶段不使用这些额外余量。结果中的 `control`、`prediction` 和 `adjusted` 分别对应零修订、数值预测与原生候选实测。实际放大程度要看同批的 `roundTripSampleDifferences`。

### 验证另一套角色的前提

独立的 `motion_sole.calibrate(...)` 和 `motion_sole.solve(calibration, start, end, reserve_eighths=True)` 可供其他明确准备的数值校准试验调用。先在可信项目的隔离副本验证真实蒙皮已激活，记录角色、动作、骨架、轨道与绑定姿势摘要。提取左右脚全部鞋底顶点并按逆绑定姿势变换到相应足骨局部坐标。每个顶点只能有一个权重为 1 的绑定，左右脚壳各需 4 至 4,096 个顶点。验证关节按直接父子链连接，检查鞋底之外没有更低的受影响部件。

输入为 30 fps、4 至 360 帧、米制、Y 轴向上、地面 Y=0。左右脚按左、右排序。四元数顺序为 XYZW，必须归一化。

| 参数 | 形状或含义 |
| --- | --- |
| `parent_rotations` | N × 2 × 4，每条腿大腿父节点的世界旋转 |
| `leg_rotations` | N × 2 × 3 × 4，大腿、小腿、踝的局部旋转 |
| `joints` | N × 2 × 4 × 3，髋、膝、踝、趾的世界位置 |
| `foot_vertices` | 左右两组 V × 3 的足骨局部顶点 |
| `source_contacts` | N × 2，左右脚原始接触标记，布尔值或整数 0、1 |
| `lowest_y`、`point_speed` | N × 2 的真实足底最低高度、(N−1) × 2 的同一最低顶点在下一帧的速度 |
| `top_y` | N 个真实网格最高点的高度 |
| `eighths` | (8 × (N−1) + 1) × 2 的引擎实测足底高度，开启插值余量时必填 |

纯函数只返回候选数值或抛出 `Rejected`。自定义采集器需自行核验来源、权重与绑定证明。输出尚未成为可交付资源。要在临时副本写入候选，重新采集相同证据，运行 `readback`、比对受保护轨道与窗外回放，并人工审片。多骨混权鞋、额外扭转链、变骨长、坡地、台阶、移动地面、人体软组织和未经校准的工程不在验证范围内。
