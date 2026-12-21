# 从 Unreal Engine 读取 Animation Sequence

**中文** · [English](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/ASSET_UE_EN.md)

工程里已有走路、攻击等骨骼动画时，可以直接采样骨架，保留根运动和关节旋转。支持两种用法。经常复用同一个序列时，为它登记本地别名。要批量导出、离开 UE 工作站使用或保留特定版本时，在本机生成独立的 `*.ruyi.json`，再交给动作引擎检查与导入。

## 准备

使用与工程版本匹配的 UnrealEditor-Cmd.exe，以及可信、可以正常打开的编辑器工程。启用 Python Editor Script Plugin 和 Editor Scripting Utilities，保存工程设置。先关闭正在使用该工程的编辑器。以下 PowerShell 示例在引擎脚本目录运行，使用 Python 3.11 或更新版本。

```powershell
$editor = 'D:\Unreal\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe'
$project = 'D:\Demo\Demo.uproject'
$folder = '/Game/Characters/Mannequins/Anims/Unarmed/Walk'
python -I motion_asset_ue.py --editor $editor --project $project --list $folder
$walk = "$folder/MF_Unarmed_Walk_Fwd"
```

`--list` 递归列出该目录内的 Animation Sequence。使用返回的包名，如 `/Game/Animations/Walk`，不带 .uasset、对象后缀或类名前缀。单个裸 uasset、打包游戏内的已烘焙资产和外部插件挂载点无法直接读取。工程内需能加载原始序列及关联 Skeleton。第三人称模板的目录随版本而异。

## 登记一个序列

```powershell
python -I motion_asset_access.py grant-ue walk --editor $editor --project $project --asset $walk
python -I motion_asset_access.py list-ue
```

在工作台告诉 Agent 用别名 `walk` 检查源骨架，确认映射后导入。在登记时可以附上 `--mesh /Game/Characters/Mannequins/Meshes/SKM_Manny_Simple`，按同一 Skeleton 的具体角色比例采样。序列、网格、编辑器或工程文件更换后，需要先运行 `python -I motion_asset_access.py revoke-ue walk` 再重新登记。读取授权独立于写回工程的授权。

## 导出一次或批量导出

以下 `$inbox` 替换为 `kimodo_info` 返回的工作目录中的 inbox。使用新的文件名。批处理限 32 个序列，同名序列请分开导出。

```powershell
$inbox = 'D:\RuyiMotion\studio\inbox'
python -I motion_asset_ue.py --editor $editor --project $project --asset $walk --output "$inbox\walk.ruyi.json"
python -I motion_asset_ue.py --editor $editor --project $project --asset $walk --asset "$folder/MF_Unarmed_Walk_Bwd" --mesh /Game/Characters/Mannequins/Meshes/SKM_Manny_Simple --start-frame 2 --end-frame 17 --fps 60 --directory "$inbox\takes"
```

在 `motion_asset_inspect` 和 `motion_asset_import` 里使用 `{"source":"inbox/walk.ruyi.json"}`。导出文件包含动作数据，保留在有权使用这些素材的本地环境中。重复采样时使用原始 UE 资产，避免多次插值。

- `--start-frame` 从 0 计，`--end-frame` 不含该帧，均指原生动画关键帧。默认取整段，包括末尾采样点。UE 里 1.5 秒、30 fps 的片段有 45 个间隔，输出 46 个采样点。Rate Scale 是播放设置，文件保留原始时间轴，倍率记录在 meta。
- `--fps` 可设为 1 至 240。指定时，从所选首帧起按固定间隔让 UE 求值，止于不晚于所选最后一帧的采样点。上述批量例子假设原生 30 fps，选择 15 帧，在 60 fps 下得到 29 个采样点。最终 SOMA 动作由引擎统一到 30 fps。
- 每份文件最多 512 根骨骼、3 至 9600 个采样点、总计 100 万个关节样本、128 MiB。过长请裁切，过多辅助骨可选择共用原骨架的简化网格。网格与序列必须引用同一 Skeleton。
- UE 使用 [AnimPoseExtensions](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/AnimPoseExtensions?application_version=5.6) 读取绝对变换与参考姿态。读取器保留根轨道，包括启用 Force Root Lock 的序列。UE 厘米转换为米，Y 轴取反，四元数同步反射，得到右手系 Z 向上的关节数据。实际朝向由静止骨架判定，导入后请核对转身、脚底和位移。
- 对可求值的 Additive 序列，要求 UE 应用其配置的基础姿势。需要正确的基础动画及引用。只采集骨骼姿态，忽略独立缩放通道、曲线、表情、通知、声音、状态机和运行时 IK。负缩放或零缩放需先在源工程另存并烘焙。Montage、Blend Space、Control Rig 和 Sequencer 片段请先烘焙成独立 Animation Sequence。

## 保持原生根运动并写回

UE 采样默认保留米制距离。希望按源序列移动时，使用自动朝向、`scale=1` 和 `rootMotion=travel`。有独立根骨并启用根运动或根骨发生水平位移时，主件会另存 `ue_root_xy_yaw`，以 UE 的 X、Y 米数和偏航弧度记录相对首帧的轨迹。SOMA 的骨盆仍保留身体摆动。单片段裁切、匀速变速会同步裁切、插值并归零起点。多段拼接、循环、局部时间重映射或修改骨盆轨迹时，按编辑后的骨盆和目标比例推导运动，并在报告中提示。旧主件没有独立根轨，需要从采样文件重新导入。

轨迹按 UE 假人的方向保存（正前方是 +Y）。源骨架的静止姿态朝向其他方向时，根轨迹和身体一起转正，相差不到 1 度时保留原轴。手动设置 `facing` 会放弃这条轨迹，报告里有提示，写回时改用骨盆推算位移。

Manny、Quinn 等同骨架的序列还会存 `ue_pelvis_xyz`（骨盆相对静止位置的偏移，米）和 `ue_elbow_roll`（前臂相对上臂的滚转，弧度）。没有改动的主件写回同一骨架时，四肢、手指、头和骨盆的朝向与源序列一致，位置通常相差不到 1 厘米。两者随 `ue_root_xy_yaw` 一起裁切、变速和舍弃。手要停在场景里某处时，骨盆按主件推算，不用这条偏移。原地片段（根骨不动、骨盆也没有走开）的根轨全为零，写回后根骨保持不动。

`unreal=true` 时，`result.poseDifference` 列出写回源骨架后与源序列相差多少，最多抽查 24 帧。`bones` 是主要骨骼，`twistBones` 是按关节重新推算的扭转辅助骨；`maxDegrees`、`maxMetres` 是最大角度和距离，`degreesAt`、`metresAt` 是所在骨骼。主要骨骼超过 3 度或 2 厘米时另有警告。主件的脊柱只有三个可弯的关节，源片段的五节脊柱扭转很大时，中间几节可能差十几度，胸、肩和头仍在原位。需要逐骨一致时，请直接使用源序列。

工程自身记录过错误时，UE 会返回失败的退出码。读取结果完整时照常导入，并在 `warnings` 里说明，原因见工程的 `Saved/Logs`。

最终主件用 `unreal=true` 导出，检查 `result.ueRoot`。另需 FBX 和 Blender 时同时开启 `blender=true`。在已授权的独立工程上，先检查 revision 再按 [编辑器说明](EDITORS.md) 写回。查看 `package`、`reloaded` 与 `rootReadback`。其中 `distanceMetres` 是首末水平直线距离，`deltaXYMetres` 带方向。有独立轨迹时会比较每个时刻的水平位置，最大偏差超过 1 毫米则验收失败。失败后先确认工程中是否已生成资产，避免重复创建。

`nativeFeet` 基于重开的目标序列逐帧读取脚踝与前脚掌，使用与主件相同的低位滑动判定。帧号从 0 起，结束帧不含。零表示未触发阈值，空值表示站立基线不足。该项不能证明运行时地形、鞋底或 IK 表现。主件、代理预览与目标序列应分开报告。

## 边界与复测

命令行启动项目时可能加载插件及工程启动脚本，UE 也会更新日志和缓存。读取器本身不保存或修改 Content 资产。只对受信任的工程运行。失败时查看工程 Saved/Logs，核对编辑器版本、插件和资源路径。

源码中的 `python -I verify_asset_ue.py --editor $editor` 使用本机 UE 5.9 的 Templates and Feature Packs，在临时目录创建测试工程。覆盖目录筛选、完整骨架、锁根序列的根位移、指定简化网格、两段批处理、裁切、重采样、拒绝错误类型以及读前读后 Content 摘要校验。测试素材由本机编辑器提供，发行包不含 Epic 资产。
