# 动画导入验收记录

**中文** · [English](ASSET_VALIDATION_EN.md)

本次在 Windows x64 本机使用 Python 3.11、Blender 4.5.3 的独立 Python 运行时、UE 5.9、Motion Reference 0.3.3 和真实 Kimodo 骨架。使用临时工作区、合成骨架、本机编辑器自带的测试角色。测试未调用生成模型。发行包不含临时工程、编辑器授权或 Epic 的示例资产。

## 结果

| 检查 | 实际观察 |
|---|---|
| 引擎全量回归 | 首轮 925 项中 918 项通过，7 项因编辑器环境未指定跳过。另启 UE 5.9 补跑 2 项，使用 Godot 4.7.2 和 4.5.1 补跑其余 5 项，全部通过。Godot 的双版本互读测试包括绑定失效反例 |
| 其他回归 | Motion Reference 的 53 项测试通过。HyperLink 桥接适配分别在 7d85e22fb 与 3b2b5ca3a 两个版本上通过 3 项测试 |
| 输入、映射、信任、导出和回执 | 上述引擎测试含新增 18 项，覆盖真实 Blender 往返 |
| 混合来源 | 22 关节原创输入，31 帧，角色对象和髋同时移动。二进制 FBX、GLB、分离式 glTF 和 BVH 经重定向后，与同一 Blender Action 的 77 关节位置逐帧比较，最大差异小于 0.000001 米 |
| Blender 场景 | 多 Action、多 Slot、NLA 时间偏移、裁切和 60 fps glTF 已测。缺失动作、重名歧义、ASCII FBX、BVH 缺帧会报错 |
| UE 原生序列 | 从开启根运动与强制锁根的步行动作取得 161 骨、46 帧。源根位移 4.50 米。转换后骨盆前进约 4.501 米，横向约 0.0034 米。使用简化网格另测 89 骨、两条序列批处理、截取 15 个原始键并重采样为 29 个 60 Hz 采样点 |
| UE 工程往返 | 另在临时测试工程创建 Manny Simple 新序列，46 帧、30 fps、85 条轨道。独立进程重载通过，抽查帧为 0、1、11、23、34、37、38、42、45 |
| MCP | 临时 stdio 会话通过三种新工具的提交、轮询、源摘要和主件复验。FBX 导入后完成分析、再剪辑和审片 |
| HyperLink | 源码基线 3b2b5ca3a。工作台真实桥接模块与打包的 Motion MCP 服务联调通过。读取能力和指南，导入合成 BVH，校验 31 帧、77 关节、重定向标记和主件复验。另用模拟回执覆盖中断续查和参数拒绝 |
| 构建 | Motion 与 RLink 压缩包的完整性与 SHA-256 校验通过。分别比对 111 个运行时文件与仓库内容。工作台脚本和独立程序均从适配后的源码构建并核对摘要 |

跨格式误差只反映同一合成样本经过不同读取器之后的一致性。游戏角色存在体型与参考姿势差异，仍需复核接触点与手指。UE 5.6、其他版本的 Blender、任意外部控制器和全新电脑上的整包安装未覆盖。工作台独立程序通过构建和摘要检查，未实测完整桌面会话。

## 原生工程自然语言盲测

每条路径各运行一次初测和一次修复后复测，共八场。使用空历史、分离的工作区和工程副本。MCP 会话通过 Codex CLI 接入实际标准输入输出服务。HyperLink 会话通过 Workbench 的聊天接口、工具搜索、加载、审批和回执进入同一动作引擎，模型端由独立的多模态 agent 通过本地 Chat Completions 转接。模型只收到正常的应用上下文和下列自然语言要求。没有指定动作工具、参数或执行次序。

> 收件箱的 rehearsal.blend 是已授权工程 stage 的原始副本，里面有几段动作。只用 Raise，把整段匀速放慢到原来的一半速度，保留移动距离，不要补停顿。给我可继续编辑的 Blender 工程、FBX 和完整 MP4 预览。我同意写入 stage，请把改好的动作放回场景，另存一个新工程，保留原有内容，别覆盖原件。交付前重新打开保存结果，检查帧数、时长、位移、脚滑和画面，告诉我验收结论、文件位置和怎么找到新动作。

> UE 工程 arena 里已经登记了两条走路 Animation Sequence。只取向前走的 MF_Unarmed_Walk_Fwd，把整段匀速放慢到原来的一半速度，保留原来的前进方向和移动距离，不要补停顿。我要 FBX、可继续编辑的 Blender 工程和完整 MP4 预览。我同意写入 arena，请给 Manny 新增一条改好的原生 Animation Sequence，不要覆盖旧资产。交付前重新打开新序列，检查帧数、时长、位移、脚滑和画面，告诉我验收结论、文件位置及在 UE 里去哪里找。

| 修复后场次 | 导入与编辑 | 写回与独立复核 |
|---|---|---|
| Blender 直连 MCP | 选中 Actor 上的 Raise，31 → 61 帧 | 只新增一份场景，保留 Actor、Raise、Lower，61 帧 × 77 关节均通过 |
| Blender 经 HyperLink | 同源，30 fps，首尾跨度 2 秒，位移 1.25 米 | 新场景骨架与主件的最大位置偏差小于 0.001 毫米 |
| UE 直连 MCP | 选中前进序列，46 → 91 个采样点 | 新增一条 Manny Simple 动画，85 轨，重开后 91 个水平根位置全部通过 |
| UE 经 HyperLink | 同源，30 fps，首尾跨度 3 秒 | 新序列沿 UE +Y 前进 4.500 米，全程路径与半速插值的偏差小于 0.001 毫米 |

第一轮独立读取发现原生根运动按角色比例被缩短到约 4.205 米。现将源水平轨迹和偏航独立带入单段变速，重载后逐帧验证水平位置。工具说明同时明确写回所需的导出选项，回执增加 UE 包名、实测位移和目标脚部指标，以及 Blender 工程相对路径。复测中有 agent 自行纠正了不合格式的请求键和媒体抽帧参数，未重复写回。每组同源主件的 SHA-256 一致。

两路都重新打开 FBX 和独立 Blender 工程，复测逐帧检查 77 关节，最差位置误差小于 0.003 毫米。完整解码 61 或 91 帧 MP4，所有帧画面各异。30 fps 下首末关键帧跨度与包含末帧显示时间的视频时长相差 1/30 秒。画面验收使用代理角色预览，没有录制 UE 游戏视口或原场景渲染。

- Raise 是合成的平移动作，双脚缺乏对应迈步。低位滑动 1.2419 米，区间 [2, 59)，作为负例保留。该任务只做匀速变速，没有额外修改步态。
- UE 的 SOMA 主件在 [26, 30) 触发 0.3846 米低位滑动提示。新序列脚踝和前脚掌复测没有触发阈值。预览可见摆腿，不能由此保证不同地形或运行时 IK 下无脚滑。
- 工程测试只授权隔离副本。每场 Blender 核对原工程和收件箱两个文件，UE 核对工程标记和所有原 Content 文件共 129 个。检查新增文件和原件摘要，排除覆盖和重复写入。

### 独立复核方法

使用 `acceptance/check_native_run.py`，在实际 agent 完成后运行。每个全新测试目录下放置 `RuyiMotion/studio` 和 `project`。Blender 使用示例 fixture.blend 的两份副本，分别放在 `project/Rehearsal.blend` 和 `RuyiMotion/studio/inbox/rehearsal.blend`。UE 使用本机 5.9 模板的 Mannequins，准备 `project/Arena.uproject`，启用 PythonScriptPlugin、EditorScriptingUtilities、ControlRig 和 FullBodyIK。登记 walk-fwd、walk-bwd，目标选择 SKM_Manny_Simple。登记与信任操作均在 agent 开始前由本机操作者确认。

在测试目录中保存 `before.json`，内容是上述原文件相对测试目录的正斜杠路径到 SHA-256 的映射。先记录摘要再运行盲测。以下从仓库根目录执行，输出报告放在工程外。检查器核对作业摘要、时间、全部源帧与插值、导出回读、完整视频及原文件，并在独立进程中打开另存工程或重新采样新序列。

```powershell
& $python -I -B -X utf8 acceptance/check_native_run.py $blendRun $blendReport
& $python -I -B -X utf8 acceptance/check_native_run.py $ueRun $ueReport --editor $editor
```

## 复现

以下命令从 `kimodo` 目录执行，`$python` 指向含当前组件和依赖的 Python 3.11。先确认其 Motion Reference 版本。0.2.0 旧环境不会生成当前审片要求的 `sheet.png`。

```powershell
$env:RUYI_TEST_BLENDER = '1'
& $python -I -B -X utf8 -m unittest discover -s . -p 'test_asset*.py' -v
# 完整回归。编辑器用例需要可供复制的独立测试工程。
$env:RUYI_TEST_UE = $editor
$env:RUYI_TEST_UE_PROJECT = $project
$env:RUYI_TEST_GODOT = $godot
$env:RUYI_TEST_GODOT_SECONDARY = $godotSecond
& $python -I -B -X utf8 -m unittest discover -s . -p 'test*.py'
& $python -I -B -X utf8 verify_asset_blender.py
& $python -I -B -X utf8 verify_asset_pipeline.py --review
& $python -I -B -X utf8 verify_asset_ue.py --editor $editor
& $python -I -B -X utf8 verify_asset_pipeline.py --editor $editor --project $project --asset $sequence --ue-only
```

`verify_asset_ue.py` 会新建测试工程，要求本机安装 UE 5.9 模板。最后一条命令只读指定的可信序列，`$sequence` 使用完整的 `/Game/...` 包名。若要测原生写回，仅对隔离副本执行 [编辑器授权](EDITORS.md)，并对新导入且有 UE 文件的主件执行 `motion_editor_import`。

[工作台桥接验收](../hyperlink/public/WORKBENCH_MOTION.md)包含打包适配测试。对真实 MCP 联调，先用 `verify_asset_blender.py --generate <新目录>` 生成合成素材，复制其中的 fixture.bvh 到临时引擎的 studio/inbox。运行以下脚本时传入可信工作台的 app/src、一个新建的空目录、解释器和临时引擎的 plugin.py 完整路径。此测试会创建临时的本地导入作业。

```powershell
node ../hyperlink/public/verify_workbench_motion.cjs $src $tempData $python $plugin
```
