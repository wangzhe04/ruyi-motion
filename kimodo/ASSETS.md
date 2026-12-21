# 复用现成动画和动捕

**中文** · [English](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/ASSETS_EN.md)

手里有角色动画时，可以直接读取骨架并生成一份可剪辑的 `motion.npz`。这条路径无需渲染视频、检测人体或加载生成模型。主动作使用 SOMA 77 骨架，每秒 30 帧，单位为米，Y 向上。输出写入独立任务目录。源工程保留。

## 给 Agent 的操作顺序

直接 MCP 先调用 `kimodo_info`。在如意工作台也可先用 `hyperlink` 的 `action=capabilities`。核对实际工具列表、`rlink.agent.routes`、`rlink.capabilities.assetImport`、工作目录和已登记的 UE 序列。按需用 `motion_guide` 读取三个主题。

| 主题 | 什么时候读 |
|---|---|
| `engine` | 选择复用、摆姿势、生成、视频复刻或剪辑。包括可调整的工具参数示例 |
| `assets` | 检查已有动画文件、选择动作、修正骨架映射和根运动 |
| `delivery` | 等待作业、核对主件与审片、处理失败和工程回读 |

例如可以直接说「检查 inbox 里的骑士 FBX，列出各个 Take。只导入 Walk，保留根位移，检查脚滑，给我审片和可编辑骨架。不要写游戏工程。」

| 手头的材料 | 第一步 | 后续 |
|---|---|---|
| 二进制 FBX、Blender Action 或 NLA、GLB、glTF、通用 BVH | `motion_asset_inspect` | `motion_asset_import`，详见 [Blender 与交换格式](ASSET_BLENDER.md) |
| UE Animation Sequence | 登记单条序列后 `motion_asset_ue`，或本地批量导出 | 返回 `sequence.ruyi.json` 及检查结果，交给 `motion_asset_import`。详见 [UE 读取](ASSET_UE.md) |
| 已采样的 `*.ruyi.json` | `motion_asset_inspect` | 自带骨架、帧率和单个动作，导入时无需重复选 Action |
| 原生 SOMA BVH、SMPL-X AMASS、G1 MuJoCo CSV | `kimodo_convert` | 优先保持原生骨架。G1 与人体分开处理 |
| Kimodo NPZ 主动作 | `motion_analyze` 或 `motion_audition` | 直接选片、编辑和导出 |
| 单人视频或 15 点 `motion.json` | `kimodo_review` 做预览，或按 `video` 主题用 `motion_follow` 从视频读数复刻 | 估计动作需要人工复核 |

## 从检查结果发起导入

1. 放入 `kimodo_info.root` 下的 `inbox`。工具参数使用相对路径，如 `{"source":"inbox/actor.fbx"}`。用 `motion_asset_inspect` 提交。每个异步工具返回 id，用 `kimodo_status` 携带该 id 和 `wait:15` 等待。工作台可按实际声明使用 `rlinkWait`。
2. 查看 `result.armatures[].rig`、`result.actions` 和 `warnings`。检查动作名、帧数、骨骼映射和比例。完整清单在 `asset.json`。检查成功只代表读出了资产，`ready` 只反映静止骨架可映射。
3. 对单一可用动作，可复用 `result.next.arguments` 并添加所需导出参数。有多个动作、多个骨架或映射待修正时，使用 `next.common`，明确选择和修正后再导入。场景求值只带 `scene=true` 与必要的 `armature`，删去动作与槽位。UE 采样的检查已经完成，直接使用其 `next`。检查结果带入的 `expectedSources` 可防止排队时文件被替换。
4. 读取导入回执中 `type=motion.clip`、`role=master`、`fidelity=retargeted` 的产物。查看 `edit.json` 的 `asset.meta` 与 `asset.rig`。审片用 `kimodo_review`，诊断用 `motion_analyze`，编辑用 `motion_keyframe.base` 或 `motion_compose`。需要模型补间可用 `kimodo_generate.pins`。
5. `blender=true` 增加完整骨架工程、FBX 和骨架说明。`unreal=true` 增加 UE 导入文件。两项默认关闭。写回项目时另按 [编辑器指南](EDITORS.md) 核对授权、工程版本和主件摘要。只有明确授权时才调用 `motion_editor_import`。

## 导出与验收

单独交付可编辑 Blender 工程和 FBX 时，给 `motion_compose` 传 `blender=true, unreal=false`。例如 31 帧的 30 fps 片段用 `clips[].speed=0.5` 匀速放慢，得到 61 帧。首末关键帧相距 2 秒，全片预览覆盖 61/30 秒。需要保留米制源位移时，导入就设 `scale=1, rootMotion="travel"`。

导出会清空 Blender 内存场景，分别重新打开 `full.blend` 和 `source.fbx`。在结果的 `exportReadback` 查看帧率、帧数、关节数、抽查帧数和每个文件的最大关节位置误差。最多均匀检查 121 帧，含首尾。回读只检查时间和各关节位置。轴向扭转、蒙皮和实际角色效果仍需在目标工程里复核。完整工程的回执角色为 `export`，审片中的简化工程为 `proxy`。

用 `motion_analyze` 检查修改后的主动作。脚滑同时看 `result.footSlide` 的贴地移动和支撑期漂移。区间 `framesExclusive` 从零计数，右端不含。接触分类可能漏掉快速滑动，`unknown` 表示缺少站立基线。未设置脚滑限制时，`suspected` 只提示复核，不自动改动作。

以下是 `motion_asset_import` 的选段示例。名称和帧号按检查结果更换。

```json
{
  "source": "inbox/actor.fbx",
  "armature": "Actor",
  "action": "Actor|Actor|Raise",
  "startFrame": 0,
  "endFrame": 31,
  "rootMotion": "travel",
  "blender": true
}
```

## 修正映射与比例

- `mapping` 以角色为键，值用检查结果中原始骨骼全名，保留命名空间。示例为 `{"hips":"mixamorig:Hips","leftlowerarm":"mixamorig:LeftForeArm","neck2":null}`。可选项用 null 关闭。缺骨、重复对应、父子关系冲突时先修正映射。只按形状推断时重点核实左右和朝向。
- 必需角色为 `hips`、`head`，以及 `left` / `right` 分别加上 `upperarm`、`lowerarm`、`hand`、`upperleg`、`lowerleg`、`foot`。躯干可补 `spine`、`spine2`、`chest`、`neck`、`neck2`，四肢可补 `shoulder`、`toes`。手指角色如 `leftindexproximal`，完整名单见 `mapping` 和 `unmapped`。
- `facing` 默认从静止姿态的左右髋或肩推断。可用 X、-X、Y、-Y 指定读取后右手系 Z 向上的正前方。导入时用静止姿态消除骨骼局部轴差异，对齐四肢方向，依据目标骨长重建。未知手指用放松手型。扭转辅助骨和控制器不会逐个保留。
- `scale` 对 UE 采样默认取 1，其他格式默认取目标与源腿长之比。要保留原始米制距离时填 1。首帧水平位置归零，`travel` 保留之后的平移，`inPlace` 去掉主动作全部水平位移，保留转向和起伏。若只想让 UE 导出原地播放，导入保留 travel，另用 `motion_compose.rootMotion` 设置 UE 导出。写回 Blender 的最终主件须启用 `blender=true`，写回 UE 须启用 `unreal=true`。两个目标都需要时可同时开启。结果的 `travel` 写明首尾相距多少米。原地走的素材会得到警告和脚下地面后退的速度，角色须由游戏或场景按这个速度移动；不要把它和会前进的片段拼接。
- 以所选片段最低脚底估算地面。纯腾空或有高差时用 `groundOffsetMetres` 在目标空间整体抬高或降低。接触由运动估计，不传递原工程事件。需要足锁时先诊断再单独修复。

## 文件和时间约定

输入上限 128 MiB，分离式 glTF 最多显式声明 16 个二进制缓冲区，计入同一上限。每个骨架最多 512 骨，采样片段最多 9600 帧、100 万个关节样本。读取器输出 1–240 fps。按片段内源帧裁切，从零开始，endFrame 不含在内。输出保留起点到末键间每个 30 Hz 采样点，需得到 3–3600 帧。导入 60 Hz 的 29 个连续键得到 15 帧。UE 的首次截取按原序列键，二次截取按已采样文件计。

`ruyi.asset.v1` 交换文件使用 UTF-8 JSON。`names` 为骨名数组，`parents` 为父索引，根为 -1。`rest` 是每个关节的静止变换，`frames` 的每一帧使用同样顺序。变换是绝对空间的 [x,y,z,qx,qy,qz,qw]，位置单位米，右手系 Z 向上，四元数为单位旋转。`fps` 为采样率。`meta` 记录来源和采样设置，`warnings` 为提示。来源只代表文件自述，可信性仍需核验原始材料。只接入可信工程，不分发未获许可的内容。
