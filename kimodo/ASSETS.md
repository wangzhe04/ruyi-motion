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
| 单人视频或 15 点 `motion.json` | `kimodo_review` 做预览，或按 `video` 主题用 `motion_follow` 照视频复刻 | 估计动作需要人工复核 |

## 从检查结果发起导入

1. 放入 `kimodo_info.root` 下的 `inbox`。工具参数使用相对路径，如 `{"source":"inbox/actor.fbx"}`。用 `motion_asset_inspect` 提交。每个异步工具返回 id，用 `kimodo_status` 携带该 id 和 `wait:15` 等待。工作台可按实际声明使用 `rlinkWait`。
2. 查看 `result.armatures[].rig`、`result.actions` 和 `warnings`。检查动作名、帧数、骨骼映射和比例。完整清单在 `asset.json`。检查成功只代表读出了资产。`ready` 表示骨架可映射，并且有一个站着的姿势可以量；不是时 `error` 写明怎么办。
3. 对单一可用动作，可复用 `result.next.arguments` 并添加所需导出参数。有多个动作、多个骨架或映射待修正时，使用 `next.common`，明确选择和修正后再导入。场景求值只带 `scene=true` 与必要的 `armature`，删去动作与槽位。UE 采样的检查已经完成，直接使用其 `next`。检查结果带入的 `expectedSources` 可防止排队时文件被替换。
4. 读取导入回执中 `type=motion.clip`、`role=master`、`fidelity=retargeted` 的产物。先看 `result.cameIn.text` 和 `warnings`，细节在 `edit.json` 的 `asset.meta` 与 `asset.rig`。审片用 `kimodo_review`，诊断用 `motion_analyze`，编辑用 `motion_keyframe.base` 或 `motion_compose`。需要模型补间可用 `kimodo_generate.pins`。
5. `blender=true` 增加完整骨架工程、FBX 和骨架说明。`unreal=true` 增加 UE 导入文件。`glb=true` 增加 `motion.glb`，见下文。三项默认关闭。写回项目时另按 [编辑器指南](EDITORS.md) 核对授权、工程版本和主件摘要。只有明确授权时才调用 `motion_editor_import`。

## 导入会修什么，会告诉你什么

别的程序的文件很少直接就是一个站得住的人。下面这些在文件里量出来，默认修好。做了什么写在 `result.asset.rig`，拿不准的写在 `warnings`。

| 文件里 | 引擎怎么做 | 写在哪 |
|---|---|---|
| 静止姿势的躯干弯曲，或胯和肩拧开 | 在文件中抽样找站姿。请检查该帧的头和手。`feetDegrees` 是两脚相对胯的朝向。找不到站姿时，用 `restSource` 指定同一骨架的站姿片段。确认原姿势正确时可用 `restPose=file` | `restPose` |
| 静止姿势的小腿倾斜或脚尖翘起 | 优先按站姿估计脚底倾角。用 `soles=source` 保留原倾角 | `restPose.soles` |
| 脊柱或脖子有一节和上下两节都拧反，或头转得过远 | 只在异常帧用相邻骨骼的转向修正 | `turnedBones` |
| 肘或膝往侧面弯，因为文件里上面那根骨头绕自己随便转 | 把上面那根转到关节按铰链弯。关节的位置都不动。手转得超过前臂能转的，就转回来 | `hinges` |
| 脚趾偶尔低于地面 | 蹲姿下脚掌平稳着地也算，滑行时忽略偶尔下沉的单帧。`standMetres` 只算地面上的停步，`levels` 单列较高的落脚点 | `soles` |
| 手或躯干穿地 | 调整手腕和手臂，必要时局部抬高身体。请检查触地帧 | `floorContact` |
| 换骨架后脚滑动 | 锁脚最多移 3 厘米。漂移不足 1 厘米时不锁，腿部跳动时减弱锁定。对比 `driftBeforeMetres` 和 `driftMetres`。滑冰或太空步用 `feet=source` 关闭锁脚 | `feet` |

引擎自己骨架的片段和 UE 人台的片段，肘、膝和脚都照原样：前者没有换骨架，后者通常要原样回到自己的骨架。人台的动作要留在别的角色上时，传 `"feet":"held"`。

`result.cameIn` 用事实说明进来的是什么，不看图也能判断：`seconds`、`people`、`does`（站、走、跑、坐或蹲、跪、弯腰、躺或爬、腾空，各在几秒）、`moves`（以开始时的身体为准，往前往左各几米，转了多少度，胯的高度）、`hands`（两只手最高到哪、在几秒）、`feetStand`（哪只脚从几秒到几秒站在哪）、`guessedBones` 和 `missing`（手指、脚趾）。`cameIn.text` 用几句话说同样的内容。先和你想要的对一对，再往下做。

`groundOffsetMetres` 非零时，`cameIn` 列出偏移量和交付动作的脚底最低高度 `lowestSoleMetres`。胯、手、脚的高度含偏移量。触地和动作分类仍以估计地面为准。

## 这是谁的作品

很多动捕要署名才能用。写一次，之后引擎一直带着：

```json
{
  "source": "inbox/walk.bvh",
  "credits": [{"author": "A. Walker", "title": "Walk 7", "license": "CC BY 4.0", "url": "https://example.org/walks"}]
}
```

也可以放在文件旁边，叫 `inbox/walk.bvh.credits.json`，内容是一个这样的对象，或一个列表。`inbox` 里任何文件、任何工具都认，影片也行。拟合取消或失败后，复用 `readings.npz` 会保留影片署名。glTF 的长版权声明或多行声明会原样保存在 `copyright` 中，文件名不会当作作品名。无法确定归属的署名单独保留。每个任务合并后最多 128 条、256 KiB。超限会报错。

从这里起，每次剪辑、循环、混合、多人场景和导出都有它：`result.credits` 和 `rlink.credits` 每件作品写一次，并写明改过什么；结果旁边、影片旁边、写进工程的资产旁边各有一份 `CREDITS.txt`；GLB 写在 `asset.copyright`。交出动作时请把这个文件一起交出。FBX、BVH 和 Blender 文件里没有写署名的地方，所以要把 `CREDITS.txt` 和它们放在一起；这样的文件再导回来时，署名要重新写一次。引擎只记下你告诉它的，不核对许可。没有署名时什么也不会多出来。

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

## GLB：交给 Godot、Unity 与 three.js

`motion.glb` 是 glTF 2.0 二进制文件，直接由引擎写出，不启动 Blender，900 帧约半秒。写完会按播放器的算法把关节重算一遍，与主件比对，最大误差写在 `result.glb.maxPositionErrorMetres`。

- 新动作：给 `motion_keyframe`、`motion_compose`、`motion_loop` 或 `motion_asset_import` 传 `"glb": true`。
- 已有主动作：`kimodo_convert` 传 `{"source":"jobs/<id>/motion.npz","to":"glb"}`，原样导出，不重算。`others` 可再列最多 7 个动作，各成一个角色，放在同一场景里。SMPL-X 22、SOMA 30 与 77、G1 34 都支持，最长 9600 帧。
- 一套动作放进一个文件：再加 `clipName` 和 `clips`，例如 `{"source":"jobs/<a>/motion.npz","to":"glb","clipName":"idle","clips":[{"source":"jobs/<b>/motion.npz","name":"walk"},{"source":"jobs/<c>/motion.npz","name":"jump"}]}`。同一个角色，每个动作各是一段有名字的动画，最多 24 段。这种文件只有角色，不带物体。
- 内容：完整骨架（SOMA 77 含全部手指）、一具由引擎自己生成的蒙皮素体、30 fps 动画、任务里的物体和静止的盒子。`motion_follow` 的结果还带每个镜头的摄影机。素体不是扫描人体，只用来看动作。主件旁有 `chains.json`（头发、披风、绳带的逐帧位置）时，也会作为骨骼和各自的蒙皮带上，每一节一根骨骼，挂在对应关节下。
- 坐标：米，Y 向上，人物朝 +Z，左手在 +X。绑定姿态是 T 姿态，关节没有自带的旋转，文件里的旋转就是主件的旋转。水平位移和整体朝向在落地的 `Root` 骨骼上，引擎可以直接拿来做根运动；高度变化和每步的摆动留在 `Hips`。带 `characterScale` 的任务按该角色的真实大小导出，与场景物体的尺寸一致。
- 循环动作的片段名以 `-loop` 结尾，Godot 导入时会自动设成循环。Godot 默认的动画优化会带来约 2 毫米误差，需要逐帧一致时在导入设置里关掉 Optimizer。

### 交到 Unity（没有实测过）

下面的步骤按文件格式和 Unity 的骨骼名写成，没有在 Unity 里跑过。第一次用时，请先拿一段短动作核对脚、手和根位移。

通过 glTFast 导入得到 Generic 动画，根节点选 `Root`。要套到自己的 Humanoid 角色，改用 `blender=true` 得到的 `source.fbx`：Rig 选 Humanoid，在 Configure 里按下表核对。命名里 `LeftLeg` 是大腿，`LeftShin` 才是小腿，自动映射容易认错。

| Unity Humanoid | 本引擎关节 |
|---|---|
| Hips、Spine、Chest、UpperChest | Hips、Spine1、Spine2、Chest |
| Neck、Head、Jaw、LeftEye | Neck1、Head、Jaw、LeftEye |
| LeftShoulder、LeftUpperArm、LeftLowerArm、LeftHand | LeftShoulder、LeftArm、LeftForeArm、LeftHand |
| LeftUpperLeg、LeftLowerLeg、LeftFoot、LeftToes | LeftLeg、LeftShin、LeftFoot、LeftToeBase |
| Left Index Proximal、Intermediate、Distal | LeftHandIndex2、LeftHandIndex3、LeftHandIndex4 |
| Left Thumb Proximal、Intermediate、Distal | LeftHandThumb1、LeftHandThumb2、LeftHandThumb3 |

右侧同理，中指、无名指、小指（`Little` 对应 `Pinky`）与食指相同。完整对照表写在 GLB 的 `extras.characters[].humanoid`：`unity` 的键是 `HumanTrait.BoneName` 的名字，`godot` 的键是 `SkeletonProfileHumanoid` 的名字。

已用 Blender 4.5、Godot 4.7、three.js 和本引擎的导入器打开核对过。没有在 Unity 和 Windows 3D 查看器里实测，交付时请在目标工程里检查脚、手和根位移。GLB 里是引擎自己的骨架和素体，不会自动套到你的角色上。要写进自己的角色，见 [EDITORS.md](EDITORS.md)：Godot 按形状识别骨骼，Unreal 只认与 Manny 或 Quinn 兼容的网格。开发者可运行 `verify_motion_glb.py motion.glb motion.npz` 用 Blender 复核。

## 直接播放：view.json

每个主动作旁会多一个 `view.json`（类型 `motion.view`，角色 `view`），格式为 `ruyi.motion.view.v1`。工作台用它直接播放，视角可以转动，不用等 Blender 渲染。里面有关节位置、脚的接触、物体、摄影机，以及关键姿势、警告、接缝、起跳落地等标记。单个文件不超过 8 MiB，太长时会隔帧取样，并在 `step` 与 `notes` 里写明。它写不出来时任务照常交付，只是没有这一项。

旧任务和 `inbox` 里的动作用 `kimodo_review` 传 `"viewOnly": true` 补做，不渲染影片，几秒完成。加上 `others` 可以把几个人放在一起看。

## 修正映射与比例

- `mapping` 以角色为键，值用检查结果中原始骨骼全名，保留命名空间。示例为 `{"hips":"mixamorig:Hips","leftlowerarm":"mixamorig:LeftForeArm","neck2":null}`。可选项用 null 关闭。缺骨、重复对应、父子关系冲突时先修正映射。只按形状推断时重点核实左右和朝向。
- 必需角色为 `hips`、`head`，以及 `left` / `right` 分别加上 `upperarm`、`lowerarm`、`hand`、`upperleg`、`lowerleg`、`foot`。躯干可补 `spine`、`spine2`、`chest`、`neck`、`neck2`，四肢可补 `shoulder`、`toes`。手指角色如 `leftindexproximal`，完整名单见 `mapping` 和 `unmapped`。
- `facing` 默认从静止姿态的左右髋或肩推断。可用 X、-X、Y、-Y 指定读取后右手系 Z 向上的正前方。导入时用静止姿态消除骨骼局部轴差异，对齐四肢方向，依据目标骨长重建。未知手指用放松手型。扭转辅助骨和控制器不会逐个保留。
- `scale` 对 UE 采样默认取 1，其他格式默认取目标与源腿长之比。要保留原始米制距离时填 1。首帧水平位置归零，`travel` 保留之后的平移，`inPlace` 去掉主动作全部水平位移，保留转向和起伏。若只想让 UE 导出原地播放，导入保留 travel，另用 `motion_compose.rootMotion` 设置 UE 导出。写回 Blender 的最终主件须启用 `blender=true`，写回 UE 须启用 `unreal=true`。两个目标都需要时可同时开启。结果的 `travel` 写明首尾相距多少米。原地走的素材会得到警告和脚下地面后退的速度，角色须由游戏或场景按这个速度移动；不要把它和会前进的片段拼接。
- 地面取所选片段里脚站着的最低处。纯腾空或有高差时用 `groundOffsetMetres` 在目标空间整体抬高或降低。接触由运动估计，不传递原工程事件。

## 文件和时间约定

输入上限 128 MiB，分离式 glTF 最多显式声明 16 个二进制缓冲区，计入同一上限。每个骨架最多 512 骨，采样片段最多 9600 帧、100 万个关节样本。读取器输出 1–240 fps。按片段内源帧裁切，从零开始，endFrame 不含在内。输出保留起点到末键间每个 30 Hz 采样点，需得到 3–3600 帧。导入 60 Hz 的 29 个连续键得到 15 帧。UE 的首次截取按原序列键，二次截取按已采样文件计。

`ruyi.asset.v1` 交换文件使用 UTF-8 JSON。`names` 为骨名数组，`parents` 为父索引，根为 -1。`rest` 是每个关节的静止变换，`frames` 的每一帧使用同样顺序。变换是绝对空间的 [x,y,z,qx,qy,qz,qw]，位置单位米，右手系 Z 向上，四元数为单位旋转。`fps` 为采样率。`meta` 记录来源和采样设置，`warnings` 为提示。来源只代表文件自述，可信性仍需核验原始材料。只接入可信工程，不分发未获许可的内容。
