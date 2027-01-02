# 如意 Motion Engine 2.5 动作制作

**中文** · [English](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/MOTION_2_EN.md)

保持原有 `ruyi.hyperlink.v1` 回执和请求键格式。新增能力通过 `kimodo_info.rlink.capabilities` 和工具参数表声明。旧任务缺失的数值、骨架精度和预览绑定应显示为未知。

## 已有动画与动捕

使用 [现成动画导入](ASSETS.md) 获取素材清单、动作参数和交付说明。由 `motion_asset_import` 得到的 30 fps 主件可直接用于下文的剪辑与审片。

用 `motion_find {"want":["弯腰从地上捡起杯子"],"count":3}` 查真人动作片段和指南示例。一次写一到四句中文或英文，每句一个动作。每句默认列出最多三种动作，可改为一到五种，同一动作的其他片段写在「另有」后面，另列最多两条 `motion_guide` 用法。可以写转多少度、往左还是往右、原地还是往前。≈ 表示不够肯定，请对照名字和说明再选。词对不上时，用 `motion_find {"all":"zh"}` 看全部真人动作的名字，按意思挑。查询不建任务。

把动作包放在引擎目录下的 `library/real-motions.zip`。没有动作包时仍可查指南。把返回的 `real/<id>` 填在动作 NPZ 的位置，例如 `motion_keyframe` 的 `base.source`。动作使用 SOMA 77 骨架，每秒 30 帧，手指不动。编辑和导出会保留署名和改动说明。

## 候选、审片与接缝

- `kimodo_generate` 传 `"samples":4, "review":true, "reviewCandidate":3` 可在生成后审第 3 份。省略索引仍审第 1 份。用 `kimodo_review` 单独读取其他候选、时段和帧率，源文件最好绑定 `expectedSources`。
- 各候选主动作和相应元数据记录发布编号 `candidate`、生成轮次 `batch`、轮内序号 `sample`（以上从 1 开始）、该轮 `seed` 以及运动指标 `metrics`。同轮种子相同，靠候选编号、样本位置及文件摘要区分。预览未生成或缺少匹配依据时不能推断审片完成。
- 生成主件与 `result.candidates[]` 带有 `profile`，可检索预测起止支撑 `startSupport`、`endSupport`（left、right、both、none、unknown）、水平路径长度 `horizontalPathMetres`、平均速度 `averageSpeedMetresPerSecond` 和转向角 `turnDegrees`。无法测量转向时为 null。
- 候选的 `generationFingerprint` 是 `meta.json` 中 `generationConfig` 的 SHA-256。数据按 JSON 键排序、无额外空白，用 UTF-8 编码。参与计算的字段有包版本、模型及锁定修订、实际设备、编码器、批次与样本位置、种子、分段帧数、扩散参数、几何约束摘要，以及局部修订时的源摘要与编辑参数。提示原文和文件路径不进入指纹。核对完整输入还需另行检查提示、来源回执和输入文件。相同配置不能证明结果逐位相同，仍以主件摘要确认身份。
- 每个新代理和视频预览记录 `sourceSha256`。对 NPZ 记录 `sourceStart`、`sourceEnd`、`sourceFps` 和 `frameAligned`。帧号从 0 开始且右端不包含。重采样时源范围包含参与插值的原帧。只有匹配主动作摘要、候选和帧范围且 `frameAligned=true` 时，才可将预览帧号加 `sourceStart` 映射到主动作。15 点预览无法校验手指和扭转。前 8 秒的自动预览无法证明更长片段均已检查。
- `kimodo_review` 可从最多 9600 帧的 NPZ 中提取一段最多 240 帧的预览。用秒指定 `start` 和 `seconds`，如 `"start":122.1,"seconds":0.4`。长源仅向渲染器传递所需窗口及插值邻帧，原件摘要和绝对帧号保持不变。
- `kimodo_review` 在 `review.mp4` 旁边写 `sheet.png`，作业回执把它列为 `preview` 角色的图片件。它是给看不了视频的 Agent 用的：从片中均匀取 12 格，格上印着源片帧号。帧号从 0 开始，按 30 帧每秒（`sourceFps`）计，长源仍用原始帧号。整张图宽不超过 1600 像素。`result.sheet` 列出 `frames`（各格的源帧号）、`width` 和 `height`。
- 整片同样用真实皮肤和物件画：左右两半是两个方向的同一帧，默认左半侧面、右半斜前。`sheet.png` 从片中均匀取 12 帧，每帧两格，格上印源帧号和视角名。机器人、没有关节旋转的文件，或传了 `rig` 时，用原来的 15 点人偶画。
- **带物件的动作看静帧。** 传 `views`（最多 6 个）或 `"problems":true`，作业不出整片，只在几十秒内画 `views.png`、`problems.png`，都列为 `preview` 图片件。人体是标准骨架的真实皮肤，左肢蓝、右肢橙；`obstacles` 按真实形状画，挡住身体时变透明；陷得太深的皮肤标红并画圈，只碰到表面的（6 毫米以内）标绿，在里面但检查放行的标紫，例如坐垫被压下去的一点。整片和它的 `sheet.png` 用同一套颜色和同一份检查结果；检查没能做时图例会写明 NOT CHECKED。每个视角一行，每帧一列，宽高都不超过 1600 像素。只接受带关节旋转的人体 NPZ，总数最多 36 格，2 个视角各 6 帧最清楚。
  - 视角：`front`（斜前）、`side`、`back`、`top`（俯视，地上黄色是门扫过的范围，上为 +Z，左为 +X）、`follow`（跟着朝向转）、`opening`（从外面看门洞或窗洞）、`inside`（从车里、屋里往外看）、`section`（侧剖，比骨盆中线近的物件切掉，看头与车顶、大腿与方向盘、背与椅背）、`left-hand`、`right-hand`、`left-foot`、`right-foot`、`head`（近景，手脚带前后各 12 帧的轨迹线）。
  - 也可以自己放相机：`{"target":"left-hand","yawDegrees":60,"pitchDegrees":20,"widthMetres":0.8}` 绕着部位看，或 `{"position":[2,1.6,1],"target":[0,1,0],"angleDegrees":45}`。`"cut":true` 切掉比目标近的物件，`"flat":true` 不要透视。
  - `frames` 写要看的源帧（最多 16 个），不写时取 6 帧：关键姿态够 6 个就从中取，不够就均匀取。`problems.png` 把检查器认为最糟的最多 12 处各拍一格，从看得清的方向，画圈，下面一句话说明。加 `"film":true` 同时出整片。
  - 场景来自同一作业：`motion_keyframe` 的 `obstacles` 和 `objects`，拼接和循环后写在 `objects.json` 里的也画。没有显卡时改用 CPU 画，每格约一秒。
- 传 `frames`（最多 16 个源帧号）可让图上只放这些帧，例如解算报告点名要看的帧。图上按时间排列，重复的合并。帧率不是 30 时，每个帧号取最近的一帧，格上印的是那一帧的真实帧号。帧号不在片内会被拒绝，错误里写明可用范围，如 `Frame 100 is not in the film. It shows frames 0 to 69.`。检查在 Blender 启动之前，不耗渲染时间。
- `view` 决定右半从哪里看，两半画的都是真实皮肤：`front` 是默认的四分之三正面。`side` 从侧面，`back` 从背后，`top` 从头顶往下，画面上方是身体面朝的方向。`follow` 随骨盆朝向转，保持与正面同样的角度，朝向取约 0.8 秒平滑，所以转身时跟着转，每一步不摆动。每种视角的取景都包住全身和手里拿的东西。左半自动换一个角度：右半是前、后、顶、跟随时，左半从侧面看；右半是 `side` 时，左半从正面看。`view` 对视频源无效，视频沿用自己的机位。
- 没有写实心形状的 `objects`，在图和影片里画成一根细杆（有 `points` 时）或一个小球。只有 15 点人偶画才用菱形标出原点。
- `peakPair`、`rotationPeakPair`、`contactPeakPair` 分别定位最大根位移、最大局部旋转和预测接触期间最大水平位移的相邻帧。无持续接触证据时最后一项为 null。帧号均对应原始主动作，在接缝或局部修订报告中仍可直接定位。
- `contactPairs` 统计至少一个足部通道持续接触的相邻帧对，`contactChannelPairs` 统计所有接触通道的帧对之和。31 帧四通道全部着地时，分别为 30 和 120。1.2.0 生成指标里的 `contactPairs` 曾按通道计数，应以新字段是否存在区分。足接触由模型或速度、高度估算，需要在角色和实际地面上复查。
- 旧编辑器包不支持 `editorVerifyOnly`。仅当该能力明确为真时可用 `verifyOnlyId` 恢复既有资产的回读，详见工程说明。

## 一次载入生成多条独立动作

确认 `kimodo_info.rlink.capabilities.promptBatch` 为 true 后，在 `kimodo_generate` 显式指定 `"promptBatch":{}` 即可复用同一次模型载入。以下示例生成 1 秒站立和 2 秒行走各一条。省略该选项时，`segments` 仍按原逻辑组成连续动作。

```json
{
  "device":"cpu", "seed":42, "steps":12,
  "segments":[
    {"text":"A person stands still.","seconds":1},
    {"text":"A person walks forward.","seconds":2}
  ],
  "promptBatch":{"maxSeconds":900},
  "quality":{"maxRootStepMetres":0.3}
}
```

- 一次指定 2 至 8 条非空英文提示，每条 1 至 10 秒，各用相同种子独立生成一份。可用 `review:true` 和 `reviewCandidate` 指定审片编号。可选 `quality` 对全部动作执行一次严格检查，任一未通过则整批不交付。此模式不支持补采、额外样本、生成过程中的姿态约束、局部重做或过渡设置。可为整组指定共同的 `biomechanics`、`scene` 和 `space` 生成后检查。不同提示的结果不互相排名。
- 同一作业只获取一次模型及对应设备租约，推理结束即释放，模型默认不常驻。`maxSeconds` 可选 1 至 3600 秒，默认 900 秒，包含排队时间。作业在进度检查点判断是否超时，模型载入或推理调用可能需等待返回。
- `rlink.promptBatch` 记录条数 `count`、按提示顺序排列的 `frames`、`modelLoads`、`reuses` 和 `maxSeconds`。主件按 `jobs/<id>/01/motion.npz`、`jobs/<id>/02/motion.npz` 顺序发布。各条的指纹额外绑定 `promptIndex` 和输出 NPZ 摘要。提示原文保存在本地 `request.json`，回执和该模式的 `meta.json` 不写入原文。

## 只补缺额的生成方式

`kimodo_generate` 默认沿用整批检查。若更看重合格数量，确认服务报告 `perCandidate=true` 后可传入下列请求。示例中的限值用于演示，需结合骨架、地面和动作调整。

```json
{
  "segments":[{"text":"Walk forward and stop.","seconds":3}],
  "samples":4, "seed":42,
  "quality":{
    "mode":"per_candidate", "targetAccepted":4, "attempts":3, "maxTotalSamples":8,
    "maxSeconds":180, "maxContactDriftMetres":0.03, "peakRotationDegrees":90,
    "groundMetres":0, "maxPenetrationMetres":0.01
  }
}
```

初轮按 `samples` 生成，首轮合格者全部保留。若只通过 3 个，下一轮仅生成 1 个。每轮递增种子。最多 4 轮，每轮最多 8 份，总采样不超过 32，目标合格数上限 8。`maxSeconds` 从第一轮采样开始计时，在轮次之间检查，不会中断正在运行的推理、加载和导出。每轮实际采样数记作 `batchSize`。按发布编号和主文件摘要引用候选，若需要复现某轮采样，使用那一轮的种子、样本数、轮内序号和相同推理环境。

- 达到目标为 `done`。预算用尽仍有部分合格为 `partial`，错误码 `motion.partial`，须由用户明确挑选。零份合格返回 `failed`。整批严格模式沿用全过才交付的约定。
- `rlink.quality` 包含 `acceptedCount`、`targetAccepted`、`totalSamples`、`accepted`、每轮指标和各候选的 `failedLimits`。只发布通过数值门槛的样本。未产出指定的审片编号时标明 `preview_unavailable`，不会替换为别的候选。
- 若已经导出完整主件，但随后自动审片失败，返回 `partial`、`motion.partial`。检查 `preview_unavailable` 的 `candidate` 与 `reason`。其中 `preview_failed` 表示该主件通过完整性核验但未能渲染，`candidate_not_accepted` 表示没有交付该编号。自动审片失败并不改变已测得的数值质量结果。可以明确选择已核验的主件并发起新的 `kimodo_review`。取消、主件变动和独立审片失败不会被当作部分交付。
- 连续接触由脚踝和脚趾四条通道分别判定。每个连续区间记录相对落点的最大偏移、路径总长、末帧净位移，再分别取各区间的最大值。腾空会断开区间。`maxContactDriftMetres` 检查最大偏移，`maxContactPathMetres` 检查累计移动，`maxContactStepMetres` 检查单步。缺少连续接触时返回 null，请求了相关门槛的样本将判为不合格。
- 只在提供世界 Y 坐标的 `groundMetres` 时测量 `maxPenetrationMetres`。此处检查足部关节点，尚未覆盖角色鞋底网格。根加速度以 m/s² 表示，峰值关节角速度以度/秒表示。局部改动仅评估变化窗口和前后各一帧。

### 如何阅读接触证据

`metrics.contactEvidence` 给出标签来源 `source` 以及证据范围。生成样本使用 `model_output`，局部修订的保留和重算通道标为 `mixed_patch`，诊断、合成和修复使用 `fk_velocity_height`。处理不同来源时，接触状态可能不同。修复前固定的接触证据另存于 `repair.contactEvidence`。

| `status` | 含义 |
| --- | --- |
| `unavailable` | 没有可用支撑通道或足部位置，覆盖率未知 |
| `no_support` | 检查区间内没有预测到支撑，无法凭此判断是否在滑步 |
| `sparse` | 有标签，但同一关节连续至少三帧的支撑窗口合计覆盖不足区间的 10%，或不足三帧 |
| `estimated` | 连续支撑覆盖达到以上门槛。仍然只代表预测，不能证明脚掌没有打滑 |

`supportedFrames` 是至少一个通道接触的帧数，`coverage` 为该帧数除以评估长度。`sustainedFrames` 是至少三帧的连续窗口的帧并集，`longestRunFrames` 为最长单通道支撑长度。10% 是本工具的覆盖筛选值，不代表模型置信度。缺失、无支撑或稀疏的证据均不计作通过接触类门槛。分析会保留已测量值，无法可靠判定达标时返回 `inconclusive`，明确超限仍报 `failed`。修复会跳过证据不足的足锁。腾空、舞蹈滑步和角色在移动平台上的表现需要结合画面及场景参考系人工复核。

## 生成的动作：脚站住、改一帧

模型画的脚会滑：在 20 条新生成的 4.5 秒片段上，两只脚的脚尖加起来平均滑 22 厘米。真人录像用同一把尺量也不是 0，走路约 11 厘米，站着约 7.5 厘米。下面两项针对这件事，只用于 SOMA 模型。

**脚站住（`feet`，默认 `held`）。** 每个结果写出以前过一遍，约 0.1 秒，不用模型：

- 脚踩实时，脚尖往停留点靠，骨盆可以降低。脚踝弯过 28 度时，脚跟可以抬起。短暂的转脚动作会保留。
- 脚趾、脚踝、膝和髋最多修正 3 厘米。每秒 30 帧时，逐帧检查每个关节。单帧位移的长度和相邻两次位移之差的长度各最多增加 5 毫米。超过限度就减小或放弃修正。
- 修正前后用同一组帧段量滑动。`stepFrames` 是站在高处的帧数，`stepHeights` 是估算的支撑面高度范围，单位米。落脚不确定时，滑动距离写为 `null`。请先看动作再比较。
- 每段稳脚时都保护钉住的部位和指定接触。`replaceRange` 窗口两端和窗口外的帧不做稳脚修正。替换动作本身可能重算两端的接触标记。局部身体替换、G1 和 SMPL-X 不做稳脚修正。
- **滑步或需要逐字节保留模型输出时，写 `"feet":"model"`。** `"postprocess":false` 时默认用它。短滑步可能被当作踩实。

`candidates[].feet` 写明做了什么：`slideMetres`、`slideBeforeMetres`、`seconds`（量了多长）、`beyondDegrees`（最拧的关节超出限度多少，脚踝也看左右拧）、`stands`、`givenBack`、`loweredMetres`、`heelDegrees` 和一句话 `note`。

**改一帧（`edit`）。** 把某一帧里的掌心、脚踝或骨盆放到新位置，前后各 24 帧重做：

```json
{
  "segments":[{"text":"A person stands and stirs a pot with the right hand.","seconds":4.5}],
  "edit":{"source":"jobs/0123456789abcdef0123456789abcdef/01/motion.npz", "frame":60, "joint":"right-hand", "position":[-0.25,1.35,0.45]},
  "expectedSources":{"jobs/0123456789abcdef0123456789abcdef/01/motion.npz":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}
}
```

- `joint` 是 `pelvis`、`left-hand`、`right-hand`、`left-foot` 或 `right-foot`，`position` 是世界坐标，单位米。`segments` 写一段：原片段的那句话和它的长度，超过 10 秒写 10。帧要离两头至少 15 帧。
- 引擎自己钉住两头，两只脚都站着时告诉模型脚在哪，做完再把脚站住。第一个结果不好（多滑 10 厘米、关节多超 5 度、往后仰、腿突然跳一下、没到位）时再做两个，取其中毛病最少的，每一个的数字在 `candidates[0].choice`。显存不够、后两个做不出来时，照样交付第一个，并写明。
- **以前的编辑。** `edit.earlier` 写明窗口内各个已有目标的偏差。偏差超过 2 厘米时，后续编辑保留实际位置。5 帧以内再改同一部位，以新目标为准。只有 `edit` 记录这些目标。片段开头和结尾各两帧保持原样，保留循环接缝处的速度。
- 窗口以外逐字节不变，手指保持原样。`candidates[0].edit` 写明离要求的位置多远、有没有告诉模型脚在哪以及原因。没到 2 厘米以内，或把以前放好的挪开了，检查 `effector_targets` 为 `failed`，作业仍会完成，`edit.fix` 写下一步：身体够不到，就换近一点的位置；身体够得到而模型没跟上，就换种子，或用 `motion_keyframe` 以这个片段为 `base` 直接摆好。
- 骨盆往旁边或往前移得很远时，身体可能短时间斜在脚外，数字查不出来，请看片。

4.5 秒里滑动超过 20 厘米（更长的按比例放宽）、关节超限 2 度以上、没到位的修改，会列在 `rlink.findings`。写了 `"feet":"model"` 时不列滑动。数字都在 `motion_rules.json` 的 `generated` 里。

## 先把关键姿态规划好，再动手

带道具、家具、车辆、对手，要换支撑，或者有强重音的动作，先列关键姿态，再生成或手 K。只给首尾两个姿态不够：同一段“上车”，只固定站姿和坐姿时，模型让小腿在车底板里平移了 97 到 114 帧；再固定“右脚先进、低头”和“臀部落座、左脚还在外面”两个姿态后，降到 5 到 14 帧。

`motion_plan` 只读，立即返回，不占任务。手写姿态要给帧号，`name` 可省。`support` 写当时由什么承重、在哪里，例如 `["left-foot@ground","right-foot@ground"]`。腾空时写 `[]`。两脚都给了世界坐标时，可根据平放在地面高度的脚推断承重。坐下等情况请明确写出 `pelvis@seat` 等支点。手扶或握住东西写在 `contacts`。

**工具如何读请求**

- 先看 `readAs`。工具会说明改读的字段（如 `lean` 读成 `leanDegrees`）、唯一匹配的点位简称（如 `seat` 读成 `chair-seat`）和略去的陌生字段。疑似动作要求会提示相近的字段。可选项的 null、空的手脚可省。同帧姿态能合则合，有冲突以后写的为准。
- 草稿略去 `glb`，出正式片再要。`expectedSources` 中未声明的路径或代替哈希值的单词会略去。要求绑定来源的工具仍须填实际 SHA-256，哈希不符就停止。用 `craft.effector` 时，打击写 `"types":["burst"]`，与搭档配合写 `"types":["multi"]`。
- `taskChecks.places` 可用 `left-foot`、`right-foot`，量踝关节下的脚底。检查超过片尾一帧会截短。`surfaceChecks` 用 `part` 检查身体与指定表面，或用 `solid` 检查物体底部与地面。左右手、脚或膝盖在地面时默认 `support:true`，其他表面不计入这项估算。
- 多人同在 `performers` 下，`lookAt` 用其中的人名。`ballistic` 只给新写的姿态。看整场的 `kimodo_review` 可在 `views` 里选 front、side、back、top、follow。需要单人的机位会改用 01 并说明。要选别人或绑定文件哈希，请直接给那个人的 `motion.npz`。
- `motion_compose` 超速时给出可粘贴的 `timeMap`，先尝试保留源帧、只挪一个输出帧且挪得最少。做不到时一起缩小时间偏移。两端帧固定，要改全长用 `clips[0].speed`。
- 再做关键帧动作时，`comparison` 对照上次通过检查的同类动作，比较 `keys.where` 共同采样帧中最大的三处位移和发现的问题数。交付前仍要核对动作意图。按普通硬表面限度允许的 0.5 至 2 厘米接触会写明，不影响通过。

```json
{"frames": 150, "types": ["interaction", "transition"], "poses": [
  {"frame": 0, "name": "车外站立", "support": ["left-foot@ground", "right-foot@ground"], "pelvis": [0.45, 0.99, 0.05]},
  {"frame": 45, "name": "右脚先进，低头", "support": ["left-foot@ground", "right-foot@car"], "pelvis": [0.12, 0.84, -0.02]},
  {"frame": 75, "name": "臀部落座", "support": ["pelvis@seat", "left-foot@ground", "right-foot@car"], "pelvis": [-0.34, 0.62, -0.08]},
  {"frame": 105, "name": "左脚收进来", "support": ["pelvis@seat", "left-foot@car", "right-foot@car"], "pelvis": [-0.5, 0.6, -0.08]}
]}
```

返回值里：

| 字段 | 用法 |
|---|---|
| `ready` | `false` 时先补 `gaps` 中 `must` 为真的姿态，再规划一次。`true` 只表示可以开始摆姿态，不表示好看 |
| `gaps` | 缺什么、在哪两个姿态之间、建议放在哪一帧。例如两个以上支撑同时改变、骨盆一次升高或下降超过 0.45 米、没有计划步子却移动超过 0.6 米、手从一个把手直接跳到另一个把手 |
| `method` | `text` 直接用短句生成；`keys` 手 K；`hybrid` 先手 K 关键姿态，再让模型补中间。没装模型或写了 `kits` 时总是 `keys` |
| `recipes` | 与 `action` 精确匹配的配方或示例的 ID、标题和参考帧数。未匹配时为空，按 `recipeHint` 查索引 |
| `poses`、`contacts` | 可以原样交给 `motion_keyframe`。姿态里可以直接写 `leftHand`、`spine` 等手 K 字段，规划时不检查，原样带回。`contacts` 是手停在同一物体上的时段，只传 `objects` 里有的物体 |
| `read` | 这次值得读的知识主题，最多三个，用 `motion_guide` 的 `topics` 取 |
| `accept` | 按动作类型合并后的验收要点 |

`types` 可以同时写多个：功能表达 `functional`、日常表演 `everyday`、高爆发 `burst`、移动 `locomotion`、循环 `loop`、交互 `interaction`、叠加 `additive`、过渡 `transition`、多角色 `multi`。高爆发必须有 `role` 为 `anticipation`、`peak`、`settle` 的姿态。

阈值是一个成年人的起步值，只用来提醒漏掉的姿态。角色更大、动作更夸张时，以镜头要求为准。

### 动作配方和知识主题

`motion_guide` 也是只读，立即返回：

- `{"actions":["index"]}` 返回分组索引 `available`。按动作和方向选 ID，例如 `{"actions":["lift-heavy-box-to-shelf"]}` 返回可修改的关键姿态、时长、前提、物体尺寸、常见错误和结束状态。每次只查前两项，任一项未匹配就附上索引。
- 索引里标题末尾的 `*` 表示可用该 ID 取完整示例，如 `{"example":"handshake-pass-cup"}`。配方和示例共用 ID 时，`actions` 优先返回配方。配方有 `example` 字段时用它的值取示例，否则直接改姿态。回复过长时按 `exampleRefs` 中的 ID 逐个取示例，按 `notAnsweredTopics` 补查主题。
- `{"topics":["contact","durations"]}` 返回知识主题，每次最多三个。不带参数时列出全部主题。`common-sense` 是人不用想就会做的事，`objects`、`body-facts`、`durations` 是常见尺寸、够得到的范围和动作时长。
- `{"contract":"motion_keyframe","fields":["poses.leftHand"]}` 查询左手的完整约定。`fields` 用点号指定子字段，省略列表下标和自取的名字。不写 `fields` 时查询整个工具。内容太长时先给概览或简表。`shorter` 列出的字段已精简，可再查子字段。

按场景改好位置、左右、时长和姿态，再用 `motion_plan` 检查。`action` 和 `motion_guide` 的 `actions` 都按配方或示例的 ID、完整标题或别名精确匹配，忽略首尾空白和大小写。只有匹配后才比对总时长，少于参考帧数的 60% 时提醒 `short_time`。配方和数字都是一个成年人的起步值，标着“自己的判断”的没有查到来源。

## 局部修改时锁定身体区域

在 `kimodo_generate.replaceRange` 中指定 `bodyPart` 和 `strength`。例如把角色的一秒钟换成右臂挥手，保留迈步、躯干、左臂和根运动。请将下例两处源路径和 `expectedSources` 中的示例摘要替换为已登记的完整骨骼主件路径和 SHA-256。文本段长度与修改窗匹配，短于 1 秒使用 1 秒上下文。

```json
{
  "segments":[{"text":"A person waves with the right hand.","seconds":1}],
  "replaceRange":{
    "source":"jobs/0123456789abcdef0123456789abcdef/01/motion.npz",
    "startFrame":15, "endFrame":45, "blendFrames":5,
    "bodyPart":"right-arm", "strength":0.8
  },
  "expectedSources":{
    "jobs/0123456789abcdef0123456789abcdef/01/motion.npz":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
  }
}
```

可选 `fullbody`（默认）、`upper-body`、`lower-body`（仅腿部）、`left-arm`、`right-arm`、`left-hand`、`right-hand`、`left-leg`、`right-leg`、`head`。除全身外，指定局部关节及其子树后在父骨骼坐标系中混合旋转，原根轨迹保持不变。手部从手腕开始，要改变手的位置应选择整条手臂。G1 没有可独立编辑的头部。`strength` 范围为 0.01 至 1，默认取 1。落盘后逐通道检查修改窗外数据，分区修改额外检查未选择的骨骼和根通道，成功时有 `unselected_unchanged` 回执。重算受影响的正向运动学和接触通道，不保证生成手势符合语义或不存在身体碰撞。

### 人形角色的双侧手臂混合

选择 `left-arm` 或 `right-arm` 时，人体骨架保留编辑窗内两端的原始键。设 `blendFrames` 为 B，至少要有 3 帧混合且编辑窗长不小于 2B + 2 帧，才会分别试验保留第二帧、倒数第二帧。保留相邻键可以维持相应端点的原始离散速度。候选曲线只改变指定的 B 帧混合区，中间段按原 `strength` 保留。此检查复用当前生成结果，无额外模型采样。

引擎在源骨架上逐边比较原混合与候选曲线。分别计算手臂子树的局部角速度、世界角速度、关节点线速度及手腕线速度，检查这四项的峰值及相邻帧速度向量差的峰值。任一峰值变大就放弃该候选。窗口太短或某一端没有合格曲线时，该端沿用原混合。两端可以独立回退。仅限手臂子树，G1、手腕起始的手部编辑和整身等其他模式沿用原策略。这项比较无法证明运动自然，也不能保证另一角色的臂长和姿势下速度相同。

新的人体手臂请求在候选 `meta.json` 的 `generationConfig.replaceRange` 中记录 `blendProfile="bounded-arm-v1"`，纳入 `generationFingerprint`。它标识使用的策略，即使某一端回退也会写入。旧回执仍可校验，原请求键重试会复用原作业。要用新策略生成新版本，请使用新的请求键。右臂原生回放与原片对照见 [编辑器验收指南第 11 节](EDITORS.md#11-右臂局部重做对照)。

## 从主骨架读取诊断报告

`motion_analyze` 是 CPU 工具，不加载生成模型，不修改输入文件。支持 Kimodo NPZ 中 3 到 9600 帧的源区间，默认 30 fps。给出实际 `sourceFps` 后按源速率计算。关节位置由根轨迹和局部旋转重新计算。脚部接触采用速度和高度估计，标签缺失与脚掌打滑需要结合画面确认。可选的 `loopMode` 检查首尾旋转、位移、接触和速度差。`travel` 允许水平位移，`inPlace` 将首尾水平位置偏差计入结果。可通过 `targets` 按源帧检查两掌心和脚踝的世界位置，Y 向上，单位米。区间起点不影响报告里的绝对源帧号。

```json
{
  "source":"inbox/walk.npz", "startFrame":0, "endFrame":60, "sourceFps":30,
  "limits":{"maxContactDriftMetres":0.03, "maxRootAcceleration":20},
  "loopMode":"travel", "groundMetres":0,
  "targets":[{"joint":"right-hand","frame":40,"position":[-0.3,1.3,0.8],"toleranceMetres":0.03}]
}
```

轮询 `kimodo_status` 后查看 `result`、`rlink.analysis` 或任务中的 `analysis.json`。作业完成只代表报告生成成功。报告的 `status` 分为 `measured`（未设置检查，也没有瞬移）、`inconclusive`（证据不足）、`passed` 和 `failed`。`issues` 含超限指标、范围或目标帧。无地面坐标不能请求穿地判定。`profile` 给出预测起止支撑脚、平均水平速度、水平路径长度与转向角，便于本地动作检索。

安装目录中也可以通过 CLI 使用完全相同的工具参数和检查。将一份 JSON 对象写至标准输入。命令行示例适用于 PowerShell，输出含作业 ID 后可按 ID 续查。

```powershell
& .\runtime\python.exe -I -X utf8 plugin.py cli motion_analyze --help
'{"source":"inbox/walk.npz","loopMode":"travel"}' | & .\runtime\python.exe -I -X utf8 plugin.py cli motion_analyze
'{"id":"0123456789abcdef0123456789abcdef","wait":5}' | & .\runtime\python.exe -I -X utf8 plugin.py cli kimodo_status
```

## 先复评已有动作，再决定是否生成

假设已有两份向前走的素材，希望挑出动作速度合适、手臂能通过走廊的片段。确认 `kimodo_info.rlink.capabilities.motionAudition` 为 true 后，可以一次提交以下 `motion_audition` 请求。请把空间、关节半径和偏好改为项目实际要求，用 `expectedSources` 绑定已有主件摘要。

```json
{
  "motions":["inbox/walk-a.npz","inbox/walk-b.npz"],
  "criteria":{"speedMin":0.4,"speedMax":1.6,"displacementMinMetres":0.5},
  "space":[{"joint":"body","mode":"inside","boxMin":[-0.6,-0.1,-0.6],
            "boxMax":[0.6,2.2,4.5],"radiusMetres":0.06}],
  "biomechanics":{"activity":"walk","style":"restrained",
    "limits":[{"metric":"trunkLean","kind":"soft","maxDegrees":15,"weight":2}]}
}
```

1. 先明确必须交付的时长、速度、净位移、目标接触时窗和场景位置。按实际脚底位置指定 `groundMetres`。用 `space` 的 `inside`、`avoid`、`reach` 描述容纳范围、障碍和可达性。需要真正碰到道具时再指定 `scene` 的 `contact`。双手间距可以用 `criteria.grip` 核对，握持角度和手指贴合仍需要审片。
2. 一次在 CPU 比较 1 至 12 份 NPZ，输出一个 `audition.json`。先读 `rlink.audition` 的 `eligibleCount`、`recommendedIndex` 和候选问题摘要。`index` 始终对应原输入顺序，从 1 开始。需要诊断时只对入围动作调用 `motion_analyze`。没有硬条件的结果仅供审阅，不据此认定已经满足动作要求。
3. 确实缺少可用素材时再采样。同一动作的变体使用 `samples`。先用一轮小预算，按实测失败原因决定是否增加预算、修改姿态、补充接触约束或局部重做。不同动作可考虑 `promptBatch`。画面审核只选入围主件和关键帧附近的片段。批准后再导出完整 Blender 和引擎资产。

下面的 `kimodo_generate` 示例以左肘动作幅度作为项目硬限制，躯干倾角作为风格提示。示例中的角度来自假设的表演要求，不能替代具体角色的活动范围或美术确认。`scene` 和 `space` 在生成时参与候选验收，不能直接引导扩散模型绕开障碍。若希望从一开始固定姿态，请另用 `pins` 或模型支持的原生约束。

```json
{
  "segments":[{"text":"Walk straight ahead with relaxed arm swings.","seconds":2}],
  "samples":3,
  "quality":{"mode":"per_candidate","targetAccepted":1,"attempts":1,"maxTotalSamples":3},
  "biomechanics":{"activity":"walk","style":"neutral","limits":[
    {"metric":"leftElbowFlexion","kind":"hard","maxDegrees":80},
    {"metric":"trunkLean","kind":"soft","maxDegrees":15}
  ]}
}
```

- 批次内优先保留满足要求的候选，`rlink.ranking` 在同提示内按偏好分由高到低列出发布编号。等分按原顺序排列。排名不改动主件编号、文件名或 `reviewCandidate`。每轮 `quality.attempts[].decisions` 保存简要评价，`failedLimits` 可含 `biomechanics`、`space` 或 `scene`。启用此类检查时，`quality` 允许只指定采样策略和预算。默认仍为整批严格验收。预算耗尽且零份合格时，不自动重复生成。
- 仅传 `biomechanics` 的风格或软偏好时，默认只采一批，释放模型后再用 CPU 打分，计入 `analysisMs`。不添加数值验收通过记录。被场景或空间约束拒绝的样本在 `decisions` 摘要中保留最多两条 `issues`，便于定位。
- `biomechanics` 检查局部重做时，范围为修改区间和前后各一帧。`scene` 与 `space` 仍遵循用户明确给出的完整输出帧坐标，超出主件时长的请求在生成前拒绝。任何硬条件缺乏证据均不能计作生成通过。分析与编辑仍交付实测结果，检查 `biomechanics_limits`、`scene_constraints` 和 `space_constraints` 后再决定是否使用。
- 生成前按角度的数学值域排除无解的硬限制。肘膝屈曲、摆角和躯干倾斜为 [0°,180°]，骨盆及肩带侧倾为 [−90°,90°]，扭转角及肩髋相对偏航为 [−180°,180°)，正半圈按 −180° 表示。这些值域只描述测量定义，不给角色套用通用关节极限。软偏好不触发这项拒绝。
- 生成前还会检查同一关节同时要求接触的两个固定点。若时窗重叠且点间距大于两项容差之和加 0.000000001 米，则直接说明冲突。只在时窗边界相接、两个容差球相切、不同关节分别接触时不触发。通过预检仍需复核实际生成结果。

## 先看动作意图，再比风格

确认 `kimodo_info.rlink.capabilities.motionIntent` 为 true 后，`motion_audition` 可显式请求一项 `intent`。例如项目需要角色快速跑入、在镜头末端停住，可以先筛查已有素材。这里的起始速度、末段速度和降速比例只用于演示，实际值应按镜头长度、场景比例和动作要求确定。

```json
{
  "motions":["inbox/run.npz","inbox/brake.npz","inbox/walk.npz"],
  "intent":"stop",
  "biomechanics":{"activity":"stop"},
  "criteria":{"startSpeedMin":1,"endSpeedMax":0.5,"brakingMinFraction":0.75}
}
```

`intent` 会读当前 CPU 复评已经重建的关节轨迹，不再调用模型。若同时指定 `biomechanics.activity`，该值可为 `general` 或与 `intent` 相同。舞蹈、特定表演或自定义动作可省略 `intent`，沿用原有比较方式。

| 意图 | 可解释线索与局限 |
| --- | --- |
| `idle` | 根部位移、转向、升降和换步都小。上半身仍可能在做手势 |
| `walk`、`run` | 按腿长归一的水平速度、双脚前后交替和节奏。原地踏步可能是游戏内原地循环，保留为弱线索。快速跑步时足部支撑常稀疏，不能据此推断长时间腾空 |
| `turn` | 水平面上髋部净转角与连续转动方向。转回原朝向会抵消净转角 |
| `stop` | 进入时有持续移动，随后减速且末段趋缓。单帧位置跳变或僵直滑行无法单独证明完成了制动表演 |
| `jump` | 根部和双脚同时升高，起跳前和落地后均有估计支撑。缺少落地片段会降低证据强度 |
| `slide` | 在髋部横轴方向移动，同时有较低的脚沿该方向移动。侧向换步也可能出现类似信号，无法判断道具、鞋底摩擦或滑步意图 |

每个候选的 `intent` 给出 `activity`、`status`、`score`、`signals` 和 `reasons`。分数为 0 至 100 的运动学偏好值，不能解释为识别概率。`supported` 表示多项线索一致（分数至少 70），`weak` 表示线索较弱（25 至 70，不含 70），`conflict` 表示与请求明显偏离（低于 25）。不足 11 帧、时长小于 0.35 秒、可追溯的 15 点估计、不支持的人体骨架或朝向不可靠时给出 `inconclusive` 和 null 分数。上述分段只服务于候选排序和审片提示。

先按技术验收状态分组，再依 `supported`、`weak`、`inconclusive`、`conflict` 排列。组内继续比较项目参考和原有偏好分，分数相同时再看意图分，最后按输入顺序。`eligibleCount` 只计技术可选候选，即使大于零，若全部可选候选都与意图冲突，`recommendedIndex` 也会为 null。`weak` 和 `inconclusive` 需要明确复核。所有状态都保留 `reviewRequired=true`。

以下 `criteria` 才会引入相应的数值硬门，可单独使用。`intent.signals` 便于阅读，浮点值最多保留六位小数。硬门按未舍入的 `metrics` 实测值判断，未能测量时返回 `missing_evidence`。

| 条件 | 口径 |
| --- | --- |
| `startSpeedMin`、`endSpeedMax` | 起始和末尾各 20% 时长内的根部水平平均速度，单位 m/s。中间 20% 的速度另见 `middleSpeedMetresPerSecond`。按实际时间分配跨窗采样间隔，少于 10 个间隔时速度分窗未知 |
| `brakingMinFraction` | 1 减去末速与首速之比，限制在 0 到 1。首速接近零时无法测量 |
| `apexMinMetres` | 根部最高 Y 坐标减去起止两端较高的 Y 坐标，单位米。`footLiftMetres` 还会报告双脚四个测点中最低点按同样口径的抬升 |
| `sidewaysMinFraction` | 逐帧将水平位移投影到当前髋部横轴，取有向和的绝对值除以总水平路径长度，范围 0 到 1。没有水平路径时未知 |
| `forwardMinFraction`、`forwardMaxFraction` | 可选范围为 −1 至 1。朝角色前方走取正，后退取负，纯侧移或前后抵消为 0。仅需允许某一方向时可只给一个边界 |
| `absTurnMinDegrees` | 展开髋部水平朝向后的净转角绝对值，单位度，左右均可。指定方向请使用 `turnMinDegrees` 或 `turnMaxDegrees`，按 Y 轴右手定则，+Z 转向 +X 为正 |

确认 `kimodo_info.rlink.capabilities.directionalTravel` 为 true 后，可给普通走路指定 `"criteria":{"forwardMinFraction":0.6}`，或给后退指定 `"criteria":{"forwardMaxFraction":-0.6}`。阈值由项目选择。每个采样帧取右髋减左髋的水平单位向量 (x,z)，前方为 (z,−x)。将到下一帧的水平根位移向前投影，求和后除以总水平路程，得到 `forwardFraction`。试镜请求 `intent` 时在 `signals` 提供该值，指定方向硬门时另在 `metrics` 提供实测值。省略方向硬门时，前进和后退均可作为走跑的运动证据。

腿长按静止骨架两侧髋膝踝链长取平均。总路程不足 0.1 腿长，或距起点的最大水平半径不足 0.05 腿长时，方向占比记为未知。游戏原地步态可仅检查步态线索和循环，不建议要求净前进。髋横轴的水平投影小于或等于自身长度的 10%、退化至 0.01 毫米以内，或单步朝向变化达到 90° 时，方向占比和有符号、无符号转角均缺乏可靠证据。

走跑的高置信提示还需要两脚在身体前后方向都有摆幅。在低脚持续接近自身最低高度、根部有移动的区间内，至少半数区间需要有一只低脚的相对移动抵消至少 30% 的根位移。腾空区间不计入分母。单腿反复摆动、整身平移与脚步方向不符、待机时显著抬腿，都会降低相应的偏好分。只有显式指定 `groundMetres` 时，才对全片双脚最低点始终离地或沉入地面超过 0.2 腿长的情况降低置信度。以上为选片提示，不增加硬性拒绝，也不修改原接触标签或足锁。

## 一次复评连续镜头的多个阶段

确认 `kimodo_info.rlink.capabilities.motionPhases` 为 true 后，可给 `motion_audition` 传 `phases`。下例按一条 282 帧镜头的接缝中点划分五段。请根据实际剪辑、角色比例和场景修改帧号与阈值，正式选片时用 `expectedSources` 绑定已有主件的 SHA-256。

```json
{
  "motions":["inbox/sequence.npz"],
  "groundMetres":0,
  "phases":[
    {"startFrame":0,"endFrame":56,"intent":"idle","criteria":{"speedMax":0.16,"stepsMax":0}},
    {"startFrame":56,"endFrame":107,"intent":"walk","criteria":{"speedMin":1,"forwardMinFraction":0.6,"stepsMin":2,"stepsMax":4}},
    {"startFrame":107,"endFrame":159,"intent":"run","criteria":{"speedMin":3,"forwardMinFraction":0.6}},
    {"startFrame":159,"endFrame":226,"intent":"stop","criteria":{"brakingMinFraction":0.7,"endSpeedMax":1}},
    {"startFrame":226,"endFrame":282,"intent":"turn","criteria":{"turnMaxDegrees":-75}}
  ]
}
```

每条候选只做一次正向运动学重建，全片和所有阶段复用同一套世界坐标。普通试镜仍可单独使用。分段输入遵循以下约定。

- 支持 2 至 8 段，按起始帧递增，各段可相邻或留空，不能重叠。每段至少 3 帧。候选数乘以段数最多为 24。全片 `intent` 与 `phases` 二选一。每段至少提供一项 `intent`、`gesture`、`criteria`、`limits`、`targets`、`scene` 或 `space`。
- 使用从 0 起算的 `[startFrame,endFrame)`。子窗口、目标帧和 `trajectoryXZ.points` 都是主件绝对帧号。子窗口省略起止时使用阶段边界，不能越界。路径坐标不平移、不旋转。接触速度估计仅使用该段内的采样，不借用下一段的动作。
- 每段可单独复核速度、步数、制动、转向、路径、双手握距、搬运物体和关节接触。`sourceFps`、`groundMetres`、`reference`、`biomechanics`、`loopMode` 和 `maxLoop*` 只在顶层指定。分段不会覆盖全片硬条件。跨接缝持续生效的场景或道具条件须放在顶层，分段之间的空白区间不会自动检查。
- 回执中 `phaseCount` 和 `phasesSha256` 绑定有序阶段配置。摘要将配置的数值编码为 `@` 加大端双精度 IEEE 754 的 16 位小写十六进制字符串，负零归正零。按键递归排序、保留数组顺序，使用无空格 JSON 做 UTF-8 SHA-256。每个候选的 `phases` 逐段保留从 1 起的 `index`、原帧窗、`status`、`checks`、实测 `metrics`、`issueCount`、前两项 `issues` 和所请求的 `intent`。问题中的 `phaseIndex` 和源帧号可用于局部重做。
- 硬条件按 `failed`、`inconclusive`、`passed`、`measured` 的优先级汇总。缺少整段或某一部分时该段为 `inconclusive`，不按缩短后的片段放行。无硬门的完整阶段仅为 `measured`。候选的 `checks.phases` 记录各段硬条件汇总。任一硬条件未通过或证据不足均不能入选。
- `phaseIntentStatus` 与 `phaseGestureStatus` 分别汇总已请求阶段中最弱的动作与手势线索，从强到弱依次为 `supported`、`weak`、`inconclusive`、`conflict`。任一线索冲突会阻止自动推荐，同时保留硬条件得出的 `eligible`。弱线索或证据不足时，即使有推荐编号也需人工审片。排序先看硬条件与两类线索中较弱的一项，再看参考可比性、综合分、最低阶段意图分，最后按输入顺序打破平手。只要求动作或手势线索时，仍可给审片建议，整次复评为 `inconclusive`。

### 分段手势与抬头

确认 `kimodo_info.rlink.capabilities.phaseGestures` 为 true 后，以下 `motion_audition` 示例先检查两次落脚，再比较末段的右手挥手。执行前仍需绑定来源摘要。

```json
{
  "motions": ["inbox/sequence.npz", "inbox/revision.npz"],
  "groundMetres": 0,
  "phases": [
    {"startFrame": 0, "endFrame": 60, "criteria": {"stepsMin": 2, "stepsMax": 2}},
    {"startFrame": 240, "endFrame": 300, "gesture": "wave", "hand": "right"}
  ]
}
```

手臂动作可选 `hand` 为 `left` 或 `right`，默认检查角色右手。抬头省略 `hand`。每段可同时指定 `intent` 和 `gesture`。从同一次正向运动学计算得到肩、髋、颈和手臂位置，使用随躯干转动的参考系，以同侧中立上臂与前臂的总长为单位。以下经验值用于筛选镜头，不代表人体极限。

- `wave` 要求连续抬手至少 0.38 秒、横摆跨度至少 0.24 个臂长，经过中值滤波后至少两次换向，每次有效行程至少 0.15 个臂长。分散的脉冲不能累加。具备中立手轴的骨架可计入转腕引起的横摆。
- `stop-hand` 要求抬起前臂或手轴，手腕前伸至少 0.32 个臂长，且有稳定停留。连续挥动的手不会同时作为静止示停证据。
- `point` 检查接近伸直的手臂，肩腕距离至少 0.9 个臂长，向前伸出至少 0.55 个臂长。`lower-hand` 检查首尾相对肩高的下降量至少 0.48 个臂长、过程连贯且末段较低并稳定。
- `look-up` 只检查有可靠头部朝向参考的 SOMA 骨架。中立双眼位置用于校准头部局部前向轴，同时要求头部相对躯干上仰至少 18°、相对世界水平面上仰至少 8°。缺少有效头部旋转或中立参考时返回未知。头部位置不能证明抬头。

示停、前伸、放手和抬头要求连续保持至少 4 帧、0.23 秒且覆盖阶段的 18%。手势至少需 8 帧，挥手与放手的采样时间跨度至少 0.45 秒，其余至少 0.32 秒。窗口不全、样本过少、15 点估计源、无可靠骨架参考时返回 `inconclusive`，`metrics` 为空。仅对侧满足时返回 `conflict/opposite_hand`。这些线索无法确认掌形、手指所指目标、视线、台词含义或情绪，应结合场景约束与预览复核。

回执中 `phases[i].gesture` 提供 `kind`、`hand`、`status`、`reason` 和 `metrics`。其中 `peakFrame` 是绝对源帧，优先定位匹配的保持区间，`holdFrames` 是连续帧数。头部提供 `peakPitchDegrees`。手臂提供腕相对肩的最高位置 `maxHeight`、最远前伸 `maxForward`、最大肩腕距离 `maxReach`、首尾下降量 `heightDrop`、横摆跨度 `lateralSpan` 和换向次数 `reversals`。`handUp` 是定位帧上随腕刚性旋转的中立腕至中指末端单位向量与躯干向上的点积，范围为 −1 至 1，缺少可靠手轴时为 null。

### 步数与支撑事件

落脚事件除了支撑标签，还要求同一只脚在此前一秒内离地超过 1 厘米，或水平移动超过 10 厘米。接缝或站稳时的短暂标签缺失不再计步，明显拖行仍会计入，便于发现滑步。

当 `kimodo_info.rlink.capabilities.stepEvents` 为 true 时，可在全片或阶段的 `criteria` 中使用 `stepsMin` 和 `stepsMax`，均为 0 至 9600 的整数。每侧以踝或趾任一测点支撑为准，连续至少 2 帧无支撑后连续至少 2 帧有支撑，计首个接触帧。开头已有的站立支撑不计，两脚同时落地计一次。该值估计新的落脚事件，区别于 `stepAlternations` 的领脚交替次数。跳跃落地、原地踏步也可能出现落脚事件。

`metrics.steps` 给出估计总数，`stepFrames` 列出前 12 个事件的绝对源帧，`stepSupportStatus` 给出支撑证据状态。少于 4 帧、15 点估计源、非人体骨架、支撑稀疏或缺失时，步数为 null，不能按零步放行。快速跑动的着地时间可能很短，若缺少稳定支撑，可优先用速度、方向及步态线索选片，另行复核准确落脚次数。

当 `kimodo_info.rlink.capabilities.phaseStepContext` 为 true，且已请求阶段步数时，完整阶段的 `metrics.stepContext` 为 `source_2off_2on_v1`。仅为核对支撑变化，可读取主件中阶段起点前两帧及终点后的第一个采样。首次支撑帧归入包含它的左闭右开窗口，相邻阶段只计一次。主件开头只有一帧离地后着地，或末帧刚着地而缺少下一帧时，相应阶段无法确认步数。全片计数保持原口径。旧回执没有此标记，仅在阶段内部验证完整的两帧离地与两帧支撑，边界事件可能缺失。

### 对白里只迈一步

检查 `kimodo_info.rlink.capabilities.singleStepIntent` 为 true 后，可单独设置某一段的 `intent` 为 `step`，并在同段明确设置 `stepsMin`、`stepsMax` 都为 1。全片的 `intent` 不接收 `step`。持续走路仍用 `walk`，其评估依赖领脚交替，无法可靠评估从双脚并排起步的一次迈步。下例还在全片限制一次落脚，避免其余台词期间多走几步。若只关心这一句，省略全片步数限制即可。

```json
{
  "motions": ["inbox/actor.npz"],
  "criteria": {"framesMin": 270, "framesMax": 270, "stepsMin": 1, "stepsMax": 1},
  "phases": [
    {"startFrame": 0, "endFrame": 45, "gesture": "stop-hand", "hand": "right"},
    {"startFrame": 45, "endFrame": 99, "intent": "step", "criteria": {"stepsMin": 1, "stepsMax": 1}},
    {"startFrame": 99, "endFrame": 144, "gesture": "lower-hand", "hand": "right"},
    {"startFrame": 144, "endFrame": 270, "gesture": "look-up"}
  ]
}
```

- `step` 检查近似平地上的单脚迈步，前进、后退和侧迈都可提供支持证据。若对白要求向前，另设 `forwardMinFraction`。方向根据髋部朝向计算。方向和步数仍由硬条件独立判定。
- `intent.signals` 增加 `stepFoot`（left 或 right）、`takeoffFrame`（首次离地）、`landingFrame`（重新支撑并计数的绝对帧）、`swingLiftMetres`（摆动侧较低测点高于两端较高基准的最大值）、`swingTravelMetres`（该脚踝趾中点起落间的水平距离）和 `stanceDriftMetres`（另一脚中点相对初始支撑的最大水平漂移）。距离以米计。不能确认完整单脚起落时这六项均为 null。旧 `footLiftMetres` 反映双脚同时抬离的幅度，故单步时它可接近零。
- 判为 `supported` 需见到起落前后双支撑、另一脚全程有支撑、摆动脚离地时的实际水平行程和同期骨盆跟随。双支撑需各不少于两帧和 0.08 秒。以该骨架平均腿长为单位，明确迈步至少移动 0.16，连续两帧抬高至少 0.012，支撑脚漂移最多 0.04。还要排除单帧大跳变。以上是选片线索，不能据此推断受力、平衡或表演效果。
- `intent.reasons` 给出一项理由。单步证据充分为 `single_step`，分值 90。动作轻微、接近原地、支撑不稳分别为 `subtle_step`、`in_place`、`stance_unsteady`，分值为 55、45、35。计数矛盾、双脚同时离地、明显滑动、与显式地面冲突为 `step_count`、`two_foot_takeoff`、`sliding_foot`、`ground_conflict`，分值 0。缺证据、支撑不清、起落不在同一完整窗口为 `missing_evidence`、`support_uncertain`、`step_window`，分值 null。分值用于排序，不代表概率。
- 跨段落脚可计在后段，但该段看不到完整起步时保留 `inconclusive`。明显不同高度的台阶、支撑稀疏和未知地面请人工核查。低抬脚在最高点短暂停顿也可能被速度和高度估计为支撑，导致同脚多计一次。
- 若实测多于一次，且前 12 个落脚事件里存在可疑的抬脚顶点，`apex_contact` 会替代 `step_count`，仍为冲突、0 分。查看原片与 `stepFrames` 再决定是否重做。该提示只比较同一只脚在本段内连续三段支撑，中间一段全程高于两端局部支撑基准至少 0.015 腿长，进入时上升、离开时下降，各两帧内的高度差均需大于 0.003 腿长。踩上小台阶后再次抬脚一般有相反的高度变化。仅凭低速和离地距离无法可靠区分这两类动作。原始 `steps`、`stepFrames`、硬条件、全片计数及原有 `walk` 均保持原义。

源码目录中用 Motion Python 运行 `python -I -B -X utf8 test_motion_step.py --apex-study` 可复现 210 组合成双抬脚试验。每组以 30 fps 在 SOMA 77 上用双腿 IK 做同侧的两次抬脚。7 种摆动时长为 9 至 40 帧，10 种高度为 1.5 至 16.5 厘米，落地停留 2、4 或 7 帧。原口径准确 75 组、少计 54 组、多计 81 组。仅在试验中假设舍去顶点疑点，分别为 156、54、0 组。这些数字反映固定骨架和脚轨迹下的敏感度，无法外推为真实动作识别准确率。轻缓抬脚未离开速度和高度阈值、或二次落脚只停一帧，都可能被漏计。实际工具不自动扣减步数。

### 六点足底检查

`kimodo_info.rlink.capabilities.footClearance` 为 true 时，`motion_analyze` 在 `analysis.metrics.footClearance` 另列双脚踝、趾根与趾端六个骨骼测点。原有四通道的 `maxPenetrationMetres`、接触估计和步数不会被替换。SOMA 77 实际有左右脚趾端，工具核对名称、索引、父子关系和静止骨长。SOMA 30、SMPL-X 22、G1 34、关节缺失、由简化姿态估算的源均无法给出六点证据。

在 `motion_audition` 中，可以单独要求全片或某一阶段的最大穿入量。显式提供 Y 轴向上的地面高度，单位为米。下例要求全片最多穿入 2 毫米，第二句迈步时六点都不得穿入。

```json
{
  "motions": ["inbox/actor.npz"],
  "groundMetres": 0,
  "criteria": {"maxSixPointPenetrationMetres": 0.002},
  "phases": [
    {"startFrame": 0, "endFrame": 45, "gesture": "stop-hand", "hand": "right"},
    {"startFrame": 45, "endFrame": 99, "intent": "step",
     "criteria": {"stepsMin": 1, "stepsMax": 1, "maxSixPointPenetrationMetres": 0}}
  ]
}
```

- 请求该条件才会在对应候选或阶段的 `metrics` 返回 `footClearance` 和 `maxSixPointPenetrationMetres`。阈值为 0 至 10 米，必须给定全片 `groundMetres`。六点缺失时 `status=unavailable`、`points=4`，仅表示保留原四通道口径。六点量测为 null，此条件为 `inconclusive`，不会用四点结果放行。
- `status=measured`、`points=6` 时，`minimumMetres` 是世界坐标最低 Y 值，`firstPeakFrame` 是首次达到该值的绝对源帧。即便没有穿入，仍返回最低点。相同帧的并列测点先左脚后右脚，依次为踝、趾根和趾端。`side` 为 `left` 或 `right`，`joint` 例如 `right-toe-end`。穿入深度为地面高度减最低 Y 后与 0 取最大值。单独分析未指定地面时，仍给出高度，深度为 null。
- 检查涵盖相邻帧端点及其位置的线性插值。游戏引擎的旋转插值、鞋底网格和重定向后的角色可能有不同最低点，仍需在目标角色上复查。
- 六点检查属于源骨架筛选，与目标角色的帧间回放分开验收。前者只回答源动作的骨骼测点是否穿地，后者要在目标引擎里按蒙皮鞋底和帧间插值复查。2.0 候选包的 8 条真实生成样片中，7 条的趾端在蹬地或落脚附近低于地面约 4 至 18 毫米，原四通道均未穿入。这是模型把脚趾弯得过深，源骨架整帧上已存在，按逐骨球面插值再加深 0 至 4 毫米。阈值设为 0 时，多数行走、奔跑和跳跃会判为不合格。请按项目镜头距离设定容差，例如 1 至 2 厘米，并在目标角色上复核。当前没有只修正趾端的自动修复。

## 原片等长局部变速与停驻

确认 `kimodo_info.rlink.capabilities.timeMap` 为 true 后，`motion_compose` 可在单条原片内调整节奏。默认关闭。适用于已经具备正确动作与接触、只需延长或缩短其中一段的镜头。下例对 130 帧动作的 `[10,120)` 做试算，输出 59 至 64 帧共用源片第 60.5 帧的插值姿态。执行时将示例文件名和摘要换成经过核验的主件与 SHA-256，并据项目填写地面高度。

```json
{
  "clips": [{"source": "inbox/gesture.npz", "sourceFps": 30}],
  "expectedSources": {"inbox/gesture.npz": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
  "expectedFrames": 130,
  "groundMetres": 0,
  "timeMap": {
    "startFrame": 10,
    "endFrame": 120,
    "keys": [
      {"frame": 55, "sourceFrame": 58},
      {"frame": 59, "sourceFrame": 60.5},
      {"frame": 64, "sourceFrame": 60.5},
      {"frame": 70, "sourceFrame": 62}
    ]
  },
  "blender": false,
  "unreal": false
}
```

- 输入须为单条完整的 30 fps 人形 NPZ，支持 SOMA 30、77 和 SMPL-X 22。必须绑定 `expectedSources` 并显式提供 `groundMetres`。不可混用裁切、拼接、循环、足锁、关节目标或其他修复。可另给 `scene`、`space` 和 `biomechanics` 做只读复核。已知来自 15 点估计的片段不参与。
- 所有帧号均为主件绝对帧，窗口左闭右开且至少 5 帧。`startFrame` 和 `endFrame−1` 自动固定为源片同帧。内部提供 1 至 16 个控制点，输出 `frame` 为递增整数，对应的 `sourceFrame` 可带小数，允许相邻点相同，禁止倒放。两类坐标都须位于固定端点之间。全片帧数不变，增加的时间在授权窗内消化。
- 内部切线采用 PCHIP 单调三次插值，两端速率为 1。逐段检查连续导数，允许 0 至 2 倍速，包含采样之间的极值。位移做线性插值，局部旋转沿最短弧插值。固定端点和窗外的 `root_positions`、`local_rot_mats` 逐帧保留。派生的平滑根轨迹和接触等由完整姿态重新计算。
- 试算前后从正向运动学重建支撑。守卫覆盖时间映射实际变化范围，前后各多检查最多两帧，包含边界速度与加速度。对照根步长、根加速度及水平分量、单帧关节角位移、接触步长、接触漂移、接触路程与穿地深度的峰值。任一峰值增量超过 `1e-6`，或原支撑投影出现丢帧或连续支撑消失，均会回退。支撑证据稀疏、停驻时缺少原有足部支撑、动画未发生实际改变时，不能签收为有效修改。

`rlink.settings.timeMap` 保留原映射。主件的 `sourceSha256` 绑定输入，`timeMap.before` 和 `timeMap.trial` 提供同一检查窗内的原动作与试算结果。`guardStartFrame` 和 `guardEndFrame` 表示检查窗，可以各越过授权窗一帧读取邻帧。`holdFrames` 是参与停驻的总帧数，`minRate`、`maxRate` 为曲线的速率极值，`maxShiftFrames` 是最大源帧偏移，`maxRootOffsetMetres` 是同一输出帧上根位置变化的三维距离峰值。即使发生回退，这些字段仍描述试算。

先检查 `outside_unchanged` 和 `time_map_guard`。仅在后者为 `passed` 且 `timeMap.status` 为 `applied` 时采用变速结果。`reverted` 交付原姿态，`regression` 通过 `regressions` 列出退化指标，`missing_evidence` 或 `no_change` 对应 `inconclusive`。已通过守卫也应复查原定时间窗、路径、互动目标、场景与手势。停驻会冻结整个人体，不能创造缺失的平衡过渡或呼吸细节。

`reverted` 时作业仍是完成状态，交出的是原片。结果顶层的 `warnings` 会写明没有变速、原因和下一步。`timeMap` 保持首尾帧不动，不能缩短整段。要让整段更快或更慢，改用 `motion_compose` 的 `speed`，见“整段变速与带着物件”一节。

### 只试算一次制动建议

当 `kimodo_info.rlink.capabilities.suggestTimeMap` 为 true，且已有一条动作正确、制动后仍有移动的候选时，可在 `motion_audition` 请求中显式加入 `suggestTimeMap`。以下示例授权在第 120 至 239 帧内考虑变速，根部同帧位移变化不得超过 0.35 米。此值仅为示例。道具、墙体或机位限制严格的镜头应按实际情况收紧，并将具体约束加入原试镜。

```json
{
  "motions": ["inbox/sequence.npz"],
  "expectedSources": {"inbox/sequence.npz": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
  "groundMetres": 0,
  "phases": [
    {"startFrame": 0, "endFrame": 60, "intent": "walk", "criteria": {"stepsMin": 2, "stepsMax": 2}},
    {"startFrame": 60, "endFrame": 120, "intent": "run"},
    {"startFrame": 120, "endFrame": 180, "intent": "stop"},
    {"startFrame": 180, "endFrame": 240, "intent": "turn", "criteria": {"turnMinDegrees": 65, "turnMaxDegrees": 105}},
    {"startFrame": 240, "endFrame": 300, "gesture": "wave", "hand": "right"}
  ],
  "suggestTimeMap": {"startFrame": 120, "endFrame": 240, "maxRootOffsetMetres": 0.35}
}
```

- 只检查 1 条完整 30 fps 人体动作和 1 个 `intent` 为 `stop` 的阶段。必须绑定全部来源摘要并提供地面。授权窗至多 240 帧，应完整包含制动阶段并为其后的恢复留出时间。偏移上限必须大于 0、至多 1 米。整片超过 600 帧时仍照常试镜，但不试算额外映射。
- 为节约计算，起始速度低于 0.6 米/秒、降速不足一半、末段速度低于 0.3 米/秒或制动证据已经充分时不试算。优先处理单一制动问题。若其他阶段已有冲突、目标缺失或另有硬条件未满足，先解决它们。制动阶段自身的 `endSpeedMax` 或 `brakingMinFraction` 未达标时可尝试修正。
- 只在制动阶段至少 30 帧，结束边界前 8 帧至后 3 帧附近出现唯一一次连续至少 3 帧的双脚支撑时考虑停驻。以落脚首个稳定区间的中点为参考，用 6 帧短停和不同的渐进变速曲线试算。最多评估 6 条映射，沿用原动作骨架数据，每条只重建一次试算姿态，不载入模型。原片中的动作、手臂和身体也会一起暂停。
- 只有局部守卫通过、根位移在授权内、制动证据升至 `supported`、分数提高至少 10 分、末段速度下降至少 20% 且降速比例不降低时，才做一次完整复评。复评保留所有原始硬条件、阶段和手势要求。任何条件冲突、证据不足或动作与手势等级变差都不给出映射。此处使用经验筛选值，不保证动作自然或物理稳定。

回执 `rlink.audition.timeMapSuggestion` 的 `sourceSha256`、`phaseIndex` 和 `authorization` 绑定原片、阶段与授权。`trialCount` 记录试算次数，`rechecked` 说明是否把原条件完整复评过。仅当 `status` 为 `proposed` 时才有可复现的 `timeMap`、`before`、`after` 和 `trialStatus`。建议只描述预测结果，原片的状态、推荐编号、文件内容都不改变。`reviewRequired` 始终为 true。

若为 `unavailable`，不要自动增加次数或放宽条件。`other_conflict` 表示先处理其他冲突，`constraints_unmet` 表示完整复评未通过，`guard_rejected` 表示局部指标退化或支撑证据不足，`offset_limit` 表示位移超限。只有得到明确建议后，才考虑在相同来源摘要和地面下单独调用一次 `motion_compose`。核实 `outside_unchanged` 与 `time_map_guard`，再对新主件按原条件复评并审片。不要将试算当作完成交付。

## 落座时把手放在腿上

在 `motion_keyframe` 里用 `layers.seatFit=true` 试算坐深，明确写下的手部目标保持不变。只要手腕调整时，单独用 `layers.lapFit`，可选 `left`、`right` 或 `both`。手部目标用世界坐标，掌心向下，保持指型，留出手腕角度供求解。检查最后一秒安静坐姿。

从规则 58 起，可以用 `"layers":{"seatFit":"linkedHands","lapFit":"both"}` 联动试算。此写法允许跟随坐姿微调自由手的位置。先检查 `keys.seatFit`，再读 `keys.lapFit` 的 `kept`、`seatKept` 和原因。托手不合格时可以只保留已复核的坐姿。若靠背接触受损，两层可能都被拒绝。需要重复这一试算时请重交完整输入。仅复制少数位置键会丢失下降过程和手臂过渡。

从规则 60 起，单独试算坐深也会复查已有靠背接触，检查整帧和半帧。若因靠背被拒绝，`solid` 仍指座板，`backSolid` 标明靠背，`beforeGapMetres`、`trialGapMetres` 对比同一时刻的距离。若坐稳后有至少连续六帧的末段靠近固定靠背，`backNear` 可给出需要查看的帧段。该提示依据上身蒙皮顶点，三角面可能在顶点之间切入靠背上沿。请先看侧面近景，浅坐和预备起身时不必后仰。

## 识别局部修复的试算结果

从规则 57 起，`keys.repairTrials` 按 `worstIndex`（从零开始）对应 `keys.interaction.worst`。它保留具体部位、帧号和 `trialState`。只把 `improved` 对应的改法当成整段试算有改善的建议，核对 `tried` 的起止值和单位，另开一次任务验证。`insufficient` 表示测完的改法未达到三分之一的改善。`regression` 表示有改法改善了局部却引入其他退化。`unverified` 表示还没有完整结论，不能据此判定无解。原任务不应用试算。

当 `way` 的姿势未完整试算时，`view="focus"` 的 `unverifiedWays` 会给出动作和位置。回执不提供该建议的 `write`。先查 `wayRequests` 的冲突字段和提示帧，再单独重试对应的伸手段落。

## 从架子上托起盒子

在完整的 `motion_keyframe` 中给出一个固定水平架面、一个刚性长方体和持续到末帧的 `held.palmPose`。可以给手掌下方接触、盒子支撑和终点分别写 `taskChecks`。从规则 56 起，`graspFit` 有四种托盒试算。原动作始终单独交付。试算可改接盒手的位置、指形和掌向，并补手部关键帧。

- 已写物件轨迹时选 `pickup` 保留物件关键帧。允许延后向上抬起时才选 `delayLift`，其水平轨迹和拿取点保持不变。
- 未写物件轨迹时，`draw` 允许补一段往外拉的运动。若允许挪动盒子的起始位置，可选 `restage`。不允许改变起点时请保留 `draw`。

用 `kimodo_status` 的 `view="focus"` 看试算原因和变化，再用 `view="edits"` 读 `alternatives.graspFit`。只有 `recommended=true` 才提供完整的 `candidate`，可将它作为新的 `motion_keyframe` 输入。核对 `before` 和 `after` 中的得分、警告和掌心支撑帧数。读 `edits` 看拿取前的改动，再读 `carry` 看拿取后实际盒心的最大偏移、帧号、末帧误差（毫米）和最大转角差（度）。手腕插值会使拿取后的盒心略有移动。

`transfer` 每四分之一帧检查几何中心能否落在实测支撑区内。拿稳前合并架面接触区和手掌接触点，拿稳后只用手掌。推荐前还会在 `exportTransfer` 复查写入文件的物件轨迹精度。检查不证明物体在重力和摩擦力下稳定。查看侧面及近手图确认拿取的节奏、手腕和手肘，再审片。

## 单手捏持

从规则 59 起，用 `graspFit="pinch"` 在完整动作上试调单手捏持。一个刚性物件从拿起持续绑定到末帧，不使用悬挂、调平或 `palmPose`。给出拿起时的 `fingers`，握持期间保持同一种指形。物件有多个盒形部件时，用 `taskChecks.touches.onSolid` 指定接触面所属的部件。

试算优先仅改指形。若没有物件路径和已有偏移，可以同时建议 `held.gripOffsetMetres`（最多 20 毫米）和 `held.gripApproach="pinch"`。接近时提前移腕，保留腕朝向。未指定肘向时可调整肘部。原稿保留，先读 `view="focus"` 的原因和最大位移，再查 `view="edits"` 的 `candidate` 和 `edits`。只有推荐稿才可作为新的完整请求提交。

每一握持帧都须在同一部件上找到相对的拇指和其他手指接触区，法向夹角至少 150°，采样容差 5 毫米，整手对该物件的采样点穿入至多 2 毫米。`before.thumbPairs` 和 `after.thumbPairs` 按与拇指对捏的手指列出帧数、两指末端骨点的最大间距（米）和帧号。不同手指的帧数可能重叠。只有小指对捏时，请查看提示帧的手部近景，确认张开幅度合适。几何接触不能证明受力或舒适程度。

## 复提交已核对的握持建议

从规则 61 起，同一工作区内，`kimodo_status` 的 `view="edits"` 可在 `alternatives.graspFit` 给出 `shortRequest`。它只在完整试算已通过、有修改、候选不依赖外部动作且使用当前规则时提供。精简的 `view="focus"` 有空间时也会在 `resubmit` 列出该请求。

先看改动和问题帧。接受整份建议时，直接将 `shortRequest` 这个对象原样交给 `motion_keyframe`。保留其中唯一的第 0 帧占位，解析时会换成完整的候选输入。新任务会重走校验和求解，原稿保留。可以另设等待时间、优先级和新任务的幂等键。改动作时请直接编辑完整的 `candidate`。换工作区、旧回执或文件缺失时也使用完整候选重测。

要先调用 `motion_plan` 时，留意 `planNeedsSupport`。有些手写姿势可以执行，但尚未声明承重部位。该提示给出首个字段、帧号和总数，`view="edits"` 还会列出全部相关帧。请在完整候选中按动作意图填写 `support`，再预检。不要将未指定承重改为腾空。

## 双手握距

`motion_audition` 支持 `"criteria":{"grip":{"distanceMetres":0.42,"toleranceMetres":0.03,"startFrame":12,"endFrame":48}}`，在右端不含的帧窗内检查两掌心间距。该例要求间距保持在 0.39 至 0.45 米。缺少任一掌心的可靠坐标或帧窗未完整覆盖时，握距结果为未知。

当 `kimodo_info.rlink.capabilities.gripSweep` 为 true 时，除采样帧外还会计算两掌心沿各自直线轨迹运动时的最近距离。这样可以检出前后两帧掌心间距合格、中间却相交的片段。`metrics.gripErrorMetres` 是最大绝对误差，`gripPeakFrame + gripPeakFraction` 给出峰值时刻，非零小数部分代表帧间峰值。掌心间距不代表手掌朝向、手指握持或物体实际受力。

## 实测角色是否沿路径到达指定位置

确认 `kimodo_info.rlink.capabilities.trajectoryXZ` 为 true 后，可在 `motion_audition` 的 `criteria.trajectoryXZ` 指定位置硬条件。下例要求在第 12、30、59 帧经过三个位置，并在这段时间内始终贴近按帧号插值得到的折线。角色可以沿任意方向移动。

```json
{
  "motions":["inbox/move-a.npz","inbox/move-b.npz"],
  "sourceFps":30,
  "criteria":{"trajectoryXZ":{
    "mode":"linear",
    "toleranceMetres":0.08,
    "points":[
      {"frame":12,"x":1.5,"z":-0.6},
      {"frame":30,"x":0.7,"z":-0.6},
      {"frame":59,"x":0.7,"z":-1.9}
    ]
  }}
}
```

- `points` 接受 1 至 64 个按源帧号严格递增的目标点，帧号可填 0 至 9599 的整数，实际范围取决于可读取的源片长度。`sourceFps` 声明源片帧率，定位时不重采样。X、Z 为 Y 向上的主件世界坐标，单位米，各取 −10000 至 10000。保留原始起点和坐标轴，不自动对齐、翻转、缩放或假定角色朝 +Z。若场景使用另一原点、方向或单位，请先将目标换算到主件坐标系。
- `keys` 只检查明确给出的帧。只想检查终点时可只给一个点。`linear` 依相邻点的帧号对 X、Z 分段线性插值，逐帧检查从首点到末点的闭区间，不外推。单点时两种模式等价。此项不检查 Y 高度、帧间曲线或角色各部位的通行空间，可另加 `space`、`scene` 或 `carriedBox`。
- 验收使用成片 NPZ 的 `root_positions`，即随原始局部旋转一起用于正向运动学（FK）的根平移。`kimodo_generate` 的 `constraints` 中，`type="root2d"` 条目用 `smooth_root_2d` 指定生成条件。NPZ 中保存的 `smooth_root_pos` 也是平滑轨迹。两者均不能证明成片的根节点已准确到位。脚步和重心摆动可能使实测位置偏离平滑目标，即使关键点准确，两点之间也可能绕行。
- `metrics.trajectoryErrorMetres` 是逐帧实测 XZ 与同帧目标的最大欧氏距离，`trajectoryPeakFrame` 为首个最大误差帧，`trajectoryMeasuredFrames` 是已检查的帧数。误差大于 `toleranceMetres`（允许 0 至 1000 米）时触发 `review_trajectory`，`issues[].frames` 给出峰帧的右开区间。容差为零要求数值严格相等，应考虑文件精度和表演需求。若目标超出片长，此项为 `inconclusive`，误差和峰帧为 null，计数为零，不对残缺路径判合格。

实测一条 60 帧 SOMA 走路样本时，取原始首尾坐标作目标，`keys` 误差为零。相同两点改用 `linear`，第 13 帧相对直线路径偏离约 10.38 厘米。把样本自带的平滑轨迹逐帧作为目标时，实际根平移与其最大差异约 8.68 厘米。示例用于说明不同验收口径，项目容差由具体镜头决定。

## 带道具通过狭窄空间

确认 `kimodo_info.rlink.capabilities.carriedBox` 为 true 后，`motion_audition` 的 `criteria.carriedBox` 可测量搬运道具经过障碍的情况。下例检查两掌心中点前方沿世界 +Z 偏移 0.3 米的箱子通过两侧门柱。角色本身的碰撞需另设 `space`。

```json
{
  "motions":["inbox/carry-a.npz","inbox/carry-b.npz"],
  "criteria":{"carriedBox":{
    "anchor":"both-hands",
    "sizeMetres":[1.18,0.28,0.36],
    "offsetMetres":[0,0,0.3],
    "startFrame":2,
    "endFrame":58,
    "obstacles":[
      {"boxMin":[-0.95,0,1.75],"boxMax":[-0.23,2.1,1.95]},
      {"boxMin":[0.73,0,1.75],"boxMax":[1.45,2.1,1.95]}
    ]
  }}
}
```

- `anchor` 可用 `left-hand`、`right-hand` 或 `both-hands`。道具中心为所选掌心或两掌心中点加世界坐标偏移。`sizeMetres` 为轴对齐盒的全尺寸，`offsetMetres` 和 `toleranceMetres` 默认为零。`obstacles` 接受 1 至 24 个静态轴对齐盒。时间窗使用源帧 `[startFrame,endFrame)`，省略时检查整片。
- 固定道具朝向，检查采样帧和相邻帧之间的直线平移轨迹。`metrics.carriedBoxPenetrationMetres` 超过容差会触发 `review_carried_box`，由 `carriedBoxPeakFrame + carriedBoxPeakFraction` 定位碰撞。`carriedBoxObstacle` 对应从 1 开始的障碍编号。掌心位置或时间窗证据不足时保留未知。可另设 `criteria.grip` 核对两掌心间距。此检查未模拟手指抓握、旋转道具或网格形状。

开发侧可用本轮经验证的 60 帧 SOMA 77 走路样本运行 `python verify_carried_box.py --editor <Godot> --source <NPZ> --output <新目录>`。脚本的路径和门柱断言针对该样本，换用其他动作后应按实际场景重设。

## 用项目已认可的同骨架动作辅助选片

确认 `kimodo_info.rlink.capabilities.referenceProfile` 为 true 后，可在 `motion_audition` 中传一份项目内已审过的 `reference`。这份 NPZ 独立于 1 至 12 份候选。参考与全部候选共用 `sourceFps`（默认 30）和地面高度。将示例的摘要替换成实际参考主件的 SHA-256。生产复评建议同时绑定所有候选的摘要。

```json
{
  "motions":["inbox/walk-a.npz","inbox/walk-b.npz"],
  "reference":"inbox/approved-walk.npz",
  "expectedSources":{"inbox/approved-walk.npz":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
  "sourceFps":30,
  "groundMetres":0,
  "criteria":{"speedMin":0.4,"speedMax":1.6},
  "biomechanics":{"activity":"walk","style":"neutral"}
}
```

- 参考路径须在已授权的本地工作区内，提交时和排队完成后各核验一次。参考不能同时作为候选，同一内容改名也会拒绝。回执的 `sources` 先列所有候选，最后列参考。复评仅计算特征和排序，不会生成动作、复制参考姿势、写回主件或触发另一次采样。
- 先检查 `audition_constraints` 和各候选的 `eligible`。参考不改变任何硬门的结果。同一验收状态内优先列出可比候选，然后按 `selectionScore` 降序排列，平分按原顺序。`score` 保留原风格分。两种分数齐全时，`selectionScore` 为原分的 65% 加参考相似度的 35%。仅有一种分数时沿用该分，两项都未知时为 null。没有指定参考时沿用原有回执和排序。
- `rlink.audition.reference` 给出参考身份、`status` 和 `angles`。一个关节一行，按下节的角度定义，`p05Degrees`、`p50Degrees`、`p95Degrees` 分别是第 5、50、95 百分位，`spanDegrees` 是前后两个百分位之间的连续跨度。扭转在连续角度上取分位后再折回，首值大于末值表示区间跨越 ±180°。缺证据的角度省略。不要把这种跨界区间直接写入单段关节限值。
- 每个候选的 `reference.components` 各项均为 0 至 100，越高越接近参考。`pose` 比较关节角度分布（24%），`dynamics` 比较活动范围和角速度（26%），`tempo` 比较时长、髋部参考系内按腿长归一的速度、转向和升降（22%）。`phase` 比较动作进程（20%），把时长归一到 49 个时点，各关节共用同一时间偏移，不循环补帧。`phaseOffsetFraction` 为候选相对参考的延迟占比，取值 −0.125 至 0.125，正值表示候选较晚。`support` 比较双脚支撑顺序和占比（8%），缺少持续支撑时返回 null 并按其余权重重新归一。
- 起点和世界朝向不参与姿态相似度。只比较相同的 SMPL-X 22 或 SOMA 30、77 骨架，检查关节顺序、拓扑和中立骨段比例。采用 Kimodo 标准骨架，无法证明重定向后角色的体型与原动作一致。已知来自 15 点估计、缺少关键测量、少于 6 帧或所有可测关节的分位跨度都小于 1° 时，风格参考给出 `inconclusive` 和 `reason`，不会把平移中的静止姿势当作高分动作。

Agent 应先确认角色、动作意图和场景任务一致，再读取少量相关关节分位数。例如某份已审核的走路样本，左肘屈曲第 5 至 95 百分位约为 22.3° 至 38.5°，肩带相对骨盆偏航约为 −9.6° 至 8.9°。可根据表演要求把这些观察转成下一轮的 `kind=soft` 偏好。分位数本来就略过两端的少数帧，不能自动推断解剖极限、关节硬门或剧情是否达标。需要接触、停止、转身或安全间距时仍应写明任务条件，最终审片确认。

## 复用已认可的姿势和接缝

确认 `kimodo_info.rlink.capabilities.pinTargets` 为 true 后，可在 `motion_audition` 的 `criteria.pinTargets` 指定一份已审过的 30 fps SOMA 77 主件，以及 1 至 16 组 `sourceFrame → targetFrame` 帧对。它是硬条件：逐组比较候选在 `targetFrame` 的姿势与主件在 `sourceFrame` 的姿势。适合检查修订片是否仍对得上原片的关键姿态，或拼接段的接缝方向和速度。该检查不生成、不改写任何动作。

```json
{
  "motions":["inbox/revise-a.npz","inbox/revise-b.npz"],
  "expectedSources":{"inbox/original.npz":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
  "criteria":{"pinTargets":{"source":"inbox/original.npz","keys":[
    {"type":"fullbody","sourceFrame":0,"targetFrame":0,"maxDistanceMetres":0.01,"maxRotationDegrees":1,
     "join":{"order":"source_then_target","maxVelocityGapMetresPerSecond":0.05,"maxAngularGapDegreesPerSecond":30}},
    {"type":"right-hand","sourceFrame":64,"targetFrame":64,"maxDistanceMetres":0.02}]}}
}
```

- 来源 NPZ 必须在 `expectedSources` 绑定 SHA-256，提交时和排队完成后各核验一次。来源可以同时是候选。不是候选时，它在回执 `sources` 中排在全部候选之后、`reference` 之前。已识别的估计姿态（`jobs/` 下的作业输出和 JSON 估计结果）不能作来源；复制到其他位置的估计结果无法自动识别，请勿用作来源。来源与候选都须为 30 fps，`sourceFps` 不是 30 时拒绝请求。
- `fullbody` 比较全部 77 个关节的世界坐标（取最大偏差）和局部旋转（取最大夹角），必须给 `maxRotationDegrees`。`left-hand`、`right-hand`、`left-foot`、`right-foot` 只比较对应掌心或踝的世界坐标，不能设角度。同一 `targetFrame` 只能有一组全身，或各不相同的手脚组。
- `join` 比较一个相邻帧间隔的线速度（全身另比父坐标系内的角速度）。`source_then_target` 表示主件在前、候选接在后：用主件 `sourceFrame-1 → sourceFrame` 对照候选 `targetFrame → targetFrame+1`。`target_then_source` 方向相反。方向相反但速率相同的接缝不会被判为通过。相邻帧落在片外时，该组为 `inconclusive`。
- 每组单独判定：`passed`、`failed` 或 `inconclusive`（附 `reason`：`outside_clip`、`missing_neighbour`、`missing_evidence`、`estimated_source`、`unsupported_rig`、`unsupported_rate`）。缺证据时量测全部为 null，不会放行。逐组结果在候选的 `metrics.pinTargets`。未通过的组产生 `metric=pinTargets` 的问题项：`pin` 为组序号（从 0 开始），`quantity` 为首个超限的量，`frames` 为候选上应复查的帧区间。证据不足的组 `frames` 为 null。
- `rlink.audition.pinTargets` 记录来源摘要、帧数和请求的帧对。回执发布前会按每组的数值和限值重新核对状态与资格。仅在整片使用，分段 `phases[].criteria` 不接受该条件。整体平移、手与道具的接触仍需用 `targets`、`criteria.grip` 或 `carriedBox` 另行约束。

## 关节角度、支撑时序与风格偏好

确认 `kimodo_info.rlink.capabilities.biomechanics` 为 true 后，传 `"biomechanics":{}` 即可启用测量。`motion_analyze`、`motion_compose`、`motion_loop` 的结果包含 `biomechanics.angles`，生成和编辑的主件带精简摘要。所有位置均为 Y 向上的主件世界坐标。角度单位为度，帧号从 0 开始，分析定位到源文件的绝对帧。

| metric | 测量方式 |
| --- | --- |
| `leftElbowFlexion`、`rightElbowFlexion`、`leftKneeFlexion`、`rightKneeFlexion` | 相邻两段骨向量之间的夹角。伸直为 0°，只反映弯曲幅度，不能从该值单独判断反向弯折 |
| `trunkLean` | 髋部中点至肩部中点的方向与世界向上轴的夹角 |
| `pelvisTilt`、`shoulderTilt` | 右侧关节到左侧关节的连线相对水平面的有符号仰角。左高为正 |
| `shoulderPelvisYaw` | 从髋连线到肩连线在水平面上的相对转角，绕世界 +Y 按右手定则计正。投影接近消失时为未知 |
| `lowerSpine`、`middleSpine`、`upperSpine`、`neck` 加后缀 `Swing` 或 `Twist` | 三段躯干和颈部独立测量，避免上下节反向扭转时总角度互相抵消 |
| `left` 或 `right` 加 `UpperArm`、`Forearm`、`Wrist`、`Thigh`、`Shin`、`Ankle`，再加 `Swing` 或 `Twist` | 如 `rightForearmTwist`。以中立骨架从该关节指向远端子关节的方向为轴，将局部旋转分解为摆动和绕轴扭转。腕部优先参考中指方向。左右轴朝向不同，正负号不能直接横向比较 |

- 局部旋转满足 `R = swing × twist`，摆动取无符号夹角，扭转在 `[-180°,180°)` 内。`minDegrees` 和 `maxDegrees` 保留有符号值。`spanDegrees` 先在每段连续有效信号上展开角度，再取最大跨度。179° 到 −179° 的相邻变化为 2°。硬限制直接比较有符号值，请避免用一段跨分界的最小最大值表示允许区间。
- `maxChangeDegreesPerFrame` 为最大相邻角度变化，`peakSpeedDegreesPerSecond` 为其乘采样率，`changePeakFrame` 和 `speedPeakFrame` 对应相邻帧的后一帧。`peakAccelerationDegreesPerSecondSquared` 用相邻两次变化之差衡量角加速度，`peakReversalDegrees` 取方向反转时两侧变化量中的较小值，再取全段峰值。缺帧时不跨缺口计算速度。
- SMPL-X 22 缺少腕部远端参考，G1 不使用人体角度定义。局部摆动接近 180° 时扭转轴分解可能不唯一。来自可追溯 15 点估计骨架的局部摆动与扭转保留未知，不能据此确认原始角色扭转。检查 `measuredFrames`、`reason` 与 null。`angles` 的基准来自当前骨架的中立姿态，重定向后要重新检查目标角色。
- `support` 的 `leftFraction`、`rightFraction`、`doubleFraction`、`airFraction` 分别统计独左、独右、双侧、未检测到支撑的帧占比。`runs` 最多列出前 48 个区间，`truncated` 提示是否省略其余区间。支撑根据脚踝和趾部速度、高度推算。无持续或仅稀疏证据时占比为 null。未检测到支撑不能直接证明腾空，跑跳和舞蹈也可能有预期的无支撑阶段。

### 怎样解读硬限制与偏好分

- `limits` 最多 24 项。每项必须明确 `kind` 为 `hard` 或 `soft`，至少指定 `minDegrees`、`maxDegrees`、`maxSpeedDegreesPerSecond`、`maxChangeDegreesPerFrame` 之一。同一指标可各有一项硬限制和一项软偏好。硬限制只按项目设定判定，缺失证据为 `inconclusive`，确定超限为 `failed`。没有硬条件时为 `measured`。`eligible` 表达本项硬门槛资格，其他场景或动作条件要分别检查。
- 软偏好只影响候选比较。`weight` 取 0.1 至 10。`score` 范围 0 至 100，按运动变化的平顺性、局部反转、表演意图和输入偏好扣分。显式偏好缺少可用证据时不提供分数。`deductions` 列出各部分扣分，`highlights` 最多列出 4 条。应在相同角色、意图和条件下比较。分数没有医学含义，最终表演效果由人工审片确认。
- `activity` 可选 `general`、`idle`、`walk`、`run`、`turn`、`stop`、`jump`、`slide`、`interaction`、`dance`。`style` 可选 `neutral`、`restrained`、`expressive`。慢走可用 `walk` 加速度条件。`slide`、`interaction` 不强加步态或触点，滑步通常不启用足锁。交互要明确手部目标、空间和道具关系。
- 评审走路时可以对照左右支撑交替、膝部屈伸、骨盆和肩带的相对转动。检查急停时关注末段速度、支撑转换及转身是否发生在合理位置。检查伸手动作时关注接近目标、接触、保持和离开四个阶段。表演性转身、故意滑动或跳跃需要结合意图判断。在原地循环、跑步机或移动平台上，应先确认测量所用的世界坐标。

### 有界局部关节修正

在 `motion_compose` 或 `motion_loop` 传入至少一项显式硬限制，再设置 `"repairBiomechanics":true`。对已有动作修正用以下请求即可，无需模型推理。

```json
{
  "clips":[{"source":"inbox/walk.npz"}],
  "biomechanics":{"activity":"walk","limits":[
    {"metric":"leftElbowFlexion","kind":"hard","maxDegrees":42}
  ]},
  "repairBiomechanics":true,"blender":false,"unreal":false
}
```

修正仅尝试四肢局部摆动、扭转、屈伸和超过速度限制的单帧反向突变。没有唯一局部解的全局角度以及脊柱、颈部只诊断。原有连续运动不会仅因角速度较高而被整体减速。保留根轨迹、循环首尾各两帧、明确的手脚目标及其衰减区间、已知腿部支撑、场景接触窗口及其过渡帧和空间约束帧。单关节修正最多 5°，任一关节点的世界位移最多 8 厘米。算法会逐帧复核硬条件、地面和位移限制，必要时缩小改动或回退。

检查 `biomechanics.repair` 的 `violationsBefore` 和 `violationsAfter`。二者按每个硬边界、每个越界采样分别计数。`affectedFrames` 统计实际修改的帧数。`status=applied` 仅表示存在实测改善。最终资格仍取决于 `biomechanics.status` 与其他约束。应用前可对新主件重新运行 `motion_analyze` 确认峰值和残差。

## 按动作类型审片

确认 `kimodo_info.rlink.capabilities.motionCraft` 为 true 后，可在 `motion_analyze`、`motion_compose`、`motion_loop` 和 `motion_audition` 中传 `craft`。它像动画师一样按动作类型挑毛病：指出哪几帧、测到什么、为什么难看、可以先试什么。不传 `craft` 时，所有结果与原来逐字节相同。

```json
{
  "source":"jobs/0123456789abcdef0123456789abcdef/01/motion.npz",
  "groundMetres":0,
  "craft":{"types":["burst","transition"],"cueFrame":0,"impactFrame":34,"approved":"inbox/approved-punch.npz"}
}
```

一条动作有几种属性就写几种类型，检查项会合并，不必硬归一类。所有类型都先做一遍通用检查。类型名与动作规划使用的名字一致。

全部选项只在 `motion_analyze` 的参数说明里列出。`motion_compose`、`motion_loop`、`motion_audition` 和 `phases[].craft` 接受同样的对象，参数说明里只写类型名，以免每轮对话都带四份说明。四个工具的校验规则和报错文字完全相同。

**`burst` 和 `functional` 只给真正符合的动作用：**

- `burst` 只用于真正的打击、投掷或踢腿。走路、坐下、开门、下蹲都不是，速度快也不算。
- `functional` 只用于回应某个提示或传递某个信号的动作，例如受击反应、招手、示意。最好同时给出 `cueFrame`。
- 写错类型会得到一堆没用的提示。实测把 46 段普通动作全部写成 `burst`，44 段被提示。全部写成 `functional`，19 段被提示。
- 声明了 `burst` 却找不到明显的打击时，只给一条 `no_accent`，建议去掉 `burst` 或指明发力部位和击中帧，不再逐条挑蓄力、传递和卸力。那 44 段里有 14 段属于这种情况。动作里确实有一下很快的手脚移动时仍会按打击检查，所以不能靠它替你判断类型。

| 类型 `types` | 验收重点 | 现在能测什么 | 仍要用眼看 |
| --- | --- | --- | --- |
| 全部类型 | 有没有机器味，重量对不对 | 所有关节同起同停、匀速手脚、直线手路、双臂镜像、整身冻结、单帧跳变、关节猛然打直、手指平板。质心是否落在脚外、冲出去后有没有跟步、腾空是否符合重力、起跳蓄力、落地缓冲、双脚悬空 | 表情、视线、节奏感，目标角色上的变形 |
| `functional` 功能表达 | 可读性、准确性、反馈速度 | 从 `cueFrame` 到第一个看得出的动作、到关键姿态各用多久。关键姿态停多久，与起始姿势差多少 | 意思对不对，游戏镜头距离下能否一眼看懂 |
| `everyday` 日常表演 | 自然度、细微变化、耐看 | 是否几乎不动、是否抖动、重心有没有移动、双臂是否对称、同一小段是否反复出现 | 动机、呼吸、性格。连放十遍看哪里烦 |
| `burst` 高爆发 | 蓄力、发力传递、峰值、卸力 | 反向蓄力（手回收、胸腔回转、重心下沉）、髋到胸到上臂到前臂到手的峰值先后、最快一帧是否对上 `impactFrame`、急停用了几帧、停下后身体有没有吸收余力 | 打击感，要带目标、声音和镜头原速看 |
| `locomotion` 移动 | 重心、步态、支撑脚、根运动 | 落脚帧、左右步时比、步长估计、身体起伏、行进时有没有站稳的脚、手脚是否同侧摆 | 走路的重量和态度，实际鞋底和地面 |
| `loop` 循环 | 首尾姿态、速度连续、重复感 | 首尾姿势差、接缝处各部位的速度突变、一圈里特别显眼的那一下、圈内是否藏着更短的重复 | 至少连放五圈 |
| `interaction` 交互 | 接触建立、保持、释放、目标同步 | 读取 `scene` 里的接触：到达速度、实际保持几帧、保持时滑了多远、离开是否一帧弹开 | 掌心朝向、手指包裹、道具是否跟手。目标只能是静止的点或盒子 |
| `additive` 叠加 | 实际底层姿态、混合权重、不同状态 | 把动作差值按给定权重叠到一或两个真实底层姿势，报告脚被推走多远、肘膝和躯干是否超出常见范围 | 引擎里的图层遮罩、权重曲线和叠加空间。这里只算父级局部空间 |
| `transition` 过渡 | 起收姿态、速度连续、衔接自然 | 首尾帧各部位的速度。给出 `previous`、`next` 时逐部位比较姿势差和速度差。合成时还逐条检查真实接缝里的突跳和停顿 | 引擎里从前一动作的不同时刻切入 |
| `multi` 多角色 | 因果、相对位置、时序 | 两人最近距离、相互穿插、朝向、接触帧，以及对方先动、迟动还是没反应 | 谁主导、视线、反应是否配得上力道。一次只看两人，身体按粗略胶囊体计算 |

常用选项：`effector` 指定发力的手或脚，省略时自动判断。`partner` 是另一角色的 NPZ，`partnerAt` 用 `position`、`yawDegrees`、`startFrame` 把它摆进当前动作的世界坐标。`bases` 给 1 至 2 个底层姿势，`weights` 给 1 至 3 个权重。某个选项没有对应类型会读取时，请求直接报错。`motion_audition` 的 `phases[].craft` 可按阶段声明类型，`loop`、`additive`、`multi` 和其他片段只能写在整片上。一次评选里，候选与 `craft` 引用的其他片段合计最多 12 份。

### 几个容易看漏的动作

- **从矮柜取物**。先弯腰，在柜口高度握住把手。接下来保持低姿势把物件水平拉出，等整个物件离开柜顶的投影再起身。回放时留意两个目标之间有没有提前起身。抓住时手掌贴着把手，也要查锅沿、锅底和柜板之间的间隙。
- **下车走向车尾**。用 `motion_guide({"example":"exit-high-car-to-rear"})` 看完整例子。这个皮卡车尾朝 −Z。先关门，再转脚，最后一个 `walk` 写 `steps: 2`。看 `keys.steps` 时，单独数转身完成后的两次落脚。
- **伸手到高处**。双脚交叉时先检查左右。人面朝 +Z 时，自己的左侧是 +X。转身面朝 −Z 后，自己的左侧是 −X。左右脚写反时，加大脚距会让两条腿交叉得更厉害。从规则 63 起，只有一段写反也会提示，并写出那一帧人的左边是哪个方向。侧身面朝 +X 时，自己的左侧是 −Z。
- **单膝擦地**。按每秒 30 帧，擦地开始与结束要相隔 240 帧。分别量膝盖、后脚和手的表面到地面的距离。规则 9 只在脚底确认地面等条件满足时，才把膝关节中心连续至少 5 帧低于地面超过 2 厘米（标准身高）判为失败。通过检查仍可能悬空或只有指尖接触。旧作业按保存时的规则回读。

### 怎样读结果

下面节选自一次真实分析。片段是一段局部重做的下蹲，地面穿透硬检查已通过，但 44 至 86 帧双脚离地约 22 厘米：

```json
{
  "reading":"3 craft notes. They are suggestions, and passing numbers would not approve the performance. Watch the listed frames at playback speed.",
  "hardStatus":"passed","findingCount":3,
  "general":{"findings":[
    {"kind":"hovers","frames":[44,86],"value":0.222,"unit":"m",
     "why":"Both feet hang off the floor and the body does not fall.",
     "parts":["pelvis","left-leg","right-leg"],
     "try":"Lower the hips onto the feet or plant the feet again. If a seat, step or overhead grip carries the body, add its scene contact."}]},
  "look":[{"frame":65,"why":"nothing holds the body up"}],
  "versusApproved":{"decision":"keep_approved_until_a_person_decides","fixes":[],"introduces":["hovers","moves_in_lockstep"]}
}
```

- **只给建议，不参与放行。** 提示的条数和内容不改变任何硬检查和 `eligible`，也不直接参与候选排序。唯一的间接影响来自声明 `burst`：它可能提高 `biomechanics.score` 这个软分，见下面「急停是优点」。硬检查未过时，`reading` 第一句就要求先解决硬问题。回执里的 `craft_review` 永远是 `not_verified`。
- **没有提示不等于通过。** 每个类型都带 `needsEyes`，写明哪些仍要人或能看图的 Agent 审片。`look` 最多列 8 帧，先看这些帧，再原速看全片。
- **急停是优点。** 声明 `burst` 后，干脆的急停写进 `keep`，提醒后续不要平滑掉。原有的 `biomechanics.score` 会把急停和回弹当作不平顺扣分，声明后会跳过打击前后最多约 0.6 秒，跳过的帧写在 `biomechanics.accentFrames`。这个分数只会升不会降。评选同时用了 `biomechanics` 时，硬检查、`eligible` 和 `eligibleCount` 不变，但同一验收状态内按修正后的分数排序，`recommendedIndex` 可能因此改为更干脆的那一版。硬角度限制和其余时段照常计算。重音不明显时不跳过，不能拿 `burst` 掩盖抖动。
- **只修坏的部位。** 提示带 `parts` 和 `frames`，用 `bodyPart`、`replaceRange` 或单个部位的目标去改，其他部位不动。传 `approved` 后，`versusApproved` 列出新版修好了什么、新带来了什么、哪些部位和帧变了。结论固定为保留已认可版本，由人决定是否替换。
- **没测到会写明。** `coverage` 只有 `partial` 和 `not_covered`。缺少 `scene`、`bases` 或 `partner` 时对应类型为 `not_covered` 并说明要补什么。G1、视频估计姿态、短于约 0.27 秒（30 fps 的 8 帧）、含无效数值、指定帧不在片内，或 `craft` 引用的其他片段无法使用时，整份结果为 `unavailable` 并附 `reason`，动作编辑照常交付。
- **地面和时间。** 传 `groundMetres` 后按真实地面判断脚有没有踩住，整段悬空也会指出。不传时用全片最低的那只脚估计同一个地面，整段悬空就看不出来。座椅、踏脚处或头顶抓握处承重时，用 `scene` 的接触写明，对应帧不再报悬空。手扶门把这类接触只免去重心不稳的提示，不会掩盖悬空。突变类阈值按三十分之一秒计算，所以 60 fps 源文件与 30 fps 的结论基本一致。46 段生成动作插值到 60 fps 后做了 138 组对比，135 组的提示种类完全相同，其余 3 组各差一条，都出在刻意错报的 `loop` 或 `burst` 上。
- **打击帧。** 最快一帧落在 `impactFrame` 或之前约 0.07 秒内（30 fps 为 2 帧）算对上。写错了 `impactFrame` 时仍会找出片中真正的那一下，并提示 `peak_misses_impact`。
- **接触。** 只按 `scene` 里写的 `toleranceMetres` 判断是否碰到，不会放宽，所以与 `scene_constraints` 的结论一致。
- **局部对比。** `motion_analyze` 只分析一段时，`approved` 也只取同样的帧来比较。
- 每项检查最多 4 条提示，同类最多 2 条，多余的计入 `moreFindings`。评选和主件回执使用更短的版本。

### 阈值的依据和限制

阈值用真实片段调过。46 段生成动作（坐下、起身、开门、上下车、走、跑、跳、急停、跳舞等，其中一段是局部重做）按各自类型检查，41 段没有任何提示，其余 5 段共 7 条。在这些片段内随意划 249 个假接缝，7% 出现接缝提示。把不相关的动作随机交叉淡化 120 次，82% 被指出突跳或停顿。40 次硬切全部被指出。两个姿势之间线性插值、关节完全同步、慢速飘跳、镜像双臂等人为坏例由 `test_motion_craft.py` 锁定。

现有素材里没有真实的出拳、踢腿或投掷，`burst` 的阈值只在人工搭建的出拳动作上验证过。连招一次只认最快的一下，其余请分阶段检查。质心按成人平均体段质量估算，误差有几厘米。生成的 SOMA 77 动作手指保持固定的放松手型，`fingers=constant_pose` 时握持只能在目标角色上看。单纯的手部旋转和面部不在测量范围。

## 步态对齐与循环制作

### 同一动作做几版

在 `motion_keyframe` 请求里加 `"versions":{"count":4,"seed":1,"loop":true},"glb":true`，一次做 2 到 8 版。种子默认是 1，不循环就省略 `loop`。做原地循环时，首尾写相同的站姿，留出停顿。每版周期是 `(frames-1)/30` 秒，`result.repeatSeconds` 是所有版本一起重复的秒数。人物重新开始时，已放下的道具可能回到原处。

只想变速度和左右，就在 `versions` 里写 `"vary":["tempo","side"]`。默认还变停顿 `pause`、俯身深浅 `depth`、起初看向哪里 `gaze`、没写定的站位 `feet` 和无接触姿势的停留 `poses`。速度在 0.88 到 1.15 倍之间。姿势名或检查指定左右、场景不对称时不镜像。握持、接触和检查随时间一起移动。每版最多重试三次。`result.distances` 给出两两差距，先对齐起始骨盆和朝向，再按进度等分取 101 个时刻，算 77 个关节的平均距离。下限暂取 4 厘米。没通过或太相像的版本在 `kimodo_status` 开头说明。

`sheet.png` 每列一版。编号目录各有 `motion.npz`、请求和写在 `edit.json` 里的检查结果。加 `glb` 后每版各有带道具的 `motion.glb`，任务目录的 `motion.glb` 在一套骨架上收齐所有人物动画。用完整的 CPU 姿势请求，省略 `draft` 和 `between`。编辑 `base` 时保留原时间，不能加 `versions.loop`。

### 对齐片段和制作单段循环

`motion_compose` 支持在原本的重叠段内设置 `phaseSearchFrames`（默认 0，上限 30）。根据双方预测支撑脚、姿势和速度差挑选淡入淡出时段，保留区间长度和源映射。接缝的 `phase.startFrame`、`phase.endExclusive` 记录实际混合区间，`scoreBefore`、`scoreAfter` 仅用来比较同一接缝内的窗口。另有 `boundary` 包含接缝外各一帧的峰值，便于定位边界抖动。可以用 `expectedFrames` 锁定整段输出长度。

`motion_loop` 对单个 NPZ 制作循环。以下示例要求 61 帧成片，允许在两侧各去掉不超过 8 帧，保留水平移动。可配合 `expectedSources` 固定原始动作版本。

```json
{
  "source":"inbox/walk.npz","startFrame":0,"endFrame":72,
  "loopMode":"travel","searchFrames":8,"blendFrames":10,
  "expectedFrames":61,"blender":false,"unreal":false
}
```

- `searchFrames` 仅支持 30 fps 输入，省略时不裁剪。检索比较首尾姿势、支撑、速度和高度，报告列出裁剪和候选窗口数。`rlink.timeline.requestedRanges` 保留搜索前源区间，`ranges` 为实际取用的部分。搜索范围无法满足长度时会拒绝生成。
- `blendFrames` 指每端的平滑范围（至少 3 帧，两端不可相交）。采用相对旋转校正并匹配首尾速度。也可直接在 `motion_compose` 传 `loopMode` 和 `loopBlendFrames` 制作整段循环，此时普通的 `blendFrames` 仍代表接缝重叠范围。
- `loopMode` 选 `travel` 保留水平位移，`inPlace` 按时间从根轨迹减去水平行程。后者的支撑脚会相对世界地面移动，应配合角色移动速度检查。`loop.swayMetres` 是身体离开原位的最大水平幅度，超过 0.15 米时 `warnings` 会提示；`profile.horizontalPathMetres` 累计每次摆动的路程，不是位移。UE 导出的 `rootMotion` 另行设置，原地循环默认 `pelvis`：根骨不动，摆动留在骨盆上。
- 源窗口的最后一帧就是下一轮的第一个姿势，所以窗口应停在重复首帧的那一帧上。片段本来就首尾相接时取整段，动作保持不变；少取一帧，末端姿势会被拉向首帧。没有这样的帧时，用 `searchFrames` 让引擎自己找。报告的 `periodFrames` 总比窗口帧数少 1。
- 循环包含一个终止关键帧。61 帧在 30 fps 下的周期为 60 帧，即 2 秒，串联时应去掉重复边界。检查 `loop.before` 和 `loop.after` 的旋转、脚部位置、接触和速度差。端点匹配无法排除过渡区内的扭曲，应复查前后若干帧。
- 要连放几遍，在 `motion_compose` 的片段里写 `repeat`（2 到 20）：`{"clips":[{"source":"jobs/<id>/motion.npz","repeat":5}]}`。每一遍从上一遍的末姿势原样接下去，不混合、不丢帧、不漂移，共 `(帧数-1)×repeat+1` 帧。片段必须首尾闭合，否则会拒绝并说明差多少。用 `blendFrames` 把同一循环自己接自己会丢帧并慢慢转向，`warnings` 会提示。

## 整段变速与带着物件

“快 20%，其余不变”用 `motion_compose` 的 `speed`。它写在 `clips` 的某一项里，范围 0.25 到 4。1.2 表示快 20%，0.5 表示慢一倍。

```json
{"clips":[{"source":"inbox/walk.npz","startFrame":10,"endFrame":91,"speed":1.25}],"blender":false}
```

- 先按 `startFrame` 和 `endFrame` 选段，再变速。源片为 30 fps 且未设 `repeat` 时，拼接前的帧数为 `round((帧数-1)/speed)+1`。取整后可能采不到原片最后一帧。旋转按球面插值，位置线性插值，手指一并重采样。`speed` 为 1 时与不写完全相同。
- 可以和多段拼接、过渡、循环一起用。每段各有自己的 `speed`。`targets`、`scene`、`craft` 的帧号是输出帧号。
- 接触和落脚重新由输出动作算出。踩住不动的脚在线性重采样后仍然踩住，偏差不到 1 毫米。
- 前一个作业留下的手部位置窗口，会按 `speed` 换算到输出帧。
- `speed` 不能和 `timeMap` 一起用。需要两种改动时分两次调用。`searchFrames` 也要求 `speed` 为 1，先搜索，再对结果变速。
- 帧数超出 3 至 3600 时会拒绝，并提示调整 `speed` 或选段。

`motion_keyframe` 作业手里的物件会随 `motion_compose` 和 `motion_loop` 一起带进新作业的 `objects.json`。

- 物件被手、骨盆或胸拿着的那些帧，仍然在同一只手里的同一个位置。选段、变速、重采样、循环闭合和拼接过渡都不改变这一点。手上的位置和朝向与源作业相差不到 2 毫米和 1 度。
- 手不拿的那些帧，物件留在世界里。身体在场景里的走法与源作业一致时，它们保持原位。用了 `inPlace`、闭合移动了身体，或者一段被转向对齐，结果的 `warnings` 会点名这些物件，请用 `scene` 重新放置。
- 同一只手在前后两段里拿着同名、同样长的东西，算同一件，一路带过去。接缝处它在手里的位置差得多时 `warnings` 会说明。其余情况各自只在自己那一段跟着身体，前后停在原处，后一段的同名物件改名为 `名字-段号`。
- 拼接或循环过的作业还可以再拼接、再循环，手里的东西照样跟着。
- 输出的 `objects.json` 每个物件多一个 `ownFrames`。`kimodo_review` 画得出这些物件，不需要改任何参数。
- 输出不是 77 关节身体时，物件会被省掉，`warnings` 会说明。

## 保留主动作并单独重建审片

正常 `kimodo_status` 始终复核所有已发布文件。若预览、交换格式或附属文件缺失，先检查引擎的 `masterIntegrity` 能力，再用原作业编号显式请求下列范围。

```json
{"id":"0123456789abcdef0123456789abcdef","scope":"masters"}
```

主动作校验要求原始交付记录完整，并按原文件列表复核全部 NPZ 主件的路径、长度和 SHA-256。只要任一主动作缺失或更改就会失败。返回的 `rlink.scope` 为 `masters`，`originDigest` 指向原回执，`artifact_integrity` 和 `master_integrity` 仅覆盖返回的主件，`auxiliary_integrity` 为 `not_verified`。已完成的作业返回 `motion.master_verified`，部分合格仍为 `partial` 和 `motion.partial`。原始记录不变。

在新作业中用 `kimodo_review` 传入所选主件的 `path` 作为 `source`，在 `expectedSources` 填入同一路径和摘要，按需指定 `start` 和 `seconds`。检查新预览的 `sourceSha256`、候选及覆盖帧范围。只有新预览接受本次检查，原作业中缺少的文件不会被静默替换。

从 1.2 升级时可沿用原工作目录或指向该目录的整库联接。旧回执、原请求键和候选路径保持有效，缺少的技术指纹、支撑覆盖率及预览来源绑定不会被补造。保留 `jobs`、`motions` 和 `inbox` 的原相对路径。不要把单个作业目录替换成联接。局部重做在创建工作进程前核对原主件时长、30 fps 和模型骨架类型，SOMA 紧凑源保留原 30 关节布局。

## 从关键姿态制作动作

确认 `kimodo_info.rlink.capabilities.keyframe` 为 true 后，可用 `motion_keyframe` 在 CPU 上从关键姿态做出完整骨架动作。适合文字生成反复做错的动作，例如上下车、翻越、开门、坐下后伸手。它按手工制作的顺序工作：先定动作意图和关键姿态，再由求解器补身体路径、手脚轨迹、双骨骼 IK 和中间曲线。结果与 `motion_compose` 布局相同，可以继续审片、选片、拼接、循环和导入编辑器。

下例可以原样提交：伸手按住桌上的铃，停一下，收手站直。

```json
{
  "frames":60,
  "poses":[
    {"frame":0, "name":"站稳，看向铃", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,1.0,0]}, "head":{"lookAt":[-0.2,0.95,0.55]}},
    {"frame":13, "name":"右手按住铃", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,0.98,0.04]}, "spine":{"leanDegrees":16}, "rightHand":{"position":[-0.2,0.95,0.5], "palm":"down"}},
    {"frame":27, "name":"松手，往回收", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,0.99,0.02]}, "rightHand":{"position":[-0.22,1.05,0.36]}},
    {"frame":44, "name":"站直，手垂下", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,1.0,0]}, "rightHand":{"relax":true}, "head":{"pitchDegrees":0}}
  ],
  "contacts":[{"joint":"right-hand", "startFrame":13, "endFrame":21}],
  "layers":{"breath":{}, "settle":true}
}
```

完整的长动作不用从零写。`motion_guide {"example":"enter-driver-seat-car"}` 和 `exit-driver-seat-car` 返回开门上车、下车关门的整份请求，写在车的地点上，换车只改 `kits`。`car-full-cycle` 从走过来到关门走开连成一条，`enter-low-car-sit-first`、`exit-low-car-both-feet`、`car-full-cycle-low`、`enter-tight-gap`、`enter-high-car-climb-in`、`exit-high-car-climb-down`、`car-full-cycle-high` 是低车、窄车位和高车的走法。`climb-through-window` 是翻过腰高的窗台进屋，`get-on-bicycle` 是从左侧跨上自行车，`combat-roll-forward` 是前滚翻起身，`draw-sword-from-back` 是从背后拔剑、双手劈砍，`sword-combo-three-hits` 是三次命中的连斩，`backflip-off-box` 是后空翻，`ball-behind-back-spear-throw` 是抛球背后接住再投矛。改位置和尺寸即可套用，先后顺序和快慢尽量保留，每个姿态的 `support`、`move` 和收尾的走开也照样带上：漏写 `pelvis@seat`，正常的坐姿会被当成插进座椅。配方里有 `example` 字段的都有这样的范例。

坐标使用米，Y 向上，角色面朝 +Z，+X 是角色左侧。帧率固定 30 fps，帧号从 0 开始。直立站姿的骨盆高写 1.008，膝盖弯约 9 度。写成 0.985 到 1.0075 的也当作站直，按 1.008 来，回执的 `keys.upright` 会说是哪几个姿势；原地转身的两头、身体倾斜超过 20 度、坐着、腾空和改片段时不动。预设 `stand`、`relaxed` 和没写骨盆的第一个姿势同样站直。想保留写的高度，就写 `layers.upright: false`。写成 0.96 时膝盖已经弯了将近 40 度，看起来像一直半蹲（`motion_plan` 的 `half_squat` 和 `warnings` 里的 `never stands up` 会提醒），坐下可先写座面高加 0.19。`leftHand.position` 是手掌中心，直接填把手或方向盘边缘上的点。`leftFoot.position` 是脚踝正下方的鞋底，踩在地面时 y 等于 `groundMetres`。`motion_compose` 和 `motion_analyze` 的脚部目标仍取踝关节。

### 怎样规划姿势

- 先写出每个姿势的重心在哪、哪只脚承重、手碰到什么，再填数值。只给首尾两个姿势时，中间会穿过门槛和车顶。上车至少需要迈过门槛、低头进门、坐下而另一只脚还在车外这几个中间姿势。
- 每个姿势只写它决定的部位。没写的部位从前后姿势插值，不会归零。没有 `base` 时，第一个姿势里没写的部位取原点处的自然站姿。
- `pose` 一次设定全身。`preset` 可选 `stand`、`relaxed`、`seated`、`crouch`。也可写 `"pose":{"source":"jobs/<作业ID>/motion.npz","frame":42,"bodyPart":"right-arm"}`，取已认可动作中某一帧的关节角度。借来的姿势默认沿用 `base.degrees`，可单独写 `pose.degrees`。`preset` 自带的弯腰角度与 `spine` 相加，`seated` 加 9 度，`crouch` 加 14 度。
- `name` 写明这个姿势表达什么，会原样出现在报告里。`support` 写承重部位和位置，如 `left-foot@ground`、`pelvis@seat`。相邻两个姿势写了同一部位和同一位置时，该部位在两者之间不滑动。后一个姿势给出新位置时按迈步处理。明确写出的 `contacts` 始终优先。
- `contacts` 把手或脚固定在地面、世界或移动物体上，窗口为 `[startFrame,endFrame)`。脚的窗口在哪一帧结束，那一帧的姿势又写着同一位置，那一帧就也算在内（规则 64）。固定点取窗口内第一个给了位置的姿势，没有时取起始帧的实际位置。`objects` 是门、箱子、剑等刚体的轨迹，预览里画出它的形状，没写形状时画成细杆或小球。只写了 `origin` 的物体整段停在那里。物体同时写入 `objects.json`，引擎可以用它驱动同一扇门。
- 物体按自己的 `keys` 移动时，引擎会查它路上有没有陷进别的物体（规则 64，物体要有形状）。陷进 2 厘米以上，从薄板的一面穿到另一面，或薄的东西几乎整个没进薄板里，就判不合格，提示写明第几帧、该写到哪里。空心的柜子和箱子用几块板来写，不要写成一整块。抽屉在自己的柜子里滑、门在自己的门框里转不算。整段里一直没关上的抽屉、滑进墙里的门，写 `"mechanism":{"kind":"slider"}`；关进一整块墙里的门，写 `"mechanism":{"kind":"hinge"}`。写了也只放过它一开始所在的那个柜子或那面墙，路上碰到的别的东西照样算。
- 手伸进敞口的箱子、桶、罐子里拿放东西，手和小臂要从口上进去：手指朝下，右手写 `"palm":[1,0,0],"thumb":[0,0,1]`，左手写 `"palm":[-1,0,0],"thumb":[0,0,1]`，进去前和出来后各写一个口沿上方约 0.15 米的姿势。手指张开时掌心离箱底留 0.12 米；要拿起平放在底上的小东西，握住的那个姿势掌心降到离底 0.03 到 0.06 米，停在 0.12 米就抓空了。桶很深时，掌心停在口沿下 0.15 米以内，小臂才不碰桶壁，再深就要弯腰把肩送到口上方。手掌横着伸进深箱子，小臂会穿过箱壁，提示里有该写的数（规则 64）。手里拿着的东西放低了、陷进桌面时，提示写明手该抬到哪里。有形状的东西在 `held` 这一段里离手掌和手指都超过 0.05 米，就判不合格，提示写明手该放到哪里（规则 64，`hangs` 除外）。圆环和空箱子的正中间没有东西，手要放在边上。两个人合拿的东西，两只手都要碰到它。这几处距离都按身高 1 倍的人写，`characterScale` 不是 1 时乘上它。
- 两只手掌夹着搬箱子：箱子的路线写在 `objects[].keys`，两只手都写 `"space":"箱子的名字"`，掌心留在箱面外约 3 厘米，骨盆和躯干交给 `way`，转身和走路用 `move`。`keys` 里第一个写了 `degrees` 的关键帧之前，箱子一直是那个角度。中途才转的，第一个关键帧就写 `"degrees":0`。端着转身超过 90 度时，在转身中间再给箱子加一个关键帧，放在身前。漏了会直穿身体，提示里有该加的那一帧（规则 64）。
- 拿在手里、背在背上、挂在腰间的东西写 `objects[].held`：`[{"joint":"chest","startFrame":0,"endFrame":27},{"joint":"right-hand","startFrame":27,"endFrame":158}]`。物体从接过的那一刻起跟着该部位移动和转动，两段之间换手不跳，放开后留在原处。`endFrame` 是不再拿着的第一帧。`keys` 写在第一段开始之前，或最后一段结束之后：放下后再滚走、再被推开就写在后面，物体从松手处接着走。`points` 写物体的长边在 0 度时朝哪（从握柄指向尖端）；片段开头就拿在手里的加 `"snap":true`，握柄自动落进掌心。没有 `keys`、`origin` 或 `snap` 就不知道它原来在哪，会被拒绝。
- 规则 6 在 `interaction.heldTilt` 里给出手、胸或骨盆携带物体时的最大倾角和帧号。写 `"level":true` 时超过 5° 就会警告。三种携带方式都检查是否缺形状。提包可写 `"hangs":true`，原点放在握住提手的位置。松手后只有物体停在空中、四周都没有支撑才会提示悬空。完整范例见 `motion_guide {"example":"pick-up-cup"}` 和 `motion_guide {"example":"pot-to-stove"}`。
- 换手：新的一段从旧的一段结束的那一帧开始，接的那只手在这一帧写 `"position":[0,0,0],"space":"该物体"`。放下再拿、递过去再递回来都可以这样写。同一时刻左手按在右手拿的东西上、右手又按在左手拿的东西上会被拒绝。脚不能以拿着的东西为 `space`，写世界坐标。拿着东西走开时，手的后续姿势写 `"space":"chest"`，否则手停在原地够不着。
- 用 `kits` 时不用管把手离面板多远，预设的把手离面板 3 到 6 厘米，手形已经按它配好。自己填坐标又只写 `"fingers":"grip"` 时，给把手留约 0.12 m，免得手指埋进板里。`contacts` 窗口里手一直跟着物体，窗口中间再写这只手的别的位置不起作用。
- `motion_plan` 和 `motion_keyframe` 的手、脚和骨盆都可以写 `[x,y,z]` 或 `{"position":[x,y,z]}`。计划返回对象，只检查安排和时间，不解算身体。
- 解算后（包括草稿），`result.keys.where` 按列给出世界坐标，单位米。`frame[i]` 那一帧的 `rightHand[i]` 可以直接抄到下一次请求。最多均匀选取 12 个写下的姿态，另含末帧。沿用同一 `characterScale`。位置本身不指定朝向。
- 要把杯子抬高 15 厘米，把原片作为 `base`，写 `{"frame":15,"rightHand":{"by":[0,0.15,0]}}`。这个部位只写 `by`，按世界坐标在底片当帧的位置上加偏移，单位米，按 `base.blendFrames` 淡入淡出。骨盆偏移带动全身。头和脊柱的变化在偏移之后做。其他改动用新片的 `motion.npz` 作底片再编辑一次。最后看 `keys.targets`。
- 规则 6 下，`motion_compose`、`motion_analyze`、`scene` 和 `space` 的人手坐标都指掌心。复用手腕目标时，用原目标分析原片，改填同帧的 `targets[].position`。掌心距手腕约 8.7 厘米，方向随手转动。只有掌心误差决定 `passed`，`wrist` 单列手腕位置和误差（米）。SMPL-X 22 用标准偏移估算掌心。G1 仍取关节。
- 手的姿势里 `thumb` 写拇指一侧朝哪，也就是剑尖、枪管、火把头的方向：`[0,1,0]` 竖直向上，`[0,0,1]` 指向正前。引擎自己配肘、前臂和手腕。手里是带 `points` 的长物时，手柄还会在拳头里斜过去 0 到 50 度（真人握剑也这样），所以剑尖能和伸直的手臂接近一条线；每段 held 斜了多少写在报告的 `leans` 里。握把角度固定的东西自己写 `leanDegrees`，手枪是 90。`targets[].thumbDegrees` 是差多少度，`thumbPoints` 是实际朝向，差 45 度以上这一姿不算通过。有 `thumb` 时会略去 `wristDegrees` 和 `wristSideDegrees`，并在回复中说明。另一只手写 `"space":"sword"` 就一直跟着剑。报告的 `held` 写明握柄离掌心多远、歪了多少度。
- 手平放在东西上时，`palm` 写手掌朝哪的方向 `[x,y,z]`，按 `space` 的方向算：推前方的门是 `[0,0,1]`，按桌面是 `[0,-1,0]`。引擎配好手肘、前臂和手腕，略去 `wristDegrees` 和 `wristSideDegrees`，并在回复中说明。和 `thumb` 一起写时先保证拇指一侧，手掌尽量靠近。握圆杆时手掌中心离杆心是杆的半径加 0.6 厘米，手指按杆的粗细弯，才不会嵌进去。
- 踩住的脚可以踮脚或抬脚尖。相邻姿势在同一部位同一位置的 `support` 里，或在同一个 `contacts` 窗口里，只改 `pitchDegrees`：正值绕前脚掌抬脚跟，负值绕脚跟抬脚尖，着地点不动。`position` 写放平时的位置，也可以写脚跟抬起后脚踝正下方的位置，两种都认。同时改 `yawDegrees` 时，脚绕着地的那一点转。`support` 的地点名要一致，`ground` 换成别的名字就算迈步。这样的 `contacts` 带 `pivot`，漂移在真正着地的前脚掌或脚跟上量。
- 省略 `pitchDegrees` 时，脚踝上弯超过 45°，脚跟会绕前脚掌自动抬起。要让脚放平，写 `pitchDegrees: 0`。要控制整段，两端都写。最后一个脚部姿态写了角度，就保持到片段结束。
- 以脚跟为支点、自动迈步、腾空、相对骨盆或胸部定位的脚、从片段取来的腿，都不会自动踮脚。编辑片段时，只补偿编辑增加的弯曲。膝盖折到底或遇到障碍时，脚跟可能抬不够。`targets[].heelRaisedDegrees` 是该姿态自动增加的角度。超过 5° 时可在结论里查 `heel_raised`。
- 有 `base` 时，省略 `swivelDegrees` 会保留底片的膝盖转角。以下默认规则适用于没有 `base` 的请求。后一个脚的姿势没写就是 0，膝盖会转回去，转得快时 `warnings` 会提示。脚没写和写 0 不同：没写时，脚相对小腿转过 35 度以上的部分由膝跟着转，膝最多转 40 度，为避开另一条腿而让开的也算在内；大腿绕自身不因此超过 55 度（本来就超过时不再增加），腿也不因此碰到座椅和门、低于地面或进到另一条腿里。写了就按写的做，0 也算：相邻两个都写了的姿势之间，以及写了之后脚再没有新姿势的时间，膝都不会自己转；与没写的姿势之间逐渐过渡。腾空中写的值，落地时连同脚一起回到起跳时的样子，除非落地的姿势另写。
- 手掌的翻转由前臂承担，手腕不拧。两腿在摆动中相碰时，求解器让膝让开、让空中的脚绕行，写明的姿态、接触和站住的脚不动。
- `warnings` 还会指出：手或脚绕骨头转得超过人能做到的角度（`about its forearm`、`about its shin`）、一条腿进到另一条腿里（`inside the`）、全身在动作之间一再停下（`comes to rest`）。`craft` 里对应 `wrist_wrung`、`ankle_wrung`、`legs_through`、`stop_and_go`。有两种会让 `passed` 为 false：脚踝拧过 120 度，或一条腿的皮肤陷进另一条腿 0.02 米以上。其余都是提示。这四项按每秒 30 帧的帧数判断，所以 `craft` 只在 30 fps 及其整数倍（如 60）的片段上查，24 和 25 fps 的片段跳过，没有提示不代表没有问题。
- `ease` 控制到下一个姿势的方式。`smooth` 会带着速度穿过姿势，手的朝向和手里的东西也一样继续转，不在姿势上顿一下，`hold` 先停留间隔的六成，`accelerate` 从静止开始，`decelerate` 到静止为止，适合停顿之后的发力和最后的收势。写在一次挥击的中段，手里的东西会慢下来，`warnings` 会写 `loses its speed`，改成 `smooth`。
- 最后一段 `held` 结束后还写 `keys` 时，物体带着手给它的速度离开，平顺走到下一个关键帧。下一个关键帧离放开的那一帧太近、位置又太远，会在一两帧里跳过去，`warnings` 会写 `jumps when it is let go`。
- `yawDegrees` 取值 -720 至 720，按写的角度转。0 到 270 转 270 度，0 到 360 转一整圈。只有相差 300 到 360 度、明显跨过接缝的两个角度才走短边，如 350 到 10 转 20 度，-179 到 179 转 2 度。转完一圈后接着数，360 之后再写 0 会倒转一圈。脚的朝向始终走短边。
- 骨盆的 `pitchDegrees` 和 `rollDegrees` 同样取 -720 至 720，接着数就能翻过头顶。前滚翻写 0、90、180、270、360，后滚翻写到 -360。`rollDegrees` 从 0 到 360 是侧手翻方向的一圈。横躺着沿地面滚，写 `rollDegrees` 90 不变，`pitchDegrees` 转一圈，用 `yawDegrees` 决定头朝哪边。95 到 -90 会照写的角度经直立转回去，`warnings` 会指出该写 270。翻滚中没写 `head` 时，脖子在身体倒过来后不再抬头，需要收下巴时写 `head.pitchDegrees`。
- `space` 为 `pelvis` 或 `chest` 的脚和手掌跟着身体翻转。骨盆倾斜不到 30 度时，脚的角度仍按世界方向算，与以前相同，30 到 60 度之间逐渐过渡，超过 60 度完全以身体为准：`yawDegrees` 仍写朝向，默认与骨盆一致，`pitchDegrees` 的 0 是直立时平放的脚，双腿向前伸直、脚尖朝上是 -90。这种脚的 `pitchDegrees` 可写 -180 至 180，踩在地面或物体上的脚仍是 -60 至 75。空翻和滚翻离地后的脚都用 `space:"pelvis"` 写。
- 跳跃的腾空段写在 `ballistic`，全身重心按重力走，起跳和落地速度会接到前后动作上。腾空段内的骨盆位置由起跳、落地和帧数决定，写在中间的骨盆位置不生效，并会给出提示。腾空中的手脚姿势照常生效，踢腿和收腿会准确到达目标。没写的脚随身体离地，落在身体下方。
- `offsets` 让躯干、头或手臂晚到 1 至 4 帧。`layers.breath` 加呼吸，`layers.settle` 在动作停下处加少量余势。两者都不移动已经固定的手脚。
- 手腕：`leftHand` 和 `rightHand` 里写 `wristDegrees`，正数把手往掌心弯（掌心朝下时手就垂下来），负数往手背翘（像“停”的手势）；`wristSideDegrees` 正数偏向拇指，负数偏向小指。手掌仍落在 `position`，由前臂让出位置。省略的角度沿用底片。新姿势默认伸直手腕。
- 手指：`fingers` 写一个名字（`relaxed`、`open`、`grip`、`point`），或逐指写弯曲，如 `{"thumb":0.3,"index":0,"middle":1,"ring":1,"pinky":0.8,"spread":0.5}`。0 伸直，1 握紧（指根 80 度、中节 100 度、末节 50 度），最低 -0.3 向手背翘。一根手指也可写三个数，依次是指根、中节、末节，如勾手 `[0,1,1]`。没写的手指取 `shape` 的姿势，默认 `relaxed`。`spread` 从 0 到 1 张开手指，弯着的手指张得少。拇指 0 向外伸开，负数再往外，1 横压在拳头外面。握拳五指都写 1，捏东西 `thumb` 和 `index` 都写 0.6，两个指尖碰上。四个名字的结果与以前逐位相同，拇指仍保持放松，要拇指包住把手就写 `{"shape":"grip","thumb":0.8}`。
- `base` 在已有动作上改。`blendFrames` 控制两侧的过渡帧数。哪一端不够过渡，修改就保持到那一端。修改和过渡范围以外的帧逐位保持原样。
- **用 `base` 编辑底片**
  - `spine`、`head`、`wristDegrees` 和 `wristSideDegrees` 默认写最终角度（`base.degrees` 为 `written`）。底片已弯腰 40 度，写 `"spine":{"leanDegrees":50}` 就得到 50 度。侧弯和扭转沿用底片。
  - 要再弯几度，在 `base` 里写 `"degrees":"added"`。骨盆始终写最终角度，肩膀写增加的角度。
  - 手脚只写位置时，肘和膝沿用底片的转角。写 `"swivelDegrees":0` 可回到自然方向。脚尖保留相对骨盆的朝向，脚底默认放平。
  - 一次请求可以写完所有落脚。不同落脚点之间尽量沿用底片的迈步。找不到迈步，或姿势与底片相差超过 10 厘米高度或 60 度转角时，引擎会另画一步。重复写同一位置可以定住脚。两次站定之间要迈步，分两段写 `contacts`。
  - 手在两个目标之间要回到底片，可在中间加一帧 `"leftHand":{"relax":true}`。右手同理。
  - 手或脚离目标超过 2 厘米时，引擎可以试着移动骨盆、弯曲双腿。要自己控制躯干，在该姿态写明骨盆或脊柱。用胸部或骨盆作坐标系的目标会跟着身体移动。
  - `result.keys.along` 记录尝试调整的动作中偏差最大的一处，`others` 列出同一次求解中的其他时段。看 `kept`、`beforeMetres` 和 `afterMetres`。尝试失败就保留第一次求解的动作，原因见 `blockedBy`。
  - 够不着时看 `result.keys.warnings` 和 `reach[].atSeconds`。若有 `reach[].write` 或 `contacts[].write`，选一条建议修改，再求解并核对结果。
  - 脚绕小腿持续扭转超过 50 度时，提示会建议一个 `yawDegrees`。`ankle_wrung_in_clip` 表示底片已有的扭转，不会让这次编辑失败。
  - 已保存的作业沿用原来的角度设置。重新提交请求时按上述默认值处理。`motion_scene` 中同时写了 `source` 和 `poses` 时，用 `performers.<名字>.degrees` 设置角度含义。
- **让引擎找身体：`way`**
  - 在第一个姿势写 `"way":"auto"`，后面的姿势只写要紧的：一只手的位置，两只手在同一件东西上的位置，或看哪里。没写的骨盆、躯干、脚由引擎照人的做法补上：站着伸手、踮脚、弯腰、蹲、单膝跪，该迈步、该转脚的也会做。
  - `auto` 从写的那个姿势起一直有效。写 `stand`、`tiptoe`、`bend`、`squat`、`kneel` 就指定做法，只管那一个姿势的事。
  - 没有指定脚和骨盆时，`auto` 可以绕过箱柜，在相隔较远的两次伸手之间走几步，转脚朝向侧面的目标。停下时，两脚中点离手腕约半米。时间不够时，所需秒数见 `result.keys.ways` 里的 `needsSeconds`。只差半秒或五分之一以内时，伸手、拿着和放手一起往后挪，挪了多少写在 `measured` 第一行，存下的请求仍是你写的帧号。写了 `tempo`、`speech`、检查项，或者有别的手脚、会动的东西靠这个时间，就不挪。手里还拿着东西时，引擎会提醒，何时放下由你决定。
  - 手持物或由手带动的部件在手没碰到时移动超过 3 厘米，动作不通过，原因见 `result.keys.unattended`。只写了两个关键帧、又没有其他动作依赖这段时间时，部件可以等手最多 8 帧。两个关键帧都保留，等了哪几帧会在提醒里说。
  - 比如跪着擦地，想指定一直跪着，就在每次改变手部目标时都写 `kneel`。也可以从一开始写 `auto`，让引擎自己选。没有 `done` 的行只给建议。动作是否通过检查要看 `result.keys.passed`。
  - 引擎补了弯腰、蹲下或单膝跪之后，想起身可以只写 `stand`。先前伸到低处的手如果没写新目标，又没有接触、支撑或持握约束，引擎会给它补 `relax`。手仍须留在原处时，`why` 会说明是哪只手。
  - 只写 `head.lookAt` 时，引擎可以帮身体转向。要指定踮脚、弯腰、蹲下或单膝跪，还要在同一姿势写一只手的目标，否则返回 `done:false`。
  - **你写了的都算数。** 哪个姿势写了骨盆的位置或倾斜、躯干的前倾或侧弯，那里就照你的，引擎不补。只有 `squat` 例外（规则 64）：它的姿势里写了 `pelvis.pitchDegrees` 或 `spine.leanDegrees`，引擎照着写的度数去蹲，膝盖、骨盆高度和手臂来配合。
  - **双手搬东西**（规则 63）：两只手相距 0.9 米以内时，身体朝两手中间去。高度差超过 25 厘米时，身体跟着低的那只手。每个姿势都要写两只手，漏写的姿势里手就松开了。走路出发和到达的姿势可以只写 `pelvis.position` 和 `yawDegrees`，脚留在原处，前倾由引擎补。照 `motion_guide {"example":"box-to-other-table"}` 改最省事。
  - 手要停在一处，两个姿势都写同一个位置，或用 `contacts`。写过一次、后面又写了 `relax` 或别处，手当时就往那边走。
  - 做了什么在 `result.keys.ways`：`done` 为 `true` 表示补上了，`wrote` 是补进去的姿势，`why` 是理由。`done` 为 `false` 时什么也没补，`why` 说缺什么：够不到、来不及、姿势里已经写了身体。
  - 不能和 `base` 一起用，`motion_scene` 里也没有。`motion_fit` 会先按旧尺寸补好再换道具。
- **身体会怎么做：`result.keys.ways`**
  - 没写 `way` 的地方只给建议。
  - 姿势里只写了一只手的位置，或只写了看哪里，没写骨盆和躯干时，引擎会说人会怎么做：站着伸手、踮脚、弯腰、蹲、单膝跪，要不要迈步或转脚。**动作本身不变**，这里只给建议。
  - `way` 是做法，`steps` 是走几步，`turnDegrees` 是脚转多少度。`why` 写手去哪、停多久、为什么不用次好的办法。`next` 是次好的办法。没写停多久按 1 秒算，没写重量按 0 公斤算，猜的都写在 `assumed` 里。
  - `write` 是可以直接贴进 `poses` 的几行，按 `frame` 合并。引擎贴上去试过一遍：`tried` 写手原来差多少米、贴了以后差多少米。贴了会带来别的毛病，就不给 `write`。时间不够没试成，`tried` 是 `false`。
  - 迈步、转身要花时间。来不及时不给 `write`，`needsSeconds` 写要几秒，`why` 写手最早能放在哪一帧。你写的时间引擎不改，只有两种例外：`auto` 的伸手稍晚一点到，抽屉等手到了才动。两种都写在回答最前面。
  - `way` 为 `none` 表示试过的办法都够不到，`shortMetres` 是还差多少。换手、两只手、撑着东西、坐着、垫高都还没有试。
  - 骨盆的位置和倾斜、躯干的前倾和侧弯、两只脚，写了就按写的来，这里不再出主意。用 `base` 编辑、多人场景、草稿、走路途中、腾空、坐着时也不说。
  - 只算平地，不看障碍物。价目在 `motion_prices.json`，单位是迈一步。关节好坏仍以 `interaction` 为准。

### 怎样读结果

- `result.keys.warnings` 列出最多 12 条可直接处理的提示，够不到和穿模在前，表演方面的提醒在后，如「leftHand is 0.04 m out of reach at frame 16 (frames 11 to 59). Move the pelvis or the target.」够不到时不会拉长骨骼，会交付最接近的结果并如实报告。手脚被接触窗口或 `support` 留在原处时，提示会写明是哪个窗口或哪几个姿势。
- 手只差一点就到时，引擎自己把躯干多转几度，胯和脚的位置照你写的，旁边半秒内的姿势跟着转一部分。最多转 25 度，也不超过真人够那个位置时弯的角度。只有本来不合格、转了以后错误变少的动作才改。回执的 `keys.reachLean.poses` 列出改过的姿势和整数度数，抄进请求会得到同一个动作。姿势里的身体是引擎按 `way` 找的，就不用抄。`layers.reachLean: false` 保留你写的躯干。转了也不够时，提示写出躯干该写几度，或胯该挪多少。
- 数值合格但仍值得看的情况也会提示：某个关节一帧内转动超过 45 度，骨盆在地面上快于 3 米每秒，脚没动而骨盆已转开 75 度以上，手掌朝向偏离要求 60 度以上。关节突变的前后两帧会列入 `reviewFrames`。这些提示不影响 `passed`。
- 手有接触且指定了 `palm` 时，`contacts[].palmDegrees` 是接触中间帧 `palmFrame` 的掌心朝向偏差。方向向量按指定的 `space` 计算。偏差超过 60 度时可能提示，仍优先保证手的位置。可调整 `swivelDegrees` 或转身。
- `targets` 是每个手脚目标的误差，容差 0.02 米。`contacts` 是每个固定窗口的最大漂移，默认容差 0.01 米，`declared` 区分明确接触和由 `support` 推出的接触。任何一项未通过，回执的 `effector_targets` 即为 `failed`。数值从落盘后的文件重新计算。写了 `palm` 的手带有 `palmDegrees`，表示手掌实际朝向与要求相差的角度。位置优先，朝向做不到时保留位置。
- `reach` 给出受臂长或腿长限制的帧段。任何一段超过 0.02 米，即使没有写目标，`passed` 也是 false，回执的 `limb_reach` 为 `failed`，文件仍会交付。`foot_contacts` 只标记实测着地的脚，以及接触通过、位于地面高度或静止物体上的脚，腾空段内不标记。`minFootHeightMetres` 低于 0 表示穿地，脚尖也算在内（没被踩住的脚把脚跟抬到 60 度、高度仍写 0 时，脚尖会低 0.01 米，按提示抬高即可），`pelvisLoweredMetres` 是为了让支撑脚够到地面而自动降低骨盆的最大量，包括自动脚步自己的起伏（普通走路 0.02 到 0.05 米），上限 0.08 米。写了 `characterScale` 时，这两个数都要乘以它。到了上限腿仍够不到，就记入 `reach`，`passed` 为 false。
- `placement` 给出第 0 帧角色该站的位置（米）。导入 UE 和按角色骨架授权的 Godot 项目时，动作从角色所在处开始，不带这个起始坐标：有车、门、椅子时，要把角色放到物体坐标系里的这个位置，否则整段会平移，例如坐不到座椅上。导入 Blender 和没有角色骨架授权的 Godot 项目时，起始坐标已经在动画里，角色留在原点即可，不要再加一次。写了 `characterScale` 时，`placement` 是场景里的真实米数，动画文件里存的是除以它之后的参考体型坐标。`motion_editor_import` 的结果只在需要摆放时带 `placement`。带 `yawDegrees` 时还要把角色绕竖直轴转这个角度：有的角色在自己的场景里本来就站歪了，不转的话走得越远偏得越多。起点就在原点时没有这一项。
- `interaction` 给出分数和最该改的三处，见下文「互动对不对」。
- 想先看姿势和时间对不对，加 `"draft":true`：只求解一次，4 到 5 秒的片段约 1 到 3 秒，15 秒的整圈约 10 秒。草稿不做避让，也不测量，永远不算通过，没有分数。它只能用 `kimodo_review` 看、用 `motion_analyze` 分析、用 `motion_fit` 换车，别的工具会拒绝它。满意后去掉 `draft` 再提交同一份请求。`motion_fit` 也有 `draft`，几十秒看完整套动作搬到几款车上的样子。
- 用 `kimodo_review` 查看：带物件的先传 `views` 或 `problems` 看静帧，再看整片，优先看 `reviewFrames`。全部通过只说明手脚位置正确、身体没有穿过给出的障碍物，不能说明表演自然。

### 看不到画面时：读 `body` 和 `clearance`

- `result.keys.body` 给每个关键姿态一句话：骨盆高度和位置、朝向、前倾角、重心在哪只脚上或坐在哪里、两手两脚相对身体的位置、膝肘弯曲角。左右都指角色自己的左右。逐句对照你想要的动作，比只看 `passed` 可靠。
- `obstacles` 写身体不该穿过的实心物件，例如车顶、门槛、座椅、桌面，最多 64 个。默认是 `boxMin`、`boxMax` 的盒子，`turn` 可让盒子绕自己中心转 `[俯仰, 偏航, 侧倾]` 度。`shape` 还可写 `capsule`（把手、立柱）、`cylinder`（轮子、圆桌）、`ring`（方向盘：`center`、`axis`、`radius`、`thickness`）、`convex`（4 到 32 个点的凸包，例如斜的 A 柱）。`soft` 是身体可陷入的米数（坐垫 0.06，靠背 0.04），`kind` 说明它是什么（seat、back、handle、wheel、panel、frame、floor、glass），图上的颜色和握法检查会用到，`ghost` 只画不查。会动的物件（车门）加 `object`，坐标写它在 0 度时的世界位置。手里东西的物件写在它第一个 `position` 旁边，没有 `keys` 时握柄就在原点，离得太远会被拒绝并告诉你握柄在哪。手里的长物穿过躯干、头或腿也会提示（`deep through`）。手在 `space` 里用的则是从物体 `origin` 量起的坐标，两者不同。
- 穿过时 `clearance` 给出部位、哪一段（`where`，如 left shin）、深度、位置 `at`、帧段和最短的挪开方向 `moveMetres`，`passed` 为 false，并在 `warnings` 里说明。深度在标准体型的真实皮肤上量，快速扫过的门边在两帧之间也查（`betweenFrames`）。硬支撑允许下陷 0.02 米。坐垫、床垫能陷得更深时用 `soft` 写米数。手分两种：按在门板、桌面这类面上时 0.022 米；手指能合拢握住的细杆 0.05 米，把手和方向盘 0.07 米，路过细杆 0.03 米。求解、`passed`、`motion_fit` 的自动修复和评分用同一条规则。只在一帧里出现、不到 0.04 米的陷入不报。2.1.0 及以前给按在面上的手留 0.05 米，手陷进门板 4 厘米也会通过。手对门板、桌面、玻璃这类薄于 0.12 米的物件，从手伸进去的那一面量深度，从另一面穿出来就一定不通过，并写 `goes right through`，`through` 为 true。把手、方向盘、握拳抓住的细杆和手里拿着的东西除外。角色更胖、头更大时要留余量。
- 手脚穿过自己的身体不用写盒子也会查，例如 `The left forearm is 0.09 m inside the left thigh at frame 75 (frames 75 to 81).`。查腿与手臂、腿与腿、手臂和腿与躯干和头，按平均体型估算，最多三条，通常只提示。手臂插进躯干或头 0.12 米以上、手或前臂陷进皮肤 0.08 米以上、一条腿的皮肤陷进另一条腿 0.02 米以上（大腿对大腿也算）、脚踝拧过 120 度时 `passed` 为 false，这条提示排在最前，并以 `The take fails for it.` 结尾。对应帧列入 `reviewFrames`。叉腰、插兜、扶膝、抱膝、坐着交叠双腿、站着交叉双腿这类贴着身体的姿势不报。两条手臂互相穿过、四肢之间短于 0.1 秒的、`base` 里本来就有的通常不报。底片已有的脚踝扭转会单独提示。自动脚步中两腿的关系由脚步规划自己说明。手和前臂陷进躯干另按皮肤逐帧核对：手超过 0.02 米、前臂超过 0.025 米、连续 3 帧以上就会提示，写明肚子、胸口还是后背，例如 `The left hand is 0.07 m inside the belly at frame 0 (frames 0 to 20).`。
- 写在 `pelvis`、`chest` 坐标里的手会放在皮肤上。关节坐标看不出身体多厚，叉腰、扶肚子、抱臂的手常常写进身体几厘米：引擎按标准体型的皮肤把手掌和手指推到体表，前臂靠转动手肘让出来，两个姿势之间从身体里穿过的路也会绕开。手仍贴着身体，皮肤约有 1 厘米的弹性。`result.keys.surface` 写明哪只手、哪些帧、最多移了多少米（`maxMovedMetres`），`targets` 里对应的手带 `movedToSkinMetres`，误差从移动后的位置算起。本来就在身体外面的手逐位不变。场景、物体坐标里的手和接触窗口照写的位置放，陷进身体时只提示。要完全照写的数值，写 `"surface": false`。
- 规则 64 下，坐地、躺地写 `support:["pelvis@ground"]`，坐在名为 `bench` 的座面上写 `pelvis@bench`。骨盆高度取决于这个姿势下的皮肤。伸腿坐地可先写离地 0.19 米。写低了，或离接触还差 8 厘米以内，会贴到支撑面上。更远时保留间隙，回执会说明没碰到。`keys.supportNotes` 给出写的高度和调整后的高度。保持支撑的各个姿势都写上支撑，脚和撑地的手写够得到的世界坐标，让膝肘跟着弯。
- 滑上座面时，骨盆可提前约 10 帧抬高。起身时，抬高的部分可以延续到最后一个坐姿之后。坐着拿低处的东西时，躯干可以按调整后的坐高再往前倾，让手够到物件。
- 手掌撑地写 `left-hand@ground`，手指张开，写 `palm:[0,-1,0]`。肘撑地写 `left-elbow@ground`，右边同理。闲手可从身侧或肩后绕过障碍，两条路都不通时保留写的路线。
- 跪地写 `left-knee@ground`、`right-knee@ground`。骨盆可抬高，让膝盖朝前、脚留在原处。盘腿坐时，增大 `leftFoot.swivelDegrees` 和 `rightFoot.swivelDegrees` 可以打开双膝。膝盖离地的距离见 `keys.supportNotes`。仰卧时头部悬空，这里也会提示可试的 `head.pitchDegrees`。
- 不论写了什么支撑，都用全身皮肤核对 `groundMetres`。陷入地面超过 2 厘米且连续 4 帧会提示部位、深度、帧段和可尝试的高度。超过 4 厘米即使一帧也不通过。身体贴地滑动另报。没有机构也没人拿的物件按自己的关键帧移动时，回执可提示帧号和最近的手相距多远。几何检查通过时，交互评分仍可能低于 60 分，这时首行会说明最低的分项。

### 互动对不对：读 `interaction`

`result.keys.interaction` 像动画师那样看整段动作，从落盘的文件重新测量，不影响 `passed`。带物件的动作按它循环修改：

- `score` 是 0 到 100 的总分，算法与 2.1.0 相同，新旧动作可以直接比。`scoreV2` 从 2.1.1 起有，另外计入后来新加的检查：手陷进表面，脚滑（`foot_slide`、`foot_skate`），从 2.2.0 起还有骨头绕自身乱转（`bone_spins`）和膝盖拧过头（`joint_kneeTurn`）。`worst`、`counts` 也按 `scoreV2` 的规则。比较时写明用的是哪一个。`scores` 和 `scoresV2` 按类给分，没有这类内容时为 null：`clearance` 身体与物件，`selfClipping` 身体各部位互相穿过，`grip` 手怎样握，`parts` 门、抽屉等会动的部件，`effort` 发力与起坐，`support` 靠什么支撑，`joints` 关节范围，`flow` 节奏与平滑，`eyes` 视线。
- `joint_ankle` 量的是脚相对小腿的角度。勾脚尖为正（`bent up`，上限 45°），绷脚尖为负（`stretched`，下限 −70°）。`scoreV2` 按这个方向计分。`score` 保留原算法。已保存的报告按各自记录的规则核对。
- 所有判据的数字都在引擎目录的 `motion_rules.json` 里：手能陷多深、关节能弯多少、每种问题从多少算提醒或错误、分数怎么算。求解、`passed`、自动修复和评分都读这一份；只有由 `motion_analyze` 的 `craft` 测量的几种问题（表里有注明）界线在代码里。`kimodo_info` 的 `rules` 给出它的位置、版本和校验值。别的程序请直接读这个文件，不要照抄数字。报告里的 `result.keys.rules` 是它所依据的版本，版本变了，同一个动作的结论就可能不同。
- `worst` 最多列三条，给出 `severity`、帧段、最严重的一帧、`value`、`expected` 和 `fix`。规则 6 起，照抄改法前先看 `tried`。有 `from`、`to`、`unit` 表示在副本上试解后，问题消失或至少减轻三分之一，且没有新增或加重错误。`from` 和 `to` 记录改动前后超出 `expected` 范围的量，回到范围内记 0。数值在生成动作时测得，之后核验文件时不会重复试解。试改无效时只说明结果。`"tried": false` 表示没有验证通过的改法，包括时间用完或只有成片的情况。全部试解共用约一次求解的时间，最多十秒。`next` 再给最多六条。其余用 `motion_analyze` 取。
- `margins` 是头、腿、躯干离最近物件的空隙，为 0 表示碰到。人过车门上沿时头顶通常留 14 厘米左右。
- 门这类部件：没有手、身体推着它就不能起动或加速，松手后只能均匀减速，关门边缘速度约 1.0 到 1.2 米每秒，2 米以上算摔门。由弹簧、电机或重力带动的，在 `objects` 该项写 `"mechanism":{"powered":true}`。
- 手：掌心到把手表面 3 厘米以内，把手横过手指（夹角 50 到 90 度），手指合拢，先握住 3 帧以上门才动，伸手时先张开再合。要检查握法，把手得作为 `kind: "handle"` 的物件写进 `obstacles`。手按请求给它的位置来查：手掌张开按在 `door-panel` 上，就看它贴没贴住门板、朝没朝向门板，不管旁边有没有把手。
- 脚踩着地还在平移超过 4 厘米写作 `foot_slide`，没抬脚就换了站的地方写作 `foot_skate`，超过 15 厘米算 error。按脚的高度判断，拖得再快也看得出来。原地走的循环、站在会动的物件上被带着走不算。后来上了台子、台阶或车内地板，在上面滑也算（2.2.0 起），前提是它写在 `obstacles` 里或属于会动的物件。
- 手抓着东西时，手腕总弯曲不超过人能做到的角度，请求自己用 `wristDegrees` 或 `wristSideDegrees` 弯手腕时也一样。只有被修改的旧动作里本来就折过头的手腕保持原样。门转得太多时，手先在把手上转，掌心位置不变。
- 手、脚或头在一两帧里换了地方，或在几帧里从静止冲到静止，写作 `pose_jump`，看起来像剪断了一样：两个姿态隔开些，或去掉一个。写了 `hit` 的打击和抛接不算。它是 error，但不影响 `passed`。
- 上臂、前臂、大腿或小腿绕自身来回乱转，下一节骨头却没有跟着转，写作 `bone_spins`；膝盖绕小腿拧过头，写作 `joint_kneeTurn`。这时每个关节的位置都对，火柴人和关节误差都看不出来，带皮肤的角色会闪或拧成麻花。
- 规则 6 下，新动作中写 `"rightHand":{"relax":true}`，弯腰时手臂也向下垂。开了 `layers.alive` 的空闲手臂也一样。靠近膝盖、地面或座椅时，手肘会弯曲让开。身体移动时，掌心在指定的 `position` 和随身体变化的自然下垂位置之间过渡。编辑底片时，`relax` 仍回到底片。
- 规则 64 下，弯腰超过 20 度时，写在低处的闲手可以跟着肩膀走。只写一帧或全程弯腰都适用，位置可以用世界、骨盆或胸部坐标。空间足够时，掌心朝内，手垂在肘的略前方。`keys.idle` 列出哪只手、哪几帧跟着肩膀走。这些帧的目标按新的下垂位置核对。
- 接触、抓持、检查、目标、手势和文字写明的任务优先。手掌搭在物体表面或坐着时平放在大腿上，会留在原处。要固定手的位置就写 `contacts`。要让手臂自然下垂，可直接写 `"leftHand":{"relax":true}`，不用给位置。
- 开了 `layers.alive`，闲手和搬东西的手可以在关键帧之间随呼吸微动。两只空闲的手臂摆动或收回时可以略有先后。两臂都没写时，单写 `layers.breath` 也能让手臂微动。把 `layers.alive` 设为 `0` 可关掉这些微动和时间差。
- 站立、弯腰或下蹲时，空闲手臂偏离竖直向下超过 60 度会报 `idle_arm`。可用 `position` 把手掌放在肩下或大腿上。手臂一直弯在身后写作 `arm_behind`，完全不动写作 `frozen_part`。
- 起身时骨盆离座那一刻重心要在脚上方，坐下时骨盆碰到坐垫的速度 0.3 到 0.7 米每秒。支撑、关节、停顿、僵住的手臂和躯干、一帧内的跳动也在其中。
- `base` 已有的问题不算作这次编辑的错误。

任何人体 NPZ 都能这样查：`motion_analyze` 传 `"interaction":{}`。关键姿态作业和由它拼接、循环的结果自带场景；别的片子用 `interaction.scene` 给出 `obstacles`、`objects`、`contacts`、`supports`。`"interaction":{"all":true,"category":"parts"}` 列出这一类全部条目。需要 30 帧每秒。

阈值在 62 段模型生成的片子上校准过，这些片子没有场景，中位分数 100。没有场景时坐姿、靠墙只提示「身体靠在没有说明的东西上」。它是线索，不是验收：分数高的动作仍要用 `kimodo_review` 看。

### 车、门、椅子：写名字，不写坐标

确认 `kimodo_info.rlink.capabilities.kits` 列出了预设名后，请求里可以写 `kits`。引擎按预设搭好这件东西的实心形状、会动的门和一批有名字的地点，姿态直接写这些名字。同一份姿态因此能换到别的车上。

```json
{
  "kits":[{"preset":"sedan"}],
  "frames":60,
  "poses":[
    {"frame":0, "name":"站在门边看着把手", "support":["left-foot@ground","right-foot@ground"], "pelvis":{"position":["handle-outside+0.4",1.0,"handle-outside-0.34"],"yawDegrees":-50}, "leftFoot":{"position":[0.55,0,-0.46],"yawDegrees":-40}, "rightFoot":{"position":[0.36,0,-0.7],"yawDegrees":-58}, "head":{"lookAt":"handle-outside"}},
    {"frame":14, "name":"左手握住外把手", "support":["left-foot@ground","right-foot@ground"], "pelvis":{"position":[0.36,0.98,-0.49],"yawDegrees":-50}, "spine":{"leanDegrees":20,"sideDegrees":5}, "leftHand":{"anchor":"handle-outside"}},
    {"frame":32, "name":"门已经带开，松手", "support":["left-foot@ground","right-foot@ground"], "pelvis":{"position":[0.5,0.985,-0.47],"yawDegrees":-32}, "spine":{"leanDegrees":11,"sideDegrees":5}, "leftHand":{"anchor":"handle-outside"}},
    {"frame":38, "name":"手收回身边，让过门", "support":["left-foot@ground","right-foot@ground"], "leftHand":{"space":"pelvis","position":[0.34,0.12,0.22]}},
    {"frame":50, "name":"站直", "support":["left-foot@ground","right-foot@ground"], "pelvis":{"position":[0.46,1.0,-0.52],"yawDegrees":-30}, "leftHand":{"relax":true}}
  ],
  "objects":[{"name":"door","drive":{"strokes":[{"to":"stop","startFrame":18,"endFrame":46}]}}]
}
```

- `preset` 有 `sedan`、`compact`、`suv`、`pickup`、`sports`、`supercar`、`van`、`house-door`、`cupboard`、`drawer`、`chair`、`stool`、`ladder`、`motorbike` 和空的 `custom`。车的 `side` 选用哪一侧（默认左，即左舵车的驾驶位），`row` 选前后排，`steering` 写方向盘在哪边。`position`、`yawDegrees` 把它摆到场景里。
- 它自己的方向永远是：x 离开它（用的那一侧），y 向上，z 朝它的前方。车的原点在地面、外蒙皮、坐着的骨盆旁边。用右侧时整件东西是镜像的。
- 尺寸写在 `measures`，单位米，高度从地面量，写错名字会列出全部。引擎里量好的空物体或插槽写在 `sockets`：`{"engine":"unreal","points":[{"name":"Seat","position":[…]}, …]}`，关着门量，至少要有 `seat`（坐垫没人坐时的顶面）和 `handle-outside`、`sill`、`hinge`、`door-edge` 中的一个，最好再给 `ground`、`roof-edge`、`wheel`、`pull`、`floor`。`motion_editor_inspect` 目前读不到这些插槽，请在引擎里抄出坐标。
- 手、脚、骨盆写 `"anchor"`，视线写 `"lookAt":"pull"`。手的手指、拇指方向和跟着哪个部件走都由地点带来，旁边写的字段优先。`offset` 按这件东西的方向挪开几厘米，`hover` 停在它前面。两者都要和 `anchor` 一起写，旁边是 `position` 时会被拒绝。位置的三个分量也可以写成 `"sill+0.35"`、`"0.5*sill+0.5*seat"` 这样的和，此时三个分量都按这件东西的方向算。
- 说到这只手的相邻两个姿态写同一个地点，就自动成为接触窗口，手在抓住前 4 帧张开、松开后 4 帧离开。中间要松手，给它写一个别的去处。
- 提交时名字当场换成数字：作业的 `request.json` 里 `args` 是普通请求，`authored` 是原来的写法。

车的地点：`handle-outside`、`door-edge`、`door-panel`、`door-ledge`、`pull`、`release`、`hinge`、`seat`、`cushion`、`seat-edge`、`sill`、`sill-inner`、`floor`、`foot-rest`、`pedal-gas`、`pedal-brake`、`wheel`、`wheel-left`、`wheel-right`、`wheel-top-left`、`wheel-top-right`、`wheel-top`、`wheel-low`、`dash`、`roof-edge`、`belt`、`ground`、`front`，带踏板的有 `step`，高车有 `grab`。房门：`handle`、`handle-far`、`push`、`push-far`、`door-edge`、`threshold`。椅子：`seat`、`seat-edge`、`back`。梯子：`rung1` 起给手，`tread1` 起给脚，`rail`。写错名字时会列出全部。

### 门由手带动

`objects[].drive` 代替手填的角度。`strokes` 逐次写从哪一帧到哪一帧、开到哪里：度数（滑动件是米）、`open`（开到头）、`closed` 或 `stop`（第一个自己停得住的位置，不是开到头）。数字从关严算起，正负号要一致，最大到 `limit`；要甩到另一侧的门改用 `keys`。手从写了某个 `anchor` 的第一个姿态握到连续写着它的最后一个姿态，所以松手前的那个姿态也要写上这只手。引擎用这些接触窗口判断什么时候有人推拉它，按 `mechanism` 的重量、摩擦、限位和锁算出每一帧：有手才加速，松手后只会慢下来，进限位被卡住，关到底锁上并轻轻回弹。不写 `endFrame` 就按 `style`（`gentle`、`normal`、`brisk`、`slam`）对应的力气算时间。没有预设的门自己写 `origin`、`axis` 和 `"mechanism":{"kind":"hinge","kilograms":25,"lengthMetres":0.9,"limit":95}`。站着拉门时骨盆会顺着用力的方向偏几厘米，不要时写 `"brace":false`。手填 `keys` 照旧可用。

`result.keys.parts` 逐个部件给出最大开度、峰值速度、手速、牛顿数、关严的帧。手填的角度也照样查，做不到的写进 `flags` 和 `warnings`：没碰就自己动（`moves by itself`）、松手后还加速、凭空停住（`stops dead`）、拖着手走、坐着单手超过 80 牛或站着超过 120 牛、到锁口太慢关不严。由电机、弹簧或自重带动的写 `"mechanism":{"powered":true}`。

### 一套动作配很多款车

`motion_fit` 把一次做好的表演改到别的车、门或椅子上，一次最多 12 款：

```json
{"example":"enter-driver-seat-car", "kits":[{"preset":"suv"},{"preset":"sports"},{"preset":"sedan","side":"right","steering":"right"},{"preset":"compact","measures":{"sillHeight":0.42}}]}
```

- 来源三选一：`example` 写范例名，`source` 写某次 `motion_keyframe` 作业的 `jobs/<id>/motion.npz`，`request` 直接给整份请求。来源全是裸坐标时，用 `from` 说明它是按哪款车写的。
- 写了名字的部分准确落在新车的同名地点。裸坐标由旁边的东西带着走：坐着跟座椅，踩着跟身体，靠近门槛、车顶的跟着它们，离得远的不动。座椅越高脚站得越近，靠背越躺人越往后靠。路变长一成以上的那几段会给更多帧，门按新车的重量重新算。
- 然后每款照常求解、检查，碰到或够不到时自动修，最多 `rounds` 轮（默认 10）：多低一点头、挪骨盆、抬脚、换站位、转膝和肘。每一处只留下真正变好的改动。
- 用另一侧的门时整套左右镜像。副驾没有方向盘和踏板，手改扶仪表台、坐稳后放在腿上，脚放地板。
- `result.takes` 逐款给出 `passed`、`verdict`（`passed` 原样可用，`adjusted` 修过，`not possible` 做不到）、`changes`（改了什么、改了多少、哪一帧）、`retimed`、`reason` 和主要警告。范例带有别的进法时（低车先坐下、皮卡踩踏板），主范例不合适会自动换，写在 `variant`。
- 每款是 `jobs/<id>/01/motion.npz`、`02/…`，旁边的 `request.json` 是可以直接交给 `motion_keyframe` 继续改的请求。要导入编辑器，先用 `motion_compose` 导出这一款。做不到的一款不影响其他款，作业仍为 done，回执的 `fit_takes` 写明通过了几款。请求点名了某款车根本没有的地点时，那一款不出文件，列在 `result.notMade`，写明缺哪个地点。
- 款数多时要等。几款按顺序一款一款做，中途取消时，已经做好的几款文件还在。作业还在算，`kimodo_status` 的 `ready` 就已经列出做好的几款，`stage` 估计还要几分钟；`path` 可以马上交给 `kimodo_review`。

`passed` 只说明接触、够得着和不穿模。好不好看写在同一行：`score` 和 `scoreV2`（0 到 100）、`counts`（error、warning、note 各几条）和 `worst`（最该改的三条，带改法，与 `result.keys.interaction` 相同）。通过的一款也可能有一只手在一帧里跳出去，用之前逐款读 `worst`。低于 80 左右或有 error 时，按 `worst` 改请求再改配一次。换车后顺序和轻重没变才算好，仍要逐款看预览。

### 接着上一段做

`continues` 从另一次作业的某一帧接着往下做：

```json
{"continues":{"source":"jobs/<id>/motion.npz","frame":155}, "frames":60, "poses":[{"frame":30, "name":"先看向车门", "head":{"lookAt":"release"}}]}
```

- 第 0 帧就是那一刻：身体站在原处，手脚留在原来碰着的东西上，门开着多少还是多少。`kits`、障碍物和物体照搬那次的，自己写了就用自己的。`frame` 不写取最后一帧。
- 自己的姿态从后面的帧开始写，第 0 帧不能再写 `pose`、`pelvis` 或 `spine`，写了会被拒绝。那只手接着握同一处时，在下一个姿态里再写一次同一个地点，它就一直握到那里。
- 接着握东西的手臂会重新求解，手掌不动，手肘和肩可能差几厘米。两段用 `motion_compose` 接起来时写 `"blendFrames":8`。

### 角色比标准骨架高或矮时

导入时，整段动作连同位移会按目标角色的腿长缩放。物体尺寸固定时，按标准骨架做的动作就会对不上：1.12 倍的角色坐进同一辆车，会偏出十几厘米。

- 先用 `motion_editor_inspect` 看项目的 `characterScale`（Godot 角色），或看上一次导入结果里的 `characterScale`（UE）。
- 把它写进 `motion_keyframe` 的 `characterScale`。骨盆、手脚、物体和障碍物的坐标照常写场景里的真实米数，引擎负责换算，`body` 和 `clearance` 也按真实尺寸报告。骨盆高度要按这个角色写，站直约为 1.008 乘以比例。
- 同一个动作给不同体型的角色用，要分别生成。手臂、躯干比例与标准骨架差别大时：导入 UE 或 Godot 角色时，碰着、握着东西或搭在自己身上的手会放回原位，结果的 `hands` 写明还差多少米，通常在 0.02 米以内，手臂够不到时更大。搭在身上的手还会按这个角色自己的皮肤保持同样的距离，胖瘦不同也贴在体表，见 EDITORS.md。衣服、腰带等单独的模型没有蒙到骨架上时不算在内，最后以引擎里的画面为准。

### 节奏和走向

够得着、没穿模，不代表动作对。下面几条不影响 `passed`，但会写进 `warnings`，出现了就该改：

- `result.keys.rhythm.spread` 是动作节拍间隔的离散度，节拍太少时没有这一项。明显偏低时会提示 `rhythm may be too even`：每一段都差不多快，看起来又慢又匀；表演类动作多在 0.45 以上。让决定性的动作更快，其余的停一停或互相重叠，并把总时长和配方对一下。走路、挥手、敲钉子这类重复动作本来就均匀，可以不管。
- `motion_plan` 的 `even_timing` 在制作之前就指出关键姿态排得太匀。
- `walks sideways`：身体朝一边、却往另一边横着走。先转身，再朝前走。确实要横移或保持架势时，在姿态名里写明「横移」或「side step」，规划就不再拦。
- `looks stiff`：`ballistic` 里双脚起跳的一段，按交付后的动作逐项量：起跳前有没有下蹲、蹲着时上身是否直立或重心落在脚踝后面、手臂有没有摆、离地时膝盖蹬直没有、落地后骨盆有没有继续下沉。一次跳跃一条提示，写明缺什么、哪一帧该补什么。助跑跳、单脚跳、连跳、从高处落下、被击飞、手撑或手抓着东西、用 `base` 改的片段和不到 8 帧的小跳不查；握着东西的手不要求摆。
- `motion_plan` 的 `stiff_jump` 在制作之前就指出缺下蹲、蹬直或落地缓冲的姿态，只是提醒，不拦。照 `jump-vertical-land` 配方和 `burst` 指南补上。
- `motion_plan` 会指出进出座位先动错的腿：往哪边出去，哪边的腿先动；从哪边进来，哪边的腿最后收。

### 走路和转身：不用逐步列脚

姿态里写 `"move":"walk"` 或 `"move":"turn"`，引擎会在到下一个姿态之间自动交替落脚：哪只脚先迈、落在哪、抬脚跟、空着的手反向摆动。只需给出起点和终点的骨盆位置与朝向，中间要拐弯时再加一个只有骨盆的姿态。

`move` 写在**出发**的姿态上，说的是身体怎样离开它。写到了到达的姿态上，规划和结果都会指出该挪到哪一帧。

- 骨盆、朝向和两只脚一起规划：脚跟先着地，后脚推蹬，起步从上一次放脚的位置开始。后退时前脚掌先着地。
- 从站稳到走两米再站稳，标准体型先试 110 帧（约 3.7 秒）。路程更长时，按 1.15 秒加上每米 1.25 秒估算。写了 `characterScale` 时，先把路程除以它。后退每米约 30 帧。
- 规则 64 下，普通前行先把重心移向支撑脚，第一步抬得低。起步加速留约 1 秒，减速停稳留约 1.4 秒。时间紧就缩短这两段，保留写好的帧，太赶会提示通常需要多久。脚跟落地后不久骨盆前移最快。承重的膝盖稍屈，身体经过支撑脚时再伸直。
- 不写 `steps` 和脚的位置时，引擎自动安排步长。身高 1.75 米的人以普通速度走，一步约 0.61 米。步长随 `characterScale` 缩放，走得慢就迈得小些，路程允许时两端的步子也短些。最后收脚时贴近地面。
- 只要腿够得着，又能满足写好的支撑，拐弯和改变骨盆高度时仍有走路的节奏。迈步一侧的胯稍低，胸口向支撑腿一侧倾，每次落脚后稍向前点，颈部随之调整，视线保持平稳。手有目标或拿着东西时幅度减小。
- 双脚收拢后留约半秒，让膝盖伸直、骨盆升起。接着压低身体、向下伸手或开始其他动作时，起身会受限。要保留写好的站立高度，设 `layers.upright` 为 `false`。
- 写了前倾或侧倾，胸口仍会对着胯转。起点和终点的 `spine.twistDegrees` 定那一刻的转角，最后一步逐渐转到终点的角度。要自己控制整段路的转角，在这段路中间的姿态写 `twistDegrees`，写 0 也算。
- 转身时朝转向那一侧的脚先打开，另一只脚绕过去，两脚不会互穿。一边往斜后方走、一边转过 135 度以上时，腿必然交叉，`warnings` 会写 `One leg passes through the other`：先用 `"move":"turn"` 原地转好，再往前走。
- 走过去再退回来、或者向前走改成横移时，身体会在中间那个姿态停稳，双脚站好再往回走。给两段各留起步和停稳的时间。
- 中间的姿态只写一只支撑脚时，身体经过那一帧时由那只脚承重。安排不了会在 `warnings` 里说明。
- 跳跃、跑、滑、骑之后接走路，脚从身体落地的地方起步，不用补写脚的位置。
- 走路的一端要转身 40 度以上、边走边转会让一个膝盖穿过另一条腿时，引擎会改成走到位再原地转（或先转再走），中间自动加一个姿态。时间不够就保持原样，并写 `One knee passes through the other … Give both about N frames.`。
- 途中只转头、动手或弯腰的姿态不用写骨盆和脚，脚步照常排，它只管自己写的部位。写了骨盆朝向、脚的位置或 `"ease":"hold"` 的姿态仍是路上的一站，要写 `pelvis.position`。
- 要让一只脚提前站定，写明接触开始帧。引擎会尝试换脚起步来满足接触。脚仍在动时，查看漂移量，把接触开始帧往后移。
- 走到后马上要伸手，写明手到达的帧和位置。时间紧时，手会在最后几步开始伸出。要让手先垂下，在走完那一帧给这只手写 `"relax":true`。
- 下一个姿态只写了一只支撑脚时，会用那只脚到位，另一只脚尖点地留在后面。已写好的脚和手不会被改动。
- `result.keys.steps` 列出每次落脚的帧号。`result.keys.detours` 只在需要时出现，列出手臂改走近路的帧段，看一眼那几帧即可。复核时会重新求解，只有直走真的会甩臂的帧段才算数。
- 脚站定以后仍可以改膝盖朝向：后面的姿态给同一只脚写 `swivelDegrees`，脚不动，膝盖打开。手握住东西时手肘同理。
- 两三步也这样写，不要手摆：手摆的脚容易在几帧里窜出去，手臂也常常忘了动。`warnings` 会写 `foot shoots` 和 `Both arms hang still`。从规则 63 起，两只手量到都贴着同一件有形状、跟着人走的东西时，不再提示手臂没摆。手垂着碰到裙子，或沿着不动的扶手滑过，仍会提示。
- 只用于几步路的靠近、转身和退开，奔跑见下一节的 `"move":"run"`。较长的行走和上下坡仍建议用 `kimodo_generate` 生成后拼接。

常见错误会在排队前用一行说明，例如 `poses[1].frame is 60 but the clip has 60 frames (0 to 59)`。`expectedSources` 和 `idempotencyKey` 的用法与 `motion_compose` 相同。默认只输出 NPZ 主件，导入 Blender 或 Godot 前传 `"blender":true`，导入 UE 传 `"unreal":true`。引用的来源若是从视频估算的姿态，结果会继续标记为估算来源。

### 打击、腾空、抛接和奔跑

确认 `kimodo_info.rlink.capabilities.hits`、`objectFlights` 和 `runGait` 存在。下面这些以前要靠很多个姿态手工凑，现在各写一个字段。

**打击：在命中的那个姿态写 `hit`。** 手、脚或武器正好在这一帧最快，骨盆比手早 2 帧、胸早 1 帧到位。

```json
{"frame":41, "name":"剑劈中木桩", "support":["left-foot@ground","right-foot@ground"], "rightHand":{"position":[-0.05,1.1,0.62],"thumb":[0,0.2,1]}, "hit":{"kind":"bounce","pauseFrames":3}}
```

- `"hit":"through"` 砍过去，`"stop"` 停死在硬物上，`"bounce"` 弹回一点再走。要细调时写成对象：`pauseFrames` 是命中停顿（0 到 12，刀剑 2 到 4，重击 4 到 8，不能和 `base` 一起用），`recoilMetres` 是弹回的距离，`joltDegrees` 是自己躯干被震多少，`leadFrames` 是骨盆提前几帧，`part` 指明是哪只手脚或哪件东西。
- 停顿占用到下一个姿态的时间，下一个姿态至少留 `pauseFrames`+2 帧。命中只写一个姿态，不要为停顿再写一个相同的姿态。
- `result.keys.hits` 写明落在哪一帧、每秒多少米、全程最快是多少。命中前就慢下来时 `warnings` 会说。

**腾空：重心走抛物线。** `ballistic` 里现在是全身重心按重力走，收腿、摆臂时骨盆相对重心移动，和真人一样。旧的算法（骨盆走抛物线）写 `"about":"pelvis"`。

- 空翻、转体、被击飞写 `"turn":"free"`：身体按收紧和舒展自己变快变慢，角动量守恒。起跳和落地两个姿态的骨盆角度算数，中间姿态的角度不用写，手脚写在 `pelvis` 或 `chest` 坐标里。`pitchDegrees` 从 -8 到 -342 就是转 334 度的后空翻。不写 `free` 又没有中间角度时，这样的两个角度按 350 到 10 的规则走短边，只转 26 度，`warnings` 会指出。

**抛、接、掉落、弹跳、扎住：`objects[].flights`。** 东西离手后按重力飞，不用再给它写 `keys`。

```json
{"name":"ball", "points":[0,0.04,0],
 "held":[{"joint":"right-hand","startFrame":0,"endFrame":20,"snap":true}, {"joint":"left-hand","startFrame":44,"endFrame":90}],
 "flights":[{"startFrame":20,"endFrame":44}]}
```

- 两段 `held` 之间写 `startFrame` 和 `endFrame` 就是抛给另一只手：引擎算出需要的速度，抛的那只手在松开时自动带上这个速度。松手后 2 到 3 帧再写一个顺着抛出方向的手的姿态，手才有随挥。
- 有 `to` 时在 `endFrame` 到那里，加 `"stick":true` 就扎在那里。没有 `endFrame` 时带着手给它的速度飞出去，落在地面或障碍物顶上，弹跳、滚动、停住。`bounce` 是每次弹起保留的速度比例。
- `turning` 写 `along` 时尖端顺着飞行方向（长矛、箭），`spinDegreesPerSecond` 让它自转（飞刀、斧头）。
- `head.lookAt` 可以写物体的名字，头会一直看着它。

**奔跑：`"move":"run"`。** 和走路一样，只写起点和终点的骨盆，脚步、腾空、摆臂、前倾、过弯时向内倾由引擎排。

- 从站立起跑并跑到停住：每秒 3 到 5 米，起步约 1 秒多，停下约 1 秒。速度由距离和帧数决定，`warnings` 会指出快过短跑或慢成走路的地方。
- 片段一开始就在跑，或结束时还在跑：在那一端只写一只支撑脚，或者写 `"flow":{"start":true,"end":true}`。紧挨着 `ballistic` 或 `"move":"jump"` 的一端也算在跑。
- 想让某只脚在某一帧落地（例如起跳脚），中间加一个只写骨盆和那一只支撑脚的姿态。
- 途中的姿态自己写了脚的位置，或者途中有 `ballistic` 时，`run` 仍只是说明，和以前一样。

**其他。** `"pose":{"source":"jobs/<作业ID>/motion.npz","frame":50,"place":true}` 连同位置和朝向一起取来，用于接着上一段往下做。站着转身的脚默认绕前脚掌转，写 `"pivot":"heel"` 改为绕脚跟。一个请求最长 1500 帧（50 秒）、160 个姿态，更长的用 `motion_compose` 接起来。

**旧请求的结果有这些变化。** 字段含义不变，同一份请求重新制作时：

- 手的朝向和手里的东西经过中间姿态时继续转，不再每个姿态顿一下。要停在那里写 `ease`。
- 手经过一个写成世界坐标的中间姿态时，随身体一起过去。手在那里碰着东西、是第一个或最后一个姿态，或相邻姿态写了同一位置时，仍停在原处。
- `ballistic` 里走抛物线的是全身重心，中间姿态的骨盆会偏开几厘米到二十几厘米。要旧算法写 `"about":"pelvis"`。
- 物体在第一次被拿起之前停在原处，不再提前向后面的关键帧移动。
- 手肘会避开障碍物和躯干，前臂在松手之后多用几帧转回来。
- `warnings` 先列够不到和错位，再列表演方面的提醒。
- 伸手够远处或挥击时，锁骨最多每帧转 3 度，不再在命中前一帧抖一下。
- 姿态本身穿进物体或身体时，默认的呼吸和重心晃动照常保留，不再因此整段关掉。只有呼吸和晃动自己造成的穿插才让它们收小。

### 用关键姿态引导模型补中间

手工姿势准确，模型的中间动作更自然，两者可以组合。最省事的做法只有两步：

1. 用 `motion_keyframe` 把关键姿态调到通过。
2. 姿态通过后，`kimodo_status` 会在 `result.keys.next` 里提醒这一步：把同一个请求再发一次，加上 `"between":{"text":"A person waves with the right hand."}`。引擎先解出姿态，通过了，或只剩 5 厘米以内的小毛病，才请模型画中间，再取画出动作的一半、去掉快抖，套回姿态上：步子和脚照原样，手在写了位置、碰着东西或两个姿态之间停住的帧回到原位，拿着的东西跟着上身走。套完照原请求检查一遍。过不了就在出问题的那几帧少用一些模型，还不行就保留只有姿态的那版。`result.keys.between` 写明用上了没有、用了多少、每个样本得了几分。

几件事先后做，`text` 写成 `[{"frame":0,"text":"…"},{"frame":84,"text":"…"}]`，每段至少 30 帧。`samples` 是画几个来挑，默认 2。需要安装动作模型，要几分钟；姿态还差得多时不会去加载模型。带着小毛病画的，毛病原样留着，`passed` 仍是 false，照提示改好再发一次。双手拿着的东西，手的位置写在那件东西的坐标里，两手才不会跟着上身错开。不能和 `base` 或 `draft` 一起用。

`kimodo_generate` 和 `between` 逐层读取文字模型。除了动作模型，建议再留约 4 GiB 可用内存（Windows 上含分页文件）。同一批里几句话一起读，改动作时重复的句子可以复用工作室里缓存的结果。

想自己挑样片时分开做：

1. 用 `motion_keyframe` 把关键姿态调到通过并审片。
2. 把 `result.keys.fewerPins` 交给 `kimodo_generate`。`result.keys.segments` 给出对应时长，只需填入英文动作描述。
3. 把选中的片段写成 `between.source`，再发一次第一步的请求，同样只取它的一半。也可以把它作为 `base`，用一次新的 `motion_keyframe` 写完手的位置、落脚点和坐下时的骨盆位置，躯干和头只在需要特定角度时写。

`fewerPins` 从全部关键姿态里按快慢挑出要钉的：普通动作每 15 到 30 帧一个，快的部分每 5 到 8 帧一个，手脚接触和松开的姿态优先。`motion_plan` 的 `method.pins` 在动手前先给出估计。每个姿态都钉（`result.keys.pins`）时，结果几乎是手键动作的复制，往往更抖；只钉首尾时，模型会走捷径。实测六段动作，间隔 30 到 45 帧时离手键姿态 20 厘米，15 到 30 帧时 8 到 12 厘米，5 到 8 帧时 4 厘米。

```json
{
  "segments":[{"text":"A person leans forward and presses a bell on a table, then stands up straight.", "seconds":2.0}],
  "pins":[{"source":"jobs/<关键姿态作业ID>/motion.npz", "type":"fullbody", "frames":[0,13,27,44]}],
  "samples":4, "review":true
}
```

模型只在这些帧靠近给定姿势，两个姿势之间不保证手脚接触，也不知道车门和门槛在哪里。生成后仍要审片。接触必须准确时，把选中的结果作为 `base`，用 `motion_keyframe` 在需要的帧段重新固定手脚。少于 30 帧的动作不提供 `pins`。

## 两个以上角色同台

确认 `kimodo_info.rlink.capabilities.motionScene` 为 true 后，用 `motion_scene` 把 2 到 6 个角色放进同一场（只有一个人挨打或被撞时，一个角色加 `reactions` 也可以）。每人的写法和 `motion_keyframe` 相同，也可以直接用做好的 `motion.npz`。两人之间的接触只写一行，手的位置、掌心和手指由引擎算。双方互相依赖时（握手、递东西、合抬），引擎轮流求解每个人，直到谁都不再移动，通常 4 到 12 轮。

下例可以原样提交：两人面对面握手。

```json
{
  "frames":80,
  "performers":{
    "a":{"place":{"position":[0,0,-0.42]}, "poses":[
      {"frame":0, "name":"站着看对方", "support":["left-foot@ground", "right-foot@ground"], "head":{"lookAt":"b.head"}},
      {"frame":28, "name":"上身迎过去", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,0.99,0.03]}, "spine":{"leanDegrees":7, "twistDegrees":12}},
      {"frame":72, "name":"站直", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,1.0,0]}, "spine":{"leanDegrees":0}}]},
    "b":{"place":{"position":[0,0,0.42], "yawDegrees":180}, "poses":[
      {"frame":0, "name":"站着看对方", "support":["left-foot@ground", "right-foot@ground"], "head":{"lookAt":"a.head"}},
      {"frame":31, "name":"上身迎过去", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0.02,0.99,0.02]}, "spine":{"leanDegrees":6, "twistDegrees":10}},
      {"frame":76, "name":"站直", "support":["left-foot@ground", "right-foot@ground"], "pelvis":{"position":[0,1.0,0]}, "spine":{"leanDegrees":0}}]}
  },
  "touches":[{"who":"a.right-hand", "on":"b.right-hand", "startFrame":32, "endFrame":58}]
}
```

完整示例用 `motion_guide {"example":"handshake-pass-cup"}`（握手后递一杯水）、`slip-hook-stagger`（直拳落空，侧闪后勾拳命中，对方踉跄）、`carry-crate-together`（两人合抬箱子放上托盘）、`pull-up-from-bench`（把坐着的人拉起来）和 `ride-together`（司机和乘客从两侧上同一辆车，再下车）。写法要点在 `together` 主题。

### 坐标和引用

每个角色还可以写自己的 `style`、`tempo`、`speech`、`chains`、`face` 和 `layers`，用法见下文「表演」；大家共用的 `tempo` 写在最外层。`touches` 和 `objects` 仍按帧号写。车、门和椅子写在整场的 `kits` 里，见下文。

每个角色都按“独自站在原点、面朝 +Z”来写，`place` 再把这个人摆到场景里。`objects`、`obstacles` 和 `space` 为 `scene` 的位置用场景坐标。除此之外：

| 写在哪里 | 可以写什么 |
|---|---|
| `head.lookAt` | 坐标，或 `b.head`、`cup` 这样的名字，对方走动时视线跟着走 |
| `leftHand` 等的 `space` | `b.right-forearm` 这类对方身上的位置，或东西的名字 |
| `pelvis.space` | 被抱、被背时写 `b.chest`，整个人跟着对方走 |
| `objects[].held[].joint` | `a.left-hand`。换手写两段，前一段的 `endFrame` 等于后一段的 `startFrame`。两人合抬写 `a.shoulders+b.shoulders` |

身体上的位置有：`head`（两眼之间）、`forehead`、`chin`、`neck`、`back-of-head`、`chest`、`breastbone`、`upper-back`、`belly`、`lower-back`、`pelvis`，以及带 `left-` 或 `right-` 的 `hand`、`wrist`、`forearm`、`elbow`、`upper-arm`、`shoulder`、`chest`、`ribs`、`waist`、`foot`、`shin`、`knee`、`thigh`、`cheek`、`jaw`。写在 `touches` 里时，它们都指皮肤上的点。写在 `space` 里时，`chest`、`pelvis` 从关节量起，`head` 在两眼之间，前臂、上臂、肘、腕、大腿、膝、小腿从骨头的中线量起，`hand` 是掌心，其余在皮肤上。

### 几个人用同一辆车

场景也可以写 `kits`，规则和 `motion_keyframe` 相同。一辆车两侧都有人用时写 `"sides":"both"`：

```json
{
  "kits":[{"preset":"sedan", "sides":"both"}],
  "performers":{
    "driver":{"kit":"left", "poses":[]},
    "passenger":{"kit":"right", "mirror":true, "poses":[]}
  },
  "objects":[
    {"name":"left-door", "drive":{"strokes":[{"to":"stop", "startFrame":18, "endFrame":46}]}},
    {"name":"right-door", "drive":{"strokes":[{"to":"stop", "startFrame":32, "endFrame":60}]}}
  ]
}
```

这辆车变成 `left` 和 `right` 两个套件，车顶、地板和仪表台只算一份。写了 `kit` 的角色按“这件东西就在原点”来写姿态，地点名不加前缀，也不再写 `place`。`mirror` 把为左侧写的姿态换到右侧，左右手脚互换，没有方向盘和踏板的座位会改用腿、座椅或地板。每扇门跟着握住它的人走，`performers[].parts` 报告它的速度、手上的力和关严的帧。`position` 和 `yawDegrees` 把整辆车连同两个人放到场景里的任何地方。`kit` 也能和 `source` 一起写：用 `motion_fit` 把一份动作配到新车的左右两侧，再把两个主动作放进同一场，每个动作带着自己的车门，`startFrame` 让一个人晚到。完整示例是 `ride-together`：两人走到车旁，隔着车顶对视，上车、关门、再看一眼、下车、关门、一起走开。

### 接触的种类

| `as` | 做什么 |
|---|---|
| `shake`、`clap`、`hold`、`clasp` | 两只手一起动：握手并上下摇、击掌、牵手、互相扣住前臂。默认在两人都够得到的中间相遇，`meetAt` 可以指定场景里的点。做好的动作里牵着的手，在两段动作各自的手的正中间相遇；两只手掌贴着，抬起的角度取两段的平均，各自往旁边偏的角度照原来的动作 |
| `rest` | 手掌贴在对方皮肤上，跟着走 |
| `grip` | 手指环住对方的手腕、前臂、上臂或小腿 |
| `strike` | 拳、掌、肘、膝或脚在 `startFrame` 全速到达 |
| `take` | 从对方手里接过东西：手从空着的一侧握上去，原来的手到 `endFrame` 才松开 |

不写 `as` 时按双方的部位推断。接触期间不要再给这只手写 `position`。

### 受击和推拉

给接触加上 `"reaction":0.6`，或者 `{"strength":0.8, "kind":"push", "direction":[0,0,1], "step":0.5}`。头、胸、骨盆依次反应，手臂甩开，力度超过约 0.4 时双脚迈步接住身体。后面的姿态照常写，会跟着这个人退到的地方走。没有接触对象的力写进 `reactions`。`result.reactions` 里有这段反应的关键姿态，要手工修改时抄回 `poses`，再去掉 `reaction`。

### 怎样读结果

- `result.touches`：每个接触的 `maxErrorMetres`、`gapMetres`、`sinkMetres`，击中另有 `arrivesFrame` 和 `metresPerSecond`，递东西另有 `changesHandsFrame`。没通过时 `why` 说明差多少、该挪谁。`strike` 自动按 `hit` 的快慢落点。手臂或腿在到达前已经伸直时速度会掉下来，`note` 会说要靠近多少。
- `result.between`：谁的哪个部位进了对方多深，按皮肤计算。写成接触的地方允许陷进约 2 厘米。骨头进了对方的躯干、头或大腿时，这一行另有 `apartMetres` 和 `towards`：前一个人至少要往哪边挪多少米。`betweenFrames` 表示动作太快，在两帧之间穿了过去。两人的起点相同会在提交时直接拒绝。
- `result.warnings`：东西离握它的手超过 5 厘米时，会给出那一帧手掌的坐标和东西该挪多少。解算完成后如果某个附带文件写不出来，动作照常交付，这里说明缺了什么。
- `result.looks`：谁什么时候看着谁，什么时候对视。
- `result.performers`：每个人自己的 `warnings`，和 `motion_keyframe` 相同。

### 审片、剪辑和交付

- 把 `jobs/<id>/scene.json` 交给 `kimodo_review`，得到 `review.mp4`、两个方向的 `sheet.png`，以及从四面拍每个接触点的 `closeups.png`。
- `motion_compose` 的 `clips` 和 `motion_loop` 的 `source` 也可以写 `scene.json`。所有人用同一个切点、过渡和位移，被过渡影响的接触会重新对准。整场只能和整场拼接，角色名和体型要相同。
- 每个角色有自己的主动作 `jobs/<id>/01/motion.npz`、`02/motion.npz`，帧数、时钟和原点相同。回执的 `performers` 给出名字、体型和起点。
- `"unreal":true` 给每个角色一个 UE 动画包，根从角色自己的起点出发。`performers[].start` 给出应放置的 `unrealLocationCm`（厘米），也有米制的 `xMetres`、`zMetres`。朝向已经在动画里，Actor 不要再转。同一帧开始播放即可保持相对位置。
- `"blender":true` 生成 `scene.blend` 和 `scene.fbx`，每个角色一副骨架，东西和障碍物也在里面。
- 用单个主动作继续剪辑、循环或导入编辑器时，只处理这一个人，和对方的接触不再重新对准。

限制：最多 6 人、1500 帧。除了 `chains` 里的头发、披风和带子，引擎不模拟衣服，也不模拟软组织和两人之间的力。抓握和受击是几何和时间上的近似。

## 表演：踩拍、说话、风格和会晃的部分

确认 `kimodo_info.rlink.capabilities.performance` 为 true 后，`motion_keyframe` 多了下面这些字段。已经做好的动作用 `motion_perform` 加风格、呼吸和余势（顶层的 `alive`）、踩拍、脸和会晃的部分。说话的手势、`listeners`、单个姿态的重音和 `shoulders` 只有 `motion_keyframe` 有。全部在 CPU 上算，几秒到几十秒。

### 活着的身体

新写的动作如果没有 `layers`，引擎会把 `"layers":{"alive":0.6}` 和 `"face":true` 写入作业的 `request.json`。在 `base` 上编辑时默认不加。要像雕像一样静止或保持瞄准，写 `"layers":{"alive":0}`。也可以分项调节，例如 `{"alive":{"breath":1,"head":0.5}}`，没写的项关闭。

- `sway` 让站着的人在两脚间慢慢转移重心。坐着时骨盆轻轻左右倾转、前后俯仰，高度不变。请写明支撑，例如 `"support":["pelvis@bench","left-foot@ground","right-foot@ground"]`。`breath` 让胸口随呼吸起伏，`shoulders` 让肩膀跟着抬起。
- 开启 `drag` 后，胸口先停，空手顺着来势多走一点再收回，两手各自轻摆。只开 `breath` 也能让空手缓缓移动。垂着的手臂、写了 `relax` 的手，以及在 `world`、`pelvis` 或 `chest` 空间里指定了位置的空手都适用。手掌必须留在原处时请写接触。双手搬同一件东西时仍一起动。
- `head` 让头在转身或伸手时先动，比胸口稍晚停下。手要去碰场景里的一个位置时，眼睛和头先看过去，肩和重心跟着走。骨盆仍按时到达。这些新增动作在首尾淡出，循环接缝也一样。接触、检查、目标和击打优先，有 `tempo` 的片段不加这些动作。
- 想先停一下再动，用 `"ease":"hold"`。想让有力的姿势保持到下一个关键帧，不加这段收势，用 `"role":"hold"`。原有的呼吸和重心移动仍可继续。只写 `holdFrames` 会延长姿势，身体仍可自然微动。

看低处时，头低到 20 度以后由眼睛分担，最多 25 度。整份请求都没写 `spine.leanDegrees` 时，胸口也跟着弯一点，最多 20 度。只要哪个姿势写了，躯干就全照写的来。`face` 写 `false` 或 `eyes` 关掉时，眼睛不动，全由脖子低头。（规则 64）

引擎保留各个 `head` 关键帧之间的动作。最后一次写头部角度后，过了下一个姿态，转身或伸手时头又可以先动。最后写的是 `lookAt` 时，头会继续跟随目标。要关闭自动转头，将 `layers.alive.head` 设为 0。

### 踩拍与重音

```json
{
  "tempo": {"bpm": 120},
  "poses": [
    {"count": "1", "name": "右胯", "support": ["left-foot@ground", "right-foot@ground"], "pelvis": {"position": [-0.09, 0.98, 0], "rollDegrees": 11}, "spine": {"sideDegrees": -17}, "accent": 0.8, "holdFrames": 5},
    {"count": "2", "like": "右胯", "mirror": true, "accent": 0.8, "holdFrames": 5},
    {"count": "2.1", "like": "右胯"}
  ]
}
```

- `tempo` 写 `bpm` 和 `firstBeatSeconds`，或者写 `beats`（每一拍的秒数，来自 `motion_listen`）。姿态用 `beat`（1 是第一拍，1.5 是后半拍）或 `count`（`"8"`、`"2.4&"`，点号前是第几个八拍）代替 `frame`。
- `accent`（0 到 1）让身体保持速度并正好停死在这一帧，随后轻微回弹。`result.keys.accents` 逐个给出停下比拍子晚几帧、最快的部位和速度。
- `holdFrames` 让姿态停住若干帧，再开始去下一个姿态。带 `move` 走、跑、跳的姿态不能同时停住，`hit` 只在到达的那一帧算一次。带 `accent` 的停住不是定格：先轻轻冲过头再回来，然后身体慢慢松一点。`like` 取回前面同名的姿态，`mirror` 左右对换。这些字段在提交时展开成普通姿态和帧号，保存的请求里只有展开后的结果。
- `motion_listen` 读 `inbox` 里的 WAV：`bpm`、`beats`、每拍强弱 `strength`、小节第一拍 `downbeats`、单个重音 `accents` 和停顿 `pauses`。拍子主要跟着低音走，镲片不会把它带到后半拍；两拍之间也很响时给出 `otherPhase`（`firstBeatSeconds` 和强弱 `share`）并降低 `confidence`，听着反了就把这个数写进 `tempo.firstBeatSeconds`。`confidence` 低于 0.3 表示没有稳定节拍。带上 `words` 时，还会给每个词的 `stress` 和 `stressMs`。

### 说话

`speech.words` 收语音工具给的词表 `[{text, startMs, endMs}]`，词里没有标点时把全文写进 `speech.text`。如意语音组件的 `timings.json` 放进 `inbox` 后可以直接写 `"source":"inbox/<文件夹>/timings.json"`，旁边的 `mouth.json` 会一起读入；对白用 `speaker` 选这个角色的台词，别人说话时他会看过去并点头（`heard`）。`startSeconds` 是录音在片段里的起点。姿态可以写 `"word":"weight"` 落在某个词上，或 `{"text":"you","nth":2,"at":"end","frames":3}`。`speech.gestures`（0 到 1）让引擎补上其余的手势：重读的词有手势，数字伸手指，"三点：甲、乙、丙"会逐个数，问句摊手耸肩，"打开""关上""安全带""等一下""走""那边"等词有自己的手势，短语结束时换人看，几句话换一次重心腿。一个站好的姿态加词表就能得到一个讲话的人。自己写了手、头或骨盆的地方，前后约半秒引擎不插入。正拿着东西、撑着或碰着场景的手不参与手势，由另一只手来做；两只手都有事时只用头和身体。边走边说或边跑边说时步伐不变，只加手和头的动作。在 `base` 上加台词时长度和身体都保持原样，只有手势和脸是新的。`speech.listeners` 写听众眼睛的位置，`speech.mouth` 收 `ruyi.voice.mouth.v1` 口型轨，没有时按拼写估计。

### 眼睛和嘴

`face` 打开时，眼睛比头早到目标，平时有小幅跳动，下巴随词开合。它们写在主件的 `LeftEye`、`RightEye`、`Jaw` 关节里。眼皮和嘴唇没有关节，写在 `face.json`：`ruyi.motion.face.v1`，通道用 ARKit 名字，数值为 0 到 1，每帧一个 float32，base64 小端。请求 `glb` 时，`motion.glb` 里的人有一张简单的脸，29 个 morph target 用同样的 ARKit 名字，在 Blender 里是同名的 shape key；换成自己的角色时按名字接上。`view.json` 的 `characters[].face` 给播放器同样的眼皮、视线和口型。

### 风格

`style` 可写 `tired`、`heavy`、`proud`、`nervous`、`exaggerated`，各 0 到 1，可以混合。它改骨盆高度、躯干、头、肩和身体旁边的手，不改时间，也不移动脚、座位和场景接触。呼吸或风格会把身体带进障碍物、把手带进头和躯干、或让手脚够不到写好的位置时，引擎在那几帧自动收小并重算，`result.keys.eased` 列出帧段和剩下的份量；你写的姿态本身碰到的地方仍照常报告。姿态里的 `shoulders`（`raiseDegrees`、`forwardDegrees`，左右分开）用于耸肩、垮肩和舞蹈里的单肩动作。

### 头发、披风、耳朵、尾巴和带子

```json
"chains": [{"name": "ponytail", "kind": "hair"}, {"name": "cloak", "kind": "cape", "length": 1.0, "wind": [0, 0, -3]}]
```

`kind` 可选 `hair`、`scarf`、`cape`、`ear`、`tail`、`rope`、`strap`，只写 `name` 和 `kind` 就有合适的尺寸。它们由做好的身体带动，受重力、空气和风影响，沿皮肤滑动，不会反过来推动身体。结果在 `chains.json`（`ruyi.motion.chains.v1`）：每个点的位置和每一节的旋转，单位米，节的 -Y 沿着它的方向，同一 `cloth` 的几条链按 `column` 并排成一块布。目标角色需要有对应的骨骼或布条来接。身体近似成胶囊，链与链之间不互相碰撞。它们和脸跟着 `motion_compose`、`motion_loop`、在 `base` 上的编辑和 `motion_perform` 一起走：脸按画面里的源帧读取，交接处渐变；头发和披风在新动作上重新算一遍，所以摆动会穿过接缝，闭合的循环首尾相接，原地循环也保留走路时的风。审片的图片和影片会画出它们。

### 给做好的动作换一种演法

`motion_perform` 收任何人形 `motion.npz`：

```json
{"source": "jobs/<id>/motion.npz", "style": {"tired": 0.6}, "alive": 0.5, "chains": [{"name": "tail", "kind": "tail"}]}
```

脚的每一步、座位和场景里的手都用 IK 放回原位，`result.kept` 给出每个部位离原位最多多少米，超过 0.01 米时 `contacts_kept` 检查为 failed。地面高度和角色大小取自来源作业，除非另写 `groundMetres`。来源作业旁边的 `face.json` 和 `chains.json` 会跟着走，请求里重新写 `face`、`speech` 或 `chains` 就换成新的，`"face":false` 去掉脸。来源是 `motion_keyframe` 作业时，它的抓握和接触自动识别，由它拼接、循环、换车得到的动作和多人场景里的角色也一样；其他动作里要贴住的手写在 `keep`。没有人写下手放在哪里时，`contacts_kept` 为 `not_verified`。带 `tempo` 时，引擎找出动作里的定点（或用 `accents` 指定），整段连脚一起微调快慢，让定点落在拍上。快慢超过约四成的定点保持原位并在 `warnings` 里说明。

## 照着视频复刻动作

确认 `kimodo_info.rlink.capabilities.follow` 为 true 后，可用 `motion_follow` 把单人视频里的动作搬到引擎骨架上。把视频放进 `inbox`，`source` 直接写它，先出草稿，不用命令行。写备注前先读 `motion_guide` 的 `video` 主题。

```json
{"source":"inbox/clip.mp4", "read":{"start":3, "seconds":20}, "effort":"draft", "cameras":[{"focalPixels":1200, "pitch":5}]}
```

- 作业先读视频，再拟合。读视频也要几分钟，进度会写读到第几秒，这时也可以取消。支持 MP4、MOV、MKV 和 WebM，最大 128 MiB，一次最多读 120 秒。
- 预计拟合会超过 60 分钟时，读之前就会拒绝，并写明可行的做法：`effort` 用 `draft`，读短一点的一段，或用 `shots` 一个镜头一个镜头地做。默认设置下，一个镜头大约到 76 秒为止。
- 文件没拷完或中间损坏时，动作只到能读出的那一秒，结果的 `note` 和 `look` 会写明读到了几秒。文件没写明长度时只读前 120 秒，也会写明。
- `read` 可以不写，那就读整段。`start` 和 `seconds` 是从哪一秒读起、读多长；`cuts` 是新镜头开始的秒数，从片头算起，不是从 `start` 算起，不写就自动找，`[]` 表示没有剪辑；`crop` 是 `[x, y, 宽, 高]`，只读画面的这一块。
- 读数存成 `jobs/<作业ID>/readings.npz`，之后每一轮的 `source` 都写它，不写 `read`。拟合失败或被取消时，它也还在，回答里会写出路径，不用重读。
- `note` 附有一条现成的 `kimodo_review` 请求，用来看点名的那一帧，也不用命令行。
- 不带模型的安装没有读视频的组件，会在排队之前说明。竖着拍的手机视频会自动转正，0.3.6 以前的读取器把里面的人读成躺着的，那样的读数要重读。

也可以照旧用命令行读，更大的视频只能这样。读数由 [motion-reference](https://github.com/wangzhe04/ruyi-motion/blob/main/motion-reference/README.md) 组件写出，把 `readings.npz` 放进 `inbox`，`source` 写 `inbox/readings.npz`：

```powershell
python -m ruyi_motion_reference read clip.mp4 readings.npz --start 3 --seconds 20
```

看过 `result.look` 点名的画面后写备注，在上一轮的基础上重新拟合：

```json
{
  "source":"jobs/<第一轮作业ID>/readings.npz",
  "previous":"jobs/<上一轮作业ID>/solution.npz",
  "cameras":[{"focalPixels":1200, "pitch":5}],
  "notes":[
    {"kind":"hand", "startFrame":40, "endFrame":55, "side":"left", "place":"behind-back", "why":"第 44 帧看得到手肘向后"},
    {"kind":"sure", "startFrame":60, "endFrame":66, "joints":["leftKnee","rightKnee"]},
    {"kind":"air", "startFrame":72, "endFrame":79, "side":"both", "height":0.06}
  ]
}
```

- 帧号按读数计，每秒 30 帧，从 0 起，`endFrame` 不含在内。`shots` 只拟合列出的镜头。
- `notes` 每次都是完整清单。带 `previous` 时也一样，漏掉的旧备注不再算数，结果的 `notesNoLongerGiven` 会列出它们。备注、镜头参数和体型都没变的镜头沿用上一轮的姿势；上一轮是草稿而这次是 `final` 时重算。新的 `facing` 与上一轮的朝向差 60° 以上时，那几帧会重新站起来再拟合，其余沿用上一轮的姿势。沿用的镜头在 `motion.npz` 里的位置和朝向接着前一个镜头：前一个重算后停在别处或转了身，它也整体跟着移动、转向，姿势不变。给了 `shots` 就只拟合列出的镜头，其他的原样沿用（草稿仍是草稿）；其中备注、镜头参数或体型已经改过的列在 `notFitted`，这次没用上的备注列在 `notesNotUsed`。
- 备注写的帧若落在两张画面之间，就用镜头里最近的一张。`points` 的像素以读视频时的画面为准，写过 `read.crop` 或用过 `--crop` 就是裁下来那一块的像素，`pictures` 命令画出的刻度也是它。同一只脚在同一帧不能既 `stand` 又 `air`。
- 拟合开始时的进度和结果的 `minutesEstimated` 给出预计分钟数，按一个空闲的核心估计。拟合占着 CPU 通道，其他 CPU 作业要等它。预计超过 60 分钟的请求会被拒绝，并列出每一批的 `shots`，照着提交即可，后一批用前一批的 `previous`。
- 一个镜头至少要有三分之一的画面能看到肩和髋，并且不少于三张（画面总共不到三张时要全部看得到），否则拒绝。
- `cameras` 的一行不写 `shot` 时用于所有没有单独一行的镜头。给出的值不动，没给的由引擎求。`pitch` 大于 0 是镜头朝上看，`height` 和 `distance` 的单位是米。
- `cameraPath` 用于镜头会动、而你知道它怎么动的片段，引擎自己不会求。给同一段影片另一次 `motion_follow` 的 `jobs/<作业ID>/lens.json`，或格式相同的文件：一个 JSON 列表，每帧一行，`{"frame":0, "eye":[0,1.2,3.6], "look":[0,1.2,2.6], "roll":0, "fov":58.6}`。每秒 30 行，帧号和读数一样数，单位米，Y 向上，地面为 0；`fov` 是读到的画面从上边到下边的角度，`roll` 与 `cameras` 的相同。读影片时用过 `--crop` 的，都指读到的那一块：`look` 穿过它的中心。另一次作业读的是另一块时会自动换算，结果的 `note` 会说明。前提是两份读数都由读取器 0.3.6 或更新的版本读出，另一次作业也由这一版或更新的引擎写出；旧引擎写的，带上 `previous`、去掉 `shots` 重发一遍即可，不用重新拟合。读数里没有整张画面大小的，大小不同就拒绝。看不出指的是哪一块时，`note` 也会说明。给了路线的镜头段就站在路线定的位置上，剪辑处不移动也不转它，`lens.json` 原样写回这条路线。要拟合的每个镜头段都要有整段镜头，剪辑点要在同一帧，对不上就拒绝。`lens.json` 要写它原来的位置：那次作业若留掉了几段，要靠旁边的 `follow.json` 才知道它说的是哪些帧。2.3 以前写的只转了影片的一半，会被拒绝；带上 `previous`、去掉 `shots`，把那次请求重发一遍即可，不用重新拟合，只重写文件。
- 同一段影片里有几个人，要分别复刻并放进同一个房间：见下面的「同一段影片里的几个人」。
- 备注有九种。`facing` 某一帧骨盆和胸口的朝向，`points` 关节在画面里的真实位置，`sides` 左右读数是否对调，`hand` 手在背后、腰带、身上或身前，`depth` 肘膝和腕踝比肩髋离镜头近多少米，`air` 脚离地至少多高，`stand` 脚站住不动（默认整只脚，`on` 写 `toes` 或 `heel` 就只钉住脚尖或脚跟；脚贴着地转的那几帧不写，转完另写一条），`sure` 读数是对的、必须跟上，`ignore` 这段不看这条手脚；腿在画面外而人站着时，加 `"as": "standing"`，这条腿就按站直补上（先看画面：坐着、蹲着、跪着的人会被抬高半米）。
- `motion.npz` 是普通主件，可以交给 `motion_compose`。`lens.json` 给 `acceptance/film.py --lens` 用，拍出与原视频相同的画面。`follow.json` 是完整报告，`solution.npz` 给下一轮的 `previous` 用，`drawn.npz` 给 `pictures` 命令的 `--fitted` 用，把拟合结果画到原画面上。
- `look` 的种类：`turn` 这里可能朝着另一个方向（背面常被读成正面，先看这条），`picture` 姿势与画面读数不符，`depth` 前后与读数不符，`either-way` 两次起步的答案前后不同，`flip` 手脚一帧之内忽近忽远，`spin` 上臂一帧之内绕自身转了很多（肘和腕的位置都对，只有皮肤看得出来，镜头的 `framesWithSpinningArm` 是超过 20 度的帧数），`fast-depth` 手脚几帧内冲向镜头又收回（`kept` 说明保留了还是抹平了），`unseen` 一段画面没读到人、动作是补出来的（给那张画面写了 `points` 就不再列出），或者脚在画面外（这时附的几条备注是一套，人站着才一起用），`note-without-effect` 没起作用的备注，`slide` 脚滑，`hand-in-body`、`hand-in-head`、`leg-in-leg` 穿模，`hidden-hand` 没人看见的手，`sides` 左右被换回。`unmet-note` 写了 `facing`、`points` 或 `depth` 备注但答案没做到，`camera` 重新拟合后镜头参数跑到了别处。回答里最多显示 24 条拟合提示和 6 条影片提示。`follow.json` 保留前 200 条拟合提示和全部影片提示，含房间里的警告。`lookCount` 是截取前的总数。除 `unseen`、`spin`、`note-without-effect`、`unmet-note` 和 `camera` 外，每条都附备注，照画面挑一条抄，多条是互相排斥的备选，不要全抄。
- 报告不评判像不像。回执里的 `follow_review` 一直是 `not_verified`，要由人或 Agent 把成片与原视频并排看过。
- 单个镜头的深度只能估计。焦距和仰角不给也能求，手脚的前后误差会大几倍。镜头跟拍、推拉的画面不适用，除非用 `cameraPath` 给出镜头的路线。画面里有几个人时，一次复刻一个。

### 同一段影片里的几个人

一次仍只复刻一个人。几个人先后做，后做的人用第一个人的镜头，就站在同一个房间里，两人的距离照影片里的来（米数怎么算，见下面的「距离」）。对如意可以直接说：「这段视频里有两个人。先复刻左边那个，再复刻右边那个，放进同一个房间，告诉我他们隔多远。」

第一个人读整张画面，照常做好。选站在地上、脚一直看得见、没人挡住的那个；知道镜头的焦距和仰角就写上：

```json
{"source":"inbox/clip.mp4", "read":{"start":3, "seconds":8, "cuts":[5.2]}, "cameras":[{"focalPixels":1200}]}
```

第二个人用同样的 `start`、`seconds` 和 `cuts` 读，`crop` 框住这个人走过的范围，`cameraPath` 写前一个人的 `lens.json`。第三个人写第二个人的，依此类推：

```json
{"source":"inbox/clip.mp4", "read":{"start":3, "seconds":8, "cuts":[5.2], "crop":[900, 0, 700, 1080]}, "cameraPath":"jobs/<第一个人的作业ID>/lens.json"}
```

- **距离。** `note` 概述两个骨盆在地面上相距多远。各镜头段的明细见 `follow.json` 或回执的 `film.shots[].room`。`people` 里每行对应一份先前的作业。`apartMetres` 依次是最近、平均、最远距离。`fartherMetres` 是前后距离的平均差，正数表示离镜头更远。两人交错时，正负值会抵消，估计误差时用绝对值。只有两人都有读数或 `points` 标注的帧才算。`madeUpFrames` 列出补出的区间，不含末帧。同时有记录的帧不足三分之一时不报距离。
- **高矮。** 只看画面里的大小，分不清一个人是矮还是站得远。脚踩在第一个人的那块地面上时，引擎用脚的位置分清这两种情况：先求出这个人有多大，在按这个比例缩放的房间里拟合，再把整段动作平移到脚站的地方（`placedBy` 为 `floor`）。动作总是引擎自己的体型，步子不拉长，所以走得远时，个子差得多的人两头会差一点。
- **可靠性。** `unsureMetres` 是估计的误差。`trusted` 为 `false` 时，到 `follow.json` 的 `look` 里查 `camera` 和 `unseen`。先看第一个作业有没有镜头移动、跟丢背景或裁切偏离中心的提示。用整幅画面重做，再用新的 `lens.json`。镜头移动时可以给实测的 `cameraPath`。脚被挡住或离地时可写身高比例，例如 `"proportions":{"whole":0.92}`。读数、比例或镜头有变，想重做沿用旧结果的镜头段，就把编号写进 `shots`。
- **被扛、被抱、站在高处的人。** 位置只按大小估计，并在 `look` 里写明从哪帧到哪帧、离地多高、旁边是谁。引擎不知道谁扛着谁，两个人不会正好贴合。脚离地比一次跳跃更久、或者比那么短的跳跃能到的更高，就算被扛着。小孩要写 `whole`，不然会放得太远；动作仍是引擎的体型，脚挂在影片里的高度，髋比孩子的高，那一行写明高多少。
- **被挡住的人。** 落在前面那个人身上的手脚，读取器仍会猜一个位置，引擎不大理会。挡住一半以上的画面会列出来；超过三分之二的画面都这样、连肩和手臂也看不清时，这个镜头会被拒绝。只有髋和腿看不见的（坐在桌子后面）照样拟合，按大小放，标成不可信。前提是前面那个人已经先做过，或者读取器自己说没看清。
- **两人交错。** 读数若落在先做过的人身上，那几张画面不用，动作由前后补上，`look` 写明是哪几帧。大半都落在那个人身上时会被拒绝：多半是读取器又挑中了同一个人，用 `crop` 框住另一个人重读。真的是同一个人、只是换了一份读数重做时，写 `"samePersonAs":"<那份作业的ID>"`，房间里就不会把他当成两个人。反过来，先做的那份动作跑到这个人身上时也会点名，这时要从那个人重做。两份读数同时互换时谁也没有落在谁身上，引擎只能在 `look` 里说「看上去像互换了」，请看交错前后的画面。
- **一起用。** 在 `motion_scene` 里各写 `source`，不写 `place`，站位不变。`lens.json` 是同一台镜头：要和原片并排看，按第一个人读的那块画面的宽高来拍，不按裁开的那块。分别导入 UE 会各自从角色所在处开始，距离会丢。
- **共用镜头。** 用已完成的作业，保留它的文件。两份读数都记录了 `read.start` 时，起始时间必须相同。裁切不同时，两份读数都要有原画尺寸，作业还要记录裁切位置。只有作业缺这项时，用 `previous` 重发原请求，省略 `shots`。外部镜头的路线交给第一个作业，下一个作业仍用前一个的 `lens.json`。第一个人的 `whole` 按引擎体型算，后来的 `whole` 和 `room.size` 都按第一个人算。带 `firstPersonMetres` 的镜头段按第一个人高 1.76 米算，真人高 1.60 米时距离乘 0.91。`awayMetres` 是离镜头的水平距离。

用编出来的影片量过，两个镜头段，实际相距 1.89 米，草稿精度：体型相同时 1.90 和 1.92 米，第二个人高一成时 1.90 和 1.92 米。这是第一个人正好和引擎一样高、读取器没有习惯性偏差的时候。在这之前，高一成的人前后差 0.3 到 0.4 米。没有用真实的多人影片量过。

读取器有两个姿态模型：安装包里的 `full`，和旁边放了更大的文件时悄悄改用的 `heavy`。读数文件记下用的是哪一个（`model`），`follow.json` 的 `film` 和回执的 `rlink.film` 里是 `readerModel`。以前读的读数没有记，就不写这个字段，不猜。

## 用世界空间目标控制手脚

给 `motion_compose` 添加 `targets` 可在一个输出动作上同时调整左右掌心和脚踝。例子使用 Y 向上的世界坐标，单位米，帧号是剪辑、重采样和拼接之后的 30 fps 主动作帧号。

```json
{
  "clips":[{"source":"inbox/walk.npz"}],
  "targets":[
    {"joint":"right-hand","frame":20,"position":[-0.3,1.3,0.5],"falloffFrames":8,"toleranceMetres":0.02}
  ],
  "blender":false,"unreal":false
}
```

- `joint` 取 `left-hand`、`right-hand`、`left-foot`、`right-foot`。同一帧的同一关节只能指定一次。最多 32 个目标。`falloffFrames` 控制两侧平滑衰减距离，默认 6 帧。手脚目标约束的是位置，保持腕部或脚踝在世界空间的旋转，影响相应的肘肩或膝髋。适用于 SOMA 和 SMPL-X，G1 不支持人体双骨骼 IK。
- 目标太远或过近时按骨段长度限制可达距离，`reachClamped` 记录是否触及该限制。不会移动根来强行实现目标。循环边界发生冲突时仍优先保持闭环。检查主动作 `targets` 中每个目标的 `beforeMetres`、`errorMetres` 和 `passed`，以及回执里的 `effector_targets`。即使有目标未达到容差，也会交付带实测误差的新动作。此时应重新调整目标位置或修改姿势。
- 可用 `motion_analyze` 在生成后的主动作上复核同一组目标。分析工具使用源帧，仅测量，不进行 IK。旋转求解保留骨长，尚未施加角色专属关节角限位或全身碰撞约束。

## 场景触点、避障与约束复核

确认 `kimodo_info.rlink.capabilities.sceneConstraints` 为 true 后，`motion_analyze`、`motion_compose` 和 `motion_loop` 共用 `scene`，每次 1 至 24 项。先用 `motion_analyze` 和源动作测量。若要尝试修正，确认 `sceneRepair` 能力可用后向另两个工具显式传入 `"repairScene":true`。下例在一条 SOMA 站立动作上让右掌心触及指定点，同时让左掌心避开静态盒体。请将坐标替换为实际场景中道具的位置。

```json
{
  "clips":[{"source":"inbox/idle.npz"}],
  "scene":[
    {"joint":"right-hand","mode":"contact","startFrame":23,"endFrame":28,
     "position":[-0.213789,0.867096,0.004717],"toleranceMetres":0.003},
    {"joint":"left-hand","mode":"avoid","startFrame":22,"endFrame":29,
     "boxMin":[0.263677,0.836848,0.110037],"boxMax":[0.311677,0.872848,0.150037],
     "radiusMetres":0.005,"toleranceMetres":0.0002}
  ],
  "repairScene":true,"blender":true,"unreal":false
}
```

| 字段 | 含义 |
| --- | --- |
| `joint` | `left-hand`、`right-hand` 测掌心，`left-foot`、`right-foot` 测踝，`pelvis` 测骨盆 |
| `startFrame`、`endFrame` | 从 0 计，含起点不含终点。默认覆盖所选区间。分析使用源文件的绝对帧，拼接和循环使用最终输出的 30 fps 帧，包含实际接缝与闭合末帧 |
| `position` | Y 轴向上的世界坐标，单位米。仅用于 `contact` 点目标，误差为关节中心到目标的距离 |
| `boxMin`、`boxMax` | 同一坐标系下的静态轴对齐盒。各维下界必须小于上界。与 `position` 二选一 |
| `radiusMetres` | 仅适用于盒体，默认 0，可选 0 至 0.25 米。按关节中心的小球计算，`contact` 目标为球面与最近盒面接触，`avoid` 只检查穿透 |
| `toleranceMetres` | 默认 0.005 米，可选 0 至 0.25 米。逐帧检查，超过容差即计为违反 |

盒体采用有符号距离，内侧为负。减掉关节半径后，负值的绝对值表示穿透深度，正值表示分离距离。足踝指定 `contact` 盒且关节中心在顶面正上方时，额外给出离散采样帧的悬空间隙 `maxHoverMetres` 及 `hoverFrame`。没有足够依据时为 null。

当 `kimodo_info.rlink.capabilities.sceneSweep` 为 true 时，盒体穿透还检查时窗内相邻两帧的世界坐标直线插值。检查限定为指定的关节点或球体，不外推到时窗之外，不跨缺失帧，不模拟骨骼旋转弧、指掌、鞋底、网格、动态道具或摩擦。固定点接触的直线插值误差峰值必在端点。

- 输出见 `analysis.json` 或 `edit.json` 的 `scene`，回执中位于 `rlink.analysis.scene` 或主件的 `scene`。`scene_constraints` 独立表达约束质量。`state=done` 仅表示交付已完成。只要有实测违反即 `failed`，缺帧且没有观察到违反时为 `inconclusive`，所有请求帧均有证据且满足约束才为 `passed`。
- `constraints` 按请求顺序从 1 编号，列出 `measuredFrames`、`missingFrames`、`violatedFrames`、峰值帧 `peakFrame`、最大穿透 `maxPenetrationMetres` 和接触误差 `maxContactErrorMetres`。未测量或不适用的值为 null。分析的 `issues` 给出可定位的峰值帧及关节，`numericStatus` 保留其他阈值与目标检查结果。
- `violatedFrames` 只计不合格采样帧。`violatedIntervals` 另计端点均合格但中途超差的区间。峰值位置为 `peakFrame + peakFraction`，最深穿透另看 `penetrationFrame + penetrationFraction`。小数部分取 0 至 1，含 0、不含 1，0 表示采样帧。帧间峰值的问题区间覆盖两端样帧。若只有帧间碰撞，端点 IK 不自动选取绕行路径，保留 `diagnostic_only` 和未通过的诊断。
- 修正只影响 SOMA、SMPL-X 的对应手臂或腿，保持根轨迹和腕踝世界朝向。G1 和骨盆只测量。当同一关节有缺帧约束时跳过该关节。目标关键帧及其衰减范围、显式足锁的支撑帧和循环首尾各两帧优先保留。时窗外可用最多 4 帧平滑过渡。每帧末端位置变动最多 8 厘米。若有显式地面，新增穿地也会阻止该修改。
- 同时启用 `repairScene`、`repairSeams` 时，接缝水平平滑会避开 `contact` 时窗。仅传 `scene` 时，诊断不改变其他编辑步骤的行为。
- 求解器按原幅度、一半、四分之一依次尝试。未改善、制造新的约束违反、加重已有超差或造成过大关节突变时回退。`scene.repair` 的 `before` 与 `after` 记录场景修正前后测量，`stages` 按关节列出修改或跳过原因。`applied` 表示采用了有实测改善的改动，仍需复核最终 `scene.status` 和每项残差。`unchanged` 表示无需或无法尝试，`rejected` 表示提案未通过检查，`not_requested` 表示只测量。
- `displacementLimitedFrames` 记录触发末端位移上限的帧数，`reachClampedFrames` 记录触发骨段可达距离限制的帧数。`stages[].peakFrame` 与 `maxCorrectionMetres` 给出实际最大修改及其帧号。
- 原始动作和摘要保留。将新主件作为 `motion_analyze` 的 `source`，绑定其 `expectedSources`，传同一份 `scene` 可独立复核。对于 15 点估计源，结果仅反映还原骨架的几何关系。若目标要求整段手掌贴合或有场景道具交互，还需检查实际角色与道具。

## 狭窄空间、身体体积与可达范围

用 `space` 复核静态空间，坐标必须和原动作在同一个世界空间，Y 轴向上，长度单位为米。先把引擎的道具、墙体和走廊边界换算到这个坐标系。每次可传 1 至 24 条。下面用 `motion_analyze` 检查移动中的角色是否留在走廊内、左臂是否撞上隔板、右腕的活动范围是否覆盖把手。请根据角色测量半径和位置。

```json
{
  "source":"inbox/walk.npz",
  "space":[
    {"mode":"inside","joint":"body","boxMin":[-0.70,-0.15,-1],"boxMax":[0.70,2.2,6],"radiusMetres":0.06},
    {"mode":"avoid","joint":"left-arm","boxMin":[-0.70,0.4,1.2],"boxMax":[-0.25,1.5,1.24],"radiusMetres":0.05},
    {"mode":"reach","joint":"right-hand","position":[0.52,1.05,1.20],"startFrame":24,"endFrame":30}
  ]
}
```

- `inside` 要求体积留在轴对齐盒内，`avoid` 要求避开盒体。每个 `boxMin` 坐标都要小于对应的 `boxMax`。显式指定半径 `radiusMetres`，大于 0 且不超过 0.5。允许误差 `toleranceMetres` 默认为 0，最大 0.25。刚好相切可以通过。
- `pelvis`、`left-hand`、`right-hand`、`left-foot`、`right-foot` 分别使用骨盆、掌心、踝的球形体积。`body` 沿躯干、头、双臂至腕部、双腿至脚趾的主要骨段放置等半径胶囊。可用 `torso`、`head`、`left-arm`、`right-arm`、`left-leg`、`right-leg` 分开指定不同半径。没有指定的衣物、道具和手指外形不在测量范围内。
- 连续避障按相邻两帧的关节世界坐标做线性插值。`violatedFrames` 计入采样帧，`violatedIntervals` 另计两个端点合格但中间穿入的帧间区间。证据中的 `peakFrame + peakFraction` 对应实测峰值时刻，`peakSegment` 给出该骨段两个端点在源骨架中的序号。碰撞深度是已测到的最大值。接近边界且无法确认安全的区间记入 `unresolvedIntervals`。游戏内使用其他插值、重定向或碰撞体时还需在目标角色上验证。
- `reach` 用当前肩或髋的位置和各段长度，检查掌心或踝在几何上能否够到指定点或盒子表面。最大距离为各段长度之和，最小距离为最长段减去其余各段长度之和，结果至少为零。`maxReachErrorMetres` 给出最坏时刻的差距。即使在范围内，关节角度、抓握方向或遮挡仍可能限制动作。验证已发生的接触请另加 `scene` 的 `contact`。
- 当 `kimodo_info.rlink.capabilities.reachSweep` 为 true 时，相邻帧间固定各段骨长，肩髋锚点在世界空间做直线移动，复核是否曾经离目标过近，或深入盒内而够不到任一表面。若任意一段相邻帧骨长差超过 0.000001 米，且两端均合格，则该区间记为 `unresolvedIntervals`。不在缺失帧之间补造轨迹。帧间峰值和问题定位方式与连续避障相同。
- 窗口使用从零起算的 `[startFrame,endFrame)`。只要观察到违反即为 `failed`，缺帧、骨架不支持或路径未能判定时为 `inconclusive`。硬性筛选只接受 `passed`。测量本身不会改写姿势。编辑或修复后可绑定新主件摘要，按相同条件重新检查。

## 足锁与自动修复

在 `motion_compose` 和 `motion_loop` 中使用 `"lockFeet":true` 或 `"repair":true`。建议先运行 `motion_analyze`，核对实际地面高度后再启用穿地修复。以下请求将测量地面、检测根轨迹的孤立反向尖峰，并尝试用腿部 IK 减少足部滑移。

```json
{
  "clips":[{"source":"inbox/walk.npz"}],
  "repair":true,"lockFeet":true,"groundMetres":0,"blender":false,"unreal":false
}
```

- 默认不触发自动修复或额外足锁。原接缝参数 `stabilizeFeet` 默认开启，对重叠段做小幅根位置校正；普通过渡会让站着的脚在地上拖动时，改成让脚在空中换位或补一小步，后一段随之整体平移（见下）。`lockFeet` 在完整成片上分别使用脚踝和趾部连续支撑区间，至少 3 帧，单次水平修正最多 8 厘米，保留脚踝的世界朝向。支撑由速度和高度推算，找不到有效支撑时不执行锁足。另一只脚站稳时，`lockFeet` 会尝试把拖步改成抬脚迈步，承重的脚则保持原样并记在 `carries` 中。
- `repair` 只检查孤立根尖峰，并在提供 `groundMetres` 时处理穿地。足锁必须单独设置 `"lockFeet":true`。遇到故意滑步、冰上运动或支撑证据不足时请保持关闭。为完整保留接缝内的水平滑移，还可以设置 `"stabilizeFeet":false`。G1 只支持根轨迹修复。根尖峰处理局限于单帧大幅反向的 15 至 80 毫米偏差。垂直抬升根轨迹的上限为 8 厘米。长时间穿地或过大的偏差可能需要人工修订。
- 多段拼接需单独设置 `"repairSeams":true` 才会尝试 `seam_root`。当水平加速度峰值高于 20 m/s² 且比两侧原片峰值高出 10% 以上时，在合成重叠段中平滑水平轨迹。边界、支撑帧、支撑速度、手脚目标及其衰减区间和所有垂直坐标保持不变。修正位移最多 20 厘米，且不超过接缝原本的最大单步位移。只保留能让局部加速度峰值降低超过 10% 且不增加最大单步位移的方案。场景锚点或道具位置敏感时请保留默认关闭。通过 `maxCorrectionMetres`、`peakFrame`、`changedRanges` 和 `seams` 检查实际变化。
- 主件与 `edit.json` 的 `repair.stages` 记录每项 `accepted`、`skipped` 或 `rejected`，包括拒绝原因和候选测量值。原接触区间固定，逐步检查目标改善情况，并限制新出现的旋转、加速度、滑移和穿地峰值。改善不足或超过护栏时回退该步。`status=unchanged` 表示所有修正均未采用。
- 每个接缝的 `feet` 说明脚怎样过渡。`method` 为 `fade` 时是普通过渡，与不做处理时逐位相同；为 `stepped` 时 `slidesBefore` 是普通过渡会出现的滑步，`alignedOn` 是以哪只脚或身体对齐，`shiftXZMetres` 是后一段沿 X、Z 的平移量，`left`、`right` 为 `stays`、`outgoing step`、`incoming step` 或 `added step`。`slides` 是成片里仍有的滑步，在所有后续修正之后重新测量，`inSource` 为 true 表示素材本身就有。检查项 `seam_sliding` 在没有滑步时为 `passed`，否则为 `inconclusive`，并在 `reason` 里写出哪只脚、哪几帧、多远和怎么改。有场景锚点时核对平移后的落点。脚站着没有抬起、却在几帧内滑到另一处站住，也算滑步。接缝处水平加速度高（超过 20 m/s² 且超过两侧原片的两倍）或有这样的滑步时，`warnings` 会写明位置并建议 `repairSeams`、`phaseSearchFrames` 或更长的 `blendFrames`。原地走的片段和会前进的片段拼在一起时也会警告。
- `motion_audition` 和 `motion_analyze` 给出 `footSlideMetres`、`footSlideFrames`：脚踝和脚尖都低到站立高度却仍在移动的最长一段。它按高度判断，能看到按速度识别支撑时漏掉的快速拖脚。`null` 表示没有可参照的站立帧。试听排序时，每滑 1 厘米相当于扣 1 分，全片或任一阶段的 `intent` 写 `slide` 时不扣，只写 `biomechanics.activity` 不算。两者都自动检查根节点瞬移。根节点速度短时突增到每秒 9 米以上时，可能判为 `failed`，`issues` 里给出 `rootLeapMetres` 和帧区间。匀速超过每秒 9 米时会提示核对 `sourceFps`。`motion_compose`、`motion_loop`、`kimodo_generate` 和素材导入在 `warnings` 里提示这些问题。
- `before`、`after` 分别为修复前后数据，`delivered` 包含最终量化和用户显式手脚目标覆盖后的实测结果。闭环时先满足闭环，再判断修正是否仍有效。`inPlace` 在还原 `removedTravelMetres` 的移动坐标下评估着地效果。主件 `metrics` 和另行执行的 `motion_analyze` 始终检查实际保存轨迹，按最终姿势和速度重新估计接触区间。两种接触统计不能直接相减。
- 修复只会写入新作业。保留原动作及原始摘要，比较输出片段和实际目标角色后再采纳。

## 结论代号

主机向回执要结论清单（`_meta["ruyi.hyperlink/host"] = {"findings": [1]}`，见 `docs/10-ruyi-hyperlink.md`）时，每条结论除了句子还带一个不变的 `code`，另一个程序可以按它用使用者的语言说出来。句子一字不改。说得出的另作数据给出：

- `seconds`：从第几秒到第几秒，按 `frames` 所数的那个文件算。本引擎做的动作是每秒 30 帧。交进来的文件（`motion_analyze`、`motion_audition`、`kimodo_review`）按请求里的 `sourceFps` 算，以作业报告写的为准。报告没写就不给 `seconds`。
- `value` 和单位 `unit`：多少。不是「超出多少」的，表里写明是什么。
- `limit` 是 `value` 超过的上限。`flight_high` 和 `analysis_frame_limit` 的上限从句子里读出，来自报告的条目带报告里的上限。
- `args.part`：身体部位；`args.other`：它碰到的另一个部位；`args.hand`：拿着物件的手。从句子读出的代号里，它们只用这些名字：`head`、`forehead`、`chin`、`back-of-head`、`neck`、`chest`、`breastbone`、`belly`、`back`、`upper-back`、`lower-back`、`spine`、`torso`、`pelvis`，以及前面加 `left-` 或 `right-` 的 `hand`、`fingers`、`wrist`、`forearm`、`elbow`、`upper-arm`、`arm`、`shoulder`、`chest`、`ribs`、`waist`、`hip`、`thigh`、`knee`、`shin`、`leg`、`ankle`、`foot`、`toes`、`cheek`、`jaw`。来自报告的条目用报告里的名字；`touch_missed`、`touch_note`、`bodies_overlap` 和以前一样前面带人名：`anna.left-hand`。
- `args.object`：物件。`args.performer`：人；`args.partner`：另一个人。`args.take`：第几个版本。
- `args.asked`、`away`、`needed`、`total`、`turned`、`tilted`、`steps`、`cm`、`way`：见各表。一条最多六个 `args`，其余的在句子里。

多数数据是从句子里读出来的，所以旧作业也有；句子里没写的就不给。哪张表都没有的句子是 `code=warning`（问题图是 `problem`，接触备注是 `touch_note`）。GLB 和 3D 播放文件里省掉了什么，写在那个文件的 `notes` 里，不进这份清单。问题图的文字来自交互报告，但不带种类，所以多数是 `problem`；要种类请看 `motion_analyze`。

失败的作业另带 `cause`：`{"code": …}`，显存不够时还有 `value`、`limit`、`unit`。原来的 `error` 句子和 `code` 字段不变。

按规则拼出的代号：

- `<名称>_<状态>`：报告里没有逐条处理的部分，例如 `scene_repair_rejected`。状态是 `failed`、`partial`、`reverted`、`rejected`、`conflict`、`inconclusive`、`unavailable`、`not_verified` 之一。
- 超过请求上限的测量名：请求里的字段改成小写加下划线：`max_root_step_metres`、`peak_rotation_degrees`、`max_contact_step_metres`、`max_contact_drift_metres`、`max_contact_path_metres`、`max_penetration_metres`、`max_root_acceleration`、`peak_angular_speed_degrees`、`frames_min`、`frames_max`、`speed_min`、`speed_max`、`turn_min_degrees`、`turn_max_degrees`、`path_min_metres`、`path_max_metres`、`displacement_min_metres`、`displacement_max_metres`、`rise_min_metres`、`rise_max_metres`、`max_loop_root_gap_metres`、`max_loop_foot_gap_metres`、`max_loop_velocity_gap`、`max_loop_rotation_degrees`、`max_loop_contact_mismatch`、`max_six_point_penetration_metres`、`start_speed_min`、`end_speed_max`、`braking_min_fraction`、`sideways_min_fraction`、`forward_min_fraction`、`forward_max_fraction`、`apex_min_metres`、`abs_turn_min_degrees`、`steps_min`、`steps_max`。
- `biomechanics` 里的界限同样：`left_elbow_flexion`、`left_knee_flexion`、`right_elbow_flexion`、`right_knee_flexion`、`trunk_lean`、`pelvis_tilt`、`shoulder_tilt`、`shoulder_pelvis_yaw`、`lower_spine_swing`、`lower_spine_twist`、`middle_spine_swing`、`middle_spine_twist`、`upper_spine_swing`、`upper_spine_twist`、`neck_swing`、`neck_twist`、`left_upper_arm_swing`、`left_upper_arm_twist`、`left_forearm_swing`、`left_forearm_twist`、`left_wrist_swing`、`left_wrist_twist`、`left_thigh_swing`、`left_thigh_twist`、`left_shin_swing`、`left_shin_twist`、`left_ankle_swing`、`left_ankle_twist`、`right_upper_arm_swing`、`right_upper_arm_twist`、`right_forearm_swing`、`right_forearm_twist`、`right_wrist_swing`、`right_wrist_twist`、`right_thigh_swing`、`right_thigh_twist`、`right_shin_swing`、`right_shin_twist`、`right_ankle_swing`、`right_ankle_twist`。
- `clearance_more`、`self_clipping_more`、`grip_more`、`parts_more`、`effort_more`、`support_more`、`joints_more`、`flow_more`、`eyes_more`：某一类的下一条，交互报告的简短形式里只有句子。

**从句子读出：手脚够不够得着**

| 代号 | 意思 | 数据 |
|---|---|---|
| `hands_exchanged` | 左右手的位置像是写反了 | `value` (m) |
| `out_of_reach_note` | 够不着位置 | `value` (m), `part` |
| `pelvis_followed` | 移动骨盆后偏差变小 | `value` (m), `part`, `after`, `before` |
| `pelvis_held` | 尝试调整后保留骨盆原轨迹 | – |
| `too_close_to_fold` | 位置太近，肘或膝弯不过去 | `value` (m), `part` |
| `position_missed` | 手脚没到位置 | `value` (m), `part` |
| `wrist_off` | 手腕角度和要求的不同（`value` 是实际角度，`asked` 是要求的角度） | `value` (degrees), `part`, `asked` |
| `palm_off` | 掌心朝向不对 | `value` (degrees), `part` |
| `held_tip_off` | 手里东西的指向不对 | `value` (degrees), `part` |
| `direction_missed` | 拇指一侧或手里的东西没指到要求的方向 | `value` (degrees), `part` |
| `contact_drift` | 应贴住不动的部位漂了（贴在物件上时有 `object`） | `value` (m), `part`, `object` |
| `contact_cannot_stay` | 要求站住的脚，这段时间里正在迈步 | `part` |
| `foot_slips` | 支撑脚滑动或跳动 | `value` (m), `part` |
| `heel_raised` | 为减小脚踝弯曲角度，自动抬起脚跟 | `value` (degrees), `part` |
| `seat_walk_in` | 走路直接以坐姿收尾，脚可能落到座面下方 | `object` |
| `seat_facing_back` | 落座时骨盆朝向椅背，角度是与座椅朝前方向的夹角 | `value` (degrees), `object` |
| `foot_pivot_off` | 转动的脚离开写的位置 | `value` (m), `part` |
| `long_step` | 一步走得过远 | `value` (m), `part` |
| `knee_turns_back` | 膝盖转回去了 | `value` (degrees), `part` |
| `leg_twisted` | 脚不动而骨盆转开，腿被拧住 | `value` (degrees), `part` |
| `head_short_of_look` | 头转不到要看的点 | `value` (degrees), `part` |
| `long_way_round` | 长物件绕了远路（`needed` 是走近路要转的度数） | `value` (degrees), `object`, `needed` |

**从句子读出：骨盆和地面**

| 代号 | 意思 | 数据 |
|---|---|---|
| `pelvis_off_in_flight` | 腾空时骨盆位置不符 | `value` (m) |
| `pelvis_slides` | 支撑时骨盆滑动 | `value` (m) |
| `pelvis_lowered` | 骨盆被放低 | `value` (m) |
| `pelvis_sinks` | 步子太大使骨盆下沉 | `value` (m) |
| `pelvis_too_fast` | 骨盆移动得比人快（`value` 是速度） | `value` (m/s) |
| `turn_goes_back` | 翻转没有继续，而是经直立转了回去 | – |
| `toes_below_floor` | 脚趾穿过地面 | `value` (m) |
| `foot_below_floor` | 脚穿过地面 | `value` (m) |
| `below_floor` | 身体部位在地面以下 | `value` (m), `part` |
| `slides_on_floor` | 身体在地上滑 | `value` (m) |

**从句子读出：身体、肢体和物件**

| 代号 | 意思 | 数据 |
|---|---|---|
| `thing_through` | 部位整个穿过物件 | `value` (m), `part`, `object` |
| `thing_inside` | 部位陷进物件 | `value` (m), `part`, `object` |
| `load_inside` | 端着的东西，或按自己 `keys` 移动的东西，陷进了别的物体 | `value` (m), `object` |
| `load_cuts_corner` | 双手端着的东西在转身时抄近路，穿过或擦过身体 | `value` (degrees), `object` |
| `hand_in_air` | 坐着时，空着的手停在大腿上方，没有放下 | `value` (m), `part` |
| `cup_not_at_lips` | 请求里说喝，手里的东西一直没到嘴边 | `value` (m), `object` |
| `legs_through` | 两腿互穿 | `value` (m), `part`, `other` |
| `hand_in_torso` | 手或前臂陷进躯干（按皮肤量） | `value` (m), `part`, `other` |
| `limbs_through` | 肢体互穿或陷进身体 | `value` (m), `part`, `other` |
| `held_through_body` | 手里的东西穿过身体（`part` 是被穿过的部位） | `value` (m), `part`, `hand`, `object` |
| `joint_snaps` | 关节一帧里转得太多，像断了一下 | `value` (degrees), `part` |
| `ankle_wrung` | 脚绕小腿拧过了踝关节的极限 | `value` (degrees), `part` |
| `ankle_wrung_in_clip` | 底片自己就这样拧着，这次编辑没有改到 | `value` (degrees), `part` |
| `wrist_wrung` | 手绕前臂拧过了手腕或前臂的极限 | `value` (degrees), `part` |
| `people_in_each_other` | 两人身体重叠 | `performer`, `partner` |
| `people_pass_through` | 帧间一人的肢体穿过另一人 | `part`, `other`, `performer`, `partner` |
| `people_overlap` | 一人的部位陷进另一人 | `value` (m), `part`, `other`, `performer`, `partner` |
| `held_through_partner` | 一人手里的东西穿过另一人 | `value` (m), `part`, `object`, `performer`, `partner` |

**从句子读出：拿起和放开**

| 代号 | 意思 | 数据 |
|---|---|---|
| `snap_pulls` | snap 把物件拉过去很远 | `value` (m), `part`, `object` |
| `taken_from_afar` | 隔空拿物件，之后浮在手旁 | `value` (m), `part`, `object` |
| `askew_in_hand` | 物件在手里歪了 | `value` (degrees), `part`, `object` |
| `other_way_round` | 物件在手里掉了头 | `part`, `object` |
| `jumps_when_let_go` | 放手时物件跳动 | `value` (m), `object` |
| `moves_without_hand` | 东西动了，说好拿着它或推拉它的那只手不在（`away` 是手离它多远） | `value` (m), `part`, `object`, `away` |
| `no_hand_assigned` | 门或抽屉在动，没说是哪只手 | `value` (m), `part`, `object` |
| `hand_taken_for_idle` | 要去够东西的手被当成闲着的手垂了下去 | `value` (m), `part` |
| `elbow_above_shoulder` | 写了位置的手，胳膊肘高过肩膀 | `part` |
| `part_waits` | 门或抽屉等手到了才动 | `part`, `object` |
| `let_go_moving` | 手还在动时放开（`value` 是手的速度） | `value` (m/s), `part`, `object` |
| `put_down_beside` | 放回时离拿起处有偏差，或歪了（`tilted` 是歪的度数） | `value` (m), `object`, `tilted` |
| `thing_ends_below_floor` | 抛出的物件落到地面以下 | `value` (m), `object` |
| `thing_flies_off` | 物件出手和手的动作不一致（`value` 是物件的速度） | `value` (m/s), `part`, `object` |
| `thing_floats` | 物件浮在拿它的手旁边 | `value` (m), `part`, `object`, `performer` |
| `base_things_again` | base 里已经拿着的物件又写了一遍 | – |
| `base_things_left_out` | base 里的物件被丢掉 | – |

**从句子读出：门、抽屉等会动的部件**

| 代号 | 意思 | 数据 |
|---|---|---|
| `moves_alone` | 没人碰，部件自己动或加速 | `object` |
| `stops_dead` | 部件突然停死 | `object` |
| `hand_flies` | 部件带着手飞（`value` 是手的速度） | `value` (m/s), `part`, `object` |
| `too_heavy` | 推动部件要的力超过人的力气（`value` 是力） | `value` (N), `part`, `object` |
| `part_not_shut` | 部件最后没关严（`value` 是还开着多少） | `value` (degrees), `object`, `value` (m) |
| `part_does_not_latch` | 部件关得太慢，扣不上（`value` 是速度） | `value` (m/s), `object` |

**从句子读出：打击、重音和节奏**

| 代号 | 意思 | 数据 |
|---|---|---|
| `blow_spent` | 到目标前力已用尽（`value` 是打到时的速度） | `value` (m/s), `part`, `object` |
| `blow_stops_short` | 应打穿的一击没打穿（`value` 是打过之后的速度） | `value` (m/s), `part`, `object` |
| `blow_is_a_touch` | 太慢，只是碰一下（`value` 是打到时的速度） | `value` (m/s) |
| `swing_loses_speed` | 挥动中途失速 | `object` |
| `accents_run_on` | 重音没有停在帧上（`total` 个里有 `value` 个） | `value`, `total` |
| `accent_weak` | 重音太弱看不出（`value` 是最快的速度） | `value` (m/s) |
| `accent_off_beat` | 重音没踩在拍子或字上（`way` 是 `after` 晚了或 `before` 早了） | `value` (frames), `way` |
| `rhythm_even` | 节奏太均匀 | – |

**从句子读出：步子**

| 代号 | 意思 | 数据 |
|---|---|---|
| `steps_missing` | 身体移动了却没有要步子（`value` 是移动的距离） | `value` (m) |
| `steps_need_pelvis` | 没放步子：走路的姿势里缺骨盆位置 | – |
| `steps_flight_inside` | 没放步子：走路中间有腾空 | – |
| `steps_no_way` | 没放步子：骨盆既不移动也不转 | – |
| `walk_hurried` | 走得比平常人快，`value` 是常人从站到站要的秒数 | `value` (s) |
| `steps_do_not_fit` | 帧数里放不下这些步（`value` 是步数，`needed` 是要的帧数） | `value` (steps), `needed` |
| `step_count_differs` | 步数和要求的不同（`value` 步，要求 `asked` 步） | `value` (steps), `asked` |
| `steps_count_misplaced` | steps 写错了姿势 | – |
| `step_on_other_foot` | 落地的是另一只脚（`part` 是要求的那只） | `part` |
| `legs_cross_in_steps` | 边走边转时两腿或两膝互穿 | – |
| `run_too_short` | 跑的时间不够迈一步（`value` 是帧数） | `value` (frames) |
| `run_too_fast` | 跑得比人快（`value` 是速度） | `value` (m/s) |
| `run_too_slow` | 跑得像走一样慢（`value` 是速度） | `value` (m/s) |
| `run_push_hard` | 跑步加速或刹车超过腿的力量（`value` 是加速度） | `value` (m/s2) |

**从句子读出：动得怎么样**

| 代号 | 意思 | 数据 |
|---|---|---|
| `foot_shoots` | 脚猛地甩出（`value` 是距离） | `value` (m), `part` |
| `walks_sideways` | 横着走（`value` 是距离） | `value` (m) |
| `arms_hang_still` | 走路时手臂不摆（`steps` 是走了几步） | `steps` |
| `never_stands_up` | 一直屈膝（`value` 是较直那条腿的膝盖角度） | `value` (degrees) |
| `walk_crouched` | 屈膝走路（`value` 是较直那条腿的膝盖角度） | `value` (degrees) |
| `steps_by_hand` | 脚步是手摆的（`value` 是几步） | `value` (steps) |
| `stop_and_go` | 动作之间全身几次停住（`value` 是几次） | `value` (times) |
| `jump_stiff` | 跳跃僵硬 | – |
| `flight_high` | 腾空过高（`limit` 是人能到的高度） | `value` (m), `limit` |
| `flight_turn_uneven` | 腾空中转动的力前后不一（`value` 是最强与最弱差几倍，`turned` 是总共转的度数） | `value` (times), `turned` |
| `flight_turn_short_way` | 空中转身按短路读 | – |
| `teleport` | 根节点一帧瞬移 | `value` (m) |
| `root_speed_high` | 根节点速度高，请核对位移和 `sourceFps` | `value` (m/s) |
| `analysis_frame_limit` | 动作帧数超过分析上限 | `value` (frames), `limit` |

**从句子读出：接缝、循环和片段**

| 代号 | 意思 | 数据 |
|---|---|---|
| `join_turn` | 接缝处关节转得太快 | `value` (degrees), `part` |
| `joins_rough` | 接缝生硬 | – |
| `foot_slides` | 脚在地上滑动 | `value` (cm), `part` |
| `time_map_reverted` | 新节奏被撤销 | – |
| `expected_frames_old` | expectedFrames 用的是旧长度 | – |
| `saved_frame_count` | 变速后沿用原帧数 | – |
| `walk_and_spot_joined` | 原地与行进片段相接 | – |
| `clip_short` | 片段只取了很少帧（`value` 是几帧） | `value` (frames) |
| `loop_played_again` | 闭合循环又淡入播一遍 | – |
| `clip_turned` | 片段为接方向被转动 | `value` (degrees) |
| `root_dropped` | UE 单独的 root 被去掉 | – |
| `loop_sways` | 循环中途来回摆 | `value` (m) |
| `frames_left_out` | 丢掉了 base 末尾的帧（`value` 是几帧） | `value` (frames) |
| `loop_end_apart` | 物件首尾位置不同 | `value` (m), `object` |
| `loop_end_turned` | 物件首尾朝向不同 | `value` (degrees), `object` |
| `draft` | 草稿，未量 | – |

**从句子读出：多人场景**

| 代号 | 意思 | 数据 |
|---|---|---|
| `touch_off` | 交接物件时手没到位 | `value` (m), `part`, `object`, `performer` |
| `touch_short` | 差一点没碰到对方 | `value` (m), `part`, `other`, `performer`, `partner` |
| `strike_too_early` | 打击提前到了（`value` 是早了几帧） | `value` (frames), `part`, `performer` |
| `touch_weak` | 落得太轻（`value` 是速度） | `value` (m/s) |
| `touch_hand_off` | 某人的手没到位 | `value` (m), `performer` |
| `thing_handover_jerks` | 交接时物件突变（`value` 是一帧里速度的变化） | `value` (m/s), `object` |
| `scene_moved` | 场景为接续被移动（`turned` 是转的度数） | `value` (m), `turned` |
| `performer_glides` | 演员滑到下一场位置 | `value` (m), `performer` |
| `foot_slides_at_join` | 接缝处脚滑 | `value` (m), `part`, `performer` |
| `travel_uneven` | 一人走得和别人不一样远 | `value` (m), `performer` |
| `scene_things_lost` | 场景物件被丢掉 | – |
| `scene_too_long` | 超过场景最长帧数 | – |
| `no_room_for_life` | 生动小动作没有空间 | – |
| `performers_unsettled` | 两人互相等对方，解还没稳定 | `value` (mm) |
| `scene_not_measured` | 接触和重叠没能量 | – |
| `performer_not_judged` | 某人的动作没能判定 | `performer` |
| `face_not_made` | 某人的眼睛和嘴没做出来 | `performer` |
| `extras_not_saved` | 某人的表情和软部件没存下来 | `performer` |

**从句子读出：表演、物件和附带文件**

| 代号 | 意思 | 数据 |
|---|---|---|
| `frames_of_take_left_out` | 范围外的内容被丢掉 | – |
| `no_hit_found` | 没找到可踩拍的打击点 | – |
| `feet_off_floor` | 整段都离地 | – |
| `limb_out_of_reach_styled` | 风格化后肢体够不到 | `value` (m), `part` |
| `hits_without_beat` | 部分打击点没有自己的拍（`total` 个里有 `value` 个） | `value`, `total` |
| `held_left_out` | 手中物件被去掉 | – |
| `held_things_left_out` | 该骨架下手持物件被去掉 | – |
| `things_rest_outside` | 物件在所属段外保持原位 | – |
| `thing_turns_at_join` | 接缝处手里的物件转动 | `value` (degrees), `part`, `object` |
| `thing_shifts_at_join` | 接缝处物件在手里移位 | `value` (m), `part`, `object` |
| `thing_jumps_at_join` | 接缝处没人拿的物件跳动 | `value` (degrees), `object` |
| `things_in_world` | 物件按世界放置而非在手里 | – |
| `performer_things_stay` | 别人手里的物件没带上 | – |
| `character_scale_unread` | 某段的 characterScale 读不出来，按 1 处理 | – |
| `clips_scale_differs` | 各段角色比例不同，沿用第一段的比例 | – |
| `things_scale_differs` | characterScale 不同，物件被丢掉 | – |
| `things_apart` | 另一段里物件位置不同 | `value` (m), `object` |
| `things_world_lost` | 片段移动后世界物件被丢掉 | – |
| `things_damaged` | objects.json 损坏 | – |
| `thing_in_world` | 物件留在世界里 | `object` |
| `loose_parts_kept_first` | 只保留了前面的软部件（`total` 个里的 `value` 个） | `value`, `total` |
| `face_and_loose_left_out` | 表情和软部件被丢掉 | – |
| `loose_scale_differs` | characterScale 不同，软部件被丢掉 | – |
| `face_damaged` | face.json 损坏 | – |
| `loose_origin_unknown` | 软部件来历不明被丢掉 | – |
| `loose_made_differently` | 另一段里软部件做法不同 | `object` |
| `file_not_made` | 某个附带文件没做出来 | `object`, `performer` |

**从句子读出：导入**

| 代号 | 意思 | 数据 |
|---|---|---|
| `project_errors` | UE 项目自己记了错误 | – |
| `scripts_disabled` | 文件里的脚本没有运行 | – |
| `layers_not_combined` | FBX 动画层没有合并 | – |
| `scale_guessed` | BVH 没写单位 | – |
| `bones_without_bind` | FBX 骨骼没有绑定矩阵（`value` 是几根） | `value` |
| `action_before_shows` | 之前的 Action 留下的姿势还在 | – |
| `rest_display` | 骨架原本显示在静止姿势 | – |
| `scale_not_uniform` | 物体三轴缩放不一，旋转只是近似 | – |
| `spine_guessed` | 脊柱骨骼的角色是猜的 | – |
| `spine_unmapped` | 有脊柱骨骼没对上角色 | – |
| `bones_guessed` | 骨骼按位置认的 | – |
| `fingers_unmapped` | 没对上的手指用放松的姿势 | – |
| `toes_unknown` | 没认出脚趾（`part` 是哪只脚） | `part` |
| `rest_pose_lies` | 静止姿势不是站着的，多半是朝上的轴不对 | – |
| `rest_pose_replaced` | 静止姿势站不起来，改从另一帧量起（`value` 是第几帧） | `value` |
| `soles_levelled` | 已调整脚底倾角（`value` 是度数） | `value` (degrees) |
| `soles_unsure` | 静止姿势两腿岔开，看不出脚是不是跟着斜 | `value` (degrees) |
| `spine_bone_turned` | 脊柱有一节和上下两节拧反了，已由上下两节分担 | `value` (degrees), `object` |
| `trunk_bones_apart` | 躯干有两节互相拧反，不知道错的是哪一节 | `value` (degrees), `object` |
| `hand_turned_back` | 文件里手绕前臂转得比人能转的还多，已转回来 | `value` (degrees), `part` |
| `foot_not_held` | 锁脚后仍有漂移 | `value` (m) |
| `foot_hold_limited` | 为避免腿部跳动，已减弱锁脚 | – |
| `floor_height_unsure` | 站姿高于估计地面，请核对高度 | `value` (m) |
| `floor_contact_adjusted` | 已调整身体或手的触地姿势 | – |
| `leg_length_unusual` | 腿长不寻常，检查单位 | – |
| `virtual_bones_left_out` | 虚拟骨骼没有带上 | – |
| `rate_scale_left_out` | 没有应用 UE 的 Rate Scale | – |
| `bone_scale_left_out` | 骨骼缩放没有保留 | – |
| `clip_on_the_spot` | 片段在原地走（`value` 是脚下地面后退的速度） | `value` (m/s) |
| `import_differs` | 放回原骨架后和源动作有差别（`value` 是度数，`cm` 是厘米） | `value` (degrees), `cm` |

**没通过的检查**

| 代号 | 意思 |
|---|---|
| `effector_targets` | 手脚没到位置，或没贴住该贴的东西 |
| `limb_reach` | 手臂或腿够不到位置 |
| `contacts_kept` | 原动作里站住的部位现在动了 |
| `body_clearance` | 身体陷进了东西里 |
| `biomechanics_limits` | 关节超过请求里的界限 |
| `scene_constraints` | 动作违反了请求里 `scene` 的规则 |
| `space_constraints` | 动作违反了请求里 `space` 的规则 |
| `numerical_quality` | 达标的版本不够要求的数目 |
| `analysis_limits` | 有测量值超过请求里的上限 |
| `seam_sliding` | 接缝处脚滑 |
| `time_map_guard` | 新节奏没有采用 |
| `audition_constraints` | 没有一个版本全部达标 |
| `fit_takes` | 不是每个版本都通过 |
| `follow_review` | 还没有人拿成片和影片比过 |
| `craft_review` | 还没有人看过这段动作 |
| `retarget_review` | 还没有人拿它和源动作比过 |
| `ue_asset_reload` | 还没有人在 Unreal 里打开核对 |
| `preview_unavailable` | 预览没做出来 |
| `auxiliary_integrity` | 动作旁边的文件没有核对 |

**交互报告**

| 代号 | 意思 |
|---|---|
| `between_not_used` | 请模型补的动作没有用上，交回的是只有姿势的那版 |
| `trunk_turns_on` | 手差一点没到，引擎让躯干多转了几度，写明哪个姿势写成了几度、怎样保留原来的 |
| `stands_upright` | 写成 0.985 到 1.0075 的站高按站直来了，说明写的是多少、用的是多少、怎样保留原来的 |
| `clipping` | 身体部位陷进物件 |
| `close_shave` | 头几乎擦着边缘过去 |
| `self_clipping` | 身体部位互相陷入 |
| `opposite_limb_cut` | 一只手与对侧手臂或手发生穿插，附帧区间、最深采样位置和可用的局部深度估计（米） |
| `hand_sampling` | 两帧之间手部位移过快，采样已达上限。请从提示帧开始慢放复查，结果仍有不确定性 |
| `hand_through` | 手从物件另一面穿出来 |
| `grip_beside` | 掌心在把手旁边 |
| `grip_faces_away` | 掌心没对着把手 |
| `grip_along` | 把手顺着手指，而不是横在手里 |
| `grip_open` | 手指张着搭在把手上 |
| `unknown_handle` | 手拿着没有描述过的东西 |
| `held_no_shape` | 携带的物体只有位置，缺少形状 |
| `held_hand_off` | 持握期间手掌离开物体或手已被要求放松 |
| `held_tilt` | 持握期间最大倾角和帧号，要求端平时才警告 |
| `released_in_air` | 松手后物体悬空，给出位置和离下方表面的高度 |
| `open_hand_pulls` | 张开的手带动部件，掌心却没对着受力方向 |
| `slide_friction` | 物体受地面支撑，掌面持续贴着它滑动。仅验证运动关系，压力和摩擦力仍需另查 |
| `palm_off_surface` | 手按在面上，掌心却没对着它 |
| `palm_beside_surface` | 手按在面上，掌心却离着一段 |
| `arrives_closed` | 手握着拳去抓把手 |
| `leaves_closed` | 手握着拳离开把手 |
| `grip_slides` | 手沿着握的东西滑 |
| `no_grip_first` | 手还没握稳，部件就动了 |
| `hand_left_behind` | 部件从拿它的手里跑掉 |
| `part_jumps` | 部件一帧里换了位置 |
| `moves_alone` | 没人碰，部件自己动或加速 |
| `brakes_alone` | 没人碰，部件一帧里减速 |
| `stops_dead` | 部件突然停死 |
| `part_too_fast` | 部件动得比人推得快 |
| `hand_flies` | 带动部件的手快过人能做到的 |
| `mechanism` | 门、抽屉等部件的报告说的 |
| `too_heavy` | 推动部件要的力超过人的力气 |
| `arm_alone` | 只用手臂推动很重的部件 |
| `no_brace` | 推重物时没有脚撑住 |
| `rises_without_feet` | 起身时没有脚着地 |
| `rises_behind_feet` | 起身时重心在脚后面 |
| `drops_on_seat` | 一屁股坐下去 |
| `unknown_support` | 身体靠着没有描述过的东西 |
| `floats` | 没有东西托着身体，也没往下落 |
| `off_balance` | 重心在支撑范围外 |
| `foot_slide` | 着地的脚在滑 |
| `foot_skate` | 脚没抬起就换了地方 |
| `pose_jump` | 手、脚或头一帧里跳了位置，或关节突然转得很快 |
| `single_frame_pop` | 关节一帧里弹出又弹回 |
| `bone_spins` | 手臂或腿的骨头瞬间绕自己打转 |
| `frozen_part` | 别处在动，有个部位僵着 |
| `arm_behind` | 闲着的手臂一直弯在身后 |
| `idle_arm` | 空闲手臂偏离竖直向下超过 60 度 |
| `all_at_once` | 很多部位同一帧开始或停下 |
| `limb_snap` | 肢体猛地打直 |
| `moves_in_lockstep` | 很多关节同时起、同时停 |
| `mirrored_arms` | 两臂同时做一样的动作 |
| `dead_hold` | 停住时完全不动，像暂停 |
| `stop_and_go` | 动作之间全身几次停住 |
| `constant_speed_move` | 动作没有加速和减速 |
| `ruler_straight_path` | 手走得像尺子画的直线 |
| `never_looks` | 手去拿东西前眼睛从没看过它 |
| `looks_late` | 眼睛看到东西时手几乎已经到了 |

**超出舒适范围的关节，交互报告**

| 代号 | 意思 |
|---|---|
| `joint_wrist` | 手腕向后或向掌心弯 |
| `joint_wrist_side` | 手腕侧弯 |
| `joint_forearm` | 前臂自转 |
| `joint_elbow` | 肘弯曲或反折 |
| `joint_shoulder_up` | 手臂抬高 |
| `joint_shoulder_back` | 手臂在身后 |
| `joint_shoulder_across` | 手臂横过胸前 |
| `joint_knee` | 膝弯曲或反折 |
| `joint_knee_turn` | 膝盖自转 |
| `joint_hip_bend` | 髋前屈或后伸 |
| `joint_hip_side` | 两腿交叉或分开 |
| `joint_ankle` | 踝绷直或勾起 |
| `joint_foot` | 脚绕小腿转 |
| `joint_neck_turn` | 头相对胸转动 |
| `joint_neck_nod` | 头后仰或前低 |
| `joint_neck_tilt` | 头侧倾 |
| `joint_neck_bend` | `Neck1`、`Neck2` 或 `Head` 局部弯曲过大 |
| `joint_spine_bend` | 背前弯或后仰 |
| `joint_spine_side` | 背侧弯 |
| `joint_spine_turn` | 胸相对骨盆转动 |

**表演，`craft`**

| 代号 | 意思 |
|---|---|
| `ankle_wrung` | 见上 |
| `wrist_wrung` | 见上 |
| `legs_through` | 见上 |
| `no_motion` | 这一段里什么都没动 |
| `flat_hands` | 手指像木板一样直 |
| `static_imbalance` | 几乎不动，重心却在脚外 |
| `hovers` | 两脚离地，身体却不往下落 |
| `no_catch_step` | 身体冲出脚的范围，没迈步没扶就回来了 |
| `floaty_flight` | 落得比重力慢 |
| `snapped_flight` | 落得比重力快 |
| `stiff_landing` | 落地后几乎不下沉 |
| `jump_without_push` | 起跳前没有蓄力 |
| `no_accent` | 说是打击，却看不出哪一下 |
| `no_wind_up` | 出手前没有蓄力 |
| `force_all_at_once` | 胯、胸、手臂同一帧到顶 |
| `force_out_of_order` | 被带动的部位先到了顶 |
| `peak_misses_impact` | 最快的一帧不在打到那一帧 |
| `no_snap` | 出手和平常伸手一样慢 |
| `force_bleeds_off` | 这一下慢慢散掉，没有打实 |
| `freezes_on_the_hit` | 全身和手一起停死 |
| `no_release` | 力还没卸完片段就结束了 |
| `nothing_reads` | 提示之后没有哪个部位动得看得见 |
| `slow_response` | 提示之后太久没反应 |
| `weak_key_pose` | 关键姿势和起始姿势差不多 |
| `key_pose_not_held` | 关键姿势一闪而过 |
| `too_still` | 头、胸、手几乎停了一秒以上 |
| `tremor` | 部位逐帧抖动 |
| `weight_never_shifts` | 两脚站着，重心从不移动 |
| `symmetrical_pose` | 两臂姿势左右对称 |
| `uneven_steps` | 一只脚的步子明显更久 |
| `gliding_body` | 身体平移，像在轨道上 |
| `no_planted_foot` | 身体在走，却没有一只脚站住 |
| `arm_swings_with_same_leg` | 同手同脚 |
| `repeats_itself` | 同一个动作几乎原样重复 |
| `open_loop` | 末尾和开头的姿势接不上 |
| `seam_kick` | 接缝处部位突然变速 |
| `accent_repeats` | 每一圈都有同一下特别显眼 |
| `entry_mid_swing` | 第一帧肢体还在快速运动 |
| `exit_mid_swing` | 最后一帧肢体还在快速运动 |
| `entry_pose_gap` | 开头姿势和前一段差得远 |
| `exit_pose_gap` | 结尾姿势和后一段差得远 |
| `entry_speed_gap` | 开头部位突然变速 |
| `exit_speed_gap` | 结尾部位突然变速 |
| `seam_jolt` | 接缝处关节猛地一顿 |
| `seam_stall` | 过渡里部位几乎停住 |
| `never_touches` | 部位在窗口内没碰到目标 |
| `slams_into_target` | 全速撞上目标 |
| `contact_not_held` | 刚碰到又松开 |
| `slides_on_target` | 贴着目标时滑动 |
| `snaps_off_target` | 一帧里全速离开 |
| `empty_delta` | 和参考姿势几乎没有差别 |
| `additive_moves_feet` | 叠加层把站住的脚推开 |
| `additive_over_range` | 叠加层把关节弯过了两边的姿势 |
| `never_together` | 两段在时间上不重叠 |
| `bodies_overlap` | 两人身体互相陷入 |
| `never_meet` | 两人始终没碰到 |
| `no_reaction` | 对方对接触没有反应 |
| `reacts_before_the_cause` | 还没碰到对方就动了 |
| `late_reaction` | 接触之后很久才有反应 |

**照影片复刻时要对照的地方**

| 代号 | 意思 |
|---|---|
| `look_depth` | 手臂或腿的前后和读取器说的不同 |
| `look_picture` | 关节离开了画面里读到的位置 |
| `look_slide` | 站住的脚在滑 |
| `look_hand-in-head` | 手陷进或穿过了头 |
| `look_hand-in-body` | 手或前臂陷进了身体 |
| `look_hidden-hand` | 手被挡住，位置是补的 |
| `look_leg-in-leg` | 两腿互穿 |
| `look_sides` | 左右读反了，已经换回来 |
| `look_turn` | 读数里身体朝两个方向都说得通 |
| `look_unmet-note` | 有一条说明没能满足 |
| `look_note-without-effect` | 有一条说明没起作用 |
| `look_camera` | 镜头在动、解出的镜头和上次不同，或看不出动没动 |
| `look_flip` | 手臂或腿的前后突然翻转 |
| `look_spin` | 上臂一帧里绕自己打转 |
| `look_unseen` | 这里没读到，或在画面外 |
| `look_fast-depth` | 手臂或腿朝镜头来回得太快 |
| `look_either-way` | 手臂或腿在前在后都说得通 |

**引擎自己量的，以及目标、`scene`、`space` 的测量**

| 代号 | 意思 |
|---|---|
| `root_leap_metres` | 身体一帧里瞬移 |
| `target_error_metres` | 手脚没到目标 |
| `scene_penetration_metres` | 关节陷进 `scene` 的盒子 |
| `scene_contact_error_metres` | 手脚离开 `scene` 的位置 |
| `space_penetration_metres` | 部位陷进 `space` 的盒子，或出了该待的盒子 |
| `space_reach_error_metres` | 部位没到 `space` 的位置 |
| `pin_targets` | 钉住的姿势没到 |
| `phase_window` | 有一个阶段没能测量 |
| `air_fraction` | 双脚离地的时间太长 |

**清单自己给的代号**

| 代号 | 意思 |
|---|---|
| `score` | 整段分数 |
| `seam_slide` | 接缝处另有脚滑 |
| `out_of_reach` | 手脚够不到位置 |
| `target_missed` | 关节没到位置 |
| `easier_way` | 人会换一种做法，句子里写明是哪种 |
| `feet_slide` | 脚滑得多 |
| `feet_uncertain` | 落脚不确定。请先看动作再比较滑动距离。 |
| `joint_past_limit` | 关节超出限度 |
| `edit_flaw` | 改一帧的结果有明显毛病：腿跳一下或身体后仰 |
| `contact_drifts` | 部位从贴住的地方漂开 |
| `touch_missed` | 该碰没碰到 |
| `touch_note` | 接触备注（句子未识别） |
| `performer_failed` | 某人动作未通过 |
| `take_failed` | 某个版本未通过 |
| `other_way` | 在这套配置上换了别的做法 |
| `kit_not_made` | 某套配置没做出 |
| `nothing_recommended` | 没有推荐版本 |
| `no_time_map` | 没提出节奏 |
| `reference_not_compared` | 没能和参考比较 |
| `craft_unavailable` | 表演无法测量 |
| `craft_not_covered` | 这一类动作没有测量 |
| `intent_conflict` | 不像要求的动作 |
| `grasp_distance` | 握持时手部皮肤离物体太远或陷入太深 |
| `handoff_gap` | 换手前后未确认双手同时贴近物件 |
| `idle_elbow` | 空闲的手低于肘，肘却比肩高出 8 厘米以上。给这只手写 relax 让它垂下 |
| `hand_path` | 手或前臂经过障碍物附近，检查峰值帧和建议的局部改法 |
| `load_overlap` | 随身物件，或按自己 `keys` 移动的物件，碰撞体和障碍物重叠，可能发生在两帧之间 |
| `sole_motion` | 脚底相对支撑面移动，请检查是否刻意拖步 |
| `surface_unmeasured` | 缺少有效证据，无法判定贴面情况 |
| `way_skipped` | 指定的动作未执行，查看发生冲突的帧和字段 |
| `way_blocked` | 未能完成指定的路线，检查受阻的时间段 |
| `intent_weak` | 不太像 |
| `intent_inconclusive` | 看不出 |
| `gesture_conflict` | 手势不像 |
| `gesture_weak` | 手势不太像 |
| `gesture_inconclusive` | 手势看不出 |
| `biomechanics_unmeasured` | 关节没能判定 |
| `scene_avoid` | 关节进了 `scene` 里该避开的盒子 |
| `scene_contact` | 手脚没贴住 `scene` 里的位置 |
| `space_avoid` | 部位进了 `space` 里该避开的盒子 |
| `space_inside` | 部位出了该待在里面的盒子 |
| `space_reach` | 部位没到位置 |
| `shots_not_fitted` | 镜头原样沿用 |
| `notes_not_used` | 说明这次未用 |
| `notes_no_longer_given` | 之前的说明未再给出 |
| `problem` | 问题图（句子未识别） |
| `warning` | 表里没有的句子 |
| `not_everything` | 清单不全（`value` 是已知还有几条） |

**失败原因 `cause.code`**

| 代号 | 意思 |
|---|---|
| `gpu_memory` | 显存不够（`value` 空闲，`limit` 需要，MiB） |
| `gpu_memory_unknown` | 读不到显卡空着多少显存 |
| `gpu_busy` | 显卡一直忙 |
| `gpu_queue_full` | 显卡队列已满 |
| `gpu_queue_busy` | 显卡队列的登记处一时忙不过来 |
| `cuda_unavailable` | 要求 CUDA 但没有 |
| `gpu_out_of_memory` | 计算中显存耗尽 |
| `disk_full` | 磁盘已满 |
| `quality_rejected` | 没达到数值门槛 |
| `worker_not_started` | 工作进程起不来 |
| `worker_never_started` | 作业从未开始 |
| `worker_stopped` | 工作进程中途停了 |
| `prompt_batch_failed` | 批量提示失败 |
| `prompt_batch_timeout` | 批量提示超时 |
| `artifact_changed` | 已完成作业的文件丢了或被改过 |
| `job_failed` | 其他原因，见句子 |

## CPU 队列、GPU 租约与计时

对支持 `idempotencyKey` 的提交可以指定 `priority`。默认 `normal`，现场调试可选 `interactive`，离线批处理可选 `background`。同一工作室同一队列最多 64 个等待者。进程按加入队列的单调时钟分别加 0、15、30 秒排序（交互、普通、后台），相等时优先较早加入者。即使空闲也可直接执行，权重不会增加固定等待。相邻级间只允许跨越 15 秒内的等待者。CPU 低内存回退进入主队列后重新计时。

优先级只影响新版本工作进程等候本地锁的先后，不中断当前工作，也不改变 GPU 共享队列。升级前先等手上的作业做完：旧版本的导入和审片占的是主队列，不会和新版本的互相等待。队列用进程持有的文件锁辨认活跃请求，取消后撤销，进程退出时遗留项在下一次检查时回收。执行时间和设备释放时间没有上限，不能把上述排序差当作完成时限。相同作业键更换优先级重试只取回原作业，保留首次设置。更改实际输入仍会报冲突。

- 等候上限在工作进程入队时检查。提交已返回作业 ID 后，若同一队列已有 64 个等待者，该作业会失败，错误是 `64 jobs already wait here, so this one was not started.`，需稍后按新作业重提。登记表短暂繁忙只会延长等待，不会使作业失败。
- 这两条队列的作业因内存不足回退到主队列时，会继续占用原队列并按自身优先级在主队列等待。此时后提交的 `interactive` CPU 作业也要等它完成。需要立即复评时，可先取消该后台作业。
- 升级期间若旧版 `plugin.py serve` 仍在运行，经旧进程重试带 `priority` 的新作业会报作业键冲突。重启服务后再按原作业键重试。

`motion_analyze`、`motion_audition`、`motion_follow`、`motion_listen`、`motion_fit`，不要 Blender 的 `motion_keyframe`、`motion_scene` 和 `motion_perform`，明确设置 `"blender":false` 的 `motion_compose` 和 `motion_loop`，以及只写文件的 `kimodo_review`（`"viewOnly":true`）和 `kimodo_convert`（`"to":"glb"`）可进入单独的 CPU 队列。每次只允许一个这样的作业执行。它们不加载生成模型，子进程隐藏 CUDA。检查时可用物理内存不足 4 GiB，或设置环境变量 `RUYI_MOTION_CPU_PARALLEL=0` 时，与主队列串行。该值是准入时的判断，不能预留内存。

不用模型也不占显存的重活有另一条队列，子进程同样隐藏 CUDA：其余的 `kimodo_review` 和 `kimodo_convert`、`motion_editor_import`、`motion_editor_playback`、`motion_asset_inspect`、`motion_asset_import`、`motion_asset_ue`，以及要 Blender 烘焙的 `motion_compose`、`motion_loop`、`motion_keyframe`、`motion_scene`、`motion_perform`。每次执行一个，可以和一个生成同时进行，因此导入和审片不再排在别的会话的生成后面。同一工程的导入仍然一个接一个。可用物理内存不足 12 GiB，或 `RUYI_MOTION_CPU_PARALLEL=0` 时，照旧排主队列。生成和评分始终在主队列。模型释放 CUDA 租约后再执行 CPU 格式转换和审片，GPU 任务继续按共享队列等待。以上均不保证硬件加速。

作业运行时可以读取 `timing`。交付时同一份字段也写入 `rlink.timing`。时间单位为毫秒。阶段数值未包含全部模块导入、输入快照和中间计算，因此相加通常小于 `totalMs`。

| 字段 | 含义 |
| --- | --- |
| `lane` | `worker` 主队列、`cpu` 两条不用模型的队列之一，或 `serial` 串行回退 |
| `priority` | 当前作业首次提交的排队优先级。历史回执可缺省 |
| `startupMs` | 从本地请求文件落盘到工作进程开始的估算时间 |
| `workerQueueMs`、`gpuQueueMs` | 进程锁和 GPU 租约各自的等待时间 |
| `modelLoadMs`、`inferenceMs` | 载入模型和实际调用时间。生成包含文本编码、扩散及模型内后处理。`rounds` 按轮保留种子、样本数和调用时长 |
| `exportMs`、`previewMs` | CPU 导出与审片渲染时间 |
| `analysisMs`、`editorMs`、`validationMs` | 独立诊断、外部编辑器流程、发布前核验 |
| `firstPreviewMs`、`totalMs` | 从提交到首次核验有效预览、到准备发布回执的时长。当前一次性交付，若有已核验预览则二者相同。未审时首次可审时间为 null |
