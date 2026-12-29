# 下一版

- `motion_compose` 和 `motion_loop` 的 `lockFeet` 会在另一只脚站稳时尝试把拖步改成抬脚迈步，并报告因承重而保留的滑移。

- 导出和拼接的动作里，如果一只脚贴着地滑了 4 厘米以上，结果会直接说是哪只脚、滑多远、第几帧到第几帧，以及用哪个参数改成迈步。

- `motion_find` 可用中英文查找真人动作和指南示例。安装动作包后，可用 `real/<id>` 引用动作，编辑和导出会保留署名。

# 如意动作引擎 2.4.0

- 规则 6 下，`motion_compose`、`motion_analyze`、`scene` 和 `space` 里的人手坐标都指掌心（距手腕约 8.7 厘米），复用旧手腕坐标前请用 `motion_analyze` 读取同帧的 `targets[].position`，改填掌心坐标。
- 规则 6 提示手持物缺形状、手提前松开和放下后悬空。报告给出最大倾角及帧号，要求端平时用 `level: true`。新增从地上捡杯子和双手取锅放到灶台的完整范例。
- 关键姿态会在副本上试解可直接填写的修改。`tried` 给出改善前后的读数，`false` 表示没有验证通过的改法。
- 关键帧和草稿用 `result.keys.where` 给出掌心、鞋底和骨盆坐标，计划和关键帧都接受三元数组。编辑底片可用 `by` 平移手、脚或骨盆，保留握法和朝向。规则 6 的人手目标、握距和持物检查改用掌心，分析目标另列原手腕误差。
- 直接调用 MCP 或命令行时，提交和查询任务可用 `wait` 等待最多 50 秒。收到 `running` 后用原 ID 查询。
- 用 `motion_guide` 的 `kit` 查询预设或类别的点位、用途、坐标方向和默认尺寸。
- 如意工作台以外的客户端默认收到精简工具清单，用 `--full` 或 `RUYI_MOTION_TOOLS=full` 切换到详细清单。
- `kimodo_status` 和 `kimodo_cancel` 也接受 `job` 作为 `id` 的别名。
- 规则 6 下，弯腰时放松的手臂也向下垂，靠近膝盖、地面或座椅时会屈肘。空闲手臂偏离竖直向下超过 60 度时，报告提示 `idle_arm`。底片上的 `relax` 不变。
- 结构化清单列出疑似滑脚或证据不足。颈部弯曲硬上限逐节检查。编辑后保留加重和延长的问题，选段按重叠区间评分，穿地帧号按源文件计算。关键帧摘要同时给出 `scoreV2`。
- 导入外来动作时，站不直的静止姿势、拧反的脊柱骨、往侧面弯的肘膝、穿地的脚趾、手和躯干默认修好，换骨架后锁脚最多移 3 厘米。`result.cameIn` 说明进来的是什么。
- 署名（`credits` 或 `<文件名>.credits.json`）跟着每次剪辑、循环、混合和导出走，写进回执、`CREDITS.txt` 和 GLB 的 `asset.copyright`。
- 用 `base` 编辑时，`spine`、`head` 和手腕写最终角度，`base.degrees: added` 才是再加几度。
- 分析和试选可读到 9,600 帧，合成仍限 3,600 帧。试选排除根节点瞬移，匀速快跑不再误报。有脚贴地滑动或滑回原位且接触证据不足时，漂移检查不判通过。角速度标为度/秒。
- 指定地面时，分析单独提示身体穿地，数值限制仍只看脚部关节。动作检查按源帧率读数，只有实际接触才算支撑。看片拒绝越界帧，输入错误注明位置和改法。
- 稳脚和单帧编辑共用落脚判断。落脚不确定时，滑动距离写为 `null`。批量生成时，每段都保护指定接触。
- 脚趾、脚踝、膝和髋最多修正 3 厘米。每秒 30 帧时，逐帧位移的长度和相邻两次位移之差的长度各最多增加 5 毫米。深蹲时脚跟可能抬得少些。
- 单帧编辑保留循环接缝。目标偏差超过 2 厘米时，回执注明未到位，后续编辑保留实际位置。
- `motion_guide` 对不上名字时给出全部动作的分组清单，由调用方按意思挑，不再猜。时长提醒只跟点名的动作比。居家、地形、负重、社交、受击五页会按场景推荐。
- 指南更正了互相矛盾的说法：转身先开哪只脚、开门用哪只手、上下高车。连着做时，一只脚空着也算收好。
- 椅面高于 0.8 米的车也查先迈哪条腿。身材缩放后，人看的是自己的手，不再看高。脚跟着车走不算滑脚。
- 在成片上改手的位置，够不到时骨盆会跟着去，再解一次。只有手到了位、别处没变差才留下，回答里会写明。自己写了骨盆或躯干的不动。
- 复用同一段影片的镜头时，两份读数记录的 `read.start` 要一致。重读同一个人可写 `samePersonAs`。后续的 `whole` 按第一个人的身高算。距离只统计两人都有读数或标注的帧。距离不可信时，查看 `follow.json` 的 `look`。

# Next version

- With `lockFeet`, `motion_compose` and `motion_loop` try a step when the other foot stands and report slides left alone because the sliding foot bears weight.

- When a foot slides more than 4 cm over the floor in an exported or joined motion, the result says which foot, how far, in which frames, and which setting turns it into a step.

- `motion_find` searches recordings and guide examples in Chinese and English. With the pack installed, use `real/<id>` as a motion source. Edits and exports retain credits.

# Ruyi Motion Engine 2.4.0

- Under rules 6 the position of a human hand in `motion_compose`, `motion_analyze`, `scene` and `space` is its palm centre, about 8.7 cm from the wrist. Before reusing old wrist coordinates, read `targets[].position` of the same frame with `motion_analyze`.
- Rules 6 report held things without a shape, hands that let go too early and things left in the air, with the largest tilt and its frame. Write `level: true` for something that must stay level. New complete examples: a cup picked up from the floor, a pot carried to the stove with both hands.
- `result.keys.where` gives palms, soles and pelvis at key frames. Plans and key frames accept `[x, y, z]`. `by` moves hands, feet or pelvis of an existing motion and keeps grip and orientation.
- Under rules 6 a relaxed arm hangs down when the body bends, and gives way at the elbow near knee, floor or seat. The report shows `idle_arm` above 60 degrees. `relax` on an existing motion is unchanged.
- Key poses can be solved again on a copy to test suggested changes. `tried` shows the improvement or `false` when no change was verified.
- Direct MCP and CLI calls can wait up to 50 seconds on submission or status checks. If the job is still running, poll with the same ID.
- Ask `motion_guide` with `kit` for a preset or kind's named places, uses, axes and default measurements.
- Clients outside the Ruyi workbench get the short tool list by default. Use `--full` or `RUYI_MOTION_TOOLS=full` for details.
- `kimodo_status` and `kimodo_cancel` accept `job` as an alias for `id`.
- Findings flag suspected foot slides and missing evidence. Hard neck swing maxima cover each segment. Edits report worsening or extended faults. Window scores count overlapping events, floor runs use source frames, and keyframe summaries include `scoreV2`.
- Imports correct by default a rest pose that does not stand, a spine bone turned the wrong way, elbows and knees that bend sideways, and toes, hands or a trunk in the floor. Feet are held after the change of skeleton by at most 3 cm. `result.cameIn` says what came in.
- Credits (`credits` or `<file name>.credits.json`) go along with every edit, loop, blend and export, into the receipt, `CREDITS.txt` and `asset.copyright` of a GLB.
- Edits with `base` take final angles for `spine`, `head` and the wrists. `base.degrees: added` adds to the angle that is there.
- Analysis and audition read up to 9,600 frames. Composition stays capped at 3,600. Audition excludes root jumps and accepts steady sprints. Drift checks flag missing support evidence during slides, including returns. Angular speed uses degrees/s.
- With a supplied floor, analysis flags body penetration separately from foot limits. Craft checks use the source rate and measured contacts. Review rejects out-of-range frames. Input errors identify the field and how to fix it.
- Foot holding and single-frame edits share the same support check. Uncertain support gives `null` slide distances. Every clip in a prompt batch protects requested contacts.
- Each toe, ankle, knee and hip stays within 3 cm of the model. At 30 fps, frame travel and the length of the difference between successive displacement vectors can each grow by up to 5 mm. Heels may rise less in deep squats.
- Single-frame edits preserve loop seams. A miss of more than 2 cm is reported. Later edits keep the delivered position.
- Without a matching name, `motion_guide` returns the grouped index of all actions instead of a guess. Timing advice compares only with an action chosen by name. Five more guide pages are recommended by scene.
- The guide no longer contradicts itself on the first foot of a turn, the hand for a door and high vehicles. One foot may stay free when the next action follows at once.
- Vehicles with a seat above 0.8 m are checked for the leading leg. A scaled body looks at its hand and not above it. A foot riding along with a thing does not count as sliding.
- On an existing clip the pelvis comes along when a hand misses its place, and the take is solved once more. It is kept only if the hand gets there and nothing else gets worse, and the answer says so. A written pelvis or trunk stays.
- When sharing a film camera, match `read.start` if both readings record it. Use `samePersonAs` for a new reading of the same person. Later `whole` values refer to the first person's height. Distances use frames with readings or marked points for both. Check `look` in `follow.json` for unreliable distances.
