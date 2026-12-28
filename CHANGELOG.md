# 如意动作引擎 2.4 · 未发布

- 规则 6 下，弯腰时放松的手臂也向下垂，靠近膝盖、地面或座椅时会屈肘。空闲手臂偏离竖直向下超过 60 度时，报告提示 `idle_arm`。底片上的 `relax` 不变。
- 结构化清单列出疑似滑脚或证据不足。颈部弯曲硬上限逐节检查。编辑后保留加重和延长的问题，选段按重叠区间评分，穿地帧号按源文件计算。关键帧摘要同时给出 `scoreV2`。
- 分析和试选可读到 9,600 帧，合成仍限 3,600 帧。试选排除根节点瞬移，匀速快跑不再误报。有脚贴地滑动或滑回原位且接触证据不足时，漂移检查不判通过。角速度标为度/秒。
- 指定地面时，分析单独提示身体穿地，数值限制仍只看脚部关节。动作检查按源帧率读数，只有实际接触才算支撑。看片拒绝越界帧，输入错误注明位置和改法。
- 稳脚和单帧编辑共用落脚判断。落脚不确定时，滑动距离写为 `null`。批量生成时，每段都保护指定接触。
- 脚趾、脚踝、膝和髋最多修正 3 厘米。每秒 30 帧时，逐帧位移的长度和相邻两次位移之差的长度各最多增加 5 毫米。深蹲时脚跟可能抬得少些。
- 单帧编辑保留循环接缝。目标偏差超过 2 厘米时，回执注明未到位，后续编辑保留实际位置。
- 复用同一段影片的镜头时，两份读数记录的 `read.start` 要一致。重读同一个人可写 `samePersonAs`。后续的 `whole` 按第一个人的身高算。距离只统计两人都有读数或标注的帧。距离不可信时，查看 `follow.json` 的 `look`。

# Ruyi Motion Engine 2.4 · Unreleased

- Findings flag suspected foot slides and missing evidence. Hard neck swing maxima cover each segment. Edits report worsening or extended faults. Window scores count overlapping events, floor runs use source frames, and keyframe summaries include `scoreV2`.
- Analysis and audition read up to 9,600 frames. Composition stays capped at 3,600. Audition excludes root jumps and accepts steady sprints. Drift checks flag missing support evidence during slides, including returns. Angular speed uses degrees/s.
- With a supplied floor, analysis flags body penetration separately from foot limits. Craft checks use the source rate and measured contacts. Review rejects out-of-range frames. Input errors identify the field and how to fix it.
- Foot holding and single-frame edits share the same support check. Uncertain support gives `null` slide distances. Every clip in a prompt batch protects requested contacts.
- Each toe, ankle, knee and hip stays within 3 cm of the model. At 30 fps, frame travel and the length of the difference between successive displacement vectors can each grow by up to 5 mm. Heels may rise less in deep squats.
- Single-frame edits preserve loop seams. A miss of more than 2 cm is reported. Later edits keep the delivered position.
- When sharing a film camera, match `read.start` if both readings record it. Use `samePersonAs` for a new reading of the same person. Later `whole` values refer to the first person's height. Distances use frames with readings or marked points for both. Check `look` in `follow.json` for unreliable distances.
