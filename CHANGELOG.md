# 如意动作引擎 2.4

- 稳脚和单帧编辑共用落脚判断。落脚不确定时，滑动距离写为 `null`。批量生成时，每段都保护指定接触。
- 脚趾、脚踝、膝和髋最多修正 3 厘米。每秒 30 帧时，逐帧位移的长度和相邻两次位移之差的长度各最多增加 5 毫米。深蹲时脚跟可能抬得少些。
- 单帧编辑保留循环接缝。目标偏差超过 2 厘米时，回执注明未到位，后续编辑保留实际位置。

# Ruyi Motion Engine 2.4

- Foot holding and single-frame edits share the same support check. Uncertain support gives `null` slide distances. Every clip in a prompt batch protects requested contacts.
- Each toe, ankle, knee and hip stays within 3 cm of the model. At 30 fps, frame travel and the length of the difference between successive displacement vectors can each grow by up to 5 mm. Heels may rise less in deep squats.
- Single-frame edits preserve loop seams. A miss of more than 2 cm is reported. Later edits keep the delivered position.
