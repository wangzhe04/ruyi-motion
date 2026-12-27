# 如意动作引擎 2.4 · 未发布

**稳脚和单帧编辑**共用同一套落脚判断。拿不准脚是否踩实时，保留原动作，回执注明“不确定”，滑动距离写为 `null`。地板、低台和台阶上的滑动都按修正前选定的帧段计算。脚趾、脚踝、膝和髋的修正最多 3 厘米。每秒 30 帧时，单帧位移或相邻两次位移之差的长度若比原动作多出 5 毫米以上，就减小或放弃该段修正。深蹲时脚跟可能抬得少些。旧请求仍可用，`"feet":"model"` 原样保留模型输出。

# Ruyi Motion Engine 2.4 · Unreleased

**Foot holding and single-frame edits** now agree on which feet are planted. Uncertain feet keep their motion and the receipt says “not sure” with `null` slide distances. Floor, low ledge and stair measurements use the same intervals before and after correction. Each toe, ankle, knee and hip stays within 3 cm of the model. At 30 fps the pass reduces or drops a correction if frame travel or the change between successive displacement vectors grows by more than 5 mm. Heels may rise less in deep squats. Older requests still work and `"feet":"model"` preserves every output byte.
