# 2.4 · 未发布 / Unreleased

复用同一段影片的镜头时，两份读数记录的 `read.start` 要一致。重读同一个人可写 `samePersonAs`。后续的 `whole` 按第一个人的身高算。距离只统计两人都有读数或标注的帧。距离不可信时，查看 `follow.json` 的 `look`。

When sharing a film camera, match `read.start` if both readings record it. Use `samePersonAs` for a new reading of the same person. Later `whole` values refer to the first person's height. Distances use frames with readings or marked points for both. Check `look` in `follow.json` for unreliable distances.
