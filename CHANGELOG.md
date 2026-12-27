# 2.4 · 未发布 / Unreleased

用另一次作业的镜头复刻多人时，整幅画面和位置已知的同尺寸裁切都会核对人物。重读同一个人可写 `samePersonAs`。两份读数都记了起始时间时，`read.start` 必须一致。改了人物、读数或身高比例，重做时位置可能改变。外部镜头下，后来每个人的 `whole` 按第一个人算。距离会排除补出的画面，提示会保留镜头和遮挡的疑点。长片预览会保留短促的镜头变化。

When reusing a job’s camera, the engine checks identities in full frames and in equal-sized crops with known positions. Use `samePersonAs` for a fresh reading of the same person. Recorded `read.start` values must match when both are present. Changing people, readings or size can change placement on refit. With an external camera, later `whole` values refer to the first person. Distances exclude invented movement and retain camera and occlusion warnings. Long previews preserve brief camera changes.
