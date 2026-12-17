# 如意 Motion Engine 2.0 动作制作

保持原有 `ruyi.hyperlink.v1` 回执和请求键格式。新增能力通过 `kimodo_info.rlink.capabilities` 和工具参数表声明。旧任务缺失的数值、骨架精度和预览绑定应显示为未知。

## 候选、审片与接缝

- `kimodo_generate` 传 `"samples":4, "review":true, "reviewCandidate":3` 可在生成后审第 3 份。省略索引仍审第 1 份。用 `kimodo_review` 单独读取其他候选、时段和帧率，源文件最好绑定 `expectedSources`。
- 各候选主动作和相应元数据记录发布编号 `candidate`、生成轮次 `batch`、轮内序号 `sample`（以上从 1 开始）、该轮 `seed` 以及运动指标 `metrics`。同轮种子相同，靠候选编号、样本位置及文件摘要区分。预览未生成或缺少匹配依据时不能推断审片完成。
- 每个新代理和视频预览记录 `sourceSha256`。对 NPZ 记录 `sourceStart`、`sourceEnd`、`sourceFps` 和 `frameAligned`。帧号从 0 开始且右端不包含。重采样时源范围包含参与插值的原帧。只有匹配主动作摘要、候选和帧范围且 `frameAligned=true` 时，才可将预览帧号加 `sourceStart` 映射到主动作。15 点预览无法校验手指和扭转。前 8 秒的自动预览无法证明更长片段均已检查。
- `peakPair`、`rotationPeakPair`、`contactPeakPair` 分别定位最大根位移、最大局部旋转和预测接触期间最大水平位移的相邻帧。无持续接触证据时最后一项为 null。帧号均对应原始主动作，在接缝或局部修订报告中仍可直接定位。
- `contactPairs` 统计至少一个足部通道持续接触的相邻帧对，`contactChannelPairs` 统计所有接触通道的帧对之和。31 帧四通道全部着地时，分别为 30 和 120。1.2.0 生成指标里的 `contactPairs` 曾按通道计数，应以新字段是否存在区分。足接触由模型或速度、高度估算，需要在角色和实际地面上复查。
- 旧编辑器包不支持 `editorVerifyOnly`。仅当该能力明确为真时可用 `verifyOnlyId` 恢复既有资产的回读，详见工程说明。
