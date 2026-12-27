# 从 FBX、Blender、glTF 和 BVH 读取角色动画

**中文** · [English](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/ASSET_BLENDER_EN.md)

使用引擎内置的 Blender 4.5.3 `bpy`，每个作业在独立进程求值。无需启动 Blender 桌面版、生成模型或视频检测器。交付的是 30 fps 的 SOMA 77 人形骨架动画。材质、网格、面部表情、形态键、事件和控制器不会写入主动作。

## 先找到动作，再导入

1. 用 `kimodo_info` 确认工作区，将源文件放入 `studio/inbox`。工具里的路径以 `studio` 为起点。仅处理来源可信的文件。Blender 工程还需要按下文进行本地登记。
2. 调用 `motion_asset_inspect`，传入 `{"source":"inbox/actor.fbx"}`。通过 `kimodo_status` 查询检查结果。回执截断时，打开作业目录的 `asset.json`。
3. 在 `armatures` 看角色对象名、骨骼名、父子层级及 `rig`。检查 `rig.ready`、`rig.missing`、`rig.mapping` 和警告。确认左右手脚，尤其留意只根据形状推断的骨架。在 `actions` 里找与该角色对应的动作，记录 `name`、`slot`、`frames`，FBX 还可查看 `take` 和 `layer`。
4. 通过 `motion_asset_import` 选择角色和动作。只有唯一匹配时才会自动选择。检查时用过的外部缓冲文件、坐标轴、帧率和骨骼映射也要传入导入请求。
5. 取完成作业的 `motion.npz`，用 `kimodo_review` 检查整体效果，用 `motion_analyze` 复核滑步和接触。需要查看原始三维骨架的细节时，对照源文件和导出工程检查手指、扭转、根位移。15 关节审片只能显示主要肢体。

## FBX

使用二进制 FBX 7.1 及以上、Blender 4.5 可读取的版本。ASCII 或老版本请在原始工具中另存为二进制并烘焙动画。导入参考文件中的坐标轴和单位，读取骨骼预旋转和后旋转，动画偏移为 0。跳过贴图加载。

多 Take 文件为各个栈、层和角色分别生成 Action。优先复制检查结果的完整 `name`。也能用唯一的 Take 名或其最后一个竖线后的短名。多个层需要叠加时，请先在原软件中烘焙为单层。例中 `Actor|Actor|Raise` 是 Blender 读入后的动作名，原 Take 为 `Actor|Raise`。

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

- 有显式绑定矩阵时优先使用。只有骨架和动画的 FBX 也可以读取，但缺矩阵时会使用文件中的默认变换。如果它们恰好是某个弯腰或扭腕的动作帧，会影响恢复静止姿态和扭转。出现 `bind matrices` 警告时复核静止姿态，必要时连蒙皮一起导出。
- 支持常见 Mixamo 骨架和 UE Manny、Quinn 的人形骨骼命名。检测错误时可在两次请求里都加 `"mapping":{"hips":"mixamorig:Hips","leftupperarm":"mixamorig:LeftArm"}`。值必须使用本文件实际读到的名称。UE 原生序列另见 [Animation Sequence 指南](ASSET_UE.md)。

## Blender 工程中的 Action 和 NLA

在引擎安装目录用 PowerShell 登记自己信任的文件。检查和导入都要求此文件版本的摘要已登记。修改文件后需重新登记。撤销时使用内容相同的那份文件。

```powershell
.\runtime\python.exe -I .\motion_asset_access.py trust-blend .\studio\inbox\actor.blend
```

直接选 Action 时按动作自己的帧区间取样。若同一动作包含多个对象插槽，按检查结果中的 `slot` 标识选择。下例中的 `OBActor` 是插槽标识。此方式会关闭该骨架上的 NLA 混合，只播放选定插槽。

```json
{"source":"inbox/actor.blend","armature":"Actor","action":"Raise","slot":"OBActor"}
```

要读取整个场景时间线的动画，包括 NLA 的时间偏移、混合和约束求值，使用 `scene`。此时不要传 `action` 或 `slot`。例中从场景起始帧开始跳过 3 帧，取后续 31 帧。

```json
{"source":"inbox/actor.blend","armature":"Actor","scene":true,"startFrame":3,"endFrame":34}
```

读取已保存的活动场景和当前视图层。导入前请让目标骨架在该视图层可用，保存需要的 Action。用到外部链接库时，先在工程副本中将数据本地化。自动执行脚本已关闭。依赖扩展、脚本驱动、外部缓存或特殊控制器的角色应先烘焙到变形骨骼，再在原工程中核对。关闭脚本不能隔离 Blender 的所有原生文件解析行为。

撤销本地信任时运行以下命令。

```powershell
.\runtime\python.exe -I .\motion_asset_access.py revoke-blend .\studio\inbox\actor.blend
```

## GLB 和 glTF

支持 glTF 2.0 中可由 Blender 还原成 Armature 的骨架和动画。仅有物体、相机或形态键动画时，请先导出带骨架和蒙皮的文件。自包含 GLB 或内嵌缓冲数据的 glTF 直接传 `source`。分离的 glTF 需要把外部二进制缓冲文件放在对应相对位置，并在检查和导入时逐个声明。纹理不参与动作求值。

```json
{"source":"inbox/actor.gltf","buffers":["inbox/actor.bin"],"action":"Raise","sourceFps":60}
```

glTF 用秒记录时间，默认每秒取 30 帧。快动作可增加 `sourceFps`。上例按 60 fps 采样，再由引擎统一到 30 fps。

## 通用 BVH

普通 BVH 按文件里的关节层级和旋转通道读取。默认 Y 向上、−Z 向前。Z 向上时默认 Y 向前。可按实际来源设置彼此垂直的两个方向。示例适用于从 Blender 原生 BVH 导出器写出的 Z 向上文件。检查会核对静止骨架是否站立：头不在髋上方或脚不在下方时，`rig.ready` 为 false，`rig.error` 写明应改用的 `bvhUp` 和 `bvhForward`。

```json
{"source":"inbox/actor.bvh","bvhUp":"Z","bvhForward":"Y"}
```

帧率由 `Frame Time` 求得。文件必须有帧数、时间栏和完整的每帧通道数。未标单位的厘米或毫米数据通常会给出腿长警告，先检查自动缩放结果。`kimodo_convert` 写出的 SOMA BVH 不走这里，请交给 `kimodo_convert` 转回；误传时检查结果会提示。

## 采样、方向与边界

- 检查里的动作 `startFrame` 和 `endFrame` 是原时间线上的首、末关键帧，均包含在内。**导入请求的帧号从片段起点按 0 计，右端不含**。例如检查显示原帧 100 至 130，导入全部 31 帧可省略范围，或传 `startFrame=0`、`endFrame=31`。覆盖帧率时，FBX、Blend 和 BVH 保留原采样点，按新帧率解释播放速度。
- 读取世界空间骨骼变换，包含骨架对象和父级的运动。绑定坐标固定在场景起点或文件参考帧，裁切不重置角色的转向。镜像或奇异缩放需先烘焙成正缩放，非均匀缩放会影响旋转精度。
- 默认根据腿长估算位移倍率，`scale` 可手动覆盖。若源骨架已是米制且要保持移动距离，可设为 1。默认 `rootMotion="travel"`，`inPlace` 去除水平行进。人站着的地方默认落在零高度，腾空或离地片段可用 `groundOffsetMetres` 调整。
- 单次输入总量上限 128 MiB，最多 64 个骨架对象，每个最多 512 根骨。取样区间 3 至 9600 帧，关节数乘采样帧数不超过 100 万。BVH 全文件解析另有 200 万关节样本上限。转为 30 fps 后保留 3 至 3600 帧。超过范围时先拆分或裁切。

## 在源码目录验证

在 `kimodo` 目录用含 `bpy==4.5.3` 的 Python 3.11 执行 `python -I -B -X utf8 verify_asset_blender.py`。脚本在临时目录生成原创 22 关节测试角色，验证蒙皮和无蒙皮 FBX、多 Take、双插槽 Action、NLA 偏移、两种 glTF 缓冲方式、GLB、BVH、根位移和裁切前后的转向。要保留可复现的测试资产，可追加 `--generate <新目录>`。
