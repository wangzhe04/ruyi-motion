# 如意动作引擎 · Ruyi Motion Engine

**中文** · [English](README_EN.md)

在自己的 Windows 电脑上做角色动画。智能体可以像动画师一样摆关键姿态，也可以用一句话生成动作；引擎负责脚步、抓握、道具和重心，检查哪里不对，再交付到 Unreal、Godot 和 Blender。

它是[如意工作台](https://github.com/wangzhe04/ruyi-workbench-oss)的可选组件，通过标准 MCP 提供工具，其他支持 MCP 的客户端也能使用。动作计算在本机完成，准备好以后可以断网运行。

## 能做什么

- **关键姿态做动作**：写出几个姿态，引擎补出中间过程。自动迈步，也可以指定恰好走几步；支持上下台阶、坐下站起、双手持物和换手。
- **上车、开门、坐下**：写车和门的地点名，不写坐标。门由手带动，同一段表演可以一次配到多款车上。
- **多人互动**：握手、递东西、打斗、搀扶、合抬，2 到 6 人一起求解，被打中的人会有反应。
- **表演**：呼吸和重心、累或骄傲等风格、踩拍子、边说边比手势、眼神和嘴形，头发和披风跟着晃。
- **一句话生成动作**：在本机运行 Kimodo 系列模型，可以一次出多个候选，自动排除不合格的。
- **道具跟着手走**：剑、枪、箱子、工具会保持握法，袋子、水桶、灯笼会自然下垂。
- **修改和拼接**：只改一只手或一段时间，其余部分不变；多段动作可以拼接、变速和循环。
- **检查和审片**：报告脚滑、手陷进门板、穿插、关节拧过头和重心不稳，并给出动作图和预览片。
- **交付和回读**：导入 Unreal、Godot、Blender 后读回来核对，各软件对骨架的要求不同：Unreal 要用与 Manny 或 Quinn 兼容的网格；Godot 可以用你自己的角色，骨骼名看不出部位时按形状识别；Blender 里新增的是引擎自己的骨架。Unity 没有实测过。
- **导出 GLB**：一秒内写出 `motion.glb`，含骨架、蒙皮素体、动画和场景物体，一套动作可放进同一个文件，可放进 Godot、three.js 或 Blender。Unity 也读 GLB，但没有实测过。
- **复用已有动画**。直接读二进制 FBX、Blender Action 与 NLA、GLB、glTF、BVH 和已授权的 UE Animation Sequence，重定向到 SOMA 77。见 [现成动画导入](kimodo/ASSETS.md)。
- **参考本地视频**：可选组件，把一段单人视频转成可编辑的动作参考。

通过 MCP 或 HyperLink 操作时，先查 `kimodo_info.rlink.agent.routes`，再按需调用 `motion_guide` 的 `engine`、`assets`、`delivery` 主题。

`motion_guide` 自带战斗、日常、搬运、地形等 93 个动作配方，`motion_plan` 会在动手前指出缺少的关键姿态。

## 安装

1. 从[发布页](https://github.com/wangzhe04/ruyi-motion/releases)下载 Windows x64 安装包，完整解压到短路径，例如 `D:\RM`。
2. 双击 `Install.cmd`。首次准备约下载 32 GB，建议预留 60 GB。装过旧版的，先双击旧文件夹里的 `Unregister.cmd`，它不会删除作品。
3. 重启如意工作台，启用如意动作引擎。

**不带模型的安装**：只用关键姿态做动作、换车、审片和导出时，双击 `Install-Light.cmd`（断网电脑先运行 `Prepare.cmd light`）。约下载 1 GB，装好约 2 GB，不需要显卡。没有一句话生成、按句子评分（`kimodo_score`）、时间轴编辑器、读视频和工作台的 `motion_build`（NPZ 和 motion.json 用 `kimodo_review` 看），其余功能相同。以后想要这些，在同一目录再运行 `Install.cmd`。

要装到断网电脑，先在联网电脑运行 `Prepare.cmd`，再复制 `RuyiMotion` 目录并双击 `Register.cmd`。完整步骤见[安装说明](kimodo/public/README.md)。

| | 建议配置 |
|---|---|
| 系统 | Windows 10 或 11，64 位 |
| 内存 | 32 GB |
| 显卡 | 支持 CUDA 12.8 的 NVIDIA 显卡。只用关键姿态做动作时不需要显卡推理 |

## 试一试

在如意工作台里直接说：

- 「做一段提着水桶走五步，放下，再直起身的动作，给我看侧面的图。」
- 「把这两段动作接起来，接缝处看一下脚。」
- 「把第二段导入我的 Unreal 工程，导入后检查一遍。」

检查通过不等于好看，成片请自己看一遍。

## 目录

| 目录 | 内容 |
|---|---|
| [kimodo/](kimodo/README.md) | Motion Engine：MCP 服务、生成与质量检查、编辑器交付。[功能说明](kimodo/MOTION_2.md)、[编辑器](kimodo/EDITORS.md)、[构建](kimodo/BUILD.md) |
| [motion-reference/](motion-reference/README.md) | 可选的视频参考动作与 Blender 工程组件（Apache-2.0） |
| [hyperlink/](hyperlink/README.md) | HyperLink 整合包的打包脚本（工作台 + Motion + ASR） |
| [acceptance/](acceptance/README.md) | 验收台：在隔离环境里让智能体做动作、导入 Godot 和 UE、拍下来看 |
| [docs/](docs/10-ruyi-hyperlink.md) | HyperLink 协议与本地 GPU 排队协议（Apache-2.0） |

## 与工作台的关系

与工作台的对接面是组件登记约定（`%USERPROFILE%\.ruyi-toolbox\components\*.json`）和 MCP 协议，见 ruyi-toolbox 的 `docs/00-component-registry.md`。登记路径沿用 `.ruyi-toolbox`，以兼容已安装的工作台。

## 开发与测试

在 `kimodo/` 目录用带依赖的 Python 3.11 运行，测试使用假后端，不需要模型或 GPU：

```powershell
python -B -X utf8 run_tests.py all
```

## 许可

自 2.0 起采用 **Business Source License 1.1**：个人、教学、非商业研究、评估和原型开发可免费使用；用于商业产品的正式制作或对外提供服务需取得商业授权。每个版本发布四年后转为 Apache-2.0。部分文件现在就是 Apache-2.0，见 [LICENSING.md](LICENSING.md)。

模型和第三方库遵循各自的许可，见 [NOTICE](kimodo/NOTICE.md)。安装包不含模型权重。1.x 版本在 [ruyi-toolbox](https://github.com/wangzhe04/ruyi-toolbox) 以 Apache-2.0 发布，原有授权继续有效。
