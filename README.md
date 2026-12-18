# 如意 Motion Engine

如意工作台（[ruyi-workbench-oss](https://github.com/wangzhe04/ruyi-workbench-oss)）的本地动作生成与交付引擎。它在 Windows 本机离线运行 Kimodo 系列模型，并负责候选试镜、质量门、审片、局部修改、拼接循环，以及向 Godot、Blender、UE 的交付与回读验证。

本仓库自 2.0 起从 [ruyi-toolbox](https://github.com/wangzhe04/ruyi-toolbox) 拆出，采用 **Business Source License 1.1**：个人、教学、非商业研究、评估和原型开发可免费使用；用于商业产品的正式制作或对外提供服务需取得商业授权。每个版本发布四年后自动转为 Apache-2.0。部分文件仍为 Apache-2.0，详见 [LICENSING.md](LICENSING.md)。工作台本体保持开源。

## 目录

| 目录 | 内容 |
|---|---|
| [kimodo/](kimodo/README.md) | Motion Engine：MCP 服务、生成与质量检查、编辑器交付。[2.0 功能](kimodo/MOTION_2.md)、[编辑器](kimodo/EDITORS.md)、[构建](kimodo/BUILD.md) |
| [motion-reference/](motion-reference/README.md) | 可选的视频参考动作与 Blender 工程组件（Apache-2.0） |
| [hyperlink/](hyperlink/README.md) | HyperLink 整合包的打包脚本（工作台 + Motion + ASR） |
| [acceptance/](acceptance/README.md) | 验收台：在隔离环境里让智能体做动作、导入 Godot 和 UE、拍下来看 |
| [docs/](docs/10-ruyi-hyperlink.md) | HyperLink 协议与本地 GPU 排队协议（Apache-2.0） |

与工作台的对接面是组件登记约定（`%USERPROFILE%\.ruyi-toolbox\components\*.json`）和 MCP 协议，见 ruyi-toolbox 的 `docs/00-component-registry.md`。登记路径沿用 `.ruyi-toolbox`，以兼容已安装的工作台。

## 测试

在 `kimodo/` 目录用带依赖的 Python 3.11 运行，测试使用假后端，不需要模型或 GPU：

```powershell
python -I -B -X utf8 -m unittest discover -s . -p "test*.py"
```
