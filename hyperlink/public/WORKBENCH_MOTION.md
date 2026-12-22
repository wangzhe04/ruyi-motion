# HyperLink 工作台与动作引擎接入验收

**中文** · [English](WORKBENCH_MOTION_EN.md)

处理现成动画可直接查 `hyperlink` 的 `action=capabilities, query=assets`。该查询只返回素材处理指引。工作台识别出 FBX、动捕等输入时先加载检查、指南和状态工具。导入、编辑、分析和审片按需从已获准的工具中加载，减少首次会话的上下文占用。使用本地模型时，按模型实际可用窗口配置上下文，注意观察自动摘要是否遗漏动作选择和文件摘要。

工作台先按现有权限和组件配置筛选工具。当用户提到 FBX、Blender 动画、BVH、动捕、UE Animation Sequence 等任务时，在允许的工具中优先显示 `kimodo_info` 和 `motion_guide`。工作台的中英文动作提示和 `hyperlink` 的 `action=capabilities` 回答都提供入口。先核对当前实例的能力，再按任务阅读 `engine`、`assets` 和 `delivery` 主题。需要生成或复评时继续按 brief 给出的步骤和预算执行。

`motion_asset_inspect`、`motion_asset_ue`、`motion_asset_import`、`motion_keyframe` 和 `motion_follow` 复用已有的队列、回执与 `rlinkWait` 机制。作业仍在进行时用原 ID 和 `kimodo_status` 续查。只有最后三个工具会产出可下载的 `motion.npz` 主动作。UE 采样的 `sequence.ruyi.json` 是源数据，检查报告属于元数据。查看回执不代表已确认手脚接触或交付质量。写入目标工程另需授权。

## 构建方式

如意工作台从 3.1.0-rc.13 起自带这些入口，构建时原样使用，不再改动。带 HyperLink 模块的版本（源码里有 `RUYI_HYPERLINK_CONTRACT = 1`）直接读动作引擎工具清单里的说明。下面的更新步骤只用于更早的工作台版本。

- 从工作台源代码构建时，`build_host.py` 在临时目录检查并更新工作台模块，重建服务端脚本，再打包独立 Ruyi.exe。这条路径可使两个入口使用同一套桥接代码。
- 已有可信 Workbench Full 压缩包时，`build.py` 在生成整合包时只替换输出中的相关 JS 模块、app/server.js 以及已有的 HyperLink-build.json 里的服务端摘要与桥接标记。输入包、已安装的工作台和预编译 Ruyi.exe 保持原样。如果要更新独立 Ruyi.exe，请先用上一条路径重新构建宿主。
- 使用 Node 24 与 Python 3.11 或以上。构建会核对模块清单、行号、原始 server.js、已声明的摘要和已知代码位置，用 Node 检查新脚本的语法。遇到不兼容的源码或局部升级会停止，先核实工作台版本和修改点。重复构建不会重复插入提示。

## 本地复测

在本目录运行以下命令，环境变量只指向本机可信的 2.0 Workbench Full 压缩包。测试从中读取并执行指定模块，只使用临时项目和模拟的 MCP 响应。省略环境变量会跳过真实工作台部分。

```powershell
$env:RUYI_WORKBENCH_ZIP = 'D:\release\Ruyi-HyperLink-2.0.0-7d85e22fb-full.zip'
python -B -m unittest -v test_workbench_motion
```

检查项包括服务端模块清单、页面脚本是否齐全、旧版的更新结果和 app/build.js --check。工具目录、等待续查和回执由工作台自己的测试覆盖。模型推理、真实编辑器采样与整包启动需按各自验收流程另测。
