# 如意动作引擎 · Ruyi Motion Engine 2.5.0-preview.1

**中文** · [English](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/public/README_EN.md)

准备完成后查看 [动作生成、局部重做、诊断与循环](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/MOTION_2.md) 和 [编辑器授权与回读](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/EDITORS.md)。已有 1.x 工程请保留原工作目录，先在新目录验证工作流和素材，再决定是否更新登记。准备完成后，这些文档也在 RuyiMotion 目录里，断网时可直接打开。

已有动画请阅读包内 `RuyiMotion/ASSETS.md`。支持二进制 FBX、Blender Action 和 NLA、GLB、glTF、BVH 及本地授权的 UE Animation Sequence。让 Agent 先调用 `kimodo_info` 和 `motion_guide`，查询引擎能力及各格式的操作示例。

联网准备电脑可使用 AMD CPU 或 AMD 显卡。目标电脑建议使用 Windows 10/11 x64、支持 AVX 的处理器、至少 32 GB 内存和支持 CUDA 12.8 的 NVIDIA 显卡及驱动。请先阅读 [使用许可](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/NOTICE.md)。公开压缩包不含权重，准备时会从原站下载模型和运行库，下载即表示你接受它们各自的许可，包括 Meta Llama 3 Community License 和 NVIDIA Open Model License。首次准备需要访问 GitHub、PyPI、PyTorch、Microsoft 和 Hugging Face，预计下载约 32 GB。请在 NTFS 或 exFAT 磁盘上预留 60 GB 以上空间，目标机预留 45 GB 以上。

**不带模型的安装**：只用关键姿态做动作、换车、审片和导出时，双击 `Install-Light.cmd`（断网电脑先运行 `Prepare.cmd light`）。约下载 1 GB，装好约 2 GB，不需要显卡。没有一句话生成、按句子评分（`kimodo_score`）、时间轴编辑器、读视频和工作台的 `motion_build`（NPZ 和 motion.json 用 `kimodo_review` 看），其余功能相同。以后想要这些，在同一目录再运行 `Install.cmd`。

## 给断网电脑安装

1. 在联网 Windows 电脑上把 ZIP 完整解压到短路径，例如 `D:\RM`。路径只能有英文字母、数字和空格，目标电脑上也一样。如需 SMPL-X，先按下文完成一次登录。双击 **Prepare.cmd**。它在当前目录准备独立 Python、CUDA 版 PyTorch、本地文本编码器、8 或 9 个动作模型、评分模型、Blender 和视频工具，校验模型文件并自检。看到 READY 后再复制。准备过程不在这台电脑登记插件。
2. 只需把整个 **RuyiMotion** 子目录复制到断网电脑，例如 `D:\RuyiMotion`。保留目录结构。双击其中的 **Register.cmd** 完成检查和登记，重启如意工作台，启用如意动作引擎。若目标机提示缺少 MSVCP140 等运行库，先运行目录内的微软 VC_redist.x64.exe，再登记。
3. 双击 **Editor.cmd** 可以独立打开本机时间轴。其余功能、示例和卸载方法见 [操作手册](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/README.md)。工作台、Agent 对话服务和显卡驱动需自行部署。包内的 Llama 3 只用于动作文本编码。

如果只想装在当前联网电脑，直接双击 **Install.cmd**，它会依次执行准备和登记。断点续传或修复时，关闭正在使用本目录的程序，在原目录重跑。请勿合并多个版本的文件夹。遇到网络错误请确认上列站点可达，必要时配置 HTTPS_PROXY 或 UV_DEFAULT_INDEX。准备成功后可仅保留 RuyiMotion 目录。

## 升级与使用

升级 1.x、2.0、2.1、2.2、2.3 或 2.4.0 时请先保留旧目录和素材，在新目录准备 2.5.0-preview.1。关闭在用工具，将所需的 studio/jobs、studio/motions 和 studio/inbox 复制到新版空目录。不要复制本地工程授权。执行旧版 Unregister.cmd，再执行新版 Register.cmd。如意里仍使用 toolbox-kimodo，原 kimodo_* 和 motion_compose 调用继续可用。更换安装路径后需要按 ID 重新查询旧作业。1.2 已封存的文件会按原凭证核验，更早版本缺少的校验值会保留为未知。

如果丢失审片文件，先查 kimodo_status 的完整作业状态。需要找回主动作时可加 `"scope":"masters"` 单独检查所有主文件，再用 kimodo_review 对指定候选补片。原任务的完整交付状态保持不变。用法和约束见 RuyiMotion/MOTION_2.md。

联网准备机或离线目标机若缺少微软 VC++ 运行库，请先运行 RuyiMotion 内已下载的 VC_redist.x64.exe，再重试。Check.cmd 和 Register.cmd 均校验模型文件哈希。首次检查可能需要几分钟。

对 Agent 说「用 motion_compose 拼接这两段动作并导出 UE5 和 Blender」。详见 [全骨骼与 UE 导入](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/README.md)。默认操作文件都留在 studio 下，UE 端需要自己的骨架和启用 Python 的编辑器。

## 已获授权的 SMPL-X 用户

1. 请先用已获 [NVIDIA 模型授权](https://huggingface.co/nvidia/Kimodo-SMPLX-RP-v1) 的账号登录联网准备电脑上的 Hugging Face CLI。如果已用 `hf auth login` 登录，直接跳到下一步。**只在网页上登录过**时，双击 **Login-HuggingFace.cmd**，选择浏览器登录，按官方提示完成设备授权。无需提前安装 Python 或 hf。
2. 双击 **Prepare.cmd**。它会自动尝试下载锁定版本的 SMPL-X 模型并核对哈希。看到 **READY: 9 motion models. SMPL-X included.** 后再复制 RuyiMotion。离线电脑无需登录。
3. 如果看到 **SMPL-X NOT included**，表示只准备了 8 个模型。请检查账号授权和令牌的受限模型读取权限，再运行 Login-HuggingFace.cmd 和 Prepare.cmd。设置过 HF_TOKEN 的用户请确认该环境变量没有覆盖当前登录。已有文件经校验后可复用。

未登录或没有权限时仍可准备 8 个公开模型。已有授权快照也可放在 Prepare.cmd 旁的 gated 目录，优先使用该快照（版本 `1419ba56b734c48bbafb41fefa84088ca94583b5`，保留 stats 子目录）。请保持 Hugging Face 的登录缓存位于 RuyiMotion 之外，只复制 RuyiMotion，不要复制 tools、gated、令牌或登录缓存。SMPL-X 限获授权的非商用内部科研使用，不得转发。人体网格需另行授权。

## 上游组件

随包的 Kimodo 去掉了 `beta.npy` 和 `mean_hands.npy` 两个文件，它们看起来是 SMPL-X 人体模型的数据，不能转发。没有它们时，SMPL-X 动作导出为 AMASS 会写入标准体型和平伸的手。自己加了 `SMPLX_NEUTRAL.npz` 的话，时间轴里的人体也是这样。其余功能不受影响。

本发行包包含预编译的 Kimodo、MotionCorrection、Viser、SOMA-X、如意参考动作组件及 uv。许可证见 RuyiMotion/notices。MotionCorrection 使用 [Eigen 3.4.0 源码](https://gitlab.com/libeigen/eigen/-/tree/3.4.0) 和 [pybind11 v2.11.1](https://github.com/pybind/pybind11/tree/v2.11.1)。组件版本和构建步骤见仓库 kimodo/BUILD.md。
