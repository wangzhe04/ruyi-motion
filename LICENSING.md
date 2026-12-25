# 许可说明 / Licensing

本仓库同时包含两种许可的代码。以文件为准，下表未列出的文件均适用 [LICENSE](LICENSE)（Business Source License 1.1）。

This repository contains code under two licenses. Every file not listed below is licensed under the Business Source License 1.1 in [LICENSE](LICENSE).

| 路径 / Path | 许可 / License | 原因 / Why |
|---|---|---|
| `motion-reference/`（全部） | Apache-2.0，见 [LICENSE-APACHE](LICENSE-APACHE) | 与 Blender `bpy`（GPL）在同一进程运行，0.2.0 已按 Apache-2.0 发布 / runs in-process with GPL Blender `bpy`; 0.2.0 was already published under Apache-2.0 |
| `kimodo/bake.py`、`kimodo/motion_editor_blender.py`、`kimodo/motion_asset_blender.py`、`kimodo/motion_picture_blender.py`、`kimodo/motion_cast_picture_blender.py`、`kimodo/motion_cast_blend.py`、`kimodo/verify_asset_blender.py`、`kimodo/verify_motion_glb.py`、`acceptance/native_blender.py` | Apache-2.0 | 在独立的 Blender Python 进程中导入 `bpy`，引擎仅通过子进程和文件与其交互 / imported by a separate Blender Python process; the engine talks to them only through a subprocess and files |
| `kimodo/ruyi_compute.py`、`kimodo/test_compute.py`、`docs/11-ruyi-compute.md`、`docs/11-ruyi-compute_EN.md` | Apache-2.0 | 与开源的 Ruyi ASR 共用的本地 GPU 排队协议 / local GPU queue protocol shared with the open-source Ruyi ASR |
| `kimodo/stage_models.py` | Apache-2.0 | 与 Ruyi ASR 安装包共用的模型准备脚本 / model staging script shared with the Ruyi ASR installer |
| `docs/10-ruyi-hyperlink.md`、`docs/10-ruyi-hyperlink_EN.md`、`docs/ruyi-hyperlink-v1.schema.json` | Apache-2.0 | 开源工作台实现的公开协议 / public protocol implemented by the open-source workbench |

`dev/`（开发用脚本与样本，不随发行包分发）没有例外，适用 BSL 1.1。

`dev/` (scripts and fixtures for development, not shipped) has no exception: BSL 1.1.

## 历史版本 / Earlier versions

此前已在 [ruyi-toolbox](https://github.com/wangzhe04/ruyi-toolbox) 以 Apache-2.0 公开的代码和发行包，原有授权继续有效，不受本仓库许可变更影响。本仓库从加入 LICENSE 的提交起，除上表所列外，均按 BSL 1.1 授权。

Code and releases already made public in ruyi-toolbox under Apache-2.0 keep that license. From the commit that adds LICENSE, this repository is licensed under BSL 1.1 unless listed above.

## 第三方组件 / Third-party components

模型、权重和第三方库不采用本仓库的许可，各自遵循原许可，见 [kimodo/NOTICE.md](https://github.com/wangzhe04/ruyi-motion/blob/main/kimodo/NOTICE.md)。其中 Kimodo-SMPLX-RP-v1 仅限非商用，取得本仓库的商业授权也不代表可以商用该模型。

Models, weights and third-party libraries keep their own licenses; see kimodo/NOTICE.md. Kimodo-SMPLX-RP-v1 is non-commercial only; a commercial license for this repository does not extend to that model.

## 商业授权 / Commercial licensing

超出 LICENSE 中 Additional Use Grant 范围的使用需取得商业授权，请联系授权方。

Use beyond the Additional Use Grant in LICENSE requires a commercial license from the Licensor.
