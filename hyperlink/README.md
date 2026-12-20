# Ruyi HyperLink 2.0.0

**中文** · [English](README_EN.md)

- [历史发布版本](https://github.com/wangzhe04/ruyi-toolbox/releases)（本分支的 2.0 构建需在本地验收）
- [联网准备和离线安装](public/README.md)
- [协议与兼容说明](../docs/10-ruyi-hyperlink.md)
- [动作工具与质量检查](../kimodo/MOTION_2.md)。工作台仓库中同版本的 docs/architecture/ruyi-hyperlink-project.md 说明交互式审片与迁移。

## 复现发行构建

1. 分别检出工作台、本仓库和 [ruyi-toolbox](https://github.com/wangzhe04/ruyi-toolbox) 对应的提交。按 [Motion 构建文档](../kimodo/BUILD.md) 生成公开 ZIP。在 ruyi-toolbox 根目录用 `python asr-shim/public/build.py D:\release` 生成独立的 ASR 公开 ZIP。构建脚本依赖 uv 0.12.2 的 Windows x64 PyPI 发行。
2. 在工作台运行 `node ruyi-workbench/app/build.js --check`，使用仓库锁定的 Windows x64 Node 24.14.0、MinGW-w64、通过校验的 ACC 离线目录及对应源码、EmbeddingGemma CPU Q4 配置。运行 `ruyi-workbench/tools/package-offline.ps1`，传入 `-IncludeAcc -Variant full -AccOfflineSource <ACC> -MediaSourcesRoot <sources> -Gemma2Profile <profile>`。检查源码、运行时、许可和产物完整性。
3. 回到本仓库，用以下命令将三个公开包合并为一次下载。禁止将任何已运行 Prepare 的目录、加密凭据、用户项目或受限权重作为发行输入。

```powershell
$wb = 'D:\build\ruyi-workbench-oss'
python hyperlink/public/build.py D:\release "$wb\ruyi-workbench\dist\Ruyi-full.zip" D:\release\RuyiMotionEngine-2.0.0-Windows-x64.zip D:\release\RuyiASR-0.2.0-Windows-x64.zip $wb
```

如需非交互验收，使用 `Prepare.cmd unattended`，准备完复制整个 Offline 目录到空路径，在同一 PowerShell 进程中将 `$env:RUYI_TOOLBOX_HOME` 设为测试用的空目录，再将 `$env:RUYI_TOOLBOX_COMPONENTS_DIR` 设为 `Join-Path $env:RUYI_TOOLBOX_HOME components`。前者指定工作台和 Motion 的根目录，后者指定 ASR 的登记目录。两者同时设置后运行 `Install.cmd unattended`。确认三个组件登记均指向新目录。在工作台运行 `dev-harness/ruyi-hyperlink.e2e.js`，附加参数为登记根目录、多个候选的作业 ID、局部替换后的作业 ID 及原始候选编号。该测试会在指定引擎新建拼接作业。编辑器测试另需可信的一次性工程。

### 从已验证的工作台 Full 复用固定依赖

当工作台原生壳、运行时、ACC 及语义引擎与 3.1 Preview 4 相同时，可以用下列命令替代第 2 步。构建器拒绝不匹配的 ZIP 摘要、非后继提交及应用和手册范围之外的发行变更。它从指定 Git 提交重新装配应用并检查源码与服务端的一致性，重新构建 Ruyi.exe。打包只读提交内容，不收录未提交文件。pkg 的 ACC 查找提示对应 Full 包中的独立外部目录，需在解压后的完整目录复验。

```powershell
$builder = 'D:\build\host-builder'
New-Item -ItemType Directory -Path $builder
Copy-Item "$wb\ruyi-workbench\package*.json" -Destination $builder
npm.cmd ci --prefix $builder --ignore-scripts --no-audit --no-fund
python hyperlink/public/build_host.py D:\release $wb D:\input\Ruyi-v3.1.0-preview.4-full.zip "$builder\node_modules\@yao-pkg\pkg" --revision HEAD
```

将第 3 步的工作台路径改为新生成的 `Ruyi-HyperLink-2.0.0-<提交前九位>-full.zip`。该方法用于本地候选验收。发布前仍需执行公开包的内容、启动和离线检查。
