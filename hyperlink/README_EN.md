# Ruyi HyperLink 2.0.0

[中文](README.md) · **English**

- [Release history](https://github.com/wangzhe04/ruyi-toolbox/releases) (the 2.0 build for this branch must be accepted locally)
- [Network preparation and offline installation](public/README_EN.md)
- [Protocol and compatibility notes](../docs/10-ruyi-hyperlink_EN.md)
- [Motion tools and quality checks](../kimodo/MOTION_2_EN.md). docs/architecture/ruyi-hyperlink-project.md at the same version in the workbench repository describes interactive review and migration.

## Reproduce the release build

1. Check out the corresponding commits in the workbench, this repository, and [ruyi-toolbox](https://github.com/wangzhe04/ruyi-toolbox) separately. Build the public ZIP according to the [Motion build documentation](../kimodo/BUILD_EN.md). In the ruyi-toolbox root directory, generate the standalone ASR public ZIP with `python asr-shim/public/build.py D:\release`. The build script depends on the Windows x64 PyPI distribution of uv 0.12.2.
2. In the workbench, run `node ruyi-workbench/app/build.js --check`, using the repository-pinned Windows x64 Node 24.14.0, MinGW-w64, the verified ACC offline directory and corresponding source, and the EmbeddingGemma CPU Q4 configuration. Run `ruyi-workbench/tools/package-offline.ps1`, passing `-IncludeAcc -Variant full -AccOfflineSource <ACC> -MediaSourcesRoot <sources> -Gemma2Profile <profile>`. Check the source, runtime, licenses, and artifact integrity.
3. Return to this repository and combine the three public packages into one download with the following command. Any directory on which Prepare has been run, encrypted credentials, user projects, or restricted weights must not be used as release input.

```powershell
$wb = 'D:\build\ruyi-workbench-oss'
python hyperlink/public/build.py D:\release "$wb\ruyi-workbench\dist\Ruyi-full.zip" D:\release\RuyiMotionEngine-2.1.0-Windows-x64.zip D:\release\RuyiASR-0.2.0-Windows-x64.zip $wb
```

For non-interactive acceptance, use `Prepare.cmd unattended`. After preparation, copy the entire Offline directory to an empty path. In the same PowerShell process, set `$env:RUYI_TOOLBOX_HOME` to an empty directory for testing, then set `$env:RUYI_TOOLBOX_COMPONENTS_DIR` to `Join-Path $env:RUYI_TOOLBOX_HOME components`. The former specifies the root directory for the workbench and Motion; the latter specifies the ASR registration directory. After setting both, run `Install.cmd unattended`. Confirm that all three component registrations point to the new directory. In the workbench, run `dev-harness/ruyi-hyperlink.e2e.js` with additional arguments: the registration root directory, the multi-candidate job ID, the job ID after partial replacement, and the original candidate number. The test creates a new join job in the specified engine. The editor test also requires a trusted one-off project.

### Reuse pinned dependencies from a verified workbench Full

When the workbench native shell, runtime, ACC, and semantic engine are the same as in 3.1 Preview 4, you can use the following command instead of step 2. The builder rejects mismatched ZIP digests, non-descendant commits, and release changes outside the application and manual scope. It reassembles the application from the specified Git commit, checks source and server consistency, and rebuilds Ruyi.exe. Packaging reads only committed content and does not include uncommitted files. The ACC lookup hint in pkg corresponds to a separate external directory in the Full package. It must be re-verified in the complete extracted directory.

```powershell
$builder = 'D:\build\host-builder'
New-Item -ItemType Directory -Path $builder
Copy-Item "$wb\ruyi-workbench\package*.json" -Destination $builder
npm.cmd ci --prefix $builder --ignore-scripts --no-audit --no-fund
python hyperlink/public/build_host.py D:\release $wb D:\input\Ruyi-v3.1.0-preview.4-full.zip "$builder\node_modules\@yao-pkg\pkg" --revision HEAD
```

Change the workbench path in step 3 to the newly generated `Ruyi-HyperLink-2.0.0-<first nine commit characters>-full.zip`. This method is for local candidate acceptance. Before release, still perform the public package content, startup, and offline checks.
