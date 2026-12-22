# HyperLink Workbench and Motion Engine Integration Acceptance

[中文](WORKBENCH_MOTION.md) · **English**

To work with ready-made animation, query `hyperlink` with `action=capabilities, query=assets` directly. This query returns only asset handling guidance. When the workbench identifies inputs such as FBX or motion capture, load the inspection, guide, and status tools first. Load import, editing, analysis, and review on demand from the approved tools to reduce context usage in the first session. When using a local model, configure the context for the model's actual available window, and watch whether automatic summaries omit motion selection and file digests.

The workbench first filters tools by the existing permissions and component configuration. When the user mentions tasks such as FBX, Blender animation, BVH, motion capture, or UE Animation Sequence, prioritize `kimodo_info` and `motion_guide` among the allowed tools. Both the Chinese and English motion prompts in the workbench and the `hyperlink` `action=capabilities` response provide entry points. First check the current instance's capabilities, then read the `engine`, `assets`, and `delivery` topics for the task. When generation or re-evaluation is required, continue according to the steps and budget in the brief.

`motion_asset_inspect`, `motion_asset_ue`, `motion_asset_import`, `motion_keyframe`, and `motion_follow` reuse the existing queue, receipt, and `rlinkWait` mechanisms. While a job is still running, continue polling with the original ID and `kimodo_status`. Only the last three tools produce a downloadable `motion.npz` main motion. `sequence.ruyi.json` sampled by UE is source data; inspection reports are metadata. Viewing a receipt does not confirm hand and foot contact or delivery quality. Writing to the target project requires a separate access grant.

## Build Method

Ruyi Workbench has included these entry points since 3.1.0-rc.13. The build takes them as they are. Versions with HyperLink modules (`RUYI_HYPERLINK_CONTRACT = 1` in the source) read the descriptions in the motion engine's own tool list. The update steps below apply only to earlier workbench versions.

- When building from workbench source code, `build_host.py` checks and updates the workbench modules in a temporary directory, rebuilds the server script, and then packages the standalone Ruyi.exe. This path lets both entry points use the same bridge code.
- When a trusted Workbench Full archive is available, `build.py` replaces only the relevant JS modules in the output, app/server.js, and the server digest and bridge markers in the existing HyperLink-build.json when generating the integrated package. The input archive, the installed workbench, and the precompiled Ruyi.exe remain unchanged. To update the standalone Ruyi.exe, first rebuild the host using the previous path.
- Use Node 24 and Python 3.11 or later. The build checks the module manifest, line numbers, the original server.js, declared digests, and known code locations, and uses Node to check the syntax of the new scripts. It stops on incompatible source code or partial upgrades. First verify the workbench version and modification points. Repeated builds do not insert the prompt more than once.

## Local Retest

Run the command below in this directory. The environment variable points only to a trusted local 2.0 Workbench Full archive. The test reads and executes the specified modules from it and uses only a temporary project and simulated MCP responses. Omitting the environment variable skips the real workbench part.

```powershell
$env:RUYI_WORKBENCH_ZIP = 'D:\release\Ruyi-HyperLink-2.0.0-7d85e22fb-full.zip'
python -B -m unittest -v test_workbench_motion
```

Checks include the manifest of the server modules, whether every script of the page is there, the result of updating an older version, and app/build.js --check. The tool catalog, waiting and polling, and receipts are covered by the workbench's own tests. Model inference, real editor sampling, and full-package startup must be tested separately according to their respective acceptance processes.
