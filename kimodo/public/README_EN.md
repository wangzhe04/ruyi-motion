# Ruyi Motion Engine 2.5.0-preview.1

[中文](README.md) · **English**

This is the installation guide for the Windows x64 package. Read the [license notes](../NOTICE_EN.md) first. When the setup is done, see [making, editing and checking motion](../MOTION_2_EN.md) and [editor access and read-back](../EDITORS_EN.md).

To reuse animation you already have, read [this guide](../ASSETS_EN.md). It covers binary FBX, Blender Actions and NLA, GLB, glTF, BVH and UE Animation Sequences you granted locally. Let the agent call `kimodo_info` and `motion_guide` first. They list what the engine can do and show an example for each format.

The connected PC that prepares the files may have an AMD processor or an AMD graphics card. For the PC that runs the engine we recommend Windows 10 or 11 x64, a processor with AVX, at least 32 GB of memory, and an NVIDIA card and driver with CUDA 12.8 support.

The public ZIP contains no weights. The setup downloads models and runtimes from their own sites. By downloading them you accept their licenses, including the Meta Llama 3 Community License and the NVIDIA Open Model License. The first setup needs access to GitHub, PyPI, PyTorch, Microsoft and Hugging Face and downloads about 32 GB. Keep more than 60 GB free on an NTFS or exFAT drive, and more than 45 GB on the target PC.

If you have a 1.x project, keep its working folder. Try your workflow and your files in a new folder before you change the registration.

**Installation without models**: if you only make motion from key poses, fit it, review it and export it, run `Install-Light.cmd` (for a PC without a network run `Prepare.cmd light` first). It downloads about 1 GB, takes about 2 GB and needs no graphics card. Motion from a sentence, scores against a sentence (`kimodo_score`), the timeline editor, reading videos and `motion_build` of the workbench are missing (`kimodo_review` shows NPZ files and motion.json), everything else is the same. To add them later, run `Install.cmd` in the same folder.

## Install on a PC without internet access

1. On a connected Windows PC, extract the whole ZIP to a short path, such as `D:\RM`. The path may only have English letters, digits and spaces, also on the target PC. If you need SMPL-X, log in once as described below. Double-click **Prepare.cmd**. It sets up a separate Python, PyTorch with CUDA, the local text encoder, 8 or 9 motion models, the scoring model, Blender and the video tools in the current folder, checks the model files and tests itself. Copy the files only after you see READY. This step does not register the plug-in on this PC.
2. Copy only the whole **RuyiMotion** folder to the offline PC, for example to `D:\RuyiMotion`, and keep its structure. Double-click **Register.cmd** in it to check and register. Restart Ruyi Workbench and enable Ruyi Motion Engine. If the PC reports a missing runtime such as MSVCP140, run Microsoft's VC_redist.x64.exe in that folder first, then register.
3. Double-click **Editor.cmd** to open the local timeline by itself. For other functions, examples and removal, see the [manual](../README_EN.md). You install the workbench, the chat model service and the graphics driver yourself. The Llama 3 model in this engine only encodes motion text.

To install only on the connected PC you are using, double-click **Install.cmd**. It prepares and registers in one go. To resume a download or repair an installation, close programs that use the folder and run the same file again in the same folder. Do not merge folders of different versions. After a network error, check that the sites above can be reached, and set HTTPS_PROXY or UV_DEFAULT_INDEX if needed. After a successful setup you only need to keep the RuyiMotion folder.

## Upgrade and use

To upgrade from 1.x, 2.0, 2.1, 2.2, 2.3 or 2.4.0, keep the old folder and your files, and prepare 2.5.0-preview.1 in a new folder. Close the tools in use. Copy studio/jobs, studio/motions and studio/inbox into the empty folders of the new version. Do not copy local project grants. Run Unregister.cmd of the old version, then Register.cmd of the new one. Ruyi still uses toolbox-kimodo, and existing calls to kimodo_* and motion_compose keep working. After a change of the installation path, query old jobs again by their ID. Files sealed by 1.2 are checked against their original receipt. Checksums that older versions did not record stay unknown.

If review files are lost, first query the full job state with kimodo_status. To recover the master motion, add `"scope":"masters"` to check all master files on their own, then use kimodo_review to rebuild the film of the candidate you choose. The complete delivery state of the original job does not change. See [MOTION_2](../MOTION_2_EN.md) for usage and limits.

If the Microsoft VC++ runtime is missing on either PC, run the VC_redist.x64.exe that was downloaded into RuyiMotion and try again. Check.cmd and Register.cmd both check the hashes of the model files. The first check can take several minutes.

Tell the agent: "Use motion_compose to join these two motions and export them for UE5 and Blender." See [joining and UE import](../README_EN.md). Files stay in the studio folder by default. Unreal needs its own skeleton and an editor with Python enabled.

## SMPL-X for licensed users

1. Log in to the Hugging Face CLI on the connected PC with an account that has the [NVIDIA model license](https://huggingface.co/nvidia/Kimodo-SMPLX-RP-v1). If you have already used `hf auth login`, go to the next step. **If you have only logged in on the website**, double-click **Login-HuggingFace.cmd**, choose the browser login and follow the official steps. You do not need to install Python or hf first.
2. Double-click **Prepare.cmd**. It tries to download the pinned SMPL-X model and checks its hash. Copy RuyiMotion only after you see **READY: 9 motion models. SMPL-X included.** The offline PC does not need to log in.
3. If you see **SMPL-X NOT included**, only 8 models were prepared. Check the license of your account and the gated-model permission of your token, then run Login-HuggingFace.cmd and Prepare.cmd again. If you have set HF_TOKEN, make sure it does not override your login. Files that pass the check are reused.

Without a login or a license you still get the 8 public models. You can also put a snapshot you already have into the gated folder next to Prepare.cmd. It is used first (revision `1419ba56b734c48bbafb41fefa84088ca94583b5`, keep the stats subfolder). Keep the Hugging Face login cache outside RuyiMotion. Copy only RuyiMotion, never tools, gated, tokens or the login cache. SMPL-X is for licensed non-commercial internal research only and must not be passed on. The body mesh needs its own license.

## Upstream components

The Kimodo in this package comes without `beta.npy` and `mean_hands.npy`. They look like data of the SMPL-X body model, which may not be passed on. Without them, SMPL-X motion exported to AMASS gets the standard body shape and flat hands. If you add your own `SMPLX_NEUTRAL.npz`, the body in the timeline has them too. Nothing else changes.

The package contains the prebuilt Kimodo, MotionCorrection, Viser, SOMA-X, the Ruyi reference motion component and uv. Their licenses are in RuyiMotion/notices. MotionCorrection uses the [Eigen 3.4.0 sources](https://gitlab.com/libeigen/eigen/-/tree/3.4.0) and [pybind11 v2.11.1](https://github.com/pybind/pybind11/tree/v2.11.1). Component versions and build steps are in [BUILD](../BUILD_EN.md).
