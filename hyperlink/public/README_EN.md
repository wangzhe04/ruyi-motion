# Ruyi HyperLink 2.5.0-preview.1 · Windows x64

[中文](README.md) · **English**

This candidate package contains the preparation programs for Ruyi Workbench Full with HyperLink 2.0 integrated, Motion Engine 2.5.0-preview.1, and ASR 0.2.0. The workbench is based on the media branch of 3.1 Preview 4. Open the HyperLink project panel in the session to review, compare, save plans, align subtitles, and restore edits. See ruyi-hyperlink-project.md in Offline/docs for details. Existing MCP clients can still use the motion tools.

## Prepare on an online computer

1. Extract to a new short path, for example `D:\RL`. The path may only have English letters, digits and spaces. The preparation computer can be an AMD computer. Prefer NTFS and reserve at least 85 GB. First read `Online\Motion\RuyiMotion\NOTICE.md`, `Online\Motion\README.md`, and `Online\ASR\README.md`.
2. If SMPL-X is needed, first run `Login-HuggingFace.cmd` in the root directory with a licensed Hugging Face account. The same Windows user already logged in to HF CLI on that computer can continue directly. Browser login does not automatically log in the command line. SMPL-X weights are limited to internal non-commercial research within the license scope.
3. Double-click `Prepare.cmd` in the root directory. It first prepares Motion, then reuses verified CUDA installer files to prepare ASR. Initial preparation downloads about 35 GB. You can retry after a network interruption. Without SMPL-X permission, you can still use the other eight motion models. When you need the ninth model, confirm that Motion displays `SMPL-X included`. When complete, you should see the overall READY prompt.
4. Copy the entire `Offline` folder to a removable drive. The directory should contain Workbench, RuyiMotion, RuyiASR, and Install.cmd. Do not copy Online, the HF login cache, or authorized project configuration. The prepared directory is for authorized users only, within the license scope. Do not redistribute it publicly.

## Install on an offline NVIDIA computer

1. Copy Offline in full to a local short path, for example `D:\RL`. The path may only have English letters, digits and spaces. Recommended: Windows x64, 32 GB or more RAM, an NVIDIA driver that supports CUDA 12.8, and 60 GB or more reserved. If the Microsoft runtime is missing, first install the bundled `VC_redist.x64.exe` in RuyiMotion.
2. Close Ruyi and double-click `Install.cmd`. Wait for model digest verification and registration. If an active Motion copy exists, first run Unregister.cmd in the old directory. ASR updates the same-name registration for the current user. Re-register after moving the installation directory. To uninstall, run Unregister.cmd for each of the two components.
3. Run `Workbench\Start-Workbench.cmd`. Enable Toolbox auto-discovery, allow toolbox-kimodo in the session, and select local ASR in speech settings. The user configures chat and vision models and the UE and Godot editors. For offline use, select a local model that supports tool calls. Motion text encoders and ASR weights are obtained during preparation and cannot replace the workbench chat model.
4. Work in a fixed project directory. Project writes also require local grant access. Open `RuyiMotion\EDITORS.md` and grant write permission only to trusted projects and editors. Blender uses bundled bpy. UE5 adapts Manny/Quinn. Godot 4 generates a scene containing a skeleton and animation player. Create new outputs and read them back in another process. Do not overwrite the user's original animation.

## Can be sent directly to the agent

On first use, read the [Motion Production Guide](https://github.com/wangzhe04/ruyi-workbench-oss/blob/master/docs/architecture/ruyi-hyperlink-motion-workflow_EN.md). It includes doorway traversal, hand contact, emergency stop, path acceptance, and budget examples. First run the read-only pre-check, then execute step by step according to the grant access. Usage plans constrain only the current controlled process. Direct calls to raw motion tools require independent accounting.

> First check the existing motion in the project. The character must advance two meters in a straight line within two seconds. Each frame's horizontal position must not be more than ten centimeters from the constant-speed path. First tell me the start point and facing direction you use. Only audition stock. Do not regenerate. Output at most one preview. Tell me the worst-frame error and the reason for clip selection.

> First query HyperLink capabilities and Kimodo models. Generate two two-second SOMA motions and join them with a twelve-frame blend into 108 frames. Check the seam, root bone displacement, and foot contact evidence. Do not import into the game engine yet.

> Add the voiceover, transcription, subtitles, and preview video to the shot1 timeline. Mark a beat at 1.7 seconds. Read only the timeline from 1.6 to 2 seconds. Prioritize checking the seam. List the frames actually viewed.

> View the downstream dependencies of the first motion segment. Only redo the wave from frame 15 to 44. Audition at most twice. Verify that other frames are unchanged. Recompute the affected joined versions. Update the current selection after confirmation.

Native video will include the original audio track and container information. Only when the model is explicitly allowed to receive the original file, set the corresponding model's "Video input" to "Enable" in settings. When only visuals are needed, use local adaptive frame sampling. When work data encryption or privacy restrictions are enabled, the workbench will not enable plaintext project history. Automatic numerical checks do not replace manual review. ASR timestamps are accurate to the decode window. GPU scheduling covers local processes participating in the protocol.

See the docs directory under Offline for full documentation. Running components support the previous MCP and HTTP usage methods. To disable workbench enhanced logging, set `RUYI_HYPERLINK=0` and restart.
