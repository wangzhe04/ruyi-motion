# HyperLink Local Compute and Model Lifecycle

[中文](11-ruyi-compute.md) · **English**

Motion Engine 1.2 and ASR shim 0.2 share one first-come, first-served accelerator queue for the current user via `ruyi.compute.v1`. There is no resident scheduling service. Legacy tools can still run; only processes that support this mechanism participate in mutual exclusion. The workbench's own resource scheduling continues to handle conflicts between agents. Before actually loading a model, the component acquires device access in its own process. Therefore, after the workbench stops waiting, an asynchronous motion task that is still running inference continues to hold the device.

## Viewing and Control

- `kimodo_info.compute` and `compute` in the ASR `GET /health` response show `state` (idle, busy, or unavailable), `owner` (motion, editor, or asr), the number waiting, and the distribution by role. Do not load torch to query status. ASR additionally reports `handoffCount` and the pre-check digest for the current model.
- `kimodo_generate` and `kimodo_score` select the device automatically by default. An explicit `device: "cpu"` skips the GPU queue and restricts this worker process to CPU. `device: "cuda"` requires available CUDA and sufficient VRAM. `compute` in the result reports `device`, `waitedMs`, `encoder`, and the pre-check. You can still request cancellation through `kimodo_cancel` while queued or during inference. A waiting job revokes its ticket; a job that has started execution cancels at the next progress checkpoint. Within a single studio, tasks are still serialized by the existing worker lock; tasks waiting for a local worker have not entered the device queue.
- The editor holds the accelerator until exit. ASR actively releases the idle model when someone else is queued. During transcription, it completes the current request first, then releases. The next request reloads on demand. Retain `POST /v1/unload` for manual release, and the existing idle timer. An idle duration of 0 only disables timed unloading; ASR still actively yields.
- Process termination causes the operating system to release the file lock, and the next participant cleans up stale tickets. A wait timeout does not take the device away from an active process, nor does it terminate any external process.

## Optional Local Settings

| Environment variable | Default | Meaning |
|---|---|---|
| RUYI_COMPUTE_HOME | `~/.ruyi-toolbox/compute-v1` | Absolute path to a private local directory. Participants must use the same path. The directory contains only an empty registration lock and random ticket files; it does not store audio or video, prompts, model names, project paths, or tokens |
| RUYI_GPU_WAIT_SEC | 300 | Motion and editor wait limit, 0–1800 seconds. On timeout, reports busy; CPU requires explicit user selection |
| RUYI_ASR_GPU_WAIT_SEC | 10 | ASR wait limit, 0–300 seconds. Falls back to CPU on timeout, when the queue is unavailable, or when VRAM is insufficient |
| RUYI_GPU_RESERVE_MIB | 512 | VRAM reserved in addition to the estimate, 0–65536 MiB |
| RUYI_MOTION_ESTIMATE_MIB | Generation 2048, scoring 1536 | Adjust the estimate by workload, 1–65536 MiB. When GPU text encoding is selected, estimate an additional 16384 MiB |

The pre-check reads currently available CUDA VRAM after acquiring the device. Do not claim verification passed when there is no check result. ASR continues to use the model selection strategy to estimate 0.6B at 2200 MiB and 1.7B at 4800 MiB; float32 doubles this. Thresholds are estimates and cannot guarantee that arbitrary input will not exceed memory. Other running software can also request VRAM. Even after caching is disabled, the CUDA context itself may still occupy a small amount of VRAM.

On Windows the torch reading does not see what other programs hold (measured: another program took 3 GB, torch still reported 15019 MiB free, the driver went from 14273 to 10969). With exactly one NVIDIA card the preflight also reads the free memory of the whole card from `nvml.dll` (`libnvidia-ml.so.1` on Linux) and takes the smaller of both readings. More than one NVIDIA card, AMD (ROCm builds of torch), Linux without the library, WSL: the torch reading alone, as before. When torch cannot read, the value stays unknown; the other reading does not stand in for it. The driver reading is below the torch one even with no other program (750 and 900 MiB were measured), so a very tight job may be without room one step earlier than before: a motion is then refused and runs on the CPU only if the request says device=cpu (only its text encoder moves there by itself), and ASR moves to the CPU. If the driver fails, the torch reading counts alone. The queue and its tickets are unchanged, so old and new sides work together; if only one side is updated, only that side sees other programs.

A machine uses one queue per user, with at most 64 tickets. Use a local file system that supports operating system file locks. Multiple GPUs use a conservative serial strategy. CPU does not enter the queue. Upstream manual CLIs, other users, independent third-party programs, and accelerators that do not use CUDA interfaces are not subject to it. Cross-process paging for arbitrary models or migration during inference is not implemented.

The two independent install packages each bundle the same `ruyi_compute.py`, which depends only on the standard library. Keep both copies in sync when updating. `asr-shim/tests/test_compute.py` in ruyi-toolbox checks consistency and behaviors such as process crashes, ticket revocation, and ASR yielding.
