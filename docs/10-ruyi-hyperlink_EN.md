# Ruyi HyperLink 2.0 and the v1 protocol

[中文](10-ruyi-hyperlink.md) · **English**

Ruyi HyperLink tracks tasks, asset provenance, and selection history within a project. 2.0 retains the `ruyi.hyperlink.v1` receipt, the `rlink` field, [component registry schema 1](https://github.com/wangzhe04/ruyi-toolbox/blob/main/docs/00-component-registry.md), and the 15-point `ruyi.motion.v1`. It can connect to Motion Engine 1.2 or 2.0, the ASR shim, and workbench video frame extraction. Enable new features based on tool declarations and actual receipts. Quality and preview evidence missing from old tasks remains unknown.

## Agent discovery

Check `motionGuide` in HyperLink capabilities, or MCP initialization instructions, then use `kimodo_info.rlink.agent.routes` and the live tool catalog. Request `motion_guide` topics `engine`, `assets` and `delivery`. Use `motion_asset_inspect` for animation files or `motion_asset_ue` for a locally granted sequence. Follow the returned `next` hints, select the intended take, and run `motion_asset_import`. Only import produces a retargeted master. Inspection and UE sampling deliver metadata or source samples. Review motion and contacts on the intended character.

The operation `motion_scene` delivers a scene with several performers: one `role=master` per performer at `jobs/<id>/NN/motion.npz`, and `scene.json` with `type=motion.scene`. `performer` on the master entries and `performers` in the manifest give the names. `motion_compose` and `motion_loop` deliver the same layout when their source is a `scene.json`. `scope=masters` covers all of them.

The operation `motion_fit` delivers one take per car, door or chair, also at `jobs/<id>/NN/motion.npz`, numbered by `candidate`, 12 at most. The `request.json` beside a take is the key-pose request that makes it again, and `edit.json` is its report. The check `fit_takes` says how many kits passed, `result.takes` has the outcome of each.

`motion_perform` delivers one master. If its check `contacts_kept` is `not_verified`, nobody wrote down what the hands of that take are on: look at it, or say so in `keep`. `motion_listen` has a report only (`type=sound.report`) and no master. Beside a master, `type=motion.face` holds the channels of the face and `type=motion.chains` the hair, capes and straps.

## From candidate to project

1. First query `kimodo_info` and `tools/list`. During generation, `reviewCandidate` and `quality.mode=per_candidate` are optional. For the semantics of accepted count, total sample count, rounds, time budget, and partial completion, see [Motion 2.0](../kimodo/MOTION_2_EN.md). `state=partial` allows viewing passing masters one by one; an explicit selection is still required. A failed automatic review can be re-reviewed separately.
2. In the workbench, use `hyperlink`'s `library` and `compare` to select candidates. Scores, previews, and quality reports are associated by source path and SHA-256. The separate `kimodo_status` with `scope=masters` checks only masters; the original delivery record is not rewritten. If separate validation fails, you must not continue to reuse the same master. After `motion_analyze` completes, also check `analysis.status`. Task completion allows reporting a quality failure or insufficient evidence at the same time.
3. For local modifications, you can select the body part and strength. `rebuild` gives actionable suggestions for directly affected items, and `hyperlink_select` with `planFrom` saves a multi-layer plan. Any affected input can block reuse. Existing results from old branches and previous plans are first rechecked by job ID. Execution, retry, selection, and writing to the project each follow existing permissions.
4. An exported edit list contains only fingerprints, relative asset identifiers, temporal relationships, and anchors; it does not contain the media itself. First copy assets you are authorized to use and register them in the new project, then pre-check, resolve candidate ambiguity, and save explicitly. The list does not grant editor permissions and cannot overwrite an existing project.
5. [Project access and readback](../kimodo/EDITORS_EN.md) distinguishes exported files, native asset reload, and Godot character playback. If interruption occurs after creation, first check the original task and project state. Only when ownership can be proven and the grant remains valid, validate only existing assets.

## Integration

| Component | Negotiation | Compatibility path |
|---|---|---|
| Motion Engine | `kimodo_info.rlink` declares capabilities; submission parameters follow the actual `tools/list`. MCP 2025-06-18 and 2025-11-25 additionally provide `structuredContent` | All four supported MCP versions retain JSON text and the original eight tools. 1.1.0 can wait and query by ID; old artifacts are marked unverified |
| ASR shim | The workbench sends `X-Ruyi-HyperLink: 1` to an enabled and running `toolbox-asr-shim` with a matching loopback address and port, using the existing transcription interface | Without the request header, keep the existing response. Returned text from old services can continue to be used; do not generate timestamps without a basis. Streaming microphone is unchanged |
| Viewer file | `capabilities.viewFile` names the format. Every new master then has an artifact with `type=motion.view`, `role=view` and the `sourceSha256` of that master. `kimodo_review` with `viewOnly=true` makes one for an older master | Older workbenches keep an unknown role as it is and show the film. Older engines have no such artifact. Never require it |
| Tool list | Every entry of `tools/list` has `_meta["ruyi.hyperlink/tool"]`: `role` is `submit`, `status`, `cancel` or `info`. Tools that need the graphics card say `gpu` and how to use the processor instead. The arguments shown are a short form. Requests are checked against the full contract, and a refusal says what to write | Older workbenches do not read the field and go on by known tool names |
| motion-reference | Attach four artifact digests to the native `motion_build` return value | Do not change the worker's requests or files. The proxy preserves the 15-point precision marker |
| Local video | Explicitly request `file_read` with `as=image, videoMode=frames` | The existing full-segment input, overview, time window, and subtitle paths are unchanged |

The [producer JSON Schema for successful delivery](ruyi-hyperlink-v1.schema.json) is used to check the basic structure of `rlink` in return values. It does not apply to capability descriptions, in-progress jobs, supplementary information from old protocols, or workbench projections. Unknown optional fields can be ignored. Do not claim validation passed when the major version is unknown, required fields are missing, digests change, or there is a timing contradiction. JSON Schema cannot replace the workbench's authorization checks and the engine's verification of actual files.

## Example conversation

> "Use Kimodo to generate two two-second walk candidates. Keep the full motion, compare first, then join the two candidates into 108 frames. Check the seam and the UE export. Save the selected motion as the first version of the walk track."

1. Run `kimodo_info` to confirm the model is on this machine, and submit `kimodo_generate` with `samples=2`. Ruyi waits automatically. Check `state`; if it is still running, you can continue with `kimodo_status` and the original ID. `rlinkWait` is used only in Ruyi's bridge tool parameters; omit it when calling MCP directly.
2. Take the two references with `type=motion.clip` and `role=master` from the result or from the `inspect` records of `hyperlink`. A reference has the form `rlink:<32-character run>:<zero-based index>`. The example below shows native `hyperlink` motion planning parameters; replace the references with the actual return values.

```json
{
  "action": "compose",
  "clips": [
    {"ref": "rlink:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:2", "startFrame": 0, "endFrame": 60},
    {"ref": "rlink:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:6", "startFrame": 0, "endFrame": 60, "blendFrames": 12}
  ],
  "expectedFrames": 108,
  "unreal": true,
  "stabilizeFeet": true
}
```

3. The planner returns only inspectable `motion_compose` parameters, including `expectedSources` and `expectedFrames`. Execution still goes through the original MCP permission entry point. Inputs known to come from estimated poses cannot be used with this high-precision planner. Standard MCP still supports proxy input and preserves its precision source. `untracked` indicates missing source history; do not infer original capture precision from it.
4. The `observe` action of `hyperlink` returns numerical evidence for the specified seam and local frame-extraction parameters. Execute this plan only on a preview clip whose version, timeline, and frame rate all match. `review.mp4` is a low-precision reference clip and cannot prove final finger rotation or UE asset quality. `compare` can compare records from two tasks of the same type.
5. After reading `selected` from `hyperlink`, pass `track`, `expectedRevision`, `run`, `digest`, and the candidate `ref` to `hyperlink_select`. The expected revision for a new track is 0. When multiple masters exist, you must specify the candidate. On a revision conflict, keep both results, read the selection again, and then decide. Selection changes only the project record; it does not rewrite the original file or run the import script.

## A single execution and version semantics

- The workbench `run`, engine `id`, asset `ref`, content `sha256`, and track `revision` represent the processing record, actual job, file reference, byte fingerprint, and the user's selection history, respectively. A reference is not an access credential. The recipient must check the component, workspace, and permissions every time.
- A motion tool that supports idempotent submission can pass an `idempotencyKey` of 32 lowercase hexadecimal characters. By default, the workbench generates a new key for each independent submission. The job ID is the first 32 lowercase hexadecimal characters of `SHA256("ruyi.hyperlink.v1/motion/" + key)` computed as UTF-8. Repeating the same key, operation, parameters, and source digest returns the original job; parameter conflicts are rejected. If a response is lost, check the original ID first. If an old service does not return an ID, it can only be marked as unknown; safe retry cannot be guaranteed.
- Since engine 2.3 a motion receipt has two more fields. `rlink.request` is the digest of the request as it was submitted: the tool, its arguments and the version of the engine's rules, without `idempotencyKey` and `priority`. `rlink.rules` is the version of the rules that the result was judged by. Receipts of older engines have neither, and nobody can work them out afterwards. A host may send the digest of the request that a person approved with the submission, as `_meta["ruyi.hyperlink/job"] = {"request": "<64 hex>"}` beside `arguments`. If it does not fit, no job is made and the refusal says `code=motion.refused`, `executed=false` and `why=request_changed`. If a job exists under the key, the approval is compared with the digest that was stored with that job, so an update of the rules does not take back a yes. Only the engine computes the digest, because two languages write the same number in different ways. Without `_meta` nothing is compared. This guards against mix-ups and changes on the way, not against a program that can write into the studio.
- The fields of a receipt that existed in engine 2.2 get no new words: names of checks, actions, metrics, kinds of files, settings and codes stay as they are. New content comes as new optional fields. Released workbenches take a word that they do not know in such a field for a damaged result.
- Task states `running` and `cancelling` do not mean delivery. `failed` and `cancelled` should stop further publication. `unknown` or `invalid` requires review. Cancellation is cooperative. Stopping the wait does not mean the engine has cancelled. After reopening the workbench, run `hyperlink list` first, then query the `jobId` bound in the record. This version does not resume diffusion inference from a checkpoint after a process interruption.
- Files remain in the engine's own studio. Workbench records do not contain model weights, original audio/video files, or transcript text. A motion submission can specify an `expectedSources` object that maps relative paths to file SHA-256. After queuing, the actual working copy is checked again. The delivery manifest and files are rechecked on re-query. Verification identifies content changes; it cannot authenticate a writer who can arbitrarily modify files on this machine.
- Skeleton coordinates, length units, rotation representation, skeleton name, candidate index, and precision should be carried with the master. Seams and source ranges are uniformly 0-based, end-exclusive. The joined final clip is fixed at 30 fps. `timeline.ranges` retains both sources in overlapping regions. `maxRootStepMetres`, `contactCorrectionMetres`, and contact-phase displacement are different metrics. Without readback from the target mesh, the UE status can only be that an import package was delivered.

## Audio/video and offline requirements

- The ASR source hash corresponds to the original audio bytes, and the transcript hash corresponds to the UTF-8 bytes of the returned text. `[startMs,endMs)` corresponds to the decoded window, and `[startByte,endByte)` corresponds to a UTF-8 byte range. The workbench verifies boundaries and coverage; a complete PCM WAV can independently verify duration. Durations for other encodings are provided by the component. A window must not be treated as word-level alignment. `hyperlink observe` can filter windows by millisecond, but you must still check against the text digest before use.
- An exact frame-extraction example is `{"path":"motions/review.mp4","as":"image","videoMode":"frames","firstFrame":48,"endFrame":60,"overviewCount":4}`. The combined limit for windows and overview is 24 frames, with at most 4 frames for protected content. After deduplication, the count may be less than requested. The decoder returns `frameIndices` and `timestampUs` by frame index and actual display time and rejects invalid or incomplete ranges. A standalone window endpoint is at most 12000; with a full-clip overview, the source clip is at most 6000 frames. This returns still frames only, with no audio track, and cannot prove that the remote model actually viewed every frame.
- Keep the existing AMD online preparation and NVIDIA offline self-check processes. HyperLink does not download models and does not require a remote registry. The workbench dialogue model is configured separately. For strict offline operation, use a local dialogue model and keep the target environment offline. Local computation in a component does not mean that tool results will not be sent externally when a cloud model is selected.
- Set the environment variable `RUYI_HYPERLINK=0` and restart the workbench to disable enhanced task management and local ASR negotiation. Exact frame extraction remains as an explicit file inspection capability. When work data encryption is enabled, plaintext record persistence and querying are disabled; existing history does not migrate automatically. Privacy mode follows the workbench's existing media restrictions.

## Verification entry point

- See [Motion Engine](../kimodo/README_EN.md) and [ASR](https://github.com/wangzhe04/ruyi-toolbox/blob/main/asr-shim/README.md). Licensed weights and local recordings are not committed to the repository.
- The workbench implementation is in [ruyi-workbench-oss](https://github.com/wangzhe04/ruyi-workbench-oss). Run the isolated test with `node dev-harness/ruyi-hyperlink.e2e.js`. You can also append a real registration directory and a generation task ID for local verification.
- The [ASR self-check script](https://github.com/wangzhe04/ruyi-toolbox/blob/main/asr-shim/scripts/verify-hyperlink.cjs) supports both old and new local services. Provide a trusted source path, an existing virtual environment and model directory, and a synthetic speech sample.

## Capability extensions in release 1.0

Old clients can continue to use the original eight motion tools and text returns. The workbench uses optional fields. The new editor integration provides two additional tools. Read `kimodo_info.rlink` and the actual tool list, then call according to capability. For GPU scheduling and release policy, see [Local compute resources](11-ruyi-compute_EN.md).

### Dependency graph and project timeline

1. Use `file_read` with `hyperlinkAsset:true` to register audio, video, motion, or SRT/VTT subtitles in the current project and get a local reference with a SHA-256 digest. This call returns only the digest and subtitle times. It does not submit the original file to the model. Use `audio_transcribe` to get decoded times and the byte mapping.
2. Pass the existing `run`, `digest`, `ref`, `expectedRevision`, and optional `layers` together to `hyperlink_select`. One atomic selection saves a timeline snapshot that can be queried later. It must include the primary selected asset. Each media layer has a source `ref`, a project start `atMs`, an optional source trim range `[inMs,outMs)`, and a lane identifier `lane`. If the duration cannot be measured, you must provide `outMs`. Markers use a simple `event` identifier and `atMs`. You can use `dependsOn` to point to an earlier media layer index in this snapshot to indicate an editorial dependency.
3. The `timeline` operation of `hyperlink` returns overlapping subtitles, transcripts, video, motion, transitions, and events by lane selection, revision number, and millisecond window. The ASR byte range is always the whole decoded window. A video layer can get `file_read` parameters for a focal interval. You must additionally provide the verified corresponding file path. A timeline has at most 48 layers and 24 hours. One query per layer returns the first 32 intersecting subtitle or ASR windows. If there are more, it marks the result partial. Narrow the time window to continue querying.
4. `graph` queries upstream and downstream by `run` or `ref`. Use `impact` to check downstream items that will be affected. With a frame range, it identifies trimmed versions that are not touched. Each call returns at most 80 items, controlled by `offset`. input means the artifact path and digest match; matching_content means the bytes are identical; editorial means an editorial dependency declared in the current revision; selected and placed mean lane usage relationships. Old revisions can still be queried from the original timeline. A matching digest alone does not prove the same file. The graph reflects only records that are visible and registered in the current project. After offline edits, re-register first or check the upstream `kimodo_status`.

### Automatic quality checks, local regeneration, and incremental execution

You can pass the following quality requirements to `kimodo_generate`. The example values are only optional production constraints for the user. They cannot be used as a uniform pass line for all motion.

```json
{"quality":{"attempts":3,"maxRootStepMetres":0.18,"peakRotationDegrees":90,"maxContactStepMetres":0.05}}
```

Load the model once per call. Check each sample for maximum single-frame root displacement, local rotation angle, and horizontal foot displacement during predicted contact. Only explicitly set thresholds participate in the check. Missing required contact evidence also fails. On failure, increment the random seed and generate for up to four rounds. If all rounds fail, the task status is failed, the metrics for each round are retained, and no failed candidate is published. If the user does not set quality, keep a single round. Transition quality and semantics still require a separate review.

- The `patch` operation of `hyperlink` produces `kimodo_generate` parameters from the original master file, an English prompt, and `[startFrame,endFrame)`. By default, it allows up to two rounds and a peak rotation limit of 120°. One local proposal in the workbench supports 4–300 frames. When the range is shorter than one second, the model generates one second of context, takes the middle segment, and offsets the constraints. Use the model for the original skeleton, lock the source digest, and blend at the edges. Before publishing the new file, compare the NPZ data outside the window channel by channel. The original file does not change.
- `rebuild` takes the original `ref` and a new `replacement`. When there is producer-side evidence of a local replacement, tasks with non-overlapping trim ranges can be reused. For affected direct join tasks, the workbench generates an idempotent call with locked inputs and the same settings. It still must go through MCP tool authorization to execute, then repeat this operation for the next layer. On join, fully rebuild the derived channels of the resulting clip. The editor, old records with missing parameters, and other operations prompt for a separate review. They do not silently write the project.
- The [editor documentation](../kimodo/EDITORS_EN.md) covers granting access to local projects, reading versions, and native import read-back. An export package does not mean the import succeeded. Only a read-back record from `motion_editor_import` can mark this delivery as editor_asset_reloaded.
