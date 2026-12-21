# Existing animation asset ingestion plan and acceptance

[中文](ASSET_PLAN.md) · **English**

## Delivery goals

Without video or a generative model, obtain a 30 fps SOMA 77 master motion from an existing humanoid animation. The user first reviews the skeleton and motion list, confirms the specific clips and bone mappings, then imports. After import, reuse the existing tools for review, generation constraints, local edits, joining, looping, and editor delivery. Keep original files. All new files go into a separate job directory.

| Stage | Deliverable | Release criteria |
|---|---|---|
| 1. Input and traceability | Unified inspection and import tooling, separate local trust records, input snapshots | The tool accepts only workspace files or locally registered sequence aliases. Input changes are detectable. Errors are not published as success |
| 2. Blender reading | FBX multi-Take, Blend Action/Slot and scene evaluation, GLB/GLTF, BVH | Use real bpy to generate and read back self-made animations. Verify displacement, motion selection, frame rate, trimming, and ambiguity handling for multiple motions |
| 3. UE reading | Native AnimSequence read-only sampling, local listing and batch export, per-sequence authorization | Verify skeleton, reference pose, frame range, root motion, and sequence type in a separate test project. Do not submit executables or project paths through MCP |
| 4. Retargeting | Identify humanoid skeletons by name and topology, mapping overrides, rest pose correction, proportions and orientation, fingers, root motion | Mixamo and Manny/Quinn naming are covered separately. Missing required bones, duplicate or contradictory mappings produce diagnostics. Local rotation works; displacement and direction are measurable |
| 5. Master motion delivery | Unified derived joints and contact channels, metrics and mapping report, optional Blender / UE files | The master file can be read back, analyzed, and edited. The receipt can locate the input and frame segment. Record static checks and real runtime results separately |
| 6. Release | Runtime manifest, protocol, entry point documentation, regression tests | New scripts enter the installation and offline packaging manifest. The old entry points for video, NPZ, and SOMA BVH remain available |

## Interface boundaries

1. The reader evaluates only the source skeleton. Blender handles coordinates, object tracks, animation selection, and constraints within the asset. UE decodes native assets in its own project. Both output the same right-handed, Z-up, metric, absolute joint transform data. When generic BVH has no reliable units, estimate scale from leg length.
2. Checks and import share the rest skeleton and mapping. Unknown names can be assigned manually. On import failure, correct the mapping or replace the motion first. Do not automatically fall back to video estimation. Clips use source frames, start at zero, and exclude the right end. After variable-rate sampling, preserve real time and provenance.
3. The source skeleton's body proportions differ from the target. Acceptance separately checks joint orientation, pelvis path, sole contact, fingers, and lost information. Record missing entries for bones without a source. By default, do not apply automatic foot locking. Keep the source motion for comparison. Open a separate revision task when needed.
4. Read-only sampling and write-back to the project require separate authorization. Projects, assets, runtime, and licensed content stay on the local machine. Multi-file glTF consumes only declared animation and skeleton buffers. Blender projects require local trust. Disable automatic script execution. UE uses a locally trusted editor and project. Do not treat bare uasset files as portable clips.

## Regression and failure handling

- For each format, test inspection first, then sampling, and finally check the output with a real Kimodo skeleton. Verify automatic selection of a single motion, explicit selection of multiple motions, trimming start and end, axis, scale, root displacement, and hand orientation. Check extra or incorrect selection parameters.
- Input anomalies cover directory traversal, external links, unauthorized or replaced files, hierarchy cycles, count limits, invalid quaternions, and non-finite values. After the output is modified, the full receipt must become invalid.
- When foot sliding or contact deviation is found, keep the original master motion, locate it with motion_analyze, and fix it in a new job. Mark import results as retargeted. Review the final cut with the actual character.
- Identify new entry points through runtime capability flags. On rollback, restore the old engine files, keep the workspace and original assets, and let the old version continue to read standard motion.npz. Must not overwrite an original project with the same name or retry using an existing job directory.

## Out of scope for this round

Raw optical marker solving, real-time streaming, style transfer training, restoring all controllers in the original project, materials, expression curves, audio, and events. A single static skeleton has no time series. Provide an animation or use the key pose tool separately.
